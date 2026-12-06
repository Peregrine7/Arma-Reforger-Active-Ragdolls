//------------------------------------------------------------------------------------------------
//! BALANCE TRAINER: augmented random search (ARS, Mania et al. 2018) on the linear balance policy.
//! Each generation tries DIRECTIONS random directions delta in weight space, both ways (W + s delta and
//! W - s delta), one episode each; the TOP best directions then move W toward whichever side scored
//! better, step scaled by the spread of their returns. Episodes run on several soldiers side by side
//! (ARAG_BalanceWorker), in real time. The policy is saved after every generation and picked up again on
//! the next run, so training continues across sessions.
//------------------------------------------------------------------------------------------------
class ARAG_BalanceTrainer
{
	static const int DIRECTIONS = 8;
	static const int TOP = 4;
	static const int NET_DIRECTIONS = 32;	// 32 (was 16): more directions average out the episode-to-episode luck
	static const int NET_TOP = 16;
	static const float UPDATE_MAX = 0.3;	//!< max weight change per generation, x the exploration radius
	int m_iDirs = DIRECTIONS;
	int m_iTop = TOP;
	bool m_bNet = true;				//!< train the recurrent BALANCE NET (every joint) over the gated reflex
	float m_fSigma = 0.1;	//!< exploration noise (weights act on normalised inputs)
	float m_fAlpha = 0.1;	//!< step size
	float m_fStanceSprings = 2.0;	//!< engine springs under the muscles for the training soldiers (0 = off)
	bool m_bReflex = true;			//!< tune the balance REFLEX's 11 gains (else the 504-weight linear policy)

	ref ARAG_BalancePolicy m_Policy = new ARAG_BalancePolicy();
	protected ref array<ref array<float>> m_aDeltas = {};
	protected ref array<float> m_aReturns = {};		//!< per rollout: 2 * dir (+), 2 * dir + 1 (-)
	protected ref array<float> m_aTimes = {};
	protected ref array<int> m_aSteps = {};
	protected ref array<bool> m_aAssigned = {};
	protected ref array<bool> m_aDone = {};
	protected int m_iDone;

	// SHOVES: one small push per episode, drawn per DIRECTION (both sides get the same push; the control
	// episode gets direction 0's), so a direction is judged on how it copes, not on which push it drew
	bool m_bShoves = true;
	//! DISTURBANCE: true = each episode STARTS with a horizontal velocity (he's already tipping, feet still)
	//! drawn per direction from the same size range / curriculum as the shoves, instead of a shove mid-episode
	bool m_bStartVelocity = true;
	static const float SHOVE_DV_MIN = 0.05;	//!< m/s given to his whole mass (impulse = mass x this)
	static const float SHOVE_DV_MAX = 0.2;
	static const float SHOVE_AT_MIN = 0.4;	//!< s into the episode
	static const float SHOVE_AT_MAX = 1.2;
	// SHOVE CURRICULUM against the STIFF route: if the body keeps toppling as one piece (rigidity ratio below
	// RIGID_RATIO for RIGID_GENS generations in a row) the shoves get SHOVE_LEVEL_STEP x harder - a plank
	// that only slows a fall stops paying, bending / stepping is what still scores. If the net then stays up
	// shorter than the limp CONTROL for EASE_GENS in a row, one level easier. Each level has its OWN best
	// (scores at different shove strengths don't compare); the level is saved and picked up again.
	static const float RIGID_RATIO = 0.6;	//!< sqrt(joint spin^2 / trunk spin^2) below this = stiff
	static const int RIGID_GENS = 10;
	static const int EASE_GENS = 10;
	static const int LEVEL_HOLD = 15;		//!< generations after a level change before the next
	static const float SHOVE_LEVEL_STEP = 1.25;
	static const int SHOVE_LEVEL_MAX = 6;	//!< 1.25^6 = 3.8x (up to ~0.75 m/s)
	bool m_bShoveCurriculum = true;
	protected int m_iShoveLevel;
	protected int m_iRigidGens;
	protected int m_iWeakGens;
	protected int m_iSinceLevel = 999;
	protected float m_fFlexRatio = -1;		//!< this generation's rigidity ratio (learning episodes)
	protected float m_fFlexRatioC = -1;		//!< ... of the control episode
	// RANDOM START STANCES: each direction (both sides, and the control for direction 0) starts from its own
	// standing pose - knees bent 0..POSE_KNEE_MAX, hips flexed a share of that, spine bent a little; the
	// ragdoll solves flat soles and the centre of mass over the feet (ARAG_RagdollEntity.ResetToRandomStance)
	bool m_bRandomStances = true;
	static const float POSE_KNEE_MAX = 45;
	static const float POSE_HIP_MIN = 0.3;		//!< hip flex = knee bend x this .. POSE_HIP_MAX (ankle bodies)
	static const float POSE_HIP_MAX = 0.8;
	static const float POSE_SPINE_MIN = -5;
	static const float POSE_SPINE_MAX = 15;
	protected ref array<float> m_aPoseKnee = {};
	protected ref array<float> m_aPoseHip = {};
	protected ref array<float> m_aPoseSpine = {};
	protected ref array<float> m_aShoveAt = {};
	protected ref array<float> m_aShoveAng = {};
	protected ref array<float> m_aShoveDV = {};

	// ADAPTIVE NOISE: no new best (5-generation mean return) for PLATEAU_GENS -> BOOST the exploration noise
	// for BOOST_GENS, then back to the base noise and ASSESS for ASSESS_GENS. A new best -> back to normal
	// (the next boost starts small again). None -> the next boost is BOOST_STEP x bigger (up to BOOST_MAX)
	// and starts from the BEST weights saved so far (the boost may only have found worse ones).
	static const int PLATEAU_GENS = 20;
	static const int BOOST_GENS = 5;
	static const int ASSESS_GENS = 20;
	static const int SMOOTH_GENS = 5;
	static const float BOOST_START = 1.5;	//!< x the base noise
	static const float BOOST_STEP = 1.5;
	static const float BOOST_MAX = 4.0;
	static const float IMPROVE_MIN = 0.01;	//!< a new best must beat the old by this much (return units)
	static const int PHASE_NORMAL = 0;
	static const int PHASE_BOOST = 1;
	static const int PHASE_ASSESS = 2;
	static const string BEST_TAG = "_best2";	//!< bump when the score changes meaning (1: shoves + capture point; 2: _best1 files were written by the path bug - main saves, single-episode scores)
	bool m_bAdaptive = true;
	protected float m_fBaseSigma;
	protected float m_fBoost = BOOST_START;
	protected int m_iPhase = PHASE_NORMAL;
	protected int m_iPhaseGen;
	protected int m_iSinceBest;
	protected float m_fBestAvg = -1e9;
	protected ref array<float> m_aRecent = {};		//!< mean returns of the last generations (boosted ones left out)
	protected ref array<float> m_aRecentT = {};	//!< ... and their mean time up (s), for the logs
	protected float m_fBestAvgT;					//!< the best's 5-generation mean time up (s)
	protected int m_iLevelGens;					//!< generations at the current shove level
	protected ref ARAG_BalancePolicy m_Best;		//!< the best weights so far (also on disk)
	protected string m_sMainPath;					//!< the main policy's file (saved explicitly, see SaveAs)

	//! fresh: ignore a saved policy
	void Start(bool fresh)
	{
		int nObs = ARAG_BalanceIO.ObsCount();
		int nAct = ARAG_BalanceIO.ActionCount();
		if (m_bReflex)
		{
			// the reflex: PARAMS gains stored as a 1-row "policy"
			nObs = ARAG_BalanceReflex.PARAMS;
			nAct = 1;
			m_Policy.m_sPath = ARAG_BalanceReflex.PATH;
		}
		if (m_bNet)
		{
			// the net: reflex gains + gates + net weights, one row
			m_bReflex = true;
			nObs = ARAG_BalanceNet.ParamTotal();
			nAct = 1;
			m_Policy.m_sPath = ARAG_BalanceNet.Path();
			m_iDirs = NET_DIRECTIONS;
			m_iTop = NET_TOP;
		}
		m_sMainPath = string.Format("%1", m_Policy.m_sPath);
		if (fresh || !m_Policy.LoadFrom(m_sMainPath, nObs, nAct, m_bNet))
		{
			m_Policy.Init(nObs, nAct);
			if (m_bNet)
				ARAG_BalanceNet.InitParams(m_Policy);
			Print(string.Format("[ActiveRagdoll][train] new policy: %1 observations x %2 actions = %3 weights", nObs, nAct, m_Policy.ParamCount()), LogLevel.WARNING);
		}
		else
			Print(string.Format("[ActiveRagdoll][train] continuing saved policy at generation %1 (best return %2)", m_Policy.m_iGeneration, m_Policy.m_fBestReturn), LogLevel.WARNING);
		m_fBaseSigma = m_fSigma;
		LoadShoveLevel(fresh);
		LoadBest(fresh, nObs, nAct);
		if (m_bStartVelocity)
			Print("[ActiveRagdoll][train] disturbance: a START VELOCITY each episode (horizontal, feet still), sized like the shoves - no mid-episode shove", LogLevel.WARNING);
		Print(string.Format("[ActiveRagdoll][train] random start stances %1 (knees 0-%2 deg, hips x%3-%4 of it, spine %5..%6 deg)", m_bRandomStances, POSE_KNEE_MAX, POSE_HIP_MIN, POSE_HIP_MAX, POSE_SPINE_MIN, POSE_SPINE_MAX), LogLevel.WARNING);
		Print(string.Format("[ActiveRagdoll][train] shoves %1 (%2-%3 m/s at %4-%5 s) | adaptive noise %6 (base %7; boost after %8 generations without a new best)",
			m_bShoves, SHOVE_DV_MIN, SHOVE_DV_MAX, SHOVE_AT_MIN, SHOVE_AT_MAX, m_bAdaptive, m_fBaseSigma, PLATEAU_GENS), LogLevel.WARNING);
		NewGeneration();
	}

	protected void NewGeneration()
	{
		m_aDeltas.Clear();
		int n = m_Policy.ParamCount();
		for (int d = 0; d < m_iDirs; d++)
		{
			array<float> delta = {};
			for (int i = 0; i < n; i++)
				delta.Insert(Gaussian());
			m_aDeltas.Insert(delta);
		}
		m_aShoveAt.Clear();
		m_aShoveAng.Clear();
		m_aShoveDV.Clear();
		m_aPoseKnee.Clear();
		m_aPoseHip.Clear();
		m_aPoseSpine.Clear();
		for (int pd = 0; pd < m_iDirs; pd++)
		{
			m_aPoseKnee.Insert(POSE_KNEE_MAX * Math.RandomFloat01());
			m_aPoseHip.Insert(POSE_HIP_MIN + (POSE_HIP_MAX - POSE_HIP_MIN) * Math.RandomFloat01());
			m_aPoseSpine.Insert(POSE_SPINE_MIN + (POSE_SPINE_MAX - POSE_SPINE_MIN) * Math.RandomFloat01());
		}
		for (int sd = 0; sd < m_iDirs; sd++)
		{
			m_aShoveAt.Insert(SHOVE_AT_MIN + (SHOVE_AT_MAX - SHOVE_AT_MIN) * Math.RandomFloat01());
			m_aShoveAng.Insert(360 * Math.RandomFloat01());
			m_aShoveDV.Insert(ShoveScale() * (SHOVE_DV_MIN + (SHOVE_DV_MAX - SHOVE_DV_MIN) * Math.RandomFloat01()));
		}
		m_aReturns.Clear();
		m_aTimes.Clear();
		m_aSteps.Clear();
		m_aAssigned.Clear();
		m_aDone.Clear();
		// + 1: the CONTROL episode (no reflex) - a baseline, not used for learning
		for (int k = 0; k < 2 * m_iDirs + 1; k++)
		{
			m_aReturns.Insert(0);
			m_aTimes.Insert(0);
			m_aSteps.Insert(0);
			m_aAssigned.Insert(false);
			m_aDone.Insert(false);
		}
		m_iDone = 0;
	}

	static float Gaussian()
	{
		float u1 = Math.Max(Math.RandomFloat01(), 0.000001);
		float u2 = Math.RandomFloat01();
		return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(Math.PI2 * u2);
	}

	//! Next episode to run (false = all of this generation are out; wait)
	bool NextRollout(out int rollout)
	{
		rollout = -1;
		for (int k = 0; k < m_aAssigned.Count(); k++)
		{
			if (!m_aAssigned[k])
			{
				m_aAssigned[k] = true;
				rollout = k;
				return true;
			}
		}
		return false;
	}

	//! This rollout's start velocity (false = none: shoves are off or mid-episode)
	bool StartVelocity(int rollout, out float angleDeg, out float comSpeed)
	{
		angleDeg = 0;
		comSpeed = 0;
		if (!m_bShoves || !m_bStartVelocity || m_aShoveAng.IsEmpty())
			return false;
		int d = Math.Min(rollout / 2, m_iDirs - 1);
		if (rollout >= 2 * m_iDirs)
			d = 0;
		angleDeg = m_aShoveAng[d];
		comSpeed = m_aShoveDV[d];
		return true;
	}

	//! This rollout's start stance (false = the plain snapshot)
	bool StartStance(int rollout, out float knee, out float hipShare, out float spine)
	{
		knee = 0;
		hipShare = 0;
		spine = 0;
		if (!m_bRandomStances || m_aPoseKnee.IsEmpty())
			return false;
		int d = Math.Min(rollout / 2, m_iDirs - 1);
		if (rollout >= 2 * m_iDirs)
			d = 0;
		knee = m_aPoseKnee[d];
		hipShare = m_aPoseHip[d];
		spine = m_aPoseSpine[d];
		return true;
	}

	ARAG_RagController MakeController(int rollout)
	{
		float sign = 1;
		if (rollout % 2 == 1)
			sign = -1;
		int d = Math.Min(rollout / 2, m_iDirs - 1);
		if (rollout >= 2 * m_iDirs)
			d = 0;
		ARAG_BalanceReflex rc;
		if (m_bReflex && rollout >= 2 * m_iDirs)
		{
			rc = new ARAG_BalanceReflex(m_Policy);
			rc.m_bPassive = true;
		}
		else if (m_bNet)
			rc = new ARAG_BalanceNet(m_Policy, m_aDeltas[d], sign * m_fSigma);
		else if (m_bReflex)
			rc = new ARAG_BalanceReflex(m_Policy, m_aDeltas[d], sign * m_fSigma);
		else
			return new ARAG_BalanceController(m_Policy, m_aDeltas[d], sign * m_fSigma, true);
		if (m_bShoves && !m_bStartVelocity && d < m_aShoveAt.Count())
		{
			rc.m_bShove = true;
			rc.m_fShoveAt = m_aShoveAt[d];
			rc.m_fShoveAng = m_aShoveAng[d];
			rc.m_fShoveDV = m_aShoveDV[d];
		}
		return rc;
	}

	void Report(int rollout, float ret, float time, int steps = 0)
	{
		if (rollout < 0 || rollout >= m_aDone.Count() || m_aDone[rollout])
			return;
		m_aSteps[rollout] = steps;
		m_aReturns[rollout] = ret;
		m_aTimes[rollout] = time;
		m_aDone[rollout] = true;
		m_iDone++;
		if (m_iDone >= m_aDone.Count())
			FinishGeneration();
	}

	//! A rollout whose soldier broke before it finished goes back in the queue
	void Requeue(int rollout)
	{
		if (rollout >= 0 && rollout < m_aAssigned.Count() && !m_aDone[rollout])
			m_aAssigned[rollout] = false;
	}

	protected void FinishGeneration()
	{
		// rank directions by their better side
		array<int> order = {};
		for (int d = 0; d < m_iDirs; d++)
			order.Insert(d);
		for (int a = 0; a < order.Count(); a++)
		{
			for (int b = a + 1; b < order.Count(); b++)
			{
				if (BestOf(order[b]) > BestOf(order[a]))
				{
					int tmp = order[a];
					order[a] = order[b];
					order[b] = tmp;
				}
			}
		}
		int top = Math.Min(m_iTop, m_iDirs);
		float mean = 0;
		for (int t = 0; t < top; t++)
		{
			mean += m_aReturns[2 * order[t]];
			mean += m_aReturns[2 * order[t] + 1];
		}
		mean /= 2 * top;
		float vsum = 0;
		for (int t2 = 0; t2 < top; t2++)
		{
			float e1 = m_aReturns[2 * order[t2]] - mean;
			float e2 = m_aReturns[2 * order[t2] + 1] - mean;
			vsum += e1 * e1 + e2 * e2;
		}
		float sdR = Math.Max(Math.Sqrt(vsum / (2 * top)), 0.001);
		float step = m_fAlpha / (top * sdR);
		int n = m_Policy.ParamCount();
		array<float> du = {};
		for (int z = 0; z < n; z++)
			du.Insert(0);
		for (int t3 = 0; t3 < top; t3++)
		{
			int dd = order[t3];
			float coef = step * (m_aReturns[2 * dd] - m_aReturns[2 * dd + 1]);
			array<float> delta = m_aDeltas[dd];
			for (int i = 0; i < n; i++)
				du[i] = du[i] + coef * delta[i];
		}
		// UPDATE CAP: never move further than UPDATE_MAX x the exploration radius (sigma sqrt(n)) in one
		// generation. Uncapped, a small return spread made the step huge - the weights random-walked
		// (update 2x the radius every generation on the ~2000-weight net)
		float upd2 = 0;
		foreach (float dv : du)
			upd2 += dv * dv;
		float wanted = Math.Sqrt(upd2);
		float cap = UPDATE_MAX * m_fSigma * Math.Sqrt(n);
		float scale = 1;
		if (wanted > cap)
			scale = cap / wanted;
		for (int i2 = 0; i2 < n; i2++)
			m_Policy.m_aW[i2] = m_Policy.m_aW[i2] + du[i2] * scale;
		float upd = wanted * scale;

		float all = 0;
		float best = -1e9;
		float avgT = 0;
		int nRuns = 2 * m_iDirs;
		for (int k = 0; k < nRuns; k++)
		{
			all += m_aReturns[k];
			best = Math.Max(best, m_aReturns[k]);
			avgT += m_aTimes[k];
		}
		all /= nRuns;
		avgT /= nRuns;
		m_Policy.m_iGeneration++;
		m_Policy.m_fBestReturn = Math.Max(m_Policy.m_fBestReturn, best);
		bool saved = m_Policy.SaveAs(m_sMainPath);
		float sigmaUsed = m_fSigma;
		int levelUsed = m_iShoveLevel;
		float shoveScaleUsed = ShoveScale();
		string phaseName = Adapt(all, avgT);
		ShoveCurriculum(avgTimeForCurriculum(), m_aTimes[2 * m_iDirs]);
		float wn = 0;
		foreach (float w : m_Policy.m_aW)
			wn += w * w;
		// TIME UP first (what we care about), then what drives the training
		Print(string.Format("[ActiveRagdoll][train] generation %1 | time up %2 s (best episode %3 s, limp control %4 s) | stiffness %5 (control %6) | shove level %7 x%8 | noise %9",
			m_Policy.m_iGeneration, Rnd(avgT), Rnd(MaxTime()), Rnd(m_aTimes[2 * m_iDirs]), Rnd(m_fFlexRatio), Rnd(m_fFlexRatioC), levelUsed, Rnd(shoveScaleUsed), sigmaUsed)
			+ string.Format(" (%1) | mean return %2 (best episode %3, spread %4) | saved %5", phaseName, Rnd(all), Rnd(best), Rnd(sdR), saved), LogLevel.ERROR);
		if (scale < 1)
			Print(string.Format("[ActiveRagdoll][train] update capped: %1 -> %2 (exploration radius %3)", wanted, upd, m_fSigma * Math.Sqrt(n)), LogLevel.NORMAL);
		string netCsv = ",,,,,,,,,,,,,";
		float ctlT = 0;
		float stepsPer = 0;
		int eHead = 0;
		int eTilt = 0;
		int eTime = 0;
		if (m_bReflex)
		{
			float stepsSum = 0;
			for (int si = 0; si < nRuns; si++)
				stepsSum += m_aSteps[si];
			ctlT = m_aTimes[nRuns];
			stepsPer = stepsSum / nRuns;
			eHead = ARAG_BalanceReflex.s_iEndHead;
			eTilt = ARAG_BalanceReflex.s_iEndTilt;
			eTime = ARAG_BalanceReflex.s_iEndTime;
			Print(string.Format("[ActiveRagdoll][train] CONTROL (no reflex, springs + pose only) stayed up %1 s vs the reflex's mean %2 s", m_aTimes[nRuns], avgT), LogLevel.NORMAL);
			ARAG_BalanceReflex.s_iFallLogs = 0;
			Print(string.Format("[ActiveRagdoll][train] steps per episode %1 (step threshold %2 m)", stepsSum / nRuns, 0.10 + 0.07 * ARAG_BalancePolicy.Tanh(m_Policy.m_aW[11])), LogLevel.NORMAL);
			Print(string.Format("[ActiveRagdoll][train] episodes ended by: head low %1 | chest tipped %2 | time up %3", ARAG_BalanceReflex.s_iEndHead, ARAG_BalanceReflex.s_iEndTilt, ARAG_BalanceReflex.s_iEndTime), LogLevel.NORMAL);
			ARAG_BalanceReflex.s_iEndHead = 0;
			ARAG_BalanceReflex.s_iEndTilt = 0;
			ARAG_BalanceReflex.s_iEndTime = 0;
			string gs = "";
			for (int gi = 0; gi < ARAG_BalanceReflex.PARAMS && gi < m_Policy.m_aW.Count(); gi++)
				gs += string.Format(" %1", Math.Round(m_Policy.m_aW[gi] * 100) * 0.01);
			Print("[ActiveRagdoll][train] reflex gains (ankle dz vz dx vx | hip tilt pitch dz dx vx | spine tilt side | step thr time place | arms out fwd | swing knee lift toes):" + gs, LogLevel.NORMAL);
			if (m_bNet)
				netCsv = ARAG_BalanceNet.ReportGeneration(m_Policy);
		}
		string mode = "linear";
		if (m_bNet)
		{
			mode = "net " + ARAG_BalanceNet.LayoutName();
			if (ARAG_RagdollSettings.s_bSimpleBody && ARAG_RagdollSettings.s_bSprungAnkles)
				mode += " 11body+ankles";
			else if (ARAG_RagdollSettings.s_bSimpleBody)
				mode += " 11body";
			else
				mode += " 20body";
		}
		else if (m_bReflex)
			mode = "reflex";
		if (m_iRun < 0)
			m_iRun = NextRunNumber(!FileIO.FileExists(CSV_PATH));
		float shoveMean = ARAG_BalanceReflex.s_fShoveSum / Math.Max(ARAG_BalanceReflex.s_iShoves, 1);
		float cpOff = ARAG_BalanceReflex.s_fCpSum / Math.Max(ARAG_BalanceReflex.s_fCpTime, 0.001);
		Print(string.Format("[ActiveRagdoll][train] shoves %1 (mean %2 m/s) | capture point off the support %3 m on average", ARAG_BalanceReflex.s_iShoves, shoveMean, cpOff), LogLevel.NORMAL);
		ARAG_BalanceReflex.s_fShoveSum = 0;
		ARAG_BalanceReflex.s_iShoves = 0;
		ARAG_BalanceReflex.s_fCpSum = 0;
		ARAG_BalanceReflex.s_fCpTime = 0;
		WriteCsv(string.Format("%1,%2,%3,%4,%5,%6,%7,%8,%9", m_iRun, mode, m_Policy.m_iGeneration, all, best, avgT, ctlT, sdR, sigmaUsed)
			+ string.Format(",%1,%2,%3,%4,%5,%6,%7,%8,%9", m_fAlpha, step, upd, wanted, Math.Sqrt(wn), stepsPer, eHead, eTilt, eTime)
			+ string.Format(",%1", m_fStanceSprings)
			+ string.Format(",%1,%2,", 2 * m_iDirs, m_Policy.ParamCount()) + netCsv
			+ string.Format(",%1,%2,%3,%4,%5", phaseName, m_fBoost, m_fBestAvg, shoveMean, cpOff)
			+ string.Format(",%1,%2,%3,%4", m_fFlexRatio, m_fFlexRatioC, m_iShoveLevel, shoveScaleUsed));
		NewGeneration();
	}

	static const string CSV_PATH = "$profile:ARAG_Train4.csv";	//!< (2: + knee columns; 3: + shoves, adaptive noise, capture point; 4: + rigidity, shove level)
	protected int m_iRun = -1;	//!< this training run's number in the CSV (one more than the last run there)

	//! One row per generation to CSV_PATH, appended across runs (column 'run' tells them apart)
	protected void WriteCsv(string row)
	{
		bool fresh = !FileIO.FileExists(CSV_PATH);
		if (m_iRun < 0)
			m_iRun = NextRunNumber(fresh);
		FileMode mode = FileMode.APPEND;
		if (fresh)
			mode = FileMode.WRITE;
		FileHandle f = FileIO.OpenFile(CSV_PATH, mode);
		if (!f)
			return;
		if (fresh)
			f.WriteLine("run,mode,generation,mean_return,best_return,mean_time_up_s,control_time_up_s,return_spread,noise_sigma,step_alpha,effective_step,update_size,update_wanted,weights_size,steps_per_episode,ended_head_low,ended_chest_tipped,ended_time_up,stance_springs,episodes_per_gen,params,gate_ankle,gate_hip,gate_spine,gate_arms,gate_step,net_weights_size,out_rms_trunk,out_rms_arms,out_rms_legs,out_rms_levels,leg_released_pct,mean_muscle_activation,knee_mean_deg,knee_bent_pct,phase,boost,best_avg_return,shove_dv_mean,capture_point_off_m,rigidity_ratio,rigidity_ratio_control,shove_level,shove_scale");
		f.WriteLine(row);
		f.Close();
	}

	//! The last run number in the CSV + 1 (0 for a new file)
	protected int NextRunNumber(bool fresh)
	{
		if (fresh)
			return 0;
		FileHandle f = FileIO.OpenFile(CSV_PATH, FileMode.READ);
		if (!f)
			return 0;
		int last = -1;
		string line;
		while (f.ReadLine(line) >= 0)
		{
			int comma = line.IndexOf(",");
			if (comma > 0)
			{
				string head = line.Substring(0, comma);
				if (head != "run")
					last = head.ToInt();
			}
		}
		f.Close();
		return last + 1;
	}

	//! ADAPTIVE NOISE, once per generation (after the update). Returns the phase this generation ran in.
	protected string Adapt(float meanReturn, float meanTime)
	{
		string ran = "normal";
		if (m_iPhase == PHASE_BOOST)
			ran = "boost";
		else if (m_iPhase == PHASE_ASSESS)
			ran = "assess";
		if (!m_bAdaptive)
			return ran;

		// new best? (boosted generations ran with extra noise: not a fair score, left out)
		bool newBest = false;
		if (m_iPhase != PHASE_BOOST)
		{
			m_aRecent.Insert(meanReturn);
			m_aRecentT.Insert(meanTime);
			while (m_aRecent.Count() > SMOOTH_GENS)
				m_aRecent.Remove(0);
			while (m_aRecentT.Count() > SMOOTH_GENS)
				m_aRecentT.Remove(0);
			if (m_aRecent.Count() >= SMOOTH_GENS)
			{
				float avg = 0;
				foreach (float r : m_aRecent)
					avg += r;
				avg /= m_aRecent.Count();
				float avgTm = 0;
				foreach (float rt : m_aRecentT)
					avgTm += rt;
				avgTm /= Math.Max(m_aRecentT.Count(), 1);
				if (avg > m_fBestAvg + IMPROVE_MIN)
				{
					newBest = true;
					SaveBest(avg, avgTm);
				}
			}
		}
		if (newBest)
			m_iSinceBest = 0;
		else if (m_iPhase != PHASE_BOOST)
			m_iSinceBest++;

		m_iPhaseGen++;
		if (m_iPhase == PHASE_NORMAL)
		{
			if (m_iSinceBest >= PLATEAU_GENS)
				StartBoost(false);
		}
		else if (m_iPhase == PHASE_BOOST)
		{
			if (m_iPhaseGen >= BOOST_GENS)
			{
				m_iPhase = PHASE_ASSESS;
				m_iPhaseGen = 0;
				m_fSigma = m_fBaseSigma;
				m_aRecent.Clear();
				m_aRecentT.Clear();
				Print(string.Format("[ActiveRagdoll][train] ADAPTIVE (gen %1): boost over, noise back to %2 - %3 generations to beat the best (%4 s time up, return %5)", m_Policy.m_iGeneration, m_fSigma, ASSESS_GENS, Rnd(m_fBestAvgT), Rnd(m_fBestAvg)), LogLevel.WARNING);
			}
		}
		else if (m_iPhase == PHASE_ASSESS)
		{
			if (newBest)
			{
				m_iPhase = PHASE_NORMAL;
				m_iPhaseGen = 0;
				Print(string.Format("[ActiveRagdoll][train] ADAPTIVE (gen %1): the noise boost x%2 paid off - new best %3 s time up - back to normal", m_Policy.m_iGeneration, m_fBoost, Rnd(m_fBestAvgT)), LogLevel.WARNING);
				m_fBoost = BOOST_START;
			}
			else if (m_iPhaseGen >= ASSESS_GENS)
			{
				m_fBoost = Math.Min(m_fBoost * BOOST_STEP, BOOST_MAX);
				StartBoost(true);
			}
		}
		return ran;
	}

	//! Boost the noise; fromBest: first go back to the best weights (the last boost found nothing better)
	protected void StartBoost(bool fromBest)
	{
		if (fromBest && m_Best && m_Best.m_aW.Count() == m_Policy.m_aW.Count())
		{
			for (int i = 0; i < m_Policy.m_aW.Count(); i++)
				m_Policy.m_aW[i] = m_Best.m_aW[i];
			for (int k = 0; k < m_Policy.m_aMean.Count() && k < m_Best.m_aMean.Count(); k++)
			{
				m_Policy.m_aMean[k] = m_Best.m_aMean[k];
				m_Policy.m_aM2[k] = m_Best.m_aM2[k];
			}
			m_Policy.m_fCount = m_Best.m_fCount;
			m_Policy.SaveAs(m_sMainPath);
			Print(string.Format("[ActiveRagdoll][train] ADAPTIVE (gen %1): the boost found nothing better - back to the BEST weights (gen %2: %3 s time up)", m_Policy.m_iGeneration, m_Best.m_iGeneration, Rnd(m_fBestAvgT)), LogLevel.WARNING);
		}
		m_iPhase = PHASE_BOOST;
		m_iPhaseGen = 0;
		m_fSigma = m_fBaseSigma * m_fBoost;
		m_aRecent.Clear();
		m_aRecentT.Clear();
		Print(string.Format("[ActiveRagdoll][train] ADAPTIVE (gen %1): %2 generations without beating %3 s time up - noise x%4 = %5 for %6 generations", m_Policy.m_iGeneration, m_iSinceBest, Rnd(m_fBestAvgT), m_fBoost, m_fSigma, BOOST_GENS), LogLevel.WARNING);
	}

	protected string BestPath(string tag)
	{
		string p = string.Format("%1", m_sMainPath);
		if (p.EndsWith(".txt"))
			p = p.Substring(0, p.Length() - 4);
		return p + BEST_TAG + "_shove" + m_iShoveLevel.ToString() + tag + ".txt";
	}

	float ShoveScale()
	{
		return Math.Pow(SHOVE_LEVEL_STEP, m_iShoveLevel);
	}

	//! mean time up of this generation's learning episodes (the m_aTimes before the control one)
	protected float avgTimeForCurriculum()
	{
		float t = 0;
		int n = 2 * m_iDirs;
		for (int k = 0; k < n; k++)
			t += m_aTimes[k];
		return t / Math.Max(n, 1);
	}

	//! Rigidity this generation, and the shove level it calls for
	protected void ShoveCurriculum(float avgT, float ctlT)
	{
		float jt = ARAG_BalanceReflex.s_fFlexTrunk;
		m_fFlexRatio = -1;
		if (jt > 0.000001)
			m_fFlexRatio = Math.Sqrt(ARAG_BalanceReflex.s_fFlexJoint / jt);
		m_fFlexRatioC = -1;
		if (ARAG_BalanceReflex.s_fFlexTrunkC > 0.000001)
			m_fFlexRatioC = Math.Sqrt(ARAG_BalanceReflex.s_fFlexJointC / ARAG_BalanceReflex.s_fFlexTrunkC);
		ARAG_BalanceReflex.s_fFlexJoint = 0;
		ARAG_BalanceReflex.s_fFlexTrunk = 0;
		ARAG_BalanceReflex.s_fFlexJointC = 0;
		ARAG_BalanceReflex.s_fFlexTrunkC = 0;
		if (!m_bShoves || !m_bShoveCurriculum)
			return;
		m_iSinceLevel++;
		m_iLevelGens++;
		if (m_fFlexRatio >= 0 && m_fFlexRatio < RIGID_RATIO)
			m_iRigidGens++;
		else
			m_iRigidGens = 0;
		if (avgT < ctlT)
			m_iWeakGens++;
		else
			m_iWeakGens = 0;
		if (m_iSinceLevel < LEVEL_HOLD)
			return;
		if (m_iRigidGens >= RIGID_GENS && m_iShoveLevel < SHOVE_LEVEL_MAX)
		{
			Print(string.Format("[ActiveRagdoll][train] STIFF ROUTE (gen %1): joints bend only %2 x as fast as the trunk turns (limp control %3; stiff below %4), %5 generations in a row, time up %6 s - shoves HARDER",
				m_Policy.m_iGeneration, Rnd(m_fFlexRatio), Rnd(m_fFlexRatioC), RIGID_RATIO, m_iRigidGens, Rnd(avgT)), LogLevel.WARNING);
			SetShoveLevel(m_iShoveLevel + 1);
		}
		else if (m_iWeakGens >= EASE_GENS && m_iShoveLevel > 0)
		{
			Print(string.Format("[ActiveRagdoll][train] SHOVES TOO HARD (gen %1): %2 generations up shorter than the limp control (now %3 s vs %4 s) - one level easier", m_Policy.m_iGeneration, m_iWeakGens, Rnd(avgT), Rnd(ctlT)), LogLevel.WARNING);
			SetShoveLevel(m_iShoveLevel - 1);
		}
	}

	//! New shove level: its own best (picked up if it has one), adaptive noise back to normal
	protected void SetShoveLevel(int level)
	{
		m_iShoveLevel = level;
		m_iSinceLevel = 0;
		m_iRigidGens = 0;
		m_iWeakGens = 0;
		m_Best = null;
		m_fBestAvg = -1e9;
		m_iSinceBest = 0;
		m_iPhase = PHASE_NORMAL;
		m_iPhaseGen = 0;
		m_fBoost = BOOST_START;
		m_fSigma = m_fBaseSigma;
		m_aRecent.Clear();
		m_aRecentT.Clear();
		m_fBestAvgT = 0;
		int fromLevel = m_iLevelGens;
		m_iLevelGens = 0;
		LoadBest(false, m_Policy.m_iObs, m_Policy.m_iAct);
		SaveShoveLevel();
		Print(string.Format("[ActiveRagdoll][train] SHOVE LEVEL %1 (gen %2, after %3 generations at the last): shoves %4-%5 m/s (x%6). New bests are counted per level, starting over",
			level, m_Policy.m_iGeneration, fromLevel, Rnd(SHOVE_DV_MIN * ShoveScale()), Rnd(SHOVE_DV_MAX * ShoveScale()), Rnd(ShoveScale())), LogLevel.WARNING);
	}

	protected string LevelPath()
	{
		string p = string.Format("%1", m_sMainPath);
		if (p.EndsWith(".txt"))
			p = p.Substring(0, p.Length() - 4);
		return p + BEST_TAG + "_shovelevel.txt";
	}

	protected void SaveShoveLevel()
	{
		FileHandle f = FileIO.OpenFile(LevelPath(), FileMode.WRITE);
		if (!f)
			return;
		f.WriteLine(m_iShoveLevel.ToString());
		f.Close();
	}

	//! Continuing: the saved shove level. Fresh: level 0.
	protected void LoadShoveLevel(bool fresh)
	{
		m_iShoveLevel = 0;
		if (!fresh && FileIO.FileExists(LevelPath()))
		{
			FileHandle f = FileIO.OpenFile(LevelPath(), FileMode.READ);
			if (f)
			{
				string line;
				if (f.ReadLine(line) >= 0)
				{
					int lv = line.Trim().ToInt();
					if (lv < 0)
						lv = 0;
					if (lv > SHOVE_LEVEL_MAX)
						lv = SHOVE_LEVEL_MAX;
					m_iShoveLevel = lv;
				}
				f.Close();
			}
		}
		SaveShoveLevel();
		Print(string.Format("[ActiveRagdoll][train] shove level %1 (x%2)", m_iShoveLevel, ShoveScale()), LogLevel.WARNING);
	}

	//! The best weights so far (m_fBestReturn of the copy holds its 5-generation mean return). The one it
	//! replaces is kept as _prev.
	protected void SaveBest(float avg, float avgTime)
	{
		float prevT = m_fBestAvgT;
		bool hadBest = m_fBestAvg > -1e8;
		if (m_Best)
			m_Best.SaveAs(BestPath("_prev"));
		else
			m_Best = new ARAG_BalancePolicy();
		m_Best.Init(m_Policy.m_iObs, m_Policy.m_iAct);
		for (int i = 0; i < m_Policy.m_aW.Count(); i++)
			m_Best.m_aW[i] = m_Policy.m_aW[i];
		for (int k = 0; k < m_Policy.m_aMean.Count(); k++)
		{
			m_Best.m_aMean[k] = m_Policy.m_aMean[k];
			m_Best.m_aM2[k] = m_Policy.m_aM2[k];
		}
		m_Best.m_fCount = m_Policy.m_fCount;
		m_Best.m_iGeneration = m_Policy.m_iGeneration;
		m_Best.m_fBestReturn = avg;
		string bestFile = BestPath("");
		bool ok = m_Best.SaveAs(bestFile);
		m_fBestAvg = avg;
		m_fBestAvgT = avgTime;
		string was = "first at this shove level";
		if (hadBest)
			was = string.Format("was %1 s", Rnd(prevT));
		Print(string.Format("[ActiveRagdoll][train] NEW BEST (shove level %1): time up %2 s averaged over gens %3-%4 (%5) | return %6 | saved %7",
			m_iShoveLevel, Rnd(avgTime), m_Policy.m_iGeneration - SMOOTH_GENS + 1, m_Policy.m_iGeneration, was, Rnd(avg), ok), LogLevel.WARNING);
	}

	//! Continuing: pick up the saved best and its score. Fresh: an old best is kept as _oldrun, not overwritten.
	protected void LoadBest(bool fresh, int nObs, int nAct)
	{
		ARAG_BalancePolicy b = new ARAG_BalancePolicy();
		if (!b.LoadFrom(BestPath(""), nObs, nAct, m_bNet))
			return;
		if (fresh)
		{
			string old = BestPath("_oldrun");
			b.SaveAs(old);
			Print("[ActiveRagdoll][train] fresh run: the previous best kept as " + old, LogLevel.WARNING);
			return;
		}
		m_Best = b;
		m_fBestAvg = b.m_fBestReturn;
		m_fBestAvgT = b.m_fBestReturn;	// (time up isn't stored; return is close to it - shown as an estimate)
		Print(string.Format("[ActiveRagdoll][train] best so far: 5-generation mean return %1 (generation %2)", m_fBestAvg, b.m_iGeneration), LogLevel.WARNING);
	}

	//! Rounded for the logs (2 decimals)
	static float Rnd(float x)
	{
		return Math.Round(x * 100) * 0.01;
	}

	//! Longest episode of this generation (learning episodes)
	protected float MaxTime()
	{
		float m = 0;
		for (int k = 0; k < 2 * m_iDirs && k < m_aTimes.Count(); k++)
			m = Math.Max(m, m_aTimes[k]);
		return m;
	}

	protected float BestOf(int d)
	{
		return Math.Max(m_aReturns[2 * d], m_aReturns[2 * d + 1]);
	}
}

//------------------------------------------------------------------------------------------------
//! One training soldier: taken over standing once, then episode after episode - reset to the start pose,
//! run one rollout until he falls or time is up, report, next. If his ragdoll breaks, the director
//! respawns him (m_bNeedSpawn).
//------------------------------------------------------------------------------------------------
class ARAG_BalanceWorker
{
	static const int SPAWNED = 0;
	static const int TAKING_OVER = 1;
	static const int IDLE = 2;
	static const int RUNNING = 3;
	static const float SPRING_RAMP = 0.25;	//!< s for the stance springs to reach full stiffness at the start of an episode
	static const float ASSIST_HOLD = 0.5;	//!< s held fully at the start of every episode
	static const float ASSIST_FADE = 1.5;	//!< s for the support to fade out (the muscles take the weight)

	int m_iIndex;
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	int m_iState;
	float m_fTimer;
	int m_iRollout = -1;
	ref ARAG_RagController m_Ctrl;
	bool m_bNeedSpawn;

	void ARAG_BalanceWorker(int index)
	{
		m_iIndex = index;
	}

	//! A freshly spawned soldier: take him over after his animation has settled
	void Begin(IEntity soldier)
	{
		m_Soldier = soldier;
		m_Rag = null;
		m_iState = SPAWNED;
		m_fTimer = 2.0;
		m_bNeedSpawn = false;
		m_iRollout = -1;
		m_Ctrl = null;
	}

	void Update(float dt, ARAG_BalanceTrainer trainer)
	{
		if (m_bNeedSpawn)
			return;
		if (!m_Soldier)
		{
			Broken(trainer);
			return;
		}
		if (m_iState == SPAWNED)
		{
			m_fTimer -= dt;
			if (m_fTimer > 0)
				return;
			ARAG_RagdollSettings.s_Behavior = new ARAG_PoseStanding();
			ARAG_TestDirectorEntity.ApplyStanceSprings(trainer.m_fStanceSprings);
			m_Rag = ARAG_RagdollEntity.ReplaceCharacter(m_Soldier, false, false);
			if (!m_Rag)
			{
				Broken(trainer);
				return;
			}
			m_Rag.m_bQuiet = true;
			// no harness: the stance springs ramp up quickly instead of snapping on
			m_Rag.StartSpringRamp(SPRING_RAMP);
			m_iState = TAKING_OVER;
			m_fTimer = 0.1;
			return;
		}
		if (!m_Rag || m_Rag.IsBroken())
		{
			Broken(trainer);
			return;
		}
		if (m_iState == TAKING_OVER)
		{
			if (!m_Rag.IsReady())
				return;
			m_fTimer -= dt;
			if (m_fTimer > 0)
				return;
			if (m_Rag.TakeSnapshot())
				m_iState = IDLE;
			return;
		}
		if (m_iState == IDLE)
		{
			int k;
			if (!trainer.NextRollout(k))
				return;
			m_iRollout = k;
			m_Ctrl = trainer.MakeController(k);
			float stKnee;
			float stHip;
			float stSpine;
			if (trainer.StartStance(k, stKnee, stHip, stSpine))
				m_Rag.ResetToRandomStance(stKnee, stHip, stSpine);
			else
				m_Rag.ResetToSnapshot();
			float svAng;
			float svSpeed;
			if (trainer.StartVelocity(k, svAng, svSpeed) && m_Rag.SetStartVelocity(svAng, svSpeed))
			{
				ARAG_BalanceReflex.s_fShoveSum += svSpeed;
				ARAG_BalanceReflex.s_iShoves++;
			}
			m_Rag.StartSpringRamp(SPRING_RAMP);
			m_Rag.m_Controller = m_Ctrl;
			m_iState = RUNNING;
			return;
		}
		if (m_iState == RUNNING && m_Ctrl.IsDone())
		{
			trainer.Report(m_iRollout, m_Ctrl.GetReturn(), m_Ctrl.GetTime(), m_Ctrl.GetSteps());
			m_Rag.m_Controller = null;
			m_Ctrl = null;
			m_iRollout = -1;
			m_iState = IDLE;
		}
	}

	protected void Broken(ARAG_BalanceTrainer trainer)
	{
		if (m_iRollout >= 0)
			trainer.Requeue(m_iRollout);
		m_iRollout = -1;
		m_Ctrl = null;
		m_bNeedSpawn = true;
		Print(string.Format("[ActiveRagdoll][train] worker %1 broke: respawning", m_iIndex), LogLevel.WARNING);
	}
}
