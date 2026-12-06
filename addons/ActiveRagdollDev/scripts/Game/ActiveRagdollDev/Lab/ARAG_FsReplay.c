//------------------------------------------------------------------------------------------------
//! EVAL REPLAY (JITTER LAB "fsreplay", game_eval.py): the student's TRAINING EVAL run again in the game - the
//! same start states (a clip frame at cruising speed, every joint and velocity), the same friction, the same
//! command stream decision by decision (the character's yaw, velocity, turn rate, stance; the commanded path),
//! the same fall rules and success rule. Our solver (ARAG_FsRagdoll) and the game's student net code
//! (ARAG_FsStudentPolicy) run it; Python ran the same runs on the GPU. game_eval.py compares the two.
//!
//!   cases file  (game_eval.py)   "fsreplay 1 cases .. sub .. h .. ep_len .. drift_tol .. fall_pelvis .. fall_head .. contact_n .."
//!                                per case: "case i name mu decisions", "root ..", "j ..." per joint, "start ..", "d ..." per decision, "end"
//!   out_N.csv   per decision:    case, k, t, centre of mass (local), commanded path, pelvis / head height, touch, fell
//!   io_N.csv    first decisions: case, k, "obs" / "act", the values (the net's inputs and outputs)
//!   sum_N.txt   per case:        name, alive, held s, drift at the end, success
//!
//! Job keys: cases (path), policy (net file), frames (0 = as the game: the inputs from the link frames a step old,
//! none before the first decision; 1 = fresh frames each decision, as the training), start (0 = the game's first
//! decision: root velocity, turn rate 0; 1 = the training's), ground (0 = flat plane, as the training; 1 = the
//! terrain here), parallel (cases at once), budget_ms (solver time per frame), io_k (decisions with inputs logged).
//------------------------------------------------------------------------------------------------
class ARAG_FsReplayCase
{
	int m_iIdx;
	string m_sName;
	float m_fMu;
	int m_iD;					//!< decisions
	float m_Rq[4];
	vector m_vRp;
	vector m_vRw;
	vector m_vRv;
	ref array<int> m_aJl = {};		//!< per joint: link index
	ref array<float> m_aJs = {};		//!< per joint: q w x y z (ball) or angle (hinge, then 0 0 0), then qd x y z
	vector m_vVcom0;
	float m_fWyaw0;
	ref array<float> m_aCmd = {};	//!< per decision CMD_N floats
	// run
	ref ARAG_FsRagdoll m_Fs;
	ref ARAG_FsStudentPolicy m_Pol;
	int m_iK;					//!< decisions done
	bool m_bAlive = true;
	bool m_bDone;
	vector m_vPdes;
	float m_fDrift;
	float m_fHeld;
	int m_iSlot;
	float m_fAcc;				//!< real time owed (s)
}

class ARAG_FsReplay
{
	static const int CMD_N = 11;	//!< yaw, goal v (world) x y z, turn rate, stance, path v (world) x y z, clip pelvis y, clip head y
	protected ARAG_TestDirectorEntity m_Dir;
	protected ref array<string> m_aModel = {};
	protected ref array<ref ARAG_FsReplayCase> m_aCases = {};
	protected ref array<ref ARAG_FsReplayCase> m_aActive = {};
	protected int m_iNext;
	protected string m_sPolicy;
	protected bool m_bFresh;
	protected bool m_bStartTrain;
	protected bool m_bTerrain;
	protected int m_iParallel = 3;
	protected bool m_bShow = true;		//!< soldiers show the runs (posed from them), the test camera on them
	protected bool m_bRealtime = true;	//!< one decision per 1/30 s per run (watchable); off = as fast as the budget allows
	protected ref array<IEntity> m_aPupSoldier = {};
	protected ref array<ARAG_RagdollEntity> m_aPup = {};
	protected ref array<int> m_aPupState = {};	//!< 0 spawned, 1 taken over, 2 ready (frozen), 3 none
	protected float m_fPupT;
	protected int m_iBudget = 12;
	protected int m_iIoK = 4;
	protected int m_iSub = 2;
	protected float m_fH = 1.0 / 60.0;
	protected float m_fEpLen = 12;
	protected float m_fDriftTol = 0.5;
	protected float m_fFallPelvis = 0.3;
	protected float m_fFallHead = 0.35;
	protected float m_fContactN = 5;
	protected vector m_vBase;
	protected vector m_vSide;
	protected ref FileHandle m_Out;
	protected ref FileHandle m_Io;
	protected ref FileHandle m_Sum;
	protected int m_iOk;
	protected int m_iRuns;
	protected int m_iHead = -1;
	string m_sErr = "";
	string m_sResult = "";

	protected static int B(bool b)
	{
		if (b)
			return 1;
		return 0;
	}

	protected static vector V3(array<string> t, int i)
	{
		return Vector(t[i].ToFloat(), t[i + 1].ToFloat(), t[i + 2].ToFloat());
	}

	bool Start(ARAG_TestDirectorEntity dir, string casesPath, string policy, string outDir, int jobId, bool fresh, bool startTrain, bool terrain, int parallel, int budgetMs, int ioK, bool show, bool realtime)
	{
		m_Dir = dir;
		m_bShow = show;
		m_bRealtime = realtime;
		m_sPolicy = ARAG_RagdollSettings.Resolve(policy);
		m_bFresh = fresh;
		m_bStartTrain = startTrain;
		m_bTerrain = terrain;
		m_iParallel = Math.Max(parallel, 1);
		m_iBudget = Math.Max(budgetMs, 2);
		m_iIoK = ioK;
		// the reference model's lines (built once per case)
		FileHandle mf = FileIO.OpenFile(ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.RefFile()), FileMode.READ);
		if (!mf)
		{
			m_sErr = "no reference model " + ARAG_RagdollSettings.RefFile();
			return false;
		}
		string line;
		while (mf.ReadLine(line) >= 0)
			m_aModel.Insert(line);
		mf.Close();
		if (!ReadCases(casesPath))
			return false;
		// on the test course, where FATE DESIGN plays (clear ground), the slots across it
		if (!ARAG_TestCourse.Exists())
			ARAG_TestCourse.Build(dir);
		m_vSide = ARAG_TestCourse.s_vRight;
		m_vBase = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vFwd * 6;
		if (m_bShow)
			SpawnPuppets();
		m_Out = FileIO.OpenFile(outDir + string.Format("replay_out_%1.csv", jobId), FileMode.WRITE);
		m_Io = FileIO.OpenFile(outDir + string.Format("replay_io_%1.csv", jobId), FileMode.WRITE);
		m_Sum = FileIO.OpenFile(outDir + string.Format("replay_sum_%1.txt", jobId), FileMode.WRITE);
		if (!m_Out || !m_Io || !m_Sum)
		{
			m_sErr = "could not open the output files";
			return false;
		}
		m_Out.Write("case,k,t,cmx,cmy,cmz,pdx,pdz,pelvis_y,head_y,touch,fell,drift\n");
		m_Io.Write("case,k,kind,values\n");
		m_Sum.Write(string.Format("# fsreplay policy %1 frames %2 start %3 ground %4\n", policy, B(fresh), B(startTrain), B(terrain)));
		Print(string.Format("[ActiveRagdoll][lab] EVAL REPLAY: %1 runs of %2 (frames %3, start %4, ground %5), %6 at once", m_aCases.Count(), policy, B(fresh), B(startTrain), B(terrain), m_iParallel), LogLevel.WARNING);
		return true;
	}

	protected bool ReadCases(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
		{
			m_sErr = "no cases file " + path;
			return false;
		}
		string line;
		ARAG_FsReplayCase c;
		while (f.ReadLine(line) >= 0)
		{
			array<string> t = {};
			line.Split(" ", t, true);
			if (t.IsEmpty())
				continue;
			string k = t[0];
			if (k == "fsreplay")
			{
				for (int i = 2; i + 1 < t.Count(); i += 2)
				{
					float v = t[i + 1].ToFloat();
					if (t[i] == "sub")
						m_iSub = v;
					else if (t[i] == "h")
						m_fH = v;
					else if (t[i] == "ep_len")
						m_fEpLen = v;
					else if (t[i] == "drift_tol")
						m_fDriftTol = v;
					else if (t[i] == "fall_pelvis")
						m_fFallPelvis = v;
					else if (t[i] == "fall_head")
						m_fFallHead = v;
					else if (t[i] == "contact_n")
						m_fContactN = v;
				}
			}
			else if (k == "case" && t.Count() >= 5)
			{
				c = new ARAG_FsReplayCase();
				c.m_iIdx = t[1].ToInt();
				c.m_sName = t[2];
				c.m_fMu = t[3].ToFloat();
				c.m_iD = t[4].ToInt();
			}
			else if (k == "root" && c && t.Count() >= 14)
			{
				for (int q = 0; q < 4; q++)
					c.m_Rq[q] = t[1 + q].ToFloat();
				c.m_vRp = V3(t, 5);
				c.m_vRw = V3(t, 8);
				c.m_vRv = V3(t, 11);
			}
			else if (k == "j" && c && t.Count() >= 9)
			{
				c.m_aJl.Insert(t[1].ToInt());
				for (int a = 2; a < 9; a++)
					c.m_aJs.Insert(t[a].ToFloat());
			}
			else if (k == "start" && c && t.Count() >= 5)
			{
				c.m_vVcom0 = V3(t, 1);
				c.m_fWyaw0 = t[4].ToFloat();
			}
			else if (k == "d" && c && t.Count() >= CMD_N + 1)
			{
				for (int d = 1; d <= CMD_N; d++)
					c.m_aCmd.Insert(t[d].ToFloat());
			}
			else if (k == "end" && c)
			{
				c.m_iD = Math.Min(c.m_iD, c.m_aCmd.Count() / CMD_N);
				m_aCases.Insert(c);
				c = null;
			}
		}
		f.Close();
		if (m_aCases.IsEmpty())
		{
			m_sErr = "no cases in " + path;
			return false;
		}
		return true;
	}

	//! our solver on the reference model, as the game's take-over builds it (ARAG_RagdollEntity.StartFsFromRef)
	protected ARAG_FsRagdoll BuildModel(vector at)
	{
		ARAG_FsRagdoll fs = new ARAG_FsRagdoll();
		float skin = 0.003;
		foreach (string line : m_aModel)
		{
			array<string> t = {};
			line.Split(" ", t, true);
			if (t.IsEmpty())
				continue;
			string kind = t[0];
			if (kind == "fsmodel")
			{
				for (int k = 1; k + 1 < t.Count(); k++)
				{
					if (t[k] == "skin")
						skin = t[k + 1].ToFloat();
				}
			}
			else if (kind == "link" && t.Count() >= 45)
			{
				vector rr[3];
				rr[0] = V3(t, 11);
				rr[1] = V3(t, 14);
				rr[2] = V3(t, 17);
				vector ic[3];
				ic[0] = V3(t, 24);
				ic[1] = V3(t, 27);
				ic[2] = V3(t, 30);
				vector R[3];
				R[0] = V3(t, 33);
				R[1] = V3(t, 36);
				R[2] = V3(t, 39);
				fs.AddLink(t[2], t[3].ToInt(), t[4].ToInt(), V3(t, 8), rr, V3(t, 20), t[23].ToFloat(), ic, V3(t, 5), R, V3(t, 42));
			}
			else if (kind == "sphere" && t.Count() >= 6)
				fs.AddSphere(t[1].ToInt(), V3(t, 2), t[5].ToFloat());
			else if (kind == "limit" && t.Count() >= 8)
			{
				ARAG_FsLink ll = fs.m_aL[t[1].ToInt()];
				ll.m_bLim = true;
				ll.m_vLo = V3(t, 2);
				ll.m_vHi = V3(t, 5);
			}
		}
		if (ARAG_RagdollSettings.s_bAnatJoints)
			fs.LoadJoints(ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.JointsFile()));
		vector origin = at;
		origin[1] = GetGame().GetWorld().GetSurfaceY(at[0], at[2]);
		fs.Finalise(origin, skin);
		if (!m_bTerrain)
		{
			fs.m_bTerrain = false;
			fs.m_bFlat = true;
		}
		return fs;
	}

	protected bool Begin(ARAG_FsReplayCase c, int slot)
	{
		c.m_iSlot = slot;
		ARAG_FsRagdoll fs = BuildModel(SlotPos(slot));
		c.m_fAcc = 0;
		fs.m_fMu = c.m_fMu;
		fs.m_fH = m_fH;
		// the start state: the clip frame (python's TrackEnv.reset, x / z moved to here)
		fs.SetRoot(c.m_Rq, c.m_vRp);
		ARAG_FsLink root = fs.m_aL[0];
		root.m_vQd = c.m_vRw;
		root.m_vQdL = c.m_vRv;
		for (int j = 0; j < c.m_aJl.Count(); j++)
		{
			ARAG_FsLink l = fs.m_aL[c.m_aJl[j]];
			int o = j * 7;
			if (l.m_iType == 1)
			{
				for (int q = 0; q < 4; q++)
				{
					l.m_Q[q] = c.m_aJs[o + q];
					l.m_Qt[q] = c.m_aJs[o + q];
				}
				l.m_vQd = Vector(c.m_aJs[o + 4], c.m_aJs[o + 5], c.m_aJs[o + 6]);
			}
			else if (l.m_iType == 2)
			{
				l.m_fAng = c.m_aJs[o];
				l.m_fAngT = c.m_aJs[o];
				l.m_vQd = Vector(c.m_aJs[o + 4], 0, 0);
			}
		}
		ARAG_FsStudentPolicy pol = new ARAG_FsStudentPolicy();
		if (!pol.Load(m_sPolicy, fs))
		{
			m_sErr = "the student net did not load: " + m_sPolicy;
			return false;
		}
		pol.m_bFeed = true;
		pol.m_bFeedStart = m_bStartTrain;
		pol.m_vFeedVcom = c.m_vVcom0;
		pol.m_fFeedWyaw = c.m_fWyaw0;
		pol.m_bKeepIo = m_iIoK > 0;
		c.m_Fs = fs;
		c.m_Pol = pol;
		c.m_iK = 0;
		for (int h = 0; h < fs.m_aL.Count(); h++)
		{
			if (fs.m_aL[h].m_sName == "head")
				m_iHead = h;
		}
		// the commanded path starts at his centre of mass (current frames; the policy's own frames stay as the game's)
		float py0;
		float hy0;
		c.m_vPdes = MeasureCom(c, py0, hy0);
		return true;
	}

	//! his centre of mass from the CURRENT state (the link frames restored after: the game's policy sees its own)
	protected vector MeasureCom(ARAG_FsReplayCase c, out float pelvisY, out float headY)
	{
		ARAG_FsRagdoll fs = c.m_Fs;
		int n = fs.m_aL.Count();
		array<vector> keep = {};
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			keep.Insert(l.m_R[0]);
			keep.Insert(l.m_R[1]);
			keep.Insert(l.m_R[2]);
			keep.Insert(l.m_vP);
		}
		fs.Kinematics();
		vector s = vector.Zero;
		float m = 0;
		for (int i = 0; i < n; i++)
		{
			s = s + fs.ComLocal(i) * fs.m_aL[i].m_fMass;
			m += fs.m_aL[i].m_fMass;
		}
		vector rp = fs.m_aL[0].m_vP;
		pelvisY = rp[1];
		if (m_iHead >= 0)
		{
			vector hc = fs.ComLocal(m_iHead);
			headY = hc[1];
		}
		if (!m_bFresh)
		{
			for (int r = 0; r < n; r++)
			{
				ARAG_FsLink lr = fs.m_aL[r];
				lr.m_R[0] = keep[r * 4];
				lr.m_R[1] = keep[r * 4 + 1];
				lr.m_R[2] = keep[r * 4 + 2];
				lr.m_vP = keep[r * 4 + 3];
			}
		}
		return s / Math.Max(m, 0.001);
	}

	//! one decision of one case: its commands, the net, SUB solver steps, the fall / success rules
	protected void Decide(ARAG_FsReplayCase c)
	{
		ARAG_FsRagdoll fs = c.m_Fs;
		ARAG_FsStudentPolicy pol = c.m_Pol;
		int o = c.m_iK * CMD_N;
		float dt = m_fH * m_iSub;
		pol.SetCharacterYaw(c.m_aCmd[o]);
		pol.m_vGoalW = Vector(c.m_aCmd[o + 1], c.m_aCmd[o + 2], c.m_aCmd[o + 3]);
		pol.m_fCharW = c.m_aCmd[o + 4];
		pol.m_fStance = c.m_aCmd[o + 5];
		pol.m_vFeedPdesV = Vector(c.m_aCmd[o + 6], c.m_aCmd[o + 7], c.m_aCmd[o + 8]);
		if (m_bFresh)
			fs.Kinematics();
		for (int s = 0; s < m_iSub; s++)
		{
			pol.Act(fs);
			if (s == 0 && c.m_iK < m_iIoK)
			{
				WriteIo(c, "obs", pol.m_aLastObs);
				WriteIo(c, "act", pol.m_aLastAct);
			}
			fs.Step();
		}
		c.m_iK++;
		c.m_vPdes = c.m_vPdes + pol.m_vFeedPdesV * dt;
		float py;
		float hy;
		vector cm = MeasureCom(c, py, hy);
		bool touch = false;
		for (int i = 0; i < fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = fs.m_aL[i];
			if (l.m_sName != "footL" && l.m_sName != "footR" && l.m_fFn > m_fContactN)
				touch = true;
		}
		vector dp = cm - c.m_vPdes;
		dp[1] = 0;
		c.m_fDrift = dp.Length();
		bool bad = !(cm[0] == cm[0]) || Math.AbsFloat(cm[1]) > 1000;
		bool fell = bad || touch || py - c.m_aCmd[o + 9] < -m_fFallPelvis || hy - c.m_aCmd[o + 10] < -m_fFallHead;
		if (bad)
			c.m_fDrift = 10;
		float t = c.m_iK * dt;
		m_Out.Write(string.Format("%1,%2,%3,%4,%5,%6,%7,%8,%9,", c.m_iIdx, c.m_iK, t, cm[0], cm[1], cm[2], c.m_vPdes[0], c.m_vPdes[2], py));
		m_Out.Write(string.Format("%1,%2,%3,%4\n", hy, B(touch), B(fell), c.m_fDrift));
		c.m_fHeld = t;
		if (fell)
		{
			c.m_bAlive = false;
			c.m_bDone = true;
		}
		else if (t >= m_fEpLen - 1e-4 || c.m_iK >= c.m_iD)
			c.m_bDone = true;
		if (ARAG_RagdollSettings.s_bDebugDraw)
			fs.Draw();
	}

	protected void WriteIo(ARAG_FsReplayCase c, string kind, array<float> v)
	{
		string row = string.Format("%1,%2,%3,", c.m_iIdx, c.m_iK, kind);
		for (int i = 0; i < v.Count(); i++)
		{
			if (i > 0)
				row += " ";
			row += v[i].ToString();
		}
		m_Io.Write(row + "\n");
	}

	protected void Close(ARAG_FsReplayCase c)
	{
		bool ok = c.m_bAlive && c.m_fDrift <= m_fDriftTol;
		m_iRuns++;
		if (ok)
			m_iOk++;
		m_Sum.Write(string.Format("%1 %2 alive %3 held %4 drift %5 success %6\n", c.m_iIdx, c.m_sName, B(c.m_bAlive), c.m_fHeld, c.m_fDrift, B(ok)));
		c.m_Fs = null;
		c.m_Pol = null;
		c.m_aCmd.Clear();
	}

	// -- SEEING IT: one soldier per slot, taken over and frozen (as PLAYBACK); his link frames are set from the run -----
	protected void SpawnPuppets()
	{
		for (int s = 0; s < m_iParallel; s++)
		{
			m_aPupSoldier.Insert(m_Dir.TestSpawnAt(SlotPos(s), ARAG_TestCourse.s_vFwd));
			m_aPup.Insert(null);
			m_aPupState.Insert(0);
		}
	}

	//! the slots side by side across the course, 2.5 m apart
	protected vector SlotPos(int slot)
	{
		vector p = m_vBase + m_vSide * (2.5 * (slot - 0.5 * (m_iParallel - 1)));
		p[1] = GetGame().GetWorld().GetSurfaceY(p[0], p[2]);
		return p;
	}

	//! true when every puppet is ready (or given up on)
	protected bool PuppetsReady(float dt)
	{
		m_fPupT += dt;
		bool all = true;
		for (int s = 0; s < m_aPupState.Count(); s++)
		{
			int st = m_aPupState[s];
			if (st >= 2)
				continue;
			if (m_fPupT > 15)
			{
				m_aPupState[s] = 3;		// never came: that slot runs unseen
				continue;
			}
			all = false;
			if (st == 0 && m_fPupT > 1.0 && m_aPupSoldier[s])
			{
				ARAG_RagdollEntity rag = ARAG_RagdollEntity.ReplaceCharacter(m_aPupSoldier[s], false, false);
				if (!rag)
				{
					m_aPupState[s] = 3;
					continue;
				}
				rag.m_bQuiet = true;
				rag.m_bFsBalance = false;
				rag.m_bFate = false;
				rag.m_sTag = string.Format("replay%1", s);
				m_aPup[s] = rag;
				m_aPupState[s] = 1;
			}
			else if (st == 1)
			{
				ARAG_RagdollEntity r = m_aPup[s];
				if (!r || !r.IsReady())
					continue;
				if (!r.m_Fs && !r.StartFeatherstone(0))
				{
					m_aPupState[s] = 3;
					continue;
				}
				r.m_bFsFrozen = true;
				m_aPupState[s] = 2;
			}
		}
		return all;
	}

	//! the slot's soldier in this run's pose (current frames; the policy's own stay as they were in "game" mode)
	protected void PosePuppet(ARAG_FsReplayCase c)
	{
		if (c.m_iSlot >= m_aPup.Count() || m_aPupState[c.m_iSlot] != 2)
			return;
		ARAG_RagdollEntity rag = m_aPup[c.m_iSlot];
		if (!rag || !rag.m_Fs || !c.m_Fs)
			return;
		ARAG_FsRagdoll fs = c.m_Fs;
		ARAG_FsRagdoll pf = rag.m_Fs;
		int n = Math.Min(fs.m_aL.Count(), pf.m_aL.Count());
		array<vector> keep = {};
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			keep.Insert(l.m_R[0]);
			keep.Insert(l.m_R[1]);
			keep.Insert(l.m_R[2]);
			keep.Insert(l.m_vP);
		}
		fs.Kinematics();
		vector shift = fs.m_vOrigin - pf.m_vOrigin;
		for (int i = 0; i < n; i++)
		{
			ARAG_FsLink src = fs.m_aL[i];
			ARAG_FsLink dst = pf.m_aL[i];
			ARAG_FsRagdoll.Copy3(src.m_R, dst.m_R);
			dst.m_vP = src.m_vP + shift;
		}
		if (!m_bFresh)
		{
			for (int r2 = 0; r2 < fs.m_aL.Count(); r2++)
			{
				ARAG_FsLink lr = fs.m_aL[r2];
				lr.m_R[0] = keep[r2 * 4];
				lr.m_R[1] = keep[r2 * 4 + 1];
				lr.m_R[2] = keep[r2 * 4 + 2];
				lr.m_vP = keep[r2 * 4 + 3];
			}
		}
		rag.FsPoseBodies();
	}

	//! the camera on the runs (the test suite's camera)
	protected void Camera()
	{
		vector s = vector.Zero;
		int k = 0;
		float spread = 0;
		foreach (ARAG_FsReplayCase c : m_aActive)
		{
			if (!c.m_Fs)
				continue;
			s = s + c.m_Fs.ComWorld(0);
			k++;
		}
		if (k == 0)
			return;
		s = s / k;
		foreach (ARAG_FsReplayCase c2 : m_aActive)
		{
			if (c2.m_Fs)
				spread = Math.Max(spread, vector.Distance(c2.m_Fs.ComWorld(0), s));
		}
		ARAG_DirectorCam.FocusOn(s, Math.Max(6, 2.2 * spread + 4));
	}

	void Clear()
	{
		foreach (ARAG_RagdollEntity rag : m_aPup)
		{
			if (rag)
				SCR_EntityHelper.DeleteEntityAndChildren(rag);
		}
		foreach (IEntity so : m_aPupSoldier)
		{
			if (so)
				SCR_EntityHelper.DeleteEntityAndChildren(so);
		}
		m_aPup.Clear();
		m_aPupSoldier.Clear();
		m_aPupState.Clear();
	}

	//! true when every case is done
	bool Update(float dt)
	{
		if (!m_sErr.IsEmpty())
			return true;
		if (m_bShow && !PuppetsReady(dt))
		{
			ARAG_DirectorCam.FocusOn(m_vBase + Vector(0, 0.9, 0), 9);
			return false;
		}
		// fill the free slots
		while (m_aActive.Count() < m_iParallel && m_iNext < m_aCases.Count())
		{
			int slot = 0;
			bool used = true;
			while (used)
			{
				used = false;
				foreach (ARAG_FsReplayCase a : m_aActive)
				{
					if (a.m_iSlot == slot)
						used = true;
				}
				if (used)
					slot++;
			}
			ARAG_FsReplayCase c = m_aCases[m_iNext];
			m_iNext++;
			if (!Begin(c, slot))
			{
				Finish();
				return true;
			}
			m_aActive.Insert(c);
		}
		// decisions round the active runs: in REAL TIME (one per 1/30 s each, so it can be watched), else as many as
		// this frame's budget allows
		float dec = m_fH * m_iSub;
		foreach (ARAG_FsReplayCase ra : m_aActive)
			ra.m_fAcc = Math.Min(ra.m_fAcc + dt, 0.25);
		int t0 = System.GetTickCount();
		bool any = true;
		while (any && System.GetTickCount(t0) < m_iBudget)
		{
			any = false;
			foreach (ARAG_FsReplayCase r : m_aActive)
			{
				if (r.m_bDone)
					continue;
				if (m_bRealtime)
				{
					if (r.m_fAcc < dec)
						continue;
					r.m_fAcc -= dec;
				}
				Decide(r);
				any = true;
			}
		}
		if (m_bShow)
		{
			foreach (ARAG_FsReplayCase rp : m_aActive)
				PosePuppet(rp);
			Camera();
		}
		for (int i = m_aActive.Count() - 1; i >= 0; i--)
		{
			if (m_aActive[i].m_bDone)
			{
				Close(m_aActive[i]);
				m_aActive.Remove(i);
			}
		}
		if (m_aActive.IsEmpty() && m_iNext >= m_aCases.Count())
		{
			Finish();
			return true;
		}
		return false;
	}

	protected void Finish()
	{
		m_sResult = string.Format("replay %1 of %2 runs succeeded %3", m_iOk, m_iRuns, m_sErr);
		if (m_Out)
			m_Out.Close();
		if (m_Io)
			m_Io.Close();
		if (m_Sum)
		{
			m_Sum.Write("# " + m_sResult + "\n");
			m_Sum.Close();
		}
		m_Out = null;
		m_Io = null;
		m_Sum = null;
		m_aActive.Clear();
		Clear();
	}
}
