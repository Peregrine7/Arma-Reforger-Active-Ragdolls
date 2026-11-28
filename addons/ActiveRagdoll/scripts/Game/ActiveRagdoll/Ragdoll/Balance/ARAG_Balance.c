//------------------------------------------------------------------------------------------------
//! BALANCE (machine learning): a learned layer on top of the Standing pose. Every frame it reads the
//! body's state (observations), and a LINEAR POLICY turns that into small corrections to the leg and trunk
//! joint targets (actions). The muscles then pull toward the corrected pose as usual.
//! Trained in-engine by ARAG_BalanceTrainer (augmented random search), saved to ARAG_BalancePolicy.PATH.
//------------------------------------------------------------------------------------------------

//! Base of per-ragdoll controllers (ARAG_RagdollEntity.m_Controller)
class ARAG_RagController
{
	//! Once per frame, before the muscles read their targets
	void Update(ARAG_RagdollEntity rag, float dt)
	{
	}

	//! Offset (deg: flex, abd, twist) added to this ACTIVE joint's target
	vector JointOffset(ARAG_RagJoint j)
	{
		return vector.Zero;
	}

	// episode controllers (training): finished, score, seconds scored
	bool IsDone()
	{
		return false;
	}

	float GetReturn()
	{
		return 0;
	}

	float GetTime()
	{
		return 0;
	}

	int GetSteps()
	{
		return 0;
	}

	//! Free this joint from its engine spring (e.g. a swinging leg)
	bool JointSpringOff(ARAG_RagJoint j)
	{
		return false;
	}

	//! Drive this joint with its motor too (fast, strong tracking on top of the muscles)
	bool JointMotor(ARAG_RagJoint j)
	{
		return false;
	}

	//! Muscle strength (0..1) for this ACTIVE joint; level = what the pose asks
	float JointLevel(ARAG_RagJoint j, float level)
	{
		return level;
	}

	//! This muscle's DIRECT contraction (0..1, on top of its servo); drive = what the behaviour asks
	float MuscleDrive(ARAG_Muscle mu, float drive)
	{
		return drive;
	}
}

//------------------------------------------------------------------------------------------------
//! What the policy sees and what it may move. All directions in the HEADING frame: x = the pelvis' right
//! (flattened), y = world up, z = forward - so the policy is the same whichever way he faces.
//------------------------------------------------------------------------------------------------
class ARAG_BalanceIO
{
	//! ACTIONS: joint, axis (0 flex, 1 abd), max correction (deg)
	static ref array<string> s_aJoint;
	static ref array<int> s_aAxis;
	static ref array<float> s_aMax;

	static void Init()
	{
		if (s_aJoint)
			return;
		s_aJoint = {};
		s_aAxis = {};
		s_aMax = {};
		Add("hipL", 0, 30);
		Add("hipL", 1, 20);
		Add("hipR", 0, 30);
		Add("hipR", 1, 20);
		Add("kneeL", 0, 30);
		Add("kneeR", 0, 30);
		Add("ankleL", 0, 20);
		Add("ankleL", 1, 10);
		Add("ankleR", 0, 20);
		Add("ankleR", 1, 10);
		Add("spineLow", 0, 15);
		Add("spineLow", 1, 15);
	}

	protected static void Add(string joint, int axis, float maxDeg)
	{
		s_aJoint.Insert(joint);
		s_aAxis.Insert(axis);
		s_aMax.Insert(maxDeg);
	}

	static int ActionCount()
	{
		Init();
		return s_aJoint.Count();
	}

	//! OBSERVATIONS: COM vs feet (3), COM velocity (3), pelvis up (3), chest up (3), pelvis spin (3),
	//! foot contacts (2), every action joint-axis angle (rad) and its rate (rad/s), then a constant 1 (bias)
	static int ObsCount()
	{
		return 17 + 2 * ActionCount() + 1;
	}

	//! Fills obs; prevAngles (per action, rad) is read and updated for the rates. False if not readable.
	static bool Observe(ARAG_RagdollEntity rag, array<float> obs, array<float> prevAngles, float dt, out float comOff, out float headH, out float pelvisH)
	{
		Init();
		obs.Clear();
		comOff = 0;
		headH = 0;
		pelvisH = 0;
		array<ref ARAG_RagBody> bodies = rag.GetBodies();
		int ip = rag.FindBodyIndex("pelvis");
		int ic = rag.FindBodyIndex("chest");
		int ih = rag.FindBodyIndex("head");
		int ifl = rag.FindBodyIndex("footL");
		int ifr = rag.FindBodyIndex("footR");
		if (ip < 0 || ic < 0 || ih < 0 || ifl < 0 || ifr < 0)
			return false;
		ARAG_RagBody pelvis = bodies[ip];
		vector right = pelvis.m_vAx0;
		right[1] = 0;
		if (right.LengthSq() < 0.0001)
			right = vector.Right;
		right.Normalize();
		vector up = vector.Up;
		vector fwd = ARAG_RagdollEntity.Cross(right, up);

		float M = 0;
		vector com = vector.Zero;
		vector vcom = vector.Zero;
		foreach (ARAG_RagBody b : bodies)
		{
			M += b.m_fMass;
			com = com + b.m_vPos * b.m_fMass;
			vcom = vcom + b.m_vVel * b.m_fMass;
		}
		if (M <= 0)
			return false;
		com = com * (1 / M);
		vcom = vcom * (1 / M);
		vector feet = (rag.FootPos(ifl) + rag.FootPos(ifr)) * 0.5;
		vector rel = com - feet;
		vector flat = rel;
		flat[1] = 0;
		comOff = flat.Length();
		headH = bodies[ih].m_vPos[1] - feet[1];
		pelvisH = pelvis.m_vPos[1] - feet[1];

		AddVec(obs, rel, right, up, fwd);
		AddVec(obs, vcom, right, up, fwd);
		AddVec(obs, pelvis.m_vAx1, right, up, fwd);
		AddVec(obs, bodies[ic].m_vAx1, right, up, fwd);
		AddVec(obs, pelvis.m_vOmega, right, up, fwd);
		obs.Insert(Bool01(rag.OnGround(ifl)));
		obs.Insert(Bool01(rag.OnGround(ifr)));

		bool first = prevAngles.Count() != s_aJoint.Count();
		if (first)
		{
			prevAngles.Clear();
			for (int k = 0; k < s_aJoint.Count(); k++)
				prevAngles.Insert(0);
		}
		for (int i = 0; i < s_aJoint.Count(); i++)
		{
			ARAG_RagJoint j = rag.FindJointByName(s_aJoint[i]);
			float a = 0;
			if (j)
			{
				if (s_aAxis[i] == 0)
					a = j.Flex() * Math.DEG2RAD;
				else
					a = j.Abd() * Math.DEG2RAD;
			}
			float rate = 0;
			if (!first && dt > 0.0001)
				rate = (a - prevAngles[i]) / dt;
			prevAngles[i] = a;
			obs.Insert(a);
			obs.Insert(rate);
		}
		obs.Insert(1);
		return true;
	}

	protected static void AddVec(array<float> obs, vector v, vector right, vector up, vector fwd)
	{
		obs.Insert(vector.Dot(v, right));
		obs.Insert(vector.Dot(v, up));
		obs.Insert(vector.Dot(v, fwd));
	}

	protected static float Bool01(bool b)
	{
		if (b)
			return 1;
		return 0;
	}
}

//------------------------------------------------------------------------------------------------
//! LINEAR POLICY: action_i = max_i * tanh( sum_k W[i][k] * normalised obs_k ). The observation normaliser
//! (running mean / variance of everything seen in training) puts every input on the same scale.
//------------------------------------------------------------------------------------------------
class ARAG_BalancePolicy
{
	static const string PATH = "$profile:ARAG_BalancePolicy.txt";
	string m_sPath = PATH;		//!< where this policy is saved / loaded
	static const float STD_MIN = 0.01;

	int m_iObs;
	int m_iAct;
	ref array<float> m_aW = {};
	ref array<float> m_aMean = {};
	ref array<float> m_aM2 = {};
	float m_fCount;
	int m_iGeneration;
	float m_fBestReturn;

	void Init(int nObs, int nAct)
	{
		m_iObs = nObs;
		m_iAct = nAct;
		m_aW.Clear();
		for (int i = 0; i < nObs * nAct; i++)
			m_aW.Insert(0);
		m_aMean.Clear();
		m_aM2.Clear();
		for (int k = 0; k < nObs; k++)
		{
			m_aMean.Insert(0);
			m_aM2.Insert(0);
		}
		m_fCount = 0;
		m_iGeneration = 0;
		m_fBestReturn = 0;
	}

	int ParamCount()
	{
		return m_aW.Count();
	}

	//! Running mean / variance (Welford); the bias input (last) is left alone
	void Observe(array<float> obs)
	{
		if (obs.Count() != m_iObs)
			return;
		m_fCount += 1;
		for (int k = 0; k < m_iObs - 1; k++)
		{
			float d = obs[k] - m_aMean[k];
			m_aMean[k] = m_aMean[k] + d / m_fCount;
			m_aM2[k] = m_aM2[k] + d * (obs[k] - m_aMean[k]);
		}
	}

	float Normalised(array<float> obs, int k)
	{
		if (k == m_iObs - 1)
			return 1;
		float sd = 1;
		if (m_fCount > 2)
			sd = Math.Max(Math.Sqrt(m_aM2[k] / (m_fCount - 1)), STD_MIN);
		return Math.Clamp((obs[k] - m_aMean[k]) / sd, -5, 5);
	}

	//! Actions (deg) for obs with weights W + noise * delta (delta null = W itself)
	void Act(array<float> obs, array<float> outAct, array<float> delta, float noise)
	{
		ARAG_BalanceIO.Init();
		outAct.Clear();
		if (obs.Count() != m_iObs)
		{
			for (int z = 0; z < m_iAct; z++)
				outAct.Insert(0);
			return;
		}
		array<float> nobs = {};
		for (int k = 0; k < m_iObs; k++)
			nobs.Insert(Normalised(obs, k));
		for (int i = 0; i < m_iAct; i++)
		{
			float sum = 0;
			int row = i * m_iObs;
			for (int k2 = 0; k2 < m_iObs; k2++)
			{
				float w = m_aW[row + k2];
				if (delta)
					w += noise * delta[row + k2];
				sum += w * nobs[k2];
			}
			outAct.Insert(Tanh(sum) * ARAG_BalanceIO.s_aMax[i]);
		}
	}

	static float Tanh(float x)
	{
		float c = Math.Clamp(x, -10, 10);
		float e = Math.Pow(2.718281828, 2 * c);
		return (e - 1) / (e + 1);
	}

	//! Plain text, one value per line
	bool Save()
	{
		return SaveAs(m_sPath);
	}

	//! Save to an explicit file (the trainer's best copies: setting another policy's m_sPath changed the MAIN
	//! policy's path too - its saves went to ever longer "_best1_prev_best1..." names)
	bool SaveAs(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return false;
		f.WriteLine("ARAG_BALANCE 1");
		f.WriteLine(m_iObs.ToString());
		f.WriteLine(m_iAct.ToString());
		f.WriteLine(m_iGeneration.ToString());
		f.WriteLine(m_fBestReturn.ToString());
		f.WriteLine(m_fCount.ToString());
		foreach (float w : m_aW)
			f.WriteLine(w.ToString());
		foreach (float mu : m_aMean)
			f.WriteLine(mu.ToString());
		foreach (float m2 : m_aM2)
			f.WriteLine(m2.ToString());
		f.Close();
		return true;
	}

	//! Loads a saved policy if it matches these sizes. exact: no "grown 1-row set" (a NET's weights don't line
	//! up when its size changes - fewer saved weights would land in the wrong places)
	bool Load(int nObs, int nAct, bool exact = false)
	{
		return LoadFrom(m_sPath, nObs, nAct, exact);
	}

	bool LoadFrom(string path, int nObs, int nAct, bool exact = false)
	{
		if (!FileIO.FileExists(path))
			return false;
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		array<string> lines = {};
		string line;
		while (f.ReadLine(line) >= 0)
			lines.Insert(line.Trim());
		f.Close();
		if (lines.Count() < 6 || lines[0] != "ARAG_BALANCE 1")
			return false;
		int no = lines[1].ToInt();
		int na = lines[2].ToInt();
		// a 1-row parameter set that GREW (more reflex gains): keep the learned ones, new ones start at 0
		if (!exact && na == 1 && nAct == 1 && no < nObs && lines.Count() >= 6 + no)
		{
			Init(nObs, nAct);
			m_iGeneration = lines[3].ToInt();
			m_fBestReturn = lines[4].ToFloat();
			for (int gi = 0; gi < no; gi++)
				m_aW[gi] = lines[6 + gi].ToFloat();
			Print(string.Format("[ActiveRagdoll][balance] saved %1 gains kept, %2 new ones start at 0", no, nObs - no), LogLevel.WARNING);
			return true;
		}
		if (no != nObs || na != nAct || lines.Count() < 6 + no * na + 2 * no)
		{
			Print(string.Format("[ActiveRagdoll][balance] saved policy is for %1 obs / %2 actions, not %3 / %4: starting fresh", no, na, nObs, nAct), LogLevel.WARNING);
			return false;
		}
		Init(nObs, nAct);
		m_iGeneration = lines[3].ToInt();
		m_fBestReturn = lines[4].ToFloat();
		m_fCount = lines[5].ToFloat();
		int at = 6;
		for (int i = 0; i < no * na; i++)
			m_aW[i] = lines[at + i].ToFloat();
		at += no * na;
		for (int k = 0; k < no; k++)
		{
			m_aMean[k] = lines[at + k].ToFloat();
			m_aM2[k] = lines[at + no + k].ToFloat();
		}
		return true;
	}
}

//------------------------------------------------------------------------------------------------
//! BALANCE CONTROLLER: runs the policy on one ragdoll and scores the episode.
//!   reward per second = 1 (still up) + 0.5 x head height / its start height - 2 x (COM off the feet, m)^2
//!                       - 0.1 x horizontal COM speed^2 - 0.1 x mean (action / max)^2
//!   the episode ENDS when the head or pelvis drops below 60 % of its start height, or after EPISODE_TIME
//!   (both counted from the moment the support assist has faded out; start heights from the assisted stance)
//------------------------------------------------------------------------------------------------
class ARAG_BalanceController : ARAG_RagController
{
	static const float EPISODE_TIME = 10.0;
	static const float FALL_FRACTION = 0.6;

	ARAG_BalancePolicy m_Policy;		//!< shared, owned by the trainer / director
	ref array<float> m_aDelta;			//!< exploration direction (null = play the policy as is)
	float m_fNoise;
	bool m_bLearnNormaliser;

	protected ref array<float> m_aObs = {};
	protected ref array<float> m_aAct = {};
	protected ref array<float> m_aPrev = {};
	protected ref map<string, vector> m_mOffsets = new map<string, vector>();
	protected float m_fReturn;
	protected float m_fTime;
	protected float m_fHead0;
	protected float m_fPelvis0;
	protected bool m_bDone;
	protected bool m_bStarted;

	void ARAG_BalanceController(ARAG_BalancePolicy policy, array<float> delta = null, float noise = 0, bool learnNormaliser = false)
	{
		m_Policy = policy;
		m_aDelta = delta;
		m_fNoise = noise;
		m_bLearnNormaliser = learnNormaliser;
	}

	override bool IsDone()
	{
		return m_bDone;
	}

	override float GetReturn()
	{
		return m_fReturn;
	}

	override float GetTime()
	{
		return m_fTime;
	}

	override void Update(ARAG_RagdollEntity rag, float dt)
	{
		if (m_bDone || !m_Policy || !rag || !rag.IsReady())
			return;
		float comOff;
		float headH;
		float pelvisH;
		if (!ARAG_BalanceIO.Observe(rag, m_aObs, m_aPrev, dt, comOff, headH, pelvisH))
			return;
		if (!m_bStarted)
		{
			m_bStarted = true;
			m_fHead0 = Math.Max(headH, 0.5);
			m_fPelvis0 = Math.Max(pelvisH, 0.3);
		}
		if (m_bLearnNormaliser)
			m_Policy.Observe(m_aObs);
		m_Policy.Act(m_aObs, m_aAct, m_aDelta, m_fNoise);

		m_mOffsets.Clear();
		float effort = 0;
		for (int i = 0; i < m_aAct.Count(); i++)
		{
			string jn = ARAG_BalanceIO.s_aJoint[i];
			vector o = vector.Zero;
			if (m_mOffsets.Contains(jn))
				o = m_mOffsets.Get(jn);
			if (ARAG_BalanceIO.s_aAxis[i] == 0)
				o[0] = m_aAct[i];
			else
				o[1] = m_aAct[i];
			m_mOffsets.Set(jn, o);
			float u = m_aAct[i] / ARAG_BalanceIO.s_aMax[i];
			effort += u * u;
		}
		if (m_aAct.Count() > 0)
			effort /= m_aAct.Count();

		// fully held: act (and learn the normaliser), no score yet. From the fade on, scored (taking over the
		// load is part of standing up); the fall check starts once the assist is gone
		float aw = rag.AssistWeight();
		if (aw >= 1)
			return;

		// reward
		float hvx = m_aObs[3];
		float hvz = m_aObs[5];
		float r = 1 + 0.5 * Math.Clamp(headH / m_fHead0, 0, 1.2) - 2 * comOff * comOff - 0.1 * (hvx * hvx + hvz * hvz) - 0.1 * effort;
		m_fReturn += r * dt;
		m_fTime += dt;
		bool fallen = headH < m_fHead0 * FALL_FRACTION || pelvisH < m_fPelvis0 * FALL_FRACTION;
		if ((fallen && !rag.IsAssisted()) || m_fTime >= EPISODE_TIME)
			m_bDone = true;
	}

	override vector JointOffset(ARAG_RagJoint j)
	{
		if (!m_mOffsets.Contains(j.m_sName))
			return vector.Zero;
		return m_mOffsets.Get(j.m_sName);
	}
}
