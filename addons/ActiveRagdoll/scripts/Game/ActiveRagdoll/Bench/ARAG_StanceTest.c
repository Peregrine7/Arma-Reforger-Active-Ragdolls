//------------------------------------------------------------------------------------------------
//! STANCE TEST: can the ragdoll STAND at all - no policy, nothing but its own actuators - once the
//! support harness has faded out? One soldier per stance setup, side by side; each runs TRIALS episodes
//! (reset to the take-over pose, harness 0.5 s + 1.5 s fade, then up to MAX_TIME on his own) and reports
//! how long he stayed up and how far his centre of mass drifted off his feet. Balance learning only makes
//! sense once one of these stands for a while: the policy only nudges targets, it can't add strength.
//------------------------------------------------------------------------------------------------

//! Measures one standing episode (no actions)
class ARAG_StanceMeter : ARAG_RagController
{
	static const float MAX_TIME = 10.0;
	protected ref array<float> m_aObs = {};
	protected ref array<float> m_aPrev = {};
	protected float m_fHead0 = -1;
	protected float m_fPelvis0;
	float m_fTime;
	float m_fMaxOff;
	bool m_bDone;

	override void Update(ARAG_RagdollEntity rag, float dt)
	{
		if (m_bDone || !rag || !rag.IsReady())
			return;
		float comOff;
		float headH;
		float pelvisH;
		if (!ARAG_BalanceIO.Observe(rag, m_aObs, m_aPrev, dt, comOff, headH, pelvisH))
			return;
		if (m_fHead0 < 0)
		{
			m_fHead0 = Math.Max(headH, 0.5);
			m_fPelvis0 = Math.Max(pelvisH, 0.3);
		}
		if (rag.IsAssisted())
			return;
		m_fTime += dt;
		m_fMaxOff = Math.Max(m_fMaxOff, comOff);
		if (headH < m_fHead0 * 0.6 || pelvisH < m_fPelvis0 * 0.6 || m_fTime >= MAX_TIME)
			m_bDone = true;
	}
}

//! One stance setup
class ARAG_StanceConfig
{
	string m_sId;
	string m_sName;
	bool m_bMuscles;
	float m_fSpringK;			//!< engine joint springs (fraction of each joint's table stiffness; 0 = off)
	bool m_bSpringWithMuscles;	//!< keep the engine springs on with the muscles
	float m_fHold;				//!< muscle holding multiplier

	void ARAG_StanceConfig(string id, string name, bool muscles, float springK, float hold)
	{
		m_sId = id;
		m_sName = name;
		m_bMuscles = muscles;
		m_fSpringK = springK;
		m_bSpringWithMuscles = springK > 0;
		m_fHold = hold;
	}
}

//! One soldier running one setup's trials
class ARAG_StanceWorker
{
	static const int TRIALS = 3;
	static const int SPAWNED = 0;
	static const int TAKING_OVER = 1;
	static const int RUNNING = 2;
	static const int FINISHED = 3;

	ref ARAG_StanceConfig m_Cfg;
	int m_iIndex;
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	int m_iState;
	float m_fTimer;
	ref ARAG_StanceMeter m_Meter;
	ref array<float> m_aTimes = {};
	ref array<float> m_aOffs = {};
	bool m_bNeedSpawn;
	string m_sResult = "";

	void ARAG_StanceWorker(int index, ARAG_StanceConfig cfg)
	{
		m_iIndex = index;
		m_Cfg = cfg;
	}

	void Begin(IEntity soldier)
	{
		m_Soldier = soldier;
		m_Rag = null;
		m_iState = SPAWNED;
		m_fTimer = 2.0;
		m_bNeedSpawn = false;
		m_Meter = null;
	}

	bool IsFinished()
	{
		return m_iState == FINISHED;
	}

	void Update(float dt)
	{
		if (m_bNeedSpawn || m_iState == FINISHED)
			return;
		if (!m_Soldier)
		{
			m_bNeedSpawn = true;
			return;
		}
		if (m_iState == SPAWNED)
		{
			m_fTimer -= dt;
			if (m_fTimer > 0)
				return;
			// this setup's settings, copied into the ragdoll when it is created
			ARAG_RagdollSettings.s_Behavior = new ARAG_PoseStanding();
			ARAG_RagdollSettings.s_bMuscles = m_Cfg.m_bMuscles;
			ARAG_RagdollSettings.s_fJointSpringK = m_Cfg.m_fSpringK;
			ARAG_RagdollSettings.s_bSpringWithMuscles = m_Cfg.m_bSpringWithMuscles;
			ARAG_RagdollSettings.s_fMuscleHold = m_Cfg.m_fHold;
			m_Rag = ARAG_RagdollEntity.ReplaceCharacter(m_Soldier, false, false);
			if (!m_Rag)
			{
				m_bNeedSpawn = true;
				return;
			}
			m_Rag.m_bQuiet = true;
			// held from the first step (springs ramp up with it - no snap at take-over either)
			m_Rag.StartAssist(0.5, 1.5);
			m_iState = TAKING_OVER;
			m_fTimer = 0.1;
			return;
		}
		if (!m_Rag || m_Rag.IsBroken())
		{
			m_aTimes.Insert(0);
			m_aOffs.Insert(9.99);
			Print(string.Format("[ActiveRagdoll][stance] %1 %2: ragdoll BROKE (blown up) - respawning", m_Cfg.m_sId, m_Cfg.m_sName), LogLevel.WARNING);
			m_Meter = null;
			if (m_aTimes.Count() >= TRIALS)
				Report();
			else
				m_bNeedSpawn = true;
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
				m_iState = RUNNING;
			return;
		}
		if (!m_Meter)
		{
			m_Rag.ResetToSnapshot();
			m_Rag.StartAssist(0.5, 1.5);
			m_Meter = new ARAG_StanceMeter();
			m_Rag.m_Controller = m_Meter;
			return;
		}
		if (m_Meter.m_bDone)
		{
			m_aTimes.Insert(m_Meter.m_fTime);
			m_aOffs.Insert(m_Meter.m_fMaxOff);
			m_Rag.m_Controller = null;
			m_Meter = null;
			if (m_aTimes.Count() >= TRIALS)
				Report();
		}
	}

	protected void Report()
	{
		float sum = 0;
		string ts = "";
		string os = "";
		for (int i = 0; i < m_aTimes.Count(); i++)
		{
			sum += m_aTimes[i];
			ts += string.Format(" %1", Math.Round(m_aTimes[i] * 10) * 0.1);
			os += string.Format(" %1", Math.Round(m_aOffs[i] * 100));
		}
		m_sResult = string.Format("stood%1 s (mean %2 of %3) | max COM off the feet%4 cm", ts, Math.Round(sum / Math.Max(m_aTimes.Count(), 1) * 10) * 0.1, ARAG_StanceMeter.MAX_TIME, os);
		Print(string.Format("[ActiveRagdoll][stance] %1 %2: %3", m_Cfg.m_sId, m_Cfg.m_sName, m_sResult), LogLevel.WARNING);
		m_iState = FINISHED;
		if (m_Rag)
			m_Rag.m_Controller = null;
	}
}

//! The setups
class ARAG_StanceTest
{
	static const int BATCH = 3;		//!< soldiers at once (6 at a time dropped the frame rate: they looked electrocuted)

	static void Configs(array<ref ARAG_StanceConfig> out1)
	{
		out1.Insert(new ARAG_StanceConfig("S1", "muscles only (as now)", true, 0, 1));
		out1.Insert(new ARAG_StanceConfig("S2", "muscles + engine springs x0.5", true, 0.5, 1));
		out1.Insert(new ARAG_StanceConfig("S3", "muscles + engine springs x1", true, 1, 1));
		out1.Insert(new ARAG_StanceConfig("S4", "muscles + engine springs x2", true, 2, 1));
		out1.Insert(new ARAG_StanceConfig("S5", "engine springs x1 only (no muscles)", false, 1, 1));
		out1.Insert(new ARAG_StanceConfig("S6", "engine springs x3 only (no muscles)", false, 3, 1));
	}
}
