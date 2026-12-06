//------------------------------------------------------------------------------------------------
//! JITTER LAB (replace mode 6): Workbench runs trials that Python (ARAG_JitterLab/jitterlab.py) writes.
//!
//!   Python writes   $profile:ARAG_JitterLab/job.txt     "key = value" lines, id = N (new N = new job)
//!   lab writes      $profile:ARAG_JitterLab/meta_N.txt  the model as built (bodies, joints, muscles, tuning)
//!                   $profile:ARAG_JitterLab/rec_N.csv   EVERY physics step (bodies, joints, torques by source)
//!                   $profile:ARAG_JitterLab/done_N.txt  finished (status, rows)
//!                   $profile:ARAG_JitterLab/lab_status.txt  heartbeat every 2 s
//!
//! Job keys: id, rate (physics Hz), body (0 = 20 bodies, 1 = 11, 2 = 11 + sprung ankles), scenario
//! (hold = held by the harness throughout, stand = harness fades then on his own, net = stand with the
//! trained net, limp = no pose, he collapses), duration (s recorded), muscles (0/1), stance_springs,
//! assist_hold / assist_fade (s), knee / hip_share / spine (random start stance; knee 0 = the build pose),
//! start_speed / start_angle (start velocity), tuning (0 = without the body's tuning file), quiet (0 = logs).
//! Every key with a dot (g. j. b. m. s.) is a tuning override for this trial - see ARAG_LabTuning.
//------------------------------------------------------------------------------------------------
class ARAG_JitterLab
{
	static const string DIR = "$profile:ARAG_JitterLab/";
	static const int API = 15;	//!< bumped with lab / test changes: enf_test.py waits for a build at least this new
	static const int IDLE = 0;
	static const int SPAWNED = 1;
	static const int TAKING_OVER = 2;
	static const int RECORDING = 3;
	static const int NETTEST = 8;
	static const int REPLAY = 10;	//!< the "fsreplay" scenario: ARAG_FsReplay (game_eval.py), the training eval run in the game
	static const int RELEASE = 9;	//!< the "releasetest" scenario: ARAG_ReleaseTest (release_test.py)	//!< the "amptest" scenario: ARAG_NetTest (enf_test.py)
	static const int MOCAP = 7;		//!< the "mocap" scenario: a ghost soldier animates, we record his pose in our joints
	static const int FSRAG = 6;		//!< the "fsrag" scenario (ARAG_FsRagdoll)
	static const int LEGS = 5;		//!< the "legs" scenario: pelvis down (ARAG_LabLegs)
	static const int LEG = 4;		//!< the "leg" scenario: the knee-down rig (ARAG_LabLeg), settling / recording

	protected ARAG_TestDirectorEntity m_Dir;
	protected int m_iState = IDLE;
	protected float m_fClock;
	protected float m_fPoll;
	protected float m_fBeat;
	protected float m_fTimer;
	protected int m_iJob = -1;
	protected int m_iJobs;
	protected ref map<string, float> m_mJob = new map<string, float>();
	protected ref map<string, string> m_mJobS = new map<string, string>();
	protected string m_sScenario = "hold";
	protected IEntity m_Soldier;
	protected ref ARAG_LabLeg m_Leg;
	protected ref ARAG_LabLegs m_Legs;
	protected ref ARAG_FsRagdoll m_Fs;		//!< the "fsrag" scenario: our Featherstone ragdoll
	protected ref ARAG_NetTest m_NetTest;	//!< the "amptest" scenario
	protected ref ARAG_ReleaseTest m_Release;	//!< the "releasetest" scenario
	protected ref ARAG_FsReplay m_Replay;	//!< the "fsreplay" scenario
	protected ref FileHandle m_FsFile;
	protected ARAG_RagdollEntity m_McRag;	//!< the frozen reference model
	protected bool m_bMcBuilt;
	protected float m_fMcWait;
	protected vector m_vMcStart;
	protected float m_fMcGround;
	protected bool m_bMcPistol;
	protected string m_sMcWeapon = "";
	protected float m_fFsAcc;
	protected int m_iFsMs;
	protected int m_iFsSteps;	//!< the "legs" scenario: pelvis down, two legs, passive
	protected float m_fSettle;
	protected ARAG_RagdollEntity m_Rag;
	protected ref ARAG_BalancePolicy m_Policy;
	protected float m_fDur;
	protected float m_fRecT;
	protected string m_sNote = "";

	void ARAG_JitterLab(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		FileIO.MakeDirectory("$profile:ARAG_JitterLab");
		Print("[ActiveRagdoll][lab] JITTER LAB ready: waiting for jobs in $profile:ARAG_JitterLab/job.txt (run jitterlab.py)", LogLevel.WARNING);
		WriteStatus();
	}

	protected float JobF(string key, float def)
	{
		float v;
		if (m_mJob.Find(key, v))
			return v;
		return def;
	}

	protected string JobS(string key, string def)
	{
		string v;
		if (m_mJobS.Find(key, v))
			return v;
		return def;
	}

	protected void WriteStatus()
	{
		FileHandle f = FileIO.OpenFile(DIR + "lab_status.txt", FileMode.WRITE);
		if (!f)
			return;
		f.WriteLine(string.Format("clock = %1", m_fClock));
		f.WriteLine(string.Format("state = %1", m_iState));
		f.WriteLine(string.Format("job = %1", m_iJob));
		f.WriteLine(string.Format("jobs_done = %1", m_iJobs));
		f.WriteLine(string.Format("rate = %1", PhysicsWorld.GetUpdateRate(m_Dir)));
		f.WriteLine(string.Format("api = %1", API));
		f.Close();
	}

	void Update(float dt)
	{
		m_fClock += dt;
		m_fBeat -= dt;
		if (m_fBeat <= 0)
		{
			m_fBeat = 2;
			WriteStatus();
		}
		if (m_iState == IDLE)
		{
			m_fPoll -= dt;
			if (m_fPoll > 0)
				return;
			m_fPoll = 0.25;
			Poll();
			return;
		}
		if (m_iState == LEG)
		{
			UpdateLeg(dt);
			return;
		}
		if (m_iState == LEGS)
		{
			UpdateLegs(dt);
			return;
		}
		if (m_iState == FSRAG)
		{
			UpdateFs(dt);
			return;
		}
		if (m_iState == MOCAP)
		{
			UpdateMocap(dt);
			return;
		}
		if (m_iState == RELEASE)
		{
			m_Release.Update(dt);
			if (m_Release.m_bDone)
			{
				string rres = m_Release.m_sResult;
				m_Release = null;
				Finish("ok", rres);
			}
			return;
		}
		if (m_iState == REPLAY)
		{
			if (m_Replay.Update(dt))
			{
				string rp = m_Replay.m_sResult;
				string re = m_Replay.m_sErr;
				m_Replay = null;
				if (re.IsEmpty())
					Finish("ok", rp);
				else
					Finish("failed", re);
			}
			return;
		}
		if (m_iState == NETTEST)
		{
			m_NetTest.Update(dt);
			if (m_NetTest.m_bDone)
			{
				string res = "folder " + m_NetTest.m_sFolder + " | " + m_NetTest.m_sResult;
				m_NetTest.Clear();
				m_NetTest = null;
				Finish("ok", res);
			}
			return;
		}
		if (m_iState == SPAWNED)
		{
			if (!m_Soldier)
			{
				Finish("failed", "soldier did not spawn");
				return;
			}
			m_fTimer -= dt;
			if (m_fTimer > 0)
				return;
			m_Rag = ARAG_RagdollEntity.ReplaceCharacter(m_Soldier, false, false);
			if (!m_Rag)
			{
				Finish("failed", "ReplaceCharacter failed");
				return;
			}
			m_Rag.m_bQuiet = JobF("quiet", 1) > 0.5;
			m_Rag.StartAssist(0.5, 1.5);
			m_iState = TAKING_OVER;
			m_fTimer = 0.1;
			return;
		}
		if (!m_Rag || m_Rag.IsBroken())
		{
			Finish("broken", "the ragdoll blew up (runaway) or was deleted");
			return;
		}
		if (m_iState == TAKING_OVER)
		{
			if (!m_Rag.IsReady())
				return;
			m_fTimer -= dt;
			if (m_fTimer > 0)
				return;
			if (!m_Rag.TakeSnapshot())
				return;
			BeginTrial();
			return;
		}
		if (m_iState == RECORDING)
		{
			m_fRecT += dt;
			if (m_Rag.m_Fs)
			{
				m_Rag.m_Fs.m_vPush = vector.Zero;
				float push = JobF("push", 0);
				float pt = JobF("push_t", 2.0);
				float pa = JobF("push_dir", 90) * Math.DEG2RAD;
				if (push > 0 && m_fRecT >= pt && m_fRecT < pt + 0.1)
					m_Rag.m_Fs.m_vPush = Vector(Math.Cos(pa), 0, Math.Sin(pa)) * push;
			}
			if (m_fRecT >= m_fDur)
			{
				if (m_Rag.m_Fs)
				{
					m_Rag.m_Fs.m_Rec = null;
					m_sNote = string.Format("fsskin self_pairs %1 self_pen_mm %2", m_Rag.m_Fs.SelfPairs(), m_Rag.m_Fs.m_fSelfPen * 1000);
				}
				Finish("ok", m_sNote);
			}
		}
	}

	protected void Poll()
	{
		string path = DIR + "job.txt";
		if (!FileIO.FileExists(path))
			return;
		map<string, float> vals = new map<string, float>();
		map<string, string> strs = new map<string, string>();
		if (ARAG_LabTuning.ReadFile(path, vals, strs) <= 0)
			return;
		string idS;
		if (!strs.Find("id", idS))
			return;
		int id = idS.ToInt();
		if (id <= 0 || id == m_iJob || FileIO.FileExists(DIR + string.Format("done_%1.txt", id)))
			return;
		m_mJob = vals;
		m_mJobS = strs;
		m_iJob = id;
		StartJob();
	}

	protected void StartJob()
	{
		m_sNote = "";
		m_Dir.LabPushSettings();
		int rate = JobF("rate", 0);
		if (rate > 0 && rate != PhysicsWorld.GetUpdateRate(m_Dir))
			PhysicsWorld.SetUpdateRate(m_Dir, rate);
		int body = JobF("body", 0);
		ARAG_RagdollSettings.s_bSimpleBody = body >= 1;
		ARAG_RagdollSettings.s_bSprungAnkles = body == 2;
		if (m_mJob.Contains("muscles"))
			ARAG_RagdollSettings.s_bMuscles = JobF("muscles", 1) > 0.5;
		// fixed protocol (fewer variables): the symmetric build pose, not the soldier's animated stance, and
		// NO foot glue - the lab measures the engine's own contact, glue would hide the sliding
		if (m_mJob.Contains("symmetric"))
			ARAG_RagdollSettings.s_bSymmetricStart = JobF("symmetric", 1) > 0.5;
		if (m_mJob.Contains("glue"))
			ARAG_RagdollSettings.s_bFootGlue = JobF("glue", 0) > 0.5;
		m_sScenario = JobS("scenario", "hold");
		if (m_sScenario == "limp")
		{
			ARAG_RagdollSettings.s_Behavior = null;
			ARAG_TestDirectorEntity.ApplyStanceSprings(0);
		}
		else
		{
			ARAG_RagdollSettings.s_Behavior = new ARAG_PoseStanding();
			ARAG_TestDirectorEntity.ApplyStanceSprings(JobF("stance_springs", m_Dir.LabStanceSprings()));
		}
		// this trial's tuning overrides (every key with a dot)
		map<string, float> tune = new map<string, float>();
		for (int i = 0; i < m_mJob.Count(); i++)
		{
			string k = m_mJob.GetKey(i);
			if (k.Contains("."))
				tune.Set(k, m_mJob.GetElement(i));
		}
		ARAG_LabTuning.s_mJob = tune;
		ARAG_LabTuning.s_bJobIgnoresTuning = JobF("tuning", 1) < 0.5;
		m_fDur = Math.Clamp(JobF("duration", 6), 0.5, 60);
		if (m_sScenario == "leg")
		{
			StartLeg();
			return;
		}
		if (m_sScenario == "legs")
		{
			StartLegs();
			return;
		}
		if (m_sScenario == "fsrag")
		{
			StartFs();
			return;
		}
		if (m_sScenario == "amptest")
		{
			// NET TEST: policy = net file, out = folder name under $profile:ARAG_Tests, trials = "name r f; ..."
			m_Dir.LabPushSettings();	// the director's own take-over settings (as its NET TEST mode)
			m_NetTest = new ARAG_NetTest();
			m_NetTest.m_fSlopeTarget = JobF("slope", 0);
			m_NetTest.Start(m_Dir, JobS("policy", ARAG_RagdollSettings.s_sFsPolicy), JobS("out", ""), m_fDur, JobS("trials", ""));
			m_iState = NETTEST;
			return;
		}
		if (m_sScenario == "fsreplay")
		{
			// EVAL REPLAY: cases = file (game_eval.py), policy = student net; frames / start / ground / parallel / budget_ms / io_k
			m_Replay = new ARAG_FsReplay();
			int rpPar = JobF("parallel", 3);
			int rpBudget = JobF("budget_ms", 12);
			int rpIo = JobF("io_k", 4);
			bool rpFresh = JobF("frames", 0) > 0.5;
			bool rpStart = JobF("start", 0) > 0.5;
			bool rpTerrain = JobF("ground", 0) > 0.5;
			bool rpShow = JobF("show", 1) > 0.5;
			bool rpReal = JobF("realtime", 1) > 0.5;
			if (!m_Replay.Start(m_Dir, JobS("cases", DIR + "replay_cases.txt"), JobS("policy", ""), DIR, m_iJob, rpFresh, rpStart, rpTerrain, rpPar, rpBudget, rpIo, rpShow, rpReal))
			{
				string er = m_Replay.m_sErr;
				m_Replay.Clear();
				m_Replay = null;
				Finish("failed", er);
				return;
			}
			m_iState = REPLAY;
			return;
		}
		if (m_sScenario == "releasetest")
		{
			// RELEASE TEST: run = folder, suite = sub-folder, cases = "name; name; ..." side by side
			m_Release = new ARAG_ReleaseTest();
			m_Release.Start(m_Dir, JobS("run", "manual"), JobS("suite", "misc"), JobS("cases", ""), JobF("duration", 0));
			m_iState = RELEASE;
			return;
		}
		if (m_sScenario == "mocap")
		{
			string pf = JobS("prefab", "");
			if (pf.Length() > 0)
				m_Soldier = m_Dir.LabSpawnPrefab(pf);
			else
				m_Soldier = m_Dir.LabSpawn();
			m_bMcBuilt = false;
			m_fMcWait = 1.5;
			m_fRecT = 0;
			m_fFsAcc = 0;
			m_iState = MOCAP;
			return;
		}
		if (m_sScenario == "fsbench")
		{
			// FEATHERSTONE cost: `passes` steps of a `links`-joint tree back to back, timed (ms resolution)
			int fsN = JobF("links", 36);
			int fsP = JobF("passes", 200);
			ARAG_FsBench fs = new ARAG_FsBench();
			fs.Init(fsN);
			int t0 = System.GetTickCount();
			for (int fi = 0; fi < fsP; fi++)
				fs.Step(1.0 / 480.0);
			int ms = System.GetTickCount(t0);
			float per = ms / Math.Max(fsP, 1);
			Finish("ok", string.Format("fsbench links %1 passes %2 total_ms %3 per_step_ms %4 q_last %5 qd_last %6", fsN, fsP, ms, per, fs.Q(fsN - 1), fs.Qd(fsN - 1)));
			return;
		}
		m_Soldier = m_Dir.LabSpawn();
		m_iState = SPAWNED;
		m_fTimer = 2.0;
		Print(string.Format("[ActiveRagdoll][lab] job %1: %2, body %3, %4 Hz, %5 s, %6 tuning overrides", m_iJob, m_sScenario, body, PhysicsWorld.GetUpdateRate(m_Dir), m_fDur, tune.Count()), LogLevel.WARNING);
	}

	protected void BeginTrial()
	{
		float knee = JobF("knee", 0);
		if (knee > 0.5)
		{
			if (!m_Rag.ResetToRandomStance(knee, JobF("hip_share", 0.5), JobF("spine", 5)))
				m_Rag.ResetToSnapshot();
		}
		else
			m_Rag.ResetToSnapshot();
		float sv = JobF("start_speed", 0);
		if (sv > 0)
			m_Rag.SetStartVelocity(JobF("start_angle", 0), sv);
		if (m_sScenario == "fsskin")
		{
			StartFsSkin();
			return;
		}
		float hold = 0.5;
		float fade = 1.5;
		if (m_sScenario == "hold")
			hold = m_fDur + 5;
		else if (m_sScenario == "limp")
		{
			hold = 0;
			fade = 0.01;
		}
		m_Rag.StartAssist(JobF("assist_hold", hold), JobF("assist_fade", fade));
		if (m_sScenario != "limp")
			m_Rag.StartSpringRamp(ARAG_BalanceWorker.SPRING_RAMP);
		if (m_sScenario == "net")
		{
			m_Policy = new ARAG_BalancePolicy();
			m_Policy.m_sPath = ARAG_BalanceNet.Path();
			if (m_Policy.Load(ARAG_BalanceNet.ParamTotal(), 1))
			{
				m_Rag.m_Controller = new ARAG_BalanceNet(m_Policy);
				m_sNote = string.Format("net generation %1", m_Policy.m_iGeneration);
			}
			else
				m_sNote = "NO trained net for this body / layout - ran as stand";
		}
		string id = string.Format("%1", m_iJob);
		if (!m_Rag.LabStart(DIR + "rec_" + id + ".csv", DIR + "meta_" + id + ".txt"))
		{
			Finish("failed", "could not open the recording file");
			return;
		}
		m_fRecT = 0;
		m_iState = RECORDING;
	}

	//! "leg": the knee-down rig in front of the director, no soldier
	protected void StartLeg()
	{
		m_Leg = new ARAG_LabLeg();
		m_Leg.m_fFootMass = JobF("foot_mass", 1.1);
		m_Leg.m_fShinMass = JobF("shin_mass", 3.5);
		m_Leg.m_fLoad = JobF("load", 37);
		m_Leg.m_bLoadBody = JobF("load_body", 0) > 0.5 && JobF("load_body", 0) < 1.5;
		m_Leg.m_bLoadCompound = JobF("load_body", 0) > 1.5;
		m_Leg.m_bNoHarness = JobF("harness", 1) < 0.5;
		m_Leg.m_iFootShape = JobF("foot_shape", 0);
		m_Leg.m_iAnkle = JobF("ankle", 0);
		m_Leg.m_fAnkleK = JobF("ankle_k", 600);
		m_Leg.m_fAnkleD = JobF("ankle_d", 0.5);
		m_Leg.m_bVisc = JobF("visc", 0) > 0.5;
		m_Leg.m_fPush = JobF("push", 0);
		m_Leg.m_fSpdK = JobF("spd_k", 400);
		m_Leg.m_fSpdD = JobF("spd_d", 30);
		m_Leg.m_fSpdI = JobF("spd_i", 0);
		m_Leg.m_fMusK = JobF("mus_k", 400);
		m_Leg.m_fMusD = JobF("mus_d", 30);
		m_Leg.m_fMusPre = JobF("mus_pre", 100);
		m_Leg.m_fTarget = JobF("target", 0);
		m_Leg.m_bBalance = JobF("balance", 0) > 0.5;
		m_Leg.m_fHingeKv = JobF("hinge_kv", 10);
		m_Leg.m_fHingeT = JobF("hinge_t", 400);
		m_Leg.m_fHingeSign = JobF("hinge_sign", 1);
		m_Leg.m_fFootInertia = JobF("foot_inertia", 1);
		m_Leg.m_fHingeTc = JobF("hinge_tc", 0.1);
		m_Leg.m_fHingeLo = JobF("hinge_lo", -45);
		m_Leg.m_fHingeHi = JobF("hinge_hi", 25);
		m_Leg.m_fHingeSoft = JobF("hinge_soft", 0.9);
		m_Leg.m_fHingeBias = JobF("hinge_bias", 0.3);
		m_Leg.m_fHingeRelax = JobF("hinge_relax", 1);
		m_Leg.m_iResponse = JobF("response", -1);
		m_Leg.m_bFootOnly = JobF("foot_only", 0) > 0.5;
		m_Leg.m_bRigidBody = JobF("rigid_body", 0) > 0.5;
		m_Leg.m_fSoleR = JobF("sole_r", 0.022);
		m_Leg.m_fSoleLen = JobF("sole_len", 0.20);
		m_Leg.m_fSoleHalf = JobF("sole_half", 0.032);
		m_Leg.m_iSoleMat = JobF("sole_mat", 0);
		m_Leg.m_fComUp = JobF("com_up", 0);
		m_Leg.m_fComFwd = JobF("com_fwd", 0);
		m_Leg.m_fAnkleH = JobF("ankle_h", 0.075);
		m_Leg.m_bFloor = JobF("floor", 0) > 0.5;
		m_Leg.m_iFloorMat = JobF("floor_mat", 0);
		m_fSettle = JobF("settle", 1);
		vector mat[4];
		m_Dir.GetWorldTransform(mat);
		vector fwd = mat[2];
		fwd[1] = 0;
		if (fwd.LengthSq() < 0.001)
			fwd = vector.Forward;
		fwd.Normalize();
		if (!m_Leg.Build(mat[3] + fwd * 3))
		{
			Finish("failed", "leg rig did not build");
			return;
		}
		m_fRecT = 0;
		m_iState = LEG;
	}

	//! "fsskin": the soldier taken over as usual, then OUR Featherstone solver runs his ragdoll (skin posed from it)
	protected void StartFsSkin()
	{
		float gain = JobF("gain", 1);
		if (JobF("limp", 0) > 0.5)
			gain = 0;
		if (!m_Rag.StartFeatherstone(gain))
		{
			Finish("failed", "featherstone build failed");
			return;
		}
		ARAG_FsRagdoll fs = m_Rag.m_Fs;
		if (JobF("fs_policy", 0) > 0.5)
		{
			ARAG_FsPolicy pol = new ARAG_FsPolicy();
			if (!pol.Load(DIR + "fs_policy.txt", fs))
			{
				Finish("failed", "fs_policy.txt did not load (or does not fit this body)");
				return;
			}
			m_Rag.m_FsPolicy = pol;
		}
		fs.m_fSelfK = JobF("self_k", 50000);
		fs.m_fSelfC = JobF("self_c", 600);
		fs.m_fLinDamp = JobF("lin_damp", 0.05);
		fs.m_fAngDamp = JobF("ang_damp", 0.85);
		string id = string.Format("%1", m_iJob);
		m_FsFile = FileIO.OpenFile(DIR + "rec_" + id + ".csv", FileMode.WRITE);
		if (!m_FsFile)
		{
			Finish("failed", "could not open the recording file");
			return;
		}
		fs.m_Rec = m_FsFile;
		fs.RecordHeader();
		FileHandle mf = FileIO.OpenFile(DIR + "meta_" + id + ".txt", FileMode.WRITE);
		if (mf)
		{
			mf.WriteLine("tag fsskin");
			mf.WriteLine(string.Format("phys_dt %1", fs.m_fH));
			mf.WriteLine(string.Format("mass %1", fs.TotalMass()));
			mf.Close();
		}
		m_fRecT = 0;
		m_iState = RECORDING;
	}

	//! MOCAP with a weapon in hand, once: "pistol" = the slot whose weapon is WT_HANDGUN; "rifle" = the heaviest
	//! other weapon of at least 2 kg (his rifle / MG - grenades and the like are lighter)
	protected void McSelectPistol()
	{
		m_bMcPistol = true;
		bool pistol = JobS("weapon", "") == "pistol";
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(m_Soldier);
		if (!ch)
			return;
		BaseWeaponManagerComponent wm = BaseWeaponManagerComponent.Cast(ch.FindComponent(BaseWeaponManagerComponent));
		if (!wm)
			return;
		array<WeaponSlotComponent> slots = {};
		wm.GetWeaponsSlots(slots);
		BaseWeaponComponent best;
		float bestKg = 2.0;
		foreach (WeaponSlotComponent sl : slots)
		{
			IEntity w = sl.GetWeaponEntity();
			if (!w)
				continue;
			BaseWeaponComponent wc = BaseWeaponComponent.Cast(w.FindComponent(BaseWeaponComponent));
			if (!wc)
				continue;
			bool hand = wc.GetWeaponType() == EWeaponType.WT_HANDGUN;
			if (pistol && hand)
			{
				best = wc;
				break;
			}
			if (pistol || hand)
				continue;
			float kg = 0;
			InventoryItemComponent ii = InventoryItemComponent.Cast(w.FindComponent(InventoryItemComponent));
			if (ii)
				kg = ii.GetTotalWeight();
			if (kg >= bestKg)
			{
				best = wc;
				bestKg = kg;
			}
		}
		if (!best)
		{
			Print("[ActiveRagdoll][lab] mocap: this soldier has NO " + JobS("weapon", ""), LogLevel.WARNING);
			return;
		}
		SCR_AIWeaponHandling.StartWeaponSwitchCharacter(ch.GetCharacterController(), best);
		Print("[ActiveRagdoll][lab] mocap: " + JobS("weapon", "") + " into his hands", LogLevel.WARNING);
	}

	//! SCRIPTED motion: crouched at time t? (stance0 = 1 starts crouched; stance_t >= 0 switches once, at that time)
	protected bool McCrouched(float t)
	{
		bool c = JobF("stance0", 0) > 0.5;
		float st = JobF("stance_t", -1);
		if (st >= 0 && t >= st)
			c = !c;
		return c;
	}

	//! crouched or standing. The crouch HEIGHT: job key dyn (the dynamic stance, 0 low .. 1 upright - 1 kept him
	//! standing tall); no dyn = the game's own crouch (ForceStance alone)
	protected void McStance(CharacterControllerComponent cc, bool crouch)
	{
		if (crouch)
		{
			cc.ForceStance(ECharacterStance.CROUCH);
			float dyn = JobF("dyn", -1);
			if (dyn >= 0)
				cc.SetDynamicStance(dyn);
		}
		else
		{
			cc.ForceStance(ECharacterStance.STAND);
			if (JobF("dyn", -1) >= 0)
				cc.SetDynamicStance(1);	// back up: the dynamic stance kept him low after a crouch (ForceStance alone)
		}
	}

	//! MOCAP: the ghost's controller this frame. motion: 0 idle, 1 walk forward, 2 back, 3 left, 4 right,
	//! 5 crouch / stand cycle, 6 turn on the spot, 7 walk forward 2 s then stop (steps in and out)
	protected void McDrive(float t)
	{
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(m_Soldier);
		if (!ch)
			return;
		CharacterControllerComponent cc = ch.GetCharacterController();
		if (!cc)
			return;
		int motion = JobF("motion", 0);
		float sp = JobF("speed", 1);
		if (JobF("rt0", -1) >= 0)
			sp = McRamp(t);
		vector dir = vector.Zero;
		if (motion == 1)
			dir = vector.Forward;
		else if (motion == 2)
			dir = vector.Forward * -1;
		else if (motion == 3)
			dir = vector.Right * -1;
		else if (motion == 4)
			dir = vector.Right;
		else if (motion == 7 && t > 1.0 && t < 3.0)
			dir = vector.Forward;
		if (motion == 8)
		{
			// a clean CROUCH: forced crouch, the dynamic stance at the top of its range
			int cphase = t / 2;
			if (cphase % 2 == 1)
			{
				cc.ForceStance(ECharacterStance.CROUCH);
				cc.SetDynamicStance(1);
			}
			else
				cc.ForceStance(ECharacterStance.STAND);
		}
		if (motion == 5)
		{
			int phase = t / 2;
			// two ways in: the forced stance and the dynamic (0 = low .. 1 = upright) one
			if (phase % 2 == 1)
			{
				cc.ForceStance(ECharacterStance.CROUCH);
				cc.SetDynamicStance(0);
			}
			else
			{
				cc.ForceStance(ECharacterStance.STAND);
				cc.SetDynamicStance(1);
			}
		}
		if (motion == 9)
		{
			// JUMP on the spot: the jump input held 0.15 s every 1.5 s from t = 1 s
			float jv = 0;
			if (t >= 1.0)
			{
				int jn = (t - 1.0) / 1.5;
				if (t - (1.0 + jn * 1.5) < 0.15)
					jv = 1;
			}
			cc.SetJump(jv);
		}
		if (motion == 20)
		{
			// SCRIPTED: stance (stand / crouch, one switch at stance_t) + a walk direction over [move_t0, move_t1)
			McStance(cc, McCrouched(t));
			int mv = JobF("move", 0);
			if (t >= JobF("move_t0", 0) && t < JobF("move_t1", 1e9))
			{
				if (mv == 1)
					dir = vector.Forward;
				else if (mv == 2)
					dir = vector.Forward * -1;
				else if (mv == 3)
					dir = vector.Right * -1;
				else if (mv == 4)
					dir = vector.Right;
			}
		}
		if (motion == 6 && t > 0.5)
			cc.SetHeadingAngle(JobF("turn_rate", 60) * Math.DEG2RAD * (t - 0.5));
		if (dir.LengthSq() > 0)
			cc.SetMovement(sp, dir);
		else
			cc.SetMovement(0, vector.Zero);
	}

	//! MOCAP SPEED RAMP: the movement speed (1 walk, 2 run, 3 sprint) piecewise linear through the knots
	//! (rt0, rv0) .. (rt5, rv5), seconds and speeds; held before the first knot and after the last
	protected float McRamp(float t)
	{
		float t0 = JobF("rt0", 0);
		float v0 = JobF("rv0", 1);
		if (t <= t0)
			return v0;
		for (int k = 1; k < 6; k++)
		{
			float tk = JobF("rt" + k.ToString(), -1);
			if (tk < 0)
				break;
			float vk = JobF("rv" + k.ToString(), v0);
			if (t < tk)
				return v0 + (vk - v0) * (t - t0) / Math.Max(tk - t0, 0.001);
			t0 = tk;
			v0 = vk;
		}
		return v0;
	}

	protected void UpdateMocap(float dt)
	{
		if (!m_Soldier)
		{
			Finish("failed", "ghost soldier did not spawn");
			return;
		}
		if (!m_bMcBuilt)
		{
			m_fMcWait -= dt;
			if (JobS("weapon", "").Length() > 0 && m_fMcWait < 1.2 && !m_bMcPistol)
				McSelectPistol();
			if (JobF("motion", 0) == 20 && JobF("stance0", 0) > 0.5)
			{
				SCR_ChimeraCharacter pch = SCR_ChimeraCharacter.Cast(m_Soldier);
				if (pch && pch.GetCharacterController())
					McStance(pch.GetCharacterController(), true);
			}
			if (m_fMcWait > 0)
				return;
			float wkg;
			int wt = ARAG_RagdollEntity.WeaponInfo(m_Soldier, wkg);
			m_sMcWeapon = string.Format("weapon %1 kg %2", wt, wkg);
			// the REFERENCE MODEL: a ragdoll built from the ghost's skeleton (bodies, joint frames, limits), posed
			// exactly as a take-over poses it, then our solver's model of it - frozen, colliding with nothing
			EntitySpawnParams params = new EntitySpawnParams();
			params.TransformMode = ETransformMode.WORLD;
			m_Soldier.GetWorldTransform(params.Transform);
			m_McRag = ARAG_RagdollEntity.Cast(GetGame().SpawnEntity(ARAG_RagdollEntity, GetGame().GetWorld(), params));
			if (!m_McRag)
			{
				Finish("failed", "could not spawn the reference ragdoll");
				return;
			}
			ARAG_RagdollSettings.ApplyTo(m_McRag);
			m_McRag.m_bFsAuto = false;
			m_McRag.m_bQuiet = true;
			m_McRag.m_FsPoseSource = m_Soldier;
			// make_ref: this clip's model is built from his idle stance and saved as the RAW CAPTURE symmetric_ref.py
			// builds the reference from (never the reference itself); otherwise the reference is the model
			m_McRag.m_bFsNoRef = JobF("make_ref", 0) > 0.5;
			if (!m_McRag.Build(m_Soldier, vector.Zero) || !m_McRag.TeleportToCharacter(m_Soldier) || !m_McRag.StartFeatherstone(0))
			{
				Finish("failed", "reference model build failed");
				return;
			}
			m_McRag.m_bFsFrozen = true;
			m_McRag.SetBodiesCollide(false);
			m_vMcStart = m_Soldier.GetOrigin();
			m_fMcGround = GetGame().GetWorld().GetSurfaceY(m_vMcStart[0], m_vMcStart[2]);
			string id = string.Format("%1", m_iJob);
			m_FsFile = FileIO.OpenFile(DIR + "rec_" + id + ".csv", FileMode.WRITE);
			if (!m_FsFile)
			{
				Finish("failed", "could not open the recording file");
				return;
			}
			string h = "t,root.px,root.py,root.pz,root.qw,root.qx,root.qy,root.qz";
			ARAG_FsRagdoll fs = m_McRag.m_Fs;
			for (int i = 1; i < fs.m_aL.Count(); i++)
			{
				ARAG_FsLink l = fs.m_aL[i];
				if (l.m_iType == 1)
					h += string.Format(",%1.qw,%1.qx,%1.qy,%1.qz", l.m_sName);
				else
					h += string.Format(",%1.a", l.m_sName);
			}
			m_FsFile.Write(h + ",ghost.speed,ghost.stance,ghost.px,ghost.pz,ghost.yaw\n");
			m_iFsSteps = 0;
			m_fFsAcc = 0;
			m_bMcBuilt = true;
			return;
		}
		m_fFsAcc += dt;
		int guard = 0;
		array<float> qv = {};
		while (m_fFsAcc >= 1.0 / 60.0 && guard < 4)
		{
			m_fFsAcc -= 1.0 / 60.0;
			guard++;
			float t = m_iFsSteps / 60.0;
			McDrive(t);
			vector rp;
			if (!m_McRag.SampleFsPose(m_Soldier, rp, qv))
			{
				Finish("failed", "pose sampling failed");
				return;
			}
			// root relative to where he started (y: above the ground there) - the csv keeps ~6 digits
			vector rl = rp - m_vMcStart;
			rl[1] = rp[1] - m_fMcGround;
			string row = string.Format("%1,%2,%3,%4", t, rl[0], rl[1], rl[2]);
			foreach (float x : qv)
				row += string.Format(",%1", x);
			float gs = 0;
			SCR_ChimeraCharacter gch = SCR_ChimeraCharacter.Cast(m_Soldier);
			if (gch && gch.GetCharacterController())
				gs = gch.GetCharacterController().GetMovementVelocity().Length();
			int gst = 0;
			if (gch && gch.GetCharacterController())
			{
				ECharacterStance cst = gch.GetCharacterController().GetStance();
				if (cst == ECharacterStance.CROUCH)
					gst = 1;
				else if (cst == ECharacterStance.PRONE)
					gst = 2;
			}
			// the CHARACTER (the game's own soldier, not a body part): his origin relative to the start and his forward
			// as a world yaw (atan2(x, z), the facing frame's convention)
			vector gm[4];
			m_Soldier.GetWorldTransform(gm);
			vector go = gm[3] - m_vMcStart;
			vector gf = gm[2];
			float gyaw = Math.Atan2(gf[0], gf[2]);
			m_FsFile.Write(row + string.Format(",%1,%2,%3,%4,%5", gs, gst, go[0], go[2], gyaw) + "\n");
			if (m_iFsSteps == 0 && JobF("make_ref", 0) > 0.5)
				m_McRag.SaveFsRef(ARAG_RagdollSettings.IdleCaptureFile());
			m_iFsSteps++;
		}
		m_fRecT = m_iFsSteps / 60.0;
		if (m_fRecT >= m_fDur)
		{
			if (m_McRag)
				SCR_EntityHelper.DeleteEntityAndChildren(m_McRag);
			m_McRag = null;
			Finish("ok", string.Format("mocap motion %1 frames %2 %3", JobF("motion", 0), m_iFsSteps, m_sMcWeapon));
		}
	}

	protected void StartFs()
	{
		m_Fs = new ARAG_FsRagdoll();
		vector mat[4];
		m_Dir.GetWorldTransform(mat);
		vector fwd = mat[2];
		fwd[1] = 0;
		if (fwd.LengthSq() < 0.001)
			fwd = vector.Forward;
		fwd.Normalize();
		vector at = mat[3] + fwd * 3;
		at[1] = GetGame().GetWorld().GetSurfaceY(at[0], at[2]);
		m_Fs.m_fKn = JobF("k_n", 200000);
		m_Fs.m_fCn = JobF("c_n", 3000);
		m_Fs.m_fKt = JobF("k_t", 100000);
		m_Fs.m_fCt = JobF("c_t", 2000);
		m_Fs.m_fMu = JobF("mu", 1);
		m_Fs.m_fH = 1.0 / Math.Max(JobF("fs_hz", 60), 1);
		m_Fs.m_fLinDamp = JobF("lin_damp", 0.05);
		m_Fs.m_fAngDamp = JobF("ang_damp", 0.85);
		m_Fs.Build(at, JobF("foot_mass", 1.1), JobF("upper", 1), JobF("skin", 0.003));
		if (JobF("limp", 0) < 0.5)
			m_Fs.SetGains(JobF("gain", 1), JobF("ankle", 0));
		m_Fs.m_fSelfK = JobF("self_k", 50000);
		m_Fs.m_fSelfC = JobF("self_c", 600);
		float legsIn = JobF("legs_in", 0);
		if (legsIn != 0)
		{
			// both thighs driven inward (adduction): the legs press into each other
			m_Fs.SetTarget("thighL", Vector(0, 0, legsIn * Math.DEG2RAD));
			m_Fs.SetTarget("thighR", Vector(0, 0, -legsIn * Math.DEG2RAD));
		}
		if (JobF("arm_cross", 0) > 0.5)
		{
			// right arm driven across the chest
			m_Fs.SetTarget("upperArmR", Vector(-1.3, 0, -1.0), 3);
			m_Fs.SetTarget("foreArmR", Vector(-1.6, 0, 0));
		}
		float drop = JobF("drop", 0);
		if (drop > 0)
			m_Fs.m_aL[0].m_vPos = m_Fs.m_aL[0].m_vPos + vector.Up * drop;
		string id = string.Format("%1", m_iJob);
		m_FsFile = FileIO.OpenFile(DIR + "rec_" + id + ".csv", FileMode.WRITE);
		if (!m_FsFile)
		{
			Finish("failed", "could not open the recording file");
			return;
		}
		string h = "t,fx,fy,fz";
		foreach (ARAG_FsLink l : m_Fs.m_aL)
			h += string.Format(",%1.x,%1.y,%1.z", l.m_sName);
		m_FsFile.Write(h + "\n");
		FileHandle mf = FileIO.OpenFile(DIR + "meta_" + id + ".txt", FileMode.WRITE);
		if (mf)
		{
			mf.WriteLine("tag fsrag");
			mf.WriteLine(string.Format("phys_dt %1", m_Fs.m_fH));
			mf.WriteLine(string.Format("mass %1", m_Fs.TotalMass()));
			mf.Close();
		}
		m_fFsAcc = 0;
		m_iFsMs = 0;
		m_iFsSteps = 0;
		m_fRecT = 0;
		m_iState = FSRAG;
	}

	protected void UpdateFs(float dt)
	{
		if (!m_Fs)
		{
			Finish("failed", "fs ragdoll gone");
			return;
		}
		// FIXED steps of our own solver (independent of the frame rate)
		m_fFsAcc += dt;
		int t0 = System.GetTickCount();
		int guard = 0;
		while (m_fFsAcc >= m_Fs.m_fH && guard < 8)
		{
			m_fFsAcc -= m_Fs.m_fH;
			guard++;
			float t = m_iFsSteps * m_Fs.m_fH;
			m_Fs.m_vPush = vector.Zero;
			float push = JobF("push", 0);
			if (push > 0 && t >= 2.0 && t < 2.1)
				m_Fs.m_vPush = Vector(0, 0, push);
			m_Fs.Step();
			m_iFsSteps++;
			string row = string.Format("%1,%2,%3,%4", t + m_Fs.m_fH, m_Fs.m_vForce[0], m_Fs.m_vForce[1], m_Fs.m_vForce[2]);
			for (int i = 0; i < m_Fs.m_aL.Count(); i++)
			{
				// relative to where he stands: the csv's ~6 significant digits would round world coords (~100s of m) to mm
				vector c = m_Fs.ComLocal(i);
				row += string.Format(",%1,%2,%3", c[0], c[1], c[2]);
			}
			m_FsFile.Write(row + "\n");
			vector rp = m_Fs.m_aL[0].m_vPos;
			if (rp[0] != rp[0] || Math.AbsFloat(rp[1]) > 100000)
			{
				Finish("broken", "the fs ragdoll blew up");
				return;
			}
		}
		m_iFsMs += System.GetTickCount(t0);
		if (ARAG_RagdollSettings.s_bDebugDraw)
			m_Fs.Draw();
		m_fRecT = m_iFsSteps * m_Fs.m_fH;
		if (m_fRecT >= m_fDur)
		{
			// timing burst: 300 steps back to back (ms resolution)
			int t1 = System.GetTickCount();
			for (int b = 0; b < 300; b++)
				m_Fs.Step();
			int burst = System.GetTickCount(t1);
			m_sNote = string.Format("fs steps %1 frame_ms %2 burst300_ms %3 self_pairs %4 self_pen_mm %5", m_iFsSteps, m_iFsMs, burst, m_Fs.SelfPairs(), m_Fs.m_fSelfPen * 1000);
			Finish("ok", m_sNote);
		}
	}

	protected void StartLegs()
	{
		m_Legs = new ARAG_LabLegs();
		m_Legs.m_fFootMass = JobF("foot_mass", 1.1);
		m_Legs.m_fShinMass = JobF("shin_mass", 3.5);
		m_Legs.m_fThighMass = JobF("thigh_mass", 8);
		m_Legs.m_fPelvisMass = JobF("pelvis_mass", 10);
		m_Legs.m_fLoad = JobF("load", 30);
		m_Legs.m_iHipJ = JobF("hip_j", 0);
		m_Legs.m_iKneeJ = JobF("knee_j", 0);
		m_Legs.m_iAnkleJ = JobF("ankle_j", 0);
		m_Legs.m_fLockLo = JobF("lock_lo", 0);
		m_Legs.m_fLockHi = JobF("lock_hi", 0);
		m_Legs.m_fHingeSoft = JobF("hinge_soft", 0.9);
		m_Legs.m_fHingeBias = JobF("hinge_bias", 0.3);
		m_Legs.m_fHingeRelax = JobF("hinge_relax", 1);
		m_Legs.m_fSoleR = JobF("sole_r", 0.025);
		m_Legs.m_fSoleLen = JobF("sole_len", 0.26);
		m_Legs.m_fSoleHalf = JobF("sole_half", 0.035);
		m_Legs.m_fAnkleH = JobF("ankle_h", 0.075);
		m_Legs.m_fHipHalf = JobF("hip_half", 0.10);
		m_Legs.m_bFloor = JobF("floor", 0) > 0.5;
		m_Legs.m_bHarness = JobF("harness", 0) > 0.5;
		m_Legs.m_fConeSwing = JobF("cone_swing", 0);
		m_Legs.m_fConeTwist = JobF("cone_twist", 0);
		m_Legs.m_fDofRange = JobF("dof_range", 30);
		m_Legs.m_iChainN = JobF("chain_n", 2);
		m_Legs.m_fLinkMass = JobF("link_mass", 1);
		m_Legs.m_bChainFree = JobF("chain_free", 0) > 0.5;
		m_Legs.m_fChainRange = JobF("chain_range", 30);
		m_Legs.m_fLinkR = JobF("link_r", 0.02);
		m_Legs.m_fLinkOff = JobF("link_off", 0);
		m_fSettle = JobF("settle", 1);
		vector mat[4];
		m_Dir.GetWorldTransform(mat);
		vector fwd = mat[2];
		fwd[1] = 0;
		if (fwd.LengthSq() < 0.001)
			fwd = vector.Forward;
		fwd.Normalize();
		if (!m_Legs.Build(mat[3] + fwd * 3))
		{
			Finish("failed", "legs rig did not build");
			return;
		}
		m_fRecT = 0;
		m_iState = LEGS;
	}

	protected void UpdateLegs(float dt)
	{
		if (!m_Legs)
		{
			Finish("failed", "legs rig gone");
			return;
		}
		if (ARAG_RagdollSettings.s_bDebugDraw)
			m_Legs.Frame(dt);
		if (m_Legs.m_fMaxSpeed > 50)
		{
			Finish("broken", "the legs rig blew up");
			return;
		}
		if (!m_Legs.Recording())
		{
			if (m_Legs.m_fT < m_fSettle)
				return;
			string id = string.Format("%1", m_iJob);
			if (!m_Legs.Start(DIR + "rec_" + id + ".csv", DIR + "meta_" + id + ".txt"))
				Finish("failed", "could not open the recording file");
			return;
		}
		m_fRecT += dt;
		if (m_fRecT >= m_fDur)
			Finish("ok", m_sNote);
	}

	protected void UpdateLeg(float dt)
	{
		if (!m_Leg)
		{
			Finish("failed", "leg rig gone");
			return;
		}
		if (ARAG_RagdollSettings.s_bDebugDraw)
			m_Leg.Frame(dt);
		if (m_Leg.m_fMaxSpeed > 50)
		{
			Finish("broken", "the leg rig blew up");
			return;
		}
		if (!m_Leg.Recording())
		{
			if (m_Leg.m_fT < m_fSettle)
				return;
			string id = string.Format("%1", m_iJob);
			if (!m_Leg.Start(DIR + "rec_" + id + ".csv", DIR + "meta_" + id + ".txt"))
				Finish("failed", "could not open the recording file");
			return;
		}
		m_fRecT += dt;
		if (m_fRecT >= m_fDur)
			Finish("ok", m_sNote);
	}

	protected void Finish(string status, string note)
	{
		int rows = 0;
		if (m_FsFile)
		{
			m_FsFile.Close();
			m_FsFile = null;
			rows = m_iFsSteps;
		}
		m_Fs = null;
		if (m_McRag)
			SCR_EntityHelper.DeleteEntityAndChildren(m_McRag);
		m_McRag = null;
		if (m_Legs)
		{
			rows = m_Legs.Stop();
			m_Legs.Destroy();
			m_Legs = null;
		}
		if (m_Leg)
		{
			rows = m_Leg.Stop();
			m_Leg.Destroy();
			m_Leg = null;
		}
		if (m_Rag)
		{
			rows = m_Rag.LabStop();
			m_Rag.m_Controller = null;
			SCR_EntityHelper.DeleteEntityAndChildren(m_Rag);
		}
		ARAG_LabTuning.s_bRecording = false;
		if (m_Soldier)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Soldier);
		m_Rag = null;
		m_Soldier = null;
		m_Policy = null;
		ARAG_LabTuning.s_mJob = null;
		ARAG_LabTuning.s_bJobIgnoresTuning = false;
		FileHandle f = FileIO.OpenFile(DIR + string.Format("done_%1.txt", m_iJob), FileMode.WRITE);
		if (f)
		{
			f.WriteLine(string.Format("id = %1", m_iJob));
			f.WriteLine("status = " + status);
			f.WriteLine(string.Format("rows = %1", rows));
			f.WriteLine(string.Format("recorded_s = %1", m_fRecT));
			f.WriteLine(string.Format("rate = %1", PhysicsWorld.GetUpdateRate(m_Dir)));
			f.WriteLine("note = " + note);
			f.Close();
		}
		m_iJobs++;
		Print(string.Format("[ActiveRagdoll][lab] job %1 %2: %3 rows over %4 s %5", m_iJob, status, rows, Math.Round(m_fRecT * 10) * 0.1, note), LogLevel.WARNING);
		m_iState = IDLE;
		m_fPoll = 0.5;
		WriteStatus();
	}
}
