//------------------------------------------------------------------------------------------------
//! TUNING per body model: "key = value" lines in $profile:ARAG_Tuning_<body>.txt, loaded by EVERY ragdoll
//! when it builds (normal play, training, the lab). The jitter lab (Python) writes the fixes it finds here,
//! so they reach every mode. A lab job's own keys go on top (for its trials).
//!
//! Keys (anything missing = 1 / the built-in value):
//!   g.<name>          stability budgets: omega_dt damp_max damp_limit springback_k_budget muscle_k_budget
//!                     muscle_d_budget damp_body dv_max spin_safe
//!   j.<joint>.<knob>  per joint, x the built value: k (motor stiffness) d (motor damping) ks (spring-back)
//!                     visc (passive viscosity) muscle (muscle torque here) spring / springd (engine spring
//!                     stiffness / damping) cap (per-step torque cap)
//!   b.<body>.mass     x the body's mass
//!   m.<muscle>.k / .d x the muscle's stiffness / damping limit
//!   s.<setting>       ragdoll settings: strength damp_scale joint_viscosity foot_glue ankle_spring_k
//!                     ankle_spring_d muscle_strength muscle_tone muscle_damping muscle_hold
//!                     body_spin_damping joint_spring_k joint_spring_damp
//------------------------------------------------------------------------------------------------
class ARAG_LabTuning
{
	static ref map<string, float> s_mVals;		//!< in effect for the ragdoll being built
	static ref map<string, float> s_mJob;		//!< the current lab job's overrides (null = none)
	static bool s_bJobIgnoresTuning;			//!< the job runs without the body's tuning file (a baseline)
	static bool s_bRecording;					//!< a lab recording is running (muscles log their joint torques)
	static string s_sLastLog = "";

	// built-in values of the stability budgets (restored before every build)
	static const float DEF_OMEGA_DT = 0.4;
	static const float DEF_DAMP_MAX = 0.5;
	static const float DEF_DAMP_LIMIT = 0.1;
	static const float DEF_SPRINGBACK_K_BUDGET = 0.4;
	static const float DEF_MUSCLE_K_BUDGET = 0.6;
	static const float DEF_MUSCLE_D_BUDGET = 0.25;
	static const float DEF_DAMP_BODY = 0.8;
	static const float DEF_DV_MAX = 3.0;
	static const float DEF_SPIN_SAFE = 50.0;

	static map<string, float> Vals()
	{
		if (!s_mVals)
			s_mVals = new map<string, float>();
		return s_mVals;
	}

	static bool Has(string key)
	{
		return Vals().Contains(key);
	}

	static float Get(string key, float def)
	{
		float v;
		if (Vals().Find(key, v))
			return v;
		return def;
	}

	//! "20body", "11body", "11bodyAnkle"
	static string BodyTag(ARAG_RagdollEntity rag)
	{
		if (!rag.m_bSimpleBody)
			return "20body";
		if (rag.m_bSprungAnkles)
			return "11bodyAnkle";
		return "11body";
	}

	static string TuningPath(string tag)
	{
		return "$profile:ARAG_Tuning_" + tag + ".txt";
	}

	//! Reads "key = value" lines (# = comment) into out1; later lines win. Returns the count (-1 = no file)
	static int ReadFile(string path, map<string, float> out1, map<string, string> strings = null)
	{
		if (!FileIO.FileExists(path))
			return -1;
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return -1;
		int n = 0;
		string line;
		while (f.ReadLine(line) >= 0)
		{
			string t = line.Trim();
			if (t.Length() == 0 || t.StartsWith("#"))
				continue;
			int eq = t.IndexOf("=");
			if (eq <= 0)
				continue;
			string key = t.Substring(0, eq).Trim();
			string val = t.Substring(eq + 1, t.Length() - eq - 1).Trim();
			out1.Set(key, val.ToFloat());
			if (strings)
				strings.Set(key, val);
			n++;
		}
		f.Close();
		return n;
	}

	//! Called by every ragdoll at the start of Build (its settings are already copied in): the body's tuning
	//! file + the lab job's keys -> globals and settings now; joints / bodies / muscles read theirs as built
	static void Prepare(ARAG_RagdollEntity rag)
	{
		Vals().Clear();
		string tag = BodyTag(rag);
		int nFile = 0;
		if (!(s_mJob && s_bJobIgnoresTuning))
			nFile = ReadFile(TuningPath(tag), Vals());
		int nJob = 0;
		if (s_mJob)
		{
			for (int i = 0; i < s_mJob.Count(); i++)
			{
				Vals().Set(s_mJob.GetKey(i), s_mJob.GetElement(i));
				nJob++;
			}
		}
		ApplyGlobals();
		ApplySettings(rag);
		string log = string.Format("[ActiveRagdoll][tuning] %1: %2 tuned values from %3, %4 from the lab job", tag, Math.Max(nFile, 0), TuningPath(tag), nJob);
		if (nFile < 0)
			log = string.Format("[ActiveRagdoll][tuning] %1: no tuning file (%2) - built-in values; %3 from the lab job", tag, TuningPath(tag), nJob);
		if (log != s_sLastLog)
		{
			s_sLastLog = log;
			Print(log, LogLevel.WARNING);
		}
	}

	static void ApplyGlobals()
	{
		ARAG_RagdollEntity.OMEGA_DT = Get("g.omega_dt", DEF_OMEGA_DT);
		ARAG_RagdollEntity.DAMP_MAX = Get("g.damp_max", DEF_DAMP_MAX);
		ARAG_RagdollEntity.DAMP_LIMIT = Get("g.damp_limit", DEF_DAMP_LIMIT);
		ARAG_RagdollEntity.SPRINGBACK_K_BUDGET = Get("g.springback_k_budget", DEF_SPRINGBACK_K_BUDGET);
		ARAG_RagdollEntity.MUSCLE_K_BUDGET = Get("g.muscle_k_budget", DEF_MUSCLE_K_BUDGET);
		ARAG_RagdollEntity.MUSCLE_D_BUDGET = Get("g.muscle_d_budget", DEF_MUSCLE_D_BUDGET);
		ARAG_RagdollEntity.DAMP_BODY = Get("g.damp_body", DEF_DAMP_BODY);
		ARAG_RagdollEntity.DV_MAX = Get("g.dv_max", DEF_DV_MAX);
		ARAG_RagdollEntity.SPIN_SAFE = Get("g.spin_safe", DEF_SPIN_SAFE);
	}

	static void ApplySettings(ARAG_RagdollEntity rag)
	{
		if (Has("s.strength"))
			rag.m_fStrength = Get("s.strength", 1);
		if (Has("s.damp_scale"))
			rag.m_fDampScale = Get("s.damp_scale", 1);
		if (Has("s.joint_viscosity"))
			rag.m_fJointViscosity = Get("s.joint_viscosity", 1);
		if (Has("s.foot_glue"))
			rag.m_bFootGlue = Get("s.foot_glue", 1) > 0.5;
		if (Has("s.ankle_spring_k"))
			rag.m_fAnkleSpringK = Get("s.ankle_spring_k", 600);
		if (Has("s.ankle_spring_d"))
			rag.m_fAnkleSpringD = Get("s.ankle_spring_d", 0.006);
		if (Has("s.muscle_strength"))
			rag.m_fMuscleStrength = Get("s.muscle_strength", 1);
		if (Has("s.muscle_tone"))
			rag.m_fMuscleTone = Get("s.muscle_tone", 0.05);
		if (Has("s.muscle_damping"))
			rag.m_fMuscleDamping = Get("s.muscle_damping", 0.2);
		if (Has("s.muscle_hold"))
			rag.m_fMuscleHold = Get("s.muscle_hold", 1);
		if (Has("s.body_spin_damping"))
			rag.m_fBodySpinDamping = Get("s.body_spin_damping", 0.3);
		if (Has("s.joint_spring_k"))
			rag.m_fJointSpringK = Get("s.joint_spring_k", 0.1);
		if (Has("s.joint_spring_damp"))
			rag.m_fJointSpringDamp = Get("s.joint_spring_damp", 0.04);
	}

	//! A joint's knobs, read as it gets its gains
	static void JointScales(ARAG_RagJoint j)
	{
		string p = "j." + j.m_sName + ".";
		j.m_fLabK = Get(p + "k", 1);
		j.m_fLabD = Get(p + "d", 1);
		j.m_fLabKs = Get(p + "ks", 1);
		j.m_fLabVisc = Get(p + "visc", 1);
		j.m_fLabMuscle = Get(p + "muscle", 1);
		j.m_fLabSpring = Get(p + "spring", 1);
		j.m_fLabSpringD = Get(p + "springd", 1);
		j.m_fLabCap = Get(p + "cap", 1);
	}
}
