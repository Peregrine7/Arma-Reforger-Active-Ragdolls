//------------------------------------------------------------------------------------------------
//! Can script pose a SOLDIER's skeleton? (needed to show a physics puppet's pose on a real soldier)
//!
//! Every frame: Animation.SetBoneMatrix(soldier, LeftForeArm, R) with R a rotation about the bone's
//! local X that oscillates +/-60 deg (Spine3 gets a smaller bend so it's easy to see).
//! We then read the bones back and log whether the measured elbow angle follows the command.
//!
//! Stages (4 s each), standing first, then in the engine ragdoll:
//!   A standing, R = pure rotation (no translation)       -> works if SetBoneMatrix is a delta/offset
//!   B standing, R = rotation + bone's rest local offset  -> works if SetBoneMatrix is an absolute local
//!   C ragdoll,  as A
//!   D ragdoll,  as B
//!   E ragdoll, 2 s of NOTHING then 4 s of a big spine+arms swing: does the hips BODY (physics, via
//!     GetRagdollBone(0)) react? In zero-g, a physical joint drive must counter-rotate the hips.
//!   F ragdoll, set a 50 deg elbow delta ONCE, then stop: does the delta persist or vanish?
//------------------------------------------------------------------------------------------------
class ARAG_BoneOverrideTest
{
	static const float STAGE_TIME = 4.0;
	static const float AMP_DEG = 60.0;
	static const float FREQ = 0.5;
	static const int FIRST_STAGE = 4;	//!< A-D proven (bones follow, standing + ragdoll); now only E, F

	protected IEntity m_Soldier;
	protected float m_fTime;
	protected int m_iStage = -1;
	protected float m_fLogTimer;
	protected vector m_vRestLocalFore;	//!< LeftForeArm local translation (parent space) at start
	protected vector m_vRestLocalSpine;
	protected float m_fCmdDeg;
	protected float m_fElbow0;			//!< elbow angle at stage start
	protected float m_fCorrSum;			//!< sum cmd*measured (tracking indicator)
	protected float m_fCmdSq;
	protected float m_fMeasSq;
	protected bool m_bDone;

	// stage E: hips body reaction
	protected vector m_vHipsPrev[4];
	protected bool m_bHipsPrev;
	protected float m_fSpinIdleSum;
	protected int m_iSpinIdleN;
	protected float m_fSpinDriveSum;
	protected int m_iSpinDriveN;
	protected float m_fHipsDisp;			//!< hips body displacement during drive (m)
	protected vector m_vHipsStart;
	// stage F
	protected bool m_bFSet;
	protected float m_fStageT;
	protected int m_iWake;
	// lock-in sums at the swing frequency (world xyz of hips angular velocity)
	protected vector m_vLiCosIdle;
	protected vector m_vLiSinIdle;
	protected int m_iLiIdleN;
	protected vector m_vLiCos;
	protected vector m_vLiSin;
	protected int m_iLiN;

	void ARAG_BoneOverrideTest(IEntity soldier)
	{
		m_Soldier = soldier;
	}

	protected void Log(string s, LogLevel lvl = LogLevel.WARNING)
	{
		Print("[ActiveRagdoll][boneset] " + s, lvl);
	}

	//------------------------------------------------------------------------------------------------
	protected float ElbowDeg(Animation anim)
	{
		vector a[4];
		vector f[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex("LeftArm"), a) || !anim.GetBoneMatrix(anim.GetBoneIndex("LeftForeArm"), f))
			return -999;
		vector da = (f[3] - a[3]).Normalized();
		vector hand[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex("LeftHand"), hand))
			return -999;
		vector df = (hand[3] - f[3]).Normalized();
		float d = vector.Dot(da, df);
		d = Math.Clamp(d, -1, 1);
		return Math.Acos(d) * Math.RAD2DEG;
	}

	protected void RotX(float deg, out vector m[4])
	{
		float r = deg * Math.DEG2RAD;
		float c = Math.Cos(r);
		float s = Math.Sin(r);
		m[0] = Vector(1, 0, 0);
		m[1] = Vector(0, c, s);
		m[2] = Vector(0, -s, c);
		m[3] = vector.Zero;
	}

	//------------------------------------------------------------------------------------------------
	void Update(float dt)
	{
		if (m_bDone || !m_Soldier)
			return;
		Animation anim = m_Soldier.GetAnimation();
		if (!anim)
		{
			Log("soldier has no Animation", LogLevel.ERROR);
			m_bDone = true;
			return;
		}

		m_fTime += dt;
		float stageF = Math.Floor(m_fTime / STAGE_TIME);
		m_fStageT = m_fTime - stageF * STAGE_TIME;
		int stage = stageF + FIRST_STAGE;
		if (stage != m_iStage)
		{
			if (m_iStage >= 0)
				ReportStage();
			// bone deltas PERSIST until overwritten (stage F) and are visual only (stage E): always clear them,
			// or the drawn soldier stays bent away from its real colliders (looks like clipping through the floor)
			ClearOverrides(anim);
			m_iStage = stage;
			if (stage >= 6)
			{
				Log("done");
				m_bDone = true;
				return;
			}
			if (stage == 2 || (stage == FIRST_STAGE && FIRST_STAGE > 2))
			{
				CharacterControllerComponent ctl = CharacterControllerComponent.Cast(m_Soldier.FindComponent(CharacterControllerComponent));
				if (ctl)
				{
					ctl.Ragdoll();
					ctl.RefreshRagdoll(10000);
				}
				Log(string.Format("engine ragdoll started (controller=%1)", ctl != null));
			}
			vector lm[4];
			anim.GetBoneLocalMatrix(anim.GetBoneIndex("LeftForeArm"), lm);
			m_vRestLocalFore = lm[3];
			anim.GetBoneLocalMatrix(anim.GetBoneIndex("Spine3"), lm);
			m_vRestLocalSpine = lm[3];
			m_fElbow0 = ElbowDeg(anim);
			m_fCorrSum = 0;
			m_fCmdSq = 0;
			m_fMeasSq = 0;
			string names = "A standing, pure rotation (delta?)";
			if (stage == 1)
				names = "B standing, rotation + rest offset (absolute local?)";
			else if (stage == 2)
				names = "C ragdoll, pure rotation";
			else if (stage == 3)
				names = "D ragdoll, rotation + rest offset";
			else if (stage == 4)
				names = "E ragdoll: 2 s idle, then big spine+arm swing - does the PHYSICS hips body react?";
			else if (stage == 5)
				names = "F ragdoll: elbow delta set once, then never again - persists?";
			m_bHipsPrev = false;
			m_fSpinIdleSum = 0;
			m_iSpinIdleN = 0;
			m_fSpinDriveSum = 0;
			m_iSpinDriveN = 0;
			m_bFSet = false;
			m_vLiCosIdle = vector.Zero;
			m_vLiSinIdle = vector.Zero;
			m_iLiIdleN = 0;
			m_vLiCos = vector.Zero;
			m_vLiSin = vector.Zero;
			m_iLiN = 0;
			Log(string.Format("STAGE %1: %2  | elbow now %3 deg, LeftForeArm local offset %4", stage, names, m_fElbow0, m_vRestLocalFore));
		}

		if (m_iStage == 4)
		{
			UpdateStageE(anim, dt);
			return;
		}
		if (m_iStage == 5)
		{
			UpdateStageF(anim, dt);
			return;
		}

		// measure what last frame's command produced, then command again
		float meas = ElbowDeg(anim) - m_fElbow0;
		m_fCorrSum += m_fCmdDeg * meas;
		m_fCmdSq += m_fCmdDeg * m_fCmdDeg;
		m_fMeasSq += meas * meas;

		m_fCmdDeg = AMP_DEG * Math.Sin(m_fTime * FREQ * Math.PI2);
		vector fm[4];
		RotX(m_fCmdDeg, fm);
		vector sm[4];
		RotX(m_fCmdDeg * 0.4, sm);
		if (m_iStage == 1 || m_iStage == 3)
		{
			fm[3] = m_vRestLocalFore;
			sm[3] = m_vRestLocalSpine;
		}
		bool okF = anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("LeftForeArm"), fm);
		bool okS = anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("Spine3"), sm);

		m_fLogTimer -= dt;
		if (m_fLogTimer <= 0)
		{
			m_fLogTimer = 0.25;
			vector back[4];
			anim.GetBoneLocalMatrix(anim.GetBoneIndex("LeftForeArm"), back);
			Log(string.Format("t=%1 stage=%2 cmd=%3 deg  measured elbow change=%4 deg  SetBoneMatrix ok=%5/%6  local read-back Y axis=%7 pos=%8",
				m_fTime, m_iStage, m_fCmdDeg, meas, okF, okS, back[1], back[3]));
		}
	}

	//------------------------------------------------------------------------------------------------
	//! Keep the engine ragdoll awake: tiny +X / -X pushes on the hips body on alternate frames (net zero)
	protected void WakeRagdoll(Animation anim)
	{
		CharacterAnimationComponent ac = CharacterAnimationComponent.Cast(m_Soldier.FindComponent(CharacterAnimationComponent));
		vector hb[4];
		if (!ac || !anim.GetBoneMatrix(anim.GetBoneIndex("Hips"), hb))
			return;
		m_iWake++;
		vector dir = vector.Right;
		if (m_iWake % 2 == 1)
			dir = -vector.Right;
		ac.AddRagdollEffectorDamage(hb[3] + hb[1] * 0.074, dir, 2.0, 0.07, 0.03);
	}

	protected void UpdateStageE(Animation anim, float dt)
	{
		float st = m_fStageT;
		bool drive = st >= 1.5;
		WakeRagdoll(anim);

		// reference: the swing below is 50*sin(2*pi*1Hz*t); a physical drive spins the hips at the same 1 Hz
		float ph = st * 1.0 * Math.PI2;
		float rc = Math.Cos(ph);
		float rs = Math.Sin(ph);

		CharacterAnimationComponent ac = CharacterAnimationComponent.Cast(m_Soldier.FindComponent(CharacterAnimationComponent));
		vector hm[4];
		if (ac && ac.GetRagdollBone(0, hm))
		{
			if (m_bHipsPrev && dt > 0)
			{
				vector w = (Cross(m_vHipsPrev[0], hm[0]) + Cross(m_vHipsPrev[1], hm[1]) + Cross(m_vHipsPrev[2], hm[2])) * (0.5 / dt);
				if (drive)
				{
					m_vLiCos = m_vLiCos + w * rc;
					m_vLiSin = m_vLiSin + w * rs;
					m_iLiN++;
					m_fSpinDriveSum += w.Length();
					m_iSpinDriveN++;
					m_fHipsDisp = vector.Distance(hm[3], m_vHipsStart);
				}
				else
				{
					m_vLiCosIdle = m_vLiCosIdle + w * rc;
					m_vLiSinIdle = m_vLiSinIdle + w * rs;
					m_iLiIdleN++;
					m_fSpinIdleSum += w.Length();
					m_iSpinIdleN++;
					m_vHipsStart = hm[3];
				}
			}
			for (int i = 0; i < 4; i++)
				m_vHipsPrev[i] = hm[i];
			m_bHipsPrev = true;
		}

		if (drive)
		{
			vector m[4];
			RotX(50 * rs, m);
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("Spine3"), m);
			RotX(80 * rs, m);
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("LeftArm"), m);
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("RightArm"), m);
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("LeftLeg"), m);
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("RightLeg"), m);
		}

		m_fLogTimer -= dt;
		if (m_fLogTimer <= 0)
		{
			m_fLogTimer = 0.25;
			Log(string.Format("E: t=%1 drive=%2 hips body pos=%3 elbow=%4 deg", st, drive, hm[3], ElbowDeg(anim)));
		}
	}

	protected float LockInAmp(vector c, vector sn, int n)
	{
		if (n <= 0)
			return 0;
		return 2 * Math.Sqrt(c.LengthSq() + sn.LengthSq()) / n;
	}

	protected void UpdateStageF(Animation anim, float dt)
	{
		WakeRagdoll(anim);
		float st = m_fStageT;
		if (!m_bFSet)
		{
			m_bFSet = true;
			m_fElbow0 = ElbowDeg(anim);
			vector m[4];
			RotX(50, m);
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex("LeftForeArm"), m);
			Log(string.Format("F: delta set once at elbow=%1 deg", m_fElbow0));
			return;
		}
		m_fLogTimer -= dt;
		if (m_fLogTimer <= 0)
		{
			m_fLogTimer = 0.25;
			vector hb[4];
			CharacterAnimationComponent acf = CharacterAnimationComponent.Cast(m_Soldier.FindComponent(CharacterAnimationComponent));
			if (acf)
				acf.GetRagdollBone(0, hb);
			Log(string.Format("F: %1 s after the single set, elbow change=%2 deg (~ +/-40..60 = persists, ~0 = one frame only)  hips body=%3 (should be moving = awake)", m_fStageT, ElbowDeg(anim) - m_fElbow0, hb[3]));
		}
	}

	protected static vector Cross(vector a, vector b)
	{
		return Vector(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
	}

	//! Identity = no delta, for every bone this test touches
	protected void ClearOverrides(Animation anim)
	{
		vector id[4];
		Math3D.MatrixIdentity4(id);
		array<string> bones = {"LeftForeArm", "Spine3", "LeftArm", "RightArm", "LeftLeg", "RightLeg"};
		foreach (string b : bones)
			anim.SetBoneMatrix(m_Soldier, anim.GetBoneIndex(b), id);
	}

	protected void ReportStage()
	{
		if (m_iStage == 4)
		{
			float idle = 0;
			float drv = 0;
			if (m_iSpinIdleN > 0)
				idle = m_fSpinIdleSum / m_iSpinIdleN;
			if (m_iSpinDriveN > 0)
				drv = m_fSpinDriveSum / m_iSpinDriveN;
			float ampIdle = LockInAmp(m_vLiCosIdle, m_vLiSinIdle, m_iLiIdleN);
			float ampDrive = LockInAmp(m_vLiCos, m_vLiSin, m_iLiN);
			string v = "VISUAL ONLY (physics hips body ignores the bone deltas)";
			if (drv < 0.0001 && idle < 0.0001)
				v = "INCONCLUSIVE - ragdoll asleep/frozen (hips body never moved)";
			else if (ampDrive > ampIdle * 3 + 0.05)
				v = "PHYSICAL (ragdoll bodies are driven by the bone deltas!)";
			Log(string.Format("STAGE E RESULT: hips spin idle=%1 rad/s, swinging=%2 rad/s | 1 Hz component idle=%3, swinging=%4 rad/s | hips moved %5 m => %6",
				idle, drv, ampIdle, ampDrive, m_fHipsDisp, v), LogLevel.WARNING);
			return;
		}
		if (m_iStage == 5)
			return;

		float corr = 0;
		if (m_fCmdSq > 0 && m_fMeasSq > 0)
			corr = m_fCorrSum / Math.Sqrt(m_fCmdSq * m_fMeasSq);
		float gain = 0;
		if (m_fCmdSq > 0)
			gain = m_fCorrSum / m_fCmdSq;
		string verdict = "NO EFFECT";
		if (Math.AbsFloat(corr) > 0.7 && Math.AbsFloat(gain) > 0.3)
			verdict = "BONE FOLLOWS COMMAND";
		else if (m_fMeasSq > 1)
			verdict = "bone moved but not with the command";
		Log(string.Format("STAGE %1 RESULT: correlation=%2 gain=%3 (1 = elbow follows command 1:1) => %4", m_iStage, corr, gain, verdict), LogLevel.WARNING);
	}
}
