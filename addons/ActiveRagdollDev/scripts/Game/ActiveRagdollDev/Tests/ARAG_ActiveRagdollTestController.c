//------------------------------------------------------------------------------------------------
//! Active Ragdoll - TEST controller (diagnostics; not needed for gameplay).
//!
//! Extends the core controller through its hooks with:
//!   - EFFECTOR CALIBRATION TEST: single pushes per site (gain = dV/F) + balanced pairs (ghost check)
//!   - JOINT-ANGLE CONTROL (pose codes 10/11): torque per joint, realised as span forces by a small
//!     least-squares allocation. Never converged as well as the span poses - kept for experiments.
//!   - JOINT PROBE (20): one joint at a time gets +/- torque, logs the response
//!   - SITE ID TEST (21): push each site alone, report which body responds most
//!   - AXIS TEST (22-24): hips forward / back + knees, logs rotation about each child bone's X/Y/Z
//!   - test programs: axis, inspect (hold still with labels), zero-g practice poses, joint tests
//!   - rest-pose bone dumps at calibration
//------------------------------------------------------------------------------------------------
class ARAG_ActiveRagdollTestController : ARAG_ActiveRagdollController
{
	// Test pose codes ------------------------------------------------------------------------------
	static const int POSE_JOINT_REST = 10;
	static const int POSE_JOINT_FETAL = 11;
	static const int POSE_JOINT_PROBE = 20;
	static const int POSE_SITE_ID = 21;
	static const int POSE_AXIS_HIP_FLEX = 22;
	static const int POSE_AXIS_HIP_EXTEND = 23;
	static const int POSE_AXIS_KNEE = 24;

	// Settings (set by the director) -------------------------------------------------------------
	bool m_bTestMode;			//!< run the effector calibration test before the behaviour
	bool m_bInspect;			//!< program: hold still with labels, never release on sleep
	bool m_bAxisTest;			//!< program: which sign of each hip's X axis is flexion
	bool m_bPracticeProgram;	//!< program: zero-g practice poses (attention, elbow, knee, curled, sitting)
	bool m_bJointTests;			//!< program: site ID test, joint probe, joint-angle rest/fetal

	// Effector calibration test -------------------------------------------------------------------
	static const float TEST_SETTLE = 2.2;		//!< s before each test; the first part brakes the body
	static const float TEST_BRAKE_END = 1.8;	//!< brake-to-glide until here, then free coast
	static const float TEST_APPLY = 0.6;		//!< s of pulses
	static const float TEST_COAST = 0.3;		//!< s after the last pulse before measuring
	static const float TEST_FORCE = 20.0;
	static const float TEST_BRAKE_KD = 30.0;	//!< brake force per m/s
	static const float TEST_BRAKE_MAX = 40.0;
	static const float TEST_BRAKE_RADIUS = 0.6;	//!< wide: grips most bodies
	static const float TEST_GLIDE_SPEED = 0.4;	//!< m/s along Z the brake aims for, so the ragdoll never sleeps
	static const float TEST_WAKE_FORCE = 6.0;	//!< tiny alternating push every pulse to stop the ragdoll sleeping
	static const float TEST_WAKE_RADIUS = 0.6;
	protected static const int TEST_CAL_ROUNDS = 2;
	protected static const int TEST_COUNT = 19;	//!< 2 rounds x 7 sites + 5 pairs
	protected static bool s_bGainsCalibrated;
	protected int m_iWakeFlip;
	protected int m_iTestStep;
	protected vector m_vTestStartVel;
	protected bool m_bTestStarted;
	protected ref array<ARAG_Joint> m_aCalSites = {};	//!< left + centre sites, calibrated in order
	protected ref array<ARAG_Joint> m_aPairA = {};
	protected ref array<ARAG_Joint> m_aPairB = {};
	protected ref array<float> m_aCalSum = {};
	protected ref array<float> m_aCalMax = {};
	protected ref array<float> m_aCalMin = {};

	// Joint-angle control ------------------------------------------------------------------------
	//! Torque units are (effector force) x (metres). A 0.2 m segment with a 0.5 rad error gets ~20 force.
	static const float JOINT_KP = 8.0;		//!< per rad
	static const float JOINT_KD = 0.8;		//!< per rad/s
	static const float JOINT_TAU_MAX = 6.0;
	//! Joint torques are realised as SPAN forces: every pair of sites is a candidate span, and each pulse a
	//! regularised least-squares solve picks span forces whose torque about every joint (on that joint's
	//! child subtree) matches the request.
	static const float ALLOC_LAMBDA = 0.0005;
	static const float ALLOC_FMAX = 40.0;
	static const int ALLOC_SWEEPS = 20;
	protected ref array<int> m_aAllocA = {};
	protected ref array<int> m_aAllocB = {};
	protected ref array<float> m_aAllocF = {};
	protected ref array<vector> m_aAllocJ = {};		//!< [joint * nSpans + span]
	protected ref array<vector> m_aAllocTau = {};	//!< requested torque per joint (character-local)
	protected ref array<bool> m_aInChild = {};		//!< [joint * nSites + site]
	protected float m_fAllocResidual;

	// Joint probe ----------------------------------------------------------------------------------
	static const float PROBE_TAU = 3.0;
	static const float PROBE_PUSH = 0.5;		//!< s of +torque, then the same of -torque
	static const float PROBE_SLOT = 1.6;		//!< s per joint (push + pull + settle)
	protected float m_fJProbeTime;
	protected int m_iJProbeJoint = -1;
	protected float m_fJProbeFlex0;
	protected float m_fJProbeFlexMid;
	protected float m_fJProbeAbdMid;
	protected bool m_bJProbeMid;
	protected float m_fJProbeAbd0;
	protected float m_fJProbeResSum;
	protected int m_iJProbeResN;
	protected bool m_bJProbeReported;

	// Site ID test -------------------------------------------------------------------------------
	static const float SITEID_SLOT = 1.0;		//!< s per site
	static const float SITEID_SETTLE = 0.6;		//!< guards on (brake to glide)
	static const float SITEID_PUSH = 0.25;		//!< push window
	static const float SITEID_MEASURE = 0.95;	//!< report at this phase
	static const float SITEID_FORCE = 20.0;
	protected float m_fSiteIdTime;
	protected int m_iSiteIdIdx = -1;
	protected bool m_bSiteIdStarted;
	protected bool m_bSiteIdReported;
	protected bool m_bSiteIdPushing;			//!< guards + jitter suspended while true
	protected ref array<vector> m_aSiteIdV0 = {};

	protected static bool s_bDumpedRest;

	//------------------------------------------------------------------------------------------------
	void ARAG_ActiveRagdollTestController(IEntity character)
	{
		m_Owner = character;
	}

	//------------------------------------------------------------------------------------------------
	// Hooks
	//------------------------------------------------------------------------------------------------
	override protected bool OnRagdollActive()
	{
		if (!m_bTestMode || s_bGainsCalibrated)
			return false;
		m_iTestStep = 0;
		m_bTestStarted = false;
		SetBehavior(ARAG_EBehavior.TEST);
		return true;
	}

	override protected void UpdateTest(CharacterAnimationComponent animComp, bool pulse)
	{
		UpdateEffectorTest(animComp, pulse);
	}

	override protected void OnResolved()
	{
		// calibration order (left + centre; right side mirrors left) and verification pairs
		ARAG_Joint pelvis = FindJoint("pelvis");
		ARAG_Joint chest = FindJoint("chest");
		ARAG_Joint skull = FindJoint("skull");
		ARAG_Joint upperArmL = FindJoint("upperArmL");
		ARAG_Joint foreArmL = FindJoint("foreArmL");
		ARAG_Joint thighL = FindJoint("thighL");
		ARAG_Joint shinL = FindJoint("shinL");
		m_aCalSites.Clear();
		m_aCalSites.Insert(pelvis);
		m_aCalSites.Insert(chest);
		m_aCalSites.Insert(skull);
		m_aCalSites.Insert(upperArmL);
		m_aCalSites.Insert(foreArmL);
		m_aCalSites.Insert(thighL);
		m_aCalSites.Insert(shinL);
		m_aPairA.Clear();
		m_aPairB.Clear();
		m_aPairA.Insert(foreArmL);	m_aPairB.Insert(upperArmL);
		m_aPairA.Insert(thighL);	m_aPairB.Insert(shinL);
		m_aPairA.Insert(foreArmL);	m_aPairB.Insert(thighL);
		m_aPairA.Insert(pelvis);	m_aPairB.Insert(skull);
		m_aPairA.Insert(chest);		m_aPairB.Insert(pelvis);

		BuildAllocation();
	}

	override protected void OnCalibrated(Animation anim)
	{
		DumpRestBones(anim);
	}

	override protected void BuildProgram()
	{
		vector gp = Vector(0.8, 0, 0);
		vector gn = Vector(-0.8, 0, 0);
		if (m_bAxisTest)
		{
			// Which way is FLEXION about each hip's X axis? Pull the thighs forward, then back, and log the
			// rotation in the child bone's frame. Knees are the control: the def says they bend +X (0..60).
			m_aProgram.Clear();
			m_aProgram.Insert(new ARAG_ProgramStep("glide +X",                           3.0, POSE_NONE,            gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("AXIS: HIPS FLEX 60 (thighs fwd)",    5.0, POSE_AXIS_HIP_FLEX,   gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide -X",                           2.0, POSE_NONE,            gn, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("AXIS: HIPS EXTEND 30 (thighs back)", 5.0, POSE_AXIS_HIP_EXTEND, gn, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide +X",                           2.0, POSE_NONE,            gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("AXIS: KNEES BEND 90 (control)",      5.0, POSE_AXIS_KNEE,       gp, true, true, false, false));
			return;
		}
		if (m_bInspect)
		{
			// float still (velocity + spin held at zero), muscles off, labels on; may fall asleep - fine
			m_aProgram.Clear();
			m_aProgram.Insert(new ARAG_ProgramStep("INSPECT (labels, limp, held still)", 120.0, POSE_NONE, vector.Zero, true, true, false, false));
			return;
		}
		if (m_bPracticeProgram)
		{
			// zero-g: one pose at a time, guards on (they only hold whole-body velocity/spin, not the shape)
			m_aProgram.Clear();
			m_aProgram.Insert(new ARAG_ProgramStep("glide +X",                     3.0, POSE_NONE,      gp, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("ATTENTION (straight)",         5.0, POSE_ATTENTION, gp, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide -X",                     2.0, POSE_NONE,      gn, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("LEFT ELBOW fully bent",        5.0, POSE_ELBOW_L,   gn, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide +X",                     2.0, POSE_NONE,      gp, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("LEFT KNEE fully bent",         5.0, POSE_KNEE_L,    gp, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide -X",                     2.0, POSE_NONE,      gn, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("CURLED UP",                    6.0, POSE_CURLED,    gn, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide +X",                     2.0, POSE_NONE,      gp, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("SITTING UP",                   6.0, POSE_SITTING,   gp, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide -X",                     2.0, POSE_NONE,      gn, true,  true,  false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("ATTENTION FREE (ghost check)", 4.0, POSE_ATTENTION, gn, false, false, false, false));
			return;
		}
		if (m_bJointTests)
		{
			m_aProgram.Clear();
			m_aProgram.Insert(new ARAG_ProgramStep("glide +X",                          3.0,  POSE_NONE,        gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("SITE ID TEST (each site on its own body?)", 11.5, POSE_SITE_ID, gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide -X",                          2.0,  POSE_NONE,        gn, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("JOINT PROBE (one joint at a time)", 16.5, POSE_JOINT_PROBE, gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("JOINT rest + guards",               5.0,  POSE_JOINT_REST,  gp, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("glide -X",                          3.0,  POSE_NONE,        gn, true, true, false, false));
			m_aProgram.Insert(new ARAG_ProgramStep("JOINT fetal + guards",              6.0,  POSE_JOINT_FETAL, gn, true, true, false, false));
			return;
		}
		super.BuildProgram();
	}

	override protected bool UpdateTestPose(ARAG_ProgramStep st, CharacterAnimationComponent animComp, float ramp, bool pulse, float dt)
	{
		int pose = st.m_iPose;
		if (pose == POSE_SITE_ID)
			UpdateSiteIdTest(animComp, pulse, dt);
		else if (pose == POSE_JOINT_PROBE)
			UpdateJointProbe(pulse, dt);
		else if (pose >= POSE_AXIS_HIP_FLEX && pose <= POSE_AXIS_KNEE)
			ApplySpanSet(m_aPoseSpans, pose, ramp, pulse, dt);
		else if (pose == POSE_JOINT_REST || pose == POSE_JOINT_FETAL)
			ApplyJointPose(pose, ramp, pulse);
		else
			return false;
		return true;
	}

	override protected void PoseAngles(int pose, float sx, out float spine, out float neck, out float shoulder, out float elbow, out float hip, out float knee)
	{
		super.PoseAngles(pose, sx, spine, neck, shoulder, elbow, hip, knee);
		if (pose == POSE_AXIS_HIP_FLEX)
			hip = 60;
		else if (pose == POSE_AXIS_HIP_EXTEND)
			hip = -30;
		else if (pose == POSE_AXIS_KNEE)
			knee = 90;
	}

	override protected bool SuppressGuards(ARAG_ProgramStep st)
	{
		return st.m_iPose == POSE_SITE_ID && m_bSiteIdPushing;
	}

	override protected void OnStepStarted(ARAG_ProgramStep st)
	{
		m_fJProbeTime = 0;
		m_iJProbeJoint = -1;
		m_fSiteIdTime = 0;
		m_iSiteIdIdx = -1;
		m_bSiteIdPushing = false;
	}

	override protected void OnStepEnded(ARAG_ProgramStep prev)
	{
		int pose = prev.m_iPose;
		if (pose == POSE_JOINT_REST || pose == POSE_JOINT_FETAL || pose == POSE_JOINT_PROBE)
			Print("[ActiveRagdoll][prog]      joints: " + JointErrorString(), LogLevel.WARNING);
		if (pose >= POSE_AXIS_HIP_FLEX && pose <= POSE_AXIS_KNEE)
			Print("[ActiveRagdoll][axis] " + prev.m_sLabel + " -> rotation about child bone axes (deg vs spawn):" + AxisAnglesString(), LogLevel.WARNING);
	}

	override protected string PoseErrorString(int pose)
	{
		if (pose == POSE_JOINT_REST || pose == POSE_JOINT_FETAL || pose == POSE_JOINT_PROBE)
			return JointErrorString();
		return super.PoseErrorString(pose);
	}

	override protected bool KeepWhenAsleep()
	{
		return m_bInspect;
	}

	//------------------------------------------------------------------------------------------------
	// Effector calibration test: how do AddRagdollEffectorDamage calls combine?
	//------------------------------------------------------------------------------------------------
	//! Point spec: "Bone", "BoneA>BoneB@t" (lerp, t outside 0..1 extrapolates), optional "^f" forward offset.
	//! kind: 0 none, 1 single +X at specA, 3 pair specA<->specB pulled together
	protected void TestDef(int step, out string name, out int kind, out string boneA, out string boneB)
	{
		boneA = "";
		boneB = "";
		kind = 1;

		if (step == 0)
		{
			name = "none (control)";
			kind = 0;
			return;
		}

		// 1..12: chest grid, heights t along Hips->Head x forward offsets
		if (step <= 12)
		{
			int hi = (step - 1) / 3;
			int fi = (step - 1) % 3;
			float t = 0.3 + hi * 0.15;
			float f = -0.1;
			if (fi == 1)
				f = 0.1;
			else if (fi == 2)
				f = 0.2;
			boneA = string.Format("Hips>Head@%1^%2", t, f);
			name = "GRID " + boneA;
			return;
		}

		switch (step)
		{
			case 13: boneA = "Spine1>Spine2@0.5"; name = "SITE pelvis " + boneA; return;
			case 14: boneA = "Neck1>Head@1.6"; name = "SITE skull " + boneA; return;
			case 15: kind = 3; boneA = "LeftForeArm>LeftHand@0.5"; boneB = "LeftArm>LeftForeArm@0.5"; name = "PAIR forearm<->upperarm (expect ~0)"; return;
			case 16: kind = 3; boneA = "LeftLeg>LeftKnee@0.5"; boneB = "LeftKnee>LeftFoot@0.5"; name = "PAIR thigh<->shin (expect ~0)"; return;
			case 17: kind = 3; boneA = "LeftForeArm>LeftHand@0.5"; boneB = "LeftLeg>LeftKnee@0.5"; name = "PAIR forearm<->thigh (expect ~0)"; return;
			case 18: kind = 3; boneA = "Spine1>Spine2@0.5"; boneB = "Neck1>Head@1.6"; name = "PAIR pelvis<->skull (expect ~0)"; return;
		}
		name = "?";
	}

	//! Resolves a point spec (see TestDef) to a character-local position. "^f": offset f metres along the
	//! body's forward axis (negative = toward the back).
	protected bool GetPointPos(string spec, out vector pos)
	{
		if (spec == "")
			return false;

		array<string> fwdParts = {};
		spec.Split("^", fwdParts, true);
		if (fwdParts.Count() >= 2)
		{
			vector basePos;
			if (!GetPointPos(fwdParts[0], basePos))
				return false;
			vector fwd;
			if (!GetBodyForward(fwd))
				return false;
			pos = basePos + fwd * fwdParts[1].ToFloat();
			return true;
		}

		array<string> atParts = {};
		spec.Split("@", atParts, true);
		if (atParts.Count() < 2)
			return GetBonePos(spec, pos);

		array<string> bones = {};
		atParts[0].Split(">", bones, true);
		if (bones.Count() < 2)
			return false;

		vector a;
		vector b;
		if (!GetBonePos(bones[0], a) || !GetBonePos(bones[1], b))
			return false;

		float t = atParts[1].ToFloat();
		pos = a + (b - a) * t;
		return true;
	}

	//! Body forward axis, character-local: right (LeftArm->RightArm) x up (Hips->Head)
	protected bool GetBodyForward(out vector fwd)
	{
		vector la;
		vector ra;
		vector hips;
		vector head;
		if (!GetBonePos("LeftArm", la) || !GetBonePos("RightArm", ra) || !GetBonePos("Hips", hips) || !GetBonePos("Head", head))
			return false;
		vector right = (ra - la).Normalized();
		vector up = (head - hips).Normalized();
		fwd = Cross(right, up).Normalized();
		return true;
	}

	//! Character-local position of a skeleton bone's origin (bone may not be in m_aJoints)
	protected bool GetBonePos(string bone, out vector pos)
	{
		Animation anim = m_Owner.GetAnimation();
		if (!anim || bone == "")
			return false;
		vector mat[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex(bone), mat))
			return false;
		pos = mat[3];
		return true;
	}

	protected void UpdateEffectorTest(CharacterAnimationComponent animComp, bool pulse)
	{
		if (m_iTestStep >= TEST_COUNT)
		{
			if (m_bProgramMode)
			{
				Print("[ActiveRagdoll][test] done - starting the program on this ragdoll", LogLevel.WARNING);
				StartProgram();
			}
			else
			{
				Print("[ActiveRagdoll][test] done - continuing into flail -> fetal on this ragdoll", LogLevel.WARNING);
				SetBehavior(ARAG_EBehavior.FLAIL);
			}
			return;
		}

		float t = m_fStateTime;
		float applyStart = TEST_SETTLE;
		float applyEnd = TEST_SETTLE + TEST_APPLY;
		float measureAt = applyEnd + TEST_COAST;

		if (pulse)
		{
			// Brake toward a slow GLIDE, never to rest (a still ragdoll falls asleep and ignores effectors).
			// Glide is along Z, perpendicular to the +X test pushes, and flips sign each test.
			if (t < TEST_BRAKE_END)
			{
				float glideSign = 1;
				if (m_iTestStep % 2 == 1)
					glideSign = -1;
				vector glide = Vector(0, 0, TEST_GLIDE_SPEED * glideSign);
				vector v = m_vComVelWorld - glide;
				float sp = v.Length();
				if (sp > 0.02)
				{
					float bf = Math.Min(sp * TEST_BRAKE_KD, TEST_BRAKE_MAX);
					vector bdir = m_Owner.VectorToLocal(-v * (1 / sp));
					animComp.AddRagdollEffectorDamage(m_Hips.m_vPos, bdir, bf, TEST_BRAKE_RADIUS, PULSE_INTERVAL * 1.2);
				}
			}

			// keep-awake: identical in every test, alternating so it nets to zero
			vector upLocal = m_Owner.VectorToLocal(vector.Up);
			m_iWakeFlip++;
			if (m_iWakeFlip % 2 == 1)
				upLocal = -upLocal;
			animComp.AddRagdollEffectorDamage(m_Hips.m_vPos, upLocal, TEST_WAKE_FORCE, TEST_WAKE_RADIUS, PULSE_INTERVAL * 1.2);
		}

		if (t >= applyStart && !m_bTestStarted)
		{
			m_vTestStartVel = m_vComVelWorld;
			m_bTestStarted = true;
		}

		if (pulse && t >= applyStart && t < applyEnd)
			ApplyTestPulse(animComp, m_iTestStep);

		if (t >= measureAt)
		{
			vector dv = m_vComVelWorld - m_vTestStartVel;
			int nCal = m_aCalSites.Count();
			int calSteps = nCal * TEST_CAL_ROUNDS;
			string info = string.Format("| start speed=%1 spin=%2", m_vTestStartVel.Length(), m_vSpinWorld.Length());

			if (m_iTestStep < calSteps)
			{
				int si = m_iTestStep % nCal;
				if (m_aCalSum.Count() != nCal)
				{
					m_aCalSum.Clear();
					m_aCalMax.Clear();
					m_aCalMin.Clear();
					for (int k = 0; k < nCal; k++)
					{
						m_aCalSum.Insert(0);
						m_aCalMax.Insert(-1000);
						m_aCalMin.Insert(1000);
					}
				}
				float gain = dv[0] / TEST_FORCE;
				m_aCalSum[si] = m_aCalSum[si] + gain;
				if (gain > m_aCalMax[si])
					m_aCalMax[si] = gain;
				if (gain < m_aCalMin[si])
					m_aCalMin[si] = gain;
				Print(string.Format("[ActiveRagdoll][cal] %1: dV along +X=%2 m/s -> gain %3 %4", m_aCalSites[si].m_sName, dv[0], gain, info), LogLevel.WARNING);

				if (m_iTestStep == calSteps - 1)
					FinishCalibration();
			}
			else
			{
				int pi = m_iTestStep - calSteps;
				Print(string.Format("[ActiveRagdoll][cal] PAIR %1<->%2 (gain-compensated, real muscle path): |dV|=%3 m/s (ghost; a single site gives ~0.4-0.7) %4",
					m_aPairA[pi].m_sName, m_aPairB[pi].m_sName, dv.Length(), info), LogLevel.WARNING);
			}

			m_iTestStep++;
			m_bTestStarted = false;
			m_fStateTime = 0;
		}
	}

	protected void ApplyTestPulse(CharacterAnimationComponent animComp, int step)
	{
		int nCal = m_aCalSites.Count();
		int calSteps = nCal * TEST_CAL_ROUNDS;
		float life = PULSE_INTERVAL * 1.2;
		vector drawAt = m_Hips.m_vPos;

		if (step < calSteps)
		{
			// raw single push at the site, exactly where the muscles push
			ARAG_Joint site = m_aCalSites[step % nCal];
			if (site && site.m_bValid)
			{
				vector xLocal = m_Owner.VectorToLocal(vector.Right);
				animComp.AddRagdollEffectorDamage(site.m_vPos, xLocal, TEST_FORCE, EFFECTOR_RADIUS, life);
				drawAt = site.m_vPos;
			}
		}
		else
		{
			// pair through the real muscle path (AddPair + FlushForces => gain compensation + cap)
			int pi = step - calSteps;
			ARAG_Joint a = m_aPairA[pi];
			ARAG_Joint b = m_aPairB[pi];
			if (a && b && a.m_bValid && b.m_bValid)
			{
				vector ab = (b.m_vPos - a.m_vPos).Normalized();
				AddPair(a, b, ab, TEST_FORCE);
				FlushForces(animComp);
				drawAt = a.m_vPos;
			}
		}

		if (m_bDebugDraw)
		{
			vector p = m_Owner.CoordToParent(drawAt);
			Shape.CreateSphere(0xffffffff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME, p, EFFECTOR_RADIUS);
		}
	}

	//! Averages the calibration rounds, mirrors left -> right, stores in the static table, logs it.
	protected void FinishCalibration()
	{
		string line = "[ActiveRagdoll][cal] GAINS (dV/F; paste into ApplyGains defaults):";
		for (int i = 0; i < m_aCalSites.Count(); i++)
		{
			ARAG_Joint site = m_aCalSites[i];
			float g = m_aCalSum[i] / TEST_CAL_ROUNDS;
			// a round that misses the body reads low; if the rounds disagree by >2x trust the larger
			if (m_aCalMax[i] > 2 * m_aCalMin[i])
				g = m_aCalMax[i];
			if (g < 0.002)
			{
				line += string.Format(" %1=%2(MISS, kept old)", site.m_sName, g);
				continue;
			}
			s_mGains.Set(site.m_sName, g);
			line += string.Format(" %1=%2", site.m_sName, g);
		}
		Print(line, LogLevel.WARNING);
		ApplyGains();
		s_bGainsCalibrated = true;
	}

	//------------------------------------------------------------------------------------------------
	// Joint-angle control
	//------------------------------------------------------------------------------------------------
	//! Candidate spans = all site pairs; per joint, which sites are on its child side
	protected void BuildAllocation()
	{
		int nS = m_aSiteList.Count();
		m_aAllocA.Clear();
		m_aAllocB.Clear();
		m_aAllocF.Clear();
		for (int a = 0; a < nS; a++)
		{
			for (int b = a + 1; b < nS; b++)
			{
				if (!m_aSiteList[a] || !m_aSiteList[b])
					continue;
				m_aAllocA.Insert(a);
				m_aAllocB.Insert(b);
				m_aAllocF.Insert(0);
			}
		}

		m_aInChild.Clear();
		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			jc.m_iChildIdx = m_aSiteList.Find(jc.m_ChildSite);
			for (int k = 0; k < nS; k++)
			{
				// k is on the child side if the child site is k or one of k's ancestors
				bool inside = false;
				int cur = k;
				while (cur >= 0)
				{
					if (cur == jc.m_iChildIdx)
					{
						inside = true;
						break;
					}
					cur = m_aSiteParent[cur];
				}
				m_aInChild.Insert(inside);
			}
		}

		int nJ = m_aJointCtl.Count();
		m_aAllocJ.Clear();
		for (int i = 0; i < nJ * m_aAllocA.Count(); i++)
			m_aAllocJ.Insert(vector.Zero);
		m_aAllocTau.Clear();
		for (int j = 0; j < nJ; j++)
			m_aAllocTau.Insert(vector.Zero);

		Print(string.Format("[ActiveRagdoll][test] Joint torque allocation: %1 joints, %2 sites, %3 candidate spans", nJ, nS, m_aAllocA.Count()));
	}

	//! Least-squares span forces for the requested joint torques (Gauss-Seidel, warm-started)
	protected void AllocateJointTorques()
	{
		int nS = m_aSiteList.Count();
		int nJ = m_aJointCtl.Count();
		int nP = m_aAllocA.Count();
		if (nJ == 0 || nP == 0)
			return;

		array<vector> dirs = {};
		array<float> den = {};

		// Jacobian: torque about joint j's pivot (on its child side) per unit span force
		for (int s = 0; s < nP; s++)
		{
			ARAG_Joint sa = m_aSiteList[m_aAllocA[s]];
			ARAG_Joint sb = m_aSiteList[m_aAllocB[s]];
			vector u = vector.Zero;
			if (sa.m_bValid && sb.m_bValid)
			{
				vector ab = sb.m_vPos - sa.m_vPos;
				if (ab.LengthSq() > 0.0001)
					u = ab.Normalized();
			}
			dirs.Insert(u);

			float d = ALLOC_LAMBDA;
			for (int j = 0; j < nJ; j++)
			{
				vector J = vector.Zero;
				ARAG_JointCtl jc = m_aJointCtl[j];
				if (jc.m_bValid && u.LengthSq() > 0.5)
				{
					bool inA = m_aInChild[j * nS + m_aAllocA[s]];
					bool inB = m_aInChild[j * nS + m_aAllocB[s]];
					vector pv = jc.m_Pivot.m_vPos;
					// +f*u on A, -f*u on B; only spans crossing the joint produce torque on its subtree
					if (inA && !inB)
						J = Cross(sa.m_vPos - pv, u);
					else if (inB && !inA)
						J = -Cross(sb.m_vPos - pv, u);
				}
				m_aAllocJ[j * nP + s] = J;
				d += J.LengthSq();
			}
			den.Insert(d);
		}

		// residual r_j = sum_s J_js f_s - tau_j   (warm start from last pulse's forces)
		array<vector> res = {};
		float tauNorm = 0;
		for (int j2 = 0; j2 < nJ; j2++)
		{
			vector r = -m_aAllocTau[j2];
			tauNorm += m_aAllocTau[j2].LengthSq();
			for (int s2 = 0; s2 < nP; s2++)
				r += m_aAllocJ[j2 * nP + s2] * m_aAllocF[s2];
			res.Insert(r);
		}

		for (int sweep = 0; sweep < ALLOC_SWEEPS; sweep++)
		{
			for (int s3 = 0; s3 < nP; s3++)
			{
				float num = ALLOC_LAMBDA * m_aAllocF[s3];
				for (int j3 = 0; j3 < nJ; j3++)
					num += vector.Dot(m_aAllocJ[j3 * nP + s3], res[j3]);
				float fNew = Math.Clamp(m_aAllocF[s3] - num / den[s3], -ALLOC_FMAX * m_fStrength, ALLOC_FMAX * m_fStrength);
				float df = fNew - m_aAllocF[s3];
				if (df == 0)
					continue;
				m_aAllocF[s3] = fNew;
				for (int j4 = 0; j4 < nJ; j4++)
					res[j4] = res[j4] + m_aAllocJ[j4 * nP + s3] * df;
			}
		}

		float resNorm = 0;
		foreach (vector rr : res)
			resNorm += rr.LengthSq();
		if (tauNorm > 0.000001)
			m_fAllocResidual = Math.Sqrt(resNorm / tauNorm);
		else
			m_fAllocResidual = 0;

		// send: balanced pairs along each line (no net force, no net torque by construction)
		for (int s4 = 0; s4 < nP; s4++)
		{
			float f = m_aAllocF[s4];
			if (Math.AbsFloat(f) < 0.01 || dirs[s4].LengthSq() < 0.5)
				continue;
			AddPair(m_aSiteList[m_aAllocA[s4]], m_aSiteList[m_aAllocB[s4]], dirs[s4], f);
		}
	}

	//! Rotate v about unit axis k by ang radians (Rodrigues)
	static vector Rodrigues(vector v, vector k, float ang)
	{
		float c = Math.Cos(ang);
		float sn = Math.Sin(ang);
		return v * c + Cross(k, v) * sn + k * (vector.Dot(k, v) * (1 - c));
	}

	//! Joint pose table, degrees, anatomical: flex = bend forward (knee: heel to butt), abd = away from
	//! the body. Converted to signed rotations about the character right / forward axes.
	protected void JointTarget(ARAG_JointCtl jc, int pose, out float flexRad, out float abdRad)
	{
		float flex = 0;
		float abd = 0;
		string n = jc.m_sName;
		if (pose == POSE_JOINT_FETAL)
		{
			if (n == "spine") flex = 45;
			else if (n == "neck") flex = 25;
			else if (n.StartsWith("shoulder")) flex = 70;
			else if (n.StartsWith("elbow")) flex = 120;
			else if (n.StartsWith("hip")) flex = 110;
			else if (n.StartsWith("knee")) flex = 130;
		}

		// signs: rotation about +x moves the down vector BACK and the up vector FORWARD
		float flexSign = 1;
		if (n.StartsWith("hip") || n.StartsWith("shoulder") || n.StartsWith("elbow"))
			flexSign = -1;
		flexRad = flex * flexSign * Math.DEG2RAD;

		// abduction about +z: positive moves the left side's down vector toward +x (inward)
		float abdSign = 1;
		if (jc.m_iSide < 0)
			abdSign = -1;
		abdRad = abd * abdSign * Math.DEG2RAD;
	}

	//! Drive every joint toward the pose; torque -> balanced span pairs (AllocateJointTorques)
	protected void ApplyJointPose(int pose, float ramp, bool pulse)
	{
		for (int jIdx = 0; jIdx < m_aJointCtl.Count(); jIdx++)
		{
			ARAG_JointCtl jc = m_aJointCtl[jIdx];
			m_aAllocTau[jIdx] = vector.Zero;
			if (!jc.m_bValid)
				continue;

			float flexRad;
			float abdRad;
			JointTarget(jc, pose, flexRad, abdRad);

			vector ta = Rodrigues(Rodrigues(jc.m_vR0a, jc.m_vFlexAxis, flexRad), jc.m_vAbdAxis, abdRad);
			vector tb = Rodrigues(Rodrigues(jc.m_vR0b, jc.m_vFlexAxis, flexRad), jc.m_vAbdAxis, abdRad);
			vector tc = Rodrigues(Rodrigues(jc.m_vR0c, jc.m_vFlexAxis, flexRad), jc.m_vAbdAxis, abdRad);

			// attitude error (parent frame), SWING only: pushes at segment centres cannot twist a limb
			// about its own axis, so remove the component along the pivot->child-centre direction
			vector e = (Cross(jc.m_vRa, ta) + Cross(jc.m_vRb, tb) + Cross(jc.m_vRc, tc)) * 0.5;
			vector boneDir = InBoneFrame(jc.m_ParentBone, (jc.m_ChildSite.m_vPos - jc.m_Pivot.m_vPos).Normalized());
			e = e - boneDir * vector.Dot(e, boneDir);
			vector omega = jc.m_vOmega - boneDir * vector.Dot(jc.m_vOmega, boneDir);
			jc.m_fErrDeg = Math.Asin(Math.Clamp(e.Length(), 0, 1)) * Math.RAD2DEG;

			vector tauP = (e * JOINT_KP - omega * JOINT_KD) * (jc.m_fStrength * ramp);
			float tl = tauP.Length();
			float tmax = JOINT_TAU_MAX * jc.m_fStrength * m_fStrength;
			if (tl > tmax)
				tauP = tauP * (tmax / tl);

			// parent frame -> character-local; this is the torque wanted on the child subtree
			ARAG_Joint pb = jc.m_ParentBone;
			m_aAllocTau[jIdx] = pb.m_vAx0 * tauP[0] + pb.m_vAx1 * tauP[1] + pb.m_vAx2 * tauP[2];
		}

		if (pulse)
			AllocateJointTorques();
	}

	protected string JointErrorString()
	{
		float sum = 0;
		int n = 0;
		string worst = "";
		float worstE = -1;
		string all = "";
		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			if (!jc.m_bValid)
				continue;
			sum += jc.m_fErrDeg;
			n++;
			all += string.Format(" %1=%2", jc.m_sName, Math.Round(jc.m_fErrDeg));
			if (jc.m_fErrDeg > worstE)
			{
				worstE = jc.m_fErrDeg;
				worst = jc.m_sName;
			}
		}
		if (n == 0)
			return "-";
		return string.Format("joint err mean=%1 deg worst=%2(%3) alloc residual=%4 |%5", sum / n, worst, worstE, m_fAllocResidual, all);
	}

	//------------------------------------------------------------------------------------------------
	// Joint probe: one joint at a time gets +torque then -torque about its flex axis while the others
	// hold; logs the response (should be POSITIVE) - checks signs and actuator reach
	//------------------------------------------------------------------------------------------------
	protected void UpdateJointProbe(bool pulse, float dt)
	{
		int nJ = m_aJointCtl.Count();
		m_fJProbeTime += dt;
		float slotF = Math.Floor(m_fJProbeTime / PROBE_SLOT);
		int k = slotF;
		float phase = m_fJProbeTime - slotF * PROBE_SLOT;
		for (int z = 0; z < nJ; z++)
			m_aAllocTau[z] = vector.Zero;
		if (k >= nJ)
			return;

		ARAG_JointCtl jc = m_aJointCtl[k];
		if (k != m_iJProbeJoint)
		{
			// new slot: every joint holds where it is now; record the probed joint's start angles
			m_iJProbeJoint = k;
			m_bJProbeReported = false;
			m_bJProbeMid = false;
			m_fJProbeResSum = 0;
			m_iJProbeResN = 0;
			foreach (ARAG_JointCtl jh : m_aJointCtl)
			{
				jh.m_vHa = jh.m_vRa;
				jh.m_vHb = jh.m_vRb;
				jh.m_vHc = jh.m_vRc;
			}
			JointRestAngles(jc, m_fJProbeFlex0, m_fJProbeAbd0);
			CsvEvent("PROBE " + jc.m_sName + " +tau");
		}

		bool pushing = phase < 2 * PROBE_PUSH;
		float sign = 1;
		if (phase >= PROBE_PUSH)
			sign = -1;
		if (phase >= PROBE_PUSH && !m_bJProbeMid)
		{
			m_bJProbeMid = true;
			JointRestAngles(jc, m_fJProbeFlexMid, m_fJProbeAbdMid);
			CsvEvent("PROBE " + jc.m_sName + " -tau");
		}

		for (int j = 0; j < nJ; j++)
		{
			ARAG_JointCtl jo = m_aJointCtl[j];
			if (!jo.m_bValid)
				continue;

			vector tauP = vector.Zero;
			if (j == k && pushing)
			{
				tauP = jo.m_vFlexAxis * (PROBE_TAU * sign * m_fStrength);
			}
			else
			{
				// hold: PD toward the orientation captured at slot start (swing only)
				vector e = (Cross(jo.m_vRa, jo.m_vHa) + Cross(jo.m_vRb, jo.m_vHb) + Cross(jo.m_vRc, jo.m_vHc)) * 0.5;
				vector boneDir = InBoneFrame(jo.m_ParentBone, (jo.m_ChildSite.m_vPos - jo.m_Pivot.m_vPos).Normalized());
				e = e - boneDir * vector.Dot(e, boneDir);
				vector om = jo.m_vOmega - boneDir * vector.Dot(jo.m_vOmega, boneDir);
				tauP = (e * JOINT_KP - om * JOINT_KD) * (jo.m_fStrength * m_fStrength);
				float tl = tauP.Length();
				float tmax = JOINT_TAU_MAX * jo.m_fStrength * m_fStrength;
				if (tl > tmax)
					tauP = tauP * (tmax / tl);
			}
			ARAG_Joint pb = jo.m_ParentBone;
			m_aAllocTau[j] = pb.m_vAx0 * tauP[0] + pb.m_vAx1 * tauP[1] + pb.m_vAx2 * tauP[2];
		}

		if (pulse)
		{
			AllocateJointTorques();
			if (pushing)
			{
				m_fJProbeResSum += m_fAllocResidual;
				m_iJProbeResN++;
			}
		}

		if (!pushing && !m_bJProbeReported)
		{
			m_bJProbeReported = true;
			float flex1;
			float abd1;
			JointRestAngles(jc, flex1, abd1);
			float dPlus = (m_fJProbeFlexMid - m_fJProbeFlex0) * Math.RAD2DEG;
			float dMinus = (flex1 - m_fJProbeFlexMid) * Math.RAD2DEG;
			float aPlus = (m_fJProbeAbdMid - m_fJProbeAbd0) * Math.RAD2DEG;
			float aMinus = (abd1 - m_fJProbeAbdMid) * Math.RAD2DEG;
			float res = 0;
			if (m_iJProbeResN > 0)
				res = m_fJProbeResSum / m_iJProbeResN;
			Print(string.Format("[ActiveRagdoll][jprobe] %1: RESPONSE flex=%2 deg (POSITIVE = correct)  [+tau %3, -tau %4]  cross abd=%5 deg  residual=%6  forceScale=%7",
				jc.m_sName, (dPlus - dMinus) * 0.5, dPlus, dMinus, (aPlus - aMinus) * 0.5, res, m_fLastForceScale), LogLevel.WARNING);
			CsvEvent("PROBE " + jc.m_sName + " done");
		}
	}

	//------------------------------------------------------------------------------------------------
	// Site ID test: push each site alone (+X, no pairing, guards off) and report which site's velocity
	// changed most. (Measures 0.35 s after the push - by then joints spread it, so "WRONG BODY" is common.)
	//------------------------------------------------------------------------------------------------
	protected void UpdateSiteIdTest(CharacterAnimationComponent animComp, bool pulse, float dt)
	{
		int n = m_aSiteList.Count();
		m_fSiteIdTime += dt;
		float slotF = Math.Floor(m_fSiteIdTime / SITEID_SLOT);
		int k = slotF;
		float phase = m_fSiteIdTime - slotF * SITEID_SLOT;
		m_bSiteIdPushing = false;
		if (k >= n)
			return;

		if (k != m_iSiteIdIdx)
		{
			m_iSiteIdIdx = k;
			m_bSiteIdStarted = false;
			m_bSiteIdReported = false;
		}

		if (phase >= SITEID_SETTLE && !m_bSiteIdStarted)
		{
			m_bSiteIdStarted = true;
			m_aSiteIdV0.Clear();
			foreach (ARAG_Joint js : m_aSiteList)
				m_aSiteIdV0.Insert(js.m_vVelWorld);
			CsvEvent("SITEID push " + m_aSiteList[k].m_sName);
		}

		// guards stay off from push start until the measurement
		m_bSiteIdPushing = phase >= SITEID_SETTLE && phase < SITEID_MEASURE;

		ARAG_Joint site = m_aSiteList[k];
		if (pulse && phase >= SITEID_SETTLE && phase < SITEID_SETTLE + SITEID_PUSH && site.m_bValid)
		{
			animComp.AddRagdollEffectorDamage(site.m_vPos, m_Owner.VectorToLocal(vector.Right), SITEID_FORCE, EFFECTOR_RADIUS, PULSE_INTERVAL * 1.2);
			if (m_bDebugDraw)
				Shape.CreateSphere(0xffff00ff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME, site.m_vWorld, EFFECTOR_RADIUS);
		}

		if (phase >= SITEID_MEASURE && !m_bSiteIdReported && m_bSiteIdStarted)
		{
			m_bSiteIdReported = true;
			int best = -1;
			int second = -1;
			float bestV = -1000;
			float secondV = -1000;
			float own = 0;
			string all = "";
			for (int i = 0; i < n; i++)
			{
				ARAG_Joint si = m_aSiteList[i];
				vector v0 = m_aSiteIdV0[i];
				vector v1 = si.m_vVelWorld;
				float dvx = v1[0] - v0[0];
				all += string.Format(" %1=%2", si.m_sName, Math.Round(dvx * 100) / 100);
				if (i == k)
					own = dvx;
				if (dvx > bestV)
				{
					second = best;
					secondV = bestV;
					best = i;
					bestV = dvx;
				}
				else if (dvx > secondV)
				{
					second = i;
					secondV = dvx;
				}
			}
			string verdict = "OK (pushed site responds most)";
			if (bestV < 0.05)
				verdict = "MISS (nothing responded - site is not on a body)";
			else if (best != k)
				verdict = "WRONG BODY? strongest response at " + m_aSiteList[best].m_sName;
			Print(string.Format("[ActiveRagdoll][siteid] push at %1: own dVx=%2  strongest=%3 (%4)  2nd=%5 (%6)  => %7 |%8",
				site.m_sName, own, m_aSiteList[best].m_sName, bestV, m_aSiteList[second].m_sName, secondV, verdict, all), LogLevel.WARNING);
		}
	}

	//------------------------------------------------------------------------------------------------
	// Axis test readout and rest dumps
	//------------------------------------------------------------------------------------------------
	//! Rotation of each hip/knee away from the spawn pose, as angles about the CHILD bone's own X/Y/Z axes
	//! (the frame character.ragdoll's JointMin/MaxLimits use). Note: our sign is opposite to the def's.
	protected string AxisAnglesString()
	{
		string s = "";
		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			string jn = jc.m_sName;
			if (!jc.m_bValid || !(jn.StartsWith("hip") || jn.StartsWith("knee")))
				continue;
			vector d = (Cross(jc.m_vR0a, jc.m_vRa) + Cross(jc.m_vR0b, jc.m_vRb) + Cross(jc.m_vR0c, jc.m_vRc)) * 0.5;
			float ax = vector.Dot(d, jc.m_vRa) * Math.RAD2DEG;
			float ay = vector.Dot(d, jc.m_vRb) * Math.RAD2DEG;
			float az = vector.Dot(d, jc.m_vRc) * Math.RAD2DEG;
			s += string.Format(" | %1: X=%2 Y=%3 Z=%4", jn, Math.Round(ax), Math.Round(ay), Math.Round(az));
		}
		return s;
	}

	//! Spawn pose of the bones we care about, character-local, with each bone's position as a fraction t
	//! along the Hips->Head line (torso), LeftArm->LeftHand (arm) or LeftLeg->LeftFoot (leg).
	protected void DumpRestBones(Animation anim)
	{
		if (s_bDumpedRest)
			return;
		s_bDumpedRest = true;

		array<string> torso = {"Hips", "Spine1", "Spine2", "Spine3", "Spine4", "Spine5", "Neck1", "Neck2", "Neck3", "Head", "LeftShoulder", "RightShoulder"};
		array<string> arm = {"LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandMiddle1"};
		array<string> leg = {"Hips", "LeftLeg", "LeftKnee", "LeftFoot", "LeftToe"};
		DumpChain("torso", "Hips", "Head", torso);
		DumpChain("arm", "LeftArm", "LeftHand", arm);
		DumpChain("leg", "LeftLeg", "LeftFoot", leg);
	}

	protected void DumpChain(string label, string fromBone, string toBone, array<string> bones)
	{
		vector a;
		vector b;
		if (!GetBonePos(fromBone, a) || !GetBonePos(toBone, b))
			return;
		vector axis = b - a;
		float len2 = axis.LengthSq();
		if (len2 < 0.0001)
			return;

		string line = string.Format("[ActiveRagdoll][rest] %1 (%2 -> %3, length %4 m):", label, fromBone, toBone, Math.Sqrt(len2));
		foreach (string bone : bones)
		{
			vector p;
			if (!GetBonePos(bone, p))
			{
				line += string.Format(" %1=?", bone);
				continue;
			}
			float t = vector.Dot(p - a, axis) / len2;
			line += string.Format(" %1[t=%2 pos=%3]", bone, t, p);
		}
		Print(line);
	}
}
