//------------------------------------------------------------------------------------------------
//! Active Ragdoll - core controller.
//!
//! Reforger's character ragdoll lives inside the character animation component; script gets no rigid
//! bodies (PhysicsRagdoll.GetRagdoll returns null on characters). What script CAN do:
//!   - read the ragdolled skeleton:  Animation.GetBoneMatrix(bone)  (model space = character local)
//!   - push a RUNNING ragdoll:       CharacterAnimationComponent.AddRagdollEffectorDamage(posLS, dirLS,
//!                                   force, radius, lifeTime)
//! A push hits every rigid body whose CENTRE lies within the radius, so each muscle pushes body centres
//! (sites) with a small radius. Body centres + masses are the exact ones from character.ragdoll.
//!
//! MUSCLES = spans: equal and opposite pushes on two sites ALONG the line between them, so they add no
//! net force and no net torque. A pose is a set of target span lengths taken from a model skeleton
//! (PoseModelPos) built from joint angles (PoseAngles) on an upright copy of the spawn pose.
//! Per pose, each body group is ACTIVE (track the pose), STIFF (hold its shape) or RELAXED (no force -
//! the ragdoll's own joint springs/limits apply).
//!
//! Behaviours: FLAIL -> FETAL (original demo), or PROGRAM (pose show / test programs).
//! Test-only code (effector calibration, joint-angle control, probes, test programs) lives in
//! Tests/ARAG_ActiveRagdollTestController.c, which extends this class through the hooks marked HOOK.
//!
//! DO NOT loop CharacterAnimationComponent.GetRagdollBone(i) to count bones: it isn't bounds-checked
//! and an out-of-range index crashes the engine.
//!
//! Reforger skeleton (joint = bone origin):
//!   Hips, Spine1..Spine5, Neck1..3, Head
//!   LeftShoulder (clavicle) -> LeftArm (shoulder) -> LeftForeArm (elbow) -> LeftHand (wrist)
//!   LeftLeg (hip joint / thigh) -> LeftKnee (knee) -> LeftFoot (ankle) -> LeftToe
//------------------------------------------------------------------------------------------------

enum ARAG_EBehavior
{
	WAITING,	//!< Ragdoll() requested, waiting for the animation component to report it
	FLAIL,
	FETAL,
	PROGRAM,	//!< program of pose / glide steps
	TEST,		//!< owned by a test subclass (see UpdateTest)
	RELEASED	//!< muscles off, engine blends the character back to animation
}

//------------------------------------------------------------------------------------------------
//! A tracked skeleton joint (bone) or an effector site (body centre).
class ARAG_Joint
{
	string m_sName;
	TNodeId m_iBone = -1;
	vector m_vPos;			//!< character-local, this frame
	vector m_vRestPos;		//!< character-local, spawn pose (calibration)
	bool m_bValid;

	// Virtual point: pos = SrcA + (SrcB - SrcA) * Lerp, unless anchored
	ARAG_Joint m_SrcA;
	ARAG_Joint m_SrcB;
	float m_fLerp;
	bool m_bVirtual;
	bool m_bSite;			//!< a body centre: receives effectors, counts for COM/spin
	float m_fGain = 1;		//!< whole-body dV per unit force at this site (gain compensation)
	float m_fReqSum;		//!< span force requested at this site this pulse (pair scaling)

	// Anchored site: fixed offset in a bone's own frame (a body is rigid with its bone)
	ARAG_Joint m_Anchor;
	vector m_vAnchorOffset;
	bool m_bAnchored;
	vector m_vAx0;			//!< bones: axes this frame (character-local)
	vector m_vAx1;
	vector m_vAx2;

	float m_fWeight = 1;	//!< body mass (character.ragdoll units)
	vector m_vForce;		//!< accumulated MUSCLE force this pulse (character-local)
	vector m_vStabForce;	//!< accumulated STABILISER force this pulse - has priority
	vector m_vSentWorld;	//!< force actually sent on the last pulse (world), for gain learning
	vector m_vWorld;		//!< world position this frame
	vector m_vPrevWorld;
	vector m_vVelWorld;		//!< smoothed world velocity
	bool m_bHasPrevWorld;
}

//------------------------------------------------------------------------------------------------
//! FLAIL muscle: pushes a site, reaction on its parent site.
class ARAG_FlailMuscle
{
	ARAG_Joint m_Joint;
	ARAG_Joint m_Parent;
	float m_fScale;
	vector m_vDir;
	float m_fTimer;
}

//------------------------------------------------------------------------------------------------
//! Span muscle between two sites: pulls/pushes toward a target length along the line between them.
class ARAG_Span
{
	string m_sName;
	ARAG_Joint m_A;
	ARAG_Joint m_B;
	float m_fStrength;

	ref array<float> m_aPoseLen = {};	//!< target length per static pose code (index = pose)
	float m_fDyn;			//!< per-frame target for animated poses (POSE_KICK)
	float m_fDynGain = 1;	//!< per-frame strength multiplier for animated poses
	int m_iMode = 2;		//!< this step: 0 RELAXED (no force), 1 STIFF (hold length at step start), 2 ACTIVE
	float m_fStiffLen;		//!< STIFF target: length captured at step start
	float m_fReq;			//!< this pulse: requested force (signed, + = contract)
	vector m_vDir;			//!< this pulse: unit A->B
	float m_fPrevDist;
	float m_fRate;			//!< d(length)/dt, smoothed
	bool m_bHasPrev;
}

//------------------------------------------------------------------------------------------------
//! Joint READOUT: child bone orientation relative to the parent bone, vs the spawn pose. Used for the
//! "reached flex" log, labels and telemetry. (The test controller also drives these joints.)
class ARAG_JointCtl
{
	string m_sName;
	ARAG_Joint m_ParentSite;	//!< sites (body centres) either side of the joint
	ARAG_Joint m_ChildSite;
	ARAG_Joint m_Pivot;			//!< joint origin (rotation centre)
	ARAG_Joint m_ParentBone;	//!< bones whose matrices give the orientations
	ARAG_Joint m_ChildBone;
	int m_iSide;				//!< -1 left, 0 centre, 1 right
	float m_fStrength = 1;

	// rest (spawn pose), in the parent bone's frame
	vector m_vR0a;
	vector m_vR0b;
	vector m_vR0c;
	vector m_vFlexAxis;
	vector m_vAbdAxis;
	bool m_bCalibrated;

	// runtime: child axes in the parent frame, previous frame, relative angular velocity (parent frame)
	vector m_vRa;
	vector m_vRb;
	vector m_vRc;
	vector m_vPa;
	vector m_vPb;
	vector m_vPc;
	bool m_bHasPrev;
	vector m_vOmega;
	bool m_bValid;

	// used by the test controller only (joint-angle control / probe)
	float m_fErrDeg;
	int m_iChildIdx = -1;
	vector m_vHa;
	vector m_vHb;
	vector m_vHc;
}

//------------------------------------------------------------------------------------------------
//! One step of a program.
class ARAG_ProgramStep
{
	string m_sLabel;
	float m_fDuration;
	int m_iPose;			//!< pose code (ARAG_ActiveRagdollController.POSE_*), 0 = no pose
	vector m_vVel;			//!< stabiliser target velocity (world)
	bool m_bLin;			//!< linear guard on
	bool m_bSpin;			//!< spin guard on
	bool m_bOrient;			//!< upright + heading couples on
	bool m_bFlail;

	void ARAG_ProgramStep(string label, float duration, int pose, vector vel, bool lin, bool spin, bool orient, bool flail)
	{
		m_sLabel = label;
		m_fDuration = duration;
		m_iPose = pose;
		m_vVel = vel;
		m_bLin = lin;
		m_bSpin = spin;
		m_bOrient = orient;
		m_bFlail = flail;
	}
}

//------------------------------------------------------------------------------------------------
class ARAG_ActiveRagdollController
{
	// Pose codes ---------------------------------------------------------------------------------
	static const int POSE_NONE = 0;
	static const int POSE_TPOSE = 1;
	static const int POSE_ATTENTION = 2;
	static const int POSE_CURLED = 3;
	static const int POSE_ELBOW_L = 5;		//!< left elbow fully bent (only the left arm active)
	static const int POSE_KNEE_L = 6;		//!< left knee fully bent (only the left leg active)
	static const int POSE_SITTING = 7;
	static const int POSE_HANDS_FACE = 8;	//!< arms only
	static const int POSE_FETAL_ARMS_UP = 9;
	static const int POSE_KICK = 25;		//!< animated: legs "running" (UpdateKickTargets)
	static const int POSE_LAST_STATIC = 24;	//!< span lengths precomputed for pose codes 0..this

	// Effectors ----------------------------------------------------------------------------------
	static const float WAIT_TIMEOUT = 3.0;
	static const float PULSE_INTERVAL = 0.05;	//!< s between effector pulses
	//! An effector applies its full force to EVERY body whose centre is inside its sphere: push body
	//! centres with a radius small enough to touch exactly one body.
	static const float EFFECTOR_RADIUS = 0.07;
	//! Effectors saturate (~80). Forces are summed per site in script; if any site would exceed the cap,
	//! all muscle forces are scaled by the same factor so action/reaction pairs stay balanced.
	static const float EFFECTOR_CAP = 80.0;

	// Flail --------------------------------------------------------------------------------------
	static const float FLAIL_FORCE = 30.0;
	static const float FLAIL_REROLL_MIN = 0.12;
	static const float FLAIL_REROLL_MAX = 0.35;

	// Guards (stabiliser) ------------------------------------------------------------------------
	//! Feedback on the whole body: linear (centre-of-mass velocity toward a target) and spin damping.
	//! These are whole-body pushes ("invisible hand") - programs turn them off for final/gravity runs.
	static const float COM_KD = 90.0;			//!< total force per m/s of centre-of-mass velocity
	static const float COM_MAX_FORCE = 200.0;	//!< total, shared across all sites
	static const float SPIN_KD = 236.0;			//!< per-unit-mass force per (rad/s x m)
	static const float SPIN_MAX_FORCE = 45.0;	//!< per site
	static const float ORIENT_K = 40.0;			//!< upright couple: force per unit tilt
	static const float ORIENT_YAW_K = 25.0;
	static const float ORIENT_MAX = 30.0;
	static const float MAX_VEL = 15.0;			//!< clamp for finite-difference spikes
	static const float MAX_RATE = 10.0;			//!< span length rate clamp

	// Span muscles -------------------------------------------------------------------------------
	static const float POSE_RAMP_TIME = 0.1;	//!< s: full strength almost immediately at a step start
	//! Force law: f = maxF * x / sqrt(1 + x^2), x = err / POSE_SOFT_ERR -> FULL force while far from the
	//! target, fading to zero over the last few cm, plus damping on the span's rate of change.
	static const float POSE_MAX = 60.0;			//!< per-span force at full error (x strengths)
	static const float POSE_SOFT_ERR = 0.04;	//!< m
	static const float POSE_KD = 12.0;			//!< per m/s of span length change
	//! Per-site total span force (x strength). Spans are scaled PER PAIR by the more overloaded end, so
	//! both ends of a span always get the same force.
	static const float MUSCLE_BUDGET = 60.0;
	//! Torso spans (pelvis/chest/skull/upper arms) are stronger: distance muscles meet leg targets the
	//! cheapest way, and folding the spine is far cheaper than bending the hips (kick hunched over).
	static const float TORSO_SPAN_STRENGTH = 4.0;

	// Keep-awake ---------------------------------------------------------------------------------
	//! A ragdoll whose bones stop moving relative to each other falls asleep and ignores effectors.
	static const float JITTER_FORCE = 8.0;		//!< tiny zero-sum pair between two random sites each pulse
	static const float BREATH_AMP = 0.025;		//!< m: every span target oscillates a little (own phase)
	static const float BREATH_FREQ = 0.8;		//!< Hz
	static const float FROZEN_TIME = 0.4;		//!< s of exactly repeating bone positions = asleep

	// Online gain learning (zero-g only) -----------------------------------------------------------
	//! In zero-g every change of the centre-of-mass velocity comes from our own effectors, so after each
	//! pulse each site's gain moves to explain it (normalised LMS); gains are renormalised to a fixed mean
	//! so only their ratios are learned.
	static const float ADAPT_MU = 0.01;
	static const float PULSES_PER_GAIN = 12;
	static const float GAIN_MIN = 0.008;
	static const float GAIN_MAX = 0.08;

	static const float JOINT_MAX_OMEGA = 20.0;	//!< joint readout: clamp relative angular velocity

	//! Full-rate telemetry: one CSV row per pulse to $profile (Workbench profile folder), appended in
	//! ~1 s batches so the file is always current.
	static const string CSV_PATH = "$profile:ActiveRagdoll_telemetry.csv";

	// Settings (set by the director) -------------------------------------------------------------
	float m_fStrength = 1.0;		//!< global muscle multiplier
	float m_fFetalStrength = 1.0;	//!< extra multiplier for the FETAL behaviour
	bool m_bProgramMode;			//!< run a program instead of flail -> fetal
	bool m_bGlides = true;			//!< programs use +/-X glide steps + guards (off = muscles only)
	bool m_bAdaptGains;				//!< learn gains online (zero-g only)
	bool m_bZeroG;					//!< world gravity is (near) zero
	bool m_bDebugDraw;				//!< draw span lines and pushes
	bool m_bLabels;					//!< named markers at body centres and joint pivots
	bool m_bLabelBones;				//!< also label the raw skeleton bones
	bool m_bTelemetry;				//!< write the CSV

	float m_fKickFreq = 1.6;		//!< kick cycles per second
	float m_fKickStrength = 1.0;	//!< overall kick muscle multiplier
	float m_fKickDownBoost = 1.0;	//!< extra multiplier while a leg thrusts down/out

	//! FATIGUE. From ragdoll start: strength 1 -> 0 over m_fFatigueStrengthTime s; threshold 0 -> 1 over
	//! m_fFatigueThresholdTime s (a span whose demand, as a fraction of its max, is below the threshold
	//! gets 0 force - small efforts drop out first). 0 disables a curve.
	float m_fFatigueStrengthTime = 0;
	float m_fFatigueThresholdTime = 0;

	// State --------------------------------------------------------------------------------------
	protected IEntity m_Owner;
	protected ARAG_EBehavior m_eBehavior = ARAG_EBehavior.RELEASED;
	protected float m_fStateTime;
	protected float m_fWaitTime;
	protected float m_fFlailDuration;
	protected float m_fFetalDuration;
	protected float m_fPulseTimer;

	protected bool m_bResolved;
	protected bool m_bResolveOk;
	protected bool m_bCalibrated;
	protected ref array<ref ARAG_Joint> m_aJoints = {};
	protected ref array<ref ARAG_FlailMuscle> m_aFlail = {};
	protected ref array<ref ARAG_Span> m_aPoseSpans = {};
	protected ref array<ref ARAG_JointCtl> m_aJointCtl = {};
	protected ref array<ARAG_Joint> m_aSiteList = {};	//!< the 11 sites (pelvis first), tree order
	protected ref array<int> m_aSiteParent = {};		//!< parent index per site (-1 = root)
	protected ARAG_Joint m_Hips;
	protected ARAG_Joint m_pPelvis;
	protected ARAG_Joint m_pSkull;
	protected ARAG_Joint m_pUpperArmL;
	protected ARAG_Joint m_pUpperArmR;
	protected ARAG_Joint m_FwdLeft;		//!< bones used for the body forward axis
	protected ARAG_Joint m_FwdRight;
	protected ARAG_Joint m_FwdHead;

	// whole body (world space)
	protected vector m_vComWorld;
	protected vector m_vComVelWorld;
	protected vector m_vSpinWorld;		//!< whole-body angular velocity estimate (rad/s)

	//! Per-site gain (whole-body dV/F). Forces are divided by gain so every site delivers the same
	//! momentum per unit force.
	protected static ref map<string, float> s_mGains;
	protected static bool s_bLoggedSkeleton;

	// gain learning
	protected vector m_vVelAtPulse;
	protected bool m_bHaveSent;
	protected float m_fGainLogTimer;
	protected float m_fGainMeanRef;

	// keep-awake / sleep
	protected float m_fBreathTime;
	protected float m_fFrozenTime;
	protected bool m_bFrozen;
	protected ref array<vector> m_aFrozenLastPos = {};

	// program
	protected ref array<ref ARAG_ProgramStep> m_aProgram = {};
	protected int m_iProgStep;
	protected int m_iProgLoop;
	protected float m_fProgStepTime;
	protected float m_fProgTelemetryTimer;
	protected vector m_vStepStartVel;
	protected float m_fStepStartSpin;
	protected vector m_vTargetVelWorld;		//!< stabiliser aims for this COM velocity (world)
	protected bool m_bStabLinear = true;
	protected float m_fLastForceScale = 1;	//!< muscle scale applied by FlushForces on the last pulse

	// pose model
	protected float m_fTorsoPitch;			//!< deg the spawn torso leans forward
	protected float m_fKickHipL;
	protected float m_fKickHipR;
	protected float m_fKickKneeL;
	protected float m_fKickKneeR;
	protected float m_fFatigueTime;

	// telemetry
	protected ref array<string> m_aCsvRows = {};
	protected float m_fCsvFlushTimer;
	protected float m_fCsvClock;
	protected bool m_bCsvHeader;
	protected string m_sCsvEvent;			//!< one-shot note written into the next row

	//------------------------------------------------------------------------------------------------
	void ARAG_ActiveRagdollController(IEntity character)
	{
		m_Owner = character;
	}

	IEntity GetOwner() { return m_Owner; }
	ARAG_EBehavior GetBehavior() { return m_eBehavior; }
	bool IsFinished() { return m_eBehavior == ARAG_EBehavior.RELEASED; }

	//------------------------------------------------------------------------------------------------
	//! Puts the character into ragdoll and starts the behaviour (program, or flail -> fetal).
	bool Start(float flailDuration, float fetalDuration)
	{
		CharacterControllerComponent controller = GetController();
		if (!controller || controller.IsDead())
			return false;

		// The animation component needs a moment after the previous ragdoll ends
		CharacterAnimationComponent animComp = GetAnimComp();
		if (!animComp || animComp.IsRagdollActive())
			return false;

		Animation anim = m_Owner.GetAnimation();
		if (!anim || !Resolve(anim))
			return false;

		if (!m_bCalibrated)
			Calibrate(anim);

		m_fFlailDuration = flailDuration;
		m_fFetalDuration = fetalDuration;

		controller.Ragdoll();
		controller.RefreshRagdoll(10000.0); // endless until we release it

		foreach (ARAG_FlailMuscle f : m_aFlail)
			f.m_fTimer = 0;
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			sp.m_bHasPrev = false;
			sp.m_iMode = 2;
		}
		foreach (ARAG_Joint jr : m_aJoints)
			jr.m_bHasPrevWorld = false;
		m_vComVelWorld = vector.Zero;
		m_vSpinWorld = vector.Zero;

		m_fWaitTime = 0;
		m_fPulseTimer = 0;
		m_fFatigueTime = 0;
		SetBehavior(ARAG_EBehavior.WAITING);
		return true;
	}

	//------------------------------------------------------------------------------------------------
	//! Stops the muscles and lets the engine blend the character back into animation.
	void Release()
	{
		if (m_eBehavior == ARAG_EBehavior.RELEASED)
			return;

		CharacterControllerComponent controller = GetController();
		if (controller)
			controller.RefreshRagdoll(0.0);

		if (m_bTelemetry)
		{
			CsvEvent("RELEASED");
			m_aCsvRows.Insert(CsvRow());
			CsvFlush();
		}

		SetBehavior(ARAG_EBehavior.RELEASED);
	}

	//------------------------------------------------------------------------------------------------
	void Update(float timeSlice)
	{
		if (m_eBehavior == ARAG_EBehavior.RELEASED)
			return;

		if (!m_Owner)
		{
			m_eBehavior = ARAG_EBehavior.RELEASED;
			return;
		}

		if (timeSlice <= 0)
			return;

		CharacterControllerComponent controller = GetController();
		CharacterAnimationComponent animComp = GetAnimComp();
		if (!controller || !animComp || controller.IsDead())
		{
			SetBehavior(ARAG_EBehavior.RELEASED);
			return;
		}

		m_fStateTime += timeSlice;

		if (m_eBehavior == ARAG_EBehavior.WAITING)
		{
			m_fWaitTime += timeSlice;
			if (animComp.IsRagdollActive())
			{
				if (OnRagdollActive())
					return;
				if (m_bProgramMode)
					StartProgram();
				else
					SetBehavior(ARAG_EBehavior.FLAIL);
			}
			else if (m_fWaitTime > WAIT_TIMEOUT)
			{
				Print(string.Format("[ActiveRagdoll] Ragdoll never started on %1", m_Owner), LogLevel.WARNING);
				SetBehavior(ARAG_EBehavior.RELEASED);
			}
			return;
		}

		// Engine ended the ragdoll on its own (e.g. got up) -> we're done
		if (!animComp.IsRagdollActive())
		{
			SetBehavior(ARAG_EBehavior.RELEASED);
			return;
		}

		controller.RefreshRagdoll(10000.0);

		Animation anim = m_Owner.GetAnimation();
		if (!anim)
			return;

		m_fBreathTime += timeSlice;

		// Sample every frame (for rates), push only on pulse ticks
		SampleJoints(anim);
		SampleWorld(timeSlice);
		SampleSpans(timeSlice);
		SampleJointCtl(timeSlice);
		if (m_bLabels)
			DrawLabels();

		m_fPulseTimer -= timeSlice;
		bool pulse = m_fPulseTimer <= 0;
		if (pulse)
			m_fPulseTimer += PULSE_INTERVAL;
		if (m_fPulseTimer < 0)
			m_fPulseTimer = 0;

		if (pulse)
			AdaptGains();
		m_fGainLogTimer -= timeSlice;
		if (m_fGainLogTimer <= 0)
		{
			m_fGainLogTimer = 5.0;
			if (m_bAdaptGains && m_bZeroG)
				LogGains();
		}

		switch (m_eBehavior)
		{
			case ARAG_EBehavior.FLAIL:
			{
				UpdateFlail(animComp, timeSlice, pulse);
				if (m_fStateTime >= m_fFlailDuration)
					SetBehavior(ARAG_EBehavior.FETAL);
				break;
			}
			case ARAG_EBehavior.FETAL:
			{
				UpdateFetal(animComp, timeSlice, pulse);
				if (m_fStateTime >= m_fFetalDuration)
					Release();
				break;
			}
			case ARAG_EBehavior.PROGRAM:
			{
				UpdateProgram(animComp, timeSlice, pulse);
				break;
			}
			case ARAG_EBehavior.TEST:
			{
				UpdateTest(animComp, pulse);
				break;
			}
		}

		if (m_bTelemetry)
			CsvTick(timeSlice, pulse);

		// flail / fetal: guards on, pushes sent here (PROGRAM and TEST send their own)
		if (pulse && (m_eBehavior == ARAG_EBehavior.FLAIL || m_eBehavior == ARAG_EBehavior.FETAL))
		{
			Stabilize(animComp, m_eBehavior == ARAG_EBehavior.FETAL);
			FlushForces(animComp);
		}
	}

	//------------------------------------------------------------------------------------------------
	// HOOKS (overridden by the test controller)
	//------------------------------------------------------------------------------------------------
	//! HOOK: the ragdoll just became active. Return true if a test took over (set the behaviour itself).
	protected bool OnRagdollActive() { return false; }
	//! HOOK: behaviour TEST, every frame.
	protected void UpdateTest(CharacterAnimationComponent animComp, bool pulse) {}
	//! HOOK: after Resolve built the joints, sites, spans and joint readouts.
	protected void OnResolved() {}
	//! HOOK: after Calibrate captured the spawn pose.
	protected void OnCalibrated(Animation anim) {}
	//! HOOK: a program step with a pose this class doesn't handle. Return true if handled.
	protected bool UpdateTestPose(ARAG_ProgramStep st, CharacterAnimationComponent animComp, float ramp, bool pulse, float dt) { return false; }
	//! HOOK: true = skip the guards and jitter this pulse (e.g. a test is pushing raw).
	protected bool SuppressGuards(ARAG_ProgramStep st) { return false; }
	//! HOOK: program step boundaries.
	protected void OnStepStarted(ARAG_ProgramStep st) {}
	protected void OnStepEnded(ARAG_ProgramStep prev) {}
	//! HOOK: true = keep a sleeping ragdoll instead of releasing it.
	protected bool KeepWhenAsleep() { return false; }

	//------------------------------------------------------------------------------------------------
	protected void SetBehavior(ARAG_EBehavior behavior)
	{
		m_eBehavior = behavior;
		m_fStateTime = 0;
	}

	protected CharacterControllerComponent GetController()
	{
		if (!m_Owner)
			return null;
		return CharacterControllerComponent.Cast(m_Owner.FindComponent(CharacterControllerComponent));
	}

	protected CharacterAnimationComponent GetAnimComp()
	{
		if (!m_Owner)
			return null;
		return CharacterAnimationComponent.Cast(m_Owner.FindComponent(CharacterAnimationComponent));
	}

	protected ARAG_Joint FindJoint(string name)
	{
		foreach (ARAG_Joint j : m_aJoints)
		{
			if (j.m_sName == name)
				return j;
		}
		return null;
	}

	//------------------------------------------------------------------------------------------------
	// Skeleton, sites, spans
	//------------------------------------------------------------------------------------------------
	//! NOTE: TNodeId from GetBoneIndex is an opaque, hash-like node ID, NOT an array index - negative
	//! values are valid. The only reliable "found" check is whether GetBoneMatrix succeeds.
	protected ARAG_Joint AddJoint(Animation anim, array<string> allNames, string name, inout string diag)
	{
		if (allNames.Find(name) < 0)
		{
			diag += string.Format(" %1[NOT IN SKELETON]", name);
			return null;
		}

		TNodeId id = anim.GetBoneIndex(name);
		vector mat[4];
		bool matOk = anim.GetBoneMatrix(id, mat);
		diag += string.Format(" %1[id=%2 mat=%3]", name, id, matOk);
		if (!matOk)
			return null;

		ARAG_Joint j = new ARAG_Joint();
		j.m_sName = name;
		j.m_iBone = id;
		j.m_bValid = true;
		m_aJoints.Insert(j);
		return j;
	}

	//! Site (body centre) attached to a bone at character.ragdoll's Offset (bone frame) with its Mass.
	//! A/B give a fallback position (segment lerp) if the bone is missing.
	protected ARAG_Joint AddBodySite(string name, ARAG_Joint a, ARAG_Joint b, float t, ARAG_Joint bone, vector offset, float mass, int parentIdx)
	{
		if (!a || !b)
		{
			Print("[ActiveRagdoll] Site skipped (missing joint): " + name, LogLevel.WARNING);
			return null;
		}
		ARAG_Joint j = new ARAG_Joint();
		j.m_sName = name;
		j.m_SrcA = a;
		j.m_SrcB = b;
		j.m_fLerp = t;
		j.m_bVirtual = true;
		j.m_bSite = true;
		j.m_fWeight = mass;
		if (bone && !bone.m_bVirtual)
		{
			j.m_Anchor = bone;
			j.m_vAnchorOffset = offset;
			j.m_bAnchored = true;
		}
		m_aJoints.Insert(j);
		m_aSiteList.Insert(j);
		m_aSiteParent.Insert(parentIdx);
		return j;
	}

	protected void AddPoseSpan(ARAG_Joint a, ARAG_Joint b, float strength = 1)
	{
		if (!a || !b)
			return;
		ARAG_Span sp = new ARAG_Span();
		sp.m_sName = a.m_sName + "-" + b.m_sName;
		sp.m_A = a;
		sp.m_B = b;
		sp.m_fStrength = strength;
		m_aPoseSpans.Insert(sp);
	}

	protected void AddJointCtl(string name, ARAG_Joint parentSite, ARAG_Joint childSite, ARAG_Joint pivot, ARAG_Joint parentBone, ARAG_Joint childBone, int side, float strength)
	{
		if (!parentSite || !childSite || !pivot || !parentBone || !childBone || parentBone.m_bVirtual || childBone.m_bVirtual)
		{
			Print("[ActiveRagdoll] Joint readout skipped (missing joint): " + name, LogLevel.WARNING);
			return;
		}
		ARAG_JointCtl jc = new ARAG_JointCtl();
		jc.m_sName = name;
		jc.m_ParentSite = parentSite;
		jc.m_ChildSite = childSite;
		jc.m_Pivot = pivot;
		jc.m_ParentBone = parentBone;
		jc.m_ChildBone = childBone;
		jc.m_iSide = side;
		jc.m_fStrength = strength;
		m_aJointCtl.Insert(jc);
	}

	protected void AddFlail(ARAG_Joint joint, ARAG_Joint parent, float scale)
	{
		if (!joint || !parent)
			return;
		ARAG_FlailMuscle f = new ARAG_FlailMuscle();
		f.m_Joint = joint;
		f.m_Parent = parent;
		f.m_fScale = scale;
		m_aFlail.Insert(f);
	}

	//------------------------------------------------------------------------------------------------
	protected bool Resolve(Animation anim)
	{
		if (m_bResolved)
			return m_bResolveOk;
		m_bResolved = true;

		array<string> all = {};
		anim.GetBoneNames(all);

		string diag = "[ActiveRagdoll] Joints:";
		m_Hips = AddJoint(anim, all, "Hips", diag);
		ARAG_Joint spine1 = AddJoint(anim, all, "Spine1", diag);
		ARAG_Joint spine2 = AddJoint(anim, all, "Spine2", diag);
		ARAG_Joint spine3 = AddJoint(anim, all, "Spine3", diag);	// the chest BODY's bone
		ARAG_Joint neck1 = AddJoint(anim, all, "Neck1", diag);
		ARAG_Joint head = AddJoint(anim, all, "Head", diag);

		ARAG_Joint shoulderL = AddJoint(anim, all, "LeftArm", diag);
		ARAG_Joint elbowL = AddJoint(anim, all, "LeftForeArm", diag);
		ARAG_Joint wristL = AddJoint(anim, all, "LeftHand", diag);
		ARAG_Joint shoulderR = AddJoint(anim, all, "RightArm", diag);
		ARAG_Joint elbowR = AddJoint(anim, all, "RightForeArm", diag);
		ARAG_Joint wristR = AddJoint(anim, all, "RightHand", diag);

		ARAG_Joint hipL = AddJoint(anim, all, "LeftLeg", diag);
		ARAG_Joint kneeL = AddJoint(anim, all, "LeftKnee", diag);
		ARAG_Joint ankleL = AddJoint(anim, all, "LeftFoot", diag);
		ARAG_Joint hipR = AddJoint(anim, all, "RightLeg", diag);
		ARAG_Joint kneeR = AddJoint(anim, all, "RightKnee", diag);
		ARAG_Joint ankleR = AddJoint(anim, all, "RightFoot", diag);

		if (!s_bLoggedSkeleton)
		{
			s_bLoggedSkeleton = true;
			Print(diag);
		}

		if (!m_Hips || !spine3 || !head)
		{
			Print("[ActiveRagdoll] No usable Hips/Spine3/Head", LogLevel.ERROR);
			m_bResolveOk = false;
			return false;
		}
		m_FwdLeft = shoulderL;
		m_FwdRight = shoulderR;
		m_FwdHead = head;

		// SITES = the 11 rigid bodies of character.ragdoll: bone + Offset (bone frame), Mass. Chest body =
		// Spine3 (belly + chest colliders); hands/feet belong to the forearm/shin bodies. Tree order.
		//                               name         fallback lerp            bone       offset                          mass   parent
		ARAG_Joint pelvis    = AddBodySite("pelvis",    spine1, spine2, 0.5,    m_Hips,    Vector(0, 0.074, 0.004),        0.4,   -1);	// 0
		ARAG_Joint chest     = AddBodySite("chest",     m_Hips, head, 0.62,     spine3,    Vector(0, 0.267, 0.016),        0.6,   0);	// 1
		ARAG_Joint skull     = AddBodySite("skull",     neck1, head, 1.6,       head,      Vector(0, 0.05, 0),             0.025, 1);	// 2
		ARAG_Joint upperArmL = AddBodySite("upperArmL", shoulderL, elbowL, 0.5, shoulderL, Vector(0, 0.143, 0),            0.07,  1);	// 3
		ARAG_Joint foreArmL  = AddBodySite("foreArmL",  elbowL, wristL, 0.5,    elbowL,    Vector(0.006, 0.147, 0.006),    0.1,   3);	// 4
		ARAG_Joint upperArmR = AddBodySite("upperArmR", shoulderR, elbowR, 0.5, shoulderR, Vector(0, -0.143, 0),           0.07,  1);	// 5
		ARAG_Joint foreArmR  = AddBodySite("foreArmR",  elbowR, wristR, 0.5,    elbowR,    Vector(-0.006, -0.147, -0.006), 0.1,   5);	// 6
		ARAG_Joint thighL    = AddBodySite("thighL",    hipL, kneeL, 0.5,       hipL,      Vector(0, 0.208, 0),            0.2,   0);	// 7
		ARAG_Joint shinL     = AddBodySite("shinL",     kneeL, ankleL, 0.5,     kneeL,     Vector(0, 0.204, 0),            0.15,  7);	// 8
		ARAG_Joint thighR    = AddBodySite("thighR",    hipR, kneeR, 0.5,       hipR,      Vector(0, -0.208, 0),           0.2,   0);	// 9
		ARAG_Joint shinR     = AddBodySite("shinR",     kneeR, ankleR, 0.5,     kneeR,     Vector(0, -0.204, 0),           0.15,  9);	// 10
		ApplyGains();

		m_pPelvis = pelvis;
		m_pSkull = skull;
		m_pUpperArmL = upperArmL;
		m_pUpperArmR = upperArmR;

		// POSE SPANS: enough distances between body centres to pin the shape. The chest/stomach is the
		// centre everything moves around (no skull<->limb spans: the 1 kg skull yanked the head).
		m_aPoseSpans.Clear();
		AddPoseSpan(skull, chest, TORSO_SPAN_STRENGTH);
		AddPoseSpan(skull, pelvis, TORSO_SPAN_STRENGTH);
		AddPoseSpan(chest, pelvis, TORSO_SPAN_STRENGTH);
		AddPoseSpan(upperArmL, upperArmR, TORSO_SPAN_STRENGTH);
		AddPoseSpan(upperArmL, chest, TORSO_SPAN_STRENGTH);		AddPoseSpan(upperArmR, chest, TORSO_SPAN_STRENGTH);
		AddPoseSpan(upperArmL, pelvis, TORSO_SPAN_STRENGTH);	AddPoseSpan(upperArmR, pelvis, TORSO_SPAN_STRENGTH);
		AddPoseSpan(foreArmL, foreArmR);
		AddPoseSpan(thighL, thighR);
		AddPoseSpan(shinL, shinR);
		AddPoseSpan(foreArmL, upperArmL, 3);	AddPoseSpan(foreArmR, upperArmR, 3);	// elbow flexors beat the def's arm springs
		AddPoseSpan(foreArmL, chest, 2);		AddPoseSpan(foreArmR, chest, 2);
		AddPoseSpan(foreArmL, pelvis);			AddPoseSpan(foreArmR, pelvis);
		AddPoseSpan(foreArmL, thighL);			AddPoseSpan(foreArmR, thighR);
		AddPoseSpan(thighL, pelvis);			AddPoseSpan(thighR, pelvis);
		AddPoseSpan(thighL, chest, 2);			AddPoseSpan(thighR, chest, 2);
		AddPoseSpan(shinL, thighL);				AddPoseSpan(shinR, thighR);
		AddPoseSpan(shinL, pelvis);				AddPoseSpan(shinR, pelvis);
		AddPoseSpan(shinL, chest, 2);			AddPoseSpan(shinR, chest, 2);	// long lever that notices hip bend

		// JOINT READOUT:  name        parent site child site  pivot      parent bone child bone  side strength
		m_aJointCtl.Clear();
		AddJointCtl("spine",     pelvis,    chest,     spine3,    m_Hips,    spine3,    0,  1.5);
		AddJointCtl("neck",      chest,     skull,     head,      spine3,    head,      0,  0.7);
		AddJointCtl("shoulderL", chest,     upperArmL, shoulderL, spine3,    shoulderL, -1, 1.0);
		AddJointCtl("shoulderR", chest,     upperArmR, shoulderR, spine3,    shoulderR, 1,  1.0);
		AddJointCtl("elbowL",    upperArmL, foreArmL,  elbowL,    shoulderL, elbowL,    -1, 0.7);
		AddJointCtl("elbowR",    upperArmR, foreArmR,  elbowR,    shoulderR, elbowR,    1,  0.7);
		AddJointCtl("hipL",      pelvis,    thighL,    hipL,      m_Hips,    hipL,      -1, 1.5);
		AddJointCtl("hipR",      pelvis,    thighR,    hipR,      m_Hips,    hipR,      1,  1.5);
		AddJointCtl("kneeL",     thighL,    shinL,     kneeL,     hipL,      kneeL,     -1, 1.0);
		AddJointCtl("kneeR",     thighR,    shinR,     kneeR,     hipR,      kneeR,     1,  1.0);

		// FLAIL: segment pushed, the segment it hangs from takes the reaction
		AddFlail(chest, pelvis, 0.4);
		AddFlail(skull, chest, 0.4);
		AddFlail(upperArmL, chest, 0.8);
		AddFlail(upperArmR, chest, 0.8);
		AddFlail(foreArmL, upperArmL, 1.2);
		AddFlail(foreArmR, upperArmR, 1.2);
		AddFlail(thighL, pelvis, 0.8);
		AddFlail(thighR, pelvis, 0.8);
		AddFlail(shinL, thighL, 1.2);
		AddFlail(shinR, thighR, 1.2);

		Print(string.Format("[ActiveRagdoll] %1 joints, %2 sites, %3 pose spans, %4 joint readouts", m_aJoints.Count(), m_aSiteList.Count(), m_aPoseSpans.Count(), m_aJointCtl.Count()));
		OnResolved();

		m_bResolveOk = true;
		return true;
	}

	//------------------------------------------------------------------------------------------------
	//! Captures the spawn pose: rest positions, pose span targets, joint readout rest orientations.
	protected void Calibrate(Animation anim)
	{
		SampleJoints(anim);
		foreach (ARAG_Joint j : m_aJoints)
			j.m_vRestPos = j.m_vPos;

		string log = "[ActiveRagdoll] Sites:";
		foreach (ARAG_Joint s : m_aSiteList)
		{
			if (s.m_Anchor)
				log += string.Format(" %1@%2%3", s.m_sName, s.m_Anchor.m_sName, s.m_vAnchorOffset);
		}
		Print(log);

		ComputePoseTargets();
		CalibrateJoints();
		OnCalibrated(anim);
		m_bCalibrated = true;
	}

	//------------------------------------------------------------------------------------------------
	//! Copies gains from the static table (defaults on first use) onto the sites.
	protected void ApplyGains()
	{
		if (!s_mGains)
		{
			s_mGains = new map<string, float>();
			// learned online in zero-g (stable over several program loops)
			s_mGains.Set("pelvis", 0.046);
			s_mGains.Set("chest", 0.037);
			s_mGains.Set("skull", 0.025);
			s_mGains.Set("upperArmL", 0.022);
			s_mGains.Set("upperArmR", 0.021);
			s_mGains.Set("foreArmL", 0.016);
			s_mGains.Set("foreArmR", 0.018);
			s_mGains.Set("thighL", 0.033);
			s_mGains.Set("thighR", 0.034);
			s_mGains.Set("shinL", 0.026);
			s_mGains.Set("shinR", 0.029);
		}

		foreach (ARAG_Joint j : m_aJoints)
		{
			if (!j.m_bSite)
				continue;
			float g;
			if (s_mGains.Find(j.m_sName, g) || s_mGains.Find(MirrorName(j.m_sName), g))
				j.m_fGain = g;
		}
	}

	//! "thighR" <-> "thighL"; anything else unchanged
	static string MirrorName(string name)
	{
		int n = name.Length();
		if (n < 2)
			return name;
		string last = name.Substring(n - 1, 1);
		string stem = name.Substring(0, n - 1);
		if (last == "R")
			return stem + "L";
		if (last == "L")
			return stem + "R";
		return name;
	}

	//------------------------------------------------------------------------------------------------
	// Sampling
	//------------------------------------------------------------------------------------------------
	protected void SampleJoints(Animation anim)
	{
		vector mat[4];
		foreach (ARAG_Joint j : m_aJoints)
		{
			if (j.m_bVirtual)
			{
				// sources/anchors are inserted before the site, so they're already sampled this frame
				if (j.m_bAnchored)
				{
					ARAG_Joint an = j.m_Anchor;
					j.m_bValid = an.m_bValid;
					if (j.m_bValid)
						j.m_vPos = an.m_vPos + an.m_vAx0 * j.m_vAnchorOffset[0] + an.m_vAx1 * j.m_vAnchorOffset[1] + an.m_vAx2 * j.m_vAnchorOffset[2];
					continue;
				}
				j.m_bValid = j.m_SrcA.m_bValid && j.m_SrcB.m_bValid;
				if (j.m_bValid)
					j.m_vPos = j.m_SrcA.m_vPos + (j.m_SrcB.m_vPos - j.m_SrcA.m_vPos) * j.m_fLerp;
				continue;
			}

			j.m_bValid = anim.GetBoneMatrix(j.m_iBone, mat);
			if (j.m_bValid)
			{
				j.m_vPos = mat[3];
				j.m_vAx0 = mat[0].Normalized();
				j.m_vAx1 = mat[1].Normalized();
				j.m_vAx2 = mat[2].Normalized();
			}
		}
	}

	//! Body forward axis (character-local): right (LeftArm->RightArm) x up (Hips->Head)
	protected vector BodyForwardFromJoints()
	{
		if (!m_FwdLeft || !m_FwdRight || !m_FwdHead || !m_Hips)
			return vector.Zero;
		vector right = (m_FwdRight.m_vPos - m_FwdLeft.m_vPos).Normalized();
		vector up = (m_FwdHead.m_vPos - m_Hips.m_vPos).Normalized();
		return Cross(right, up).Normalized();
	}

	protected void SampleSpans(float dt)
	{
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			float d = vector.Distance(sp.m_A.m_vPos, sp.m_B.m_vPos);
			if (sp.m_bHasPrev)
			{
				float r = Math.Clamp((d - sp.m_fPrevDist) / dt, -MAX_RATE, MAX_RATE);
				sp.m_fRate = sp.m_fRate * 0.5 + r * 0.5;
			}
			else
			{
				sp.m_fRate = 0;
				sp.m_bHasPrev = true;
			}
			sp.m_fPrevDist = d;
		}
	}

	//! World positions/velocities of every site, then whole-body centre-of-mass velocity and a best-fit
	//! angular velocity (L / I about the COM), mass-weighted.
	protected void SampleWorld(float dt)
	{
		vector com = vector.Zero;
		vector comVel = vector.Zero;
		float w = 0;

		foreach (ARAG_Joint j : m_aJoints)
		{
			if (!j.m_bValid || !j.m_bSite)
				continue;

			j.m_vWorld = m_Owner.CoordToParent(j.m_vPos);
			if (j.m_bHasPrevWorld)
			{
				vector v = (j.m_vWorld - j.m_vPrevWorld) * (1 / dt);
				float l = v.Length();
				if (l > MAX_VEL)
					v = v * (MAX_VEL / l);
				j.m_vVelWorld = j.m_vVelWorld * 0.5 + v * 0.5;
			}
			else
			{
				j.m_vVelWorld = vector.Zero;
				j.m_bHasPrevWorld = true;
			}
			j.m_vPrevWorld = j.m_vWorld;

			com += j.m_vWorld * j.m_fWeight;
			comVel += j.m_vVelWorld * j.m_fWeight;
			w += j.m_fWeight;
		}

		if (w <= 0)
			return;

		m_vComWorld = com * (1 / w);
		m_vComVelWorld = comVel * (1 / w);

		vector L = vector.Zero;
		float I = 0;
		foreach (ARAG_Joint j2 : m_aJoints)
		{
			if (!j2.m_bValid || !j2.m_bSite)
				continue;
			vector r = j2.m_vWorld - m_vComWorld;
			vector vr = j2.m_vVelWorld - m_vComVelWorld;
			L += Cross(r, vr) * j2.m_fWeight;
			I += r.LengthSq() * j2.m_fWeight;
		}
		if (I > 0.0001)
			m_vSpinWorld = L * (1 / I);
		else
			m_vSpinWorld = vector.Zero;
	}

	//------------------------------------------------------------------------------------------------
	// Joint readout
	//------------------------------------------------------------------------------------------------
	//! A character-local direction expressed in a bone's frame (bone axes from SampleJoints)
	static vector InBoneFrame(ARAG_Joint bone, vector dir)
	{
		return Vector(vector.Dot(dir, bone.m_vAx0), vector.Dot(dir, bone.m_vAx1), vector.Dot(dir, bone.m_vAx2));
	}

	//! Rest relative rotation + anatomical axes, from the spawn pose
	protected void CalibrateJoints()
	{
		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			ARAG_Joint pb = jc.m_ParentBone;
			ARAG_Joint cb = jc.m_ChildBone;
			if (!pb.m_bValid || !cb.m_bValid)
				continue;
			jc.m_vR0a = InBoneFrame(pb, cb.m_vAx0);
			jc.m_vR0b = InBoneFrame(pb, cb.m_vAx1);
			jc.m_vR0c = InBoneFrame(pb, cb.m_vAx2);
			// character axes at rest: x right, z forward
			jc.m_vFlexAxis = InBoneFrame(pb, vector.Right).Normalized();
			jc.m_vAbdAxis = InBoneFrame(pb, vector.Forward).Normalized();
			jc.m_bCalibrated = true;
		}
	}

	//! Every frame: child orientation in the parent frame and the relative angular velocity
	protected void SampleJointCtl(float dt)
	{
		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			ARAG_Joint pb = jc.m_ParentBone;
			ARAG_Joint cb = jc.m_ChildBone;
			jc.m_bValid = jc.m_bCalibrated && pb.m_bValid && cb.m_bValid && jc.m_ParentSite.m_bValid && jc.m_ChildSite.m_bValid && jc.m_Pivot.m_bValid;
			if (!jc.m_bValid)
				continue;

			jc.m_vRa = InBoneFrame(pb, cb.m_vAx0);
			jc.m_vRb = InBoneFrame(pb, cb.m_vAx1);
			jc.m_vRc = InBoneFrame(pb, cb.m_vAx2);

			if (jc.m_bHasPrev && dt > 0)
			{
				vector w = (Cross(jc.m_vPa, jc.m_vRa) + Cross(jc.m_vPb, jc.m_vRb) + Cross(jc.m_vPc, jc.m_vRc)) * (0.5 / dt);
				float wl = w.Length();
				if (wl > JOINT_MAX_OMEGA)
					w = w * (JOINT_MAX_OMEGA / wl);
				jc.m_vOmega = jc.m_vOmega * 0.5 + w * 0.5;
			}
			else
			{
				jc.m_vOmega = vector.Zero;
				jc.m_bHasPrev = true;
			}
			jc.m_vPa = jc.m_vRa;
			jc.m_vPb = jc.m_vRb;
			jc.m_vPc = jc.m_vRc;
		}
	}

	//! Signed rotation of the joint away from the spawn pose, about its flex and abduction axes (radians)
	protected void JointRestAngles(ARAG_JointCtl jc, out float flex, out float abd)
	{
		vector d = (Cross(jc.m_vR0a, jc.m_vRa) + Cross(jc.m_vR0b, jc.m_vRb) + Cross(jc.m_vR0c, jc.m_vRc)) * 0.5;
		flex = vector.Dot(d, jc.m_vFlexAxis);
		abd = vector.Dot(d, jc.m_vAbdAxis);
	}

	//! Anatomical flex (deg) a joint has reached vs the spawn pose (hip/shoulder/elbow flex = -rotation)
	protected float ReachedFlexDeg(ARAG_JointCtl jc)
	{
		float flex;
		float abd;
		JointRestAngles(jc, flex, abd);
		string jn = jc.m_sName;
		if (jn.StartsWith("hip") || jn.StartsWith("shoulder") || jn.StartsWith("elbow"))
			flex = -flex;
		return flex * Math.RAD2DEG;
	}

	protected string ReachedAnglesString()
	{
		string s = "";
		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			if (jc.m_bValid)
				s += string.Format("%1=%2 ", jc.m_sName, Math.Round(ReachedFlexDeg(jc)));
		}
		return s;
	}

	//------------------------------------------------------------------------------------------------
	// Pose model
	//------------------------------------------------------------------------------------------------
	//! Pose table, ANATOMICAL degrees (flex = bend forward; knee = heel toward butt). Natural ranges, not
	//! the ragdoll's limits: we always try, the physics stops us where it stops us. sx < 0 = left side.
	protected void PoseAngles(int pose, float sx, out float spine, out float neck, out float shoulder, out float elbow, out float hip, out float knee)
	{
		spine = 0;
		neck = 0;
		shoulder = 0;
		elbow = 0;
		hip = 0;
		knee = 0;
		bool left = sx < 0;
		if (pose == POSE_CURLED)
		{
			spine = 45;
			neck = 25;
			shoulder = 70;
			elbow = 120;
			hip = 110;
			knee = 130;
		}
		else if (pose == POSE_ELBOW_L)
		{
			if (left)
				elbow = 140;
		}
		else if (pose == POSE_KNEE_L)
		{
			if (left)
				knee = 140;
		}
		else if (pose == POSE_SITTING)		// torso upright, thighs forward, shins down, hands toward the knees
		{
			hip = 90;
			knee = 90;
			shoulder = 25;
			elbow = 30;
		}
		else if (pose == POSE_HANDS_FACE)	// upper arms forward, elbows folded tight, forearms up and in
		{
			shoulder = 60;
			elbow = 140;
		}
		else if (pose == POSE_FETAL_ARMS_UP)	// curled, arms raised and folded around the head
		{
			spine = 45;
			neck = 25;
			shoulder = 120;
			elbow = 120;
			hip = 110;
			knee = 130;
		}
		else if (pose == POSE_KICK)		// animated per pulse (UpdateKickTargets), arms at attention
		{
			if (left)
			{
				hip = m_fKickHipL;
				knee = m_fKickKneeL;
			}
			else
			{
				hip = m_fKickHipR;
				knee = m_fKickKneeR;
			}
		}
	}

	//! Body groups: 0 torso (pelvis/chest/skull), 1 left arm, 2 right arm, 3 left leg, 4 right leg
	protected int SiteGroup(ARAG_Joint site)
	{
		string n = site.m_sName;
		if (n == "upperArmL" || n == "foreArmL")
			return 1;
		if (n == "upperArmR" || n == "foreArmR")
			return 2;
		if (n == "thighL" || n == "shinL")
			return 3;
		if (n == "thighR" || n == "shinR")
			return 4;
		return 0;
	}

	//! Joint MODE per body group for a pose: 2 ACTIVE (track the pose), 1 STIFF (hold the shape it had
	//! when the step started), 0 RELAXED (no muscle force). Anything a pose doesn't specify is RELAXED.
	protected int PoseGroupMode(int pose, int group)
	{
		if (pose == POSE_KICK)			// legs drive, torso holds, arms hang loose
		{
			if (group >= 3)
				return 2;
			if (group == 0)
				return 1;
			return 0;
		}
		if (pose == POSE_HANDS_FACE)	// both arms
		{
			if (group == 1 || group == 2)
				return 2;
			return 0;
		}
		if (pose == POSE_ELBOW_L)
		{
			if (group == 1)
				return 2;
			return 0;
		}
		if (pose == POSE_KNEE_L)
		{
			if (group == 3)
				return 2;
			return 0;
		}
		return 2;						// full-body poses: everything active
	}

	//! At each step start: a span takes the WEAKEST mode of the limbs it touches (a relaxed arm isn't
	//! dragged by an arm<->leg span); torso-only spans take the torso's mode. Stiff spans hold their
	//! current length.
	protected void SetupSpanModes(int pose)
	{
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			int ga = SiteGroup(sp.m_A);
			int gb = SiteGroup(sp.m_B);
			int mode = 2;
			if (ga == 0 && gb == 0)
				mode = PoseGroupMode(pose, 0);
			else
			{
				if (ga != 0)
					mode = Math.Min(mode, PoseGroupMode(pose, ga));
				if (gb != 0)
					mode = Math.Min(mode, PoseGroupMode(pose, gb));
			}
			sp.m_iMode = mode;
			sp.m_fStiffLen = vector.Distance(sp.m_A.m_vPos, sp.m_B.m_vPos);
		}
	}

	//! The spawn pose is the rifle-ready stance (torso pitched forward); every pose is built on an
	//! UPRIGHT copy: rest positions rotated about the Hips bone (character right axis) until Hips->Head
	//! is vertical. Without this, "attention" meant hips + spine folded ~35 deg.
	protected vector Upright(vector restPos)
	{
		if (!m_Hips)
			return restPos;
		return m_Hips.m_vRestPos + RotX(restPos - m_Hips.m_vRestPos, -m_fTorsoPitch);
	}

	protected void ComputeTorsoPitch()
	{
		m_fTorsoPitch = 0;
		ARAG_Joint headBone = FindJoint("Head");
		if (!m_Hips || !headBone)
			return;
		vector v = headBone.m_vRestPos - m_Hips.m_vRestPos;
		// RotX(+a) tilts +y toward +z (forward): the lean is the angle of v from +y toward +z
		m_fTorsoPitch = Math.Atan2(v[2], v[1]) * Math.RAD2DEG;
	}

	//! Model position (character-local, upright frame) of a site in a pose: torso bends at Spine3 (the
	//! real ragdoll joint), head a further 'neck' at the Head bone, limbs laid out from shoulders/hips
	//! with the bodies at character.ragdoll's offsets along each segment.
	protected vector PoseModelPos(ARAG_Joint site, int pose)
	{
		string n = site.m_sName;
		if (n == "pelvis")
			return Upright(site.m_vRestPos);

		float spine;
		float neck;
		float shoulder;
		float elbow;
		float hip;
		float knee;

		ARAG_Joint s3 = FindJoint("Spine3");
		ARAG_Joint headBone = FindJoint("Head");
		vector s3Rest = Upright(site.m_vRestPos);
		if (m_pPelvis)
			s3Rest = Upright(m_pPelvis.m_vRestPos);
		if (s3)
			s3Rest = Upright(s3.m_vRestPos);

		if (n == "chest" || n == "skull")
		{
			PoseAngles(pose, 1, spine, neck, shoulder, elbow, hip, knee);
			vector siteU = Upright(site.m_vRestPos);
			if (n == "chest" || !headBone)
				return s3Rest + RotX(siteU - s3Rest, spine);
			vector headU = Upright(headBone.m_vRestPos);
			vector headF = s3Rest + RotX(headU - s3Rest, spine);
			return headF + RotX(siteU - headU, spine + neck);
		}

		string last = n.Substring(n.Length() - 1, 1);
		float sx = 1;
		string side = "Right";
		if (last == "L")
		{
			sx = -1;
			side = "Left";
		}

		ARAG_Joint arm = FindJoint(side + "Arm");
		ARAG_Joint fore = FindJoint(side + "ForeArm");
		ARAG_Joint hand = FindJoint(side + "Hand");
		ARAG_Joint leg = FindJoint(side + "Leg");
		ARAG_Joint kneeB = FindJoint(side + "Knee");
		ARAG_Joint foot = FindJoint(side + "Foot");
		if (!arm || !fore || !hand || !leg || !kneeB || !foot)
			return site.m_vRestPos;

		float lua = vector.Distance(arm.m_vRestPos, fore.m_vRestPos);
		float lth = vector.Distance(leg.m_vRestPos, kneeB.m_vRestPos);
		vector sh = Upright(arm.m_vRestPos);
		vector hipP = Upright(leg.m_vRestPos);

		// body centres at character.ragdoll's offsets along each segment
		float cUA = 0.143;
		float cFA = 0.147;
		float cTH = 0.208;
		float cSH = 0.204;
		vector down = Vector(0, -1, 0);

		if (pose == POSE_TPOSE)
		{
			// arms 20 deg below horizontal (full horizontal was unreachable), legs straight
			vector dOut = Vector(sx * 0.94, -0.342, 0);
			if (n.StartsWith("upperArm"))
				return sh + dOut * cUA;
			if (n.StartsWith("foreArm"))
				return sh + dOut * (lua + cFA);
			if (n.StartsWith("thigh"))
				return hipP + down * cTH;
			if (n.StartsWith("shin"))
				return hipP + down * (lth + cSH);
			return site.m_vRestPos;
		}

		PoseAngles(pose, sx, spine, neck, shoulder, elbow, hip, knee);

		// RotX(+a) swings a hanging (down) vector BACK, so forward flexion of a hanging limb is RotX(-a).
		// Shoulders ride the chest (rigid on the chest body, which pivots at Spine3).
		vector shF = s3Rest + RotX(sh - s3Rest, spine);
		vector dUA = RotX(Vector(sx * 0.08, -1, 0).Normalized(), spine - shoulder);	// arms hang just off the sides
		vector elbowP = shF + dUA * lua;
		vector dFA = RotX(dUA, -elbow);
		if (elbow > 60)
		{
			dFA = dFA + Vector(-sx * 0.2, 0, 0);	// a folded forearm comes across the body, not into it
			dFA.Normalize();
		}
		vector dT = RotX(down, -hip);
		vector kneeP = hipP + dT * lth;
		vector dS = RotX(dT, knee);

		if (n.StartsWith("upperArm"))
			return shF + dUA * cUA;
		if (n.StartsWith("foreArm"))
			return elbowP + dFA * cFA;
		if (n.StartsWith("thigh"))
			return hipP + dT * cTH;
		if (n.StartsWith("shin"))
			return kneeP + dS * cSH;
		return site.m_vRestPos;
	}

	//! Rotate about the x (right) axis, tilting +y toward +z (forward) by deg
	static vector RotX(vector v, float deg)
	{
		float a = deg * Math.DEG2RAD;
		float c = Math.Cos(a);
		float sn = Math.Sin(a);
		return Vector(v[0], v[1] * c - v[2] * sn, v[1] * sn + v[2] * c);
	}

	protected void ComputePoseTargets()
	{
		ComputeTorsoPitch();
		Print(string.Format("[ActiveRagdoll] Spawn torso leans %1 deg forward (Hips->Head); pose model stands it upright", m_fTorsoPitch), LogLevel.WARNING);
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			sp.m_aPoseLen.Clear();
			for (int pc = 0; pc <= POSE_LAST_STATIC; pc++)
				sp.m_aPoseLen.Insert(vector.Distance(PoseModelPos(sp.m_A, pc), PoseModelPos(sp.m_B, pc)));
		}
	}

	//! Target length of a span in a pose (STIFF spans hold their step-start length)
	protected float PoseTarget(ARAG_Span sp, int pose)
	{
		if (sp.m_iMode == 1)
			return sp.m_fStiffLen;
		if (pose == POSE_KICK)
			return sp.m_fDyn;
		if (pose >= 0 && pose < sp.m_aPoseLen.Count())
			return sp.m_aPoseLen[pose];
		return vector.Distance(sp.m_A.m_vPos, sp.m_B.m_vPos);
	}

	//------------------------------------------------------------------------------------------------
	//! LEG KICK ("running" on your back): each leg loops thigh-up/knee-bent -> leg pushed out, left and
	//! right half a cycle apart; the knee leads the hip by 90 deg so the foot traces a loop. Centred near
	//! straight (hip -30..50; the hip's backward stop clips the low end). Recomputed every pulse.
	protected void UpdateKickTargets(float t)
	{
		float ph = t * m_fKickFreq * Math.PI2;
		// hip = 10 + 40 sin(ph): the leg EXTENDS (thrusts down/out) while cos(ph) < 0
		float downL = Math.Max(0, -Math.Cos(ph));
		float downR = Math.Max(0, -Math.Cos(ph + Math.PI));
		float gainL = m_fKickStrength * (1 + (m_fKickDownBoost - 1) * downL);
		float gainR = m_fKickStrength * (1 + (m_fKickDownBoost - 1) * downR);
		m_fKickHipL = 10 + 40 * Math.Sin(ph);
		m_fKickKneeL = 60 + 50 * Math.Sin(ph + Math.PI * 0.5);
		m_fKickHipR = 10 + 40 * Math.Sin(ph + Math.PI);
		m_fKickKneeR = 60 + 50 * Math.Sin(ph + Math.PI * 1.5);
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			sp.m_fDyn = vector.Distance(PoseModelPos(sp.m_A, POSE_KICK), PoseModelPos(sp.m_B, POSE_KICK));
			// spans on a leg get that leg's gain; torso/arm spans the plain kick strength
			string an = sp.m_A.m_sName;
			string bn = sp.m_B.m_sName;
			bool onL = an == "thighL" || an == "shinL" || bn == "thighL" || bn == "shinL";
			bool onR = an == "thighR" || an == "shinR" || bn == "thighR" || bn == "shinR";
			float g = m_fKickStrength;
			if (onL)
				g = Math.Max(g, gainL);
			if (onR)
				g = Math.Max(g, gainR);
			sp.m_fDynGain = g;
		}
	}

	//------------------------------------------------------------------------------------------------
	// Fatigue
	//------------------------------------------------------------------------------------------------
	float FatigueStrength()
	{
		if (m_fFatigueStrengthTime <= 0)
			return 1;
		return Math.Clamp(1 - m_fFatigueTime / m_fFatigueStrengthTime, 0, 1);
	}

	float FatigueThreshold()
	{
		if (m_fFatigueThresholdTime <= 0)
			return 0;
		return Math.Clamp(m_fFatigueTime / m_fFatigueThresholdTime, 0, 1);
	}

	//------------------------------------------------------------------------------------------------
	// Muscles
	//------------------------------------------------------------------------------------------------
	//! Spans toward their target in a pose. Two passes: request forces (summed per site), then scale each
	//! span by the more overloaded of its two ends so both ends get the same force.
	protected void ApplySpanSet(array<ref ARAG_Span> spans, int pose, float ramp, bool pulse, float dt)
	{
		foreach (ARAG_Joint jr : m_aJoints)
			jr.m_fReqSum = 0;

		float fatigueStrength = FatigueStrength();
		float fatigueThreshold = FatigueThreshold();

		int spanIdx = 0;
		foreach (ARAG_Span sp : spans)
		{
			sp.m_fReq = 0;
			if (!sp.m_A.m_bValid || !sp.m_B.m_bValid || sp.m_iMode == 0)
				continue;

			vector ab = sp.m_B.m_vPos - sp.m_A.m_vPos;
			float dist = ab.Length();
			if (dist < 0.01)
				continue;
			sp.m_vDir = ab * (1 / dist);

			float target = PoseTarget(sp, pose);
			// breathing: tiny per-span oscillation keeps the ragdoll from falling asleep
			target += BREATH_AMP * Math.Sin((m_fBreathTime * BREATH_FREQ * 2 + spanIdx * 0.37) * Math.PI);
			spanIdx++;

			float err = dist - target;
			float maxF = POSE_MAX * sp.m_fStrength * m_fStrength;
			if (pose == POSE_KICK)
				maxF = maxF * sp.m_fDynGain;
			float x = err / POSE_SOFT_ERR;
			float f = (maxF * x / Math.Sqrt(1 + x * x) + sp.m_fRate * POSE_KD * sp.m_fStrength * m_fStrength) * ramp;
			if (pose == POSE_KICK)
				f = f * sp.m_fDynGain;
			sp.m_fReq = Math.Clamp(f, -maxF, maxF);

			// fatigue: demand below the threshold (fraction of this span's max) -> 0; the rest scaled down
			if (maxF > 0 && Math.AbsFloat(sp.m_fReq) / maxF < fatigueThreshold)
				sp.m_fReq = 0;
			sp.m_fReq = sp.m_fReq * fatigueStrength;

			float mag = Math.AbsFloat(sp.m_fReq);
			sp.m_A.m_fReqSum = sp.m_A.m_fReqSum + mag * GainComp(sp.m_A);
			sp.m_B.m_fReqSum = sp.m_B.m_fReqSum + mag * GainComp(sp.m_B);

			if (m_bDebugDraw)
			{
				int col = 0xff00ff00;
				if (Math.AbsFloat(err) > 0.1)
					col = 0xffff4040;
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, m_Owner.CoordToParent(sp.m_A.m_vPos), m_Owner.CoordToParent(sp.m_B.m_vPos));
			}
		}

		if (!pulse)
			return;

		float budget = MUSCLE_BUDGET * m_fStrength;
		if (pose == POSE_KICK)
			budget = budget * m_fKickStrength * m_fKickDownBoost;
		foreach (ARAG_Span sp2 : spans)
		{
			if (sp2.m_fReq == 0)
				continue;
			float kA = 1;
			float kB = 1;
			if (sp2.m_A.m_fReqSum > budget)
				kA = budget / sp2.m_A.m_fReqSum;
			if (sp2.m_B.m_fReqSum > budget)
				kB = budget / sp2.m_B.m_fReqSum;
			AddPair(sp2.m_A, sp2.m_B, sp2.m_vDir, sp2.m_fReq * Math.Min(kA, kB));	// < 0 pushes apart
		}
	}

	//! Equal and opposite pair: +dir*mag on A, -dir*mag on B (accumulated, sent by FlushForces).
	protected void AddPair(ARAG_Joint a, ARAG_Joint b, vector dir, float mag)
	{
		if (mag < 0.01)
			return;
		a.m_vForce = a.m_vForce + dir * mag;
		b.m_vForce = b.m_vForce - dir * mag;
	}

	//! Gain compensation factor FlushForces will apply at this site (mean gain / own gain, clamped)
	protected float GainComp(ARAG_Joint j)
	{
		if (!j.m_bSite || j.m_fGain <= 0)
			return 1;
		float sum = 0;
		int n = 0;
		foreach (ARAG_Joint js : m_aJoints)
		{
			if (js.m_bSite && js.m_fGain > 0)
			{
				sum += js.m_fGain;
				n++;
			}
		}
		if (n == 0)
			return 1;
		return Math.Clamp((sum / n) / j.m_fGain, 0.33, 3.0);
	}

	//! Tiny equal-and-opposite push between two random sites along their line: keeps relative motion.
	protected void AddJitter()
	{
		array<ARAG_Joint> sites = {};
		foreach (ARAG_Joint j : m_aJoints)
		{
			if (j.m_bSite && j.m_bValid)
				sites.Insert(j);
		}
		if (sites.Count() < 2)
			return;
		int a = Math.RandomInt(0, sites.Count());
		int b = Math.RandomInt(0, sites.Count() - 1);
		if (b >= a)
			b++;
		vector ab = sites[b].m_vPos - sites[a].m_vPos;
		if (ab.LengthSq() < 0.0001)
			return;
		float sign = 1;
		if (Math.RandomFloat01() < 0.5)
			sign = -1;
		AddPair(sites[a], sites[b], ab.Normalized() * sign, JITTER_FORCE * m_fStrength);
	}

	//------------------------------------------------------------------------------------------------
	//! One effector per site per pulse: gain compensation, then guards first, muscles scaled uniformly
	//! into what's left of each site's cap.
	protected void FlushForces(CharacterAnimationComponent animComp)
	{
		float gSum = 0;
		int gN = 0;
		foreach (ARAG_Joint jg : m_aJoints)
		{
			if (jg.m_bSite && jg.m_fGain > 0)
			{
				gSum += jg.m_fGain;
				gN++;
			}
		}
		float gRef = 1;
		if (gN > 0)
			gRef = gSum / gN;

		// gain compensation: every site delivers the same momentum per unit force
		foreach (ARAG_Joint j : m_aJoints)
		{
			if (j.m_bSite && j.m_fGain > 0)
			{
				float comp = Math.Clamp(gRef / j.m_fGain, 0.33, 3.0);
				j.m_vForce = j.m_vForce * comp;
				j.m_vStabForce = j.m_vStabForce * comp;
			}
		}

		// guards have priority (max 60% of a site's cap), muscles scaled uniformly into the rest
		float scale = 1;
		foreach (ARAG_Joint js : m_aJoints)
		{
			float sm = js.m_vStabForce.Length();
			float stabMax = EFFECTOR_CAP * 0.6;
			if (sm > stabMax)
				js.m_vStabForce = js.m_vStabForce * (stabMax / sm);

			float mm = js.m_vForce.Length();
			if (mm < 0.001)
				continue;
			float avail = Math.Max(0, EFFECTOR_CAP - js.m_vStabForce.Length());
			scale = Math.Min(scale, avail / mm);
		}
		m_fLastForceScale = scale;

		float life = PULSE_INTERVAL * 1.2;
		foreach (ARAG_Joint j2 : m_aJoints)
		{
			vector f = j2.m_vForce * scale + j2.m_vStabForce;
			j2.m_vForce = vector.Zero;
			j2.m_vStabForce = vector.Zero;
			float fm = f.Length();
			if (fm > EFFECTOR_CAP)
				f = f * (EFFECTOR_CAP / fm);

			float mag = f.Length();
			j2.m_vSentWorld = vector.Zero;
			if (!j2.m_bValid || !j2.m_bSite || mag < 0.05)
				continue;
			j2.m_vSentWorld = m_Owner.VectorToParent(f);
			m_bHaveSent = true;

			vector dir = f * (1 / mag);
			animComp.AddRagdollEffectorDamage(j2.m_vPos, dir, mag, EFFECTOR_RADIUS, life);

			if (m_bDebugDraw)
			{
				vector d = m_Owner.VectorToParent(dir);
				Shape.CreateArrow(j2.m_vWorld, j2.m_vWorld + d * (0.05 + mag * 0.012), 0.04, 0xff40c0ff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER);
			}
		}
	}

	//------------------------------------------------------------------------------------------------
	// Guards
	//------------------------------------------------------------------------------------------------
	//! Linear: centre-of-mass velocity toward m_vTargetVelWorld (with gravity, falling is left alone),
	//! spread over the sites by mass so it adds no torque. Spin: each site pushed against omega x r -
	//! these sum to zero force (r from the COM), removing whole-body rotation without a shove.
	protected void Stabilize(CharacterAnimationComponent animComp, bool dampSpin)
	{
		vector lin = m_vComVelWorld - m_vTargetVelWorld;
		if (!m_bZeroG && lin[1] < 0)
			lin[1] = 0;
		if (!m_bStabLinear)
			lin = vector.Zero;

		vector linTotal = -lin * (COM_KD * m_fStrength);
		float linMag = linTotal.Length();
		float linMax = COM_MAX_FORCE * m_fStrength;
		if (linMag > linMax)
			linTotal = linTotal * (linMax / linMag);

		float wSum = 0;
		foreach (ARAG_Joint jw : m_aJoints)
		{
			if (jw.m_bValid && jw.m_bSite)
				wSum += jw.m_fWeight;
		}
		if (wSum <= 0)
			return;

		float spinMax = SPIN_MAX_FORCE * m_fStrength;
		foreach (ARAG_Joint j : m_aJoints)
		{
			if (!j.m_bValid || !j.m_bSite)
				continue;

			vector fWorld = linTotal * (j.m_fWeight / wSum);
			if (dampSpin)
			{
				vector r = j.m_vWorld - m_vComWorld;
				vector spinVel = Cross(m_vSpinWorld, r);
				vector fSpin = -spinVel * (SPIN_KD * j.m_fWeight * m_fStrength);
				float sMag = fSpin.Length();
				if (sMag > spinMax)
					fSpin = fSpin * (spinMax / sMag);
				fWorld += fSpin;
			}
			j.m_vStabForce = j.m_vStabForce + m_Owner.VectorToLocal(fWorld);
		}
	}

	//! Upright (pelvis->skull toward world up) and heading (left->right upper arm toward world +X) via
	//! force couples: equal and opposite pushes at two separated points => torque, no net force.
	protected void ApplyOrient()
	{
		if (!m_pPelvis || !m_pSkull || !m_pPelvis.m_bValid || !m_pSkull.m_bValid)
			return;

		vector u = (m_pSkull.m_vWorld - m_pPelvis.m_vWorld).Normalized();
		vector perpUp = vector.Up - u * vector.Dot(u, vector.Up);
		vector fUp = perpUp * (ORIENT_K * m_fStrength);
		float m = fUp.Length();
		if (m > ORIENT_MAX)
			fUp = fUp * (ORIENT_MAX / m);
		m_pSkull.m_vForce = m_pSkull.m_vForce + m_Owner.VectorToLocal(fUp);
		m_pPelvis.m_vForce = m_pPelvis.m_vForce - m_Owner.VectorToLocal(fUp);

		if (!m_pUpperArmL || !m_pUpperArmR || !m_pUpperArmL.m_bValid || !m_pUpperArmR.m_bValid)
			return;

		vector r = (m_pUpperArmR.m_vWorld - m_pUpperArmL.m_vWorld).Normalized();
		vector want = vector.Right - u * vector.Dot(u, vector.Right);
		if (want.LengthSq() < 0.01)
			return;
		want.Normalize();
		vector perpR = want - r * vector.Dot(r, want);
		vector fYaw = perpR * (ORIENT_YAW_K * m_fStrength);
		m = fYaw.Length();
		if (m > ORIENT_MAX)
			fYaw = fYaw * (ORIENT_MAX / m);
		m_pUpperArmR.m_vForce = m_pUpperArmR.m_vForce + m_Owner.VectorToLocal(fYaw);
		m_pUpperArmL.m_vForce = m_pUpperArmL.m_vForce - m_Owner.VectorToLocal(fYaw);
	}

	protected void GetOrientError(out float tiltDeg, out float yawDeg)
	{
		tiltDeg = -1;
		yawDeg = -1;
		if (!m_pPelvis || !m_pSkull || !m_pPelvis.m_bValid || !m_pSkull.m_bValid)
			return;
		vector u = (m_pSkull.m_vWorld - m_pPelvis.m_vWorld).Normalized();
		tiltDeg = Math.Acos(Math.Clamp(vector.Dot(u, vector.Up), -1, 1)) * Math.RAD2DEG;

		if (!m_pUpperArmL || !m_pUpperArmR || !m_pUpperArmL.m_bValid || !m_pUpperArmR.m_bValid)
			return;
		vector r = (m_pUpperArmR.m_vWorld - m_pUpperArmL.m_vWorld).Normalized();
		vector want = vector.Right - u * vector.Dot(u, vector.Right);
		if (want.LengthSq() < 0.01)
			return;
		want.Normalize();
		yawDeg = Math.Acos(Math.Clamp(vector.Dot(r, want), -1, 1)) * Math.RAD2DEG;
	}

	//------------------------------------------------------------------------------------------------
	// Sleep and gains
	//------------------------------------------------------------------------------------------------
	//! Asleep = every site EXACTLY where it was last frame for FROZEN_TIME (a sleeping ragdoll repeats
	//! bone positions to the last digit and ignores effectors). It can't be woken, so release it; the
	//! director starts a fresh one.
	protected void UpdateSleep(float dt)
	{
		float maxMove = 0;
		int si = 0;
		foreach (ARAG_Joint fj : m_aJoints)
		{
			if (!fj.m_bSite || !fj.m_bValid)
				continue;
			if (si < m_aFrozenLastPos.Count())
			{
				maxMove = Math.Max(maxMove, vector.Distance(fj.m_vPos, m_aFrozenLastPos[si]));
				m_aFrozenLastPos[si] = fj.m_vPos;
			}
			else
			{
				m_aFrozenLastPos.Insert(fj.m_vPos);
				maxMove = 1;
			}
			si++;
		}
		if (maxMove >= 0.00001)
		{
			m_fFrozenTime = 0;
			m_bFrozen = false;
			return;
		}

		m_fFrozenTime += dt;
		if (m_fFrozenTime < FROZEN_TIME || m_bFrozen)
			return;

		m_bFrozen = true;
		if (KeepWhenAsleep())
		{
			Print("[ActiveRagdoll] Ragdoll asleep - kept (test)", LogLevel.WARNING);
			return;
		}
		Print("[ActiveRagdoll] Ragdoll ASLEEP (frozen, ignoring effectors) - releasing; the director will restart it", LogLevel.WARNING);
		Release();
	}

	protected void AdaptGains()
	{
		bool active = m_bAdaptGains && m_bZeroG && !m_bFrozen && m_eBehavior != ARAG_EBehavior.TEST && m_eBehavior != ARAG_EBehavior.WAITING;
		vector dv = m_vComVelWorld - m_vVelAtPulse;
		// no response at all (frozen) - learning from this would wreck the gains
		if (dv.LengthSq() < 0.00000001 && m_vSpinWorld.Length() < 0.0001)
			active = false;

		if (active && m_bHaveSent)
		{
			vector pred = vector.Zero;
			float denom = 1;
			foreach (ARAG_Joint j : m_aJoints)
			{
				if (!j.m_bSite)
					continue;
				pred += j.m_vSentWorld * (j.m_fGain / PULSES_PER_GAIN);
				denom += j.m_vSentWorld.LengthSq();
			}
			vector e = dv - pred;

			foreach (ARAG_Joint j2 : m_aJoints)
			{
				if (!j2.m_bSite || j2.m_vSentWorld.LengthSq() < 0.0001)
					continue;
				float c = j2.m_fGain / PULSES_PER_GAIN + ADAPT_MU * vector.Dot(e, j2.m_vSentWorld) / denom;
				j2.m_fGain = Math.Clamp(c * PULSES_PER_GAIN, GAIN_MIN, GAIN_MAX);
			}

			// renormalise: keep the mean gain fixed so only the ratios are learned
			float sum = 0;
			int n = 0;
			foreach (ARAG_Joint jm : m_aJoints)
			{
				if (jm.m_bSite)
				{
					sum += jm.m_fGain;
					n++;
				}
			}
			if (n > 0 && sum > 0)
			{
				if (m_fGainMeanRef <= 0)
					m_fGainMeanRef = 0.028;
				float k = m_fGainMeanRef * n / sum;
				foreach (ARAG_Joint jn : m_aJoints)
				{
					if (!jn.m_bSite)
						continue;
					jn.m_fGain = Math.Clamp(jn.m_fGain * k, GAIN_MIN, GAIN_MAX);
					if (s_mGains)
						s_mGains.Set(jn.m_sName, jn.m_fGain);
				}
			}
		}

		m_vVelAtPulse = m_vComVelWorld;
		m_bHaveSent = false;
		foreach (ARAG_Joint j3 : m_aJoints)
			j3.m_vSentWorld = vector.Zero;
	}

	protected void LogGains()
	{
		string line = "[ActiveRagdoll][gains] learned (paste into ApplyGains defaults):";
		foreach (ARAG_Joint j : m_aJoints)
		{
			if (j.m_bSite)
				line += string.Format(" %1=%2", j.m_sName, j.m_fGain);
		}
		Print(line);
	}

	//------------------------------------------------------------------------------------------------
	// Behaviours: flail -> fetal
	//------------------------------------------------------------------------------------------------
	protected void UpdateFlail(CharacterAnimationComponent animComp, float dt, bool pulse)
	{
		foreach (ARAG_FlailMuscle f : m_aFlail)
		{
			f.m_fTimer -= dt;
			if (f.m_fTimer <= 0)
			{
				f.m_fTimer = Math.RandomFloat(FLAIL_REROLL_MIN, FLAIL_REROLL_MAX + 0.001);
				f.m_vDir = RandomUnitVector();
			}

			if (!pulse || !f.m_Joint.m_bValid || !f.m_Parent.m_bValid)
				continue;

			float mag = FLAIL_FORCE * f.m_fScale * Math.RandomFloat(0.6, 1.0) * m_fStrength;
			AddPair(f.m_Joint, f.m_Parent, f.m_vDir, mag);
		}
	}

	protected void UpdateFetal(CharacterAnimationComponent animComp, float dt, bool pulse)
	{
		m_fFatigueTime += dt;
		float ramp = Math.Clamp(m_fStateTime / POSE_RAMP_TIME, 0, 1) * m_fStrength * m_fFetalStrength;
		ApplySpanSet(m_aPoseSpans, POSE_FETAL_ARMS_UP, ramp, pulse, dt);
	}

	//------------------------------------------------------------------------------------------------
	// Program
	//------------------------------------------------------------------------------------------------
	//! The POSE SHOW: kick, hands to face, fetal with arms up - attention between each. With glides:
	//! alternating +/-X glide steps and guards (zero-g testing). Without: muscles only.
	protected void BuildProgram()
	{
		m_aProgram.Clear();
		vector gp = Vector(0.8, 0, 0);
		vector gn = Vector(-0.8, 0, 0);
		array<string> labels = {"LEG KICK (running legs)", "ATTENTION", "HANDS TO FACE", "ATTENTION", "FETAL + ARMS UP", "ATTENTION"};
		array<int> poses = {POSE_KICK, POSE_ATTENTION, POSE_HANDS_FACE, POSE_ATTENTION, POSE_FETAL_ARMS_UP, POSE_ATTENTION};
		array<float> durs = {8.0, 3.0, 5.0, 3.0, 6.0, 3.0};
		for (int pi = 0; pi < poses.Count(); pi++)
		{
			vector gv = gp;
			if (pi % 2 == 1)
				gv = gn;
			if (m_bGlides)
			{
				m_aProgram.Insert(new ARAG_ProgramStep("glide", 2.0, POSE_NONE, gv, true, true, false, false));
				m_aProgram.Insert(new ARAG_ProgramStep(labels[pi], durs[pi], poses[pi], gv, true, true, false, false));
			}
			else
				m_aProgram.Insert(new ARAG_ProgramStep(labels[pi] + " (muscles only)", durs[pi], poses[pi], vector.Zero, false, false, false, false));
		}
	}

	protected void StartProgram()
	{
		m_fFatigueTime = 0;
		BuildProgram();
		m_iProgStep = -1;
		m_iProgLoop = 0;
		SetBehavior(ARAG_EBehavior.PROGRAM);
		NextProgramStep();
	}

	protected void NextProgramStep()
	{
		if (m_iProgStep >= 0)
		{
			ARAG_ProgramStep prev = m_aProgram[m_iProgStep];
			vector dv = m_vComVelWorld - m_vStepStartVel;
			Print(string.Format("[ActiveRagdoll][prog] END  %1: dV over step=%2 m/s  spin %3 -> %4 rad/s  poseErr=%5",
				prev.m_sLabel, dv.Length(), m_fStepStartSpin, m_vSpinWorld.Length(), PoseErrorString(prev.m_iPose)), LogLevel.WARNING);
			vector fwdW = m_Owner.VectorToParent(BodyForwardFromJoints());
			string facing = "on its SIDE";
			if (fwdW[1] > 0.5)
				facing = "FACE UP";
			else if (fwdW[1] < -0.5)
				facing = "FACE DOWN";
			Print(string.Format("[ActiveRagdoll][prog]      facing %1 (chest normal . up = %2)", facing, fwdW[1]), LogLevel.WARNING);
			if (m_fFatigueStrengthTime > 0 || m_fFatigueThresholdTime > 0)
				Print(string.Format("[ActiveRagdoll][prog]      fatigue at %1 s: strength %2, threshold %3", m_fFatigueTime, FatigueStrength(), FatigueThreshold()), LogLevel.WARNING);
			if (prev.m_iPose > 0)
			{
				Print("[ActiveRagdoll][prog]      worst spans: " + WorstSpans(prev.m_iPose, 6), LogLevel.WARNING);
				Print("[ActiveRagdoll][prog]      reached flex (deg vs spawn pose): " + ReachedAnglesString(), LogLevel.WARNING);
			}
			OnStepEnded(prev);
		}

		m_iProgStep++;
		if (m_iProgStep >= m_aProgram.Count())
		{
			m_iProgStep = 0;
			m_iProgLoop++;
		}

		ARAG_ProgramStep st = m_aProgram[m_iProgStep];
		m_fProgStepTime = 0;
		m_fProgTelemetryTimer = 0;
		m_vStepStartVel = m_vComVelWorld;
		m_fStepStartSpin = m_vSpinWorld.Length();
		foreach (ARAG_FlailMuscle f : m_aFlail)
			f.m_fTimer = 0;
		Print(string.Format("[ActiveRagdoll][prog] STEP %1 (loop %2): %3 for %4 s", m_iProgStep, m_iProgLoop, st.m_sLabel, st.m_fDuration), LogLevel.WARNING);
		CsvEvent("STEP " + st.m_sLabel);
		SetupSpanModes(st.m_iPose);
		OnStepStarted(st);
	}

	protected void UpdateProgram(CharacterAnimationComponent animComp, float dt, bool pulse)
	{
		ARAG_ProgramStep st = m_aProgram[m_iProgStep];
		m_fProgStepTime += dt;
		m_fFatigueTime += dt;
		float ramp = Math.Clamp(m_fProgStepTime / POSE_RAMP_TIME, 0, 1) * m_fStrength;

		if (UpdateTestPose(st, animComp, ramp, pulse, dt))
		{
			// handled by the test controller
		}
		else if (st.m_iPose == POSE_KICK)
		{
			if (pulse)
				UpdateKickTargets(m_fProgStepTime);
			ApplySpanSet(m_aPoseSpans, POSE_KICK, ramp, pulse, dt);
		}
		else if (st.m_iPose == POSE_CURLED || st.m_iPose == POSE_FETAL_ARMS_UP)
			ApplySpanSet(m_aPoseSpans, st.m_iPose, ramp * m_fFetalStrength, pulse, dt);
		else if (st.m_iPose > 0)
			ApplySpanSet(m_aPoseSpans, st.m_iPose, ramp, pulse, dt);

		UpdateSleep(dt);
		bool suppress = SuppressGuards(st);
		if (pulse && !suppress)
			AddJitter();

		if (st.m_bFlail)
			UpdateFlail(animComp, dt, pulse);

		if (st.m_bOrient && pulse)
			ApplyOrient();

		if (pulse)
		{
			if ((st.m_bLin || st.m_bSpin) && !suppress)
			{
				m_vTargetVelWorld = st.m_vVel;
				m_bStabLinear = st.m_bLin;
				Stabilize(animComp, st.m_bSpin);
				m_bStabLinear = true;
				m_vTargetVelWorld = vector.Zero;
			}
			FlushForces(animComp);
		}

		m_fProgTelemetryTimer -= dt;
		if (m_fProgTelemetryTimer <= 0)
		{
			m_fProgTelemetryTimer = 0.5;
			float tilt;
			float yaw;
			GetOrientError(tilt, yaw);
			Print(string.Format("[ActiveRagdoll][prog] %1 t=%2 vel=%3 m/s  spin=%4 rad/s  tilt=%5 deg  pose %6  scale=%7",
				st.m_sLabel, m_fProgStepTime, m_vComVelWorld.Length(), m_vSpinWorld.Length(), tilt, PoseErrorString(st.m_iPose), m_fLastForceScale));
		}

		if (m_fProgStepTime >= st.m_fDuration)
			NextProgramStep();
	}

	//! The n spans furthest from their target in the given pose: "name actual->target"
	protected string WorstSpans(int pose, int count)
	{
		array<float> errs = {};
		array<string> labels = {};
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			if (!sp.m_A.m_bValid || !sp.m_B.m_bValid || sp.m_iMode == 0)
				continue;
			float target = PoseTarget(sp, pose);
			float d = vector.Distance(sp.m_A.m_vPos, sp.m_B.m_vPos);
			errs.Insert(Math.AbsFloat(d - target));
			labels.Insert(string.Format("%1 %2->%3", sp.m_sName, d, target));
		}

		string res = "";
		for (int k = 0; k < count && !errs.IsEmpty(); k++)
		{
			int best = 0;
			for (int i = 1; i < errs.Count(); i++)
			{
				if (errs[i] > errs[best])
					best = i;
			}
			res += " | " + labels[best];
			errs.Remove(best);
			labels.Remove(best);
		}
		return res;
	}

	//! Mean / worst span error for a pose (HOOK-able: the test controller reports joint-mode poses)
	protected string PoseErrorString(int pose)
	{
		if (pose == 0)
			return "-";

		float sum = 0;
		float worst = 0;
		string worstName = "-";
		int n = 0;
		foreach (ARAG_Span sp : m_aPoseSpans)
		{
			if (!sp.m_A.m_bValid || !sp.m_B.m_bValid || sp.m_iMode == 0)
				continue;
			float e = Math.AbsFloat(vector.Distance(sp.m_A.m_vPos, sp.m_B.m_vPos) - PoseTarget(sp, pose));
			sum += e;
			n++;
			if (e > worst)
			{
				worst = e;
				worstName = sp.m_sName;
			}
		}
		if (n == 0)
			return "-";
		return string.Format("err mean=%1 worst=%2(%3)", sum / n, worstName, worst);
	}

	//------------------------------------------------------------------------------------------------
	// Debug: labels and telemetry
	//------------------------------------------------------------------------------------------------
	//! World-space labels:
	//!   YELLOW sphere + name   = body centre (site) and the bone it is anchored to
	//!   CYAN   sphere + J:name = joint pivot and the flex (deg) it has reached vs the spawn pose
	//!   GREY   small text      = raw skeleton bone origins (m_bLabelBones)
	protected void DrawLabels()
	{
		BaseWorld world = m_Owner.GetWorld();
		DebugTextFlags fl = DebugTextFlags.ONCE | DebugTextFlags.CENTER | DebugTextFlags.FACE_CAMERA;
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;

		foreach (ARAG_Joint j : m_aJoints)
		{
			if (!j.m_bValid)
				continue;
			vector p = m_Owner.CoordToParent(j.m_vPos);
			if (j.m_bSite)
			{
				string anchor = "";
				if (j.m_Anchor)
					anchor = " @" + j.m_Anchor.m_sName;
				Shape.CreateSphere(0xffffff00, sf, p, 0.035);
				DebugTextWorldSpace.Create(world, j.m_sName + anchor, fl, p[0], p[1] + 0.06, p[2], 13, 0xFFFFFF00, 0xA0000000);
			}
			else if (m_bLabelBones && !j.m_bVirtual)
			{
				Shape.CreateSphere(0xffb0b0b0, sf, p, 0.012);
				DebugTextWorldSpace.Create(world, j.m_sName, fl, p[0], p[1] - 0.03, p[2], 10, 0xFFB0B0B0, 0x80000000);
			}
		}

		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			if (!jc.m_Pivot || !jc.m_Pivot.m_bValid)
				continue;
			vector pp = m_Owner.CoordToParent(jc.m_Pivot.m_vPos);
			string ang = "";
			if (jc.m_bValid)
				ang = string.Format(" %1", Math.Round(ReachedFlexDeg(jc)));
			Shape.CreateSphere(0xff00ffff, sf, pp, 0.02);
			DebugTextWorldSpace.Create(world, "J:" + jc.m_sName + ang, fl, pp[0], pp[1] - 0.05, pp[2], 12, 0xFF00FFFF, 0xA0000000);
		}
	}

	//! Note for the next CSV row
	void CsvEvent(string note)
	{
		m_sCsvEvent += note + ";";
	}

	protected void CsvTick(float dt, bool pulse)
	{
		m_fCsvClock += dt;
		if (pulse)
			m_aCsvRows.Insert(CsvRow());

		m_fCsvFlushTimer -= dt;
		if (m_fCsvFlushTimer <= 0)
		{
			m_fCsvFlushTimer = 1.0;
			CsvFlush();
		}
	}

	protected string CsvRow()
	{
		string stepLabel = typename.EnumToString(ARAG_EBehavior, m_eBehavior);
		float stepT = m_fStateTime;
		if (m_eBehavior == ARAG_EBehavior.PROGRAM && m_iProgStep >= 0 && m_iProgStep < m_aProgram.Count())
		{
			stepLabel = m_aProgram[m_iProgStep].m_sLabel;
			stepT = m_fProgStepTime;
		}
		stepLabel.Replace(",", ";");	// a comma would shift every CSV column
		float tilt;
		float yaw;
		GetOrientError(tilt, yaw);

		vector v = m_vComVelWorld;
		string row = string.Format("%1,%2,%3,%4,%5,%6,%7,%8,%9", m_fCsvClock, stepLabel, stepT, v[0], v[1], v[2], m_vSpinWorld.Length(), tilt, yaw);
		row += string.Format(",%1,%2,%3", m_fLastForceScale, FatigueStrength(), FatigueThreshold());

		foreach (ARAG_JointCtl jc : m_aJointCtl)
		{
			float flex = 0;
			float abd = 0;
			if (jc.m_bValid)
				JointRestAngles(jc, flex, abd);
			row += string.Format(",%1,%2", flex * Math.RAD2DEG, abd * Math.RAD2DEG);
		}

		row += "," + m_sCsvEvent;
		m_sCsvEvent = "";
		return row;
	}

	protected void CsvFlush()
	{
		if (m_aCsvRows.IsEmpty() && m_bCsvHeader)
			return;

		FileMode mode = FileMode.APPEND;
		if (!m_bCsvHeader)
			mode = FileMode.WRITE;

		FileHandle fh = FileIO.OpenFile(CSV_PATH, mode);
		if (!fh)
		{
			Print("[ActiveRagdoll] Could not open " + CSV_PATH, LogLevel.WARNING);
			m_aCsvRows.Clear();
			return;
		}

		if (!m_bCsvHeader)
		{
			m_bCsvHeader = true;
			string header = "time,step,stepTime,velX,velY,velZ,spin,tiltDeg,yawDeg,forceScale,fatigueStrength,fatigueThreshold";
			foreach (ARAG_JointCtl jc : m_aJointCtl)
				header += string.Format(",%1_flex,%1_abd", jc.m_sName);
			header += ",events";
			fh.Write(header + "\n");
			Print("[ActiveRagdoll] Full-rate telemetry -> " + CSV_PATH, LogLevel.WARNING);
		}

		foreach (string r : m_aCsvRows)
			fh.Write(r + "\n");
		fh.Close();
		m_aCsvRows.Clear();
	}

	//------------------------------------------------------------------------------------------------
	// Helpers
	//------------------------------------------------------------------------------------------------
	static vector Cross(vector a, vector b)
	{
		return Vector(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
	}

	static vector RandomUnitVector()
	{
		for (int i = 0; i < 8; i++)
		{
			vector v = Vector(Math.RandomFloat(-1, 1), Math.RandomFloat(-1, 1), Math.RandomFloat(-1, 1));
			float l = v.Length();
			if (l > 0.05 && l <= 1)
				return v * (1 / l);
		}
		return vector.Up;
	}
}
