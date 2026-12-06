//------------------------------------------------------------------------------------------------
//! ARAG RAGDOLL - our own physics ragdoll (Euphoria-style), built entirely in script.
//!
//! 20 rigid bodies (one entity + dynamic Physics each), 19 6DOF joints:
//!   pelvis - spineLow - spineHigh - chest - neck - head
//!   chest - clavicle - upperArm - foreArm - hand        (x2)
//!   pelvis - thigh - shin - foot                         (x2)
//! Built from a character's skeleton (segment lengths), laid out in a NEUTRAL pose (upright torso, arms
//! hanging, legs straight) so every joint's zero is anatomical zero.
//!
//! Every joint uses the same frame (= the child body's frame at build time):
//!   X = flex axis (character right)   Y = twist axis (along the child bone)   Z = X cross Y (abduction)
//! The engine's 6DOF limits Y (twist) to +/-90 deg, which suits twist.
//!
//! LIMITS per joint, anatomical degrees (flex + = bend forward / knee heel-to-butt / ankle toes-up,
//! abd + = away from the midline, twist + = external):
//!   - hard limits: engine 6DOF limits (symmetric by default until the sign convention is verified)
//!   - SPRING-BACK: inside the hard range, a soft range m_fSoftMargin deg narrower; beyond it a script
//!     spring (m_fSpringK) pushes back - the joint can be forced there but always returns
//! MOTORS (Euphoria "muscles") per joint: torque = K * (target - current) - D * relative angular velocity,
//! capped at m_fMaxTorque, applied +tau on the child and -tau on the parent (internal: no net force/torque).
//! MODES: ACTIVE (track the pose target), STIFF (hold the angle it had at the step start), RELAXED (no
//! motor; only a little muscle tone, passive damping and the spring-back limits).
//------------------------------------------------------------------------------------------------

class ARAG_RagBody
{
	string m_sName;
	int m_iShape;			//!< 0 capsule (along Y), 1 box, 2 sphere
	float m_fRadius;
	vector m_vBox;			//!< box size (x width, y along the bone, z depth)
	//! the collision CAPSULE: centres of its two end spheres in the body's frame (radius m_fRadius).
	//! Shapes: 0 capsule along the bone, 1 box (old feet only), 2 sphere, 3 sole capsule (foot: level,
	//! heel to toe at sole height), 4 roll (torso: across the body, side to side)
	vector m_vCapA;
	vector m_vCapB;
	float m_fMass;
	vector m_vA;			//!< build: segment start / end (world)
	vector m_vB;
	float m_fLength;
	IEntity m_Ent;

	// sampled each step (world)
	vector m_vAx0;
	vector m_vAx1;
	vector m_vAx2;
	vector m_vPos;
	vector m_vVel;
	vector m_vOmega;

	// spike detector
	vector m_vOurForce;		//!< N: the sum of our forces on this body this step (muscles)
	vector m_vOurTorque;	//!< N m: the sum of our torques (joint torques + muscle forces' moments)
	vector m_vPrevVel;
	vector m_vPrevOmega;
	// spike / chatter classification: a big jump is held one step; reversed next step = CHATTER, else SPIKE
	bool m_bPendJump;
	vector m_vPendDV;
	vector m_vPendDW;
	string m_sPendMsg;
	int m_iChatter;			//!< reversed jump pairs since the last report
	bool m_bPrevValid;
	vector m_vTgt[4];		//!< our solver's pose for this body (the skin's source; the PROXY is driven to it)
	bool m_bTgt;
	// contacts (EOnContact): what this body last touched and on which step
	int m_iContactStep = -100;
	int m_iContactKind;		//!< 1 our own body (self-collision), 2 ground / static, 3 another dynamic object
	bool m_bGlued;			//!< FOOT GLUE: planted and held where it landed
	PhysicsJoint m_GlueJoint;	//!< ... by a joint to the world (inside the solver: holds at any physics rate)
	vector m_vGluePos;
	float m_fSoleR;			//!< sole capsule radius (feet), for the sole's height over the ground
	bool m_bHasSole;		//!< this body carries the SOLE (20 bodies: the foot; 11 bodies: the shin)
	vector m_vSoleA;		//!< sole capsule centre line, body-local (heel end / toe end)
	vector m_vSoleB;
	string m_sContactWith;
	int m_iPendKind;		//!< contact kind when the pending jump happened (0 none)
	string m_sPendWith;
	// JITTER LAB: ground / static contact since the last recorded step
	float m_fLabImpulse;	//!< N s (contact impulses along their normals)
	int m_iLabContacts;
}

//! One of our ragdoll bodies: reports its contacts to the ragdoll (spikes vs impacts, self-collision, 0g drift)
class ARAG_RagPartEntityClass : GenericEntityClass
{
}

class ARAG_RagPartEntity : GenericEntity
{
	ARAG_RagdollEntity m_Rag;
	int m_iBody = -1;

	void ARAG_RagPartEntity(IEntitySource src, IEntity parent)
	{
		SetEventMask(EntityEvent.CONTACT);
	}

	override void EOnContact(IEntity owner, IEntity other, Contact contact)
	{
		if (m_Rag)
			m_Rag.OnBodyContact(m_iBody, other, contact);
	}
}

class ARAG_RagJoint
{
	string m_sName;
	int m_iParent;
	int m_iChild;
	int m_iSide;			//!< -1 left, 0 centre, 1 right
	bool m_bPassiveSpring;	//!< a passive sprung joint (sprung ankles): its own engine spring, always on
	bool m_bExactAbd;		//!< engine sideways limit = the anatomical range (+margin), not symmetric +-(max + 10)
	int m_iGroup;			//!< 0 torso/head, 1 left arm, 2 right arm, 3 left leg, 4 right leg

	// anatomical limits (deg)
	float m_fFlexMin;
	float m_fFlexMax;
	float m_fAbdMin;
	float m_fAbdMax;
	float m_fTwistMin;
	float m_fTwistMax;
	float m_fSoftMargin;	//!< deg inside the hard limits where spring-back starts
	float m_fSpringK;		//!< N m / rad beyond the soft range

	// motor
	float m_fStiffness;		//!< N m / rad
	float m_fDamping;		//!< N m / (rad/s)
	float m_fMaxTorque;		//!< N m

	// per-axis gains actually used (x = flex axis, y = twist axis, z = abd axis), capped for stability
	vector m_vK;			//!< motor stiffness
	vector m_vD;			//!< motor damping
	vector m_vKs;			//!< spring-back stiffness
	vector m_vInertia;		//!< effective inertia of the relative rotation about each axis (free pair, worst case)
	float m_fDampFrac;		//!< max total D * dt / Ie for this joint, from the load on its two bodies

	// anatomical -> raw axis sign (raw = rotation about the joint axis, right-hand rule)
	float m_fFlexSign = 1;
	float m_fAbdSign = 1;
	float m_fTwistSign = 1;

	// rest, in the parent body's local frame
	vector m_vJx;
	vector m_vJy;
	vector m_vJz;
	vector m_vPivotLocal;	//!< pivot in the parent body's frame
	PhysicsJoint m_Joint;
	Physics6DOFSpringJoint m_Spring;	//!< same joint: engine (implicit) spring + damping per angular axis

	// runtime
	float m_fRawX;			//!< measured raw angles (rad)
	float m_fRawY;
	float m_fRawZ;
	float m_fTFlex;			//!< target, anatomical deg
	float m_fTAbd;
	float m_fTTwist;
	int m_iMode = 0;		//!< 0 relaxed, 1 stiff, 2 active (set by the behaviour; none = relaxed)
	float m_fHoldX;			//!< STIFF: raw angles captured at the step start
	float m_fHoldY;
	float m_fHoldZ;
	bool m_bFlexWidened;
	bool m_bLockTwist;		//!< twist axis locked in the engine (tiny range)
	bool m_bLockAbd;		//!< abduction axis locked in the engine (tiny range)
	bool m_bLockWidened;	//!< a locked axis temporarily opened for a taken-over pose
	bool m_bSpringOff;		//!< the controller switched this joint's engine spring off (e.g. a swinging leg)
	bool m_bMotorOn;		//!< the controller switched this joint's motor on, on top of the muscles
	float m_fSpringFade = 1;	//!< 0..1: this joint's spring fading back in after the controller released it
	vector m_vLimLo;		//!< current engine hard limits per axis (x flex, y twist, z abd), OUR raw angle convention, deg
	vector m_vLimHi;
	vector m_vLim0Lo;		//!< the joint's normal limits (as built), same convention
	vector m_vLim0Hi;
	bool m_bAxisWidened;
	int m_iBounceCount;		//!< limit bounces since the last report (limit chatter)	//!< twist / sideways limit temporarily widened for a taken-over pose
	vector m_vBounceArm;	//!< per axis: +1 pressing the upper limit, -1 the lower, 0 not (limit restitution)	//!< engine flex limit temporarily widened to a taken-over pose beyond it
	vector m_vBlendFrom;
	vector m_vPrevRelW;		//!< last step's relative spin (jitter meter)
	int m_iFlips;			//!< relative spin reversals since the last log (jitter meter)	//!< anatomical angles (flex, abd, twist; deg) when the current pose blend began

	// JITTER LAB knobs (x the built value; from the body's tuning file / a lab job - ARAG_LabTuning)
	float m_fLabK = 1;
	float m_fLabD = 1;
	float m_fLabKs = 1;
	float m_fLabVisc = 1;
	float m_fLabMuscle = 1;
	float m_fLabSpring = 1;
	float m_fLabSpringD = 1;
	float m_fLabCap = 1;
	// JITTER LAB: this step's torque on the joint BY SOURCE (parent frame, N m) and its relative spin
	vector m_vLabRelW;
	vector m_vLabMotorP;	//!< motor stiffness part (or the relaxed tone)
	vector m_vLabMotorD;	//!< motor damping part
	vector m_vLabVisc;		//!< passive viscosity
	vector m_vLabBack;		//!< spring-back beyond the soft range
	vector m_vLabClip;		//!< what the per-step cap took off (negative of the excess)
	vector m_vLabBounce;	//!< limit restitution
	vector m_vLabMuscle;	//!< muscles crossing it (summed as they apply)

	float Flex() { return m_fRawX * m_fFlexSign * Math.RAD2DEG; }
	float Abd() { return m_fRawZ * m_fAbdSign * Math.RAD2DEG; }
	float Twist() { return m_fRawY * m_fTwistSign * Math.RAD2DEG; }
}

//------------------------------------------------------------------------------------------------
[EntityEditorProps(category: "ActiveRagdoll", description: "Script-built active ragdoll (spawned by the director)")]
class ARAG_RagdollEntityClass : GenericEntityClass
{
}

class ARAG_RagdollEntity : GenericEntity
{
	static const string MATERIAL = "{DA94EA1EF2914EB7}Common/Materials/Game/flesh.gamemat";	//!< game flesh: friction 0.85, restitution 0.1
	//! ours (Materials/): no bounce (restitution 0) and more grip; feet / hands grip hardest so they don't slide apart
	static const string MATERIAL_BODY = "{5D19E7B3A2C64F13}Materials/ARAG_RagdollBody.gamemat";	//!< friction 1.2
	//! TWIN SOLE: bench - one capsule rolled sideways at mu 0.22 (vs 1.98 along it) and pivoted at weight x
	//! 1.4 cm; friction tops out near 2 whatever the material says. Two capsules side by side sit flat.
	static const float SOLE_HEEL = 0.07;
	static const float SOLE_SHIN_R = 0.03;		//!< m, the 11-body sole capsule's radius		//!< m, the sole's flat part starts this far behind the ankle (under the heel)
	static const float SOLE_TWIN_R = 0.022;		//!< m, radius of each sole capsule
	static const float SOLE_TWIN_HALF = 0.032;	//!< m, each capsule's centre line out from the sole's middle (sole 10.8 cm wide)
	static const string MATERIAL_GRIP = "{5D19E7B3A2C64F12}Materials/ARAG_RagdollGrip.gamemat";	//!< friction 4 (was 2: bench measured mu 1.8 along the sole)
	static const float SEGMENT_GAP = 0.02;		//!< m kept clear at each end of a body (no start overlap)
	static const float RELAX_TONE = 0.05;		//!< relaxed: fraction of the motor stiffness toward neutral
	static const float PASSIVE_DAMP = 0.15;		//!< relaxed: fraction of the motor damping
	//! Torques are applied explicitly once per physics step, so stiffness must respect the step:
	//! K <= I * OMEGA_MAX^2 and D <= I * DAMP_MAX / dt, with I the effective inertia about the axis.
	//! Uncapped, a 15 N m/rad wrist on a 0.5 kg hand (omega ~120 rad/s, dt 1/60) exploded the ragdoll.
	static float OMEGA_DT = 0.4;			//!< max omega * physics dt for any motor/spring axis
	static float DAMP_MAX = 0.5;			//!< max D * dt / I (table gains)
	//! STABILITY BUDGETS. Everything we apply is explicit (computed from this step's state, applied once), which
	//! is stable per joint only while the SUM of what acts on it stays within
	//!   stiffness  K * (dt / I) <= OMEGA_DT^2        damping  D * dt / I < 1 (above: motion reverses each step = jitter)
	//! Each source gets a fixed share of that, so the total stays inside whatever the sliders say:
	//!   stiffness: muscles 60 % (split evenly over the muscles crossing the joint), spring-back 40 %
	//!   damping:   muscles 25 % (split the same way), joint passive / motor damping 10 %, spring-back 10 %
	//! Damping is kept to 45 % because joints in a CHAIN (pelvis - spine - spine - chest) push the middle
	//! segments from both sides: the chain's fastest mode sees up to ~2x one joint's damping (85 % x 2 made the
	//! spine reverse 40-75 times a second). The engine's own body damping (implicit) does the heavy damping.
	static float DAMP_LIMIT = 0.1;			//!< joint passive / motor damping and spring-back damping: max D * dt / I each
	static float SPRINGBACK_K_BUDGET = 0.4;	//!< spring-back: share of the stiffness limit
	static float MUSCLE_K_BUDGET = 0.6;		//!< all muscles crossing a joint: share of its stiffness limit
	static float MUSCLE_D_BUDGET = 0.25;		//!< all muscles crossing a joint: max total D * dt / I
	//! BODY damping budget: the damping torques of ALL joints on one body may remove at most this fraction
	//! of its relative spin per step (below 1: never reverses = no jitter). Split by each joint's share.
	static float DAMP_BODY = 0.8;
	static float DV_MAX = 3.0;			//!< max spin change (rad/s) one joint torque may give per physics step
	static const int DIAG_STEPS = 8;			//!< motor steps logged in detail after the motors start
	static const float SPIKE_DV = 1.0;			//!< m/s change in ONE physics step = a spike (> 12 g at 120 Hz)
	static const float SPIKE_DW = 15.0;			//!< rad/s change in ONE physics step = a spike
	static const int SPIKE_LOG_MAX = 6;			//!< spike lines per second at most
	static const float BLOCK_GAP = 0.08;		//!< m: non-adjacent bodies closer than this at build don't collide

	// Settings (set by the director before Build) ------------------------------------------------
	float m_fStrength = 1.0;			//!< motor strength multiplier
	float m_fDampScale = 1.0;			//!< joint rotation damping multiplier (all modes), capped per axis at DAMP_LIMIT
	//! JOINT VISCOSITY: passive resistance to every joint's rotation speed, as a fraction of the most the
	//! explicit solver can stably take (1 = removes the whole remaining budget of relative spin per step)
	float m_fJointViscosity = 1.0;
	//! FEET: a flat capsule from heel to toe at sole height (bench: a box foot never comes to rest on the
	//! terrain - 0.24 m/s, 6 rad/s at rest; capsules and spheres settle completely). The torso is capsule
	//! rolls too: no boxes anywhere unless this is off (then the feet are the old boxes)
	bool m_bCapsuleFeet = true;
	//! MUSCLES AS JOINT TORQUES: each muscle's pull becomes, at every joint it crosses, the torque its line
	//! makes about that joint - an equal and opposite pair on the joint's two bodies, no point forces
	//! (bench: point forces + holding made a loaded foot slide 11-22 cm and buzz; torques: 2 cm, 30x calmer)
	bool m_bMuscleTorque = true;
	//! ... without their TWIST part: a muscle line slightly off the bone also twists it, and forearm / hand
	//! are so light about their length that a few N m spun them 60-80 rad/s (97-100 % about the long axis).
	//! Twist is then left to the joint's damping, viscosity and limits
	bool m_bMuscleNoTwist = true;
	//! keep the ENGINE joint springs (solver-side, toward the standing build pose) on with the muscles
	bool m_bSpringWithMuscles = false;
	int m_iLayerMask = EPhysicsLayerDefs.Ragdoll;
	bool m_bExactEngineLimits = false;	//!< false: twist/abduction engine limits symmetric (+10 deg); FLEX is always exact
	bool m_bFlipFlexLimits = true;		//!< engine joint angles have the OPPOSITE sign to ours (verified: false locked knees backwards)
	// SHOVE (balance training): a steady push on one body for a short time, applied every physics step
	protected int m_iShoveBody = -1;
	protected vector m_vShoveF;			//!< N, world
	protected float m_fShoveLeft;			//!< s still to push
	bool m_bFootGlue;					//!< TEST: a planted foot is GLUED where it landed (no slide, no spin; it may still lift)
	protected int m_iGlueSteps;
	protected bool m_bGlueAnnounced;
	static const float GLUE_PULL = 0.2;		//!< per step, this fraction of the drift from the landing spot is pulled back
	static const float GLUE_PULL_MAX = 0.5;	//!< m/s, the most the pull-back moves it
	static const float GLUE_LIFT_V = 0.3;	//!< m/s upward: the foot is lifting, let go
	static const float GLUE_ON_H = 0.03;	//!< m: the sole's lowest point this close to the ground = planted (contact events flicker)
	static const float GLUE_OFF_H = 0.06;	//!< m: ... and let go only above this (no flicker in between)
	protected int m_iGlueFoot[2];			//!< steps glued / seen, per foot (log)
	protected int m_iGlueSeen;
	protected float m_fGlueLogT;
	static ARAG_RagdollEntity s_GlueLogRag;
	static bool s_bGlueJointTried;		//!< a world joint was attempted once (if it threw, never again)
	static bool s_bGlueJointWorks;	//!< the one ragdoll that logs the glue (training runs several, all quiet)
	bool m_bSymmetricStart;				//!< start from the symmetric BUILD pose, not the soldier's animated stance
	bool m_bSimpleBody;					//!< 11 BODIES (the game's own ragdoll split): pelvis, chest, head, upper arm,
										//!< forearm + hand, thigh, shin + foot (sole fixed to the shin) - no ankle / wrist
	//! SPRUNG ANKLES (11 bodies only): shin and foot are separate bodies again (shin 3.5 + foot 1.1 kg = the
	//! merged 4.6), joined by an ankle with NO muscles: a stiff engine spring toward the build pose (foot at a
	//! right angle to the shin) inside narrow hard limits, twist locked. Why the engine's spring and not ours:
	//! our explicit joint gains are capped by the foot's tiny inertia (~0.005 kg m^2 -> at most ~20 N m/rad
	//! stable at 60 Hz) - far too soft to hold a body. The engine's spring is solved with the contacts and
	//! limits. Its damping knob scales how fast it closes the error each step, so a big K x D overshoots on
	//! a foot in the air: keep K x D small. Our usual joint viscosity damps it on top (stable by construction).
	bool m_bSprungAnkles;
	float m_fAnkleSpringK = 600;
	float m_fAnkleSpringD = 0.006;
	//! toes up / down: MUSCLES (soleus, gastrocnemius, tibialis - the net drives them), no spring, the 20-body's
	//! range. Sideways roll: the stiff spring, narrow stops. Twist: locked.
	static const float ANKLE_FLEX_MIN = -45;
	static const float ANKLE_FLEX_MAX = 25;
	static const float ANKLE_ABD = 10;		//!< deg each way (sole rolling in / out)
	protected bool m_bPassiveSpringNext;	//!< (building) the next AddJoint is a passive sprung joint
	protected bool m_bSoleNext;			//!< (building) the next body gets a sole, toe at m_vSoleToeW
	protected vector m_vSoleToeW;
	bool m_bTwinSole = true;			//!< each sole = TWO parallel capsules side by side (a flat contact patch: no rolling, grips twist)
	bool m_bGripMaterials = true;		//!< our no-bounce / high-grip materials (off = the game's flesh)
	static const float FLEX_HARD_MARGIN = 5;
	static const float LOCK_RANGE = 10;		//!< deg: an axis with this little range is locked in the engine
	//! LIMIT RESTITUTION: a joint bouncing back off a hard limit keeps LIMIT_RESTITUTION of its rebound speed
	//! (0.707 = half the energy lost); removed once, on the first step it moves away from the limit
	static const float LIMIT_RESTITUTION = 0.707;
	static const float LIMIT_CONTACT = 1.5;		//!< deg from a hard limit that counts as touching it
	static const float LIMIT_MIN_SPIN = 0.3;	//!< rad/s: slower contacts are ignored	//!< deg past the anatomical flex range the engine allows
	//! MUSCLES (layer on top of the skeleton, Ragdoll/Muscles): line forces between attachment points,
	//! pulling the body toward m_Posture. Off = skeleton only.
	//! With muscles ON they are the only actuators: behaviours act through them, joint motors are off.
	bool m_bMuscles = false;
	float m_fMuscleStrength = 1.0;	//!< max force multiplier (hard ceiling on every muscle)
	float m_fMuscleTone = 0.05;		//!< NEUTRAL POSTURE stiffness, fraction of each muscle's stability limit (always on)
	float m_fMuscleActive = 1.0;	//!< behaviour (servo) stiffness at full activation, fraction of the limit
	float m_fMuscleDamping = 0.2;	//!< passive damping, fraction of each muscle's damping limit
	//! ENGINE body damping (solver-implicit, stable at any value) on every body's spin; hands and feet - the
	//! lightest, where our explicit forces are weakest and contacts / limits jolt most - get twice this
	float m_fBodySpinDamping = 0.3;
	static const float BODY_LIN_DAMPING = 0.05;	//!< kept low: linear damping would slow falls
	float m_fMuscleHold = 1.0;		//!< servo HOLDING (integral) strength: builds force while a muscle stays off its target (0 = off)
	float m_fTransitionScale = 1.0;	//!< multiplies every behaviour's pose transition time (0 = all instant)
	float m_fPostureServo;		//!< SET-LENGTH TEST: > 0 = every relaxed joint's muscles servo to their neutral-posture (NBP) rest lengths at this level
	ref ARAG_MusclePosture m_Posture;	//!< null = default (approx. NASA neutral body posture)

	//! Behaviour (own files, Ragdoll/Behaviors). null = every joint relaxed: it just flops.
	ref ARAG_RagBehavior m_Behavior;
	//! CONTROLLER (optional): a per-ragdoll layer on top of the behaviour - e.g. the balance policy. Each
	//! frame it may add offsets (deg) to every ACTIVE joint's target. It never changes the behaviour.
	ref ARAG_RagController m_Controller;
	bool m_bQuiet;		//!< no per-second / behaviour log lines (training runs many ragdolls)
	//! ENGINE joint spring (solver-implicit, stable at any value) on each joint's angular axes, pulling toward
	//! the joint's zero (neutral build pose): stiffness = this fraction of the joint's table stiffness
	float m_fJointSpringK = 0.1;
	//! ENGINE joint spring damping, 0..1 (1 = none); only acts while the spring stiffness above is > 0
	float m_fJointSpringDamp = 0.04;
	bool m_bSpringRelaxedOnly = false;	//!< engine spring only on RELAXED joints (does not fight poses)
	bool m_bDebugDraw = true;
	bool m_bLabels;
	int m_iStage = 2;					//!< 0 bodies only, 1 + joints (no torques), 2 + motors / spring-back
	protected bool m_bJointCollides;		//!< the next AddJoint keeps collision between its two bodies on
	protected bool m_bExactAbdNext;			//!< the next AddJoint gets an exact engine sideways limit
	bool m_bBlockers = false;			//!< free 6DOF joints switching off collision of close non-adjacent pairs
	string m_sTag = "";					//!< log prefix (several ragdolls side by side)
	static const float RUNAWAY_SPEED = 40.0;	//!< m/s: any body faster -> the ragdoll is deleted (no solver hang)
	//! SPIN SAFETY: no human segment spins faster than this (a hard kick ~30 rad/s); faster is a numerical
	//! blow-up starting, so the body's spin is cut back to it (and logged: it is still a bug to find)
	static float SPIN_SAFE = 50.0;
	protected int m_iSpinClamps;
	protected string m_sSpinClampMsg;

	// State --------------------------------------------------------------------------------------
	protected ref array<ref ARAG_RagBody> m_aBodies = {};
	protected ref array<ref ARAG_RagJoint> m_aJoints = {};
	// FEATHERSTONE mode: our own solver (ARAG_FsRagdoll) moves the bodies; Bullet only keeps them as collision shapes
	ref ARAG_FsRagdoll m_Fs;
	protected ref array<int> m_aFsLink = {};		//!< per body: its Featherstone link
	protected ref array<vector> m_aFsOff = {};		//!< per body: 4 rows - its entity matrix in its link frame
	protected float m_fFsAcc;
	ref ARAG_FsPolicy m_FsPolicy;		//!< the balance policy driving our muscles (null = hold / limp)
	ref ARAG_FsAmpPolicy m_FsAmp;		//!< ...or the AMP policy (fs_amp.py, distilled)
	vector m_vFsGoal;		//!< AMP goal velocity at take-over (x right, z forward, m/s, his heading frame); zero = stand
	bool m_bFsAuto;			//!< switch to our solver as soon as the take-over is done (ARAG_RagdollSettings.s_bFeatherstone)
	bool m_bFsBalance;		//!< ...and balance with the trained net (the director's test soldier only)
	string m_sFsPolicy = "$profile:ARAG_FsBalance.txt";
	protected bool m_bFsTried;
	bool m_bFsFrozen;		//!< MOTION RECORDER: the model only (no stepping, no posing of the bodies)
	ref ARAG_StepRecorder m_FsRec;	//!< NET TEST: one row per solver step (ARAG_NetTest)
	protected ref array<int> m_aMcAxis;	//!< recorder: per body, the bone axis (1-based, signed) that points to his right (torso / head)
	protected ref array<vector> m_aMcCorr;	//!< recorder: per link, sampled frame -> model frame (fixed, from the first sample)
	protected vector m_vMcRootCorr;		//!< recorder: model root - sampled root on the first sample (the take-over's ground lift)
	protected float m_fFsT;			//!< s on our solver (status trace)
	protected float m_fFsY0;
	protected int m_iFsLog;
	protected bool m_bFsFell;
	bool m_bFsFailed;
	protected ref array<ref ARAG_Muscle> m_aMuscles = {};
	protected ref array<vector> m_aSnap = {};	//!< body transforms (4 rows each) for ResetToSnapshot
	// SUPPORT ASSIST (a fading harness while the muscles take the weight)
	static const float GROUND_CLEAR = 0.005;	//!< m: bodies are lifted at take-over so nothing starts inside the ground
	static const float ASSIST_K = 1500;			//!< N/m: pelvis / chest held over their start spot
	static const float ASSIST_C = 200;			//!< N s/m
	static const float ASSIST_KR = 150;			//!< N m/rad: pelvis / chest held at their start orientation
	static const float ASSIST_CR = 8;			//!< N m s/rad
	static const float ASSIST_KV = 5000;		//!< N/m: height held (pushes UP only, only while below the start height)
	static const float ASSIST_CV = 300;			//!< N s/m
	protected bool m_bAssistWarned;
	protected float m_fAssistHold;
	protected float m_fAssistFade;
	protected float m_fAssistT = -1;			//!< s since the assist began (-1 = off)
	protected bool m_bAssistTarget;
	protected vector m_vAsPos[2];
	protected vector m_vAsX[2];
	protected vector m_vAsY[2];
	protected vector m_vAsZ[2];
	protected bool m_bMuscleOffWarned;
	protected vector m_vBuildRight;		//!< character axes in the build (standing) pose, for muscle attachments
	protected vector m_vBuildUp;
	protected vector m_vBuildFwd;
	protected ref array<PhysicsJoint> m_aBlockers = {};
	protected bool m_bBuilt;
	protected float m_fTime;
	protected float m_fBhvTime;			//!< s since the behaviour started
	protected int m_iBhvPhase = -1;		//!< behaviour phase last applied (modes refreshed when it changes)
	protected float m_fBlendStart;		//!< behaviour time the current pose blend began
	protected float m_fBlendTime;		//!< s, its length (0 = no blend)
	protected int m_iSimSteps;			//!< EOnSimulate calls seen
	protected int m_iFixedSteps;		//!< EOnFixedFrame calls seen
	protected int m_iMoveSteps;			//!< EOnPhysicsMove calls seen
	protected float m_fSimDt;
	protected float m_fFixedDt;
	//! Motor driver, chosen after DRIVER_PROBE s by call rate: 1 EOnSimulate, 2 EOnPhysicsMove, 3 EOnFixedFrame, 4 EOnFrame
	protected int m_iDriver;
	protected bool m_bDriverChecked;	//!< the driver was confirmed / switched after DRIVER_PROBE
	protected int m_iMotorSteps;		//!< motor steps run (diagnostics)
	protected int m_iSpikesLogged;		//!< spike lines this second
	protected int m_iSpikes;			//!< spikes this second
	protected int m_iBounces;			//!< limit bounces damped this second
	protected int m_iStepCount;			//!< physics steps run (contact timing)
	protected int m_iImpacts[4];		//!< confirmed big jumps WITH a contact, by kind (1 self, 2 ground, 3 other)
	protected int m_iContacts[4];		//!< contact events this second, by kind
	protected int m_iChatterContact;	//!< chatter pairs with a contact
	protected string m_sOtherContacts;	//!< names of other dynamic objects touched this second
	protected vector m_vPrevP;
	protected vector m_vPrevL;
	protected bool m_bMomValid;
	static const float DRIVER_PROBE = 0.3;
	protected float m_fFrameDtAvg = 1.0 / 60.0;
	protected float m_fLoopDt;			//!< dt of the callback that drives the motors (0 = not chosen yet)

	//! First call of the driving callback: if it ticks slower than physics, cap gains for its interval
	protected void UseLoop(float dt, string driver)
	{
		if (m_fLoopDt > 0)
			return;
		m_fLoopDt = Math.Max(dt, m_fPhysDt);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] motors driven by %2 (dt %3, physics dt %4)", m_sTag, driver, dt, m_fPhysDt), LogLevel.WARNING);
		if (m_fLoopDt > m_fPhysDt * 1.2)
			ComputeJointGains(m_fLoopDt);
	}
	protected bool m_bFrameDriven;
	protected float m_fLogTimer;
	protected bool m_bDead;

	// Skin --------------------------------------------------------------------------------------
	//! Skeleton bones posed from the bodies (in parent-first order), their parent index in this list, and
	//! the body driving each one (-1 = keeps its bind offset from its parent)
	protected ref array<string> m_aSkinBones = {};
	protected ref array<int> m_aSkinParent = {};
	protected ref array<int> m_aSkinBody = {};
	protected ref array<vector> m_aSkinOffset = {};	//!< 4 per bone: bone matrix in its body's frame
	protected ref array<IEntity> m_aSkins = {};
	protected ref array<int> m_aSkinIds = {};			//!< per skin * bone: TNodeId (-1 missing)
	protected ref array<vector> m_aBindLocal = {};		//!< per skin * bone: 4 rows
	protected ref array<vector> m_aBindModel = {};		//!< per skin * bone: 4 rows
	protected ref array<bool> m_aSkinLive = {};			//!< per skin: base pose re-read every frame (animated soldier)
	protected ref array<vector> m_aBindParent = {};		//!< per skin * bone: REAL parent's bind model (model * inverse(local))
	//! SetBoneMatrix convention, found at runtime: 0 final = bind * m, 1 final = m * bind, 2 absolute local
	int m_iSkinOrder;			//!< set by the director; the read-back check below is diagnostic only
	protected int m_iSkinChecks;
	protected bool m_bSkinLocked;
	protected bool m_bSkinBadLogged;
	protected IEntity m_SkinSoldier;		//!< soldier used as the skin (if any)
	protected bool m_bHadSoldier;			//!< a soldier skin was attached (gone = delete ourselves)
	protected SimulationState m_eSoldierSim = SimulationState.SIMULATION;	//!< his physics state before we took over
	protected int m_iSoldierLayer = -1;		//!< his physics layers before we took over (-1 = not changed)
	protected bool m_bDriveSoldierPhysics;	//!< his physics body is driven to his entity every frame (hit colliders follow)
	protected bool m_bSoldierKinematic;
	protected ref array<int> m_aSoldierGeomLayer = {};
	static float s_fBigShape = 1.0;	//!< m: a hit-zone shape whose bounds' diagonal is longer than this is a whole-body one (switched off while ours)	//!< his shapes' layers before the take-over (restored on release)

	//! per shape of his body: hit colliders -> fire layers only, everything else -> none. Returns a summary
	protected string SoldierShapesForHits(IEntity soldier, Physics sp, int fire)
	{
		array<int> hitIds = {};
		SCR_CharacterDamageManagerComponent dm = SCR_CharacterDamageManagerComponent.Cast(soldier.FindComponent(SCR_CharacterDamageManagerComponent));
		if (dm)
		{
			array<HitZone> zones = {};
			dm.GetAllHitZones(zones);
			array<int> ids = {};
			foreach (HitZone z : zones)
			{
				ids.Clear();
				z.GetColliderIDs(ids);
				foreach (int id : ids)
					hitIds.Insert(id);
			}
		}
		// each shape's own layers BEFORE anything changes (the body's mask is applied to every shape)
		m_aSoldierGeomLayer.Clear();
		for (int r = 0; r < sp.GetNumGeoms(); r++)
			m_aSoldierGeomLayer.Insert(sp.GetGeomInteractionLayer(r));
		sp.SetInteractionLayer(m_iSoldierLayer & fire);
		int nHit = 0;
		string off = "";
		for (int i = 0; i < sp.GetNumGeoms(); i++)
		{
			int was = m_aSoldierGeomLayer[i];
			vector gmn, gmx;
			sp.GetGeomWorldBounds(i, gmn, gmx);
			float size = vector.Distance(gmn, gmx);
			if (hitIds.Find(i) >= 0 && size > s_fBigShape)
			{
				// a whole-body shape (on his root, not a bone): it stays where he was taken over - off
				sp.SetGeomInteractionLayer(i, 0);
				off += string.Format(" %1(%2, BIG %3 m)", sp.GetGeomName(i), was, Math.Round(size * 100) * 0.01);
				continue;
			}
			if (hitIds.Find(i) >= 0)
			{
				int keep = was & fire;
				if (keep == 0)
					keep = EPhysicsLayerDefs.FireGeometry;
				sp.SetGeomInteractionLayer(i, keep);
				nHit++;
			}
			else
			{
				sp.SetGeomInteractionLayer(i, 0);
				off += string.Format(" %1(%2)", sp.GetGeomName(i), was);
			}
		}
		return string.Format("%1 hit colliders kept, switched off:%2", nHit, off);
	}
	protected int m_iBodyFollowLog;
	protected vector m_aFreeEnt[4];		//!< pinned: his entity transform if it followed our pelvis (hand-back)
	protected bool m_bFreeEnt;
	// pending take-over of a game character (ReplaceCharacter)
	protected IEntity m_Pending;
	protected bool m_bPendingWait;			//!< wait for the game's own ragdoll first
	protected bool m_bPendingDead;			//!< ...and for the weapon drop
	protected IEntity m_PendingWeapon;
	protected bool m_bWeaponCollisionOff;		//!< we switched a held weapon's collision off (restored on drop / release)
	protected SimulationState m_eWeaponSim;
	protected bool m_bGameRagdollWarned;
	protected bool m_bWeaponGrace;			//!< dropped weapon kept from colliding with our bodies until it is clear
	protected int m_iWeaponRemovedLayers;	//!< layer bits taken off it meanwhile (given back once clear)
	static const float WEAPON_CLEAR = 0.45;	//!< m from every body of ours before a dropped weapon collides with us
	protected int m_iPendingStage;
	bool m_bInheritMotion;		//!< MOVING take-over: our solver starts with the velocities of his animation
	bool m_bFsGoalFromMotion;	//!< AMP goal = his own velocity at the take-over (keeps doing what he was doing)
	vector m_vCharVel;			//!< the character's own velocity when taken over (world, m/s) - every take-over
	int m_iWeapon;				//!< what he holds at the take-over: 0 nothing, 1 pistol, 2 rifle (any long gun); 0 once dropped
	float m_fWeaponKg;			//!< its weight (the game's inventory weight), on our hands
	float m_fStance;			//!< his stance at the take-over: 1 crouched, 0 standing (the net keeps it)
	// RELEASE: world, hits, how he goes down, the budget
	bool m_bFate;				//!< a game take-over: fade to fetal / limp (ARAG_FsFate); tests leave it off
	bool m_bTakeDead;			//!< taken over dead (else incapacitated)
	bool m_bTrainedState;		//!< standing / walking / crouched on his feet at the take-over: the net may run
	protected ref ARAG_FsWorld m_FsWorld;
	protected ref ARAG_FsFate m_Fate;
	protected bool m_bAsleep;
	protected float m_fStillT;
	protected float m_fWakeCheck;
	ref ARAG_FsPoseDriver m_FsPose;
	protected ref ARAG_FsPoseDriver m_Blend;	//!< BlendPose: the pose, its weight and timing
	protected float m_fBlendW;
	protected float m_fBlendDur;
	protected float m_fBlendAge = 1e9;
	static const float BLEND_FADE = 0.25;
	bool m_bFalling;			//!< the FALL net drives him (the walk / crouch net lost him)
	bool m_bNoFallNet;			//!< this one never switches to the fall net (release test: the comparison case)
	protected int m_iFallFrames;	//!< POSES on our solver (POSETEST): drive the joints instead of the net
	bool m_bKnock;				//!< a KNOCKDOWN (alive, the game ragdolled him): the net at full strength, then back to the game
	protected float m_fKnockT;
	protected float m_fUpT;
	protected int m_iInheritWait;	//!< frames still animated (bone velocities sampled) before the freeze
	protected float m_fPendingT;
	// bone velocities of the character while the game still moves him (handed to our bodies at take-over)
	protected static ref array<string> s_aVelBones = {"Hips", "Spine1", "Spine3", "Spine5", "Neck1", "Head",
		"LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftLeg", "LeftKnee", "LeftFoot", "LeftToe",
		"RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightLeg", "RightKnee", "RightFoot", "RightToe"};
	protected ref array<vector> m_aBonePrev = {};
	protected ref array<vector> m_aBoneVel = {};
	protected bool m_bBonePrevValid;
	static const float MAX_HANDOVER_SPEED = 15;	//!< m/s cap on inherited body speeds
	protected static ref array<IEntity> s_aChars = {};
	protected static ref array<ARAG_RagdollEntity> s_aRags = {};
	protected IEntity m_DroppedWeapon;		//!< weapon he held; force-detached if the game's drop didn't happen
	protected float m_fWeaponCheck = -1;	//!< s until the drop is checked
	protected vector m_vSkinWant0;		//!< intended model axes of the check bone (LeftForeArm) last frame
	protected vector m_vSkinWant1;
	protected bool m_bSkinWantValid;
	protected float m_fPhysDt = 1.0 / 60.0;	//!< physics time slice (from PhysicsWorld at build)

	//------------------------------------------------------------------------------------------------
	void ARAG_RagdollEntity(IEntitySource src, IEntity parent)
	{
		SetEventMask(EntityEvent.FRAME | EntityEvent.SIMULATE);
	}

	void ~ARAG_RagdollEntity()
	{
		ARAG_NetBudget.Unregister(this);
		DestroyBodies();
		foreach (IEntity sk : m_aSkins)
		{
			if (sk && sk != m_SkinSoldier)
				SCR_EntityHelper.DeleteEntityAndChildren(sk);
		}
	}

	//------------------------------------------------------------------------------------------------
	// Taking over game characters
	//------------------------------------------------------------------------------------------------
	//! Replaces a character's ragdoll with ours (settings from ARAG_RagdollSettings). The character stays as
	//! the skin (uniform, gear). waitForGame: let the game's own ragdoll start first (unconscious / dead),
	//! dead: also wait for the game to drop the weapon. Returns null if he is already ours.
	static ARAG_RagdollEntity ReplaceCharacter(IEntity character, bool waitForGame, bool dead, bool moving = false)
	{
		if (!character || FindFor(character))
			return null;
		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		character.GetWorldTransform(params.Transform);
		ARAG_RagdollEntity rag = ARAG_RagdollEntity.Cast(GetGame().SpawnEntity(ARAG_RagdollEntity, character.GetWorld(), params));
		if (!rag)
			return null;
		ARAG_RagdollSettings.ApplyTo(rag);
		// what he HOLDS (kept in his hand when he is taken over alive; the dead drop it)
		float wkg0;
		rag.m_iWeapon = WeaponInfo(character, wkg0);
		rag.m_fWeaponKg = wkg0;
		if (dead)
		{
			rag.m_iWeapon = 0;
			rag.m_fWeaponKg = 0;
		}
		// his STANCE now (crouched stays crouched)
		SCR_ChimeraCharacter sch = SCR_ChimeraCharacter.Cast(character);
		if (sch && sch.GetCharacterController() && sch.GetCharacterController().GetStance() == ECharacterStance.CROUCH)
			rag.m_fStance = 1;
		// his velocity NOW (the game's movement): our solver starts with it, the AMP goal follows it
		Physics cphy = character.GetPhysics();
		if (cphy)
			rag.m_vCharVel = cphy.GetVelocity();
		rag.m_bTakeDead = dead;
		rag.m_bTrainedState = TrainedState(character, rag.m_vCharVel);
		rag.m_Pending = character;
		rag.m_bPendingWait = waitForGame;
		rag.m_bPendingDead = dead;
		if (!waitForGame)
		{
			// TAKE OVER AT ONCE: freeze his animation right now, before the game's own ragdoll can start - its
			// state only changes in the animation update, so it never does (if it already runs, stage 0 switches
			// it off first). Our ragdoll is built next frame on the pose he has at this moment.
			CharacterAnimationComponent ca = CharacterAnimationComponent.Cast(character.FindComponent(CharacterAnimationComponent));
			CharacterEntity cce = CharacterEntity.Cast(character);
			bool gameRagdoll = (ca && ca.IsRagdollActive()) || (cce && cce.GetCharacterPhysicsComponent() && cce.GetCharacterPhysicsComponent().IsRagdollEnabled());
			if (!gameRagdoll && ca && moving)
			{
				// MOVING (e.g. walking): a few more animated frames so his bone velocities are sampled, then frozen
				rag.m_bInheritMotion = true;
				rag.m_iInheritWait = 4;
				rag.m_iPendingStage = 0;	// 0: a game ragdoll (death) is asked off first; 1 samples, then freezes
			}
			else if (!gameRagdoll && ca)
			{
				ca.Deactivate(character);
				rag.m_iPendingStage = 2;
			}
		}
		BaseWeaponManagerComponent wm = BaseWeaponManagerComponent.Cast(character.FindComponent(BaseWeaponManagerComponent));
		if (wm && wm.GetCurrentSlot())
			rag.m_PendingWeapon = wm.GetCurrentSlot().GetWeaponEntity();
		s_aChars.Insert(character);
		s_aRags.Insert(rag);
		ARAG_Log.L(string.Format("[ActiveRagdoll] replacing %1 (%2; our solver %3, trained state %4)", character, PendingLabel(waitForGame, dead), rag.m_bFsAuto, rag.m_bTrainedState), LogLevel.WARNING);
		return rag;
	}

	//! the states the net was trained in: on his feet, standing / walking / crouched, not falling, running,
	//! climbing, rolling, swimming or in water
	static bool TrainedState(IEntity character, vector vel)
	{
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(character);
		if (!ch)
			return false;
		CharacterControllerComponent cc = ch.GetCharacterController();
		if (!cc)
			return false;
		if (cc.GetStance() == ECharacterStance.PRONE || cc.IsFalling() || cc.IsClimbing() || cc.IsSwimming() || cc.IsRoll() || cc.IsSprinting())
			return false;
		vector hv = vel;
		hv[1] = 0;
		if (hv.Length() > 2.6)
			return false;	// running: not trained yet
		if (ChimeraWorldUtils.TryGetWaterSurfaceSimple(character.GetWorld(), character.GetOrigin() + Vector(0, 0.3, 0)))
			return false;
		return true;
	}

	//------------------------------------------------------------------------------------------------
	// RELEASE: hits, fate, budget
	//------------------------------------------------------------------------------------------------
	//! a hit on him (ARAG_Hits): true = applied to our solver now
	bool OnHit(ARAG_Hit h)
	{
		if (!m_Fs || m_bDead)
			return false;
		if (!Rouse())
			return true;	// no room to wake (the manager's cap): he stays asleep, the push is dropped (it would pile up)
		ApplyHit(h);
		return true;
	}

	protected string m_sLastHit = "-";
	protected ref array<ARAG_Hit> m_aDeferredHits = {};

	protected void ApplyHit(ARAG_Hit h)
	{
		// the NET hears of every injury - also the one that CAUSED the take-over (held until our solver ran,
		// its impulse maybe spent): its hit inputs start the reaction, aged from when it really happened
		if (m_FsAmp && h.m_iKind != ARAG_Hits.KIND_OTHER)
		{
			int hl = m_Fs.NearestLink(h.m_vPos);
			string hn = m_Fs.m_aL[hl].m_sName;
			bool hup = h.m_iZone == ECharacterHitZoneGroup.UPPERTORSO || hn == "chest" || hn == "spineHigh";
			m_FsAmp.OnHit(m_Fs, hl, h.m_vPos, hup, Math.Max(ARAG_Hits.Now() - h.m_fTime, 0));
		}
		if (h.m_vJ.LengthSq() == 0)
			return;
		m_sLastHit = string.Format("%1 %2 N s at %3", ARAG_Hits.KindName(h.m_iKind), h.m_vJ.Length(), h.m_vPos);
		int li = m_Fs.NearestLink(h.m_vPos);
		if (h.m_iKind == ARAG_Hits.KIND_BLAST)
		{
			// a blast pushes the whole body (70 %, by mass) and spins it a little about where it struck (30 %)
			float mt = m_Fs.TotalMass();
			for (int i = 0; i < m_Fs.m_aL.Count(); i++)
				m_Fs.AddImpulse(i, m_Fs.ComWorld(i), h.m_vJ * (0.7 * m_Fs.m_aL[i].m_fMass / mt));
			m_Fs.AddImpulse(li, h.m_vPos, h.m_vJ * 0.3);
		}
		else
			m_Fs.AddImpulse(li, h.m_vPos, h.m_vJ);
		h.m_vJ = vector.Zero;
	}

	//! incapacitated or killed while ours: a knockdown becomes a fade; an incapacitated one dies by the last hit
	void OnLifeLost(bool dead)
	{
		if (m_bKnock)
		{
			m_bKnock = false;
			m_bFate = ARAG_RagdollSettings.s_bFate;
			m_bTakeDead = dead;
			if (m_bFate && m_FsAmp)
				ApplyFate(false);
			Rouse();
			return;
		}
		if (dead)
			OnDied();
	}

	//! he died while ours (incapacitated first)
	void OnDied()
	{
		m_bTakeDead = true;
		if (m_Fate && m_FsAmp)
		{
			ApplyFate(false);
			Rouse();
		}
	}

	string m_sForceFate = "";		//!< FATE DESIGN play: this fate, whatever the rules say
	protected bool m_bFateNet;		//!< a net is possible for this fate (trained state, budget)
	protected bool m_bKeepPose;		//!< the fate was re-decided (died, knockdown ended): a "random" first pose keeps his

	//! the FATE TABLE decides: inputs (state, cause, zone, trained) -> a fate (a timeline of phases).
	//! fresh = at the take-over (the net budget is asked); else he is ours already (died, knockdown ended)
	protected void ApplyFate(bool fresh)
	{
		ARAG_FateTable tab = ARAG_FateTable.Get();
		ARAG_Hit cause = ARAG_Hits.LastHit(m_SkinSoldier, 0.5);
		string state = "incap";
		if (m_bTakeDead)
			state = "killed";
		string cs = "other";
		string zs = "none";
		if (cause)
		{
			cs = ARAG_FateTable.CauseOf(cause.m_iKind);
			zs = ARAG_FateTable.ZoneOf(cause.m_iZone);
		}
		bool netOk = m_FsAmp && m_bFsBalance && m_bTrainedState;
		if (fresh)
			netOk = netOk && ARAG_NetBudget.TryNet(this);
		else
			netOk = m_FsAmp && !m_FsAmp.m_bNetOff && !m_FsAmp.m_bLimp;
		string tr = "no";
		if (netOk)
			tr = "yes";
		ARAG_FateRule rule;
		ARAG_FateDef def;
		if (m_sForceFate.Length() > 0)
			def = tab.Find(m_sForceFate);
		if (!def)
			def = tab.Pick(state, cs, zs, tr, rule);
		if (def && def.First() == "net" && !netOk)
			def = tab.Pick(state, cs, zs, "no", rule);	// the net was wanted but isn't possible
		if (!def)
		{
			def = new ARAG_FateDef();
			def.m_sName = "limp (no rule matched)";
			def.AddPhase("limp", "", 0, 0, 0);
		}
		if (!m_Fate)
			m_Fate = new ARAG_FsFate();
		float str0 = 1;
		if (!fresh)
			str0 = m_Fate.m_fStrength;
		m_bFateNet = netOk;
		m_bKeepPose = !fresh;
		m_Fate.SetupDef(def, str0);
		string from = "forced";
		if (rule)
			from = rule.Inputs();
		m_Fate.m_sWhy = def.Summary() + "  <-  " + from;
		ARAG_FatePhase first = m_Fate.Entered();
		if (first)
			EnterPhase(first);
		m_Fate.ApplyTo(m_FsAmp);
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] FATE %2 (inputs: %3, %4, %5, trained %6; %7)", m_sTag, m_Fate.m_sWhy, state, cs, zs, tr, ARAG_NetBudget.Summary()), LogLevel.WARNING);
	}

	//! a fate PHASE begins: its driver and what moves him (a net phase without a net keeps the pose / goes limp)
	protected void EnterPhase(ARAG_FatePhase ph)
	{
		if (!m_FsAmp)
			return;
		string drv = ph.m_sDriver;
		if (drv == "net" && (!m_bFateNet || m_FsAmp.m_bLimp))
		{
			drv = "limp";
			if (m_FsPose)
				drv = "keep";
		}
		if (drv == "net")
		{
			m_FsPose = null;
			m_FsAmp.m_bNetOff = false;
			ph.m_bNetOff = false;
			if (ph.m_sBlend.Length() > 0)
				BlendPose(ph.m_sBlend, ph.m_fBlendW, ph.m_fDur);
		}
		else if (drv == "pose")
		{
			bool keep = m_FsPose && (ph.m_sMotion == "keep" || (m_bKeepPose && ph.m_sMotion == "random"));
			if (!keep)
			{
				string mo = ph.m_sMotion;
				if (mo == "keep")
					mo = "random";
				m_FsPose = ARAG_PoseLib.MakeDriver(mo);
			}
			m_FsAmp.m_bNetOff = true;
		}
		else if (drv == "limp")
		{
			m_FsPose = null;
			m_FsAmp.m_bNetOff = true;
		}
		else
			m_FsAmp.m_bNetOff = true;	// keep: the pose that runs
		m_bKeepPose = false;
		string poses = "";
		if (m_FsPose)
			poses = " - " + m_FsPose.Sequence();
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] fate %2%3", m_sTag, m_Fate.PhaseLine(), poses), LogLevel.NORMAL);
	}

	//! a living character the game ragdolled: our net tries to keep him up (goal: stand), then hands him back
	void SetKnockdown()
	{
		m_bKnock = true;
		m_bFate = false;
		m_bFsBalance = true;
		m_bFsGoalFromMotion = false;
		m_vFsGoal = vector.Zero;
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] KNOCKDOWN (alive, ragdolled by the game): our net, goal stand", m_sTag), LogLevel.WARNING);
	}

	//! knockdown: back to the game once he is up and settled, or down and still, or after a while
	protected void UpdateKnock(float dt)
	{
		m_fKnockT += dt;
		vector pc = m_Fs.ComLocal(0);
		float hgt = pc[1] - m_Fs.SupportY(pc);
		float spd = m_Fs.MaxLinkSpeed();
		if (hgt > 0.7 && spd < 0.8)
			m_fUpT += dt;
		else
			m_fUpT = 0;
		IEntity ch = m_SkinSoldier;
		if (m_fUpT > ARAG_KnockWatch.STAND_HOLD)
		{
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] knockdown over: he is UP (%2 s) - back to the game", m_sTag, m_fKnockT), LogLevel.WARNING);
			Release();
			return;
		}
		bool down = hgt < 0.45 && m_fStillT > ARAG_KnockWatch.DOWN_HOLD;
		if (down || m_fKnockT > ARAG_KnockWatch.MAX_TIME)
		{
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] knockdown over: he is DOWN (%2 s) - the game's ragdoll gets him up", m_sTag, m_fKnockT), LogLevel.WARNING);
			Release();
			SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(ch);
			if (sc && sc.GetCharacterController())
			{
				ARAG_KnockWatch.Ignore(ch, ARAG_KnockWatch.IGNORE_AFTER);
				sc.GetCharacterController().Ragdoll();
				sc.GetCharacterController().RefreshRagdoll(0);	// no fall of its own: straight to the lying pose, then up
			}
		}
	}

	//! BLEND a pose WEAKLY over the net (hands to face, a moment of attention...): weight 0..1 of the way to the
	//! pose's targets, eased in and out over BLEND_FADE s, held for dur s. The net keeps balancing him.
	void BlendPose(string pose, float weight, float dur)
	{
		m_Blend = new ARAG_FsPoseDriver();
		m_Blend.Add(ARAG_FsPose.ByName(pose));
		m_fBlendW = weight;
		m_fBlendDur = dur;
		m_fBlendAge = 0;
	}

	protected void UpdateBlend(float dt)
	{
		if (!m_Blend || !m_FsAmp)
			return;
		m_fBlendAge += dt;
		float k = 1;
		if (m_fBlendAge < BLEND_FADE)
			k = m_fBlendAge / BLEND_FADE;
		else if (m_fBlendAge > m_fBlendDur - BLEND_FADE)
			k = Math.Max((m_fBlendDur - m_fBlendAge) / BLEND_FADE, 0);
		m_FsAmp.m_Overlay = m_Blend;
		m_FsAmp.m_fOverlayW = m_fBlendW * k;
		if (m_fBlendAge >= m_fBlendDur)
		{
			m_FsAmp.m_Overlay = null;
			m_FsAmp.m_fOverlayW = 0;
			m_Blend = null;
		}
	}

	//! FALL HANDLER: the walk / crouch net has lost him (tilted past 40 deg, pelvis low, or dropping fast) for
	//! two frames -> the FALL net (trained to land softly) takes over from this state, same fate / strength
	static const float FALL_TILT_DEG = 40;
	static const float FALL_H_STAND = 0.65;
	static const float FALL_H_CROUCH = 0.33;
	protected void CheckFall()
	{
		if (m_bFalling || m_bNoFallNet || !m_FsAmp || m_FsPose || m_FsAmp.m_bNetOff || m_FsAmp.m_bLimp || !ARAG_RagdollSettings.s_bFallNet)
			return;
		if (m_fFsT < 0.1)
			return;		// the solver's first steps (its frames are set by a step)
		ARAG_FsLink root = m_Fs.m_aL[0];
		vector pc = m_Fs.ComLocal(0);
		float hgt = pc[1] - m_Fs.SupportY(pc);
		vector r1 = root.m_R[1];
		float upY = r1[1];
		vector v = ARAG_FsRagdoll.MV(root.m_R, root.m_vQdL);
		float hLim = FALL_H_STAND;
		if (m_FsAmp.m_fStance > 0.5)
			hLim = FALL_H_CROUCH;
		bool lost = upY < Math.Cos(FALL_TILT_DEG * Math.DEG2RAD) || hgt < hLim || (v[1] < -1.0 && hgt < hLim + 0.2);
		if (!lost)
		{
			m_iFallFrames = 0;
			return;
		}
		m_iFallFrames++;
		if (m_iFallFrames < 2)
			return;
		string path = ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.s_sFallPolicy);
		if (!FileIO.FileExists(path))
			return;
		ARAG_FsAmpPolicy fall = new ARAG_FsAmpPolicy();
		if (!fall.Load(path, m_Fs))
			return;
		// the same fate and state: strength / share carry over; the goal: none (land softly)
		fall.m_fStrength = m_FsAmp.m_fStrength;
		fall.m_fNetW = m_FsAmp.m_fNetW;
		fall.m_iWeapon = m_FsAmp.m_iWeapon;
		fall.m_fWeaponKg = m_FsAmp.m_fWeaponKg;
		fall.m_fStance = m_FsAmp.m_fStance;
		fall.m_vGoalW = vector.Zero;
		m_FsAmp = fall;
		m_bFalling = true;
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] lost his balance (tilt %2 deg, pelvis %3 m): the FALL net takes over", m_sTag,
			Math.Round(Math.Acos(Math.Clamp(upY, -1, 1)) * Math.RAD2DEG), Math.Round(hgt * 100) * 0.01), LogLevel.WARNING);
	}

	//! something really holds him up (ground + objects carry at least half his weight) - never asleep in mid air
	bool Supported()
	{
		if (!m_Fs)
			return false;
		return m_Fs.m_vForce[1] > 0.5 * m_Fs.TotalMass() * ARAG_FsRagdoll.G;
	}

	//! one HUD line: who drives him, strength, height, speed, contacts, sleep / failure, fate
	string StateLine()
	{
		if (!m_Fs)
			return "taking over";
		string mode = "limp";
		float str = 0;
		if (m_FsPose)
		{
			mode = "pose " + m_FsPose.Name();
			str = m_FsPose.m_fStrength;
		}
		else if (m_FsAmp && !m_FsAmp.m_bLimp && !m_FsAmp.m_bNetOff)
		{
			mode = "net";
			if (m_bFalling)
				mode = "FALL net";
			str = m_FsAmp.m_fStrength;
		}
		if (m_bKnock)
			mode = "knockdown, " + mode;
		vector pc = m_Fs.ComLocal(0);
		float h = pc[1] - m_Fs.SupportY(pc);
		int touch = 0;
		if (m_FsWorld)
			touch = m_FsWorld.m_iTouching;
		string flags = "";
		if (m_bAsleep)
			flags += " ASLEEP";
		if (m_bFsFailed)
			flags += " FAILED";
		if (m_Fs.m_iClamped > 0)
			flags += string.Format(" clamps %1", m_Fs.m_iClamped);
		string why = "";
		if (m_Fate)
			why = " | " + m_Fate.PhaseLine();
		return string.Format("%1 str %2 | h %3 m | v %4 m/s | touching %5%6%7", mode, Math.Round(str * 100), Math.Round(h * 100) * 0.01,
			Math.Round(m_Fs.MaxLinkSpeed() * 10) * 0.1, touch, flags, why);
	}

	bool IsGone()
	{
		return m_bDead;
	}

	bool RunsNet()
	{
		return m_FsAmp && !m_bAsleep && !m_FsAmp.m_bNetOff && !m_FsAmp.m_bLimp && m_FsAmp.m_fNetW > 0.001;
	}

	bool IsAsleep()
	{
		return m_bAsleep || !m_Fs;
	}

	float StillFor()
	{
		return m_fStillT;
	}

	void HurryFate()
	{
		if (m_Fate)
			m_Fate.Hurry();
	}

	void Doze()
	{
		if (m_bAsleep || !m_Fs)
			return;
		m_bAsleep = true;
		if (m_bProxies)
			SetProxies(false);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] asleep (%2)", m_sTag, ARAG_NetBudget.Summary()), LogLevel.NORMAL);
	}

	//! our solver is in the world and steps (asleep: still in the world, frozen)
	protected bool SolverIn()
	{
		return m_Fs && !m_bFsFailed && !m_bHandOver && !m_bDead && m_bBuilt;
	}

	//! RAGDOLL vs RAGDOLL, called before each of OUR solver steps (so only while we are awake): solver spheres
	//! against solver spheres. Each pair once per step: two awake ones -> the one earlier in the list; awake vs
	//! asleep -> the awake one (the sleeper takes no steps). Asleep = a wall, unless the push on it is a real
	//! one (then it wakes and is pushed too)
	protected void CollideOthers()
	{
		if (!SolverIn())
			return;
		int me = s_aRags.Find(this);
		if (me < 0)
			return;
		for (int i = 0; i < s_aRags.Count(); i++)
		{
			if (i == me)
				continue;
			ARAG_RagdollEntity o = s_aRags[i];
			if (!o || !o.SolverIn())
				continue;
			if (i < me && !o.m_bAsleep)
				continue;	// the earlier awake one did this pair
			bool meMoves = !m_bAsleep;
			bool oMoves = !o.m_bAsleep;
			if (!meMoves && !oMoves)
				continue;
			float J = ARAG_FsRagdoll.CollidePair(m_Fs, o.m_Fs, meMoves, oMoves, ARAG_RagdollSettings.s_fRagRagBeta, ARAG_RagdollSettings.s_fRagRagVmax);
			// a real push on a sleeper (over ~2 kg m/s): it wakes; it is pushed from the next frame
			if (J > 2.0)
			{
				if (!meMoves)
					Rouse();
				if (!oMoves)
					o.Rouse();
			}
		}
	}

	bool m_bManaged;			//!< a game take-over (the manager's): counts toward ARAG_NetBudget.s_iMaxOurs
	float m_fPriority = 1000000;		//!< the manager's priority (lower = more important)
	string m_sPriority = "-";
	float m_fAdoptT;			//!< when the manager took him (world time, s)

	//! s since the manager took him
	float Age()
	{
		return ARAG_Hits.Now() - m_fAdoptT;
	}
	protected float m_fRoomLogT = -10;

	//! BUMPED by the manager: limp (no net, no fate, no pose) - stays ours, off the cap (ARAG_NetBudget.s_iMaxLimp)
	bool m_bBumped;

	bool CanBump()
	{
		return !m_bBumped && !m_bHandOver && m_Fs && !m_bFsFailed;
	}

	//! limp from now on (the game's ragdoll can't take our pose over - the manager's bump is this instead)
	bool GoLimp(string why)
	{
		if (!CanBump())
			return false;
		m_bBumped = true;
		if (m_Fate)
			m_Fate.ForceLimp();
		m_FsPose = null;
		if (m_FsAmp)
		{
			m_FsAmp.m_bNetOff = true;
			m_FsAmp.m_fStrength = 0;
		}
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] BUMPED, limp: %2", m_sTag, why), LogLevel.WARNING);
		return true;
	}

	//! can go to vanilla now (ToVanilla): our solver runs on his soldier
	bool CanVanilla()
	{
		return !m_bHandOver && m_SkinSoldier && m_Fs && !m_bFsFailed;
	}

	//! awake or taking over (counts toward the cap)
	bool Runs()
	{
		return !m_bAsleep && !m_bHandOver && !m_bDead;
	}

	//! wake (true = awake). A managed one wakes only if there is room among the running ones
	bool Rouse()
	{
		if (!m_bAsleep)
			return true;
		if (m_bManaged)
		{
			string why;
			bool room;
			if (m_bBumped)
				room = ARAG_NetBudget.LimpRoom(this, why);
			else
				room = ARAG_NetBudget.MakeRoom(m_fPriority, this, why);
			if (!room)
			{
				if (ARAG_Hits.Now() - m_fRoomLogT > 2)
				{
					m_fRoomLogT = ARAG_Hits.Now();
					ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] stays asleep: %2 (he is %3)", m_sTag, why, m_sPriority), LogLevel.NORMAL);
				}
				return false;
			}
		}
		m_bAsleep = false;
		m_fStillT = 0;
		if (m_FsWorld && !m_bFsFailed)
			SetProxies(true);
		return true;
	}

	protected static string PendingLabel(bool waitForGame, bool dead)
	{
		if (dead)
			return "dead";
		if (waitForGame)
			return "unconscious";
		return "alive: incapacitated, knocked down or a test";
	}

	//! Our ragdoll driving this character, if any
	static ARAG_RagdollEntity FindFor(IEntity character)
	{
		for (int i = s_aChars.Count() - 1; i >= 0; i--)
		{
			if (!s_aChars[i] || !s_aRags[i])
			{
				s_aChars.Remove(i);
				s_aRags.Remove(i);
				continue;
			}
			if (s_aChars[i] == character)
				return s_aRags[i];
		}
		return null;
	}

	//! The character woke up: give him back to the game and remove our ragdoll
	static void ReleaseCharacter(IEntity character)
	{
		ARAG_RagdollEntity rag = FindFor(character);
		if (rag)
			rag.Release();
	}

	//! INCAPACITATED and lying still: back to the game while he is still unconscious (ARAG_RagdollSettings
	//! .s_bHandBackDown). The probe showed the game's down -> wake-up is only DEFERRED while ours has him: it waits
	//! for his animation and starts its own ragdoll the moment it is back. Handed back lying, that ragdoll is cut
	//! at once (RefreshRagdoll(0) before it starts) and blends into the lying pose; the wake is then the game's
	protected float m_fHandBackLogT;
	protected bool CheckHandBackDown()
	{
		string no = HandBackBlock();
		if (!no.IsEmpty())
		{
			// lying still but kept: say why (once a second)
			if (m_fStillT > 1.0 && m_fFsT - m_fHandBackLogT > 1.0)
			{
				m_fHandBackLogT = m_fFsT;
				ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] still %2 s, NOT handed back lying: %3", m_sTag, Math.Round(m_fStillT * 10) * 0.1, no), LogLevel.WARNING);
			}
			return false;
		}
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] incapacitated and still %2 s: handed back LYING, still unconscious (the game plays down -> wake-up)", m_sTag, Math.Round(m_fStillT * 10) * 0.1), LogLevel.WARNING);
		Release(true);
		return true;
	}

	//! empty = hand back lying now; else what stops it
	protected string HandBackBlock()
	{
		if (!ARAG_RagdollSettings.s_bHandBackDown)
			return "switched off (director)";
		if (m_bTakeDead)
			return "dead";
		if (m_bKnock)
			return "a knockdown";
		if (!m_SkinSoldier)
			return "no soldier";
		if (m_bFsFailed)
			return "solver failed";
		if (!m_bAsleep && m_fStillT < ARAG_RagdollSettings.s_fHandBackStill)
			return "not still long enough";
		if (m_FsWorld && m_FsWorld.m_bWater)
			return "in water";
		if (!Supported())
			return string.Format("not supported (ground force %1 N)", Math.Round(m_Fs.m_vForce[1]));
		SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(m_SkinSoldier);
		if (!sc || !sc.GetCharacterController())
			return "no controller";
		if (sc.GetCharacterController().GetLifeState() != ECharacterLifeState.INCAPACITATED)
			return "life state " + typename.EnumToString(ECharacterLifeState, sc.GetCharacterController().GetLifeState());
		return "";
	}

	//! TO VANILLA NOW, mid-fall or lying, dead or alive (the manager bumping him for a more important one): the
	//! game's ragdoll starts from our pose, as the lying hand-back does, but its fall is NOT cut. False = can't
	bool ToVanilla(string why)
	{
		if (m_bHandOver || !m_SkinSoldier || !m_Fs || m_bFsFailed)
			return false;
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] TO VANILLA mid-fall: %2 (%3)", m_sTag, why, StateLine()), LogLevel.WARNING);
		Release(false, true);
		return true;
	}

	//! MID-FALL: each link's momentum as a ragdoll damage effector (his local space: after Upright)
	protected void HandEffectors(IEntity ch)
	{
		CharacterAnimationComponent ca = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
		if (!ca || !m_Fs || m_bFsFailed)
			return;
		int n = 0;
		float total = 0;
		for (int i = 0; i < m_Fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = m_Fs.m_aL[i];
			vector v = ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_vCom));
			float sp = v.Length();
			if (sp < 0.05 || !ARAG_FsWorld.Sane(v, 100))
				continue;
			float f = l.m_fMass * sp * ARAG_RagdollSettings.s_fHandEffGain;
			vector posLS = ch.CoordToLocal(m_Fs.ComWorld(i));
			vector dirLS = ch.VectorToLocal(v / sp);
			ca.AddRagdollEffectorDamage(posLS, dirLS, f, ARAG_RagdollSettings.s_fHandEffRadius, ARAG_RagdollSettings.s_fHandEffLife);
			n++;
			total += f;
		}
		vector cv = m_Fs.ComVelocity();
		vector eup = ch.VectorToParent(vector.Up);
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] mid-fall hand-over: %2 effectors, total force %3 (gain %4); our velocity %5 m/s %6, his entity tilted? up y %7",
			m_sTag, n, Math.Round(total * 10) * 0.1, ARAG_RagdollSettings.s_fHandEffGain, Math.Round(cv.Length() * 100) * 0.01, Vec(cv), Math.Round(eup[1] * 100) * 0.01), LogLevel.WARNING);
	}

	// WATCH: the game's ragdoll against ours after a mid-fall hand-over (its pose / speed: did it take ours?)
	protected float m_fWatchT = -1;
	protected int m_iWatchStep;
	protected vector m_vWatchC;
	protected float m_fWatchCT;

	//! his animated bones against our links (frozen at the hand-over): mean cm off; c = the bones' centre, n = count
	protected float BoneOff(IEntity ch, out vector c, out int n)
	{
		c = vector.Zero;
		n = 0;
		Animation anim = ch.GetAnimation();
		if (!anim || !m_Fs)
			return -1;
		float offSum = 0;
		vector bm[4];
		foreach (string bn : m_aSkinBones)
		{
			int bid = anim.GetBoneIndex(bn);
			if (bid == -1 || !anim.GetBoneMatrix(bid, bm))
				continue;
			vector bw = ch.CoordToParent(bm[3]);
			c = c + bw;
			n++;
			float best = 1e9;
			for (int i = 0; i < m_Fs.m_aL.Count(); i++)
				best = Math.Min(best, vector.Distance(bw, m_Fs.ComWorld(i)));
			offSum += best;
		}
		if (n == 0)
			return -1;
		c = c / n;
		return offSum / n * 100;
	}

	protected static string Vec(vector v)
	{
		return string.Format("(x %1, y %2, z %3)", Math.Round(v[0] * 100) * 0.01, Math.Round(v[1] * 100) * 0.01, Math.Round(v[2] * 100) * 0.01);
	}

	//! (his ANIMATED bones, which the game's ragdoll drives - CharacterAnimationComponent.GetRagdollBone crashed the
	//! engine: a null read on its first call, just after the ragdoll started)
	protected void WatchGameRagdoll(IEntity ch)
	{
		Animation anim = ch.GetAnimation();
		if (!anim)
			return;
		array<float> marks = {0, 0.05, 0.1, 0.25, 0.5};
		if (m_iWatchStep >= marks.Count() || m_fWatchT < marks[m_iWatchStep])
			return;
		m_iWatchStep++;
		// his game ragdoll bones
		vector c;
		int n;
		float off = BoneOff(ch, c, n);
		if (n == 0)
		{
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] GAME RAGDOLL t %2 s: no bones readable", m_sTag, Math.Round(m_fWatchT * 100) * 0.01), LogLevel.WARNING);
			return;
		}
		// ours, as handed over
		vector oc = vector.Zero;
		float om = 0;
		for (int k = 0; k < m_Fs.m_aL.Count(); k++)
		{
			oc = oc + m_Fs.ComWorld(k) * m_Fs.m_aL[k].m_fMass;
			om += m_Fs.m_aL[k].m_fMass;
		}
		oc = oc / Math.Max(om, 0.001);
		vector ov = m_Fs.ComVelocity();
		string spd = "-";
		if (m_iWatchStep > 1 && m_fWatchT - m_fWatchCT > 0.001)
		{
			vector gv = (c - m_vWatchC) / (m_fWatchT - m_fWatchCT);
			spd = string.Format("%1 m/s %2", Math.Round(gv.Length() * 100) * 0.01, Vec(gv));
		}
		m_vWatchC = c;
		m_fWatchCT = m_fWatchT;
		ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] GAME RAGDOLL t %2 s: %3 bones, centre %4 m from ours, bones %5 cm from our links (mean), height %6 vs ours %7 | its speed %8 | ours at hand-over %9",
			m_sTag, Math.Round(m_fWatchT * 100) * 0.01, n, Math.Round(vector.Distance(c, oc) * 100) * 0.01, Math.Round(off),
			Math.Round(c[1] * 100) * 0.01, Math.Round(oc[1] * 100) * 0.01, spd, string.Format("%1 m/s %2", Math.Round(ov.Length() * 100) * 0.01, Vec(ov))), LogLevel.WARNING);
	}

	protected bool m_bHandFalling;		//!< the hand-over is mid-fall (ToVanilla): the game's ragdoll is kicked if it waits
	protected bool m_bHandKicked;

	//! the game's ragdoll on him, now (it may be pending: dead / unconscious start it when his animation is back)
	protected static void KickGameRagdoll(IEntity ch)
	{
		SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(ch);
		if (!sc || !sc.GetCharacterController())
			return;
		CharacterAnimationComponent ca = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
		if (ca && ca.IsRagdollActive())
			return;
		sc.GetCharacterController().Ragdoll();
	}

	protected void Release(bool lying = false, bool falling = false)
	{
		if (m_bHandOver)
			return;		// already handed back lying: the hand-over finishes by itself
		bool hold = lying || falling;	// our pose stays on his bones until the game's ragdoll has it
		vector comVel = vector.Zero;
		if (falling && m_Fs && !m_bFsFailed)
			comVel = m_Fs.ComVelocity();
		// our solver stops here (the bodies go with DeleteLater); the game's animation and controller take him back
		m_FsAmp = null;
		m_Fate = null;
		m_FsWorld = null;
		IEntity ch = m_SkinSoldier;
		if (!ch)
			ch = m_Pending;
		m_Pending = null;
		if (ch)
		{
			// overrides back to identity (convention 0: final = base * delta)
			// LYING: kept until the game's ragdoll has started from them (HandOverFrame)
			if (!hold)
				ClearOverrides(ch);
			// UPRIGHT again: while ours, his entity followed our pelvis (tilted, lying). The game's controller
			// moves the entity as it is - left tilted, he glided along 'prone'. Same heading, on the ground
			// (or the floor) under his pelvis
			Upright(ch);
			// LYING: the game's ragdoll is pending (he went unconscious while ours) and starts when his animation
			// does - cut it before it starts, so it blends straight into the lying pose (no fall from standing)
			SCR_ChimeraCharacter lsc = SCR_ChimeraCharacter.Cast(ch);
			if (lying && lsc && lsc.GetCharacterController())
				lsc.GetCharacterController().RefreshRagdoll(0);
			// MID-FALL: our momentum, link by link, as effectors the game's ragdoll gets when it starts
			if (falling)
				HandEffectors(ch);
			GenericComponent ac = GenericComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
			if (ac)
				ac.Activate(ch);
			GenericComponent cc = GenericComponent.Cast(ch.FindComponent(CharacterControllerComponent));
			if (cc)
				cc.Activate(ch);
			ch.SetFlags(EntityFlags.ACTIVE, false);
			Physics sp = ch.GetPhysics();
			m_bDriveSoldierPhysics = false;
			if (sp)
			{
				if (m_iSoldierLayer != -1)
					sp.SetInteractionLayer(m_iSoldierLayer);
				for (int gi = 0; gi < m_aSoldierGeomLayer.Count() && gi < sp.GetNumGeoms(); gi++)
					sp.SetGeomInteractionLayer(gi, m_aSoldierGeomLayer[gi]);
				m_aSoldierGeomLayer.Clear();
				if (!m_bSoldierKinematic)
					sp.EnableGravity(true);
				SimulationState back = m_eSoldierSim;
				if (back == SimulationState.NONE)
					back = SimulationState.COLLISION;
				sp.ChangeSimulationState(back);
				sp.SetActive(ActiveState.ACTIVE);
				// MID-FALL: his body carries our fall's velocity (the game's ragdoll may start from it)
				if (falling && ARAG_FsWorld.Sane(comVel, 100))
					sp.SetVelocity(comVel);
				ARAG_Log.L(string.Format("[ActiveRagdoll] %1: his physics back to %2 (recorded at the take-over: %3), layers %4", ch, typename.EnumToString(SimulationState, back), typename.EnumToString(SimulationState, m_eSoldierSim), sp.GetInteractionLayer()), LogLevel.WARNING);
			}
			RestoreWeaponCollision();
			// the game's ragdoll flag can still be up while he wakes: our knockdown watch must not grab him again
			ARAG_KnockWatch.Ignore(ch, ARAG_KnockWatch.IGNORE_AFTER);
			if (falling)
			{
				// alive (a knockdown): nothing pending - start the game's ragdoll ourselves. Dead / unconscious:
				// pending, it starts with his animation (kicked from HandOverFrame if it does not)
				SCR_ChimeraCharacter fsc = SCR_ChimeraCharacter.Cast(ch);
				if (fsc && fsc.GetCharacterController() && fsc.GetCharacterController().GetLifeState() == ECharacterLifeState.ALIVE)
					KickGameRagdoll(ch);
				ARAG_Log.L(string.Format("[ActiveRagdoll] %1 returned to the game MID-FALL (velocity %2 m/s)", ch, Math.Round(comVel.Length() * 10) * 0.1), LogLevel.WARNING);
			}
			else if (lying)
				ARAG_Log.L(string.Format("[ActiveRagdoll] %1 returned to the game lying, unconscious", ch), LogLevel.WARNING);
			else
				ARAG_Log.L(string.Format("[ActiveRagdoll] %1 woke up: returned to the game", ch), LogLevel.WARNING);
		}
		m_SkinSoldier = null;
		m_bHadSoldier = false;
		if (hold && ch && m_aSkins.Find(ch) >= 0)
		{
			m_bHandFalling = falling;
			m_bHandKicked = false;
			// HAND-OVER: our last pose stays on his bones (re-posed on his new, upright entity) until the game's
			// ragdoll starts from it. Our bodies leave the world now (its ragdoll must not hit them)
			m_bHandOver = true;
			m_HandCh = ch;
			m_fHandT = 0;
			foreach (ARAG_RagBody hb : m_aBodies)
			{
				if (hb.m_Ent && hb.m_Ent.GetPhysics())
					hb.m_Ent.GetPhysics().ChangeSimulationState(SimulationState.NONE);
			}
			UpdateSkin();
			return;
		}
		DeleteLater();
	}

	//! DEBUG (HIT DEBUG): every shape of our bodies, its bounds (cyan), and the layers in use
	void DrawBodyShapes()
	{
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent || !b.m_Ent.GetPhysics())
				continue;
			Physics ph = b.m_Ent.GetPhysics();
			if (ph.GetSimulationState() == SimulationState.NONE)
				continue;
			for (int i = 0; i < ph.GetNumGeoms(); i++)
			{
				vector mn, mx;
				ph.GetGeomWorldBounds(i, mn, mx);
				Shape.Create(ShapeType.BBOX, 0xFF20E0E0, sf, mn, mx);
			}
		}
	}

	int BodyLayers()
	{
		int l = 0;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (b.m_Ent && b.m_Ent.GetPhysics() && b.m_Ent.GetPhysics().GetSimulationState() != SimulationState.NONE)
				l |= b.m_Ent.GetPhysics().GetInteractionLayer();
		}
		return l;
	}

	static ARAG_RagdollEntity s_DrawPanelRag;	//!< the one whose collider panel is shown (the first drawn)

	protected bool m_bHandOver;		//!< handed back lying: our pose held on his bones until the game's ragdoll starts
	protected IEntity m_HandCh;
	protected float m_fHandT;

	//! his bone overrides back to identity (convention 0: final = base * delta); he is no longer our skin
	protected void ClearOverrides(IEntity ch)
	{
		Animation anim = ch.GetAnimation();
		int si = m_aSkins.Find(ch);
		if (!anim || si < 0)
			return;
		int nb = m_aSkinBones.Count();
		vector ident[4];
		Math3D.MatrixIdentity4(ident);
		for (int k = 0; k < nb; k++)
		{
			int id = m_aSkinIds[si * nb + k];
			if (id != -1)
				anim.SetBoneMatrix(ch, id, ident);
		}
		m_aSkins.Remove(si);
	}

	//! HAND-OVER frame: hold our pose until the game's ragdoll is on (it took his bones), then let go
	protected void HandOverFrame(float dt)
	{
		m_fHandT += dt;
		IEntity ch = m_HandCh;
		bool rag = false;
		CharacterAnimationComponent ca;
		if (ch)
		{
			ca = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
			rag = ca && ca.IsRagdollActive();
		}
		if (m_fWatchT >= 0)
		{
			// WATCHING the game's ragdoll (mid-fall hand-over done)
			m_fWatchT += dt;
			if (ch && m_Fs)
				WatchGameRagdoll(ch);
			if (!ch || m_fWatchT > 0.55)
			{
				m_fWatchT = -1;
				m_bHandOver = false;
				m_HandCh = null;
				DeleteLater();
			}
			return;
		}
		if (ch && m_bHandFalling && ARAG_RagdollSettings.s_bHandOverWatch)
		{
			vector hc;
			int hn;
			float hoff = BoneOff(ch, hc, hn);
			vector et[4];
			ch.GetWorldTransform(et);
			vector eu = et[1];
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] HAND-OVER t %2 s: his bones %3 cm from our links (mean; < 10 = our pose is on them), game ragdoll %4, his entity at %5 up y %6",
				m_sTag, Math.Round(m_fHandT * 1000) * 0.001, Math.Round(hoff), rag, et[3], Math.Round(eu[1] * 100) * 0.01), LogLevel.WARNING);
		}
		if (ch && m_bHandFalling && !rag && !m_bHandKicked && m_fHandT > 0.1)
		{
			m_bHandKicked = true;
			KickGameRagdoll(ch);
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] mid-fall hand-over: the game's ragdoll had not started after %2 s - started it", m_sTag, Math.Round(m_fHandT * 100) * 0.01), LogLevel.WARNING);
		}
		if (!ch || rag || m_fHandT > ARAG_RagdollSettings.s_fHandOverMax)
		{
			if (ch)
			{
				ClearOverrides(ch);
				ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] hand-over done after %2 s: %3", m_sTag, Math.Round(m_fHandT * 100) * 0.01,
					BoolStr(rag, "the game's ragdoll started from our pose", "the game's ragdoll never started - our pose let go")), LogLevel.WARNING);
			}
			if (ch && ca && rag && m_bHandFalling && m_Fs && ARAG_RagdollSettings.s_bHandOverWatch)
			{
				m_fWatchT = 0;
				m_iWatchStep = 0;
				WatchGameRagdoll(ch);
				return;
			}
			m_bHandOver = false;
			m_HandCh = null;
			DeleteLater();
			return;
		}
		UpdateSkin();
	}

	protected static string BoolStr(bool b, string yes, string no)
	{
		if (b)
			return yes;
		return no;
	}

	protected void Upright(IEntity ch)
	{
		vector m[4];
		ch.GetWorldTransform(m);
		if (m_bFreeEnt)
		{
			// pinned (hit colliders): his entity stayed on his body - heading / tilt from where it would be
			for (int fr = 0; fr < 4; fr++)
				m[fr] = m_aFreeEnt[fr];
		}
		vector up0 = m[1];
		float upY = up0[1];
		vector pw = m[3];
		if (m_Fs && !m_bFsFailed)
		{
			vector pc = m_Fs.ComWorld(0);
			if (ARAG_FsWorld.Sane(pc, 1e6))
				pw = pc;
		}
		if (!ARAG_FsWorld.Sane(pw, 1e6))
		{
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] hand-back: no sane position (solver failed) - left where he is", m_sTag), LogLevel.ERROR);
			return;
		}
		// heading: his forward, flattened; lying (forward ~vertical): where his head points
		vector fwd = m[2];
		fwd[1] = 0;
		if (fwd.Length() < 0.3)
		{
			fwd = m[1];
			fwd[1] = 0;
		}
		if (fwd.Length() < 1e-3 || !ARAG_FsWorld.Sane(fwd, 10))
			fwd = vector.Forward;
		fwd.Normalize();
		float gy = ch.GetWorld().GetSurfaceY(pw[0], pw[2]);
		if (m_Fs && !m_bFsFailed)
		{
			vector pl = pw - m_Fs.m_vOrigin;
			float sy = m_Fs.SupportY(pl) - m_Fs.m_fMargin + m_Fs.m_vOrigin[1];
			if (sy == sy)
				gy = Math.Max(gy, sy);
		}
		vector nm[4];
		Math3D.DirectionAndUpMatrix(fwd, vector.Up, nm);
		nm[3] = Vector(pw[0], gy, pw[2]);
		ch.SetWorldTransform(nm);
		Physics ph = ch.GetPhysics();
		if (ph)
		{
			ph.SetVelocity(vector.Zero);
			ph.SetAngularVelocity(vector.Zero);
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] handed back upright at %2 (was tilted %3 deg)", m_sTag, nm[3], Math.Acos(Math.Clamp(upY, -1, 1)) * Math.RAD2DEG), LogLevel.WARNING);
	}

	//! While a dropped weapon is near our bodies it keeps the WEAPON layer only (terrain / static still stop it)
	//! and loses the layers our ragdoll collides with (Dynamic, Ragdoll, VehicleSimple). Re-applied every frame,
	//! since the game sets its layer when it drops it. Once it is WEAPON_CLEAR away, the layers come back.
	protected void UpdateWeaponGrace()
	{
		if (!m_PendingWeapon || !m_PendingWeapon.GetPhysics())
		{
			m_bWeaponGrace = false;
			return;
		}
		Physics wp = m_PendingWeapon.GetPhysics();
		int ours = EPhysicsLayerDefs.Dynamic | EPhysicsLayerDefs.Ragdoll | EPhysicsLayerDefs.VehicleSimple;
		int layer = wp.GetInteractionLayer();
		if (layer & ours)
		{
			m_iWeaponRemovedLayers = m_iWeaponRemovedLayers | (layer & ours);
			wp.SetInteractionLayer((layer & ~ours) | EPhysicsLayerDefs.Weapon);
		}
		if (m_SkinSoldier && IsUnder(m_PendingWeapon, m_SkinSoldier))
			return;	// still in his hand
		float dMin = 1e9;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (b.m_Ent)
				dMin = Math.Min(dMin, vector.Distance(b.m_Ent.GetOrigin(), m_PendingWeapon.GetOrigin()));
		}
		if (dMin < WEAPON_CLEAR)
			return;
		wp.SetInteractionLayer(wp.GetInteractionLayer() | m_iWeaponRemovedLayers);
		m_bWeaponGrace = false;
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] dropped weapon clear of the body (%2 m): it collides with us again", m_sTag, dMin), LogLevel.WARNING);
	}

	protected void RestoreWeaponCollision()
	{
		if (!m_bWeaponCollisionOff)
			return;
		m_bWeaponCollisionOff = false;
		if (m_PendingWeapon && m_PendingWeapon.GetPhysics())
			m_PendingWeapon.GetPhysics().ChangeSimulationState(m_eWeaponSim);
	}

	protected void DeleteLater()
	{
		DestroyBodies();
		m_bDead = true;
		GetGame().GetCallqueue().CallLater(SCR_EntityHelper.DeleteEntityAndChildren, 0, false, this);
	}

	protected static bool IsUnder(IEntity e, IEntity root)
	{
		IEntity up = e.GetParent();
		while (up)
		{
			if (up == root)
				return true;
			up = up.GetParent();
		}
		return false;
	}

	//! After a take-over: joints the copied pose puts beyond the engine limits (the solver snaps those
	//! hard) and how close the dropped weapon is to our hands
	protected void LogTakeOver()
	{
		string bad = "";
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			ARAG_RagBody pb = m_aBodies[j.m_iParent];
			ARAG_RagBody cb = m_aBodies[j.m_iChild];
			if (!pb.m_Ent || !cb.m_Ent)
				continue;
			vector pm[4];
			vector cm[4];
			pb.m_Ent.GetWorldTransform(pm);
			cb.m_Ent.GetWorldTransform(cm);
			vector ca = ToFrame(cm[0], pm[0], pm[1], pm[2]);
			vector cy = ToFrame(cm[1], pm[0], pm[1], pm[2]);
			MeasureSwingTwist(j, ca, cy);
			float tw0 = j.m_fRawY * Math.RAD2DEG;
			float ab0 = j.m_fRawZ * Math.RAD2DEG;
			// twist / sideways (not locked) beyond the engine limit: widen to cover it, tightened back later
			for (int ax = 1; ax < 3; ax++)
			{
				if ((ax == 1 && j.m_bLockTwist) || (ax == 2 && j.m_bLockAbd))
					continue;
				float v = tw0;
				if (ax == 2)
					v = ab0;
				vector llo = j.m_vLimLo;
				vector lhi = j.m_vLimHi;
				if (v > lhi[ax] - 1 || v < llo[ax] + 1)
				{
					SetAxisLimit(j, ax, Math.Min(llo[ax], v - 3), Math.Max(lhi[ax], v + 3));
					j.m_bAxisWidened = true;
					bad += string.Format(" %1 axis %2 at %3 deg (beyond its limit: widened, eased back)", j.m_sName, ax, Math.Round(v));
				}
			}
			if ((j.m_bLockTwist && Math.AbsFloat(tw0) > 2) || (j.m_bLockAbd && Math.AbsFloat(ab0) > 2))
			{
				SetLockedAxes(j, Math.AbsFloat(tw0) + 3, Math.AbsFloat(ab0) + 3);
				j.m_bLockWidened = true;
				bad += string.Format(" %1 locked axis off zero (twist %2, sideways %3: opened, eased back)", j.m_sName, Math.Round(tw0), Math.Round(ab0));
			}
			float fl = j.Flex();
			if (fl < j.m_fFlexMin - FLEX_HARD_MARGIN || fl > j.m_fFlexMax + FLEX_HARD_MARGIN)
			{
				// the solver would snap it back hard: widen the engine limit to the copied angle instead; the
				// spring-back eases it into range and the limit tightens again once it is there
				SetFlexLimit(j, Math.Min(j.m_fFlexMin - FLEX_HARD_MARGIN, fl - 3), Math.Max(j.m_fFlexMax + FLEX_HARD_MARGIN, fl + 3));
				j.m_bFlexWidened = true;
				bad += string.Format(" %1 flex %2 (range %3..%4: engine limit widened, eased back)", j.m_sName, Math.Round(fl), j.m_fFlexMin, j.m_fFlexMax);
			}
		}
		if (bad == "")
			bad = " none";
		string weapon = "none";
		if (m_PendingWeapon)
		{
			float dMin = 1e9;
			foreach (ARAG_RagBody b : m_aBodies)
			{
				if (b.m_Ent && (b.m_sName.StartsWith("hand") || b.m_sName.StartsWith("foreArm")))
					dMin = Math.Min(dMin, vector.Distance(b.m_Ent.GetOrigin(), m_PendingWeapon.GetOrigin()));
			}
			Physics wp = m_PendingWeapon.GetPhysics();
			bool dyn = wp && wp.IsDynamic();
			weapon = string.Format("%1 m from the nearest hand/forearm, dynamic %2, still attached %3", dMin, dyn, IsUnder(m_PendingWeapon, m_SkinSoldier));
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] take-over: joints beyond engine limits:%2 | weapon: %3", m_sTag, bad, weapon), LogLevel.WARNING);
	}

	static const int VEL_WIN = 4;		//!< frames the bone velocities are averaged over
	protected ref array<vector> m_aBoneHist = {};	//!< ring of the last VEL_WIN frames' bone positions
	protected ref array<float> m_aBoneHistT = {};
	protected int m_iBoneHistN;
	protected float m_fBoneClock;

	//! Bone velocities (world) while the game still moves the character: averaged over the last VEL_WIN frames
	//! (one frame's difference jumps when the animation does not update every frame)
	protected void SampleBoneVelocities(IEntity ch, float dt)
	{
		Animation a = ch.GetAnimation();
		if (!a || dt <= 0)
			return;
		vector srcMat[4];
		ch.GetWorldTransform(srcMat);
		int n = s_aVelBones.Count();
		if (m_aBonePrev.Count() != n)
		{
			m_aBonePrev.Clear();
			m_aBoneVel.Clear();
			m_aBoneHist.Clear();
			m_aBoneHistT.Clear();
			m_iBoneHistN = 0;
			for (int i = 0; i < n; i++)
			{
				m_aBonePrev.Insert(vector.Zero);
				m_aBoneVel.Insert(vector.Zero);
			}
			for (int h = 0; h < n * VEL_WIN; h++)
				m_aBoneHist.Insert(vector.Zero);
			for (int ht = 0; ht < VEL_WIN; ht++)
				m_aBoneHistT.Insert(0);
		}
		m_fBoneClock += dt;
		int slot = m_iBoneHistN % VEL_WIN;
		int old = slot;		// the oldest kept frame (this slot, before it is overwritten) once the ring is full
		if (m_iBoneHistN < VEL_WIN)
			old = 0;
		float tOld = m_aBoneHistT[old];
		float span = m_fBoneClock - tOld;
		for (int k = 0; k < n; k++)
		{
			vector pos = BoneWorld(a, srcMat, s_aVelBones[k]);
			if (m_iBoneHistN > 0 && span > 1e-4)
				m_aBoneVel[k] = (pos - m_aBoneHist[old * n + k]) / span;
			m_aBoneHist[slot * n + k] = pos;
			m_aBonePrev[k] = pos;
		}
		m_aBoneHistT[slot] = m_fBoneClock;
		m_iBoneHistN++;
		m_bBonePrevValid = true;
	}

	protected vector BoneVel(string bone)
	{
		int k = s_aVelBones.Find(bone);
		if (k < 0 || k >= m_aBoneVel.Count())
			return vector.Zero;
		return m_aBoneVel[k];
	}

	protected vector BonePrev(string bone)
	{
		int k = s_aVelBones.Find(bone);
		if (k < 0 || k >= m_aBonePrev.Count())
			return vector.Zero;
		return m_aBonePrev[k];
	}

	//! Velocities of a body's two ends (same bones as CurrentSegment; derived ends move with their bone)
	protected void SegmentVelocity(string body, out vector va, out vector vb)
	{
		string ba;
		string bb;
		SegmentBones(body, ba, bb);
		va = BoneVel(ba);
		vb = BoneVel(bb);
	}

	//! the two bones a body's segment runs between
	protected void SegmentBones(string body, out string ba, out string bb)
	{
		string side = "Left";
		if (body.EndsWith("R"))
			side = "Right";
		string n = body;
		if (n.EndsWith("L") || n.EndsWith("R"))
			n = n.Substring(0, n.Length() - 1);
		ba = "Hips";
		bb = "Spine1";
		if (m_bSimpleBody && n == "chest") { ba = "Spine1"; bb = "Neck1"; }
		else if (m_bSimpleBody && n == "head") { ba = "Neck1"; bb = "Head"; }
		else if (m_bSimpleBody && n == "foreArm") { ba = side + "ForeArm"; bb = side + "Hand"; }
		else if (n == "spineLow") { ba = "Spine1"; bb = "Spine3"; }
		else if (n == "spineHigh") { ba = "Spine3"; bb = "Spine5"; }
		else if (n == "chest") { ba = "Spine5"; bb = "Neck1"; }
		else if (n == "neck") { ba = "Neck1"; bb = "Head"; }
		else if (n == "head") { ba = "Head"; bb = "Head"; }
		else if (n == "clavicle") { ba = side + "Shoulder"; bb = side + "Arm"; }
		else if (n == "upperArm") { ba = side + "Arm"; bb = side + "ForeArm"; }
		else if (n == "foreArm") { ba = side + "ForeArm"; bb = side + "Hand"; }
		else if (n == "hand") { ba = side + "Hand"; bb = side + "Hand"; }
		else if (n == "thigh") { ba = side + "Leg"; bb = side + "Knee"; }
		else if (n == "shin") { ba = side + "Knee"; bb = side + "Foot"; }
		else if (n == "foot") { ba = side + "Foot"; bb = side + "Toe"; }
	}

	//! MOVING take-over: our links start with his animation's motion - each body's spin from its segment's two
	//! end velocities (swing; no twist), the joints' rates relative to the parent, the root's velocity too
	protected void FsInheritMotion(ARAG_FsRagdoll fs, array<int> order, array<int> par, array<vector> linkR)
	{
		if (!m_bBonePrevValid)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] moving take-over: no bone velocities sampled - starts at rest", m_sTag), LogLevel.WARNING);
			return;
		}
		int nb = m_aBodies.Count();
		array<vector> om = {};
		array<vector> vm = {};
		array<vector> pm = {};
		for (int i = 0; i < nb; i++)
		{
			string ba;
			string bb;
			SegmentBones(m_aBodies[i].m_sName, ba, bb);
			vector va = BoneVel(ba);
			vector vb = BoneVel(bb);
			vector pa = BonePrev(ba);
			vector pb = BonePrev(bb);
			vector d = pb - pa;
			float l2 = d.LengthSq();
			vector w = vector.Zero;
			if (l2 > 0.0004)
				w = Cross(d, vb - va) / l2;
			om.Insert(w);
			vm.Insert((va + vb) * 0.5);
			pm.Insert((pa + pb) * 0.5);
		}
		foreach (int bi : order)
		{
			int li = m_aFsLink[bi];
			ARAG_FsLink l = fs.m_aL[li];
			vector Rc[3];
			Rc[0] = linkR[li * 3];
			Rc[1] = linkR[li * 3 + 1];
			Rc[2] = linkR[li * 3 + 2];
			if (par[bi] < 0)
			{
				// root frame = the world at the start (identity): its origin is the pelvis body's position
				vector bp = m_aBodies[bi].m_Ent.GetOrigin();
				l.m_vQdL = vm[bi] + Cross(om[bi], bp - pm[bi]);
				l.m_vQd = om[bi];
				continue;
			}
			vector rel = ARAG_FsRagdoll.MtV(Rc, om[bi] - om[par[bi]]);
			if (l.m_iType == 2)
				l.m_vQd = Vector(rel[0], 0, 0);
			else
				l.m_vQd = rel;
		}
		vector v0 = fs.m_aL[0].m_vQdL;
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] moving take-over: our solver starts at pelvis velocity %2 (%3 m/s), joint rates from his animation", m_sTag, v0, v0.Length()), LogLevel.WARNING);
	}

	//! Before the take-over: let the game's ragdoll (and weapon drop) start, switch it off, then build ours
	protected void UpdatePending(float dt)
	{
		IEntity ch = m_Pending;
		if (!ch)
		{
			m_Pending = null;
			DeleteLater();
			return;
		}
		m_fPendingT += dt;
		CharacterAnimationComponent anim = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
		CharacterPhysicsComponent cphys;
		CharacterEntity ce = CharacterEntity.Cast(ch);
		if (ce)
			cphys = ce.GetCharacterPhysicsComponent();
		bool ragdoll = (anim && anim.IsRagdollActive()) || (cphys && cphys.IsRagdollEnabled());
		if (m_iPendingStage < 2)
			SampleBoneVelocities(ch, dt);

		// 0: let the game's death / knock-out start (its ragdoll; on death the weapon drop), then ask it off.
		//    His animation must stay ACTIVE meanwhile: the ragdoll state only changes in the pawn update
		//    (freezing it in the same frame left his ragdoll on for good, overlapping ours).
		if (m_iPendingStage == 0)
		{
			bool held = m_bPendingDead && m_PendingWeapon && IsUnder(m_PendingWeapon, ch);
			if (m_bPendingWait && (m_fPendingT < 0.3 || ((!ragdoll || held) && m_fPendingT < 2.0)))
				return;
			if (ragdoll && cphys)
				cphys.EnableRagdoll(false);
			ARAG_Log.V(string.Format("[ActiveRagdoll] %1: game ragdoll %2 after %3 s, weapon still held %4 -> asking it off", ch, ragdoll, m_fPendingT, held), LogLevel.WARNING);
			m_iPendingStage = 1;
			m_fPendingT = 0;
			return;
		}
		// 1: wait until it reports off (at most 1 s), THEN freeze his animation (holds the pose left)
		if (m_iPendingStage == 1)
		{
			if (m_iInheritWait > 0)
			{
				m_iInheritWait--;	// MOVING: still animated, sampling his bone velocities
				return;
			}
			if (ragdoll && m_fPendingT < 1.0)
				return;
			ARAG_Log.V(string.Format("[ActiveRagdoll] %1: game ragdoll off after %2 s (still on: %3)", ch, m_fPendingT, ragdoll), LogLevel.WARNING);
			if (anim)
				anim.Deactivate(ch);
			m_iPendingStage = 2;
			m_fPendingT = 0;
			return;
		}
		// 2: one frame later (the frozen pose is in place), build ours on it
		m_Pending = null;
		// dead: drop the weapon ourselves (his controller is frozen, so the game's own death drop won't come)
		if (Build(ch, vector.Zero) && CaptureBuildPose() && TeleportToCharacter(ch) && AddSoldierSkin(ch, m_bPendingDead) && RestoreBuildPose())
		{
			// belt and braces: his physics (incl. a lingering game ragdoll) ignores our bodies
			int ignored = 0;
			if (cphys)
			{
				foreach (ARAG_RagBody b : m_aBodies)
				{
					if (b.m_Ent && cphys.AddIgnoredEntity(b.m_Ent))
						ignored++;
				}
			}
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] his physics ignores %2/%3 of our bodies; inherited pelvis speed %4 m/s (bone velocities sampled: %5)", m_sTag, ignored, m_aBodies.Count(), BoneVel("Hips").Length(), m_bBonePrevValid), LogLevel.WARNING);
			// a weapon still in his hand moves with him (teleported each frame): it must not hit our bodies
			// dead: the weapon drops right where both hands hold it - inside our hand / forearm bodies; it must not
			// collide with us until it is clear (it launched the whole body otherwise)
			if (m_bPendingDead && m_PendingWeapon && m_PendingWeapon.GetPhysics())
			{
				m_bWeaponGrace = true;
				UpdateWeaponGrace();
			}
			if (!m_bPendingDead && m_PendingWeapon && IsUnder(m_PendingWeapon, ch))
			{
				Physics wpp = m_PendingWeapon.GetPhysics();
				if (wpp)
				{
					m_eWeaponSim = wpp.GetSimulationState();
					wpp.ChangeSimulationState(SimulationState.NONE);
					m_bWeaponCollisionOff = true;
					ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] held weapon: collision off while it stays in his hand (visual only, no mass)", m_sTag), LogLevel.WARNING);
				}
			}
			LogTakeOver();
			return;
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll] take-over of %1 failed - returned to the game", ch), LogLevel.ERROR);
		m_SkinSoldier = ch;
		Release();
	}

	//------------------------------------------------------------------------------------------------
	// Build
	//------------------------------------------------------------------------------------------------
	//! Builds the ragdoll from 'source''s skeleton, in a neutral pose, at 'source' + offset (world).
	bool Build(IEntity source, vector offset)
	{
		// this body model's TUNING (fixes from the jitter lab) + a lab job's keys
		ARAG_LabTuning.Prepare(this);
		Animation anim = source.GetAnimation();
		if (!anim)
		{
			ARAG_Log.V("[ActiveRagdoll][rag] source has no Animation", LogLevel.ERROR);
			return false;
		}

		// neutral skeleton, character-local
		vector hips = Bone(anim, "Hips");
		vector headB = Bone(anim, "Head");
		vector lean = headB - hips;
		float pitch = Math.Atan2(lean[2], lean[1]) * Math.RAD2DEG;	// spawn torso leans forward this much

		vector sp1 = Up(Bone(anim, "Spine1"), hips, pitch);
		vector sp3 = Up(Bone(anim, "Spine3"), hips, pitch);
		vector sp5 = Up(Bone(anim, "Spine5"), hips, pitch);
		vector neck = Up(Bone(anim, "Neck1"), hips, pitch);
		vector head = Up(headB, hips, pitch);
		vector headTop = head + Vector(0, 0.22, 0.02);

		vector srcMat[4];
		source.GetWorldTransform(srcMat);
		m_vBuildRight = srcMat[0];
		m_vBuildUp = srcMat[1];
		m_vBuildFwd = srcMat[2];

		// torso bodies
		vector pelvisBottom = hips + Vector(0, -0.1, 0);	// Hips->Spine1 is only ~8 cm; a pelvis spans the hip joints
		// TORSO: capsule ROLLS across the body (side to side) - the torso's width and depth, a flat back to lie
		// on, no box corners. The chest / upper spine rolls stop short of the shoulder joints so the upper arms
		// (not their neighbours) never start inside them
		vector armBoneL = Bone(anim, "LeftArm");
		vector armBoneR = Bone(anim, "RightArm");
		float shoulderLat = Math.Min(Math.AbsFloat(armBoneL[0] - hips[0]), Math.AbsFloat(armBoneR[0] - hips[0]));
		float armRoom = Math.Max(2 * (shoulderLat - 0.05 - 0.015), 0.16);
		AddBody("pelvis",    pelvisBottom, sp1, 4, 0.10, vector.Zero, 11.0, srcMat, offset, 0, 0.30);
		if (m_bSimpleBody)
		{
			// 11 BODIES: one rigid TORSO (spine + chest + both shoulder blades: 8 + 9 + 10 + 2 x 1.5 kg), one
			// HEAD (neck + head). A capsule up the spine, wide enough for the trunk, clear of the shoulder joints
			// (bottom 20 % trimmed: the capsule's round end would otherwise reach down between the hip joints)
			AddBody("chest", sp1, neck, 0, Math.Min(0.13, shoulderLat - 0.06), vector.Zero, 30.0, srcMat, offset, 0.2);
			AddBody("head",  neck, headTop, 0, 0.095, vector.Zero, 6.2, srcMat, offset);
		}
		else
		{
			AddBody("spineLow",  sp1, sp3, 4, 0.085, vector.Zero, 8.0, srcMat, offset, 0, Math.Min(0.26, armRoom));
			AddBody("spineHigh", sp3, sp5, 4, 0.09, vector.Zero, 9.0, srcMat, offset, 0, Math.Min(0.28, armRoom));
			AddBody("chest",     sp5, neck, 4, 0.095, vector.Zero, 10.0, srcMat, offset, 0, Math.Min(0.28, armRoom));
			AddBody("neck",      neck, head, 0, 0.045, vector.Zero, 1.2, srcMat, offset);
			AddBody("head",      head, headTop, 0, 0.095, vector.Zero, 5.0, srcMat, offset);
		}

		// limbs, both sides
		for (int s = 0; s < 2; s++)
		{
			float sx = -1;
			string side = "Left";
			string tag = "L";
			if (s == 1)
			{
				sx = 1;
				side = "Right";
				tag = "R";
			}
			// SYMMETRIC build: each L / R joint position is the mirrored average of both sides' bones, and each
			// length the average of both (the soldier's idle stance is lopsided - its right hip bone sat ~8 cm off
			// the left's mirror image, so every right-hip muscle lever came out wrong)
			vector clav = Up(SymBone(anim, side, "Shoulder", hips), hips, pitch);
			vector sh = Up(SymBone(anim, side, "Arm", hips), hips, pitch);
			float lUpper = SymLen(anim, "Arm", "ForeArm");
			float lFore = SymLen(anim, "ForeArm", "Hand");
			vector armDir = Vector(sx * 0.12, -1, 0).Normalized();
			vector elb = sh + armDir * lUpper;
			vector wri = elb + armDir * lFore;
			vector handEnd = wri + armDir * 0.17;

			vector hip = Up(SymBone(anim, side, "Leg", hips), hips, pitch);
			float lThigh = SymLen(anim, "Leg", "Knee");
			float lShin = SymLen(anim, "Knee", "Foot");
			vector knee = hip + Vector(0, -lThigh, 0);
			vector ankle = knee + Vector(0, -lShin, 0);
			vector toe = ankle + Vector(0, -0.05, 0.17);

			if (m_bSimpleBody)
			{
				// 11 BODIES: upper arm, FOREARM + HAND (to the fingertips), thigh, SHIN + FOOT (sole fixed to the shin)
				AddBody("upperArm" + tag, sh, elb, 0, 0.05, vector.Zero, 2.2, srcMat, offset);
				AddBody("foreArm" + tag, elb, handEnd, 0, 0.042, vector.Zero, 1.9, srcMat, offset);
				AddBody("thigh" + tag, hip, knee, 0, 0.07, vector.Zero, 8.0, srcMat, offset);
				if (m_bSprungAnkles)
				{
					// separate shin and foot (the 20-body's), the foot carrying the sole
					AddBody("shin" + tag, knee, ankle, 0, 0.05, vector.Zero, 3.5, srcMat, offset);
					if (m_bCapsuleFeet)
						AddBody("foot" + tag, ankle, toe, 3, 0.035, Vector(0.09, 0, 0.06), 1.1, srcMat, offset);
					else
						AddBody("foot" + tag, ankle, toe, 1, 0, Vector(0.09, 0, 0.06), 1.1, srcMat, offset);
					continue;
				}
				m_bSoleNext = true;
				m_vSoleToeW = LocalToWorld(toe, srcMat) + offset;
				AddBody("shin" + tag, knee, ankle, 0, 0.05, vector.Zero, 4.6, srcMat, offset);
				m_bSoleNext = false;
				continue;
			}
			// clavicle capsule trimmed at the sternum end: clear of the neck and of the other clavicle
			AddBody("clavicle" + tag, clav, sh, 0, 0.04, vector.Zero, 1.5, srcMat, offset, 0.45);
			AddBody("upperArm" + tag, sh, elb, 0, 0.05, vector.Zero, 2.2, srcMat, offset);
			AddBody("foreArm" + tag, elb, wri, 0, 0.042, vector.Zero, 1.4, srcMat, offset);
			// hand: a CAPSULE (r 4 cm), not a thin box - a 3 cm box rocked edge to edge on the ground and had
			// almost no inertia about its length, so contacts / limits jolted it 15-40 rad/s per step
			AddBody("hand" + tag, wri, handEnd, 0, 0.04, vector.Zero, 0.5, srcMat, offset);
			AddBody("thigh" + tag, hip, knee, 0, 0.07, vector.Zero, 8.0, srcMat, offset);
			AddBody("shin" + tag, knee, ankle, 0, 0.05, vector.Zero, 3.5, srcMat, offset);
			if (m_bCapsuleFeet)
				AddBody("foot" + tag, ankle, toe, 3, 0.035, Vector(0.09, 0, 0.06), 1.1, srcMat, offset);
			else
				AddBody("foot" + tag, ankle, toe, 1, 0, Vector(0.09, 0, 0.06), 1.1, srcMat, offset);
		}

		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
			{
				ARAG_Log.V("[ActiveRagdoll][rag] body failed: " + b.m_sName, LogLevel.ERROR);
				return false;
			}
		}

		LogBounds("thighL");
		LogBounds("upperArmL");
		LogBounds("clavicleL");
		if (m_iStage < 1)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] stage 0: %2 bodies, NO joints", m_sTag, m_aBodies.Count()), LogLevel.WARNING);
			m_bBuilt = true;
			return true;
		}

		// JOINTS: name, parent, child, side, group,  flex min/max,  abd min/max,  twist min/max,  K, D, maxT, flexSign
		if (m_bSimpleBody)
		{
			// 11 BODIES: ONE spine joint (the three spine joints' ranges together), ONE neck joint (neck + head)
			AddJoint("spineLow",  "pelvis", "chest", 0, 0, -40, 80,  -40, 40,  -50, 50,  600, 60, 400, 1);
			AddJoint("neck",      "chest",  "head",  0, 0, -50, 65,  -40, 40,  -70, 70,  80,  8,  60,  1);
		}
		else
		{
			AddJoint("spineLow",  "pelvis",    "spineLow",  0, 0, -15, 30,  -15, 15,  -15, 15,  600, 60, 400, 1);
			AddJoint("spineHigh", "spineLow",  "spineHigh", 0, 0, -15, 30,  -15, 15,  -20, 20,  500, 50, 350, 1);
			AddJoint("chest",     "spineHigh", "chest",     0, 0, -10, 20,  -10, 10,  -15, 15,  400, 40, 300, 1);
			AddJoint("neck",      "chest",     "neck",      0, 0, -30, 40,  -25, 25,  -40, 40,  80,  8,   60,  1);
			AddJoint("head",      "neck",      "head",      0, 0, -20, 25,  -15, 15,  -30, 30,  50,  5,   40,  1);
		}
		for (int k = 0; k < 2; k++)
		{
			string t = "L";
			int sideK = -1;
			if (k == 1)
			{
				t = "R";
				sideK = 1;
			}
			int armG = 1 + k;
			int legG = 3 + k;
			if (m_bSimpleBody)
			{
				// the upper arm hangs straight off the CHEST here (no clavicle body in between), so a joint that
				// switched their collision off let the arm swing into / through the ribcage: it collides
				m_bJointCollides = true;
				m_bExactAbdNext = true;
				AddJoint("shoulder" + t, "chest",         "upperArm" + t, sideK, armG, -50, 160, -30, 120, -40, 40,  150, 15, 120, -1);
				m_bJointCollides = false;
				m_bExactAbdNext = false;
				AddJoint("elbow" + t,    "upperArm" + t, "foreArm" + t,  sideK, armG, 0, 145,   -3, 3,    -45, 45,  80,  8,  70,  -1);
				AddJoint("hip" + t,      "pelvis",       "thigh" + t,    sideK, legG, -20, 120, -30, 50,  -40, 40,  500, 50, 400, -1);
				AddJoint("knee" + t,     "thigh" + t,    "shin" + t,     sideK, legG, 0, 140,   -3, 3,    -10, 10,  300, 30, 250, 1);
				if (m_bSprungAnkles)
				{
					// passive: exact sideways stops, twist locked (range <= LOCK_RANGE), the engine spring set below
					m_bPassiveSpringNext = true;
					m_bExactAbdNext = true;
					AddJoint("ankle" + t, "shin" + t, "foot" + t, sideK, legG, ANKLE_FLEX_MIN, ANKLE_FLEX_MAX, -ANKLE_ABD, ANKLE_ABD, -4, 4, 60, 6, 60, -1);
					m_bPassiveSpringNext = false;
					m_bExactAbdNext = false;
				}
				continue;
			}
			// clavicle axes: its bone points sideways, so "flex" = elevation about the forward axis (sign by side)
			AddJoint("clavicle" + t, "chest",       "clavicle" + t, sideK, armG, -10, 30,  -15, 15,  -5, 5,    150, 15, 100, sideK);
			AddJoint("shoulder" + t, "clavicle" + t, "upperArm" + t, sideK, armG, -50, 160, -30, 120, -40, 40,  150, 15, 120, -1);
			AddJoint("elbow" + t,    "upperArm" + t, "foreArm" + t,  sideK, armG, 0, 145,   -3, 3,    -45, 45,  80,  8,  70,  -1);
			AddJoint("wrist" + t,    "foreArm" + t,  "hand" + t,     sideK, armG, -70, 80,  -20, 35,  -5, 5,    15,  1.5, 15, -1);
			AddJoint("hip" + t,      "pelvis",       "thigh" + t,    sideK, legG, -20, 120, -30, 50,  -40, 40,  500, 50, 400, -1);
			AddJoint("knee" + t,     "thigh" + t,    "shin" + t,     sideK, legG, 0, 140,   -3, 3,    -10, 10,  300, 30, 250, 1);
			AddJoint("ankle" + t,    "shin" + t,     "foot" + t,     sideK, legG, -45, 25,  -20, 20,  -5, 5,    60,  6,  60,  -1);
		}

		m_fPhysDt = PhysicsWorld.GetTimeSlice(this);
		if (m_fPhysDt <= 0)
			m_fPhysDt = 1.0 / 60.0;
		ComputeJointGains(m_fPhysDt);
		LogSelfOverlaps();
		if (m_bMuscles)
			BuildMuscles();
		int blockers = 0;
		if (m_bBlockers)
			blockers = AddCollisionBlockers();

		float total = 0;
		foreach (ARAG_RagBody bm : m_aBodies)
			total += bm.m_fMass;
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] stage %2, %3 collision blockers", m_sTag, m_iStage, blockers), LogLevel.WARNING);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag] built %1 bodies (%2 kg), %3 joints; spawn torso lean %4 deg removed; engine limits %5",
			m_aBodies.Count(), total, m_aJoints.Count(), pitch, ExactLabel()), LogLevel.WARNING);
		// drive from EOnSimulate (every physics step) from the very FIRST step - waiting DRIVER_PROBE before
		// choosing left 0.3 s with none of our code running (no muscles, damping, spring-back) while the engine's
		// own springs / limits accelerated the bodies. The probe now only confirms it (or falls back).
		if (m_iStage >= 2)
			m_iDriver = 1;
		// our solver takes over next frame and feels the world through its own traces: the Bullet bodies must
		// not collide meanwhile (a car hitting one crashed the game's impact code on our material)
		if (m_bFsAuto)
			SetBodiesCollide(false);
		m_bBuilt = true;
		return true;
	}

	//! Engine geometry bounds vs the intended shape: tells which local axis the capsule really lies along
	protected void LogBounds(string name)
	{
		int i = FindBody(name);
		if (i < 0 || !m_aBodies[i].m_Ent)
			return;
		ARAG_RagBody b = m_aBodies[i];
		Physics ph = b.m_Ent.GetPhysics();
		if (!ph)
			return;
		vector mn;
		vector mx;
		ph.GetGeomWorldBounds(0, mn, mx);
		vector mat[4];
		b.m_Ent.GetWorldTransform(mat);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] bounds %2: world size %3 | intended: length %4 along body Y = world %5, radius %6",
			m_sTag, name, mx - mn, b.m_fLength, mat[1], b.m_fRadius), LogLevel.WARNING);
	}

	protected string ExactLabel()
	{
		if (m_bExactEngineLimits)
			return "EXACT";
		return "symmetric (+10 deg; asymmetry from spring-back)";
	}

	protected vector Bone(Animation anim, string name)
	{
		vector mat[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex(name), mat))
		{
			ARAG_Log.V("[ActiveRagdoll][rag] missing bone " + name, LogLevel.WARNING);
			return vector.Zero;
		}
		return mat[3];
	}

	//! A side's bone (character-local) mirrored-averaged with the other side's: same height and depth for both,
	//! the same distance out from the hips (on this side)
	protected vector SymBone(Animation anim, string side, string bone, vector hips)
	{
		vector vL = Bone(anim, "Left" + bone);
		vector vR = Bone(anim, "Right" + bone);
		float lat = (Math.AbsFloat(vL[0] - hips[0]) + Math.AbsFloat(vR[0] - hips[0])) * 0.5;
		vector v = vL;
		if (side == "Right")
			v = vR;
		float sx = 1;
		if (v[0] - hips[0] < 0)
			sx = -1;
		return Vector(hips[0] + sx * lat, (vL[1] + vR[1]) * 0.5, (vL[2] + vR[2]) * 0.5);
	}

	//! A bone-to-bone length, averaged over both sides
	protected float SymLen(Animation anim, string a, string b)
	{
		float l = vector.Distance(Bone(anim, "Left" + a), Bone(anim, "Left" + b));
		float r = vector.Distance(Bone(anim, "Right" + a), Bone(anim, "Right" + b));
		return (l + r) * 0.5;
	}

	//! Rotate a spawn-pose point about the hips so the torso stands upright (RotX by -pitch)
	protected static vector Up(vector p, vector hips, float pitch)
	{
		vector v = p - hips;
		float a = -pitch * Math.DEG2RAD;
		float c = Math.Cos(a);
		float sn = Math.Sin(a);
		return hips + Vector(v[0], v[1] * c - v[2] * sn, v[1] * sn + v[2] * c);
	}

	//! Re-aim a body frame (4 rows per body in mats) so its X is as close to x as possible, keeping its Y
	protected static void SetFrameX(array<vector> mats, int body, vector x)
	{
		int i = body * 4;
		vector y = mats[i + 1];
		vector xo = x - y * vector.Dot(x, y);
		if (xo.Length() < 0.001)
			return;
		xo = xo.Normalized();
		mats[i] = xo;
		mats[i + 2] = Cross(xo, y);
	}

	//! Body frame: Y along the segment, X = character right (or forward if the segment points sideways)
	protected static void SegmentFrame(vector a, vector b, vector right, vector fwd, out vector x, out vector y, out vector z)
	{
		y = (b - a).Normalized();
		vector refAxis = right;
		if (Math.AbsFloat(vector.Dot(y, right)) > 0.8)
			refAxis = fwd;
		x = (refAxis - y * vector.Dot(refAxis, y)).Normalized();
		z = Cross(x, y);
	}

	//! trimStart (shape 0): the capsule starts this fraction of the way along the bone; rollLen (shape 4):
	//! the roll's full length side to side
	protected void AddBody(string name, vector aLocal, vector bLocal, int shape, float radius, vector box, float mass, vector srcMat[4], vector offset, float trimStart = 0, float rollLen = 0.28)
	{
		ARAG_RagBody b = new ARAG_RagBody();
		b.m_sName = name;
		b.m_iShape = shape;
		b.m_fRadius = radius;
		mass = mass * ARAG_LabTuning.Get("b." + name + ".mass", 1);
		b.m_fMass = mass;
		b.m_vA = LocalToWorld(aLocal, srcMat) + offset;
		b.m_vB = LocalToWorld(bLocal, srcMat) + offset;
		b.m_fLength = vector.Distance(b.m_vA, b.m_vB);
		m_aBodies.Insert(b);

		vector x;
		vector y;
		vector z;
		SegmentFrame(b.m_vA, b.m_vB, srcMat[0], srcMat[2], x, y, z);

		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		params.Transform[0] = x;
		params.Transform[1] = y;
		params.Transform[2] = z;
		params.Transform[3] = (b.m_vA + b.m_vB) * 0.5;
		// the PELVIS is this entity itself: an entity only gets EOnSimulate (per physics step) when it has a
		// dynamic body of its own (as the game's SCR_JointDummyHolderEntity does)
		IEntity ent;
		if (name == "pelvis")
		{
			SetTransform(params.Transform);
			ent = this;
		}
		else
		{
			ARAG_RagPartEntity part = ARAG_RagPartEntity.Cast(GetGame().SpawnEntity(ARAG_RagPartEntity, GetWorld(), params));
			if (part)
			{
				part.m_Rag = this;
				part.m_iBody = m_aBodies.Count() - 1;
			}
			ent = part;
		}
		if (!ent)
			return;

		PhysicsGeom geom;
		float usable = Math.Max(b.m_fLength - 2 * SEGMENT_GAP, 0.02);
		// the capsule's own frame inside the body (identity = along the bone, centred)
		vector gFrame[4];
		Math3D.MatrixIdentity4(gFrame);
		PhysicsGeom geomB;		//!< the second sole capsule (twin sole)
		vector gFrameB[4];
		if (shape == 0)
		{
			// capsule along local Y; cylinder part = usable length minus the two caps (start trimmed if asked)
			float y0 = -usable * 0.5 + trimStart * usable;
			float y1 = usable * 0.5;
			float cyl = Math.Max((y1 - y0) - 2 * radius, 0.01);
			float mid = (y0 + y1) * 0.5;
			geom = PhysicsGeom.CreateCapsule(radius, cyl);
			gFrame[3] = Vector(0, mid, 0);
			b.m_vCapA = Vector(0, mid - cyl * 0.5, 0);
			b.m_vCapB = Vector(0, mid + cyl * 0.5, 0);
			if (m_bSoleNext)
				BuildShinSole(b, x, y, z, srcMat, offset, geomB, gFrameB);
		}
		else if (shape == 1)
		{
			b.m_vBox = Vector(box[0], usable, box[2]);
			geom = PhysicsGeom.CreateBox(b.m_vBox);
			b.m_vCapA = Vector(0, -usable * 0.5, 0);
			b.m_vCapB = Vector(0, usable * 0.5, 0);
		}
		else if (shape == 3)
		{
			// SOLE CAPSULE: level, heel to toe, its centre line just under the toe bone's height; the body (joint
			// at the ankle, centre between ankle and toe) stays where it is - only the shape sits lower and back
			vector fwdW = b.m_vB - b.m_vA;
			fwdW[1] = 0;
			if (fwdW.LengthSq() < 0.0001)
				fwdW = srcMat[2];
			fwdW.Normalize();
			// resting on the character's ground (his origin), not the toe bone (that sat it 4 cm into the ground)
			vector groundW = srcMat[3] + offset;
			float sr = radius;
			if (m_bTwinSole)
				sr = SOLE_TWIN_R;
			float soleY = groundW[1] + sr + 0.003;
			b.m_fSoleR = sr;
			// the FLAT part of the sole (the capsule's cylinder) runs from SOLE_HEEL behind the ankle to the toe
			// bone; the round caps reach beyond. (Before, the heel end WAS the cap: the heel stood on a curve and
			// the foot rocked back on it.)
			vector heelW = b.m_vA - fwdW * SOLE_HEEL;
			heelW[1] = soleY;
			vector toeW = b.m_vB;
			toeW[1] = soleY;
			vector centreW = (b.m_vA + b.m_vB) * 0.5;
			vector la = ToFrame(heelW - centreW, x, y, z);
			vector lb = ToFrame(toeW - centreW, x, y, z);
			vector gy = (lb - la).Normalized();
			// sideways axis: the world's horizontal right of the foot (so both sole capsules sit at the same height)
			vector rightW = Cross(fwdW, vector.Up).Normalized();
			vector gx = ToFrame(rightW, x, y, z);
			gx = (gx - gy * vector.Dot(gx, gy)).Normalized();
			float soleCyl = Math.Max(vector.Distance(la, lb), 0.01);
			geom = PhysicsGeom.CreateCapsule(sr, soleCyl);
			gFrame[0] = gx;
			gFrame[1] = gy;
			gFrame[2] = Cross(gx, gy);
			gFrame[3] = (la + lb) * 0.5;
			b.m_vCapA = gFrame[3] - gy * (soleCyl * 0.5);
			b.m_vCapB = gFrame[3] + gy * (soleCyl * 0.5);
			b.m_bHasSole = true;
			b.m_vSoleA = b.m_vCapA;
			b.m_vSoleB = b.m_vCapB;
			if (m_bTwinSole)
			{
				geomB = PhysicsGeom.CreateCapsule(sr, soleCyl);
				for (int fb = 0; fb < 3; fb++)
					gFrameB[fb] = gFrame[fb];
				gFrameB[3] = gFrame[3] + gx * SOLE_TWIN_HALF;
				gFrame[3] = gFrame[3] - gx * SOLE_TWIN_HALF;
				// where both sole capsules really are (world): same height = level; the two feet must not overlap
				vector lA = gFrame[3];
				vector lB = gFrameB[3];
				vector wA = centreW + x * lA[0] + y * lA[1] + z * lA[2];
				vector wB = centreW + x * lB[0] + y * lB[1] + z * lB[2];
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag] %1 twin sole: capsule centres %2 / %3 (heights above his ground %4 / %5 cm, should both be %6)", name, wA, wB,
					Math.Round((wA[1] - groundW[1]) * 1000) * 0.1, Math.Round((wB[1] - groundW[1]) * 1000) * 0.1, Math.Round((sr + 0.003) * 1000) * 0.1), LogLevel.NORMAL);
			}
		}
		else if (shape == 4)
		{
			// ROLL: capsule along the body's X (the character's right), centred on the segment
			float rollCyl = Math.Max(rollLen - 2 * radius, 0.01);
			geom = PhysicsGeom.CreateCapsule(radius, rollCyl);
			gFrame[0] = Vector(0, 0, 1);
			gFrame[1] = Vector(1, 0, 0);
			gFrame[2] = Vector(0, 1, 0);
			b.m_vCapA = Vector(-rollCyl * 0.5, 0, 0);
			b.m_vCapB = Vector(rollCyl * 0.5, 0, 0);
		}
		else
		{
			geom = PhysicsGeom.CreateSphere(radius);
			b.m_vCapA = vector.Zero;
			b.m_vCapB = vector.Zero;
		}
		ref PhysicsGeomDef geoms[1];
		// materials, always: feet and hands GRIP, everything else BODY (no switch - a .gamemat is what a shape
		// takes; its "Physics material" (.physmat) holds the friction)
		string mat = MATERIAL_BODY;
		if (name.StartsWith("foot") || name.StartsWith("hand"))
			mat = MATERIAL_GRIP;
		if (name.StartsWith("foot"))
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag] %1 material: %2 | twin sole: %3", name, mat, geomB != null), LogLevel.NORMAL);
		autoptr PhysicsGeomDef geomDef = new PhysicsGeomDef("", geom, mat, m_iLayerMask);
		for (int gr = 0; gr < 4; gr++)
			geomDef.Frame[gr] = gFrame[gr];
		geoms[0] = geomDef;
		Physics phys;
		if (geomB)
		{
			ref PhysicsGeomDef geoms2[2];
			string matB = mat;
			if (b.m_bHasSole)
				matB = MATERIAL_GRIP;
			autoptr PhysicsGeomDef geomDefB = new PhysicsGeomDef("", geomB, matB, m_iLayerMask);
			for (int gr2 = 0; gr2 < 4; gr2++)
				geomDefB.Frame[gr2] = gFrameB[gr2];
			geoms2[0] = geomDef;
			geoms2[1] = geomDefB;
			phys = Physics.CreateDynamicEx(ent, vector.Zero, mass, geoms2);
		}
		else
			phys = Physics.CreateDynamicEx(ent, vector.Zero, mass, geoms);
		if (!phys)
		{
			ARAG_Log.V("[ActiveRagdoll][rag] CreateDynamicEx failed for " + name, LogLevel.ERROR);
			return;
		}
		phys.SetDamping(BODY_LIN_DAMPING, BodySpinDamping(name));
		phys.SetActive(ActiveState.ALWAYS_ACTIVE);
		b.m_Ent = ent;
		if (ent == this)
			SetEventMask(EntityEvent.FRAME | EntityEvent.SIMULATE | EntityEvent.FIXEDFRAME | EntityEvent.PHYSICSMOVE | EntityEvent.CONTACT);
	}

	//! The pelvis is this entity
	override void EOnContact(IEntity owner, IEntity other, Contact contact)
	{
		OnBodyContact(FindBody("pelvis"), other, contact);
	}

	//! A body touched something: remember what (self / ground / other) for the spike classification
	void OnBodyContact(int body, IEntity other, Contact contact)
	{
		if (body < 0 || body >= m_aBodies.Count())
			return;
		// OUR SOLVER: the engine's contacts on the proxies are the world contacts (ARAG_FsWorld)
		if (m_FsWorld && m_bProxies && body < m_aFsLink.Count() && m_aFsLink[body] >= 0)
		{
			m_FsWorld.OnContact(m_aFsLink[body], m_aBodies[body].m_Ent, other, contact);
			return;
		}
		ARAG_RagBody b = m_aBodies[body];
		int kind = 2;
		string with = "ground/static";
		int oi = -1;
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			if (other && m_aBodies[i].m_Ent == other)
			{
				oi = i;
				break;
			}
		}
		if (oi >= 0)
		{
			kind = 1;
			with = m_aBodies[oi].m_sName;
		}
		else if (other)
		{
			Physics op = other.GetPhysics();
			if (op && op.IsDynamic())
			{
				kind = 3;
				with = other.ClassName();
				if (m_sOtherContacts.Length() < 120 && !m_sOtherContacts.Contains(with))
					m_sOtherContacts += " " + with;
			}
		}
		b.m_iContactStep = m_iStepCount;
		b.m_iContactKind = kind;
		if (kind == 2 && ARAG_LabTuning.s_bRecording && contact)
		{
			b.m_fLabImpulse += Math.AbsFloat(contact.Impulse);
			b.m_iLabContacts++;
		}
		b.m_sContactWith = with;
		m_iContacts[kind] = m_iContacts[kind] + 1;
	}

	//! 11 BODIES: the SOLE as a second capsule on the shin - level at the character's ground, flat from SOLE_HEEL
	//! behind the ankle to the toe, round caps beyond. Logs where it really is (level? under the foot? at ground?)
	protected void BuildShinSole(ARAG_RagBody b, vector x, vector y, vector z, vector srcMat[4], vector offset, out PhysicsGeom geomB, vector gFrameB[4])
	{
		vector ankleW = b.m_vB;
		vector fwdW = m_vSoleToeW - ankleW;
		fwdW[1] = 0;
		if (fwdW.LengthSq() < 0.0001)
			fwdW = srcMat[2];
		fwdW.Normalize();
		vector groundW = srcMat[3] + offset;
		float sr = SOLE_SHIN_R;
		float soleY = groundW[1] + sr + 0.003;
		vector heelW = ankleW - fwdW * SOLE_HEEL;
		heelW[1] = soleY;
		vector toeW = m_vSoleToeW;
		toeW[1] = soleY;
		vector centreW = (b.m_vA + b.m_vB) * 0.5;
		vector la = ToFrame(heelW - centreW, x, y, z);
		vector lb = ToFrame(toeW - centreW, x, y, z);
		vector gy = (lb - la).Normalized();
		vector rightW = Cross(fwdW, vector.Up).Normalized();
		vector gx = ToFrame(rightW, x, y, z);
		gx = (gx - gy * vector.Dot(gx, gy)).Normalized();
		float soleCyl = Math.Max(vector.Distance(la, lb), 0.01);
		geomB = PhysicsGeom.CreateCapsule(sr, soleCyl);
		gFrameB[0] = gx;
		gFrameB[1] = gy;
		gFrameB[2] = Cross(gx, gy);
		gFrameB[3] = (la + lb) * 0.5;
		b.m_bHasSole = true;
		b.m_fSoleR = sr;
		b.m_vSoleA = gFrameB[3] - gy * (soleCyl * 0.5);
		b.m_vSoleB = gFrameB[3] + gy * (soleCyl * 0.5);
		// check: the sole's two ends back in world space
		vector sA = b.m_vSoleA;
		vector sB = b.m_vSoleB;
		vector wA = centreW + x * sA[0] + y * sA[1] + z * sA[2];
		vector wB = centreW + x * sB[0] + y * sB[1] + z * sB[2];
		vector fromAnkleA = wA - ankleW;
		vector fromAnkleB = wB - ankleW;
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag] %1 SOLE (11 bodies): heel end %2 cm / toe end %3 cm above his ground (both should be %4); heel %5 cm behind, toe %6 cm ahead of the ankle; length %7 cm + caps",
			b.m_sName, Math.Round((wA[1] - groundW[1]) * 1000) * 0.1, Math.Round((wB[1] - groundW[1]) * 1000) * 0.1, Math.Round((sr + 0.003) * 1000) * 0.1,
			Math.Round(-vector.Dot(fromAnkleA, fwdW) * 1000) * 0.1, Math.Round(vector.Dot(fromAnkleB, fwdW) * 1000) * 0.1, Math.Round(soleCyl * 1000) * 0.1), LogLevel.WARNING);
	}

	//! Where a foot is (world): the middle of its sole if it has one, else the body centre
	vector FootPos(int bi)
	{
		if (bi < 0 || bi >= m_aBodies.Count())
			return vector.Zero;
		ARAG_RagBody b = m_aBodies[bi];
		if (!b.m_bHasSole)
			return b.m_vPos;
		vector c = (b.m_vSoleA + b.m_vSoleB) * 0.5;
		return b.m_vPos + b.m_vAx0 * c[0] + b.m_vAx1 * c[1] + b.m_vAx2 * c[2];
	}

	protected float BodySpinDamping(string name)
	{
		float a = m_fBodySpinDamping;
		if (name.StartsWith("hand") || name.StartsWith("foot"))
			a *= 2;
		return Math.Clamp(a, 0, 0.95);
	}

	protected static vector LocalToWorld(vector p, vector mat[4])
	{
		return mat[0] * p[0] + mat[1] * p[1] + mat[2] * p[2] + mat[3];
	}

	//------------------------------------------------------------------------------------------------
	// For controllers / training (read-only views + episode reset)
	//------------------------------------------------------------------------------------------------
	//! Built, taken over and running (stage 2)
	bool IsReady()
	{
		return m_bBuilt && !m_bDead && m_iStage >= 2 && !m_Pending;
	}

	bool IsBroken()
	{
		return m_bDead;
	}

	array<ref ARAG_RagBody> GetBodies()
	{
		return m_aBodies;
	}

	int FindBodyIndex(string name)
	{
		return FindBody(name);
	}

	ARAG_RagJoint FindJointByName(string name)
	{
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			if (j.m_sName == name)
				return j;
		}
		return null;
	}

	//! Physics steps run so far (contact timing: a body touched something on step m_iContactStep)
	int StepCount()
	{
		return m_iStepCount;
	}

	//! True if the body touched the ground / static world in the last few steps
	bool OnGround(int body)
	{
		if (body < 0 || body >= m_aBodies.Count())
			return false;
		ARAG_RagBody b = m_aBodies[body];
		return b.m_iContactKind == 2 && b.m_iContactStep >= m_iStepCount - 3;
	}

	//! SUPPORT ASSIST: for hold s the pelvis and chest are held where they are now (position + orientation)
	//! and the weight of everything above the legs is carried; over the next fade s all of it fades to zero,
	//! so the muscles' holding force builds up as the load moves onto them. Starts when the ragdoll is ready.
	void StartAssist(float hold, float fade)
	{
		m_fAssistHold = Math.Max(hold, 0);
		m_fAssistFade = Math.Max(fade, 0.01);
		m_fAssistT = 0;
		m_bAssistTarget = false;
	}

	bool IsAssisted()
	{
		return m_fAssistT >= 0;
	}

	//! 1 = fully held, fading to 0 (0 also when off)
	float AssistWeight()
	{
		if (m_fAssistT < 0)
			return 0;
		if (m_fAssistT <= m_fAssistHold)
			return 1;
		return Math.Clamp(1 - (m_fAssistT - m_fAssistHold) / m_fAssistFade, 0, 1);
	}

	//! FOOT GLUE (test): each physics step a planted foot's sideways movement and all its spin are cancelled and
	//! it is eased back to where it landed - infinite friction, for finding out whether grip is what fails.
	//! Lets go when the foot lifts (upward speed, or no ground contact) or its leg is swinging (controller).
	protected void ApplyFootGlue(float dt)
	{
		if (!m_bFootGlue || m_iStage < 2 || dt <= 0)
			return;
		if (!m_bGlueAnnounced)
		{
			m_bGlueAnnounced = true;
			ARAG_Log.V("[ActiveRagdoll][rag] FOOT GLUE is ON (test): planted feet cannot slide or spin", LogLevel.WARNING);
		}
		m_iGlueSeen++;
		m_fGlueLogT += dt;
		if (!s_GlueLogRag)
			s_GlueLogRag = this;
		if (m_fGlueLogT >= 3 && s_GlueLogRag == this)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag] foot glue: left glued %1 pct, right %2 pct of the last %3 s", Math.Round(100 * m_iGlueFoot[0] / Math.Max(m_iGlueSeen, 1)), Math.Round(100 * m_iGlueFoot[1] / Math.Max(m_iGlueSeen, 1)), Math.Round(m_fGlueLogT)), LogLevel.NORMAL);
			m_fGlueLogT = 0;
			m_iGlueSeen = 0;
			m_iGlueFoot[0] = 0;
			m_iGlueFoot[1] = 0;
		}
		foreach (int bi, ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent || !b.m_bHasSole)
				continue;
			Physics p = b.m_Ent.GetPhysics();
			if (!p)
				continue;
			bool swing = false;
			ARAG_RagJoint ank = FindJointByName("knee" + b.m_sName.Substring(b.m_sName.Length() - 1, 1));
			if (ank && (ank.m_bSpringOff || ank.m_bMotorOn))
				swing = true;
			// planted by HEIGHT: the sole's lowest point over the ground right under it
			vector sa = b.m_vSoleA;
			vector sb = b.m_vSoleB;
			vector ca = b.m_vPos + b.m_vAx0 * sa[0] + b.m_vAx1 * sa[1] + b.m_vAx2 * sa[2];
			vector cb = b.m_vPos + b.m_vAx0 * sb[0] + b.m_vAx1 * sb[1] + b.m_vAx2 * sb[2];
			float soleR = b.m_fSoleR;
			if (soleR <= 0)
				soleR = b.m_fRadius;
			float hA = ca[1] - soleR - GetWorld().GetSurfaceY(ca[0], ca[2]);
			float hB = cb[1] - soleR - GetWorld().GetSurfaceY(cb[0], cb[2]);
			float h = Math.Min(hA, hB);
			float limit = GLUE_ON_H;
			if (b.m_bGlued)
				limit = GLUE_OFF_H;
			bool planted = h < limit && !swing && b.m_vVel[1] < GLUE_LIFT_V;
			int fi = 0;
			if (b.m_sName.EndsWith("R"))
				fi = 1;
			if (planted)
				m_iGlueFoot[fi] = m_iGlueFoot[fi] + 1;
			if (!planted)
			{
				b.m_bGlued = false;
				ReleaseGlueJoint(b);
				continue;
			}
			if (!b.m_bGlued)
			{
				b.m_bGlued = true;
				b.m_vGluePos = b.m_vPos;
				MakeGlueJoint(b);
			}
			if (b.m_GlueJoint)
				continue;	// the solver holds it
			vector pull = (b.m_vGluePos - b.m_vPos) * (GLUE_PULL / dt);
			pull[1] = 0;
			if (pull.Length() > GLUE_PULL_MAX)
				pull = pull.Normalized() * GLUE_PULL_MAX;
			vector v = Vector(pull[0], b.m_vVel[1], pull[2]);
			p.SetVelocity(v);
			p.SetAngularVelocity(vector.Zero);
			b.m_vVel = v;
			b.m_vOmega = vector.Zero;
			m_iGlueSteps++;
		}
	}

	//! A joint from the foot to the WORLD at its landing spot: sideways and all turning locked, up / down free
	//! (it still lifts; GLUE_OFF_H lets go). Constraint inside the solver - the per-step velocity glue only
	//! held at 240 Hz. If the engine has no world-anchored joint, says so once and the velocity glue is used.
	protected void MakeGlueJoint(ARAG_RagBody b)
	{
		if (s_bGlueJointTried && !s_bGlueJointWorks)
			return;
		bool first = !s_bGlueJointTried;
		s_bGlueJointTried = true;
		vector fm[4];
		b.m_Ent.GetWorldTransform(fm);
		vector anchor[4];
		Math3D.MatrixIdentity4(anchor);
		anchor[3] = fm[3];
		vector m1[4];
		Math3D.MatrixInvMultiply4(fm, anchor, m1);
		IEntity world = null;
		Physics6DOFJoint gj = PhysicsJoint.Create6DOF(b.m_Ent, world, m1, anchor, false, -1);
		if (!gj)
		{
			if (first)
				ARAG_Log.V("[ActiveRagdoll][rag] FOOT GLUE: the engine made no foot-to-world joint - using the per-step velocity glue (holds well only at high physics rates)", LogLevel.WARNING);
			return;
		}
		s_bGlueJointWorks = true;
		for (int ax = 0; ax < 6; ax++)
			gj.SetLimit(ax, 0, 0);
		gj.SetLimit(1, 1, -1);	// up / down free
		b.m_GlueJoint = gj;
		if (first)
			ARAG_Log.V("[ActiveRagdoll][rag] FOOT GLUE: using a foot-to-world JOINT (solver-level, holds at any physics rate)", LogLevel.WARNING);
	}

	protected void ReleaseGlueJoint(ARAG_RagBody b)
	{
		if (b.m_GlueJoint)
			b.m_GlueJoint.Destroy();
		b.m_GlueJoint = null;
	}

	protected static bool s_bArmsLogged;

	//! SET-LENGTH TEST: how far every joint is from the neutral posture (deg: flex / abd / twist combined),
	//! and the bodies' mean spin (settled = small error AND no spin)
	bool PostureError(out float meanErr, out float maxErr, out string worst, out float meanSpin, out float twistErr, out float energy)
	{
		meanErr = 0;
		maxErr = 0;
		worst = "";
		meanSpin = 0;
		twistErr = 0;
		energy = 0;
		if (!m_bBuilt || !m_Posture || m_aJoints.IsEmpty())
			return false;
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			float fl;
			float ab;
			float tw;
			m_Posture.Angles(j, fl, ab, tw);
			SafeTarget(j, fl, ab, tw);
			float df = j.Flex() - fl;
			float da = j.Abd() - ab;
			float dt = j.Twist() - tw;
			float e = Math.Sqrt(df * df + da * da);	// bend / sideways; twist reported apart
			twistErr += Math.AbsFloat(dt);
			meanErr += e;
			if (e > maxErr)
			{
				maxErr = e;
				worst = string.Format("%1 (flex %2 / abd %3 / twist %4 vs %5 / %6 / %7)", j.m_sName, Math.Round(j.Flex()), Math.Round(j.Abd()), Math.Round(j.Twist()), Math.Round(fl), Math.Round(ab), Math.Round(tw));
			}
		}
		meanErr /= m_aJoints.Count();
		twistErr /= m_aJoints.Count();
		foreach (ARAG_RagBody b : m_aBodies)
		{
			meanSpin += b.m_vOmega.Length();
			// kinetic energy: translation + rotation (rotation as a rough 0.01 kg m2 per kg of body)
			energy += 0.5 * b.m_fMass * (b.m_vVel.LengthSq() + 0.01 * b.m_vOmega.LengthSq());
		}
		meanSpin /= Math.Max(m_aBodies.Count(), 1);
		return true;
	}
	protected static bool s_bArmsBuildLogged;

	//! The same lever arms in the BUILD pose (symmetric, before he is moved into the soldier's stance): L and R
	//! must match here - if they do, any L / R difference later comes from the stance, not the muscles
	protected void LogMuscleArmsBuildPose()
	{
		if (s_bArmsBuildLogged)
			return;
		s_bArmsBuildLogged = true;
		string msg = "";
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			if (mu.m_aDistalB.Count() != mu.m_aJoints.Count())
				continue;
			vector ma[4];
			vector mb[4];
			m_aBodies[mu.m_iBodyA].m_Ent.GetWorldTransform(ma);
			m_aBodies[mu.m_iBodyB].m_Ent.GetWorldTransform(mb);
			vector wA = ma[3] + FromFrame(mu.m_vLocalA, ma[0], ma[1], ma[2]);
			vector wB = mb[3] + FromFrame(mu.m_vLocalB, mb[0], mb[1], mb[2]);
			vector u = wB - wA;
			if (u.LengthSq() < 0.000001)
				continue;
			u.Normalize();
			string part = "";
			for (int k = 0; k < mu.m_aJoints.Count(); k++)
			{
				ARAG_RagJoint jt = m_aJoints[mu.m_aJoints[k]];
				if (!jt.m_sName.StartsWith("hip") && !jt.m_sName.StartsWith("knee"))
					continue;
				vector pm[4];
				m_aBodies[jt.m_iParent].m_Ent.GetWorldTransform(pm);
				vector piv = pm[3] + FromFrame(jt.m_vPivotLocal, pm[0], pm[1], pm[2]);
				vector jx = FromFrame(jt.m_vJx, pm[0], pm[1], pm[2]);
				vector tq;
				if (mu.m_aDistalB[k])
					tq = Cross(wB - piv, -u);
				else
					tq = Cross(wA - piv, u);
				float arm = vector.Dot(tq, jx) * jt.m_fFlexSign;
				part += string.Format(" %1 %2 cm", jt.m_sName, Math.Round(arm * 1000) * 0.1);
			}
			if (part != "")
				msg += " | " + mu.m_sName + ":" + part;
		}
		ARAG_Log.V("[ActiveRagdoll][rag] MUSCLE CHECK in the BUILD pose (symmetric; L and R should match, + bends, - straightens)" + msg, LogLevel.WARNING);
	}

	//! The soldier's stance he starts every episode from: hip / knee angles, L vs R
	protected void LogStartPose()
	{
		string msg = "";
		array<string> names = {"spineLow", "hipL", "hipR", "kneeL", "kneeR"};
		foreach (string jn : names)
		{
			ARAG_RagJoint j = FindJointByName(jn);
			if (j)
				msg += string.Format(" | %1 flex %2 abd %3 twist %4", jn, Math.Round(j.Flex()), Math.Round(j.Abd()), Math.Round(j.Twist()));
		}
		ARAG_Log.V("[ActiveRagdoll][rag] START POSE (deg; the soldier's stance every episode starts from)" + msg, LogLevel.WARNING);
	}

	//! MUSCLE CHECK (once per session): every leg / trunk muscle's measured lever arm (BOTH sides: L and R must
	//! match - a mirror mistake would make him lopsided) at the hip and knee
	//! it crosses, in cm per unit pull, SIGNED as the joint reads it: + = bends it (flexion), - = straightens it.
	//! Taken from the live geometry the torques are actually applied with.
	protected void LogLegMuscleArms()
	{
		string msg = "";
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			if (mu.m_aDistalB.Count() != mu.m_aJoints.Count())
				continue;
			vector u = mu.m_vWorldB - mu.m_vWorldA;
			if (u.LengthSq() < 0.000001)
				continue;
			u.Normalize();
			string part = "";
			for (int k = 0; k < mu.m_aJoints.Count(); k++)
			{
				ARAG_RagJoint jt = m_aJoints[mu.m_aJoints[k]];
				if (!jt.m_sName.StartsWith("hip") && !jt.m_sName.StartsWith("knee"))
					continue;
				ARAG_RagBody jp = m_aBodies[jt.m_iParent];
				vector piv = jp.m_vPos + FromFrame(jt.m_vPivotLocal, jp.m_vAx0, jp.m_vAx1, jp.m_vAx2);
				vector jx = FromFrame(jt.m_vJx, jp.m_vAx0, jp.m_vAx1, jp.m_vAx2);
				vector tq;
				if (mu.m_aDistalB[k])
					tq = Cross(mu.m_vWorldB - piv, -u);
				else
					tq = Cross(mu.m_vWorldA - piv, u);
				float arm = vector.Dot(tq, jx) * jt.m_fFlexSign;
				string what = "bends";
				if (arm < 0)
					what = "straightens";
				part += string.Format(" %1 %2 cm (%3)", jt.m_sName, Math.Round(arm * 1000) * 0.1, what);
			}
			if (part != "")
				msg += " | " + mu.m_sName + ":" + part;
		}
		ARAG_Log.V("[ActiveRagdoll][rag] MUSCLE CHECK, lever arm per unit pull (+ bends the joint, - straightens it)" + msg, LogLevel.WARNING);
	}

	protected void ApplyAssist(float dt)
	{
		if (m_fAssistT < 0 || m_iStage < 2 || !m_bBuilt)
			return;
		int ids[2];
		ids[0] = FindBody("pelvis");
		ids[1] = FindBody("chest");
		if (ids[0] < 0 || ids[1] < 0)
		{
			m_fAssistT = -1;
			return;
		}
		if (!m_bAssistTarget)
		{
			for (int k = 0; k < 2; k++)
			{
				ARAG_RagBody tb = m_aBodies[ids[k]];
				m_vAsPos[k] = tb.m_vPos;
				m_vAsX[k] = tb.m_vAx0;
				m_vAsY[k] = tb.m_vAx1;
				m_vAsZ[k] = tb.m_vAx2;
			}
			m_bAssistTarget = true;
		}
		float w = 1;
		if (m_fAssistT > m_fAssistHold)
			w = 1 - (m_fAssistT - m_fAssistHold) / m_fAssistFade;
		m_fAssistT += dt;
		if (w <= 0)
		{
			m_fAssistT = -1;
			return;
		}
		// weight above the legs, split pelvis 60 % / chest 40 %
		float upper = 0;
		foreach (ARAG_RagBody ub : m_aBodies)
		{
			if (!ub.m_sName.StartsWith("thigh") && !ub.m_sName.StartsWith("shin") && !ub.m_sName.StartsWith("foot"))
				upper += ub.m_fMass;
		}
		vector g = PhysicsWorld.GetGravity(this);
		for (int i = 0; i < 2; i++)
		{
			ARAG_RagBody b = m_aBodies[ids[i]];
			if (!b.m_Ent)
				continue;
			Physics ph = b.m_Ent.GetPhysics();
			if (!ph)
				continue;
			float share = 0.6;
			if (i == 1)
				share = 0.4;
			vector off = m_vAsPos[i] - b.m_vPos;
			float dy = off[1];
			off[1] = 0;
			vector vel = b.m_vVel;
			float vy = vel[1];
			vel[1] = 0;
			vector f = off * ASSIST_K - vel * ASSIST_C;
			float fl = f.Length();
			if (fl > 400)
				f = f * (400 / fl);
			// HEIGHT: a closed loop toward the start height that only ever pushes up, at most this body's
			// share of the weight above the legs - it can hold him up, never lift him (no open-loop force)
			float up = Math.Clamp(dy * ASSIST_KV - vy * ASSIST_CV, 0, upper * share * g.Length());
			// lab "plant": the harness still holds him in place and upright, but a.lift < 1 leaves that much
			// of his weight on the feet (a.lift 0 = the legs carry all of it) - loads the soles without a net
			up = up * ARAG_LabTuning.Get("a.lift", 1);
			f[1] = up;
			f = f * w;
			if (!m_bAssistWarned && dy < -0.2)
			{
				m_bAssistWarned = true;
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] ASSIST: %2 is %3 m ABOVE its start height (up force %4 N) - check gravity / forces", m_sTag, b.m_sName, -dy, up), LogLevel.WARNING);
			}
			ph.ApplyForce(f);
			vector rotErr = (Cross(b.m_vAx0, m_vAsX[i]) + Cross(b.m_vAx1, m_vAsY[i]) + Cross(b.m_vAx2, m_vAsZ[i])) * 0.5;
			vector tq = rotErr * ASSIST_KR - b.m_vOmega * ASSIST_CR;
			float tl = tq.Length();
			if (tl > 100)
				tq = tq * (100 / tl);
			tq = tq * w;
			ph.ApplyTorque(tq);
			b.m_vOurForce = b.m_vOurForce + f;
			b.m_vOurTorque = b.m_vOurTorque + tq;
		}
	}

	//! Remember every body's transform (the episode start pose)
	protected ref array<vector> m_aBuildPose = {};	//!< every body's transform as built (symmetric, upright, feet on his ground)

	protected bool CaptureBuildPose()
	{
		m_aBuildPose.Clear();
		foreach (ARAG_RagBody b : m_aBodies)
		{
			vector mat[4];
			Math3D.MatrixIdentity4(mat);
			if (b.m_Ent)
				b.m_Ent.GetWorldTransform(mat);
			for (int r = 0; r < 4; r++)
				m_aBuildPose.Insert(mat[r]);
		}
		return true;
	}

	//! SYMMETRIC START: after the skin is bound in his animated pose, every body goes back to the BUILD pose -
	//! upright, left / right mirrored, every joint at its neutral, feet flat on his ground, at rest. (The idle
	//! animation's stance was lopsided, ~6 cm off our joints, and at 0 g a joint could start past its limit.)
	//! The skin follows the bodies, so he simply stands straight. Always true (it never fails the take-over).
	protected bool RestoreBuildPose()
	{
		if (!m_bSymmetricStart || m_aBuildPose.Count() != m_aBodies.Count() * 4)
			return true;
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			ARAG_RagBody b = m_aBodies[i];
			if (!b.m_Ent)
				continue;
			vector mat[4];
			for (int r = 0; r < 4; r++)
				mat[r] = m_aBuildPose[i * 4 + r];
			b.m_Ent.SetWorldTransform(mat);
			Physics ph = b.m_Ent.GetPhysics();
			if (ph)
			{
				ph.SetVelocity(vector.Zero);
				ph.SetAngularVelocity(vector.Zero);
			}
			b.m_vAx0 = mat[0];
			b.m_vAx1 = mat[1];
			b.m_vAx2 = mat[2];
			b.m_vPos = mat[3];
			b.m_vVel = vector.Zero;
			b.m_vOmega = vector.Zero;
			b.m_bPrevValid = false;
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] SYMMETRIC START: back in the build pose (upright, mirrored, joints neutral, at rest)", m_sTag), LogLevel.WARNING);
		return true;
	}

	bool TakeSnapshot()
	{
		if (!IsReady())
			return false;
		m_aSnap.Clear();
		foreach (ARAG_RagBody b : m_aBodies)
		{
			vector mat[4];
			Math3D.MatrixIdentity4(mat);
			if (b.m_Ent)
				b.m_Ent.GetWorldTransform(mat);
			for (int r = 0; r < 4; r++)
				m_aSnap.Insert(mat[r]);
		}
		return true;
	}

	//! EPISODE RESET: every body back to the snapshot, at rest; muscles, joint histories and the behaviour
	//! restart (its transition blends in from the snapshot pose)
	//! SHOVE: push body (by name) with a steady world force for duration s (an impulse of force x duration)
	bool Shove(string bodyName, vector force, float duration)
	{
		int bi = FindBody(bodyName);
		if (bi < 0 || duration <= 0)
			return false;
		m_iShoveBody = bi;
		m_vShoveF = force;
		m_fShoveLeft = duration;
		return true;
	}

	float TotalMass()
	{
		float M = 0;
		foreach (ARAG_RagBody b : m_aBodies)
			M += b.m_fMass;
		return M;
	}

	protected void ApplyShove(float dt)
	{
		if (m_fShoveLeft <= 0 || m_iShoveBody < 0 || m_iShoveBody >= m_aBodies.Count())
			return;
		ARAG_RagBody b = m_aBodies[m_iShoveBody];
		if (b.m_Ent)
		{
			Physics ph = b.m_Ent.GetPhysics();
			if (ph)
			{
				// the last step of the push only carries its share of the time
				float part = Math.Clamp(m_fShoveLeft / Math.Max(dt, 0.0001), 0, 1);
				ph.ApplyForce(m_vShoveF * part);
			}
		}
		m_fShoveLeft -= dt;
	}

	bool ResetToSnapshot()
	{
		m_fShoveLeft = 0;
		if (!IsReady() || m_aSnap.Count() != m_aBodies.Count() * 4)
			return false;
		// glued feet let go first (a joint to the old landing spot would drag them back)
		foreach (ARAG_RagBody gb : m_aBodies)
		{
			gb.m_bGlued = false;
			ReleaseGlueJoint(gb);
		}
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			ARAG_RagBody b = m_aBodies[i];
			if (!b.m_Ent)
				continue;
			vector mat[4];
			for (int r = 0; r < 4; r++)
				mat[r] = m_aSnap[i * 4 + r];
			b.m_Ent.SetWorldTransform(mat);
			Physics ph = b.m_Ent.GetPhysics();
			if (ph)
			{
				ph.SetVelocity(vector.Zero);
				ph.SetAngularVelocity(vector.Zero);
			}
			// the sampled state too, so a controller reading it before the next physics step sees the reset
			b.m_vAx0 = mat[0];
			b.m_vAx1 = mat[1];
			b.m_vAx2 = mat[2];
			b.m_vPos = mat[3];
			b.m_vVel = vector.Zero;
			b.m_vOmega = vector.Zero;
			b.m_bPrevValid = false;
			b.m_bPendJump = false;
		}
		foreach (ARAG_Muscle mu : m_aMuscles)
			mu.ResetState();
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			j.m_vPrevRelW = vector.Zero;
			j.m_vBounceArm = vector.Zero;
		}
		SetBehavior(m_Behavior);
		return true;
	}

	//------------------------------------------------------------------------------------------------
	// RANDOM START STANCE (balance training): the snapshot pose re-posed by our own joint kinematics -
	// knees bent, hips flexed, spine bent forward - then solved so it is a STANDING pose: the soles flat
	// (ankles, or on the 11-body without ankles the hips, set so the sole body is as level as in the build
	// pose), the whole body pitched about the pelvis so the centre of mass sits over the feet as it does in
	// the build pose, and moved so the soles are exactly where they were (on his ground). At rest.
	//------------------------------------------------------------------------------------------------
	static int s_iStanceLogs;
	static int s_iStartVelLogs;

	//! START VELOCITY (balance training, instead of a shove): every body gets a HORIZONTAL velocity along
	//! angleDeg in his heading frame (0 = his right, 90 = forward), scaled by its height above the soles so
	//! the feet start still and the centre of mass moves at comSpeed - he starts already tipping that way.
	//! No vertical velocity, no spin. Call right after the reset.
	bool SetStartVelocity(float angleDeg, float comSpeed)
	{
		int ip = FindBody("pelvis");
		int fl = FindBody("footL");
		int fr = FindBody("footR");
		if (ip < 0 || fl < 0 || fr < 0)
			return false;
		vector right = m_aBodies[ip].m_vAx0;
		right[1] = 0;
		if (right.LengthSq() < 0.0001)
			return false;
		right.Normalize();
		vector fwd = Cross(right, vector.Up);
		float a = angleDeg * Math.DEG2RAD;
		vector dir = right * Math.Cos(a) + fwd * Math.Sin(a);
		vector sL = FootPos(fl);
		vector sR = FootPos(fr);
		float soleY = 0.5 * (sL[1] + sR[1]);
		float M = 0;
		float comY = 0;
		foreach (ARAG_RagBody cb : m_aBodies)
		{
			M += cb.m_fMass;
			comY += cb.m_vPos[1] * cb.m_fMass;
		}
		float hc = Math.Max(comY / Math.Max(M, 0.001) - soleY, 0.2);
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			float h = Math.Max(b.m_vPos[1] - soleY, 0);
			vector v = dir * (comSpeed * h / hc);
			Physics ph = b.m_Ent.GetPhysics();
			if (ph)
				ph.SetVelocity(v);
			b.m_vVel = v;
		}
		if (s_iStartVelLogs < 3)
		{
			s_iStartVelLogs++;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] START VELOCITY: %2 m/s at the centre of mass (%3 cm up), toward %4 deg (0 = his right, 90 = forward); feet still, head ~%5 m/s",
				m_sTag, Math.Round(comSpeed * 100) * 0.01, Math.Round(hc * 100), Math.Round(angleDeg), Math.Round(comSpeed * 1.7 / hc * 100) * 0.01), LogLevel.WARNING);
		}
		return true;
	}

	protected int JointIndex(string name)
	{
		for (int i = 0; i < m_aJoints.Count(); i++)
		{
			if (m_aJoints[i].m_sName == name)
				return i;
		}
		return -1;
	}

	//! rigid transforms as 4 vectors (x, y, z axes, origin): a * b, inv(a) * b
	protected static void TfMul(vector a0, vector a1, vector a2, vector ao, vector b0, vector b1, vector b2, vector bo, out vector r0, out vector r1, out vector r2, out vector ro)
	{
		r0 = FromFrame(b0, a0, a1, a2);
		r1 = FromFrame(b1, a0, a1, a2);
		r2 = FromFrame(b2, a0, a1, a2);
		ro = ao + FromFrame(bo, a0, a1, a2);
	}

	protected static void TfInvMul(vector a0, vector a1, vector a2, vector ao, vector b0, vector b1, vector b2, vector bo, out vector r0, out vector r1, out vector r2, out vector ro)
	{
		r0 = ToFrame(b0, a0, a1, a2);
		r1 = ToFrame(b1, a0, a1, a2);
		r2 = ToFrame(b2, a0, a1, a2);
		ro = ToFrame(bo - ao, a0, a1, a2);
	}

	protected vector SolePoint(int bi, vector m0, vector m1, vector m2, vector mo)
	{
		ARAG_RagBody b = m_aBodies[bi];
		if (!b.m_bHasSole)
			return mo;
		vector c = (b.m_vSoleA + b.m_vSoleB) * 0.5;
		return mo + m0 * c[0] + m1 * c[1] + m2 * c[2];
	}

	// per-reset working data
	protected ref array<vector> m_aStBk = {};		//!< per body: inv(K0) * inv(Wp0) * W0 (the real body in its kinematic frame)
	protected ref array<vector> m_aStOut = {};		//!< per body: the posed world transform
	protected vector m_vStWp[4];
	protected vector m_vStSoleMid0;
	protected vector m_vStComOff0;					//!< build pose: centre of mass minus sole midpoint (horizontal)
	protected vector m_vStFwd;
	protected vector m_vStSide;
	protected vector m_vStAxis;						//!< pitch axis (pelvis frame): the hip's flex axis
	protected vector m_vStSoleAx0;					//!< build pose: the sole body's long axis (world)
	protected int m_iStSole;
	protected int m_iStFootL;
	protected int m_iStFootR;

	//! Poses every body (into m_aStOut) for these joint angles and pelvis pitch (rad); returns the forward
	//! error of the centre of mass vs the build pose (m); soleErr = sole body pitch vs the build pose (rad)
	protected float StanceEval(array<vector> angles, float pitch, out float soleErr)
	{
		array<vector> pose = {};
		PoseFrames(angles, pose);
		int n = m_aBodies.Count();
		m_aStOut.Clear();
		for (int i = 0; i < n; i++)
		{
			vector k0 = Rodrigues(pose[i * 4], m_vStAxis, pitch);
			vector k1 = Rodrigues(pose[i * 4 + 1], m_vStAxis, pitch);
			vector k2 = Rodrigues(pose[i * 4 + 2], m_vStAxis, pitch);
			vector ko = Rodrigues(pose[i * 4 + 3], m_vStAxis, pitch);
			vector t0;
			vector t1;
			vector t2;
			vector to;
			TfMul(k0, k1, k2, ko, m_aStBk[i * 4], m_aStBk[i * 4 + 1], m_aStBk[i * 4 + 2], m_aStBk[i * 4 + 3], t0, t1, t2, to);
			vector w0;
			vector w1;
			vector w2;
			vector wo;
			TfMul(m_vStWp[0], m_vStWp[1], m_vStWp[2], m_vStWp[3], t0, t1, t2, to, w0, w1, w2, wo);
			m_aStOut.Insert(w0);
			m_aStOut.Insert(w1);
			m_aStOut.Insert(w2);
			m_aStOut.Insert(wo);
		}
		// soles back where they were
		vector sl = SolePoint(m_iStFootL, m_aStOut[m_iStFootL * 4], m_aStOut[m_iStFootL * 4 + 1], m_aStOut[m_iStFootL * 4 + 2], m_aStOut[m_iStFootL * 4 + 3]);
		vector sr = SolePoint(m_iStFootR, m_aStOut[m_iStFootR * 4], m_aStOut[m_iStFootR * 4 + 1], m_aStOut[m_iStFootR * 4 + 2], m_aStOut[m_iStFootR * 4 + 3]);
		vector shift = m_vStSoleMid0 - (sl + sr) * 0.5;
		float M = 0;
		vector com = vector.Zero;
		for (int b = 0; b < n; b++)
		{
			m_aStOut[b * 4 + 3] = m_aStOut[b * 4 + 3] + shift;
			M += m_aBodies[b].m_fMass;
			com = com + m_aStOut[b * 4 + 3] * m_aBodies[b].m_fMass;
		}
		com = com * (1 / Math.Max(M, 0.001));
		vector off = com - m_vStSoleMid0 - m_vStComOff0;
		// sole body pitch: its long axis vs the build pose's, about his side axis
		vector ax = m_aStOut[m_iStSole * 4 + 1];
		soleErr = vector.Dot(Cross(m_vStSoleAx0, ax), m_vStSide);
		return vector.Dot(off, m_vStFwd);
	}

	//! Inner solve: the flat-sole joint (ankles, or hips without ankles) so the sole body is level
	protected float StanceSolveSole(array<vector> angles, array<int> soleJ, float pitch, float v0, float lo, float hi, out float fwdErr)
	{
		float v = v0;
		float e;
		for (int it = 0; it < 3; it++)
		{
			foreach (int sj : soleJ)
				angles[sj] = Vector(v, angles[sj][1], angles[sj][2]);
			fwdErr = StanceEval(angles, pitch, e);
			float dv = 5;
			foreach (int sj2 : soleJ)
				angles[sj2] = Vector(v + dv, angles[sj2][1], angles[sj2][2]);
			float e2;
			StanceEval(angles, pitch, e2);
			float slope = (e2 - e) / dv;
			if (Math.AbsFloat(slope) < 0.000001)
				break;
			v = Math.Clamp(v - e / slope, lo, hi);
		}
		foreach (int sj3 : soleJ)
			angles[sj3] = Vector(v, angles[sj3][1], angles[sj3][2]);
		fwdErr = StanceEval(angles, pitch, e);
		return v;
	}

	//! Episode reset into a random STANDING stance: knee bend (deg), hip flex as a share of it (ankle bodies;
	//! the 11-body solves its hips), spine forward bend (deg). False = plain snapshot reset.
	bool ResetToRandomStance(float knee, float hipShare, float spine)
	{
		if (!ResetToSnapshot())
			return false;
		int n = m_aBodies.Count();
		int ip = FindBody("pelvis");
		m_iStFootL = FindBody("footL");
		m_iStFootR = FindBody("footR");
		int jHipL = JointIndex("hipL");
		int jHipR = JointIndex("hipR");
		int jKneeL = JointIndex("kneeL");
		int jKneeR = JointIndex("kneeR");
		int jAnkL = JointIndex("ankleL");
		int jAnkR = JointIndex("ankleR");
		int jSpine = JointIndex("spineLow");
		if (ip < 0 || m_iStFootL < 0 || m_iStFootR < 0 || jHipL < 0 || jHipR < 0 || jKneeL < 0 || jKneeR < 0)
			return true;
		m_iStSole = m_iStFootL;
		// build pose (= the snapshot, just restored) and its kinematic twin
		for (int r = 0; r < 4; r++)
			m_vStWp[r] = m_aSnap[ip * 4 + r];
		array<vector> zeros = {};
		for (int z = 0; z < m_aJoints.Count(); z++)
			zeros.Insert(vector.Zero);
		array<vector> pose0 = {};
		PoseFrames(zeros, pose0);
		m_aStBk.Clear();
		float M = 0;
		vector com0 = vector.Zero;
		for (int i = 0; i < n; i++)
		{
			vector q0;
			vector q1;
			vector q2;
			vector qo;
			// body in the pelvis frame, then in its own kinematic frame
			TfInvMul(m_vStWp[0], m_vStWp[1], m_vStWp[2], m_vStWp[3], m_aSnap[i * 4], m_aSnap[i * 4 + 1], m_aSnap[i * 4 + 2], m_aSnap[i * 4 + 3], q0, q1, q2, qo);
			vector b0;
			vector b1;
			vector b2;
			vector bo;
			TfInvMul(pose0[i * 4], pose0[i * 4 + 1], pose0[i * 4 + 2], pose0[i * 4 + 3], q0, q1, q2, qo, b0, b1, b2, bo);
			m_aStBk.Insert(b0);
			m_aStBk.Insert(b1);
			m_aStBk.Insert(b2);
			m_aStBk.Insert(bo);
			M += m_aBodies[i].m_fMass;
			com0 = com0 + m_aSnap[i * 4 + 3] * m_aBodies[i].m_fMass;
		}
		com0 = com0 * (1 / Math.Max(M, 0.001));
		vector sl0 = SolePoint(m_iStFootL, m_aSnap[m_iStFootL * 4], m_aSnap[m_iStFootL * 4 + 1], m_aSnap[m_iStFootL * 4 + 2], m_aSnap[m_iStFootL * 4 + 3]);
		vector sr0 = SolePoint(m_iStFootR, m_aSnap[m_iStFootR * 4], m_aSnap[m_iStFootR * 4 + 1], m_aSnap[m_iStFootR * 4 + 2], m_aSnap[m_iStFootR * 4 + 3]);
		m_vStSoleMid0 = (sl0 + sr0) * 0.5;
		m_vStComOff0 = com0 - m_vStSoleMid0;
		m_vStComOff0[1] = 0;
		m_vStFwd = m_vBuildFwd;
		m_vStFwd[1] = 0;
		if (m_vStFwd.LengthSq() < 0.0001)
			m_vStFwd = vector.Forward;
		m_vStFwd.Normalize();
		m_vStSide = Cross(vector.Up, m_vStFwd);
		m_vStAxis = m_aJoints[jHipL].m_vJx;	// flex axis, in the pelvis (its parent's) frame
		m_vStSoleAx0 = m_aSnap[m_iStSole * 4 + 1];

		// the chosen angles; the flat-sole joint is solved
		array<vector> angles = {};
		for (int a = 0; a < m_aJoints.Count(); a++)
			angles.Insert(vector.Zero);
		angles[jKneeL] = Vector(knee, 0, 0);
		angles[jKneeR] = Vector(knee, 0, 0);
		float hip = knee * hipShare;
		angles[jHipL] = Vector(hip, 0, 0);
		angles[jHipR] = Vector(hip, 0, 0);
		if (jSpine >= 0)
			angles[jSpine] = Vector(spine, 0, 0);
		array<int> soleJ = {};
		float lo = -40;
		float hi = 20;
		float v0 = 0;
		bool ankles = jAnkL >= 0 && jAnkR >= 0;
		if (ankles)
		{
			soleJ.Insert(jAnkL);
			soleJ.Insert(jAnkR);
		}
		else
		{
			soleJ.Insert(jHipL);
			soleJ.Insert(jHipR);
			lo = -15;
			hi = 100;
			v0 = hip;
		}

		// outer solve: the pelvis pitch that puts the centre of mass over the feet (bisection on +-35 deg)
		float pLo = -35 * Math.DEG2RAD;
		float pHi = 35 * Math.DEG2RAD;
		float fLo;
		float fHi;
		float sv = StanceSolveSole(angles, soleJ, pLo, v0, lo, hi, fLo);
		sv = StanceSolveSole(angles, soleJ, pHi, v0, lo, hi, fHi);
		float pitch = 0;
		float fErr;
		if (fLo * fHi > 0)
		{
			// no crossing: the end that's closer
			pitch = pLo;
			if (Math.AbsFloat(fHi) < Math.AbsFloat(fLo))
				pitch = pHi;
		}
		else
		{
			for (int it = 0; it < 14; it++)
			{
				float mid = (pLo + pHi) * 0.5;
				float fMid;
				sv = StanceSolveSole(angles, soleJ, mid, v0, lo, hi, fMid);
				if (fMid * fLo > 0)
				{
					pLo = mid;
					fLo = fMid;
				}
				else
					pHi = mid;
			}
			pitch = (pLo + pHi) * 0.5;
		}
		sv = StanceSolveSole(angles, soleJ, pitch, v0, lo, hi, fErr);
		float soleErr;
		fErr = StanceEval(angles, pitch, soleErr);

		// apply, at rest
		for (int bi = 0; bi < n; bi++)
		{
			ARAG_RagBody b = m_aBodies[bi];
			if (!b.m_Ent)
				continue;
			vector mat[4];
			for (int r2 = 0; r2 < 4; r2++)
				mat[r2] = m_aStOut[bi * 4 + r2];
			b.m_Ent.SetWorldTransform(mat);
			Physics ph = b.m_Ent.GetPhysics();
			if (ph)
			{
				ph.SetVelocity(vector.Zero);
				ph.SetAngularVelocity(vector.Zero);
			}
			b.m_vAx0 = mat[0];
			b.m_vAx1 = mat[1];
			b.m_vAx2 = mat[2];
			b.m_vPos = mat[3];
			b.m_vVel = vector.Zero;
			b.m_vOmega = vector.Zero;
			b.m_bPrevValid = false;
		}
		if (s_iStanceLogs < 6)
		{
			s_iStanceLogs++;
			string solved = "ankles";
			if (!ankles)
				solved = "hips";
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] RANDOM STANCE: knees %2 deg, hips %3, spine %4, body pitched %5 deg; %6 set to %7 deg for flat soles (left %8 deg off) | centre of mass %9 cm off its build-pose spot",
				m_sTag, Math.Round(knee), Math.Round(angles[jHipL][0]), Math.Round(spine), Math.Round(pitch * Math.RAD2DEG * 10) * 0.1, solved, Math.Round(sv), Math.Round(soleErr * Math.RAD2DEG * 10) * 0.1, Math.Round(fErr * 1000) * 0.1), LogLevel.WARNING);
		}
		return true;
	}

	protected int FindBody(string name)
	{
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			if (m_aBodies[i].m_sName == name)
				return i;
		}
		if (!m_bSimpleBody)
			return -1;
		string alias = SimpleAlias(name);
		if (alias == name)
			return -1;
		for (int k = 0; k < m_aBodies.Count(); k++)
		{
			if (m_aBodies[k].m_sName == alias)
				return k;
		}
		return -1;
	}

	//! 11 BODIES: the body a 20-body name became part of (spine / clavicle -> chest, neck -> head, hand ->
	//! forearm, foot -> shin)
	static string SimpleAlias(string name)
	{
		string t = "";
		string n = name;
		if (n.EndsWith("L") || n.EndsWith("R"))
		{
			t = n.Substring(n.Length() - 1, 1);
			n = n.Substring(0, n.Length() - 1);
		}
		if (n == "spineLow" || n == "spineHigh")
			return "chest";
		if (n == "neck")
			return "head";
		if (n == "clavicle")
			return "chest";
		if (n == "hand")
			return "foreArm" + t;
		if (n == "foot")
			return "shin" + t;
		return name;
	}

	protected void AddJoint(string name, string parent, string child, int side, int group,
		float flexMin, float flexMax, float abdMin, float abdMax, float twistMin, float twistMax,
		float stiffness, float damping, float maxTorque, float flexSign)
	{
		int pi = FindBody(parent);
		int ci = FindBody(child);
		if (pi < 0 || ci < 0)
		{
			ARAG_Log.V("[ActiveRagdoll][rag] joint skipped (missing body): " + name, LogLevel.ERROR);
			return;
		}
		ARAG_RagBody pb = m_aBodies[pi];
		ARAG_RagBody cb = m_aBodies[ci];

		ARAG_RagJoint j = new ARAG_RagJoint();
		j.m_sName = name;
		j.m_iParent = pi;
		j.m_iChild = ci;
		j.m_iSide = side;
		j.m_iGroup = group;
		j.m_fFlexMin = flexMin;
		j.m_fFlexMax = flexMax;
		j.m_fAbdMin = abdMin;
		j.m_fAbdMax = abdMax;
		j.m_fTwistMin = twistMin;
		j.m_fTwistMax = twistMax;
		j.m_fSoftMargin = 10;
		j.m_fSpringK = 4 * stiffness;
		j.m_fStiffness = stiffness;
		j.m_fDamping = damping;
		j.m_fMaxTorque = maxTorque;
		j.m_fFlexSign = flexSign;
		j.m_bExactAbd = m_bExactAbdNext;
		j.m_bPassiveSpring = m_bPassiveSpringNext;
		// raw +Z swings a hanging limb toward -x: abduction for the LEFT side
		j.m_fAbdSign = 1;
		if (side > 0)
			j.m_fAbdSign = -1;
		m_aJoints.Insert(j);

		// joint frame = child body frame at build, at the child's start point
		vector pMat[4];
		vector cMat[4];
		pb.m_Ent.GetWorldTransform(pMat);
		cb.m_Ent.GetWorldTransform(cMat);
		vector jMat[4];
		jMat[0] = cMat[0];
		jMat[1] = cMat[1];
		jMat[2] = cMat[2];
		jMat[3] = cb.m_vA;

		// rest axes and pivot in the parent's frame
		j.m_vJx = ToFrame(cMat[0], pMat[0], pMat[1], pMat[2]);
		j.m_vJy = ToFrame(cMat[1], pMat[0], pMat[1], pMat[2]);
		j.m_vJz = ToFrame(cMat[2], pMat[0], pMat[1], pMat[2]);
		j.m_vPivotLocal = ToFrame(cb.m_vA - pMat[3], pMat[0], pMat[1], pMat[2]);

		vector jm1[4];
		vector jm2[4];
		Math3D.MatrixInvMultiply4(pMat, jMat, jm1);
		Math3D.MatrixInvMultiply4(cMat, jMat, jm2);
		Physics6DOFSpringJoint dof = PhysicsJoint.Create6DOFSpring(pb.m_Ent, cb.m_Ent, jm1, jm2, !m_bJointCollides, -1);
		if (m_bJointCollides)
		{
			vector pa0;
			vector pa1;
			vector ca0;
			vector ca1;
			CapsuleWorld(pb, pa0, pa1);
			CapsuleWorld(cb, ca0, ca1);
			float jGap = SegmentDistance(pa0, pa1, ca0, ca1) - BodyRadius(pb) - BodyRadius(cb);
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] joint %2: %3 and %4 COLLIDE (gap at build %5 cm; below 0 = they start inside each other)", m_sTag, name, pb.m_sName, cb.m_sName, Math.Round(jGap * 1000) * 0.1), LogLevel.WARNING);
		}
		if (!dof)
		{
			ARAG_Log.V("[ActiveRagdoll][rag] Create6DOF failed: " + name, LogLevel.ERROR);
			return;
		}
		j.m_Joint = dof;
		j.m_Spring = dof;
		if (j.m_bPassiveSpring)
		{
			ApplyPassiveSpring(j);
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] SPRUNG ANKLE %2: sideways engine spring %3 N m/rad, damping %4 (K x D %5), +-%7 deg | toes up / down by MUSCLES, %6 deg | twist locked",
				m_sTag, name, m_fAnkleSpringK, m_fAnkleSpringD, m_fAnkleSpringK * m_fAnkleSpringD, string.Format("%1..%2", ANKLE_FLEX_MIN, ANKLE_FLEX_MAX), ANKLE_ABD), LogLevel.WARNING);
		}

		// engine (hard) limits on the angular axes: 3 = X flex, 4 = Y twist (+/-90 max), 5 = Z abd
		float xLo;
		float xHi;
		float yLo;
		float yHi;
		float zLo;
		float zHi;
		RawRange(twistMin, twistMax, j.m_fTwistSign, yLo, yHi);
		// SIDEWAYS exact on joints that ask for it (the 11-body shoulder: +-130 let the arm swing deep into the
		// chest); everywhere else symmetric +10 as before
		if (j.m_bExactAbd)
			RawRange(abdMin - FLEX_HARD_MARGIN, abdMax + FLEX_HARD_MARGIN, j.m_fAbdSign, zLo, zHi);
		else
			RawRange(abdMin, abdMax, j.m_fAbdSign, zLo, zHi);
		// FLEX (X) always exact (+margin): the engine itself stops knees / elbows bending backwards.
		// Our raw angles: +raw X swings the far end back (knee +1, elbow / hip -1). The ENGINE's 6DOF angles
		// have the opposite sign (tested in game: unflipped limits locked knees bending backwards), so the
		// ranges are mirrored by default (m_bFlipFlexLimits; exact twist/abduction limits are mirrored too).
		float fsign = j.m_fFlexSign;
		if (m_bFlipFlexLimits)
			fsign = -fsign;
		RawRange(flexMin - FLEX_HARD_MARGIN, flexMax + FLEX_HARD_MARGIN, fsign, xLo, xHi);
		if (!m_bExactEngineLimits)
		{
			float my = Math.Max(Math.AbsFloat(yLo), Math.AbsFloat(yHi)) + 10;
			yLo = -my;
			yHi = my;
			if (!j.m_bExactAbd)
			{
				float mz = Math.Max(Math.AbsFloat(zLo), Math.AbsFloat(zHi)) + 10;
				zLo = -mz;
				zHi = mz;
			}
		}
		// NEARLY-LOCKED AXES (range <= LOCK_RANGE deg, e.g. wrist / ankle / clavicle twist, knee / elbow
		// sideways): LOCKED in the engine - a held equality constraint, instead of hard stops a few degrees
		// apart that engage and release every step (the light hand / foot chattered between them)
		j.m_bLockTwist = twistMax - twistMin <= LOCK_RANGE;
		j.m_bLockAbd = abdMax - abdMin <= LOCK_RANGE;
		if (j.m_bLockTwist)
		{
			yLo = 0;
			yHi = 0;
		}
		if (j.m_bLockAbd)
		{
			zLo = 0;
			zHi = 0;
		}
		yLo = Math.Max(yLo, -85);
		yHi = Math.Min(yHi, 85);
		xLo = Math.Max(xLo, -179);
		xHi = Math.Min(xHi, 179);
		zLo = Math.Max(zLo, -179);
		zHi = Math.Min(zHi, 179);
		// engine convention: exact (asymmetric) ranges mirrored; symmetric ones are the same either way
		float eyLo = yLo;
		float eyHi = yHi;
		float ezLo = zLo;
		float ezHi = zHi;
		if (m_bFlipFlexLimits && m_bExactEngineLimits)
		{
			eyLo = -yHi;
			eyHi = -yLo;
		}
		if (m_bFlipFlexLimits && (m_bExactEngineLimits || j.m_bExactAbd))
		{
			ezLo = -zHi;
			ezHi = -zLo;
		}
		dof.SetLimit(3, xLo * Math.DEG2RAD, xHi * Math.DEG2RAD);
		dof.SetLimit(4, eyLo * Math.DEG2RAD, eyHi * Math.DEG2RAD);
		dof.SetLimit(5, ezLo * Math.DEG2RAD, ezHi * Math.DEG2RAD);

		// the same limits in OUR raw convention (for limit restitution)
		float ox;
		float oxh;
		RawRange(flexMin - FLEX_HARD_MARGIN, flexMax + FLEX_HARD_MARGIN, j.m_fFlexSign, ox, oxh);
		j.m_vLimLo = Vector(ox, yLo, zLo);
		j.m_vLimHi = Vector(oxh, yHi, zHi);
		j.m_vLim0Lo = j.m_vLimLo;
		j.m_vLim0Hi = j.m_vLimHi;
	}

	//! Engine flex limit (anatomical deg) with the engine's sign convention
	protected void SetFlexLimit(ARAG_RagJoint j, float lo, float hi)
	{
		if (!j.m_Spring)
			return;
		float fsign = j.m_fFlexSign;
		if (m_bFlipFlexLimits)
			fsign = -fsign;
		float xLo;
		float xHi;
		RawRange(lo, hi, fsign, xLo, xHi);
		xLo = Math.Max(xLo, -179);
		xHi = Math.Min(xHi, 179);
		j.m_Spring.SetLimit(3, xLo * Math.DEG2RAD, xHi * Math.DEG2RAD);
		float ox;
		float oxh;
		RawRange(lo, hi, j.m_fFlexSign, ox, oxh);
		vector llo = j.m_vLimLo;
		vector lhi = j.m_vLimHi;
		llo[0] = ox;
		lhi[0] = oxh;
		j.m_vLimLo = llo;
		j.m_vLimHi = lhi;
	}

	//! Twist (1) / sideways (2) engine limit in OUR raw convention (deg); converted for the engine
	protected void SetAxisLimit(ARAG_RagJoint j, int ax, float lo, float hi)
	{
		if (!j.m_Spring)
			return;
		float elo = lo;
		float ehi = hi;
		if (m_bFlipFlexLimits && (m_bExactEngineLimits || (ax == 2 && j.m_bExactAbd)))
		{
			elo = -hi;
			ehi = -lo;
		}
		if (ax == 1)
		{
			elo = Math.Max(elo, -85);
			ehi = Math.Min(ehi, 85);
		}
		else
		{
			elo = Math.Max(elo, -179);
			ehi = Math.Min(ehi, 179);
		}
		j.m_Spring.SetLimit(3 + ax, elo * Math.DEG2RAD, ehi * Math.DEG2RAD);
		vector llo = j.m_vLimLo;
		vector lhi = j.m_vLimHi;
		llo[ax] = lo;
		lhi[ax] = hi;
		j.m_vLimLo = llo;
		j.m_vLimHi = lhi;
	}

	//! Locked axes: symmetric range +-twistDeg / +-abdDeg (0 = locked again)
	protected void SetLockedAxes(ARAG_RagJoint j, float twistDeg, float abdDeg)
	{
		if (!j.m_Spring)
			return;
		if (j.m_bLockTwist)
		{
			j.m_Spring.SetLimit(4, -twistDeg * Math.DEG2RAD, twistDeg * Math.DEG2RAD);
			vector tlo = j.m_vLimLo;
			vector thi = j.m_vLimHi;
			tlo[1] = -twistDeg;
			thi[1] = twistDeg;
			j.m_vLimLo = tlo;
			j.m_vLimHi = thi;
		}
		if (j.m_bLockAbd)
		{
			j.m_Spring.SetLimit(5, -abdDeg * Math.DEG2RAD, abdDeg * Math.DEG2RAD);
			vector alo = j.m_vLimLo;
			vector ahi = j.m_vLimHi;
			alo[2] = -abdDeg;
			ahi[2] = abdDeg;
			j.m_vLimLo = alo;
			j.m_vLimHi = ahi;
		}
	}

	//! Widened flex limits back to normal once the joint is back inside its range
	protected void TightenWidenedLimits()
	{
		foreach (ARAG_RagJoint ja : m_aJoints)
		{
			if (!ja.m_bAxisWidened)
				continue;
			vector n0 = ja.m_vLim0Lo;
			vector n1 = ja.m_vLim0Hi;
			float tv = ja.m_fRawY * Math.RAD2DEG;
			float av = ja.m_fRawZ * Math.RAD2DEG;
			bool inT = ja.m_bLockTwist || (tv > n0[1] + 1 && tv < n1[1] - 1);
			bool inA = ja.m_bLockAbd || (av > n0[2] + 1 && av < n1[2] - 1);
			if (!inT || !inA)
				continue;
			if (!ja.m_bLockTwist)
				SetAxisLimit(ja, 1, n0[1], n1[1]);
			if (!ja.m_bLockAbd)
				SetAxisLimit(ja, 2, n0[2], n1[2]);
			ja.m_bAxisWidened = false;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] %2 back in range: twist / sideways limits tightened", m_sTag, ja.m_sName), LogLevel.WARNING);
		}
		foreach (ARAG_RagJoint jl : m_aJoints)
		{
			if (!jl.m_bLockWidened)
				continue;
			bool twOk = !jl.m_bLockTwist || Math.AbsFloat(jl.m_fRawY * Math.RAD2DEG) < 1.5;
			bool abOk = !jl.m_bLockAbd || Math.AbsFloat(jl.m_fRawZ * Math.RAD2DEG) < 1.5;
			if (!twOk || !abOk)
				continue;
			SetLockedAxes(jl, 0, 0);
			jl.m_bLockWidened = false;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] %2 back near zero: axis locked again", m_sTag, jl.m_sName), LogLevel.WARNING);
		}
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			if (!j.m_bFlexWidened)
				continue;
			float fl = j.Flex();
			if (fl < j.m_fFlexMin || fl > j.m_fFlexMax)
				continue;
			SetFlexLimit(j, j.m_fFlexMin - FLEX_HARD_MARGIN, j.m_fFlexMax + FLEX_HARD_MARGIN);
			j.m_bFlexWidened = false;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] %2 back in range: engine limit tightened", m_sTag, j.m_sName), LogLevel.WARNING);
		}
	}

	//! Anatomical range -> raw range (deg), sorted
	protected static void RawRange(float aMin, float aMax, float sign, out float lo, out float hi)
	{
		lo = aMin * sign;
		hi = aMax * sign;
		if (lo > hi)
		{
			float t = lo;
			lo = hi;
			hi = t;
		}
	}

	//------------------------------------------------------------------------------------------------
	// Stability: effective inertia per joint axis, gain caps, collision blockers
	//------------------------------------------------------------------------------------------------
	//! Body inertia about an axis through its centre (approximate shapes)
	protected float BodyInertia(ARAG_RagBody b, vector axisW)
	{
		vector mat[4];
		b.m_Ent.GetWorldTransform(mat);
		float c = Math.AbsFloat(vector.Dot(mat[1], axisW));	// alignment with the bone axis
		float L = b.m_fLength;
		if (b.m_iShape == 3 || b.m_iShape == 4)
		{
			// a capsule along its own axis (CapA -> CapB), not along the bone
			vector capL = b.m_vCapB - b.m_vCapA;
			vector capW = FromFrame(capL.Normalized(), mat[0], mat[1], mat[2]);
			float cc = Math.AbsFloat(vector.Dot(capW, axisW));
			float Lc = capL.Length() + 2 * b.m_fRadius;
			float axialC = 0.5 * b.m_fMass * b.m_fRadius * b.m_fRadius;
			float perpC = b.m_fMass * (Lc * Lc / 12 + b.m_fRadius * b.m_fRadius / 4);
			return axialC * cc * cc + perpC * (1 - cc * cc);
		}
		float axial;
		float perp;
		if (b.m_iShape == 1)
		{
			axial = b.m_fMass * (b.m_vBox[0] * b.m_vBox[0] + b.m_vBox[2] * b.m_vBox[2]) / 12;
			perp = b.m_fMass * (L * L + b.m_vBox[0] * b.m_vBox[0]) / 12;
		}
		else if (b.m_iShape == 2)
		{
			axial = 0.4 * b.m_fMass * b.m_fRadius * b.m_fRadius;
			perp = axial;
		}
		else
		{
			axial = 0.5 * b.m_fMass * b.m_fRadius * b.m_fRadius;
			perp = b.m_fMass * (L * L / 12 + b.m_fRadius * b.m_fRadius / 4);
		}
		return axial * c * c + perp * (1 - c * c);
	}

	//! True if body lies in the subtree that starts at root (root itself included)
	protected bool InSubtree(int body, int root)
	{
		int x = body;
		int guard = 0;
		while (x >= 0 && guard < 64)
		{
			if (x == root)
				return true;
			x = ParentOf(x);
			guard++;
		}
		return false;
	}

	//! Parent body of each body through the joint tree (-1 = root)
	protected int ParentOf(int body)
	{
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			if (j.m_iChild == body)
				return j.m_iParent;
		}
		return -1;
	}

	//! Effective inertia of the RELATIVE rotation about axis n of two FREE bodies joined at pivot (equal and
	//! opposite torques; the pivot constraint force couples spin and translation). Planar per axis.
	protected float FreePairInertia(ARAG_RagBody cb, ARAG_RagBody pb, vector pivot, vector n)
	{
		float I1 = Math.Max(BodyInertia(cb, n), 1e-6);
		float I2 = Math.Max(BodyInertia(pb, n), 1e-6);
		float lo = I1 * I2 / (I1 + I2);
		vector t1 = Cross(n, pivot - (cb.m_vA + cb.m_vB) * 0.5);
		vector t2 = Cross(n, pivot - (pb.m_vA + pb.m_vB) * 0.5);
		float sm = 1 / Math.Max(cb.m_fMass, 0.01) + 1 / Math.Max(pb.m_fMass, 0.01);
		vector g = t1 * (1 / I1) + t2 * (1 / I2);
		vector c0 = Vector(sm, 0, 0) + t1 * (t1[0] / I1) + t2 * (t2[0] / I2);
		vector c1 = Vector(0, sm, 0) + t1 * (t1[1] / I1) + t2 * (t2[1] / I2);
		vector c2 = Vector(0, 0, sm) + t1 * (t1[2] / I1) + t2 * (t2[2] / I2);
		float det = vector.Dot(c0, Cross(c1, c2));
		if (Math.AbsFloat(det) < 1e-12)
			return lo;
		vector x = Vector(vector.Dot(g, Cross(c1, c2)), vector.Dot(c0, Cross(g, c2)), vector.Dot(c0, Cross(c1, g))) * (1 / det);
		float inv = 1 / I1 + 1 / I2 - vector.Dot(g, x);
		if (inv <= 0)
			return lo;
		return Math.Max(1 / inv, lo);
	}

	//! Body inertia about an axis through the joint pivot (parallel-axis)
	protected float PivotInertia(ARAG_RagBody b, vector pivot, vector axisW)
	{
		vector c = (b.m_vA + b.m_vB) * 0.5 - pivot;
		vector perpOff = c - axisW * vector.Dot(c, axisW);
		return BodyInertia(b, axisW) + b.m_fMass * perpOff.LengthSq();
	}

	//! Per axis: the torque pair acts on the two ADJACENT bodies, so the relative rotation has the reduced
	//! inertia Ic*Ip/(Ic+Ip) about the pivot. K, D and spring K are capped so omega*dt <= OMEGA_DT with the
	//! real physics step (the chain-inertia estimate let the spine run 600 N m/rad on ~0.05 kg m^2 and the
	//! pelvis left at 130 m/s).
	protected void ComputeJointGains(float loopDt)
	{
		float wMax = OMEGA_DT / loopDt;
		string log = string.Format("[ActiveRagdoll][rag%1] loop dt %2 s; joint gains (K flex/twist/abd, capped from table):", m_sTag, loopDt);
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			ARAG_LabTuning.JointScales(j);
			ARAG_RagBody pb = m_aBodies[j.m_iParent];
			ARAG_RagBody cb = m_aBodies[j.m_iChild];
			vector pMat[4];
			pb.m_Ent.GetWorldTransform(pMat);
			vector axes[3];
			axes[0] = FromFrame(j.m_vJx, pMat[0], pMat[1], pMat[2]);
			axes[1] = FromFrame(j.m_vJy, pMat[0], pMat[1], pMat[2]);
			axes[2] = FromFrame(j.m_vJz, pMat[0], pMat[1], pMat[2]);
			vector K;
			vector D;
			vector Ks;
			vector inertia;
			for (int a = 0; a < 3; a++)
			{
				float Ic = PivotInertia(cb, cb.m_vA, axes[a]);
				float Ip = PivotInertia(pb, cb.m_vA, axes[a]);
				// worst case = both bodies free (0 g, mid-air): the pivot lets each turn about its own centre,
				// so the pair is much lighter than "each about the pivot" (3x for the hand on the forearm)
				float Ie = Math.Min(FreePairInertia(cb, pb, cb.m_vA, axes[a]), Ic * Ip / (Ic + Ip));
				float kMax = Ie * wMax * wMax;
				float k = Math.Min(j.m_fStiffness, kMax);
				float dMax = Ie * DAMP_MAX / loopDt;
				float d = Math.Min(Math.Max(j.m_fDamping, 2 * Math.Sqrt(k * Ie)), dMax);
				K[a] = k;
				D[a] = d;
				Ks[a] = Math.Min(j.m_fSpringK, kMax * SPRINGBACK_K_BUDGET);
				inertia[a] = Ie;
			}
			j.m_vK = K * j.m_fLabK;
			j.m_vD = D * j.m_fLabD;
			j.m_vKs = Ks * j.m_fLabKs;
			j.m_vInertia = inertia;
			log += string.Format(" %1=%2/%3/%4", j.m_sName, Math.Round(K[0]), Math.Round(K[1]), Math.Round(K[2]));
		}
		ARAG_Log.V(log, LogLevel.WARNING);

		// DAMPING LOAD per body: a joint's damping changes each of its bodies' spin by (Ie / I_body) of what it
		// removes from the joint; the sum over a body's joints must stay below DAMP_BODY
		array<float> load = {};
		foreach (ARAG_RagBody lb : m_aBodies)
			load.Insert(0);
		foreach (ARAG_RagJoint lj : m_aJoints)
		{
			float shP = 0;
			float shC = 0;
			ARAG_RagBody lp = m_aBodies[lj.m_iParent];
			ARAG_RagBody lc = m_aBodies[lj.m_iChild];
			vector lpm[4];
			lp.m_Ent.GetWorldTransform(lpm);
			vector la[3];
			la[0] = FromFrame(lj.m_vJx, lpm[0], lpm[1], lpm[2]);
			la[1] = FromFrame(lj.m_vJy, lpm[0], lpm[1], lpm[2]);
			la[2] = FromFrame(lj.m_vJz, lpm[0], lpm[1], lpm[2]);
			for (int ax = 0; ax < 3; ax++)
			{
				shP = Math.Max(shP, lj.m_vInertia[ax] / Math.Max(BodyInertia(lp, la[ax]), 1e-6));
				shC = Math.Max(shC, lj.m_vInertia[ax] / Math.Max(BodyInertia(lc, la[ax]), 1e-6));
			}
			load[lj.m_iParent] = load[lj.m_iParent] + Math.Min(shP, 1);
			load[lj.m_iChild] = load[lj.m_iChild] + Math.Min(shC, 1);
		}
		string dlog = string.Format("[ActiveRagdoll][rag%1] joint damping budget (max fraction of relative spin removed per step):", m_sTag);
		foreach (ARAG_RagJoint dj : m_aJoints)
		{
			dj.m_fDampFrac = DAMP_BODY / Math.Max(Math.Max(load[dj.m_iParent], load[dj.m_iChild]), 1);
			dlog += string.Format(" %1=%2", dj.m_sName, Math.Round(dj.m_fDampFrac * 100) * 0.01);
		}
		ARAG_Log.V(dlog, LogLevel.WARNING);
	}

	//! Joints connect pairs (their collision is off); other bodies that start close would collide inside
	//! each other and blow up the solver. A free 6DOF joint (no axis constrained) with collisions disabled
	//! switches their collision off without constraining anything.
	protected int AddCollisionBlockers()
	{
		int n = 0;
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			for (int k = i + 1; k < m_aBodies.Count(); k++)
			{
				if (ParentOf(i) == k || ParentOf(k) == i)
					continue;
				ARAG_RagBody a = m_aBodies[i];
				ARAG_RagBody b = m_aBodies[k];
				float gap = SegmentDistance(a.m_vA, a.m_vB, b.m_vA, b.m_vB) - BodyRadius(a) - BodyRadius(b);
				if (gap > BLOCK_GAP)
					continue;
				vector aMat[4];
				vector bMat[4];
				a.m_Ent.GetWorldTransform(aMat);
				b.m_Ent.GetWorldTransform(bMat);
				vector mid[4];
				Math3D.MatrixIdentity4(mid);
				mid[3] = (aMat[3] + bMat[3]) * 0.5;
				vector m1[4];
				vector m2[4];
				Math3D.MatrixInvMultiply4(aMat, mid, m1);
				Math3D.MatrixInvMultiply4(bMat, mid, m2);
				Physics6DOFJoint blocker = PhysicsJoint.Create6DOF(a.m_Ent, b.m_Ent, m1, m2, true, -1);
				if (!blocker)
					continue;
				for (int ax = 0; ax < 6; ax++)
					blocker.SetLimit(ax, 1, -1);	// upper < lower = free axis
				m_aBlockers.Insert(blocker);
				n++;
			}
		}
		return n;
	}

	//! SELF-COLLISION CHECK: in the build pose, every pair of bodies that are NOT parent / child (those never
	//! collide) must be clear of each other - two shapes starting inside each other fight every step
	protected void LogSelfOverlaps()
	{
		string msg = "";
		int n = 0;
		float tightest = 1e9;
		string tightName = "";
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			for (int k = i + 1; k < m_aBodies.Count(); k++)
			{
				if (ParentOf(i) == k || ParentOf(k) == i)
					continue;
				ARAG_RagBody a = m_aBodies[i];
				ARAG_RagBody b = m_aBodies[k];
				if (!a.m_Ent || !b.m_Ent)
					continue;
				vector a0;
				vector a1;
				vector b0;
				vector b1;
				CapsuleWorld(a, a0, a1);
				CapsuleWorld(b, b0, b1);
				float gap = SegmentDistance(a0, a1, b0, b1) - BodyRadius(a) - BodyRadius(b);
				if (gap < tightest)
				{
					tightest = gap;
					tightName = a.m_sName + "-" + b.m_sName;
				}
				if (gap < 0.005)
				{
					n++;
					msg += string.Format(" %1-%2 %3 cm", a.m_sName, b.m_sName, Math.Round(gap * 1000) * 0.1);
				}
			}
		}
		if (n == 0)
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] self-collision check: no overlapping non-adjacent bodies (closest %2 at %3 cm)", m_sTag, tightName, Math.Round(tightest * 1000) * 0.1), LogLevel.WARNING);
		else
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] self-collision check: %2 OVERLAPPING non-adjacent pairs:%3", m_sTag, n, msg), LogLevel.WARNING);
	}

	//! A body's collision capsule as two world points (end-sphere centres)
	protected void CapsuleWorld(ARAG_RagBody b, out vector p0, out vector p1)
	{
		vector mat[4];
		b.m_Ent.GetWorldTransform(mat);
		p0 = FromFrame(b.m_vCapA, mat[0], mat[1], mat[2]) + mat[3];
		p1 = FromFrame(b.m_vCapB, mat[0], mat[1], mat[2]) + mat[3];
	}

	protected float BodyRadius(ARAG_RagBody b)
	{
		if (b.m_iShape == 1)
			return 0.5 * Math.Max(b.m_vBox[0], b.m_vBox[2]);
		return b.m_fRadius;
	}

	//! Closest distance between two segments (sampled; plenty for a build-time check)
	protected static float SegmentDistance(vector a0, vector a1, vector b0, vector b1)
	{
		float best = 1e9;
		for (int i = 0; i <= 8; i++)
		{
			vector pa = a0 + (a1 - a0) * (i / 8.0);
			for (int k = 0; k <= 8; k++)
			{
				vector pb = b0 + (b1 - b0) * (k / 8.0);
				best = Math.Min(best, vector.Distance(pa, pb));
			}
		}
		return best;
	}

	//------------------------------------------------------------------------------------------------
	// Muscles (layer on top of the skeleton; definitions in Ragdoll/Muscles/ARAG_MuscleSet.c)
	//------------------------------------------------------------------------------------------------
	//! Adds a muscle (called from ARAG_MuscleSet.Define while building). "#" in the name / body names =
	//! one muscle per side. Offsets: "outward up forward" in cm, in the standing build pose.
	void DefineMuscle(string name, string bodyA, float tA, string offA, string bodyB, float tB, string offB, float maxForce)
	{
		if (name.Contains("#"))
		{
			AddMuscleSide(name, bodyA, tA, offA, bodyB, tB, offB, maxForce, -1, "L");
			AddMuscleSide(name, bodyA, tA, offA, bodyB, tB, offB, maxForce, 1, "R");
		}
		else
			AddMuscleSide(name, bodyA, tA, offA, bodyB, tB, offB, maxForce, 1, "");
	}

	protected void AddMuscleSide(string name, string bodyA, float tA, string offA, string bodyB, float tB, string offB, float maxForce, float side, string tag)
	{
		string nA = bodyA;
		string nB = bodyB;
		string nm = name;
		nA.Replace("#", tag);
		nB.Replace("#", tag);
		nm.Replace("#", tag);
		int ia = FindBody(nA);
		int ib = FindBody(nB);
		if (ia < 0 || ib < 0 || ia == ib)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] muscle %2 skipped: bodies %3 / %4", m_sTag, nm, nA, nB), LogLevel.ERROR);
			return;
		}
		ARAG_Muscle mu = new ARAG_Muscle();
		mu.m_sName = nm;
		mu.m_iBodyA = ia;
		mu.m_iBodyB = ib;
		mu.m_vLocalA = AttachLocal(ia, tA, offA, side);
		mu.m_vLocalB = AttachLocal(ib, tB, offB, side);
		mu.m_fMaxForce = maxForce;
		m_aMuscles.Insert(mu);
	}

	//! Attachment (body frame) from a point t along the body plus an (outward, up, forward) cm offset
	protected vector AttachLocal(int bi, float t, string off, float side)
	{
		ARAG_RagBody b = m_aBodies[bi];
		vector o = off.ToVector() * 0.01;
		vector p = b.m_vA + (b.m_vB - b.m_vA) * t + m_vBuildRight * (o[0] * side) + m_vBuildUp * o[1] + m_vBuildFwd * o[2];
		vector mat[4];
		b.m_Ent.GetWorldTransform(mat);
		return ToFrame(p - mat[3], mat[0], mat[1], mat[2]);
	}

	//! Defines all muscles, then their rest lengths (in the posture), stiffness / damping and stability caps
	protected void BuildMuscles()
	{
		m_aMuscles.Clear();
		if (m_bSimpleBody)
			ARAG_MuscleSet.DefineSimple(this);
		else
			ARAG_MuscleSet.Define(this);
		if (!m_Posture)
			m_Posture = new ARAG_MusclePosture();
		m_Posture.m_bMerged = m_bSimpleBody;

		// body frames in the posture (pelvis frame): forward kinematics through the joints, parent first
		array<vector> pose = {};
		array<vector> nbp = {};
		PostureAngles(nbp);
		PoseFrames(nbp, pose);
		// the same kinematics with every joint at 0 = the build pose the bodies are in right now
		array<vector> pose0 = {};
		array<vector> zeros = {};
		foreach (vector zv : nbp)
			zeros.Insert(vector.Zero);
		PoseFrames(zeros, pose0);
		float worstRecon = 0;
		string worstReconName = "";
		string reconLog = "";

		// joint whose child each body is (for the joints a muscle crosses)
		array<int> parentJoint = {};
		for (int b = 0; b < m_aBodies.Count(); b++)
			parentJoint.Insert(-1);
		for (int jj = 0; jj < m_aJoints.Count(); jj++)
			parentJoint[m_aJoints[jj].m_iChild] = jj;

		float wMax = OMEGA_DT / m_fPhysDt;
		string log = "";
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			vector pa = PosePoint(pose, mu.m_iBodyA, mu.m_vLocalA);
			vector pb = PosePoint(pose, mu.m_iBodyB, mu.m_vLocalB);
			// REST LENGTH = the real length now (build pose, all joints at 0) + the change the kinematics gives
			// from 0 to the posture. Exact even where the reconstructed frames sit a little off the real bodies
			// (that offset showed up as neck muscles held 2-5 cm off rest in the posture itself).
			vector ra[4];
			vector rb[4];
			m_aBodies[mu.m_iBodyA].m_Ent.GetWorldTransform(ra);
			m_aBodies[mu.m_iBodyB].m_Ent.GetWorldTransform(rb);
			float lenReal = vector.Distance(ra[3] + FromFrame(mu.m_vLocalA, ra[0], ra[1], ra[2]), rb[3] + FromFrame(mu.m_vLocalB, rb[0], rb[1], rb[2]));
			float len0 = vector.Distance(PosePoint(pose0, mu.m_iBodyA, mu.m_vLocalA), PosePoint(pose0, mu.m_iBodyB, mu.m_vLocalB));
			float lenNbp = vector.Distance(pa, pb);
			float recon = lenReal - len0;
			if (Math.AbsFloat(recon) > 0.005)
				reconLog += string.Format(" %1 %2cm", mu.m_sName, Math.Round(recon * 1000) * 0.1);
			if (Math.AbsFloat(recon) > Math.AbsFloat(worstRecon))
			{
				worstRecon = recon;
				worstReconName = mu.m_sName;
			}
			mu.m_fRestLength = Math.Max(lenReal + (lenNbp - len0), 0.02);
			mu.m_fTargetLength = mu.m_fRestLength;

			// joints crossed: path between the two bodies in the skeleton tree
			mu.m_aJoints.Clear();
			array<int> upA = {};
			int x = mu.m_iBodyA;
			while (x >= 0)
			{
				upA.Insert(x);
				int pj = parentJoint[x];
				if (pj < 0)
					break;
				x = m_aJoints[pj].m_iParent;
			}
			int y = mu.m_iBodyB;
			while (y >= 0 && upA.Find(y) < 0)
			{
				int pj2 = parentJoint[y];
				if (pj2 < 0)
					break;
				mu.m_aJoints.Insert(pj2);
				y = m_aJoints[pj2].m_iParent;
			}
			int common = upA.Find(y);
			for (int q = 0; q < common; q++)
				mu.m_aJoints.Insert(parentJoint[upA[q]]);
			// TORQUE MODE: for each crossed joint, is end B on its child (distal) side?
			mu.m_aDistalB.Clear();
			foreach (int tj : mu.m_aJoints)
				mu.m_aDistalB.Insert(InSubtree(mu.m_iBodyB, m_aJoints[tj].m_iChild));
			mu.m_aJointList = m_aJoints;

		}

		// STABILITY: each joint's budget is split evenly over the muscles crossing it. A muscle adds joint
		// stiffness K r^2 and damping D r^2 (r = its moment arm, bounded in every pose by its nearer attachment)
		array<int> crossing = {};
		for (int cj = 0; cj < m_aJoints.Count(); cj++)
			crossing.Insert(0);
		foreach (ARAG_Muscle mc : m_aMuscles)
		{
			foreach (int cji : mc.m_aJoints)
				crossing[cji] = crossing[cji] + 1;
		}
		foreach (ARAG_Muscle mu2 : m_aMuscles)
		{
			vector qa = PosePoint(pose, mu2.m_iBodyA, mu2.m_vLocalA);
			vector qb = PosePoint(pose, mu2.m_iBodyB, mu2.m_vLocalB);
			float kCap = 1e9;
			float dCap = 1e9;
			foreach (int ji : mu2.m_aJoints)
			{
				ARAG_RagJoint j = m_aJoints[ji];
				vector piv = PosePoint(pose, j.m_iParent, j.m_vPivotLocal);
				float r = Math.Max(Math.Min(vector.Distance(qa, piv), vector.Distance(qb, piv)), 0.02);
				float ie = Math.Min(j.m_vInertia[0], j.m_vInertia[2]);
				float n = Math.Max(crossing[ji], 1);
				kCap = Math.Min(kCap, MUSCLE_K_BUDGET * ie * wMax * wMax / (r * r) / n);
				dCap = Math.Min(dCap, MUSCLE_D_BUDGET * ie / m_fPhysDt / (r * r) / n);
				// TWIST: the muscle also turns the limb about its own long axis (the child bone), where the
				// inertia is 5-10x smaller (upper arm ~0.003 kg m^2). Its moment arm there is the line's
				// distance from that axis, bounded by the nearer attachment's distance. A locked twist hands
				// the spin on up the chain (hand -> forearm -> shoulder), so it counts there too.
				vector twAx = pose[j.m_iChild * 4 + 1];
				vector offTA = qa - piv;
				vector offTB = qb - piv;
				offTA = offTA - twAx * vector.Dot(offTA, twAx);
				offTB = offTB - twAx * vector.Dot(offTB, twAx);
				float armT = Math.Max(Math.Min(offTA.Length(), offTB.Length()), 0.01);
				float inT = j.m_vInertia[1];
				kCap = Math.Min(kCap, MUSCLE_K_BUDGET * inT * wMax * wMax / (armT * armT) / n);
				dCap = Math.Min(dCap, MUSCLE_D_BUDGET * inT / m_fPhysDt / (armT * armT) / n);
			}
			mu2.m_fStiffnessCap = kCap;
			mu2.m_fDampingCap = dCap;
			// the load this muscle moves, as a mass along its line (from whichever limit binds; the larger is safer)
			mu2.m_fEffMass = Math.Max(kCap / (MUSCLE_K_BUDGET * wMax * wMax), dCap * m_fPhysDt / MUSCLE_D_BUDGET);
			// tuning / lab knobs on this muscle's limits
			mu2.m_fStiffnessCap = kCap * ARAG_LabTuning.Get("m." + mu2.m_sName + ".k", 1);
			mu2.m_fDampingCap = dCap * ARAG_LabTuning.Get("m." + mu2.m_sName + ".d", 1);
			if (mu2.m_sName.EndsWith("L") || !mu2.m_sName.EndsWith("R"))
				log += string.Format(" %1=%2cm/cap%3", mu2.m_sName, Math.Round(mu2.m_fRestLength * 100), Math.Round(kCap));
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] %2 muscles (rest length in the neutral posture / stability limit N/m):%3", m_sTag, m_aMuscles.Count(), log), LogLevel.WARNING);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] REST LENGTH CHECK: posture kinematics vs the real bodies, worst %2 cm (%3); now corrected. Off by > 0.5 cm:%4", m_sTag, Math.Round(worstRecon * 1000) * 0.1, worstReconName, reconLog), LogLevel.WARNING);
		LogMuscleArmsBuildPose();
	}

	//! Neutral posture angles per joint (flex, abd, twist; deg)
	protected void PostureAngles(array<vector> angles)
	{
		angles.Clear();
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			float fl;
			float ab;
			float tw;
			m_Posture.Angles(j, fl, ab, tw);
			angles.Insert(Vector(fl, ab, tw));
		}
	}

	//! Body frames (x, y, z, origin per body; pelvis frame) with every joint at the given anatomical angles
	//! (flex, abd, twist deg per joint). Same convention as the joints: twist about rest Y, then swing.
	protected void PoseFrames(array<vector> angles, array<vector> pose)
	{
		pose.Clear();
		for (int b = 0; b < m_aBodies.Count(); b++)
		{
			pose.Insert(Vector(1, 0, 0));
			pose.Insert(Vector(0, 1, 0));
			pose.Insert(Vector(0, 0, 1));
			pose.Insert(vector.Zero);
		}
		for (int ji = 0; ji < m_aJoints.Count(); ji++)	// parent first
		{
			ARAG_RagJoint j = m_aJoints[ji];
			vector ang = angles[ji];
			float fl = ang[0];
			float ab = ang[1];
			float tw = ang[2];
			float rx = fl * j.m_fFlexSign * Math.DEG2RAD;
			float rz = ab * j.m_fAbdSign * Math.DEG2RAD;
			float ry = tw * j.m_fTwistSign * Math.DEG2RAD;
			// child axes in the parent frame
			vector cx = Rodrigues(j.m_vJx, j.m_vJy, ry);
			vector cy = j.m_vJy;
			vector cz = Rodrigues(j.m_vJz, j.m_vJy, ry);
			vector sv = j.m_vJx * rx + j.m_vJz * rz;
			float sa = sv.Length();
			if (sa > 0.00001)
			{
				vector sk = sv * (1 / sa);
				cx = Rodrigues(cx, sk, sa);
				cy = Rodrigues(cy, sk, sa);
				cz = Rodrigues(cz, sk, sa);
			}
			int pi = j.m_iParent * 4;
			int ci = j.m_iChild * 4;
			vector p0 = pose[pi];
			vector p1 = pose[pi + 1];
			vector p2 = pose[pi + 2];
			vector pivot = pose[pi + 3] + FromFrame(j.m_vPivotLocal, p0, p1, p2);
			vector wy = FromFrame(cy, p0, p1, p2);
			pose[ci] = FromFrame(cx, p0, p1, p2);
			pose[ci + 1] = wy;
			pose[ci + 2] = FromFrame(cz, p0, p1, p2);
			pose[ci + 3] = pivot + wy * (m_aBodies[j.m_iChild].m_fLength * 0.5);
		}
	}

	protected vector PosePoint(array<vector> pose, int body, vector local)
	{
		int i = body * 4;
		return pose[i + 3] + FromFrame(local, pose[i], pose[i + 1], pose[i + 2]);
	}

	//! Once per frame: the behaviour's TARGET POSE -> each muscle's target length and servo drive, plus its
	//! direct contraction. Per joint: ACTIVE = the behaviour's target angles, STIFF = the angles held when the
	//! phase began, RELAXED = the neutral posture (no servo: only the gentle posture tone acts there).
	//! The physics step smooths the drives (muscle rise / fall times).
	protected void UpdateMuscleDrive(float frameDt)
	{
		if (!m_bMuscles)
		{
			if (m_Behavior && !m_bMuscleOffWarned && m_Behavior.DrivesMuscles())
			{
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] behaviour %2 drives muscles but the muscle layer is OFF (director: Muscles)", m_sTag, BehaviorName()), LogLevel.WARNING);
				m_bMuscleOffWarned = true;
			}
			return;
		}
		array<vector> angles = {};
		array<float> level = {};
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			float fl;
			float ab;
			float tw;
			float lv = 0;
			float strength = 0;
			if (m_Behavior)
				strength = Math.Clamp(m_Behavior.JointStrength(j, m_fBhvTime), 0, 1);
			if (j.m_iMode == ARAG_RagBehavior.ACTIVE && m_Behavior)
			{
				BlendedTarget(j, fl, ab, tw);
				ControllerOffset(j, fl, ab, tw);
				lv = strength;
				if (m_Controller)
					lv = m_Controller.JointLevel(j, lv);
			}
			else if (j.m_iMode == ARAG_RagBehavior.STIFF)
			{
				fl = j.m_fHoldX * j.m_fFlexSign * Math.RAD2DEG;
				ab = j.m_fHoldZ * j.m_fAbdSign * Math.RAD2DEG;
				tw = j.m_fHoldY * j.m_fTwistSign * Math.RAD2DEG;
				lv = strength;
			}
			else
			{
				m_Posture.Angles(j, fl, ab, tw);
				// SET-LENGTH TEST: relaxed joints' muscles servo to their own rest lengths (the neutral posture)
				if (m_fPostureServo > 0)
					lv = m_fPostureServo;
			}
			SafeTarget(j, fl, ab, tw);
			j.m_fTFlex = fl;
			j.m_fTAbd = ab;
			j.m_fTTwist = tw;
			angles.Insert(Vector(fl, ab, tw));
			level.Insert(lv);
		}
		array<vector> pose = {};
		PoseFrames(angles, pose);
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			mu.SetTarget(vector.Distance(PosePoint(pose, mu.m_iBodyA, mu.m_vLocalA), PosePoint(pose, mu.m_iBodyB, mu.m_vLocalB)), frameDt);
			float sv = 0;
			foreach (int ji : mu.m_aJoints)
				sv = Math.Max(sv, level[ji]);
			mu.m_fServoDrive = sv;
			mu.m_fDrive = 0;
			if (m_Behavior)
				mu.m_fDrive = Math.Clamp(m_Behavior.MuscleActivation(mu, m_fBhvTime), 0, 1);
			if (m_Controller)
				mu.m_fDrive = Math.Clamp(m_Controller.MuscleDrive(mu, mu.m_fDrive), 0, 1);
		}
	}

	//! SPIKE DETECTOR: any body whose velocity or spin jumps more than SPIKE_DV / SPIKE_DW in ONE physics step
	//! (observed, minus gravity). Our forces on it last step are shown for context only: muscle pulls act
	//! between bodies and the joints take most of them up, so they can't be subtracted body by body.
	//! Big one-step jumps in a body's velocity / spin, held one step and then classified:
	//!   CHATTER - undone the next step (something switching on and off: contact rocking, a stop rattling)
	//!   IMPACT  - not undone, and the body touched something then (self-collision, ground, another object):
	//!             real collisions, counted by kind, not spikes
	//!   SPIKE   - not undone and NO contact: joints / limits / our forces - these are the bugs
	protected void DetectSpikes(float dt)
	{
		vector g = PhysicsWorld.GetGravity(this);
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			if (b.m_bPrevValid)
			{
				vector dv = b.m_vVel - b.m_vPrevVel - g * dt;
				vector dw = b.m_vOmega - b.m_vPrevOmega;
				bool big = dv.Length() > SPIKE_DV || dw.Length() > SPIKE_DW;
				bool touching = b.m_iContactStep >= m_iStepCount - 2;
				bool consumed = false;
				if (b.m_bPendJump)
				{
					bool backV = vector.Dot(dv, b.m_vPendDV) < -0.25 * b.m_vPendDV.LengthSq();
					bool backW = vector.Dot(dw, b.m_vPendDW) < -0.25 * b.m_vPendDW.LengthSq();
					if (big && (backV || backW))
					{
						b.m_iChatter++;
						if (b.m_iPendKind > 0 || touching)
							m_iChatterContact++;
						consumed = true;
					}
					else if (b.m_iPendKind > 0)
						m_iImpacts[b.m_iPendKind] = m_iImpacts[b.m_iPendKind] + 1;
					else
					{
						m_iSpikes++;
						if (!m_bQuiet && m_iSpikesLogged < SPIKE_LOG_MAX)
						{
							m_iSpikesLogged++;
							ARAG_Log.V(b.m_sPendMsg, LogLevel.WARNING);
						}
					}
					b.m_bPendJump = false;
				}
				if (big && !consumed)
				{
					b.m_bPendJump = true;
					b.m_vPendDV = dv;
					b.m_vPendDW = dw;
					b.m_iPendKind = 0;
					b.m_sPendWith = "";
					if (touching)
					{
						b.m_iPendKind = b.m_iContactKind;
						b.m_sPendWith = b.m_sContactWith;
					}
					b.m_sPendMsg = string.Format("[ActiveRagdoll][rag%1] SPIKE %2 (no contact, not undone the next step): velocity jumped %3 m/s, spin %4 rad/s in one step (our force on it %5 N, torque %6 N m; speed now %7 m/s, spin %8 rad/s)",
						m_sTag, b.m_sName, dv.Length(), dw.Length(), b.m_vOurForce.Length(), b.m_vOurTorque.Length(), b.m_vVel.Length(), b.m_vOmega.Length());
				}
			}
			b.m_vPrevVel = b.m_vVel;
			b.m_vPrevOmega = b.m_vOmega;
			b.m_bPrevValid = true;
			b.m_vOurForce = vector.Zero;
			b.m_vOurTorque = vector.Zero;
		}
	}

	//! Total linear momentum, angular momentum about the centre of mass, kinetic energy. With gravity off and
	//! no contacts with the world, P and L can only change if something NOT internal pushes on the ragdoll.
	protected void Momentum(out vector P, out vector L, out float KE)
	{
		vector pt = vector.Zero;
		vector lt = vector.Zero;
		float ke = 0;
		float M = 0;
		vector c = vector.Zero;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			M += b.m_fMass;
			c = c + b.m_vPos * b.m_fMass;
			pt = pt + b.m_vVel * b.m_fMass;
		}
		if (M > 0)
		{
			c = c * (1 / M);
			vector vc = pt * (1 / M);
			foreach (ARAG_RagBody bb : m_aBodies)
			{
				if (!bb.m_Ent)
					continue;
				vector rel = bb.m_vVel - vc;
				lt = lt + Cross(bb.m_vPos - c, rel) * bb.m_fMass;
				ke += 0.5 * bb.m_fMass * bb.m_vVel.LengthSq();
				vector ax[3];
				ax[0] = bb.m_vAx0;
				ax[1] = bb.m_vAx1;
				ax[2] = bb.m_vAx2;
				for (int i = 0; i < 3; i++)
				{
					float w = vector.Dot(bb.m_vOmega, ax[i]);
					float inr = BodyInertia(bb, ax[i]);
					lt = lt + ax[i] * (inr * w);
					ke += 0.5 * inr * w * w;
				}
			}
		}
		P = pt;
		L = lt;
		KE = ke;
	}

	//! Per axis: ARM while touching a hard limit and moving into it; on the first step moving AWAY from that
	//! limit, remove (1 - LIMIT_RESTITUTION) of the rebound spin once (I * dw / physics step, with the pair's
	//! reduced inertia about that axis) and disarm. Returns the torque (parent frame).
	protected vector LimitBounce(ARAG_RagJoint j, vector relW)
	{
		vector out3 = vector.Zero;
		vector armV = j.m_vBounceArm;
		for (int a = 0; a < 3; a++)
		{
			float lo = j.m_vLimLo[a];
			float hi = j.m_vLimHi[a];
			if (hi - lo < 0.5)
			{
				armV[a] = 0;
				continue;	// locked axis: an equality constraint, nothing bounces
			}
			float ang;
			vector axis;
			if (a == 0)
			{
				ang = j.m_fRawX;
				axis = j.m_vJx;
			}
			else if (a == 1)
			{
				ang = j.m_fRawY;
				axis = j.m_vJy;
			}
			else
			{
				ang = j.m_fRawZ;
				axis = j.m_vJz;
			}
			ang *= Math.RAD2DEG;
			float w = vector.Dot(relW, axis);
			bool atHi = ang > hi - LIMIT_CONTACT;
			bool atLo = ang < lo + LIMIT_CONTACT;
			float arm = armV[a];
			if (arm == 0)
			{
				if (atHi && w > LIMIT_MIN_SPIN)
					armV[a] = 1;
				else if (atLo && w < -LIMIT_MIN_SPIN)
					armV[a] = -1;
				continue;
			}
			// armed: the first step moving away from that limit is the rebound
			if ((arm > 0 && w < -LIMIT_MIN_SPIN) || (arm < 0 && w > LIMIT_MIN_SPIN))
			{
				float dw = -w * (1 - LIMIT_RESTITUTION);
				out3[a] = j.m_vInertia[a] * dw / m_fPhysDt;
				armV[a] = 0;
				m_iBounces++;
				j.m_iBounceCount++;
			}
			else if ((arm > 0 && !atHi && w <= 0) || (arm < 0 && !atLo && w >= 0))
				armV[a] = 0;	// left the limit slowly: no bounce
		}
		j.m_vBounceArm = armV;
		return out3;
	}

	//! "total N: name n name n ..." for the top 4 of a set of counts
	protected static string TopString(array<string> names, array<int> counts, int minShown)
	{
		int total = 0;
		foreach (int c : counts)
			total += c;
		string s = "";
		for (int n = 0; n < 4; n++)
		{
			int best = -1;
			for (int i = 0; i < counts.Count(); i++)
			{
				if (counts[i] >= minShown && (best < 0 || counts[i] > counts[best]))
					best = i;
			}
			if (best < 0)
				break;
			s += string.Format(" %1 %2", names[best], counts[best]);
			counts[best] = 0;
		}
		if (s == "")
			s = " -";
		return string.Format("%1:%2", total, s);
	}

	//! Body chatter (reversed jump pairs) and limit chatter (bounces per joint) since the last log (then reset)
	protected string ChatterString()
	{
		array<string> bn = {};
		array<int> bc = {};
		foreach (ARAG_RagBody b : m_aBodies)
		{
			bn.Insert(b.m_sName);
			bc.Insert(b.m_iChatter);
			b.m_iChatter = 0;
		}
		array<string> jn = {};
		array<int> jc = {};
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			jn.Insert(j.m_sName);
			jc.Insert(j.m_iBounceCount);
			j.m_iBounceCount = 0;
		}
		string out1 = string.Format("body chatter %1 (in contact %2) | limit bounces %3", TopString(bn, bc, 2), m_iChatterContact, TopString(jn, jc, 3));
		m_iChatterContact = 0;
		return out1;
	}

	//! The joints reversing most often since the last log (then reset)
	protected string JitterString()
	{
		string s = "";
		int total = 0;
		array<int> flips = {};
		foreach (ARAG_RagJoint jf : m_aJoints)
		{
			flips.Insert(jf.m_iFlips);
			total += jf.m_iFlips;
			jf.m_iFlips = 0;
		}
		for (int n = 0; n < 4; n++)
		{
			int best = -1;
			for (int i = 0; i < flips.Count(); i++)
			{
				if (flips[i] > 2 && (best < 0 || flips[i] > flips[best]))
					best = i;
			}
			if (best < 0)
				break;
			s += string.Format("%1 %2 ", m_aJoints[best].m_sName, flips[best]);
			flips[best] = 0;
		}
		if (s == "")
			s = "none";
		return string.Format("total %1 | %2", total, s);
	}

	//! Busiest muscles right now
	protected string MusclesString()
	{
		string s = "";
		float total = 0;
		array<float> loads = {};
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			total += mu.m_fTension;
			loads.Insert(mu.Load(m_fMuscleStrength));
		}
		for (int n = 0; n < 4; n++)
		{
			int best = -1;
			for (int i = 0; i < loads.Count(); i++)
			{
				if (loads[i] > 0.01 && (best < 0 || loads[i] > loads[best]))
					best = i;
			}
			if (best < 0)
				break;
			ARAG_Muscle mb = m_aMuscles[best];
			s += string.Format("%1 %2N (load %3 pct, servo %4 pct, hold %5N, %6 cm off target) ", mb.m_sName, Math.Round(mb.m_fTension), Math.Round(loads[best] * 100),
				Math.Round(mb.m_fServo * 100), Math.Round(mb.m_fHold), Math.Round((mb.m_fLength - mb.m_fTargetLength) * 100));
			loads[best] = 0;
		}
		int active = 0;
		foreach (ARAG_Muscle ma : m_aMuscles)
		{
			if (ma.m_fActivation > 0.05 || ma.m_fServo > 0.05)
				active++;
		}
		return string.Format("total %1 N, %2 active | %3", Math.Round(total), active, s);
	}

	//! Muscle lines: grey slack, green -> red with load
	protected void DrawMuscles()
	{
		if (!m_bMuscles)
			return;
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER;
		vector pts[2];
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			float l = Math.Clamp(mu.Load(m_fMuscleStrength), 0, 1);
			int col = 0x80808080;
			if (l > 0.001)
			{
				int rC = Math.Round(255 * l);
				int gC = Math.Round(255 * (1 - l));
				col = 0xff000000 | (rC << 16) | (gC << 8) | 0x20;
			}
			pts[0] = mu.m_vWorldA;
			pts[1] = mu.m_vWorldB;
			Shape.CreateLines(col, sf, pts, 2);
		}
	}

	//------------------------------------------------------------------------------------------------
	// Behaviour (decides joint modes / targets; see Ragdoll/Behaviors)
	//------------------------------------------------------------------------------------------------
	//! Swap behaviour at runtime (null = flop)
	void SetBehavior(ARAG_RagBehavior behavior)
	{
		m_Behavior = behavior;
		m_fBhvTime = 0;
		m_iBhvPhase = -1;
	}

	protected string BehaviorName()
	{
		if (!m_Behavior)
			return "FLOP";
		return m_Behavior.GetName(m_fBhvTime);
	}

	//! Re-read joint modes when the behaviour's phase changes; STIFF joints hold the angle they have now
	protected void UpdateBehavior()
	{
		int phase = 0;
		if (m_Behavior)
			phase = m_Behavior.GetPhase(m_fBhvTime);
		if (phase == m_iBhvPhase)
			return;
		if (m_iBhvPhase != -1 && !m_bQuiet)
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] END | %2", m_sTag, AnglesString(true)), LogLevel.WARNING);
		m_iBhvPhase = phase;
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			j.m_iMode = ARAG_RagBehavior.RELAXED;
			if (m_Behavior)
				j.m_iMode = m_Behavior.JointMode(j, m_fBhvTime);
			j.m_fHoldX = j.m_fRawX;
			j.m_fHoldY = j.m_fRawY;
			j.m_fHoldZ = j.m_fRawZ;
			j.m_vBlendFrom = Vector(j.Flex(), j.Abd(), j.Twist());
		}
		m_fBlendStart = m_fBhvTime;
		m_fBlendTime = 0;
		if (m_Behavior)
			m_fBlendTime = Math.Max(m_Behavior.TransitionTime(m_fBhvTime) * m_fTransitionScale, 0);
		ApplyJointSprings();
		if (!m_bQuiet)
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] BEHAVIOUR %2", m_sTag, BehaviorName()), LogLevel.WARNING);
	}

	//! POSE BLEND: the behaviour's target for an ACTIVE joint, eased in from where the joint was when the
	//! behaviour (or sequence step) began, along a minimum-jerk curve over its TransitionTime. Moving targets
	//! (kick) keep animating: the blend eases from the start pose into the LIVE target. Independent of
	//! muscle activation; a behaviour with TransitionTime 0 (balance / reflexes) gets its targets at once.
	protected void BlendedTarget(ARAG_RagJoint j, out float flex, out float abd, out float twist)
	{
		m_Behavior.JointTarget(j, m_fBhvTime, flex, abd, twist);
		if (m_fBlendTime <= 0)
			return;
		float x = (m_fBhvTime - m_fBlendStart) / m_fBlendTime;
		if (x >= 1)
			return;
		x = Math.Clamp(x, 0, 1);
		float sm = x * x * x * (10 - 15 * x + 6 * x * x);	// minimum jerk: 10x^3 - 15x^4 + 6x^5
		vector from = j.m_vBlendFrom;
		flex = from[0] + (flex - from[0]) * sm;
		abd = from[1] + (abd - from[1]) * sm;
		twist = from[2] + (twist - from[2]) * sm;
	}

	protected void ControllerOffset(ARAG_RagJoint j, inout float flex, inout float abd, inout float twist)
	{
		if (!m_Controller)
			return;
		vector o = m_Controller.JointOffset(j);
		flex += o[0];
		abd += o[1];
		twist += o[2];
	}

	//! Never servo INTO a hard stop: every target is kept the soft margin inside each axis' range. Aiming at
	//! the edge (attention's straight knee, 5 deg from the stop) left the joint short of its target against
	//! the stop, the holding term wound up to the muscle's max (1500 N across the knee) and the solver
	//! jittered the shin resolving that against the limit.
	protected void SafeTarget(ARAG_RagJoint j, inout float flex, inout float abd, inout float twist)
	{
		flex = ClampSoft(flex, j.m_fFlexMin, j.m_fFlexMax, j.m_fSoftMargin);
		abd = ClampSoft(abd, j.m_fAbdMin, j.m_fAbdMax, j.m_fSoftMargin);
		twist = ClampSoft(twist, j.m_fTwistMin, j.m_fTwistMax, j.m_fSoftMargin);
	}

	protected static float ClampSoft(float v, float lo, float hi, float margin)
	{
		float a = lo + margin;
		float b = hi - margin;
		if (a > b)
		{
			a = (lo + hi) * 0.5;	// range narrower than two margins: its middle
			b = a;
		}
		return Math.Clamp(v, a, b);
	}

	//! Engine spring/damping on the angular axes (3..5) of each joint, per the settings and joint mode
	protected bool m_bSpringRamping;	//!< springs being ramped up with the support assist
	protected float m_fSpringRampT = -1;	//!< s into a stand-alone spring ramp (-1 = none)
	protected float m_fSpringRampDur = 0.25;

	//! Engine springs (if on) ramp from 0 to full stiffness over dur s - no harness, no snap
	void StartSpringRamp(float dur)
	{
		m_fSpringRampT = 0;
		m_fSpringRampDur = Math.Max(dur, 0.01);
	}

	//! scale: engine spring stiffness multiplier (ramped from 0 to 1 over the support assist: switched on at
	//! full stiffness they snapped the hips 20 deg to the straight build pose at 33 rad/s)
	protected float m_fSpringScale = 1;	//!< current spring ramp scale (for joints switched back on)
	static const float SPRING_FADE_IN = 0.3;	//!< s for a released joint's spring to fade back in
	static const float HIP_STANCE_SPRING = 0.5;	//!< stance springs on the hips: this fraction of the others

	//! A PASSIVE sprung joint (sprung ankles): always on at its own stiffness - no ramp, never released by a
	//! controller (a stepping leg's ankle too: the foot must stay square to the shin to land flat)
	protected void ApplyPassiveSpring(ARAG_RagJoint j)
	{
		if (!j.m_Spring)
			return;
		float d = Math.Clamp(m_fAnkleSpringD * j.m_fLabSpringD, 0, 1);
		j.m_Spring.SetSpring(3, -1, -1);	// FLEX: free - the ankle muscles hold it
		j.m_Spring.SetSpring(4, m_fAnkleSpringK * j.m_fLabSpring, d);
		j.m_Spring.SetSpring(5, m_fAnkleSpringK * j.m_fLabSpring, d);
	}

	protected void ApplyJointSprings(float scale = 1)
	{
		m_fSpringScale = scale;
		foreach (ARAG_RagJoint j : m_aJoints)
			ApplyJointSpring(j, scale);
	}

	protected void ApplyJointSpring(ARAG_RagJoint j, float scale)
	{
		{
			if (!j.m_Spring)
				return;
			if (j.m_bPassiveSpring)
			{
				ApplyPassiveSpring(j);
				return;
			}
			// engine springs pull toward the joint's ZERO = the standing build pose (no API to move it): from a
			// crouch they snapped the legs straight and threw the feet up. With muscles on, the muscles' neutral
			// posture tone does this job (toward the right posture), so the engine springs stay off.
			// stance springs (with the muscles) leave the ARMS free: they hung stiffly at attention
			bool armFree = m_bSpringWithMuscles && (j.m_iGroup == ARAG_RagBehavior.GROUP_ARM_L || j.m_iGroup == ARAG_RagBehavior.GROUP_ARM_R);
			// HIPS at half stiffness: full springs pulled every step back under the body, none let the pelvis
			// drop on the swing side (the stance hip couldn't hold it level on one leg). A swinging hip is
			// released by the controller and fades back in after landing
			float jointScale = 1;
			if (m_bSpringWithMuscles && j.m_sName.StartsWith("hip"))
				jointScale = HIP_STANCE_SPRING;
			bool on = !armFree && !j.m_bSpringOff && (!m_bMuscles || m_bSpringWithMuscles) && m_fJointSpringK > 0 && (!m_bSpringRelaxedOnly || j.m_iMode == ARAG_RagBehavior.RELAXED);
			for (int ax = 3; ax < 6; ax++)
			{
				if (on)
					j.m_Spring.SetSpring(ax, j.m_fStiffness * m_fJointSpringK * scale * j.m_fSpringFade * jointScale * j.m_fLabSpring, Math.Clamp(m_fJointSpringDamp * j.m_fLabSpringD, 0, 1));
				else
					j.m_Spring.SetSpring(ax, -1, -1);
			}
		}
	}

	//------------------------------------------------------------------------------------------------
	// Simulation
	//------------------------------------------------------------------------------------------------
	override protected void EOnSimulate(IEntity owner, float timeSlice)
	{
		if (m_Fs || !m_bBuilt || m_bDead || m_iStage < 2)
			return;
		m_iSimSteps++;
		m_fSimDt = timeSlice;
		if (m_iDriver == 1)
			Step(timeSlice);
	}

	override protected void EOnPhysicsMove(IEntity owner)
	{
		if (m_Fs || !m_bBuilt || m_bDead || m_iStage < 2)
			return;
		m_iMoveSteps++;
		if (m_iDriver == 2)
			Step(m_fPhysDt);
	}

	override protected void EOnFixedFrame(IEntity owner, float timeSlice)
	{
		if (m_Fs || !m_bBuilt || m_bDead || m_iStage < 2)
			return;
		m_iFixedSteps++;
		m_fFixedDt = timeSlice;
		if (m_iDriver == 3)
			Step(timeSlice);
	}

	//! After DRIVER_PROBE s: drive the motors from the fastest callback seen, gains capped for its interval
	protected void ChooseDriver()
	{
		float tSim = 1e9;
		float tMove = 1e9;
		float tFix = 1e9;
		if (m_iSimSteps > 0)
			tSim = Math.Max(m_fSimDt, m_fPhysDt);
		if (m_iMoveSteps > 0)
			tMove = Math.Max(m_fTime / m_iMoveSteps, m_fPhysDt);
		if (m_iFixedSteps > 0)
			tFix = Math.Max(m_fFixedDt, m_fPhysDt);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] callbacks in %2 s: EOnSimulate %3, EOnPhysicsMove %4, EOnFixedFrame %5 (frame dt %6)",
			m_sTag, m_fTime, m_iSimSteps, m_iMoveSteps, m_iFixedSteps, m_fFrameDtAvg), LogLevel.WARNING);

		// priority: per physics step first (EOnSimulate, EOnPhysicsMove), then fixed frame, then render frame
		m_iDriver = 4;
		float best = Math.Max(m_fFrameDtAvg, m_fPhysDt);
		string name = "EOnFrame";
		if (m_iSimSteps > 0)
		{
			m_iDriver = 1;
			best = tSim;
			name = "EOnSimulate";
		}
		else if (m_iMoveSteps > 0)
		{
			m_iDriver = 2;
			best = tMove;
			name = "EOnPhysicsMove";
		}
		else if (m_iFixedSteps > 0 && tFix <= best)
		{
			m_iDriver = 3;
			best = tFix;
			name = "EOnFixedFrame";
		}
		m_bFrameDriven = m_iDriver == 4;
		UseLoop(best, name);
	}

	override protected void EOnFrame(IEntity owner, float timeSlice)
	{
		if (m_bHandOver)
		{
			HandOverFrame(timeSlice);
			return;
		}
		if (m_Pending)
		{
			UpdatePending(timeSlice);
			return;
		}
		if (m_bWeaponGrace)
			UpdateWeaponGrace();
		if (m_SkinSoldier)
		{
			// the game's ragdoll must never run while ours drives him
			CharacterEntity wce = CharacterEntity.Cast(m_SkinSoldier);
			if (wce && wce.GetCharacterPhysicsComponent() && wce.GetCharacterPhysicsComponent().IsRagdollEnabled())
			{
				wce.GetCharacterPhysicsComponent().EnableRagdoll(false);
				if (!m_bGameRagdollWarned)
					ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] the game's ragdoll tried to start on %2 - switched off", m_sTag, m_SkinSoldier), LogLevel.WARNING);
				m_bGameRagdollWarned = true;
			}
		}
		if (m_bWeaponCollisionOff && m_SkinSoldier && (!m_PendingWeapon || !IsUnder(m_PendingWeapon, m_SkinSoldier)))
			RestoreWeaponCollision();	// it left his hand
		if (m_bHadSoldier && !m_SkinSoldier)
		{
			// his body was removed (garbage collection etc.): we go too
			m_bHadSoldier = false;
			DeleteLater();
			return;
		}
		if (!m_bBuilt || m_bDead)
			return;
		if (!m_Fs && m_bFsAuto && !m_bFsTried && IsReady())
		{
			m_bFsTried = true;
			StartFsAuto();
		}
		if (m_Fs)
		{
			m_fTime += timeSlice;
			if (ARAG_RagdollSettings.s_bDrawOurColliders && !m_bFsFailed)
				m_Fs.DrawColliders(s_DrawPanelRag == null || s_DrawPanelRag == this);
			FsFrame(timeSlice);
			return;
		}
		if (CheckRunaway())
			return;
		if (timeSlice > 0.15)
		{
			// a long frame: log what the game's side is doing at that moment
			string gr = "no soldier";
			if (m_SkinSoldier)
			{
				CharacterAnimationComponent sa = CharacterAnimationComponent.Cast(m_SkinSoldier.FindComponent(CharacterAnimationComponent));
				CharacterEntity sce = CharacterEntity.Cast(m_SkinSoldier);
				bool on1 = sa && sa.IsRagdollActive();
				bool on2 = sce && sce.GetCharacterPhysicsComponent() && sce.GetCharacterPhysicsComponent().IsRagdollEnabled();
				gr = string.Format("game ragdoll active %1 / enabled %2", on1, on2);
			}
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] HITCH: frame took %2 s at t=%3 (%4, max body speed %5 m/s)", m_sTag, timeSlice, m_fTime, gr, MaxSpeed()), LogLevel.WARNING);
		}
		m_fTime += timeSlice;
		m_fBhvTime += timeSlice;

		m_fFrameDtAvg = m_fFrameDtAvg * 0.9 + timeSlice * 0.1;
		if (!m_bDriverChecked && m_fTime >= DRIVER_PROBE && m_iStage >= 2)
		{
			m_bDriverChecked = true;
			ChooseDriver();
		}
		if (m_iDriver == 4 || m_iStage < 2)
			Step(timeSlice);

		if (m_iStage >= 2)
		{
			UpdateBehavior();
			// engine springs follow the support assist up from zero, then stay at full stiffness
			if (m_fJointSpringK > 0 && (!m_bMuscles || m_bSpringWithMuscles))
			{
				if (IsAssisted())
				{
					m_bSpringRamping = true;
					ApplyJointSprings(Math.Clamp(m_fAssistT / Math.Max(m_fAssistHold + m_fAssistFade, 0.01), 0, 1));
				}
				else if (m_fSpringRampT >= 0 && m_fSpringRampT < m_fSpringRampDur)
				{
					m_bSpringRamping = true;
					ApplyJointSprings(Math.Clamp(m_fSpringRampT / m_fSpringRampDur, 0, 1));
					m_fSpringRampT += timeSlice;
				}
				else if (m_bSpringRamping)
				{
					m_bSpringRamping = false;
					ApplyJointSprings(1);
				}
			}
			if (m_Controller)
			{
				m_Controller.Update(this, timeSlice);
				m_iLabCtrl++;
			}
			// the controller may free a joint from its engine spring and drive it with its motor (a swinging leg:
			// the stance springs held it straight at hundreds of N m/rad and the muscles could not lift it)
			foreach (ARAG_RagJoint cj : m_aJoints)
			{
				bool off = m_Controller && m_Controller.JointSpringOff(cj);
				cj.m_bMotorOn = m_Controller && m_Controller.JointMotor(cj);
				if (cj.m_bPassiveSpring)
					cj.m_bMotorOn = false;	// passive ankle: no script motor, only its engine spring
				if (off != cj.m_bSpringOff)
				{
					cj.m_bSpringOff = off;
					if (off)
						cj.m_fSpringFade = 0;
					ApplyJointSpring(cj, m_fSpringScale);
				}
				else if (!off && cj.m_fSpringFade < 1)
				{
					// released: fade back in (a landed step's leg snapping back to straight made him hop)
					cj.m_fSpringFade = Math.Min(cj.m_fSpringFade + timeSlice / SPRING_FADE_IN, 1);
					ApplyJointSpring(cj, m_fSpringScale);
				}
			}
			UpdateMuscleDrive(timeSlice);
			TightenWidenedLimits();
		}
		if (!m_aSkins.IsEmpty())
			UpdateSkin();
		if (m_fWeaponCheck > 0)
		{
			m_fWeaponCheck -= timeSlice;
			if (m_fWeaponCheck <= 0)
				CheckWeaponDrop();
		}
		if (m_bDebugDraw)
		{
			DrawBodies();
			DrawMuscles();
		}

		m_fLogTimer -= timeSlice;
		if (m_fLogTimer <= 0 && m_bQuiet)
		{
			m_fLogTimer = 1.0;
			m_iSpikes = 0;
			m_iBounces = 0;
			m_iSpikesLogged = 0;
		}
		if (m_fLogTimer <= 0)
		{
			m_fLogTimer = 1.0;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] %2 t=%3 maxSpeed=%4 | %5", m_sTag, BehaviorName(), m_fBhvTime, MaxSpeed(), AnglesString(false)));
			if (m_bMuscles)
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] muscles | %2", m_sTag, MusclesString()));
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] STABILITY last second | joint reversals %2 | %3 | impacts: self-collision %4, ground %5, other %6 | SPIKES (no contact) %7",
				m_sTag, JitterString(), ChatterString(), m_iImpacts[1], m_iImpacts[2], m_iImpacts[3], m_iSpikes));
			vector P;
			vector L;
			float KE;
			Momentum(P, L, KE);
			float dP = 0;
			float dL = 0;
			if (m_bMomValid)
			{
				dP = (P - m_vPrevP).Length();
				dL = (L - m_vPrevL).Length();
			}
			m_vPrevP = P;
			m_vPrevL = L;
			m_bMomValid = true;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] MOMENTUM | P %2 kg m/s (changed %3) | L %4 kg m2/s (changed %5) | KE %6 J | contact events: self %7, ground %8, other %9",
				m_sTag, P.Length(), dP, L.Length(), dL, KE, m_iContacts[1], m_iContacts[2], m_iContacts[3]));
			if (m_iSpinClamps > 0)
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] SPIN SAFETY cut %2 times (over %3 rad/s):%4", m_sTag, m_iSpinClamps, SPIN_SAFE, m_sSpinClampMsg), LogLevel.WARNING);
			m_iSpinClamps = 0;
			m_sSpinClampMsg = "";
			if (m_sOtherContacts != "")
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] touched other dynamic objects:%2", m_sTag, m_sOtherContacts), LogLevel.WARNING);
			for (int ck = 0; ck < 4; ck++)
			{
				m_iImpacts[ck] = 0;
				m_iContacts[ck] = 0;
			}
			m_sOtherContacts = "";
			m_iSpikes = 0;
			m_iBounces = 0;
			m_iSpikesLogged = 0;
		}
	}

	//! Sample bodies, measure joints, apply motor + spring-back torques
	protected void Step(float dt)
	{
		m_iStepCount++;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			Physics p = b.m_Ent.GetPhysics();
			if (!p)
				continue;
			vector mat[4];
			b.m_Ent.GetWorldTransform(mat);
			b.m_vAx0 = mat[0];
			b.m_vAx1 = mat[1];
			b.m_vAx2 = mat[2];
			b.m_vPos = mat[3];
			b.m_vVel = p.GetVelocity();
			b.m_vOmega = p.GetAngularVelocity();
			float wl = b.m_vOmega.Length();
			if (wl > SPIN_SAFE && m_iStage >= 2)
			{
				m_iSpinClamps++;
				if (m_sSpinClampMsg.Length() < 200)
					m_sSpinClampMsg += string.Format(" %1 %2 rad/s (%3 pct about its long axis)", b.m_sName, Math.Round(wl), Math.Round(100 * Math.AbsFloat(vector.Dot(b.m_vOmega, mat[1])) / wl));
				b.m_vOmega = b.m_vOmega * (SPIN_SAFE / wl);
				p.SetAngularVelocity(b.m_vOmega);
			}
		}
		if (m_LabFile)
			LabRecord(dt);
		DetectSpikes(dt);
		ApplyAssist(dt);
		ApplyFootGlue(dt);
		ApplyShove(dt);

		if (m_iStage < 2)
			return;	// sampled only: no motors / spring-back
		float strength = m_fStrength;
		if (m_Behavior)
			strength *= m_Behavior.Strength(m_fBhvTime);
		// ApplyTorque lasts one physics step: a slower driving loop scales it to deliver torque * its dt
		float stepScale = Math.Clamp(dt / m_fPhysDt, 1, 4);
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			ARAG_RagBody pb = m_aBodies[j.m_iParent];
			ARAG_RagBody cb = m_aBodies[j.m_iChild];
			if (!pb.m_Ent || !cb.m_Ent)
				continue;

			// child axes in the parent's frame
			vector ca = ToFrame(cb.m_vAx0, pb.m_vAx0, pb.m_vAx1, pb.m_vAx2);
			vector cbY = ToFrame(cb.m_vAx1, pb.m_vAx0, pb.m_vAx1, pb.m_vAx2);
			vector cc = ToFrame(cb.m_vAx2, pb.m_vAx0, pb.m_vAx1, pb.m_vAx2);
			MeasureSwingTwist(j, ca, cbY);

			vector relW = ToFrame(cb.m_vOmega - pb.m_vOmega, pb.m_vAx0, pb.m_vAx1, pb.m_vAx2);
			// JITTER METER: a reversal of a clearly spinning joint (> 0.5 rad/s) from one step to the next
			if (relW.Length() > 0.5 && j.m_vPrevRelW.Length() > 0.5 && vector.Dot(relW, j.m_vPrevRelW) < 0)
				j.m_iFlips++;
			vector prevRelW = j.m_vPrevRelW;
			j.m_vPrevRelW = relW;
			vector tau = vector.Zero;
			j.m_vLabRelW = relW;
			j.m_vLabMotorP = vector.Zero;
			j.m_vLabMotorD = vector.Zero;
			j.m_vLabVisc = vector.Zero;
			j.m_vLabBack = vector.Zero;
			j.m_vLabClip = vector.Zero;
			j.m_vLabBounce = vector.Zero;

			// MOTOR (only without the muscle layer: with muscles on, behaviours act through the muscles)
			if (j.m_iMode > 0 && (!m_bMuscles || j.m_bMotorOn))
			{
				float tx;
				float ty;
				float tz;
				if (j.m_iMode == 1)
				{
					tx = j.m_fHoldX;
					ty = j.m_fHoldY;
					tz = j.m_fHoldZ;
				}
				else
				{
					float fl;
					float ab;
					float tw;
					fl = 0;
					ab = 0;
					tw = 0;
					if (m_Behavior)
						BlendedTarget(j, fl, ab, tw);
					ControllerOffset(j, fl, ab, tw);
					SafeTarget(j, fl, ab, tw);
					j.m_fTFlex = fl;
					j.m_fTAbd = ab;
					j.m_fTTwist = tw;
					tx = fl * j.m_fFlexSign * Math.DEG2RAD;
					tz = ab * j.m_fAbdSign * Math.DEG2RAD;
					ty = tw * j.m_fTwistSign * Math.DEG2RAD;
				}
				vector err = RotError(j, ca, cbY, cc, tx, ty, tz);
				vector tmP = AxisGains(j, err, j.m_vK, strength);
				vector tmD = -AxisGains(j, relW, DampGains(j, strength, dt), 1);
				vector tm = tmP + tmD;
				float tl = tm.Length();
				float tmax = j.m_fMaxTorque * strength;
				if (tl > tmax)
				{
					tm = tm * (tmax / tl);
					tmP = tmP * (tmax / tl);
					tmD = tmD * (tmax / tl);
				}
				tau += tm;
				j.m_vLabMotorP = tmP;
				j.m_vLabMotorD = tmD;
			}
			else
			{
				// relaxed (or muscles on): passive joint damping; without muscles also a little tone toward neutral
				if (!m_bMuscles)
				{
					vector err0 = RotError(j, ca, cbY, cc, 0, 0, 0);
					j.m_vLabMotorP = AxisGains(j, err0, j.m_vK, RELAX_TONE);
					tau += j.m_vLabMotorP;
				}
				j.m_vLabVisc = -ViscousTorque(j, relW, cbY, dt);
				tau += j.m_vLabVisc;
			}

			// SPRING-BACK beyond the soft range (all modes)
			vector dSb = DampGains(j, 1, dt);
			vector tauPreBack = tau;
			tau += j.m_vJx * SpringBack(j.m_fRawX, j.m_fFlexMin, j.m_fFlexMax, j.m_fFlexSign, j, vector.Dot(relW, j.m_vJx), j.m_vKs[0], dSb[0]);
			tau += j.m_vJy * SpringBack(j.m_fRawY, j.m_fTwistMin, j.m_fTwistMax, j.m_fTwistSign, j, vector.Dot(relW, j.m_vJy), j.m_vKs[1], dSb[1]);
			tau += j.m_vJz * SpringBack(j.m_fRawZ, j.m_fAbdMin, j.m_fAbdMax, j.m_fAbdSign, j, vector.Dot(relW, j.m_vJz), j.m_vKs[2], dSb[2]);
			j.m_vLabBack = tau - tauPreBack;

			// STABILITY CAP: one step of this torque may change the spin of the pair by at most DV_MAX
			// (light bodies: the foot has ~0.005 kg m^2 about the ankle, so 60 N m spins it 100 rad/s per step)
			// PER AXIS (a single cap from the smallest inertia - the knee's twist - held its flex spring-back to
			// ~1.3 N m and let knees bend backwards)
			float tauRaw = tau.Length();
			vector tauPreCap = tau;
			float cx = vector.Dot(tau, j.m_vJx);
			float cy = vector.Dot(tau, j.m_vJy);
			float cz = vector.Dot(tau, j.m_vJz);
			float kx = j.m_vInertia[0] * DV_MAX / m_fPhysDt * j.m_fLabCap;
			float ky = j.m_vInertia[1] * DV_MAX / m_fPhysDt * j.m_fLabCap;
			float kz = j.m_vInertia[2] * DV_MAX / m_fPhysDt * j.m_fLabCap;
			cx = Math.Clamp(cx, -kx, kx);
			cy = Math.Clamp(cy, -ky, ky);
			cz = Math.Clamp(cz, -kz, kz);
			tau = j.m_vJx * cx + j.m_vJy * cy + j.m_vJz * cz;
			j.m_vLabClip = tau - tauPreCap;
			float capT = Math.Sqrt(kx * kx + ky * ky + kz * kz);

			if (m_iMotorSteps < DIAG_STEPS && (j.m_sName == "ankleL" || j.m_sName == "kneeL" || j.m_sName == "hipL"))
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] physics step %2 %3: raw deg x %4 y %5 z %6 | relW %7 | tau raw %8 -> cap %9",
					m_sTag, m_iMotorSteps, j.m_sName,
					Math.Round(j.m_fRawX * Math.RAD2DEG), Math.Round(j.m_fRawY * Math.RAD2DEG), Math.Round(j.m_fRawZ * Math.RAD2DEG),
					relW.Length(), tauRaw, capT), LogLevel.WARNING);

			// parent frame -> world; internal pair
			// frame-driven: ApplyTorque lasts one physics step, so scale it to deliver torque * frame dt
			vector tauW = (pb.m_vAx0 * tau[0] + pb.m_vAx1 * tau[1] + pb.m_vAx2 * tau[2]) * stepScale;
			Physics cp = cb.m_Ent.GetPhysics();
			Physics pp = pb.m_Ent.GetPhysics();
			if (cp && pp)
			{
				cp.ApplyTorque(tauW);
				pp.ApplyTorque(-tauW);
				cb.m_vOurTorque = cb.m_vOurTorque + tauW;
				pb.m_vOurTorque = pb.m_vOurTorque - tauW;

				// LIMIT RESTITUTION (velocity-proportional, at most 1 - LIMIT_RESTITUTION of the rebound: cannot
				// reverse anything, so it is not under the per-step torque cap)
				vector bounce = LimitBounce(j, relW);
				j.m_vLabBounce = bounce;
				if (bounce.LengthSq() > 0)
				{
					vector bW = pb.m_vAx0 * bounce[0] + pb.m_vAx1 * bounce[1] + pb.m_vAx2 * bounce[2];
					cp.ApplyTorque(bW);
					pp.ApplyTorque(-bW);
					cb.m_vOurTorque = cb.m_vOurTorque + bW;
					pb.m_vOurTorque = pb.m_vOurTorque - bW;
				}
			}
		}
		// MUSCLES on top of the skeleton
		if (m_bMuscles)
		{
			foreach (ARAG_Muscle mu : m_aMuscles)
			{
				mu.UpdateActivation(dt);
				mu.m_bAsTorque = m_bMuscleTorque;
				mu.m_bNoTwist = m_bMuscleNoTwist;
				mu.Apply(m_aBodies, m_fMuscleStrength, m_fMuscleTone, m_fMuscleActive, m_fMuscleDamping, m_fMuscleHold, dt, stepScale);
			}
		}

		if (m_iMotorSteps == 2 && !s_bArmsLogged)
		{
			s_bArmsLogged = true;
			LogLegMuscleArms();
			LogStartPose();
		}
		if (m_iMotorSteps < DIAG_STEPS)
		{
			int fi = FindBody("footL");
			if (fi >= 0)
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] physics step %2: footL spin %3 rad/s, speed %4 m/s", m_sTag, m_iMotorSteps,
					m_aBodies[fi].m_vOmega.Length(), m_aBodies[fi].m_vVel.Length()), LogLevel.WARNING);
		}
		m_iMotorSteps++;
	}

	//------------------------------------------------------------------------------------------------
	// JITTER LAB RECORDING: one CSV row per physics step. Body columns = the state read THIS step (and the
	// ground contact since the last row); joint columns = what the joint loop computed LAST step (its spin,
	// angles and torques by source) - the torques that produced this row's state.
	//------------------------------------------------------------------------------------------------
	protected ref FileHandle m_LabFile;	//!< ref: a plain reference let the handle be freed right after the header
	protected int m_iLabRows;
	protected int m_iLabCtrl;			//!< controller updates (render frames) so far
	protected float m_fLabT;

	static string LabV(vector v)
	{
		return string.Format(",%1,%2,%3", v[0], v[1], v[2]);
	}

	//! Start recording to csvPath (and write the model description to metaPath). False = could not open
	bool LabStart(string csvPath, string metaPath)
	{
		LabWriteMeta(metaPath);
		m_LabFile = FileIO.OpenFile(csvPath, FileMode.WRITE);
		if (!m_LabFile)
			return false;
		string h = "t,step,dt,step_scale,ctrl,assist,spin_clamps";
		foreach (ARAG_RagBody hb : m_aBodies)
		{
			string n = hb.m_sName;
			h += string.Format(",%1.px,%1.py,%1.pz,%1.vx,%1.vy,%1.vz,%1.wx,%1.wy,%1.wz", n);
			h += string.Format(",%1.imp,%1.nc,%1.glued", n);
			if (hb.m_bHasSole)
				h += string.Format(",%1.sx,%1.sy,%1.sz", n);
		}
		array<string> srcs = {"mp", "md", "vi", "sb", "cl", "bo", "mu"};
		foreach (ARAG_RagJoint hj : m_aJoints)
		{
			string jn = hj.m_sName;
			h += string.Format(",%1.w0,%1.w1,%1.w2,%1.a0,%1.a1,%1.a2", jn);
			foreach (string src : srcs)
				h += string.Format(",%1.%2.0,%1.%2.1,%1.%2.2", jn, src);
		}
		m_LabFile.Write(h + "\n");
		m_iLabRows = 0;
		m_fLabT = 0;
		foreach (ARAG_RagBody zb : m_aBodies)
		{
			zb.m_fLabImpulse = 0;
			zb.m_iLabContacts = 0;
		}
		foreach (ARAG_RagJoint zj : m_aJoints)
			zj.m_vLabMuscle = vector.Zero;
		ARAG_LabTuning.s_bRecording = true;
		return true;
	}

	int LabStop()
	{
		if (m_LabFile)
			m_LabFile.Close();
		m_LabFile = null;
		ARAG_LabTuning.s_bRecording = false;
		return m_iLabRows;
	}

	bool LabRecording()
	{
		return m_LabFile != null;
	}

	//! The joint's vector in its own axes (x flex, y twist, z abd); v in the parent frame
	protected static vector LabJ(ARAG_RagJoint j, vector v)
	{
		return Vector(vector.Dot(v, j.m_vJx), vector.Dot(v, j.m_vJy), vector.Dot(v, j.m_vJz));
	}

	protected void LabRecord(float dt)
	{
		m_fLabT += dt;
		float ss = Math.Clamp(dt / m_fPhysDt, 1, 4);
		float assist = 0;
		if (IsAssisted())
			assist = 1;
		m_LabFile.Write(string.Format("%1,%2,%3,%4,%5,%6,%7", m_fLabT, m_iStepCount, dt, ss, m_iLabCtrl, assist, m_iSpinClamps));
		foreach (ARAG_RagBody b : m_aBodies)
		{
			float glued = 0;
			if (b.m_bGlued)
				glued = 1;
			m_LabFile.Write(LabV(b.m_vPos) + LabV(b.m_vVel) + LabV(b.m_vOmega) + string.Format(",%1,%2,%3", b.m_fLabImpulse, b.m_iLabContacts, glued));
			b.m_fLabImpulse = 0;
			b.m_iLabContacts = 0;
			if (b.m_bHasSole)
			{
				vector sole = b.m_vPos + FromFrame((b.m_vSoleA + b.m_vSoleB) * 0.5, b.m_vAx0, b.m_vAx1, b.m_vAx2);
				m_LabFile.Write(LabV(sole));
			}
		}
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			// muscles are already joint-axis; the others are parent frame
			m_LabFile.Write(LabV(LabJ(j, j.m_vLabRelW)) + string.Format(",%1,%2,%3", j.m_fRawX, j.m_fRawY, j.m_fRawZ));
			m_LabFile.Write(LabV(LabJ(j, j.m_vLabMotorP) * ss) + LabV(LabJ(j, j.m_vLabMotorD) * ss) + LabV(LabJ(j, j.m_vLabVisc) * ss));
			m_LabFile.Write(LabV(LabJ(j, j.m_vLabBack) * ss) + LabV(LabJ(j, j.m_vLabClip) * ss) + LabV(LabJ(j, j.m_vLabBounce)) + LabV(j.m_vLabMuscle));
			j.m_vLabMuscle = vector.Zero;
		}
		m_LabFile.Write("\n");
		m_iLabRows++;
	}

	//! The model as built: bodies, joints (inertia, gains), muscles (limits, joints crossed), tuning in effect
	protected void LabWriteMeta(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return;
		f.WriteLine(string.Format("tag %1", ARAG_LabTuning.BodyTag(this)));
		f.WriteLine(string.Format("phys_dt %1", m_fPhysDt));
		f.WriteLine(string.Format("muscles %1", m_bMuscles));
		foreach (ARAG_RagBody b : m_aBodies)
			f.WriteLine(string.Format("body %1 %2 %3", b.m_sName, b.m_fMass, b.m_bHasSole));
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			string l = string.Format("joint %1 %2 %3 %4 %5 %6", j.m_sName, m_aBodies[j.m_iParent].m_sName, m_aBodies[j.m_iChild].m_sName, j.m_vInertia[0], j.m_vInertia[1], j.m_vInertia[2]);
			l += string.Format(" %1 %2 %3 %4 %5 %6", j.m_vK[0], j.m_vK[1], j.m_vK[2], j.m_vD[0], j.m_vD[1], j.m_vD[2]);
			l += string.Format(" %1 %2 %3 %4 %5", j.m_vKs[0], j.m_vKs[1], j.m_vKs[2], j.m_fMaxTorque, j.m_bPassiveSpring);
			f.WriteLine(l);
		}
		foreach (ARAG_Muscle mu : m_aMuscles)
		{
			string js = "";
			foreach (int ji : mu.m_aJoints)
			{
				if (js != "")
					js += "|";
				js += m_aJoints[ji].m_sName;
			}
			if (js == "")
				js = "-";
			f.WriteLine(string.Format("muscle %1 %2 %3 %4", mu.m_sName, mu.m_fStiffnessCap, mu.m_fDampingCap, js));
		}
		map<string, float> tv = ARAG_LabTuning.Vals();
		for (int i = 0; i < tv.Count(); i++)
			f.WriteLine(string.Format("tune %1 %2", tv.GetKey(i), tv.GetElement(i)));
		f.Close();
	}

	protected float MaxSpeed()
	{
		float m = 0;
		foreach (ARAG_RagBody b : m_aBodies)
			m = Math.Max(m, b.m_vVel.Length());
		return m;
	}

	//! A body faster than RUNAWAY_SPEED = blown up: log it and delete the whole ragdoll before the solver
	//! grinds to a halt on it
	protected bool CheckRunaway()
	{
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			Physics ph = b.m_Ent.GetPhysics();
			if (!ph)
				continue;
			float v = ph.GetVelocity().Length();
			float w = ph.GetAngularVelocity().Length();
			if (v < RUNAWAY_SPEED && w < 200)
				continue;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] RUNAWAY at t=%2: body %3 speed %4 m/s, spin %5 rad/s (stage %6, blockers %7) -> ragdoll deleted",
				m_sTag, m_fTime, b.m_sName, v, w, m_iStage, m_bBlockers), LogLevel.ERROR);
			DestroyBodies();
			m_bDead = true;
			return true;
		}
		return false;
	}

	protected void DestroyBodies()
	{
		foreach (ARAG_RagBody gb : m_aBodies)
			ReleaseGlueJoint(gb);
		foreach (PhysicsJoint bj : m_aBlockers)
		{
			if (bj)
				bj.Destroy();
		}
		m_aBlockers.Clear();
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			if (j.m_Joint)
				j.m_Joint.Destroy();
			j.m_Joint = null;
		}
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (b.m_Ent && b.m_Ent != this)
				SCR_EntityHelper.DeleteEntityAndChildren(b.m_Ent);
			else if (b.m_Ent == this)
			{
				Physics own = GetPhysics();
				if (own)
					own.Destroy();
			}
			b.m_Ent = null;
		}
	}

	//! Spring-back torque (raw axis) beyond the soft range [min+margin, max-margin] (anatomical deg)
	//! v (parent frame) scaled per joint axis: sum_a axis_a * gain_a * (v . axis_a) * scale
	//! Damping per axis: table damping * frac * slider, capped so one step never over-damps (D*dt/I <= DAMP_LIMIT)
	protected vector DampGains(ARAG_RagJoint j, float frac, float dt)
	{
		float stepDt = Math.Max(dt, m_fPhysDt);
		vector dv;
		for (int a = 0; a < 3; a++)
			dv[a] = Math.Min(j.m_vD[a] * frac * m_fDampScale, j.m_vInertia[a] * DAMP_LIMIT / stepDt);
		return dv;
	}

	//! JOINT VISCOSITY per axis: D * dt / Ie = viscosity x (the joint's body-load budget minus what the
	//! muscles' and the spring-back's damping may take). Resists all relative rotation, stable by construction.
	protected vector ViscousGains(ARAG_RagJoint j, float dt)
	{
		float stepDt = Math.Max(dt, m_fPhysDt);
		// what the muscles crossing it may use of the budget: their full share only where a behaviour drives
		// the joint; relaxed, they only damp passively (Muscle damping slider), the rest is the viscosity's.
		// (Reserving the full share left hips, spine, neck and shoulders at the 5 % floor: free rocking)
		float left = j.m_fDampFrac - DAMP_LIMIT;
		if (m_bMuscles)
		{
			float used = Math.Clamp(m_fMuscleDamping, 0, 1);
			if (j.m_iMode != ARAG_RagBehavior.RELAXED)
				used = 1;
			left -= MUSCLE_D_BUDGET * used;
		}
		float frac = Math.Clamp(m_fJointViscosity, 0, 1) * Math.Max(left, 0.1);
		vector dv;
		for (int a = 0; a < 3; a++)
			dv[a] = frac * j.m_vInertia[a] / stepDt * j.m_fLabVisc;
		return dv;
	}

	//! Viscous torque split by the CHILD's own long axis (parent frame), not the joint's fixed axes: with the
	//! arm raised, the upper arm's twist no longer lies along the joint's Y, so per-axis gains would damp the
	//! light twist with the heavy flex inertia (over-damped = jitter) and its real twist barely at all.
	//! TWIST (spin about the bone) uses the twist inertia, SWING (everything else) the smaller of flex / sideways.
	protected vector ViscousTorque(ARAG_RagJoint j, vector relW, vector boneAxis, float dt)
	{
		vector g = ViscousGains(j, dt);
		vector wt = boneAxis * vector.Dot(relW, boneAxis);
		vector ws = relW - wt;
		return wt * g[1] + ws * Math.Min(g[0], g[2]);
	}

	protected vector AxisGains(ARAG_RagJoint j, vector v, vector gains, float scale)
	{
		return (j.m_vJx * (gains[0] * vector.Dot(v, j.m_vJx)) + j.m_vJy * (gains[1] * vector.Dot(v, j.m_vJy)) + j.m_vJz * (gains[2] * vector.Dot(v, j.m_vJz))) * scale;
	}

	protected float SpringBack(float raw, float aMin, float aMax, float sign, ARAG_RagJoint j, float relW, float k, float d)
	{
		float lo;
		float hi;
		RawRange(aMin + j.m_fSoftMargin, aMax - j.m_fSoftMargin, sign, lo, hi);
		if (lo > hi)
		{
			float mid = (lo + hi) * 0.5;
			lo = mid;
			hi = mid;
		}
		float rawDeg = raw * Math.RAD2DEG;
		float excess = 0;
		if (rawDeg > hi)
			excess = rawDeg - hi;
		else if (rawDeg < lo)
			excess = rawDeg - lo;
		if (excess == 0)
			return 0;
		// spring + damping only while it moves further out
		float t = -excess * Math.DEG2RAD * k;
		if (relW * excess > 0)
			t -= relW * d;
		return t;
	}

	//! Raw angles of the child relative to rest: swing (about joint X and Z) then twist (about joint Y)
	protected void MeasureSwingTwist(ARAG_RagJoint j, vector cx, vector cy)
	{
		vector y0 = j.m_vJy;
		vector s = Cross(y0, cy);
		float sinA = s.Length();
		float cosA = vector.Dot(y0, cy);
		float ang = Math.Atan2(sinA, cosA);
		vector xs = j.m_vJx;
		if (sinA > 0.000001)
		{
			vector axis = s * (1 / sinA);
			vector sv = axis * ang;
			j.m_fRawX = vector.Dot(sv, j.m_vJx);
			j.m_fRawZ = vector.Dot(sv, j.m_vJz);
			xs = Rodrigues(j.m_vJx, axis, ang);
		}
		else
		{
			j.m_fRawX = 0;
			j.m_fRawZ = 0;
		}
		j.m_fRawY = Math.Atan2(vector.Dot(Cross(xs, cx), cy), vector.Dot(xs, cx));
	}

	//! Rotation (parent frame) taking the current child axes to the target given by raw angles
	protected vector RotError(ARAG_RagJoint j, vector ca, vector cbY, vector cc, float rx, float ry, float rz)
	{
		vector ta = Rodrigues(j.m_vJx, j.m_vJy, ry);
		vector tb = j.m_vJy;
		vector tc = Rodrigues(j.m_vJz, j.m_vJy, ry);
		vector sv = j.m_vJx * rx + j.m_vJz * rz;
		float sa = sv.Length();
		if (sa > 0.00001)
		{
			vector sk = sv * (1 / sa);
			ta = Rodrigues(ta, sk, sa);
			tb = Rodrigues(tb, sk, sa);
			tc = Rodrigues(tc, sk, sa);
		}
		return (Cross(ca, ta) + Cross(cbY, tb) + Cross(cc, tc)) * 0.5;
	}

	//------------------------------------------------------------------------------------------------
	// Program, logging, debug draw
	//------------------------------------------------------------------------------------------------
	//! "name=flex(target)" per joint; withAll adds abd/twist
	protected string AnglesString(bool withAll)
	{
		string s = "";
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			if (withAll)
				s += string.Format("%1=%2/%3/%4(t%5) ", j.m_sName, Math.Round(j.Flex()), Math.Round(j.Abd()), Math.Round(j.Twist()), Math.Round(j.m_fTFlex));
			else
				s += string.Format("%1=%2 ", j.m_sName, Math.Round(j.Flex()));
		}
		return s;
	}

	protected void DrawBodies()
	{
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			vector mat[4];
			b.m_Ent.GetWorldTransform(mat);
			int col = 0xff60ff60;
			if (b.m_sName.EndsWith("L"))
				col = 0xff60a0ff;
			else if (b.m_sName.EndsWith("R"))
				col = 0xffff8060;
			float half = Math.Max(b.m_fLength * 0.5 - SEGMENT_GAP, 0.01);
			if (b.m_iShape == 1)
				DrawBox(mat, b.m_vBox, col);
			else if (b.m_iShape == 3 || b.m_iShape == 4)
			{
				vector c0 = FromFrame(b.m_vCapA, mat[0], mat[1], mat[2]) + mat[3];
				vector c1 = FromFrame(b.m_vCapB, mat[0], mat[1], mat[2]) + mat[3];
				vector cside = Cross(c1 - c0, vector.Up);
				if (cside.LengthSq() < 0.000001)
					cside = mat[2];
				cside = cside.Normalized() * b.m_fRadius;
				Shape.CreateSphere(col, sf, c0, b.m_fRadius);
				Shape.CreateSphere(col, sf, c1, b.m_fRadius);
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, c0 + cside, c1 + cside);
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, c0 - cside, c1 - cside);
			}
			else if (b.m_iShape == 2)
				Shape.CreateSphere(col, sf, mat[3], b.m_fRadius);
			else
			{
				vector e0 = mat[3] - mat[1] * (half - b.m_fRadius);
				vector e1 = mat[3] + mat[1] * (half - b.m_fRadius);
				Shape.CreateSphere(col, sf, e0, b.m_fRadius);
				Shape.CreateSphere(col, sf, e1, b.m_fRadius);
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, e0 + mat[0] * b.m_fRadius, e1 + mat[0] * b.m_fRadius);
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, e0 - mat[0] * b.m_fRadius, e1 - mat[0] * b.m_fRadius);
			}
		}

		if (!m_bLabels)
			return;
		DebugTextFlags fl = DebugTextFlags.ONCE | DebugTextFlags.CENTER | DebugTextFlags.FACE_CAMERA;
		foreach (ARAG_RagJoint j : m_aJoints)
		{
			ARAG_RagBody pb = m_aBodies[j.m_iParent];
			if (!pb.m_Ent)
				continue;
			vector p = FromFrame(j.m_vPivotLocal, pb.m_vAx0, pb.m_vAx1, pb.m_vAx2) + pb.m_vPos;
			DebugTextWorldSpace.Create(GetWorld(), string.Format("%1 %2", j.m_sName, Math.Round(j.Flex())), fl, p[0], p[1], p[2], 11, 0xFF00FFFF, 0xA0000000);
		}
	}

	protected void DrawBox(vector mat[4], vector size, int col)
	{
		vector hx = mat[0] * (size[0] * 0.5);
		vector hy = mat[1] * (size[1] * 0.5);
		vector hz = mat[2] * (size[2] * 0.5);
		vector c = mat[3];
		vector p[24];
		int n = 0;
		for (int i = 0; i < 4; i++)
		{
			float sa = 1;
			float sb = 1;
			if (i == 1 || i == 2)
				sa = -1;
			if (i >= 2)
				sb = -1;
			// edges along each axis
			p[n] = c + hx * sa + hz * sb - hy;		p[n + 1] = c + hx * sa + hz * sb + hy;		n += 2;
			p[n] = c + hy * sa + hz * sb - hx;		p[n + 1] = c + hy * sa + hz * sb + hx;		n += 2;
			p[n] = c + hx * sa + hy * sb - hz;		p[n + 1] = c + hx * sa + hy * sb + hz;		n += 2;
		}
		Shape.CreateSeparateLines(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, p, 24);
	}

	//------------------------------------------------------------------------------------------------
	// Replacing a character: teleport into its current pose, then skin
	//------------------------------------------------------------------------------------------------
	protected static vector BoneWorld(Animation anim, vector srcMat[4], string name)
	{
		vector mat[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex(name), mat))
			return srcMat[3];
		vector lp = mat[3];
		return srcMat[0] * lp[0] + srcMat[1] * lp[1] + srcMat[2] * lp[2] + srcMat[3];
	}

	//! Segment (world) a body covers in the character's CURRENT pose - same bodies as Build, live bones
	protected void CurrentSegment(Animation anim, vector srcMat[4], string body, out vector a, out vector b)
	{
		string side = "Left";
		if (body.EndsWith("R"))
			side = "Right";
		string n = body;
		if (n.EndsWith("L") || n.EndsWith("R"))
			n = n.Substring(0, n.Length() - 1);

		if (n == "pelvis")
		{
			vector h = BoneWorld(anim, srcMat, "Hips");
			b = BoneWorld(anim, srcMat, "Spine1");
			a = h - (b - h).Normalized() * 0.1;
		}
		else if (m_bSimpleBody && n == "chest") { a = BoneWorld(anim, srcMat, "Spine1"); b = BoneWorld(anim, srcMat, "Neck1"); }
		else if (m_bSimpleBody && n == "head")
		{
			vector nk1 = BoneWorld(anim, srcMat, "Neck1");
			vector hd1 = BoneWorld(anim, srcMat, "Head");
			a = nk1;
			b = hd1 + (hd1 - nk1).Normalized() * 0.22;
		}
		else if (m_bSimpleBody && n == "foreArm")
		{
			vector fa1 = BoneWorld(anim, srcMat, side + "ForeArm");
			vector hn1 = BoneWorld(anim, srcMat, side + "Hand");
			a = fa1;
			b = hn1 + (hn1 - fa1).Normalized() * 0.17;
		}
		else if (n == "spineLow") { a = BoneWorld(anim, srcMat, "Spine1"); b = BoneWorld(anim, srcMat, "Spine3"); }
		else if (n == "spineHigh") { a = BoneWorld(anim, srcMat, "Spine3"); b = BoneWorld(anim, srcMat, "Spine5"); }
		else if (n == "chest") { a = BoneWorld(anim, srcMat, "Spine5"); b = BoneWorld(anim, srcMat, "Neck1"); }
		else if (n == "neck") { a = BoneWorld(anim, srcMat, "Neck1"); b = BoneWorld(anim, srcMat, "Head"); }
		else if (n == "head")
		{
			vector nk = BoneWorld(anim, srcMat, "Neck1");
			a = BoneWorld(anim, srcMat, "Head");
			b = a + (a - nk).Normalized() * 0.22;
		}
		else if (n == "clavicle") { a = BoneWorld(anim, srcMat, side + "Shoulder"); b = BoneWorld(anim, srcMat, side + "Arm"); }
		else if (n == "upperArm") { a = BoneWorld(anim, srcMat, side + "Arm"); b = BoneWorld(anim, srcMat, side + "ForeArm"); }
		else if (n == "foreArm") { a = BoneWorld(anim, srcMat, side + "ForeArm"); b = BoneWorld(anim, srcMat, side + "Hand"); }
		else if (n == "hand")
		{
			vector fa = BoneWorld(anim, srcMat, side + "ForeArm");
			a = BoneWorld(anim, srcMat, side + "Hand");
			b = a + (a - fa).Normalized() * 0.17;
		}
		else if (n == "thigh") { a = BoneWorld(anim, srcMat, side + "Leg"); b = BoneWorld(anim, srcMat, side + "Knee"); }
		else if (n == "shin") { a = BoneWorld(anim, srcMat, side + "Knee"); b = BoneWorld(anim, srcMat, side + "Foot"); }
		else if (n == "foot") { a = BoneWorld(anim, srcMat, side + "Foot"); b = BoneWorld(anim, srcMat, side + "Toe"); }
	}

	//! Moves every body into the character's current pose (zero velocity) and records, for each skinned
	//! bone, its matrix in its driving body's frame - the skin then follows the bodies exactly.
	bool TeleportToCharacter(IEntity source)
	{
		Animation anim = source.GetAnimation();
		if (!anim)
			return false;
		vector srcMat[4];
		source.GetWorldTransform(srcMat);
		InitSkinMap();

		// Rotations come from the live bone segments. Positions are CHAINED: each child body starts exactly
		// at its joint pivot on the already placed parent, so no joint is pulled apart (our segment
		// lengths differ from the soldier's bones; placing bodies independently made the solver snap them).
		int n = m_aBodies.Count();
		array<vector> mats = {};
		for (int i = 0; i < n; i++)
		{
			ARAG_RagBody b = m_aBodies[i];
			vector a;
			vector e;
			CurrentSegment(anim, srcMat, b.m_sName, a, e);
			vector fx;
			vector fy;
			vector fz;
			SegmentFrame(a, e, srcMat[0], srcMat[2], fx, fy, fz);
			mats.Insert(fx);
			mats.Insert(fy);
			mats.Insert(fz);
			mats.Insert(a + fy * (b.m_fLength * 0.5));	// provisional (kept only for the root)
		}
		// HINGES: a bent elbow / knee bends about the axis perpendicular to both segments - not about the
		// character's right. A rifle-holding arm is rotated inward, so its elbow bend read as 45-79 deg SIDEWAYS
		// on a locked axis and the spring-back then swung the forearm round (hundreds of spikes on take-over).
		// Upper arm + forearm (thigh + shin) take that axis as X, signed so the bend reads as flexion; the
		// hand / foot inherit the forearm / shin X so their locked twist starts near zero. Straight limbs (< ~10
		// deg) keep the character-right reference. Parent-first order: elbow before wrist, knee before ankle.
		foreach (ARAG_RagJoint hj : m_aJoints)
		{
			bool isHinge = hj.m_sName.StartsWith("elbow") || hj.m_sName.StartsWith("knee");
			bool isEnd = hj.m_sName.StartsWith("wrist") || hj.m_sName.StartsWith("ankle");
			if (!isHinge && !isEnd)
				continue;
			int hp = hj.m_iParent * 4;
			vector xNew;
			if (isHinge)
			{
				vector nrm = Cross(mats[hp + 1], mats[hj.m_iChild * 4 + 1]);
				if (nrm.Length() < 0.17)
					continue;
				xNew = nrm.Normalized() * hj.m_fFlexSign;
				SetFrameX(mats, hj.m_iParent, xNew);
			}
			else
				xNew = mats[hp];
			SetFrameX(mats, hj.m_iChild, xNew);
		}

		float maxShift = 0;
		string maxShiftName = "";
		foreach (ARAG_RagJoint j : m_aJoints)	// parent-first order
		{
			int pj = j.m_iParent * 4;
			int cj = j.m_iChild * 4;
			vector pivot = FromFrame(j.m_vPivotLocal, mats[pj], mats[pj + 1], mats[pj + 2]) + mats[pj + 3];
			vector centre = pivot + mats[cj + 1] * (m_aBodies[j.m_iChild].m_fLength * 0.5);
			float shift = vector.Distance(centre, mats[cj + 3]);
			if (shift > maxShift)
			{
				maxShift = shift;
				maxShiftName = m_aBodies[j.m_iChild].m_sName;
			}
			mats[cj + 3] = centre;
		}

		// GROUND CLEARANCE: the bodies are not the mesh - a foot box can sit lower than his sole. Starting inside
		// the ground, the contact shoves it out on the first step (feet spinning / sliding). Lift everything so
		// the lowest body near the terrain clears it by GROUND_CLEAR.
		float lowest = 1e9;
		for (int g0 = 0; g0 < n; g0++)
		{
			ARAG_RagBody gb = m_aBodies[g0];
			if (!gb.m_Ent || !gb.m_Ent.GetPhysics())
				continue;
			vector gm[4];
			for (int r1 = 0; r1 < 4; r1++)
				gm[r1] = mats[g0 * 4 + r1];
			gb.m_Ent.SetWorldTransform(gm);
			vector gmn;
			vector gmx;
			gb.m_Ent.GetPhysics().GetGeomWorldBounds(0, gmn, gmx);
			float surf = GetWorld().GetSurfaceY(gm[3][0], gm[3][2]);
			lowest = Math.Min(lowest, gmn[1] - surf);
		}
		if (lowest < GROUND_CLEAR && lowest > -0.3)
		{
			float lift = GROUND_CLEAR - lowest;
			for (int g1 = 0; g1 < n; g1++)
				mats[g1 * 4 + 3] = mats[g1 * 4 + 3] + vector.Up * lift;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] take-over: lifted %2 m (a body started %3 m inside the ground)", m_sTag, lift, -lowest), LogLevel.WARNING);
		}

		for (int i2 = 0; i2 < n; i2++)
		{
			ARAG_RagBody bb = m_aBodies[i2];
			if (!bb.m_Ent)
				continue;
			vector mat[4];
			for (int r0 = 0; r0 < 4; r0++)
				mat[r0] = mats[i2 * 4 + r0];
			bb.m_Ent.SetWorldTransform(mat);
			vector half = mat[1] * (bb.m_fLength * 0.5);
			bb.m_vA = mat[3] - half;
			bb.m_vB = mat[3] + half;
			bb.m_bPrevValid = false;
			Physics ph = bb.m_Ent.GetPhysics();
			if (ph)
			{
				// keep the fall going: inherit the motion the game's ragdoll gave his bones (else zero)
				vector lin = vector.Zero;
				vector ang = vector.Zero;
				if (m_bBonePrevValid)
				{
					vector va;
					vector vb;
					SegmentVelocity(bb.m_sName, va, vb);
					lin = (va + vb) * 0.5;
					// spin from the ends' relative motion across the segment (twist not recoverable)
					ang = Cross(mat[1], vb - va) / Math.Max(bb.m_fLength, 0.05);
					float sp = lin.Length();
					if (sp > MAX_HANDOVER_SPEED)
						lin = lin * (MAX_HANDOVER_SPEED / sp);
					float wl = ang.Length();
					if (wl > 30)
						ang = ang * (30 / wl);
				}
				ph.SetVelocity(lin);
				ph.SetAngularVelocity(ang);
			}

			// skinned bones driven by this body: offset = inverse(body) * boneWorld
			for (int k = 0; k < m_aSkinBones.Count(); k++)
			{
				if (m_aSkinBody[k] != i2)
					continue;
				vector bm[4];
				if (!anim.GetBoneMatrix(anim.GetBoneIndex(m_aSkinBones[k]), bm))
					continue;
				vector bw[4];
				Math3D.MatrixMultiply4(srcMat, bm, bw);
				vector off[4];
				Math3D.MatrixInvMultiply4(mat, bw, off);
				for (int r = 0; r < 4; r++)
					m_aSkinOffset[k * 4 + r] = off[r];
			}
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] teleport: bodies chained through joint pivots (largest move off its bone %2 m: %3)", m_sTag, maxShift, maxShiftName), LogLevel.WARNING);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] teleported into %2's pose", m_sTag, source), LogLevel.WARNING);
		return true;
	}

	protected void AddSkinBone(string bone, string parent, string body)
	{
		m_aSkinBones.Insert(bone);
		m_aSkinParent.Insert(m_aSkinBones.Find(parent));
		m_aSkinBody.Insert(FindBody(body));
		for (int r = 0; r < 4; r++)
			m_aSkinOffset.Insert(vector.Zero);
	}

	//! Reforger bone hierarchy (parent-first) and the body driving each bone ("" = bind offset from parent)
	protected void InitSkinMap()
	{
		if (!m_aSkinBones.IsEmpty())
			return;
		AddSkinBone("Hips", "", "pelvis");
		AddSkinBone("Spine1", "Hips", "spineLow");
		AddSkinBone("Spine2", "Spine1", "");
		AddSkinBone("Spine3", "Spine2", "spineHigh");
		AddSkinBone("Spine4", "Spine3", "");
		AddSkinBone("Spine5", "Spine4", "chest");
		AddSkinBone("Neck1", "Spine5", "neck");
		AddSkinBone("Neck2", "Neck1", "");
		AddSkinBone("Neck3", "Neck2", "");
		AddSkinBone("Head", "Neck3", "head");
		for (int s = 0; s < 2; s++)
		{
			string side = "Left";
			string t = "L";
			if (s == 1)
			{
				side = "Right";
				t = "R";
			}
			AddSkinBone(side + "Shoulder", "Spine5", "clavicle" + t);
			AddSkinBone(side + "Arm", side + "Shoulder", "upperArm" + t);
			AddSkinBone(side + "ForeArm", side + "Arm", "foreArm" + t);
			AddSkinBone(side + "Hand", side + "ForeArm", "hand" + t);
			AddSkinBone(side + "Leg", "Hips", "thigh" + t);
			AddSkinBone(side + "Knee", side + "Leg", "shin" + t);
			AddSkinBone(side + "Foot", side + "Knee", "foot" + t);
			AddSkinBone(side + "Toe", side + "Foot", "");
		}
	}

	//! Spawns a mesh-only entity (same skeleton) to be posed from the bodies; records its bind pose
	bool AddSkin(ResourceName prefab)
	{
		Resource res = Resource.Load(prefab);
		if (!res || !res.IsValid())
		{
			ARAG_Log.V("[ActiveRagdoll][rag] invalid skin prefab " + prefab, LogLevel.ERROR);
			return false;
		}
		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		GetWorldTransform(params.Transform);
		IEntity skin = GetGame().SpawnEntityPrefab(res, GetWorld(), params);
		if (!skin || !skin.GetAnimation())
		{
			ARAG_Log.V("[ActiveRagdoll][rag] skin has no Animation: " + prefab, LogLevel.ERROR);
			return false;
		}
		// a spawned mesh-only entity is not ACTIVE, so the engine never commits bone overrides on it
		// (IEntity.Update docs: entities are updated automatically only with the ACTIVE flag)
		skin.SetFlags(EntityFlags.ACTIVE, false);
		RecordSkin(skin, prefab, false);
		return true;
	}

	//! Uses the SOLDIER himself as the skin: uniform, gear and weapon come along (they are skinned to /
	//! attached on his skeleton). His movement controller and collision are switched off; his animation
	//! is frozen too: his bone read-back includes our override, so the base pose is captured once.
	//! Call AFTER TeleportToCharacter (that records the bone offsets from this same pose).
	bool AddSoldierSkin(IEntity soldier, bool dropWeapon = false)
	{
		if (!soldier || !soldier.GetAnimation())
			return false;
		string frozen = "";
		// NOTE: unlike a mesh entity, the soldier's bone read-back INCLUDES our override, so his base pose
		// must be captured once (now, same pose TeleportToCharacter recorded) and his animation frozen;
		// re-reading it every frame fed our override back in and blew him to 1e12 m.
		// optional forced drop (vanilla drops the weapon natively on death; a WOUNDED soldier keeps it):
		// the game's DropWeapon before his controller is switched off, force-detached 0.5 s later if needed
		CharacterControllerComponent ctl = CharacterControllerComponent.Cast(soldier.FindComponent(CharacterControllerComponent));
		BaseWeaponManagerComponent wm = BaseWeaponManagerComponent.Cast(soldier.FindComponent(BaseWeaponManagerComponent));
		if (dropWeapon && ctl && wm)
		{
			WeaponSlotComponent slot = wm.GetCurrentSlot();
			if (slot && slot.GetWeaponEntity())
			{
				m_DroppedWeapon = slot.GetWeaponEntity();
				ctl.DropWeapon(slot);
				m_fWeaponCheck = 0.5;
			}
		}
		m_SkinSoldier = soldier;
		m_bHadSoldier = true;

		GenericComponent ac = GenericComponent.Cast(soldier.FindComponent(CharacterAnimationComponent));
		if (ac)
		{
			ac.Deactivate(soldier);
			frozen += " animation";
		}
		GenericComponent cc = GenericComponent.Cast(soldier.FindComponent(CharacterControllerComponent));
		if (cc)
		{
			cc.Deactivate(soldier);
			frozen += " controller";
		}
		Physics sp = soldier.GetPhysics();
		if (sp)
		{
			m_eSoldierSim = sp.GetSimulationState();
			m_iSoldierLayer = sp.GetInteractionLayer();
			if (ARAG_RagdollSettings.s_bHitCollidersFollow)
			{
				// his body stays in the collision world (his controller keeps it where he was taken over; his entity is
				// pinned to it, the pose goes into his bones). PER SHAPE: his HIT COLLIDERS keep only what bullets /
				// sight use; every other shape (his movement capsule - it stays at the take-over spot) gets NO layers,
				// or it blocks walkers and weapons where he stood
				int fire = EPhysicsLayerDefs.Projectile | EPhysicsLayerDefs.FireGeometry | EPhysicsLayerDefs.ViewGeometry;
				// (the body's mask is set inside, after the shapes' own layers are recorded and before they are set)
				string shapes = SoldierShapesForHits(soldier, sp, fire);
				sp.ChangeSimulationState(SimulationState.COLLISION);
				m_bSoldierKinematic = true;
				m_bDriveSoldierPhysics = true;
				frozen += string.Format(" collision (hit colliders follow him: entity pinned to his body; %1)", shapes);
			}
			else
			{
				sp.ChangeSimulationState(SimulationState.NONE);
				frozen += " collision";
			}
		}
		soldier.SetFlags(EntityFlags.ACTIVE, false);
		RecordSkin(soldier, "soldier", false);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] soldier used as skin (switched off:%2)", m_sTag, frozen), LogLevel.WARNING);
		return true;
	}

	//! The game's DropWeapon may need the (now frozen) controller: if the weapon is still attached to the
	//! soldier, detach it and let it fall as a physics object
	protected void CheckWeaponDrop()
	{
		if (!m_DroppedWeapon || !m_SkinSoldier)
			return;
		bool attached = false;
		IEntity up = m_DroppedWeapon.GetParent();
		while (up)
		{
			if (up == m_SkinSoldier)
			{
				attached = true;
				break;
			}
			up = up.GetParent();
		}
		if (!attached)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] weapon dropped by the game", m_sTag), LogLevel.WARNING);
			return;
		}
		m_DroppedWeapon.GetParent().RemoveChild(m_DroppedWeapon, true);
		Physics wp = m_DroppedWeapon.GetPhysics();
		string state = "no physics - it will hang in the air";
		if (wp)
		{
			wp.ChangeSimulationState(SimulationState.SIMULATION);
			wp.SetActive(ActiveState.ACTIVE);
			int hi = FindBody("handR");
			if (hi >= 0 && m_aBodies[hi].m_Ent)
			{
				Physics hp = m_aBodies[hi].m_Ent.GetPhysics();
				if (hp)
					wp.SetVelocity(hp.GetVelocity());
			}
			state = string.Format("dynamic %1", wp.IsDynamic());
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] weapon still held after DropWeapon -> detached (%2)", m_sTag, state), LogLevel.WARNING);
	}

	//! Records a skin's base pose (bind for a mesh, current animated pose for a soldier)
	protected void RecordSkin(IEntity skin, string label, bool live)
	{
		InitSkinMap();
		Animation anim = skin.GetAnimation();
		int found = 0;
		string parentCheck = "";
		for (int k = 0; k < m_aSkinBones.Count(); k++)
		{
			TNodeId id = anim.GetBoneIndex(m_aSkinBones[k]);
			vector lm[4];
			vector mm[4];
			bool ok = anim.GetBoneMatrix(id, mm) && anim.GetBoneLocalMatrix(id, lm);
			if (ok)
				found++;
			else
				id = -1;
			m_aSkinIds.Insert(id);
			vector invL[4];
			vector realParent[4];
			Math3D.MatrixIdentity4(realParent);
			if (ok)
			{
				Math3D.MatrixGetInverse4(lm, invL);
				Math3D.MatrixMultiply4(mm, invL, realParent);
			}
			for (int r = 0; r < 4; r++)
			{
				m_aBindLocal.Insert(lm[r]);
				m_aBindModel.Insert(mm[r]);
				m_aBindParent.Insert(realParent[r]);
			}
			// validate the hard-coded parent: local should equal inverse(parent model) * model
			int pk = m_aSkinParent[k];
			if (ok && pk >= 0)
			{
				int base = (m_aSkins.Count() * m_aSkinBones.Count() + pk) * 4;
				vector pm[4];
				for (int q = 0; q < 4; q++)
					pm[q] = m_aBindModel[base + q];
				vector rel[4];
				Math3D.MatrixInvMultiply4(pm, mm, rel);
				float dev = vector.Distance(rel[3], lm[3]) + vector.Distance(rel[1], lm[1]);
				if (dev > 0.01)
					parentCheck += string.Format(" %1(dev %2)", m_aSkinBones[k], dev);
			}
		}
		m_aSkins.Insert(skin);
		m_aSkinLive.Insert(live);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin %2: %3/%4 bones found; bones with an unlisted parent (twist/roll bones, handled via bind matrices):%5", m_sTag, label, found, m_aSkinBones.Count(), parentCheck), LogLevel.WARNING);
	}

	//! Animated skin: refresh its base pose (local, model, real parent) from what the animation shows now
	protected void RefreshLiveBind(Animation anim, int si)
	{
		int nb = m_aSkinBones.Count();
		for (int k = 0; k < nb; k++)
		{
			int id = m_aSkinIds[si * nb + k];
			if (id == -1)
				continue;
			vector lm[4];
			vector mm[4];
			if (!anim.GetBoneMatrix(id, mm) || !anim.GetBoneLocalMatrix(id, lm))
				continue;
			vector invL[4];
			vector rp[4];
			Math3D.MatrixGetInverse4(lm, invL);
			Math3D.MatrixMultiply4(mm, invL, rp);
			int base = (si * nb + k) * 4;
			for (int r = 0; r < 4; r++)
			{
				m_aBindLocal[base + r] = lm[r];
				m_aBindModel[base + r] = mm[r];
				m_aBindParent[base + r] = rp[r];
			}
		}
	}

	protected void BindRows(array<vector> arr, int index, out vector m[4])
	{
		for (int r = 0; r < 4; r++)
			m[r] = arr[index * 4 + r];
	}

	//! FEATHERSTONE: build our solver from THIS ragdoll's bodies and joints in their current pose, then let it
	//! move them. Link frame = the joint's anatomical frame (x flex, y twist, z sideways) as attached to the parent;
	//! the pelvis link is world-aligned at its body centre. Hinges: knees, elbows, ankles, wrists (about flex).
	//! Limits = the joint's own (raw convention, deg). Contact spheres along each capsule; four sole spheres per
	//! foot. The Bullet bodies switch to collision-only and follow our pose; the skin is posed as before.
	//! MOTION RECORDER: a live character's pose in OUR joint coordinates (the model built by StartFeatherstone).
	//! Body frames from his bones exactly as TeleportToCharacter does (segments, hinge axes); each link frame =
	//! its body frame x the build's body-to-link offset; joint = (parent link x rest rotation)^T x child link.
	//! out: root position (world), root orientation quaternion, then per non-root link 4 values (ball: w x y z)
	//! or 1 (hinge: angle about its axis), link order. Returns false without a model or a skeleton.
	bool SampleFsPose(IEntity source, out vector rootPos, array<float> outQ, array<vector> outLR = null)
	{
		if (!m_Fs)
			return false;
		Animation anim = source.GetAnimation();
		if (!anim)
			return false;
		vector srcMat[4];
		source.GetWorldTransform(srcMat);
		int n = m_aBodies.Count();
		array<vector> mats = {};
		// TORSO / HEAD: his right from the BONE (the game turns his hips toward a sidestep while he keeps aiming;
		// the character's facing would put all of that on the hips). Which bone axis is his right: found on the
		// first sample (the build pose, where bone and character agree)
		bool first = !m_aMcAxis;
		if (first)
			m_aMcAxis = {};
		array<int> parentOf = {};
		for (int pi = 0; pi < n; pi++)
			parentOf.Insert(-1);
		foreach (ARAG_RagJoint pjn : m_aJoints)
			parentOf[pjn.m_iChild] = pjn.m_iParent;
		for (int i = 0; i < n; i++)
		{
			ARAG_RagBody b = m_aBodies[i];
			vector a;
			vector e;
			CurrentSegment(anim, srcMat, b.m_sName, a, e);
			// LIMBS: sideways from the PARENT body (arms from the chest, legs from the pelvis), so a turned torso
			// does not show up as twist in every limb joint; torso / head: from their own bone (below)
			vector right = srcMat[0];
			int pb = parentOf[i];
			if (pb >= 0 && pb < i)
				right = mats[pb * 4];
			string bone = McBone(b.m_sName);
			if (bone != "")
			{
				vector bm[4];
				if (anim.GetBoneMatrix(anim.GetBoneIndex(bone), bm))
				{
					vector bw[4];
					Math3D.MatrixMultiply4(srcMat, bm, bw);
					if (first)
					{
						int best = 0;
						float bd = 0;
						for (int k = 0; k < 3; k++)
						{
							float d = vector.Dot(bw[k].Normalized(), srcMat[0]);
							if (Math.AbsFloat(d) > Math.AbsFloat(bd))
							{
								bd = d;
								best = k;
							}
						}
						int code = best + 1;
						if (bd < 0)
							code = -code;
						m_aMcAxis.Insert(code);
					}
					int ax = m_aMcAxis[i];
					int ai = Math.AbsInt(ax) - 1;
					right = bw[ai].Normalized();
					if (ax < 0)
						right = right * -1;
				}
				else if (first)
					m_aMcAxis.Insert(0);
			}
			else if (first)
				m_aMcAxis.Insert(0);
			vector fx;
			vector fy;
			vector fz;
			SegmentFrame(a, e, right, srcMat[2], fx, fy, fz);
			mats.Insert(fx);
			mats.Insert(fy);
			mats.Insert(fz);
			mats.Insert(a + fy * (b.m_fLength * 0.5));
		}
		foreach (ARAG_RagJoint hj : m_aJoints)
		{
			bool isHinge = hj.m_sName.StartsWith("elbow") || hj.m_sName.StartsWith("knee");
			bool isEnd = hj.m_sName.StartsWith("wrist") || hj.m_sName.StartsWith("ankle");
			if (!isHinge && !isEnd)
				continue;
			int hp = hj.m_iParent * 4;
			vector xNew;
			if (isHinge)
			{
				vector nrm = Cross(mats[hp + 1], mats[hj.m_iChild * 4 + 1]);
				if (nrm.Length() < 0.17)
					continue;
				xNew = nrm.Normalized() * hj.m_fFlexSign;
				SetFrameX(mats, hj.m_iParent, xNew);
			}
			else
				xNew = mats[hp];
			SetFrameX(mats, hj.m_iChild, xNew);
		}
		// link frames (rows), per FS link
		int nl = m_Fs.m_aL.Count();
		array<vector> LR = {};
		for (int z = 0; z < nl * 3; z++)
			LR.Insert(vector.Zero);
		for (int bi = 0; bi < n; bi++)
		{
			int li = m_aFsLink[bi];
			if (li < 0)
				continue;
			vector o0 = m_aFsOff[bi * 4];
			vector o1 = m_aFsOff[bi * 4 + 1];
			vector o2 = m_aFsOff[bi * 4 + 2];
			vector b0 = mats[bi * 4];
			vector b1 = mats[bi * 4 + 1];
			vector b2 = mats[bi * 4 + 2];
			// R_link = sum_k b_k o_k^T  (the body axes are R_link x the offset axes)
			vector Rs[3];
			Rs[0] = o0 * b0[0] + o1 * b1[0] + o2 * b2[0];
			Rs[1] = o0 * b0[1] + o1 * b1[1] + o2 * b2[1];
			Rs[2] = o0 * b0[2] + o1 * b1[2] + o2 * b2[2];
			// the sampled frame (bone-based torso) differs from the model's (built from his facing) by a FIXED
			// body-attached rotation: measured on the first sample (the build pose), applied ever after
			if (!m_aMcCorr)
			{
				m_aMcCorr = {};
				for (int zc = 0; zc < m_Fs.m_aL.Count() * 3; zc++)
					m_aMcCorr.Insert(vector.Zero);
			}
			vector Cc[3];
			if (first)
			{
				vector Rm[3];
				ARAG_FsRagdoll.Copy3(m_Fs.m_aL[li].m_R, Rm);
				ARAG_FsRagdoll.MulTA(Rs, Rm, Cc);
				m_aMcCorr[li * 3] = Cc[0];
				m_aMcCorr[li * 3 + 1] = Cc[1];
				m_aMcCorr[li * 3 + 2] = Cc[2];
			}
			Cc[0] = m_aMcCorr[li * 3];
			Cc[1] = m_aMcCorr[li * 3 + 1];
			Cc[2] = m_aMcCorr[li * 3 + 2];
			vector Rf[3];
			ARAG_FsRagdoll.Mul(Rs, Cc, Rf);
			LR[li * 3] = Rf[0];
			LR[li * 3 + 1] = Rf[1];
			LR[li * 3 + 2] = Rf[2];
			if (li == 0)
			{
				vector R0[3];
				R0[0] = LR[0];
				R0[1] = LR[1];
				R0[2] = LR[2];
				rootPos = mats[bi * 4 + 3] - ARAG_FsRagdoll.MV(R0, m_aFsOff[bi * 4 + 3]);
				// the model was built after the take-over lifted the bodies clear of the ground: same offset here
				if (first)
					m_vMcRootCorr = m_Fs.m_vOrigin + m_Fs.m_aL[0].m_vP - rootPos;
				rootPos = rootPos + m_vMcRootCorr;
			}
		}
		outQ.Clear();
		vector Rroot[3];
		Rroot[0] = LR[0];
		Rroot[1] = LR[1];
		Rroot[2] = LR[2];
		float rq[4];
		ARAG_FsRagdoll.RowsToQuat(Rroot, rq);
		for (int k = 0; k < 4; k++)
			outQ.Insert(rq[k]);
		for (int j = 1; j < nl; j++)
		{
			ARAG_FsLink l = m_Fs.m_aL[j];
			vector Rp[3];
			Rp[0] = LR[l.m_iParent * 3];
			Rp[1] = LR[l.m_iParent * 3 + 1];
			Rp[2] = LR[l.m_iParent * 3 + 2];
			vector Rc[3];
			Rc[0] = LR[j * 3];
			Rc[1] = LR[j * 3 + 1];
			Rc[2] = LR[j * 3 + 2];
			vector Pr[3];
			ARAG_FsRagdoll.Mul(Rp, l.m_Rr, Pr);
			vector Rq[3];
			ARAG_FsRagdoll.MulTA(Pr, Rc, Rq);
			if (l.m_iType == 1)
			{
				float qq[4];
				ARAG_FsRagdoll.RowsToQuat(Rq, qq);
				for (int k2 = 0; k2 < 4; k2++)
					outQ.Insert(qq[k2]);
			}
			else
			{
				vector q1 = Rq[1];
				vector q2 = Rq[2];
				outQ.Insert(Math.Atan2(q2[1], q1[1]));
			}
		}
		if (outLR)
		{
			outLR.Clear();
			foreach (vector lrow : LR)
				outLR.Insert(lrow);
		}
		return true;
	}

	//! recorder: the bone whose orientation gives a torso / head body its sideways axis ("" = the character's right)
	protected static string McBone(string body)
	{
		if (body == "pelvis")
			return "Hips";
		if (body == "spineLow")
			return "Spine1";
		if (body == "spineHigh")
			return "Spine3";
		if (body == "chest")
			return "Spine5";
		if (body == "neck")
			return "Neck1";
		if (body == "head")
			return "Head";
		return "";
	}

	//! MOTION RECORDER: our bodies take no part in the world (the ghost walks through where they were left)
	void SetBodiesCollide(bool on)
	{
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			Physics ph = b.m_Ent.GetPhysics();
			if (ph && !on)
				ph.SetInteractionLayer(0);
		}
	}

	//! the automatic switch after a take-over: limp, or balancing with the trained net
	protected void StartFsAuto()
	{
		if (!StartFeatherstone(0))
			return;
		StartRelease();
		m_sFsPolicy = ARAG_RagdollSettings.Resolve(m_sFsPolicy);
		string how = "limp";
		if ((m_bFsBalance || m_bFate) && ARAG_FsAmpPolicy.IsAmpFile(m_sFsPolicy))
		{
			// the AMP net (fs_amp.py, distilled): goal velocity = the director's (zero = stand)
			ARAG_FsAmpPolicy amp = ARAG_FsAmpPolicy.Create(m_sFsPolicy);
			bool oldNet = !ARAG_FsStudentPolicy.Cast(amp);
			if (oldNet)
				ARAG_Log.V(string.Format("[ActiveRagdoll][fs] %1 is an AMP net (\"fsamp\"): those were trained on the removed OLD reference model - not used, he goes limp. Pick a student net (\"fsstudent\")", m_sFsPolicy), LogLevel.ERROR);
			if (!oldNet && amp.Load(m_sFsPolicy, m_Fs))
			{
				if (m_bFate)
				{
					// HOW HE GOES DOWN: the FATE TABLE (director FATE DESIGN) - inputs -> a fate -> its driver
					m_FsAmp = amp;
					ApplyFate(true);
				}
				amp.SetGoalHeading(m_Fs, m_vFsGoal[0], m_vFsGoal[2]);
				amp.m_iWeapon = m_iWeapon;
				amp.m_fWeaponKg = m_fWeaponKg;
				amp.m_fStance = m_fStance;
				// the STUDENT works in the character's frame: the game soldier's heading at the take-over
				ARAG_FsStudentPolicy stu = ARAG_FsStudentPolicy.Cast(amp);
				if (stu && m_SkinSoldier)
				{
					vector cm4[4];
					m_SkinSoldier.GetWorldTransform(cm4);
					vector cf = cm4[2];
					stu.SetCharacterYaw(Math.Atan2(cf[0], cf[2]));
				}
				if (m_bFsGoalFromMotion && (m_bBonePrevValid || m_vCharVel.Length() > 0.05))
				{
					// keep doing what he was doing: his own (hips) velocity, horizontal; slower than 0.3 m/s = stand
					vector hv = m_vCharVel;
					if (m_bBonePrevValid)
						hv = BoneVel("Hips");
					hv[1] = 0;
					if (hv.Length() < 0.3)
						hv = vector.Zero;
					if (hv.Length() > amp.m_fVmax)
						hv = hv.Normalized() * amp.m_fVmax;	// the net's own goal range (v_max in its file)
					amp.m_vGoalW = hv;
					how = string.Format("AMP net %1, goal = his motion %2 m/s", m_sFsPolicy, hv.Length());
				}
				else if (m_SkinSoldier)
				{
					// x = his right, z = his forward: the CHARACTER's facing (the game turns his hips while walking)
					vector sm[4];
					m_SkinSoldier.GetWorldTransform(sm);
					vector fr = sm[0];
					vector ff = sm[2];
					fr[1] = 0;
					ff[1] = 0;
					fr.Normalize();
					ff.Normalize();
					amp.m_vGoalW = fr * m_vFsGoal[0] + ff * m_vFsGoal[2];
				}
				m_FsAmp = amp;
				// the take-over's target: a FATE decides what becomes of it (inherit / zero / fade to 0)
				amp.m_vGoalTake = amp.m_vGoalW;
				amp.m_bGoalTake = true;
				if (m_bFate && m_Fate)
					m_Fate.ApplyTo(amp);
				how = string.Format("AMP net %1, goal (right, forward) %2, %3 m/s", m_sFsPolicy, m_vFsGoal[0], m_vFsGoal[2]);
			}
			else
				how = "LIMP - the AMP net did not load: " + m_sFsPolicy;
		}
		else if (m_bFsBalance)
		{
			ARAG_FsPolicy pol = new ARAG_FsPolicy();
			if (pol.Load(m_sFsPolicy, m_Fs))
			{
				m_FsPolicy = pol;
				how = "balancing with " + m_sFsPolicy;
			}
			else
				how = "LIMP - the balance net did not load: " + m_sFsPolicy;
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] on our solver: %2", m_sTag, how), LogLevel.WARNING);
	}

	//------------------------------------------------------------------------------------------------
	// REFERENCE MODEL: every take-over runs the SAME model the net trained on (ARAG_FsRefSym.txt: the symmetric
	// null-stance model, symmetric_ref.py). His pose at the take-over is measured in its joints exactly as the
	// recorder measures the training clips: joints relative to the idle rest, root relative to the reference's facing.
	//------------------------------------------------------------------------------------------------
	bool m_bFsNoRef;			//!< build the model from his current pose (the recorder making the reference)
	IEntity m_FsPoseSource;		//!< whose skeleton gives the pose (default: the soldier we skin)

	protected static vector V3At(array<string> t, int k)
	{
		return Vector(t[k].ToFloat(), t[k + 1].ToFloat(), t[k + 2].ToFloat());
	}

	protected static string V3S(vector v)
	{
		return string.Format(" %1 %2 %3", v[0], v[1], v[2]);
	}

	//! the recorder, after its first sample: the model + what maps any later pose into it
	bool SaveFsRef(string path)
	{
		if (!m_Fs || !m_aMcAxis || !m_aMcCorr)
			return false;
		m_Fs.Export(path);
		FileHandle f = FileIO.OpenFile(path, FileMode.APPEND);
		if (!f)
			return false;
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			string ln = string.Format("body %1 %2 %3", i, m_aBodies[i].m_sName, m_aFsLink[i]);
			for (int r = 0; r < 4; r++)
				ln += V3S(m_aFsOff[i * 4 + r]);
			f.WriteLine(ln);
			f.WriteLine(string.Format("mcaxis %1 %2", i, m_aMcAxis[i]));
		}
		for (int li = 0; li < m_Fs.m_aL.Count(); li++)
			f.WriteLine(string.Format("mccorr %1", li) + V3S(m_aMcCorr[li * 3]) + V3S(m_aMcCorr[li * 3 + 1]) + V3S(m_aMcCorr[li * 3 + 2]));
		f.WriteLine("rootcorr" + V3S(m_vMcRootCorr));
		f.Close();
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] REFERENCE MODEL saved: %2 (%3 links)", m_sTag, path, m_Fs.m_aL.Count()), LogLevel.WARNING);
		return true;
	}

	//! the weapon in his hands: 0 none, 1 pistol (WT_HANDGUN), 2 rifle (any other); its weight in kg (inventory)
	static int WeaponInfo(IEntity character, out float kg)
	{
		kg = 0;
		BaseWeaponManagerComponent wm = BaseWeaponManagerComponent.Cast(character.FindComponent(BaseWeaponManagerComponent));
		if (!wm || !wm.GetCurrentSlot())
			return 0;
		IEntity w = wm.GetCurrentSlot().GetWeaponEntity();
		if (!w)
			return 0;
		int type = 2;
		BaseWeaponComponent wc = BaseWeaponComponent.Cast(w.FindComponent(BaseWeaponComponent));
		if (wc && wc.GetWeaponType() == EWeaponType.WT_HANDGUN)
			type = 1;
		InventoryItemComponent ii = InventoryItemComponent.Cast(w.FindComponent(InventoryItemComponent));
		if (ii)
			kg = ii.GetTotalWeight();
		if (kg <= 0.05)
		{
			kg = 4.0;
			if (type == 1)
				kg = 1.0;
		}
		return type;
	}

	//! the held weapon's weight on our hands (rifle 45 / 55 left / right, pistol 30 / 70 - as training)
	protected void FsApplyWeapon(ARAG_FsRagdoll fs)
	{
		if (m_iWeapon == 0 || m_fWeaponKg <= 0)
			return;
		float sl = 0.45;
		if (m_iWeapon == 1)
			sl = 0.3;
		for (int i = 0; i < fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = fs.m_aL[i];
			if (l.m_sName == "handL")
				fs.AddPointMass(i, l.m_vCom, m_fWeaponKg * sl);
			else if (l.m_sName == "handR")
				fs.AddPointMass(i, l.m_vCom, m_fWeaponKg * (1 - sl));
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] holding a %2 of %3 kg: on our hands", m_sTag, WeaponName(m_iWeapon), m_fWeaponKg), LogLevel.WARNING);
	}

	static string WeaponName(int t)
	{
		if (t == 1)
			return "pistol";
		if (t == 2)
			return "rifle";
		return "nothing";
	}

	//! the reference model, posed as he is now; false = no usable reference (the caller builds from his pose)
	protected bool StartFsFromRef(float holdGain)
	{
		IEntity src = m_SkinSoldier;
		if (!src)
			src = m_FsPoseSource;
		if (!src || !src.GetAnimation())
			return false;
		FileHandle f = FileIO.OpenFile(ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.RefFile()), FileMode.READ);
		if (!f)
			return false;
		ARAG_FsRagdoll fs = new ARAG_FsRagdoll();
		float skin = 0.003;
		int nb = m_aBodies.Count();
		array<int> link = {};
		array<vector> off = {};
		array<int> axis = {};
		for (int i = 0; i < nb; i++)
		{
			link.Insert(-1);
			axis.Insert(0);
			for (int r = 0; r < 4; r++)
				off.Insert(vector.Zero);
		}
		array<vector> corr = {};
		vector rootCorr;
		int found = 0;
		bool bad = false;
		string line;
		while (f.ReadLine(line) >= 0)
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
				rr[0] = V3At(t, 11);
				rr[1] = V3At(t, 14);
				rr[2] = V3At(t, 17);
				vector ic[3];
				ic[0] = V3At(t, 24);
				ic[1] = V3At(t, 27);
				ic[2] = V3At(t, 30);
				vector R[3];
				R[0] = V3At(t, 33);
				R[1] = V3At(t, 36);
				R[2] = V3At(t, 39);
				fs.AddLink(t[2], t[3].ToInt(), t[4].ToInt(), V3At(t, 8), rr, V3At(t, 20), t[23].ToFloat(), ic, V3At(t, 5), R, V3At(t, 42));
			}
			else if (kind == "sphere" && t.Count() >= 6)
				fs.AddSphere(t[1].ToInt(), V3At(t, 2), t[5].ToFloat());
			else if (kind == "limit" && t.Count() >= 8)
			{
				ARAG_FsLink ll = fs.m_aL[t[1].ToInt()];
				ll.m_bLim = true;
				ll.m_vLo = V3At(t, 2);
				ll.m_vHi = V3At(t, 5);
			}
			else if (kind == "body" && t.Count() >= 16)
			{
				int bi = FindBody(t[2]);
				if (bi < 0)
				{
					bad = true;
					continue;
				}
				found++;
				link[bi] = t[3].ToInt();
				for (int r2 = 0; r2 < 4; r2++)
					off[bi * 4 + r2] = V3At(t, 4 + 3 * r2);
			}
			else if (kind == "mcaxis" && t.Count() >= 3)
			{
				int ai = t[1].ToInt();
				if (ai >= 0 && ai < nb)
					axis[ai] = t[2].ToInt();
			}
			else if (kind == "mccorr" && t.Count() >= 11)
			{
				corr.Insert(V3At(t, 2));
				corr.Insert(V3At(t, 5));
				corr.Insert(V3At(t, 8));
			}
			else if (kind == "rootcorr" && t.Count() >= 4)
				rootCorr = V3At(t, 1);
		}
		f.Close();
		int nl = fs.m_aL.Count();
		// ANATOMICAL JOINTS (swing-twist cones, soft stops) - written for this reference model by fs_joints.py
		if (ARAG_RagdollSettings.s_bAnatJoints && fs.LoadJoints(ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.JointsFile())))
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] anatomical joints loaded (%2)", m_sTag, ARAG_RagdollSettings.JointsFile()), LogLevel.NORMAL);
		if (bad || found != nb || nl == 0 || corr.Count() != nl * 3)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] reference model %2 does not fit this body (%3 of %4 bodies, %5 links) - built from his pose instead", m_sTag, ARAG_RagdollSettings.RefFile(), found, nb, nl), LogLevel.WARNING);
			return false;
		}
		// where he stands: under the pelvis, on the real ground
		int ip = FindBody("pelvis");
		vector p3 = m_aBodies[ip].m_Ent.GetOrigin();
		vector origin = Vector(p3[0], GetWorld().GetSurfaceY(p3[0], p3[2]), p3[2]);
		fs.Finalise(origin, skin);
		fs.m_fMargin = ARAG_RagdollSettings.s_fContactMargin;
		fs.m_fMu = ARAG_RagdollSettings.s_fFriction;
		m_aFsLink.Clear();
		m_aFsOff.Clear();
		for (int i2 = 0; i2 < nb; i2++)
		{
			m_aFsLink.Insert(link[i2]);
			for (int r3 = 0; r3 < 4; r3++)
				m_aFsOff.Insert(off[i2 * 4 + r3]);
		}
		m_aMcAxis = axis;
		m_aMcCorr = corr;
		m_vMcRootCorr = rootCorr;
		// his pose, in the reference's joints (the recorder's measurement)
		m_Fs = fs;
		vector rootPos;
		array<float> q = {};
		array<vector> LR = {};
		if (!SampleFsPose(src, rootPos, q, LR))
		{
			m_Fs = null;
			return false;
		}
		float rq[4];
		for (int k2 = 0; k2 < 4; k2++)
			rq[k2] = q[k2];
		fs.SetRoot(rq, rootPos - origin);
		int c = 4;
		for (int j = 1; j < nl; j++)
		{
			ARAG_FsLink l = fs.m_aL[j];
			if (l.m_iType == 1)
			{
				for (int k3 = 0; k3 < 4; k3++)
				{
					l.m_Q[k3] = q[c + k3];
					l.m_Qt[k3] = q[c + k3];
				}
				c += 4;
			}
			else
			{
				l.m_fAng = q[c];
				l.m_fAngT = q[c];
				c++;
			}
		}
		if (m_bInheritMotion && m_bBonePrevValid)
			FsInheritMotionLR(fs, LR);
		else if (m_vCharVel.Length() > 0.05)
		{
			// the character's velocity for the whole body (root frame = this link frame)
			vector R0[3];
			R0[0] = LR[0];
			R0[1] = LR[1];
			R0[2] = LR[2];
			fs.m_aL[0].m_vQdL = ARAG_FsRagdoll.MtV(R0, m_vCharVel);
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] take-over: starts at his own velocity %2 m/s", m_sTag, m_vCharVel.Length()), LogLevel.WARNING);
		}
		FsRebindSkin(fs, LR, rootPos - origin);
		fs.Export("$profile:ARAG_JitterLab/fs_model.txt");
		FsApplyWeapon(fs);
		if (holdGain > 0)
			fs.SetGains(holdGain, 0);
		FsAdopt(fs);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] FEATHERSTONE from the REFERENCE MODEL %3 (%2 links): his pose measured in its joints", m_sTag, nl, ARAG_RagdollSettings.RefFile()), LogLevel.WARNING);
		return true;
	}

	//! the SKIN, re-bound to where our bodies now go (the reference model's link frames x its offsets): the bodies
	//! move a little from where the take-over put them (the model's frames are measured the recorder's way, not
	//! the teleport's), and the bones - rigid on their bodies - stretched the hips; re-binding on this exact pose
	//! keeps his skin where the animation left it and lets it follow our bodies from here
	protected void FsRebindSkin(ARAG_FsRagdoll fs, array<vector> LR, vector rootLocal)
	{
		if (!m_SkinSoldier)
			return;
		Animation anim = m_SkinSoldier.GetAnimation();
		if (!anim)
			return;
		vector srcMat[4];
		m_SkinSoldier.GetWorldTransform(srcMat);
		int nl = fs.m_aL.Count();
		// link origins (local) by forward kinematics from the measured frames
		array<vector> P = {};
		for (int i = 0; i < nl; i++)
			P.Insert(rootLocal);
		for (int j = 1; j < nl; j++)
		{
			ARAG_FsLink lj = fs.m_aL[j];
			int pj = lj.m_iParent;
			vector Rp[3];
			Rp[0] = LR[pj * 3];
			Rp[1] = LR[pj * 3 + 1];
			Rp[2] = LR[pj * 3 + 2];
			P[j] = P[pj] + ARAG_FsRagdoll.MV(Rp, lj.m_vTree);
		}
		int moved = 0;
		float worst = 0;
		for (int bi = 0; bi < m_aBodies.Count(); bi++)
		{
			int li = m_aFsLink[bi];
			if (li < 0 || !m_aBodies[bi].m_Ent)
				continue;
			vector R[3];
			R[0] = LR[li * 3];
			R[1] = LR[li * 3 + 1];
			R[2] = LR[li * 3 + 2];
			vector mat[4];
			mat[0] = ARAG_FsRagdoll.MV(R, m_aFsOff[bi * 4]);
			mat[1] = ARAG_FsRagdoll.MV(R, m_aFsOff[bi * 4 + 1]);
			mat[2] = ARAG_FsRagdoll.MV(R, m_aFsOff[bi * 4 + 2]);
			mat[3] = fs.m_vOrigin + P[li] + ARAG_FsRagdoll.MV(R, m_aFsOff[bi * 4 + 3]);
			worst = Math.Max(worst, vector.Distance(mat[3], m_aBodies[bi].m_Ent.GetOrigin()));
			for (int k = 0; k < m_aSkinBones.Count(); k++)
			{
				if (m_aSkinBody[k] != bi)
					continue;
				vector bm[4];
				if (!anim.GetBoneMatrix(anim.GetBoneIndex(m_aSkinBones[k]), bm))
					continue;
				vector bw[4];
				Math3D.MatrixMultiply4(srcMat, bm, bw);
				vector off[4];
				Math3D.MatrixInvMultiply4(mat, bw, off);
				for (int r = 0; r < 4; r++)
					m_aSkinOffset[k * 4 + r] = off[r];
				moved++;
			}
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin re-bound to our bodies (%2 bones; the bodies moved up to %3 cm from the take-over)", m_sTag, moved, Math.Round(worst * 1000) * 0.1), LogLevel.WARNING);
	}

	//! MOVING take-over on the reference model: each body's spin from its segment's end velocities (swing, no
	//! twist), as joint rates in the link frames just measured; the root's velocity in its own frame
	protected void FsInheritMotionLR(ARAG_FsRagdoll fs, array<vector> LR)
	{
		if (!m_bBonePrevValid)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] moving take-over: no bone velocities sampled - starts at rest", m_sTag), LogLevel.WARNING);
			return;
		}
		int nb = m_aBodies.Count();
		int nl = fs.m_aL.Count();
		array<vector> om = {};
		array<vector> vm = {};
		array<vector> pm = {};
		array<int> bodyOf = {};
		for (int z = 0; z < nl; z++)
			bodyOf.Insert(-1);
		for (int i = 0; i < nb; i++)
		{
			string ba;
			string bb;
			SegmentBones(m_aBodies[i].m_sName, ba, bb);
			vector va = BoneVel(ba);
			vector vb = BoneVel(bb);
			vector pa = BonePrev(ba);
			vector pb = BonePrev(bb);
			vector d = pb - pa;
			float l2 = d.LengthSq();
			vector w = vector.Zero;
			if (l2 > 0.0004)
				w = Cross(d, vb - va) / l2;
			om.Insert(w);
			vm.Insert((va + vb) * 0.5);
			pm.Insert((pa + pb) * 0.5);
			if (m_aFsLink[i] >= 0)
				bodyOf[m_aFsLink[i]] = i;
		}
		for (int li = 0; li < nl; li++)
		{
			int bi = bodyOf[li];
			if (bi < 0)
				continue;
			ARAG_FsLink l = fs.m_aL[li];
			vector Rl[3];
			Rl[0] = LR[li * 3];
			Rl[1] = LR[li * 3 + 1];
			Rl[2] = LR[li * 3 + 2];
			if (l.m_iParent < 0)
			{
				vector bp = m_aBodies[bi].m_Ent.GetOrigin();
				vector v = vm[bi] + Cross(om[bi], bp - pm[bi]);
				l.m_vQdL = ARAG_FsRagdoll.MtV(Rl, v);
				l.m_vQd = ARAG_FsRagdoll.MtV(Rl, om[bi]);
				continue;
			}
			int pbi = bodyOf[l.m_iParent];
			vector wp = vector.Zero;
			if (pbi >= 0)
				wp = om[pbi];
			vector rel = ARAG_FsRagdoll.MtV(Rl, om[bi] - wp);
			if (l.m_iType == 2)
				l.m_vQd = Vector(rel[0], 0, 0);
			else
				l.m_vQd = rel;
		}
		vector vp = vm[FindBody("pelvis")];
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] moving take-over: starts at %2 m/s (pelvis), joint rates from his animation", m_sTag, vp.Length()), LogLevel.WARNING);
	}

	//! our solver takes the bodies: Bullet's joints go, the bodies follow our pose from now on
	protected void FsAdopt(ARAG_FsRagdoll fs)
	{
		// Bullet's JOINTS go first (ours replace them): a joint left between bodies that stop simulating crashed
		// the engine's physics step. Foot glue, collision blockers, the ragdoll joints.
		foreach (ARAG_RagBody gb : m_aBodies)
			ReleaseGlueJoint(gb);
		foreach (PhysicsJoint bj : m_aBlockers)
		{
			if (bj)
				bj.Destroy();
		}
		m_aBlockers.Clear();
		foreach (ARAG_RagJoint dj : m_aJoints)
		{
			if (dj.m_Joint)
				dj.m_Joint.Destroy();
			dj.m_Joint = null;
			dj.m_Spring = null;
		}
		// the Bullet bodies stop simulating: they follow our pose (collision shapes for the world, the skin source)
		foreach (ARAG_RagBody b3 : m_aBodies)
		{
			if (!b3.m_Ent)
				continue;
			Physics ph = b3.m_Ent.GetPhysics();
			if (!ph)
				continue;
			ph.SetVelocity(vector.Zero);
			ph.SetAngularVelocity(vector.Zero);
			ph.ChangeSimulationState(SimulationState.COLLISION);
		}
		m_Fs = fs;
		m_fFsAcc = 0;
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] FEATHERSTONE: %2 links, %3 self-collision sphere pairs", m_sTag, fs.m_aL.Count(), fs.SelfPairs()), LogLevel.WARNING);
	}

	bool StartFeatherstone(float holdGain)
	{
		if (m_Fs)
			return true;
		if (!m_bFsNoRef && FileIO.FileExists(ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.RefFile())) && StartFsFromRef(holdGain))
			return true;
		return StartFsFromPose(holdGain);
	}

	//! the model built from his CURRENT pose (rest = this pose; the root frame = the world's axes)
	protected bool StartFsFromPose(float holdGain)
	{
		int nb = m_aBodies.Count();
		array<int> par = {};
		array<int> jof = {};
		array<bool> placed = {};
		for (int i = 0; i < nb; i++)
		{
			par.Insert(-1);
			jof.Insert(-1);
			placed.Insert(false);
		}
		for (int j = 0; j < m_aJoints.Count(); j++)
		{
			ARAG_RagJoint jj = m_aJoints[j];
			par[jj.m_iChild] = jj.m_iParent;
			jof[jj.m_iChild] = j;
		}
		array<int> order = {};
		for (int pass = 0; pass < nb + 1 && order.Count() < nb; pass++)
		{
			for (int k = 0; k < nb; k++)
			{
				if (placed[k])
					continue;
				if (par[k] < 0 || placed[par[k]])
				{
					order.Insert(k);
					placed[k] = true;
				}
			}
		}
		if (order.Count() < nb || par[order[0]] >= 0)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] featherstone: the bodies do not form one tree", m_sTag), LogLevel.ERROR);
			return false;
		}
		vector pm[4];
		m_aBodies[order[0]].m_Ent.GetWorldTransform(pm);
		vector p3 = pm[3];
		vector origin = Vector(p3[0], GetWorld().GetSurfaceY(p3[0], p3[2]), p3[2]);

		ARAG_FsRagdoll fs = new ARAG_FsRagdoll();
		m_aFsLink.Clear();
		m_aFsOff.Clear();
		for (int i2 = 0; i2 < nb; i2++)
		{
			m_aFsLink.Insert(-1);
			for (int r = 0; r < 4; r++)
				m_aFsOff.Insert(vector.Zero);
		}
		array<vector> linkR = {};
		array<vector> linkP = {};
		vector rootPos;
		foreach (int bi : order)
		{
			ARAG_RagBody b = m_aBodies[bi];
			vector bm[4];
			b.m_Ent.GetWorldTransform(bm);
			vector b0 = bm[0];
			vector b1 = bm[1];
			vector b2 = bm[2];
			vector bp = bm[3];
			vector Rc[3];
			vector pivW;
			int type = 1;
			int pl = -1;
			ARAG_RagJoint J = null;
			if (par[bi] < 0)
			{
				Math3D.MatrixIdentity3(Rc);
				pivW = bp;
				type = 0;
				rootPos = bp - origin;
			}
			else
			{
				J = m_aJoints[jof[bi]];
				vector qm[4];
				m_aBodies[par[bi]].m_Ent.GetWorldTransform(qm);
				vector q0 = qm[0];
				vector q1 = qm[1];
				vector q2 = qm[2];
				vector jxl = J.m_vJx;
				vector jyl = J.m_vJy;
				vector jzl = J.m_vJz;
				vector jx = q0 * jxl[0] + q1 * jxl[1] + q2 * jxl[2];
				vector jy = q0 * jyl[0] + q1 * jyl[1] + q2 * jyl[2];
				vector jz = q0 * jzl[0] + q1 * jzl[1] + q2 * jzl[2];
				Rc[0] = Vector(jx[0], jy[0], jz[0]);
				Rc[1] = Vector(jx[1], jy[1], jz[1]);
				Rc[2] = Vector(jx[2], jy[2], jz[2]);
				vector pv = J.m_vPivotLocal;
				pivW = qm[3] + q0 * pv[0] + q1 * pv[1] + q2 * pv[2];
				string jn = J.m_sName;
				if (jn.StartsWith("knee") || jn.StartsWith("elbow") || jn.StartsWith("ankle") || jn.StartsWith("wrist"))
					type = 2;
				pl = m_aFsLink[par[bi]];
			}
			vector tree = vector.Zero;
			vector rr[3];
			Math3D.MatrixIdentity3(rr);
			if (pl >= 0)
			{
				vector Rp[3];
				Rp[0] = linkR[pl * 3];
				Rp[1] = linkR[pl * 3 + 1];
				Rp[2] = linkR[pl * 3 + 2];
				tree = ARAG_FsRagdoll.MtV(Rp, pivW - linkP[pl]);
				ARAG_FsRagdoll.MulTA(Rp, Rc, rr);
			}
			vector com = ARAG_FsRagdoll.MtV(Rc, bp - pivW);
			// inertia: a solid capsule along its own axis, turned into the link frame
			vector cal = b.m_vCapA;
			vector cbl = b.m_vCapB;
			vector ca = bp + b0 * cal[0] + b1 * cal[1] + b2 * cal[2];
			vector cb = bp + b0 * cbl[0] + b1 * cbl[1] + b2 * cbl[2];
			float rad = Math.Max(b.m_fRadius, 0.02);
			vector dw = cb - ca;
			float dlen = dw.Length();
			float len = dlen + 2 * rad;
			vector dl = vector.Up;
			if (dlen > 0.001)
				dl = ARAG_FsRagdoll.MtV(Rc, dw / dlen);
			float m = b.m_fMass;
			float lg = 0.5 * m * rad * rad;
			float ac = m * (3 * rad * rad + len * len) / 12;
			vector ic[3];
			ic[0] = Vector(ac, 0, 0) + dl * ((lg - ac) * dl[0]);
			ic[1] = Vector(0, ac, 0) + dl * ((lg - ac) * dl[1]);
			ic[2] = Vector(0, 0, ac) + dl * ((lg - ac) * dl[2]);
			int li = fs.AddLink(b.m_sName, pl, type, tree, rr, com, m, ic, "1 0 0", Rc, pivW - origin);
			m_aFsLink[bi] = li;
			linkR.Insert(Rc[0]);
			linkR.Insert(Rc[1]);
			linkR.Insert(Rc[2]);
			linkP.Insert(pivW);
			// contact spheres (link coords)
			if (b.m_bHasSole)
			{
				// the SOLE: four spheres LEVEL ON THE GROUND in this pose (heel 6 cm behind the ankle, ball 15 cm
				// ahead along the foot's horizontal direction, 3.5 cm either side), each on the terrain under it.
				// (The bone's sole line slopes from the ankle down to the toe: its heel end was 6 cm in the air.)
				vector fwd = bp - pivW;
				fwd[1] = 0;
				if (fwd.Length() < 0.01)
				{
					fwd = b1;
					fwd[1] = 0;
				}
				fwd.Normalize();
				vector side = Vector(fwd[2], 0, -fwd[0]);
				float sr = 0.025;
				for (int e = 0; e < 2; e++)
				{
					float along = -0.06;
					if (e == 1)
						along = 0.15;
					for (int sg = -1; sg <= 1; sg += 2)
					{
						vector pt = pivW + fwd * along + side * (0.035 * sg);
						// on the terrain if the foot is down; a lifted foot keeps its sole 5.5 cm below the ankle
						float gy = GetWorld().GetSurfaceY(pt[0], pt[2]);
						float ankleUp = pivW[1] - GetWorld().GetSurfaceY(pivW[0], pivW[2]);
						if (ankleUp < 0.15)
							pt[1] = gy + 0.003 + sr;
						else
							pt[1] = pivW[1] - 0.055;
						fs.AddSphere(li, ARAG_FsRagdoll.MtV(Rc, pt - pivW), sr);
					}
				}
			}
			else
			{
				fs.AddSphere(li, ARAG_FsRagdoll.MtV(Rc, ca - pivW), rad);
				fs.AddSphere(li, ARAG_FsRagdoll.MtV(Rc, cb - pivW), rad);
				if (dlen > 2.5 * rad)
					fs.AddSphere(li, ARAG_FsRagdoll.MtV(Rc, (ca + cb) * 0.5 - pivW), rad);
			}
			// this body's entity matrix in its link frame
			m_aFsOff[bi * 4] = ARAG_FsRagdoll.MtV(Rc, b0);
			m_aFsOff[bi * 4 + 1] = ARAG_FsRagdoll.MtV(Rc, b1);
			m_aFsOff[bi * 4 + 2] = ARAG_FsRagdoll.MtV(Rc, b2);
			m_aFsOff[bi * 4 + 3] = ARAG_FsRagdoll.MtV(Rc, bp - pivW);
			if (J)
			{
				// LIMITS are the joint's own - written for its frame = the child body at the NEUTRAL build pose. Our
				// joint reads zero in THIS pose (rest = the take-over / reference stance), so each range shifts by how
				// far this joint is already bent here: the body's axes in the joint frame ARE that bend (identity at
				// neutral). Without this, a knee bent 10 deg in the idle stance could never straighten past 5 deg, and
				// the two legs (an asymmetric stance) got different ranges
				vector Dr[3];
				vector o0 = m_aFsOff[bi * 4];
				vector o1 = m_aFsOff[bi * 4 + 1];
				vector o2 = m_aFsOff[bi * 4 + 2];
				Dr[0] = Vector(o0[0], o1[0], o2[0]);
				Dr[1] = Vector(o0[1], o1[1], o2[1]);
				Dr[2] = Vector(o0[2], o1[2], o2[2]);
				vector bend;
				if (type == 2)
				{
					vector d1 = Dr[1];
					vector d2 = Dr[2];
					bend = Vector(Math.Atan2(d2[1], d1[1]), 0, 0);
				}
				else
				{
					float dq[4];
					ARAG_FsRagdoll.RowsToQuat(Dr, dq);
					bend = ARAG_FsRagdoll.QLog(dq);
				}
				vector bendDeg = bend * Math.RAD2DEG;
				fs.SetLimitDeg(li, J.m_vLim0Lo - bendDeg, J.m_vLim0Hi - bendDeg);
				if (!m_bQuiet && bendDeg.Length() > 3)
					ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1]   limits of %2 shifted by its bend in this pose %3 deg", m_sTag, J.m_sName, bendDeg), LogLevel.WARNING);
			}
		}
		fs.Finalise(origin, 0.003);
		fs.m_fMargin = ARAG_RagdollSettings.s_fContactMargin;
		fs.m_fMu = ARAG_RagdollSettings.s_fFriction;
		// DIAGNOSTIC: his centre of mass and each foot's ankle + sole spheres (relative to the origin under the pelvis)
		vector comSum = vector.Zero;
		float mSum = 0;
		foreach (ARAG_RagBody cbd : m_aBodies)
		{
			comSum = comSum + cbd.m_Ent.GetOrigin() * cbd.m_fMass;
			mSum += cbd.m_fMass;
		}
		vector comW = comSum / Math.Max(mSum, 0.001);
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] FEATHERSTONE build: mass %2 kg, COM %3 (rel. origin %4)", m_sTag, mSum, comW - origin, origin), LogLevel.WARNING);
		for (int fi = 0; fi < nb; fi++)
		{
			ARAG_RagBody fb = m_aBodies[fi];
			if (!fb.m_bHasSole)
				continue;
			int fl = m_aFsLink[fi];
			string sph = "";
			vector fR[3];
			vector fP;
			fs.LinkPose(fl, fR, fP);
			ARAG_FsLink fsl = fs.m_aL[fl];
			for (int sq = 0; sq < fsl.m_aCp.Count(); sq++)
				sph += string.Format(" %1", fP + ARAG_FsRagdoll.MV(fR, fsl.m_aCp[sq]));
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1]   %2: ankle %3, body %4, sole r %5, spheres%6", m_sTag, fb.m_sName, fP, fb.m_Ent.GetOrigin() - origin, fb.m_fSoleR, sph), LogLevel.WARNING);
		}
		float qi[4];
		qi[0] = 1;
		qi[1] = 0;
		qi[2] = 0;
		qi[3] = 0;
		fs.SetRoot(qi, rootPos);
		if (m_bInheritMotion)
			FsInheritMotion(fs, order, par, linkR);
		fs.Export("$profile:ARAG_JitterLab/fs_model.txt");
		if (holdGain > 0)
			fs.SetGains(holdGain, 0);
		FsAdopt(fs);
		return true;
	}

	//! STATUS TRACE: pelvis height / speed at 0.5, 1, 2, 3, 5, 10 s on our solver, and the moment he falls
	protected void FsTrace(float dt)
	{
		vector pc = m_Fs.ComLocal(0);
		if (m_fFsT == 0)
			m_fFsY0 = pc[1];
		m_fFsT += dt;
		array<float> marks = {0.5, 1, 2, 3, 5, 10};
		string mode = "limp";
		if (m_FsPolicy || m_FsAmp)
			mode = "net";
		if (m_iFsLog < marks.Count() && m_fFsT >= marks[m_iFsLog])
		{
			vector v = m_Fs.m_aL[0].m_vQdL;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] our solver t %2 s (%3): pelvis %4 m (start %5), speed %6 m/s, ground force %7 N", m_sTag, marks[m_iFsLog], mode, pc[1], m_fFsY0, v.Length(), m_Fs.m_vForce[1]), LogLevel.WARNING);
			m_iFsLog++;
		}
		if (!m_bFsFell && pc[1] < m_fFsY0 - 0.3)
		{
			m_bFsFell = true;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] our solver (%2): FELL at %3 s", m_sTag, mode, m_fFsT), LogLevel.WARNING);
		}
	}

	//! world contacts, water, the hits that came before the solver, the budget
	protected void StartRelease()
	{
		if (!m_Fs)
			return;
		array<IEntity> own = {};
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (b.m_Ent)
				own.Insert(b.m_Ent);
		}
		// our bodies become PROXIES: dynamic, no gravity, driven to our pose; the engine collides them with the world
		// and reports the contacts (ARAG_FsWorld). Bullets still hit the character's own hit zones (the skin)
		SetProxies(true);
		m_FsWorld = new ARAG_FsWorld();
		m_FsWorld.Init(m_Fs, m_SkinSoldier, own);
		ARAG_NetBudget.Register(this);
		if (m_SkinSoldier)
		{
			// applied after our solver's FIRST frame (its link frames are only computed by a step)
			ARAG_Hits.TakePending(m_SkinSoldier, 0.5, m_aDeferredHits);
		}
	}

	protected void FsFrame(float dt)
	{
		if (m_bFsFailed || m_bFsFrozen)
			return;
		if (m_bAsleep)
		{
			// ASLEEP = settled: an incapacitated one goes back to the game now, lying
			if (m_bFate && CheckHandBackDown())
				return;
			// ASLEEP: frozen where he lies; something moving close by wakes him
			m_fWakeCheck -= dt;
			if (m_fWakeCheck <= 0)
			{
				m_fWakeCheck = 0.25;
				if (m_FsWorld && m_FsWorld.SomethingMovingNear())
					Rouse();
			}
			if (m_bAsleep)
				return;
		}
		m_fPoseDt = Math.Max(dt, 0.001);
		if (m_FsWorld)
		{
			m_FsWorld.m_bDead = m_bTakeDead;	// dead: his lungs' lift fades in water
			m_FsWorld.Update(dt);
		}
		CheckFall();
		UpdateBlend(dt);
		if (m_Fate && m_FsAmp)
		{
			if (m_FsWorld && m_FsWorld.m_fWaterDepth > 0.4)
				m_FsAmp.m_bNetOff = true;	// in the water: not trained
			m_Fate.Update(dt);
			ARAG_FatePhase nph = m_Fate.Entered();
			if (nph)
				EnterPhase(nph);
			m_Fate.ApplyTo(m_FsAmp);
			if (m_FsPose)
				m_FsPose.m_fStrength = m_Fate.m_fStrength;
		}
		if (m_bBumped && m_FsAmp)
		{
			m_FsPose = null;
			m_FsAmp.m_bNetOff = true;
			m_FsAmp.m_fStrength = 0;
		}
		FsTrace(dt);
		m_fFsAcc += dt;
		int g = 0;
		while (m_fFsAcc >= m_Fs.m_fH && g < 8)
		{
			m_fFsAcc -= m_Fs.m_fH;
			g++;
			if (ARAG_RagdollSettings.s_bRagdollsCollide)
				CollideOthers();	// RAGDOLL vs RAGDOLL: once per solver step (its push is spent in this step)
			if (m_FsPose)
				m_FsPose.Act(m_Fs);
			else if (m_FsAmp)
				m_FsAmp.Act(m_Fs);
			else if (m_FsPolicy)
				m_FsPolicy.Act(m_Fs);
			m_Fs.Step();
			if (m_FsRec)
				m_FsRec.Row(m_Fs);
		}
		if (!FsPoseBodies())
			return;
		JitterCheck(dt);
		// BLOW-UP DETECTOR: a body part suddenly very fast with no hit / blast to explain it - log what it touched
		float vmx = m_Fs.MaxLinkSpeed();
		if (vmx > BLOWUP_SPEED && m_fFsT - m_fBlowupLogT > 2 && !ARAG_Hits.LastHit(m_SkinSoldier, 1.0))
		{
			m_fBlowupLogT = m_fFsT;
			string wd = "no world";
			if (m_FsWorld)
				wd = m_FsWorld.Dump();
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] BLOW-UP: a body part at %2 m/s (t %3 s, clamps %4) - %5", m_sTag, Math.Round(vmx * 10) * 0.1, m_fFsT, m_Fs.m_iClamped, wd), LogLevel.WARNING);
		}
		if (!m_aDeferredHits.IsEmpty())
		{
			foreach (ARAG_Hit dh : m_aDeferredHits)
				ApplyHit(dh);
			m_aDeferredHits.Clear();
		}
		if (m_bDebugDraw)
			m_Fs.Draw();
		// STILL? (stale nets hurry on; limp, still bodies go to sleep)
		if (m_Fs.MaxLinkSpeed() < ARAG_NetBudget.s_fStillSpeed)
			m_fStillT += dt;
		else
			m_fStillT = 0;
		if (m_bKnock)
		{
			UpdateKnock(dt);
			return;
		}
		if (m_bFate)
		{
			if (CheckHandBackDown())
				return;
			if (RunsNet() && m_fStillT > ARAG_NetBudget.s_fStaleNet)
				HurryFate();
			bool limp = !m_FsAmp || m_FsAmp.m_bLimp;
			if (m_FsPose)
				limp = m_FsPose.m_fStrength <= 0.001;
			if (limp && m_fStillT > ARAG_NetBudget.s_fSleepAfter && !(m_FsWorld && m_FsWorld.m_bWater) && Supported())
				Doze();
		}
	}

	//! the bodies and the skin follow the solver's link frames (also PLAYBACK: links set from a recording)
	bool m_bProxies;			//!< our bodies are engine PROXIES for world contacts (dynamic, driven to our pose)
	protected float m_fPoseDt = 1.0 / 60.0;
	static const float PROXY_SNAP = 0.5;	//!< m: a proxy this far from its target (stuck, shoved) is put back
	static const float BLOWUP_SPEED = 12;	//!< m/s: a body part this fast with no hit to explain it = a blow-up (logged)
	protected float m_fBlowupLogT = -10;
	// JITTER DETECTOR: per link, its velocity last frame and how often it reversed in the current second
	static const int JITTER_FLIPS = 5;		//!< reversals in a second (above JITTER_SPEED) = jitter
	static const float JITTER_SPEED = 0.05;
	protected ref array<vector> m_aJitV = {};
	protected ref array<int> m_aJitN = {};
	protected float m_fJitWin;
	protected float m_fJitLogT = -10;

	//! once a frame: a link that keeps reversing (a body that should be resting) - log the worst one and what it
	//! stands on, at most every 3 s
	protected void JitterCheck(float dt)
	{
		int n = m_Fs.m_aL.Count();
		while (m_aJitV.Count() < n)
		{
			m_aJitV.Insert(vector.Zero);
			m_aJitN.Insert(0);
		}
		for (int i = 0; i < n; i++)
		{
			ARAG_FsLink l = m_Fs.m_aL[i];
			vector v = ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_vCom));
			vector pv = m_aJitV[i];
			if (v.Length() > JITTER_SPEED && pv.Length() > JITTER_SPEED && vector.Dot(v, pv) < 0)
				m_aJitN[i] = m_aJitN[i] + 1;
			m_aJitV[i] = v;
		}
		m_fJitWin += dt;
		if (m_fJitWin < 1.0)
			return;
		int worst = -1;
		int wn = 0;
		for (int k = 0; k < n; k++)
		{
			if (m_aJitN[k] > wn)
			{
				wn = m_aJitN[k];
				worst = k;
			}
		}
		if (worst >= 0 && wn >= JITTER_FLIPS && m_fFsT > 2 && m_fFsT - m_fJitLogT > 3)
		{
			m_fJitLogT = m_fFsT;
			string what = "no world";
			string dump = "";
			if (m_FsWorld)
			{
				what = m_FsWorld.LinkState(worst);
				dump = m_FsWorld.Dump();
			}
			ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] JITTER: %2 reversed %3 times in 1 s (speed %4 m/s, driver %5) - %6 | %7", m_sTag, m_Fs.m_aL[worst].m_sName, wn, Math.Round(m_aJitV[worst].Length() * 100) * 0.01, StateLine(), what, dump), LogLevel.WARNING);
		}
		m_fJitWin = 0;
		for (int z = 0; z < n; z++)
			m_aJitN[z] = 0;
	}

	//! PROXIES on: each body dynamic, no gravity, no damping, always awake, colliding with the world - the engine
	//! reports their contacts. Off: out of the simulation (asleep, failed, handed back)
	void SetProxies(bool on)
	{
		m_bProxies = on;
		foreach (ARAG_RagBody b : m_aBodies)
		{
			if (!b.m_Ent)
				continue;
			Physics ph = b.m_Ent.GetPhysics();
			if (!ph)
				continue;
			ph.SetVelocity(vector.Zero);
			ph.SetAngularVelocity(vector.Zero);
			if (on)
			{
				ph.SetInteractionLayer(m_iLayerMask);
				ph.ChangeSimulationState(SimulationState.SIMULATION);
				ph.EnableGravity(false);
				ph.SetDamping(0, 0);
				ph.SetActive(ActiveState.ALWAYS_ACTIVE);
				// CONTINUOUS collision: a proxy driven fast (a falling body) must not pass through a floor slab
				ph.EnableCCD(0.02, Math.Max(b.m_fRadius * 0.8, 0.02));
			}
			else
				ph.ChangeSimulationState(SimulationState.COLLISION);
		}
	}

	bool FsPoseBodies()
	{
		for (int i = 0; i < m_aBodies.Count(); i++)
		{
			int li = m_aFsLink[i];
			if (li < 0 || !m_aBodies[i].m_Ent)
				continue;
			vector R[3];
			vector P;
			m_Fs.LinkPose(li, R, P);
			vector mat[4];
			mat[0] = ARAG_FsRagdoll.MV(R, m_aFsOff[i * 4]);
			mat[1] = ARAG_FsRagdoll.MV(R, m_aFsOff[i * 4 + 1]);
			mat[2] = ARAG_FsRagdoll.MV(R, m_aFsOff[i * 4 + 2]);
			mat[3] = m_Fs.m_vOrigin + P + ARAG_FsRagdoll.MV(R, m_aFsOff[i * 4 + 3]);
			if (!SaneMat(mat, 1e6))
			{
				// never hand the engine a broken pose: stop here, frozen where it was
				m_bFsFailed = true;
				int touching = -1;
				if (m_FsWorld)
				{
					touching = m_FsWorld.m_iTouching;
					m_FsWorld.Stop();	// nothing from a broken step may reach the world (it launched a car)
				}
				m_FsWorld = null;
				SetProxies(false);
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] FEATHERSTONE: body %2 pose not finite - solver stopped (t %3 s, spheres touching objects %4, speed clamps %5, last hit %6)", m_sTag, m_aBodies[i].m_sName, m_fFsT, touching, m_Fs.m_iClamped, m_sLastHit), LogLevel.ERROR);
				return false;
			}
			ARAG_RagBody pb = m_aBodies[i];
			for (int r = 0; r < 4; r++)
				pb.m_vTgt[r] = mat[r];
			pb.m_bTgt = true;
			Physics pph = pb.m_Ent.GetPhysics();
			if (m_bProxies && pph && pph.IsDynamic())
			{
				// the PROXY follows by velocity (it collides on the way); stuck or shoved far off: put back
				vector cur[4];
				pb.m_Ent.GetWorldTransform(cur);
				if (vector.Distance(cur[3], mat[3]) > PROXY_SNAP)
				{
					pb.m_Ent.SetWorldTransform(mat);
					pph.SetVelocity(vector.Zero);
					pph.SetAngularVelocity(vector.Zero);
				}
				else
					pph.SetTargetMatrix(mat, m_fPoseDt);
			}
			else
				pb.m_Ent.SetWorldTransform(mat);
		}
		if (!m_aSkins.IsEmpty())
			UpdateSkin();
		return true;
	}

	//! Poses every skin from the bodies: entity placed so its Hips matches the pelvis body, then each bone's
	//! local transform = inverse(parent model) * wanted model, converted to the SetBoneMatrix convention
	protected void UpdateSkin()
	{
		int nb = m_aSkinBones.Count();
		for (int si = 0; si < m_aSkins.Count(); si++)
		{
			IEntity skin = m_aSkins[si];
			if (!skin)
				continue;
			Animation anim = skin.GetAnimation();
			if (!anim)
				continue;

			if (m_aSkinLive[si])
				RefreshLiveBind(anim, si);

			// self-check of the convention, using what the engine applied for last frame's request
			if (si == 0 && m_bSkinWantValid && !m_bSkinLocked)
				CheckSkinOrder(anim);

			// wanted world matrices of the driven bones
			array<vector> world = {};
			for (int k = 0; k < nb; k++)
			{
				vector w[4];
				Math3D.MatrixIdentity4(w);
				int bi = m_aSkinBody[k];
				if (bi >= 0 && m_aBodies[bi].m_Ent)
				{
					vector bodyMat[4];
					if (m_bProxies && m_aBodies[bi].m_bTgt)
					{
						for (int tr = 0; tr < 4; tr++)
							bodyMat[tr] = m_aBodies[bi].m_vTgt[tr];
					}
					else
						m_aBodies[bi].m_Ent.GetWorldTransform(bodyMat);
					vector off[4];
					for (int r = 0; r < 4; r++)
						off[r] = m_aSkinOffset[k * 4 + r];
					Math3D.MatrixMultiply4(bodyMat, off, w);
				}
				for (int r2 = 0; r2 < 4; r2++)
					world.Insert(w[r2]);
			}

			// skin entity: put the Hips bind model onto the wanted Hips world matrix
			vector hipsW[4];
			for (int h = 0; h < 4; h++)
				hipsW[h] = world[h];
			vector bindHips[4];
			BindRows(m_aBindModel, si * nb, bindHips);
			vector invBindHips[4];
			Math3D.MatrixGetInverse4(bindHips, invBindHips);
			vector entMat[4];
			Math3D.MatrixMultiply4(hipsW, invBindHips, entMat);
			// HIT COLLIDERS: his body (the colliders hang off it) cannot be moved from script - his switched-off
			// controller owns it. So his ENTITY stays exactly on that body and the whole pose, position and tilt
			// included, goes into his bones: what is drawn and what bullets hit come from the same bones
			bool handOver = m_bHandOver && skin == m_HandCh;
			if (handOver)
			{
				// the game has his entity now: our pose on his bones relative to wherever it is
				skin.GetWorldTransform(entMat);
			}
			bool pinned = !handOver && m_bDriveSoldierPhysics && skin == m_SkinSoldier && skin.GetPhysics();
			if (pinned && SaneMat(entMat, 1e5))
			{
				// where his entity WOULD be (on our pelvis): the hand-back's heading and position
				for (int fm = 0; fm < 4; fm++)
					m_aFreeEnt[fm] = entMat[fm];
				m_bFreeEnt = true;
			}
			if (pinned)
			{
				vector bodyM[4];
				skin.GetPhysics().GetWorldTransform(bodyM);
				if (SaneMat(bodyM, 1e6))
				{
					for (int pm = 0; pm < 4; pm++)
						entMat[pm] = bodyM[pm];
				}
				else
					pinned = false;
			}
			if (!SaneMat(entMat, 1e5) || (!pinned && !handOver && vector.Distance(entMat[3], GetOrigin()) > 5))
			{
				if (!m_bSkinBadLogged)
					ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin %2 pose rejected (entity matrix %3 / %4, pelvis %5) - skin not posed", m_sTag, si, entMat[1], entMat[3], GetOrigin()), LogLevel.ERROR);
				m_bSkinBadLogged = true;
				continue;
			}
			if (!handOver)
				skin.SetWorldTransform(entMat);
			if (pinned)
			{
				m_iBodyFollowLog++;
				if (m_iBodyFollowLog == 90 || m_iBodyFollowLog == 600)
					ARAG_Log.L(string.Format("[ActiveRagdoll][rag%1] PINNED: his entity on his body %2, his pelvis %3 m from it (in his bones)", m_sTag,
						entMat[3], vector.Distance(entMat[3], hipsW[3])), LogLevel.WARNING);
			}

			// Model matrices parent-first. The REAL parent of a bone may be an unlisted twist/roll bone that
			// keeps its bind offset from our listed parent A, so its current model is
			//   P_cur = A_cur * inverse(A_bind) * P_bind        (root: P_cur = P_bind)
			// and the bone's local = inverse(P_cur) * model.
			array<vector> model = {};
			for (int k2 = 0; k2 < nb; k2++)
			{
				int pk = m_aSkinParent[k2];
				vector bindL[4];
				BindRows(m_aBindLocal, si * nb + k2, bindL);
				vector pBind[4];
				BindRows(m_aBindParent, si * nb + k2, pBind);
				vector pCur[4];
				if (pk >= 0)
				{
					vector aCur[4];
					for (int r4 = 0; r4 < 4; r4++)
						aCur[r4] = model[pk * 4 + r4];
					vector aBind[4];
					BindRows(m_aBindModel, si * nb + pk, aBind);
					vector rel[4];
					Math3D.MatrixInvMultiply4(aBind, pBind, rel);	// inverse(A_bind) * P_bind
					Math3D.MatrixMultiply4(aCur, rel, pCur);
				}
				else
				{
					for (int r8 = 0; r8 < 4; r8++)
						pCur[r8] = pBind[r8];
				}

				vector m[4];
				if (m_aSkinBody[k2] >= 0)
				{
					vector bw[4];
					for (int r3 = 0; r3 < 4; r3++)
						bw[r3] = world[k2 * 4 + r3];
					Math3D.MatrixInvMultiply4(entMat, bw, m);
				}
				else
					Math3D.MatrixMultiply4(pCur, bindL, m);
				for (int r5 = 0; r5 < 4; r5++)
					model.Insert(m[r5]);

				int id = m_aSkinIds[si * nb + k2];
				if (id == -1)
					continue;
				vector local[4];
				Math3D.MatrixInvMultiply4(pCur, m, local);
				vector delta[4];
				ToSkinConvention(bindL, local, delta);
				float maxT = 3;
				if (pinned || handOver)
					maxT = 60;
				if (!SaneMat(delta, maxT))
				{
					if (!m_bSkinBadLogged)
						ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin %2 bone %3 override rejected (%4 / %5)", m_sTag, si, m_aSkinBones[k2], delta[1], delta[3]), LogLevel.ERROR);
					m_bSkinBadLogged = true;
					continue;
				}
				anim.SetBoneMatrix(skin, id, delta);

				if (si == 0 && m_aSkinBones[k2] == "LeftForeArm")
				{
					m_vSkinWant0 = m[0];
					m_vSkinWant1 = m[1];
					m_bSkinWantValid = true;
				}
			}
			skin.Update();	// commit transform + bone overrides this frame
			// his HIT COLLIDERS to the pose just set: bullets hit them, not what is drawn (without this they stay in
			// the take-over pose, carried by the hips - torso shots land, head shots mostly miss)
			if (ARAG_RagdollSettings.s_bAnimateColliders)
				GameAnimationUtils.AnimateColliders(skin);
		}
	}

	//! Finite, axes roughly unit, translation within maxT (NaN fails every comparison)
	protected static bool SaneMat(vector m[4], float maxT)
	{
		for (int r = 0; r < 3; r++)
		{
			float l = m[r].Length();
			if (!(l > 0.5 && l < 2))
				return false;
		}
		float t = m[3].Length();
		return t < maxT;
	}

	protected void ToSkinConvention(vector bindL[4], vector local[4], out vector delta[4])
	{
		if (m_iSkinOrder == 2)
		{
			for (int r = 0; r < 4; r++)
				delta[r] = local[r];
			return;
		}
		if (m_iSkinOrder == 0)
		{
			Math3D.MatrixInvMultiply4(bindL, local, delta);	// bind * delta = local
			return;
		}
		vector inv[4];
		Math3D.MatrixGetInverse4(bindL, inv);
		Math3D.MatrixMultiply4(local, inv, delta);			// delta * bind = local
	}

	//! Compares the engine's LeftForeArm model axes with what was requested; switches convention if off
	protected void CheckSkinOrder(Animation anim)
	{
		vector got[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex("LeftForeArm"), got))
			return;
		float err = vector.Distance(got[0], m_vSkinWant0) + vector.Distance(got[1], m_vSkinWant1);
		m_iSkinChecks++;
		if (m_iSkinChecks == 5)
		{
			// diagnostic only: GetBoneMatrix read-back gave ~1.08 for every convention from frame 1, so it
			// does not reflect SetBoneMatrix; judge the convention by eye (director: Skin convention)
			m_bSkinLocked = true;
			ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin convention %2 in use (read-back axis error %3, diagnostic only)", m_sTag, m_iSkinOrder, err), LogLevel.WARNING);
		}
		return;
		if (err < 0.15)
		{
			if (m_iSkinChecks >= 10)
			{
				m_bSkinLocked = true;
				ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin convention %2 confirmed (axis error %3)", m_sTag, m_iSkinOrder, err), LogLevel.WARNING);
			}
			return;
		}
		if (m_iSkinChecks < 3)
			return;	// let the first frames settle
		ARAG_Log.V(string.Format("[ActiveRagdoll][rag%1] skin convention %2 does not match (axis error %3) - trying %4", m_sTag, m_iSkinOrder, err, (m_iSkinOrder + 1) % 3), LogLevel.WARNING);
		m_iSkinOrder = (m_iSkinOrder + 1) % 3;
		m_iSkinChecks = 0;
	}

	//------------------------------------------------------------------------------------------------
	// Math
	//------------------------------------------------------------------------------------------------
	static vector Cross(vector a, vector b)
	{
		return Vector(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
	}

	static vector ToFrame(vector v, vector a0, vector a1, vector a2)
	{
		return Vector(vector.Dot(v, a0), vector.Dot(v, a1), vector.Dot(v, a2));
	}

	static vector FromFrame(vector v, vector a0, vector a1, vector a2)
	{
		return a0 * v[0] + a1 * v[1] + a2 * v[2];
	}

	//! Rotate v about unit axis k by ang radians
	static vector Rodrigues(vector v, vector k, float ang)
	{
		float c = Math.Cos(ang);
		float sn = Math.Sin(ang);
		return v * c + Cross(k, v) * sn + k * (vector.Dot(k, v) * (1 - c));
	}
}
