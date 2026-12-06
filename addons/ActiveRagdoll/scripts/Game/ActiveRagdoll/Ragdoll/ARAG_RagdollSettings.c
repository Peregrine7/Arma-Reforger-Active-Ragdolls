//------------------------------------------------------------------------------------------------
//! Global settings for every ragdoll that replaces a game character (wounded / killed soldiers).
//! Defaults below apply in any scenario; the test director copies its attributes here when it starts.
//------------------------------------------------------------------------------------------------
class ARAG_RagdollSettings
{
	//! Replace the vanilla ragdoll of ANY character that goes unconscious or dies
	static bool s_bReplaceVanilla = true;
	static bool s_bFeatherstone = true;		//!< replaced ragdolls switch to our Featherstone solver once taken over
	static bool s_bFsBalance = true;		//!< TEST: every take-over (game deaths / hits too) balances with the net
	static string s_sFsPolicy = "$profile:ARAG_FsStudentWalk_09RL1.txt";	//!< the shipped net (ARAG_Data; a $profile copy overrides it)
	static bool s_bAnimateColliders = true;	//!< his HIT COLLIDERS follow our pose (GameAnimationUtils.AnimateColliders after posing the skin) - else they stay in the take-over pose
	//! INCAPACITATED: once ours lies still (s_fHandBackStill s), hand him back to the game LYING, still unconscious.
	//! The game then plays its own down -> wake-up (prone pose, 2 s get-up) with no fall of its own. Off: he stays
	//! ours until he wakes and is handed back standing - the game then replays its whole ragdoll from standing
	static bool s_bHandBackDown = true;
	//! his HIT COLLIDERS while ours: his body stays in the COLLISION world (fire-geometry layers only) where he was
	//! taken over - script cannot move it. His entity is PINNED to it and our pose (position + tilt) goes into his
	//! bones, so the colliders (bones on that body) are where he is drawn. Off: his physics is out of the world
	//! (NONE) and his entity follows our pelvis - colliders stay upright at the take-over
	static bool s_bHitCollidersFollow = true;
	//! LYING HAND-BACK: our pose stays on his bones until the GAME's ragdoll has started (it starts from his bone
	//! pose - cleared at once, that was the standing pose frozen at the take-over), at most this long
	static float s_fHandOverMax = 1.0;
	//! MID-FALL hand-over: our momentum goes to the game's ragdoll as its own damage EFFECTORS
	//! (CharacterAnimationComponent.AddRagdollEffectorDamage, applied when its ragdoll starts), one per link:
	//! force = link momentum (kg m/s) x this. Units of the engine's "force" unknown - calibrate with the watch log
	static float s_fHandEffGain = 1.0;
	static float s_fHandEffRadius = 0.2;	//!< m, each effector's reach
	static float s_fHandEffLife = 0.2;		//!< s the effectors wait for the ragdoll
	static bool s_bHandOverWatch = true;	//!< log the game's ragdoll against ours for 0.5 s after a mid-fall hand-over
	//! m: in game our contact surfaces sit this much further out - the terrain is this much higher, object
	//! surfaces this much further out along their normal (his mesh is bigger than our contact spheres: limbs sank
	//! into the ground and walls). The net's height input is measured from the raised floor, as in training
	static float s_fContactMargin = 0;
	static float s_fFriction = 0.6;	//!< our solver's friction (terrain and objects alike; the nets trained on 0.6 - 1.0)
	static bool s_bDrawOurColliders = false;
	static bool s_bRagdollsCollide = true;	//!< our ragdolls collide with each other: solver sphere against solver sphere (not via the proxies)
	static float s_fRagRagBeta = 0.15;		//!< ragdoll vs ragdoll: share of the overlap pushed out per step
	static float s_fRagRagVmax = 1.0;		//!< ragdoll vs ragdoll: the fastest the overlap is pushed apart (m/s) - no launching
	static float s_fHandBackStill = 2.0;
	static bool s_bTestCam = true;		//!< test modes: the test camera (follows the spawns, orbits) and the HUD
	static bool s_bFallNet = false;		//!< the walk / crouch net losing him hands over to the FALL net (soft landing) - none for the symmetric model yet
	static string s_sFallPolicy = "$profile:ARAG_FsFallSym.txt";
	static vector s_vFsGoal;		//!< AMP goal velocity (x right, z forward, m/s)
	static bool s_bFsGoalFromMotion = true;	//!< ...or his own motion at the take-over (keeps doing what he was doing)
	static bool s_bAnatJoints = true;	//!< anatomical joint limits (ARAG_FsJointsSym.txt, JOINT DESIGN) on the reference model
	static float s_fPoseChanceNet = 0.25;	//!< RELEASE: incapacitated in a trained state - share that get a random pose instead of the net
	static int s_iLog = 1;			//!< LOG: 0 none, 1 lite (one line per event + errors), 2 verbose (everything) - ARAG_Log
	static bool s_bFate = true;		//!< RELEASE: game take-overs fade to fetal / limp (incap) or die by hit zone (off in NET TEST / lab)

	static float s_fStrength = 1.0;
	static float s_fDampScale = 1.0;
	static float s_fJointViscosity = 1.0;
	static bool s_bCapsuleFeet = true;
	static bool s_bTwinSole = false;	// as the test director (Bullet-era)
	static bool s_bSimpleBody;
	static bool s_bSprungAnkles;			//!< 11-body only: separate feet - toes up / down by muscles, sideways roll on a stiff spring
	static float s_fAnkleSpringK = 600;		//!< N m/rad per ankle, solver-side engine spring
	static float s_fAnkleSpringD = 0.006;	//!< engine spring damping (0..1; keep K x D small - see the ragdoll)
	static bool s_bSymmetricStart;
	static bool s_bFootGlue = false;	// as the test director (Bullet-era)
	static bool s_bMuscleTorque = true;
	static bool s_bMuscleNoTwist = true;
	static bool s_bSpringWithMuscles = false;
	static float s_fJointSpringK = 0.05;	// as the test director
	static float s_fJointSpringDamp = 0.04;
	static bool s_bSpringRelaxedOnly = false;
	static bool s_bExactLimits = false;
	static bool s_bFlipFlexLimits = true;
	static bool s_bGripMaterials = true;
	static bool s_bDebugDraw = false;
	static bool s_bLabels = false;
	static ref ARAG_RagBehavior s_Behavior;		//!< null = flop
	static bool s_bMuscles = true;				//!< muscle layer (Bullet-era; as the test director)
	static float s_fMuscleStrength = 3;	// as the test director (Bullet-era)
	static float s_fMuscleTone = 0.05;
	static float s_fMuscleActive = 1.0;
	static float s_fMuscleDamping = 0.2;
	static float s_fMuscleHold = 1.0;
	static float s_fBodySpinDamping = 0.3;
	static float s_fTransitionScale = 1.0;
	static ref ARAG_MusclePosture s_Posture;	//!< null = default posture

	//! a data file: the PROFILE copy if there is one (dev: enf_test.py installs there), else the copy BUNDLED
	//! with the addon (ARAG_Data/, what players get)
	static string Resolve(string path)
	{
		if (FileIO.FileExists(path))
			return path;
		string name = path;
		int c = name.LastIndexOf(":");
		if (c >= 0)
			name = name.Substring(c + 1, name.Length() - c - 1);
		array<string> tries = {"$ActiveRagdoll:ARAG_Data/" + name, "$ActiveRagdollDev:ARAG_Data/" + name, "ARAG_Data/" + name};	// the dev addon keeps the nets that do not ship
		foreach (string t : tries)
		{
			if (FileIO.FileExists(t))
				return t;
		}
		return path;
	}

	//! the REFERENCE MODEL (symmetric, null stance: symmetric_ref.py) and its anatomical joint table
	static string RefFile()
	{
		return "$profile:ARAG_FsRefSym.txt";
	}

	static string JointsFile()
	{
		return "$profile:ARAG_FsJointsSym.txt";
	}

	//! the recorder's raw capture of his idle stance (make_ref) - only the source symmetric_ref.py builds the model from
	static string IdleCaptureFile()
	{
		return "$profile:ARAG_FsRefIdle.txt";
	}

	//! Copy into a ragdoll before Build
	static void ApplyTo(ARAG_RagdollEntity rag)
	{
		rag.m_bFsAuto = s_bFeatherstone;
		rag.m_bFsBalance = s_bFsBalance;
		rag.m_sFsPolicy = s_sFsPolicy;
		rag.m_vFsGoal = s_vFsGoal;
		rag.m_bFsGoalFromMotion = s_bFsGoalFromMotion;
		rag.m_fStrength = s_fStrength;
		rag.m_fDampScale = s_fDampScale;
		rag.m_fJointViscosity = s_fJointViscosity;
		rag.m_bCapsuleFeet = s_bCapsuleFeet;
		rag.m_bTwinSole = s_bTwinSole;
		rag.m_bSimpleBody = s_bSimpleBody;
		rag.m_bSprungAnkles = s_bSprungAnkles;
		rag.m_fAnkleSpringK = s_fAnkleSpringK;
		rag.m_fAnkleSpringD = s_fAnkleSpringD;
		rag.m_bSymmetricStart = s_bSymmetricStart;
		rag.m_bFootGlue = s_bFootGlue;
		rag.m_bMuscleTorque = s_bMuscleTorque;
		rag.m_bMuscleNoTwist = s_bMuscleNoTwist;
		rag.m_bSpringWithMuscles = s_bSpringWithMuscles;
		rag.m_fJointSpringK = s_fJointSpringK;
		rag.m_fJointSpringDamp = s_fJointSpringDamp;
		rag.m_bSpringRelaxedOnly = s_bSpringRelaxedOnly;
		rag.m_bExactEngineLimits = s_bExactLimits;
		rag.m_bFlipFlexLimits = s_bFlipFlexLimits;
		rag.m_bGripMaterials = s_bGripMaterials;
		rag.m_bDebugDraw = s_bDebugDraw;
		rag.m_bLabels = s_bLabels;
		rag.m_Behavior = s_Behavior;
		rag.m_bMuscles = s_bMuscles;
		rag.m_fMuscleStrength = s_fMuscleStrength;
		rag.m_fMuscleTone = s_fMuscleTone;
		rag.m_fMuscleActive = s_fMuscleActive;
		rag.m_fMuscleDamping = s_fMuscleDamping;
		rag.m_fMuscleHold = s_fMuscleHold;
		rag.m_fBodySpinDamping = s_fBodySpinDamping;
		rag.m_fTransitionScale = s_fTransitionScale;
		rag.m_Posture = s_Posture;
	}
}
