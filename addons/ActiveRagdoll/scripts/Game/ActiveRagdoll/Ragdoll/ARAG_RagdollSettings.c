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
	static bool s_bTwinSole = true;
	static bool s_bSimpleBody;
	static bool s_bSprungAnkles;			//!< 11-body only: separate feet - toes up / down by muscles, sideways roll on a stiff spring
	static float s_fAnkleSpringK = 600;		//!< N m/rad per ankle, solver-side engine spring
	static float s_fAnkleSpringD = 0.006;	//!< engine spring damping (0..1; keep K x D small - see the ragdoll)
	static bool s_bSymmetricStart;
	static bool s_bFootGlue = true;
	static bool s_bMuscleTorque = true;
	static bool s_bMuscleNoTwist = true;
	static bool s_bSpringWithMuscles = false;
	static float s_fJointSpringK = 0.1;
	static float s_fJointSpringDamp = 0.04;
	static bool s_bSpringRelaxedOnly = false;
	static bool s_bExactLimits = false;
	static bool s_bFlipFlexLimits = true;
	static bool s_bGripMaterials = true;
	static bool s_bDebugDraw = false;
	static bool s_bLabels = false;
	static ref ARAG_RagBehavior s_Behavior;		//!< null = flop
	static bool s_bMuscles = false;				//!< muscle layer (off in normal scenarios until tuned)
	static float s_fMuscleStrength = 1.0;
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
		array<string> tries = {"$ActiveRagdoll:ARAG_Data/" + name, "ARAG_Data/" + name};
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
