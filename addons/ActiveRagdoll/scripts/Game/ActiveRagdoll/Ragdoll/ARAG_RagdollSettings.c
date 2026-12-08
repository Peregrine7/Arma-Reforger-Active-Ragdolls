//------------------------------------------------------------------------------------------------
//! Global settings for every ragdoll that replaces a game character (wounded / killed soldiers).
//! Defaults below apply in any scenario; the test director copies its attributes here when it starts.
//------------------------------------------------------------------------------------------------
class ARAG_RagdollSettings
{
	//! Replace the vanilla ragdoll of ANY character that goes unconscious or dies
	static bool s_bReplaceVanilla = true;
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
	//! RE-SEAT: the engine culls his mesh and picks its LOD from his ENTITY, not his bones. When our pose is this far
	//! (m) or this turned (deg) from his pinned body, his entity (and body) is teleported onto our pose
	static float s_fReseatDist = 0.3;
	static float s_fReseatDeg = 20;
	//! LYING HAND-BACK: our pose stays on his bones until the GAME's ragdoll has started (it starts from his bone
	//! pose - cleared at once, that was the standing pose frozen at the take-over), at most this long
	static float s_fHandOverMax = 1.0;
	//! m: in game our contact surfaces sit this much further out - the terrain is this much higher, object
	//! surfaces this much further out along their normal (his mesh is bigger than our contact spheres: limbs sank
	//! into the ground and walls). The net's height input is measured from the raised floor, as in training
	static float s_fContactMargin = 0;
	//! SOLVES PER STEP of our solver. 1 = the old LAGGED friction law, one solve (cheapest). 2 - 4 = EXACT friction
	//! (never past Coulomb), re-solving when a contact pulls, a slide would reverse or a stick passes mu x its normal
	//! force - each re-solve a whole solve. A ragdoll that shows a blow-up (a big momentum or energy correction, a
	//! speed clamp) gets s_iCoulombPassesBlown from then on
	static int s_iCoulombPasses = 2;	//!< 2: exact friction at most two solves a step (fs_ref tumbles: as good as 4)
	static int s_iCoulombPassesBlown = 4;	//!< at most 4 (ARAG_FsRagdoll.COULOMB_PASSES)
	//! solver steps one frame may take to catch up (60 Hz: 4 = keeps real time down to 15 fps); the rest of a slower
	//! frame is dropped (slow motion for that frame) instead of carried into the next
	static int s_iMaxStepsPerFrame = 4;
	//! his proxies on a layer of their own (ARAG_RagdollEntity.ProxyLayer): the world, not each other. Off = the
	//! Ragdoll layer (they collide with each other in the engine, thrown away by script)
	static bool s_bProxyOwnLayer = true;
	static float s_fFriction = 1.0;	//!< our solver's friction (terrain and objects alike; the nets trained on 0.6 - 1.0; 1.0 = the training default)
	//! BODY DAMPING of our solver: every link braked against the WORLD (f = -lin m v at its centre of mass,
	//! tau = -ang Ic w). Not physical (air drag is ~0.4 v^2 N on the whole body, and nothing brakes a tumble's
	//! spin): a stabiliser (Bullet's ragdoll-demo values). The nets trained with 0.05 / 0.85; 0 / 0 = none.
	//! Joint damping (between links) is separate: ARAG_FsRagdoll m_fJd per joint.
	static float s_fLinDamp = 0.05;
	static float s_fAngDamp = 0.85;
	static bool s_bDrawOurColliders = false;
	static bool s_bRagdollsCollide = true;	//!< our ragdolls collide with each other: solver sphere against solver sphere (not via the proxies)
	static float s_fRagRagBeta = 0.15;		//!< ragdoll vs ragdoll: share of the overlap pushed out per step
	static float s_fRagRagVmax = 1.0;		//!< ragdoll vs ragdoll: the fastest the overlap is pushed apart (m/s) - no launching
	static float s_fHandBackStill = 2.0;
	static bool s_bTestCam = true;		//!< test modes: the test camera (follows the spawns, orbits) and the HUD
	static vector s_vFsGoal;		//!< AMP goal velocity (x right, z forward, m/s)
	static bool s_bFsGoalFromMotion = true;	//!< ...or his own motion at the take-over (keeps doing what he was doing)
	static bool s_bAnatJoints = true;	//!< anatomical joint limits (ARAG_FsJointsSym.txt, JOINT DESIGN) on the reference model
	static float s_fPoseChanceNet = 0.25;	//!< RELEASE: incapacitated in a trained state - share that get a random pose instead of the net
	static int s_iLog = 1;			//!< LOG: 0 none, 1 lite (one line per event + errors), 2 verbose (everything) - ARAG_Log
	static bool s_bFate = true;		//!< RELEASE: game take-overs fade to fetal / limp (incap) or die by hit zone (off in NET TEST / lab)

	static bool s_bDebugDraw = false;

	static const string BUNDLE_DIR = "$profile:ActiveRagdoll/";	//!< where the bundled data is written out
	protected static ref set<string> s_aWritten;		//!< bundled files written out this session

	//! a data file: the PROFILE copy if there is one (dev: enf_test.py installs there), else the addon's
	//! ARAG_Data/ (unpacked addons only - Workbench packing leaves .txt files out), else the copy BUNDLED in
	//! the scripts (ARAG_BundledData, what players get), written out to $profile:ActiveRagdoll/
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
		string bundled = WriteBundled(name);
		if (bundled != "")
			return bundled;
		return path;
	}

	//! the bundled copy of a data file, written to $profile:ActiveRagdoll/ (once per session, so an updated
	//! mod replaces an old copy). "" = not bundled or not writable
	protected static string WriteBundled(string name)
	{
		string dest = BUNDLE_DIR + name;
		if (!s_aWritten)
			s_aWritten = new set<string>();
		if (s_aWritten.Contains(name))
			return dest;
		array<string> lines = {};
		if (!ARAG_BundledData.Lines(name, lines))
			return "";
		FileIO.MakeDirectory(BUNDLE_DIR);
		FileHandle f = FileIO.OpenFile(dest, FileMode.WRITE);
		if (!f)
		{
			ARAG_Log.L("[ActiveRagdoll] could not write the bundled data file " + dest, LogLevel.ERROR);
			return "";
		}
		foreach (string l : lines)
			f.WriteLine(l);
		f.Close();
		s_aWritten.Insert(name);
		ARAG_Log.V(string.Format("[ActiveRagdoll] data %1: the bundled copy (%2 lines) -> %3", name, lines.Count(), dest), LogLevel.NORMAL);
		return dest;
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
		rag.m_bFsAuto = true;
		rag.m_bFsBalance = s_bFsBalance;
		rag.m_sFsPolicy = s_sFsPolicy;
		rag.m_vFsGoal = s_vFsGoal;
		rag.m_bFsGoalFromMotion = s_bFsGoalFromMotion;
		rag.m_bDebugDraw = s_bDebugDraw;
	}
}
