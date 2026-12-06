//------------------------------------------------------------------------------------------------
//! Active Ragdoll - test scenario director.
//!
//! Place one in a world. In play mode it spawns a row of characters in front of itself and loops each
//! one: ragdoll -> behaviour (program / pose show, or flail -> fetal) -> release / get up -> repeat.
//! Settings in "Active Ragdoll" drive the core controller; "Active Ragdoll Tests" turns on diagnostics
//! (Tests/ folder).
//------------------------------------------------------------------------------------------------
[EntityEditorProps(category: "ActiveRagdoll", description: "Spawns test dummies and loops them through the active ragdoll demo.")]
class ARAG_TestDirectorEntityClass : GenericEntityClass
{
}

//------------------------------------------------------------------------------------------------
class ARAG_TestDirectorEntity : GenericEntity
{
	// Scenario -----------------------------------------------------------------------------------
	[Attribute("{6058AB54781A0C52}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_AMG.et", UIWidgets.ResourcePickerThumbnail, "Character prefab to spawn", "et", category: "Active Ragdoll")]
	protected ResourceName m_sCharacterPrefab;

	protected int m_iCount = 1;	// not exposed for now

	protected float m_fSpacing = 2.5;	// not exposed for now

	[Attribute("1", UIWidgets.CheckBox, "Spawn test soldiers. OFF = settings only (for a normal scene - Game Master, Arland...): the Ragdoll options apply to every soldier shot / killed there, nothing is spawned", category: "Active Ragdoll")]
	protected bool m_bSpawnTest;

	[Attribute("6", UIWidgets.EditBox, "Distance in front of the director to spawn the row (m)", category: "Active Ragdoll")]
	protected float m_fDistance;

	[Attribute("0", UIWidgets.EditBox, "Spawn height above the ground (m) - use with zero-g so they float free", category: "Active Ragdoll")]
	protected float m_fSpawnHeight;

	[Attribute("1.0", UIWidgets.Slider, "World gravity multiplier (0 = zero-g). GLOBAL: affects the whole world.", "0 1 0.05", category: "Active Ragdoll")]
	protected float m_fGravityScale;

	protected float m_fRestTime = 7;	// not exposed for now

	protected float m_fStagger = 0.35;	// not exposed for now

	[Attribute("3.0", UIWidgets.EditBox, "Delay after game start before spawning (s)", category: "Active Ragdoll")]
	protected float m_fStartDelay;

	// Behaviour ----------------------------------------------------------------------------------
	protected bool m_bProgram = true;	// not exposed for now

	protected bool m_bGlides = false;	// not exposed for now

	protected float m_fFlailTime = 3;	// not exposed for now

	protected float m_fFetalTime = 6;	// not exposed for now

	// Muscles ------------------------------------------------------------------------------------
	protected float m_fStrength = 1;	// not exposed for now

	protected float m_fFetalStrength = 1;	// not exposed for now

	protected float m_fKickFreq = 1.6;	// not exposed for now (old effector route; our ragdoll: ARAG_AnimKick)

	protected bool m_bRagMuscles = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fRagMuscleStrength = 3;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fRagPostureTone = 0.05;	// tuned, hidden

	protected float m_fRagMuscleActive = 1.0;	// tuned, hidden

	protected float m_fRagMusclePassiveDamping = 0.2;	// tuned, hidden

	protected float m_fRagMuscleHold = 1.0;	// tuned, hidden

	protected float m_fRagBodySpinDamping = 0.3;	// tuned, hidden

	protected float m_fRagTransitionScale = 1.0;	// tuned, hidden

	protected ref ARAG_MusclePosture m_RagPosture;	// hidden: null = default neutral posture

	protected ref ARAG_RagBehavior m_RagBehavior;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fRagJointSpring = 0.05;	// tuned, hidden

	protected float m_fRagJointDamp = 0.04;	// tuned, hidden

	protected bool m_bRagSpringRelaxedOnly = false;	// tuned, hidden

	protected float m_fKickStrength = 1;	// not exposed for now

	protected float m_fKickDownBoost = 1;	// not exposed for now

	protected float m_fFatigueStrengthTime = 60;	// not exposed for now

	protected float m_fFatigueThresholdTime = 45;	// not exposed for now

	// Own ragdoll --------------------------------------------------------------------------------
	protected bool m_bOwnRagdoll = false;	// not exposed for now

	protected float m_fRagStrength = 1.0;	// tuned, hidden

	protected float m_fRagDamping = 1.0;	// tuned, hidden

	protected float m_fRagJointViscosity = 1.0;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagCapsuleFeet = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagTwinSole = false;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagSimpleBody = false;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagSprungAnkles = false;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fRagAnkleSpringK = 600;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fRagAnkleSpringD = 0.006;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagFootGlue = false;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagMuscleTorque = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagMuscleNoTwist = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bRagExactLimits = false;	// tuned, hidden

	protected float m_fRagSideOffset = 1.2;	// not exposed for now

	// m_bRagDraw removed: our ragdoll draws when "Draw span lines and pushes" (m_bDebugDraw) is ticked

	[Attribute("0", UIWidgets.CheckBox, "REPLACE a soldier with our ragdoll: after 2 s he is taken over (skinned from our bodies)", category: "Ragdoll")]
	protected bool m_bRagReplace;

	protected int m_iSkinOrder = 0;	// not exposed for now

	[Attribute("0", UIWidgets.ComboBox, "Replace: what happens to the soldier at 2 s", category: "Ragdoll", enums: { new ParamEnum("Wounded (taken over standing, keeps rifle)", "0"), new ParamEnum("Killed (the game kills him, ours takes over limp)", "1"), new ParamEnum("Standing (taken over upright)", "2"), new ParamEnum("NET TEST (the net on 7 soldiers - standing and walking starts, recorded to $profile:ARAG_Tests/<Test name>)", "7"), new ParamEnum("PLAYBACK (replays $profile:ARAG_Tests/<Test name> on skinned soldiers, looping)", "8"), new ParamEnum("JITTER LAB (Python drives it: jobs in $profile:ARAG_JitterLab - run jitterlab.py)", "6"), new ParamEnum("POSETEST (our solver: each Featherstone pose on its own soldier, plus the show of all of them)", "9"), new ParamEnum("TEST SUITE (menu: every test, its settings, run one / a suite / all; then: python release_test.py --eval latest)", "10"), new ParamEnum("FATE DESIGN (how soldiers go down: rules, fates, designed poses + reaches; play them out, save to the game)", "11"), new ParamEnum("JOINT DESIGN (joint limits by eye on a floating soldier: pick a joint and a limit, he holds it; save to the skeleton's joint file)", "12"), new ParamEnum("INCAP PROBE (vanilla vs ours through unconscious -> wake-up, every phase logged to $profile:ARAG_Tests/incap_probe.txt)", "13") })]
	protected int m_iRagReplaceMode;

	[Attribute("1", UIWidgets.CheckBox, "OUR SOLVER: replaced ragdolls run on our Featherstone physics (exact joints, no jitter). Off = the old Bullet ragdoll", category: "Ragdoll")]
	protected bool m_bFeatherstone;

	[Attribute("1", UIWidgets.CheckBox, "BALANCE (test): EVERY take-over balances with the trained net - the test soldier and anyone shot / killed in game. Off = limp", category: "Ragdoll")]
	protected bool m_bFsBalance;

	[Attribute("$profile:ARAG_FsStudentWalk_09RL1.txt", UIWidgets.EditBox, "Balance net file: a command-only student (fs_student.py / fs_student_rl.py, \"fsstudent\", trained on the symmetric model; e.g. ARAG_FsStudentWalk_09RL1.txt the RL-tuned walk, ...WalkCrouchMoE.txt 4 experts + a gate, ...WalkCrouch128.txt the small 128-128 net). Old AMP nets (\"fsamp\") were trained on the removed OLD model and are refused", category: "Ragdoll")]
	protected string m_sFsBalanceNet;

	[Attribute("0 0 0", UIWidgets.Coords, "AMP goal velocity at take-over, m/s, his heading frame: x = right, z = forward (0 0 0 = stand; walking ~1.5 forward, sidestep ~1.0)", category: "Ragdoll")]
	protected vector m_vFsGoal;

	[Attribute("1", UIWidgets.CheckBox, "AMP goal = HIS OWN MOTION at the take-over (walking on keeps walking, standing stands). Off = the goal velocity above", category: "Ragdoll")]
	protected bool m_bFsGoalFromMotion;

	[Attribute("1", UIWidgets.CheckBox, "RELEASE: game take-overs fade - incapacitated: net, fetal, flop; dead: by hit zone (head limp, chest kick, stomach curl). Always off in NET TEST and JITTER LAB", category: "Ragdoll")]
	protected bool m_bFate;

	[Attribute("2", UIWidgets.ComboBox, "LOG: what our ragdoll writes to the log (any scene this director is in)", category: "Ragdoll", enums: { new ParamEnum("None", "0"), new ParamEnum("Lite (one line per take-over / death / wake-up / knockdown, and errors)", "1"), new ParamEnum("Verbose (everything: bodies, joints, solver traces, hits)", "2") })]
	protected int m_iLog;

	[Attribute("1", UIWidgets.CheckBox, "HIT COLLIDERS FOLLOW OUR POSE: after posing his skin, his hit colliders are moved to it (GameAnimationUtils.AnimateColliders). Off = they stay in the take-over pose (head shots miss)", category: "Ragdoll")]
	protected bool m_bAnimateColliders;

	[Attribute("0", UIWidgets.CheckBox, "DEBUG: draw every character's HIT COLLIDERS (red head, yellow torso, blue arms, green legs), his head as drawn (white) and where bullets did damage (magenta, 4 s)", category: "Ragdoll")]
	protected bool m_bDrawHitZones;

	[Attribute("0", UIWidgets.CheckBox, "DEBUG: draw the RAGDOLL MANAGER's box round every character (green clear, red a vehicle in it: vanilla) and the vehicles near, swept along their velocity", category: "Ragdoll")]
	protected bool m_bDrawManagerBoxes;

	[Attribute("1", UIWidgets.CheckBox, "RAGDOLL MANAGER: a vehicle in a character's box (or about to reach it) -> the game's own ragdoll, not ours", category: "Ragdoll")]
	protected bool m_bManagerVehicles;

	[Attribute("3", UIWidgets.Slider, "RAGDOLL MANAGER: at most this many of OUR ragdolls running at once (the rest: the game's own). Priority: killed by us > near us > the rest", "1 10 1", category: "Ragdoll")]
	protected int m_iManagerMaxOurs;

	[Attribute("0.6", UIWidgets.Slider, "FRICTION of our ragdoll on the ground and objects (one value for every surface; the nets trained on 0.6 - 1.0)", "0.3 1.2 0.05", category: "Ragdoll")]
	protected float m_fFriction;

	[Attribute("1", UIWidgets.Slider, "MID-FALL HAND-OVER: our momentum passed to the game's ragdoll as damage effectors, force = link momentum x this (the GAME RAGDOLL log lines show its speed against ours: tune until they match)", "0 50 0.1", category: "Ragdoll")]
	protected float m_fHandEffGain;

	[Attribute("1", UIWidgets.CheckBox, "INCAPACITATED: once ours lies still, hand him back to the game LYING and still unconscious (the game plays its down pose and wake-up). Off = ours until he wakes, handed back standing (the game then replays its fall)", category: "Ragdoll")]
	protected bool m_bHandBackDown;

	[Attribute("1", UIWidgets.CheckBox, "HIT COLLIDERS FOLLOW HIM while ours: his physics stays in the collision world (not simulated, fire-geometry layers only) so it moves and tilts with him. Off = out of the world: colliders stay upright where he was taken over", category: "Ragdoll")]
	protected bool m_bHitCollidersFollow;

	[Attribute("0", UIWidgets.Slider, "CONTACT MARGIN (m): our ragdoll's floor and object surfaces this much further out (his mesh is bigger than our contact spheres). 0 = as trained", "0 0.15 0.005", category: "Ragdoll")]
	protected float m_fContactMargin;

	[Attribute("0", UIWidgets.CheckBox, "DEBUG: draw OUR ragdoll's collision spheres (ground contact + self-collision): yellow torso, red head / neck, blue arms, green legs, white touching the ground; a panel lists each part's sphere radii", category: "Ragdoll")]
	protected bool m_bDrawOurColliders;

	[Attribute("1", UIWidgets.CheckBox, "TEST CAMERA + HUD in TEST SUITE / POSETEST: a camera that goes to the new spawns and orbits (J/L, I/K, U/O, P auto, C off), and a panel with what the test does and each ragdoll's state", category: "Ragdoll")]
	protected bool m_bTestCam;

	[Attribute("", UIWidgets.EditBox, "NET TEST / PLAYBACK: the test folder under $profile:ARAG_Tests/ (empty: NET TEST writes <net file name>, PLAYBACK plays 'latest' = the last enf_test.py run)", category: "Ragdoll")]
	protected string m_sTestName;

	[Attribute("10", UIWidgets.EditBox, "NET TEST: seconds per soldier", category: "Ragdoll")]
	protected float m_fTestDuration;

	[Attribute("1", UIWidgets.Slider, "PLAYBACK speed (1 = real time, 0.25 = slow motion)", "0.05 2 0.05", category: "Ragdoll")]
	protected float m_fPlaySpeed;

	protected ref ARAG_NetTest m_NetTest;
	protected ref ARAG_NetPlayback m_Playback;
	protected ref ARAG_PoseTest m_PoseTest;
	protected ref ARAG_ReleaseRun m_ReleaseRun;
	protected ref ARAG_TestMenu m_TestMenu;
	protected ref ARAG_FateDesign m_FateDesign;
	protected ref ARAG_IncapProbe m_IncapProbe;

	protected bool m_bRagReplaceVanilla = true;	// tuned, hidden

	protected bool m_bRagFlipFlex = true;	// tuned, hidden

	protected bool m_bRagGripMaterials = true;	// tuned, hidden

	protected ResourceName m_sSkinBody = "{5D19E7B3A2C64F0C}Prefabs/ARAG_SkinBody.et";	// not exposed for now

	protected ResourceName m_sSkinHead = "{5D19E7B3A2C64F0D}Prefabs/ARAG_SkinHead.et";	// not exposed for now

	protected IEntity m_RagSource;
	protected ARAG_RagdollEntity m_Ragdoll;
	protected ref array<ARAG_RagdollEntity> m_aRagdolls = {};
	protected float m_fRagTimer = -1;
	protected ARAG_RagdollEntity m_NbpRag;		//!< set-length test ragdoll
	protected float m_fNbpT = -1;
	protected float m_fNbpLog;
	protected float m_fNbpFirstSettled = -1;

	protected float m_fNbpServo = 0;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bNbpHold = false;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bNbpTwist = false;	// hidden: Bullet-era (fixed at the world's saved value)

	// Physics bench ------------------------------------------------------------------------------
	protected bool m_bPhysicsBench = false;	// hidden: Bullet-era (fixed at the world's saved value)
	protected ref ARAG_PhysicsBench m_Bench;

	// Balance (machine learning) -----------------------------------------------------------------
	protected bool m_bRagBalance = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected int m_iTrainWorkers = 6;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bTrainFresh = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bTrainReflex = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bTrainNet = true;	// hidden: Bullet-era (fixed at the world's saved value)

	protected int m_iNetLayout = 3;	// hidden: Bullet-era (fixed at the world's saved value)

	protected bool m_bNetPoseServo = false;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fTrainStep = 0.025;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fTrainNoise = 0.055;	// hidden: Bullet-era (fixed at the world's saved value)

	protected float m_fStanceSprings = 0;	// hidden: Bullet-era (fixed at the world's saved value)

	static const float TRAIN_SPACING = 3.0;	//!< m between training soldiers
	protected ref ARAG_BalanceTrainer m_Trainer;
	protected ref ARAG_JitterLab m_Lab;
	protected ref array<ref ARAG_BalanceWorker> m_aWorkers = {};
	protected ref ARAG_BalancePolicy m_PlayPolicy;
	protected ref array<ref ARAG_StanceWorker> m_aStance = {};		//!< every setup (results kept)
	protected ref array<ref ARAG_StanceWorker> m_aStanceLive = {};	//!< the batch running now
	protected int m_iStanceNext;
	protected bool m_bStanceSummary;

	// Debug --------------------------------------------------------------------------------------
	[Attribute("0", UIWidgets.CheckBox, "Debug draw: our solver's contact spheres (red = touching), bones and joints; the lab rigs too", category: "Debug")]
	protected bool m_bDebugDraw;

	[Attribute("0", UIWidgets.CheckBox, "Named labels at body centres (yellow) and joint pivots (cyan, with reached flex)", category: "Debug")]
	protected bool m_bLabels;

	protected bool m_bLabelBones = false;	// not exposed for now

	protected bool m_bTelemetry = false;	// not exposed for now

	// Tests --------------------------------------------------------------------------------------
	protected bool m_bEffectorTest = false;	// not exposed for now

	protected bool m_bPracticeProgram = false;	// not exposed for now

	protected bool m_bJointTests = false;	// not exposed for now

	protected bool m_bAxisTest = false;	// not exposed for now

	protected bool m_bInspect = false;	// not exposed for now

	protected bool m_bAdaptGains = true;	// not exposed for now

	[Attribute("60", UIWidgets.EditBox, "Physics update rate in Hz (0 = engine default). GLOBAL. The game runs 60; our solver steps at 60 Hz on its own clock either way", category: "Active Ragdoll")]
	protected int m_iPhysicsRate;

	protected bool m_bPuppetProbe = false;	// not exposed for now

	protected ResourceName m_sPuppetPrefab = "{5D19E7B3A2C64F08}Prefabs/ARAG_PuppetPlain.et";	// not exposed for now

	protected bool m_bBoneSetTest = false;	// not exposed for now

	static const ResourceName PUPPET_AUTO = "{5D19E7B3A2C64F09}Prefabs/ARAG_PuppetPlainAuto.et";

	// State --------------------------------------------------------------------------------------
	protected ref array<IEntity> m_aDummies = {};
	protected ref array<ref ARAG_ActiveRagdollTestController> m_aControllers = {};
	protected ref array<float> m_aCountdowns = {};	//!< per dummy, time until the next cycle starts
	protected bool m_bSpawned;
	protected float m_fClock;
	protected bool m_bAuthority;

	protected IEntity m_Puppet;
	protected bool m_bPuppetRetried;
	protected ref ARAG_PuppetProbe m_PuppetProbe;
	protected ref ARAG_BoneOverrideTest m_BoneTest;
	protected float m_fBoneTestTimer = -1;

	//------------------------------------------------------------------------------------------------
	void ARAG_TestDirectorEntity(IEntitySource src, IEntity parent)
	{
		SetEventMask(EntityEvent.INIT | EntityEvent.FRAME);
	}

	//------------------------------------------------------------------------------------------------
	override void EOnInit(IEntity owner)
	{
		if (!GetGame().InPlayMode())
			return;

		// Physics + ragdoll start must run where the characters are owned (server / singleplayer)
		m_bAuthority = Replication.IsServer() || !Replication.IsRunning();
	}

	//------------------------------------------------------------------------------------------------
	override void EOnFrame(IEntity owner, float timeSlice)
	{
		if (!m_bAuthority || !GetGame().InPlayMode())
			return;

		m_fClock += timeSlice;

		if (!m_bSpawned)
		{
			if (m_fClock >= m_fStartDelay)
				Spawn();
			return;
		}

		if (m_Bench)
		{
			m_Bench.Frame(timeSlice);
			return;
		}
		if (m_Trainer)
		{
			UpdateTraining(timeSlice);
			return;
		}
		if (m_Lab)
		{
			m_Lab.Update(timeSlice);
			return;
		}
		if (m_NetTest)
		{
			m_NetTest.Update(timeSlice);
			return;
		}
		if (m_Playback)
		{
			m_Playback.Update(timeSlice);
			return;
		}
		if (m_PoseTest)
		{
			m_PoseTest.Update(timeSlice);
			return;
		}
		if (m_ReleaseRun)
		{
			m_ReleaseRun.Update(timeSlice);
			return;
		}
		if (m_TestMenu)
		{
			m_TestMenu.Update(timeSlice);
			return;
		}
		if (m_FateDesign)
		{
			m_FateDesign.Update(timeSlice);
			return;
		}
		if (m_IncapProbe)
		{
			m_IncapProbe.Update(timeSlice);
			return;
		}
		if (!m_aStance.IsEmpty())
		{
			UpdateStanceTest(timeSlice);
			return;
		}
		UpdateStandaloneTests(timeSlice);
		UpdateNbpTest(timeSlice);

		for (int i = 0; i < m_aDummies.Count(); i++)
		{
			if (!m_aDummies[i])
				continue;

			ARAG_ActiveRagdollTestController ctrl = m_aControllers[i];
			if (!ctrl.IsFinished())
			{
				ctrl.m_bDebugDraw = m_bDebugDraw;
				ctrl.m_bLabels = m_bLabels;
				ctrl.m_bLabelBones = m_bLabelBones;
				ctrl.m_bTelemetry = m_bTelemetry && i == 0;
				ctrl.m_fStrength = m_fStrength;
				ctrl.m_fFetalStrength = m_fFetalStrength;
				ctrl.Update(timeSlice);
				if (ctrl.IsFinished())
					m_aCountdowns[i] = m_fRestTime;
				continue;
			}

			m_aCountdowns[i] = m_aCountdowns[i] - timeSlice;
			if (m_aCountdowns[i] > 0)
				continue;

			ConfigureController(ctrl);
			if (!ctrl.Start(m_fFlailTime, m_fFetalTime))
				m_aCountdowns[i] = 1.0; // e.g. still getting up - try again shortly
		}
	}

	//------------------------------------------------------------------------------------------------
	//! Settings read at each cycle start
	protected void ConfigureController(ARAG_ActiveRagdollTestController ctrl)
	{
		ctrl.m_bProgramMode = m_bProgram;
		ctrl.m_bGlides = m_bGlides;
		ctrl.m_fKickFreq = m_fKickFreq;
		ctrl.m_fKickStrength = m_fKickStrength;
		ctrl.m_fKickDownBoost = m_fKickDownBoost;
		ctrl.m_fFatigueStrengthTime = m_fFatigueStrengthTime;
		ctrl.m_fFatigueThresholdTime = m_fFatigueThresholdTime;
		ctrl.m_bAdaptGains = m_bAdaptGains;
		ctrl.m_bZeroG = m_fGravityScale < 0.05;

		ctrl.m_bTestMode = m_bEffectorTest;
		ctrl.m_bPracticeProgram = m_bPracticeProgram;
		ctrl.m_bJointTests = m_bJointTests;
		ctrl.m_bAxisTest = m_bAxisTest;
		ctrl.m_bInspect = m_bInspect;
	}

	//------------------------------------------------------------------------------------------------
	protected void Spawn()
	{
		m_bSpawned = true;
		PushRagdollSettings();

		int rate = PhysicsWorld.GetUpdateRate(this);
		ARAG_Log.V(string.Format("[ActiveRagdoll] Physics update rate %1 Hz (time slice %2 s)", rate, PhysicsWorld.GetTimeSlice(this)), LogLevel.WARNING);
		if (m_iPhysicsRate > 0 && m_iPhysicsRate != rate)
		{
			PhysicsWorld.SetUpdateRate(this, m_iPhysicsRate);
			ARAG_Log.V(string.Format("[ActiveRagdoll] Physics update rate %1 -> %2 Hz (time slice %3 s)", rate, PhysicsWorld.GetUpdateRate(this), PhysicsWorld.GetTimeSlice(this)), LogLevel.WARNING);
		}

		// Gravity is per world and the play world is rebuilt every time Play starts, so it isn't restored
		if (m_fGravityScale != 1.0)
		{
			vector g = PhysicsWorld.GetGravity(this);
			PhysicsWorld.SetGravity(this, g * m_fGravityScale);
			ARAG_Log.V(string.Format("[ActiveRagdoll] World gravity %1 -> %2", g, PhysicsWorld.GetGravity(this)), LogLevel.WARNING);
		}

		if (!m_bSpawnTest)
		{
			ARAG_Log.L(string.Format("[ActiveRagdoll] director: SETTINGS ONLY - every soldier shot / killed here goes to our ragdoll (our solver %1, balance %2, fade %3, net %4)", ARAG_RagdollSettings.s_bFeatherstone, ARAG_RagdollSettings.s_bFsBalance, ARAG_RagdollSettings.s_bFate, ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.s_sFsPolicy)), LogLevel.WARNING);
			return;
		}
		if (m_bPhysicsBench)
		{
			m_Bench = new ARAG_PhysicsBench();
			m_Bench.Start(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 3)
		{
			StartTraining();
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 4)
		{
			StartStanceTest();
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 6)
		{
			m_Lab = new ARAG_JitterLab(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 7)
		{
			m_NetTest = new ARAG_NetTest();
			m_NetTest.Start(this, m_sFsBalanceNet, m_sTestName, m_fTestDuration, "");
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 10)
		{
			// the test MENU: pick a test (its settings page), a suite, or everything
			m_TestMenu = new ARAG_TestMenu();
			m_TestMenu.Start(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 11)
		{
			// FATE DESIGN: the fate table and the pose library, edited and played out here
			m_FateDesign = new ARAG_FateDesign();
			m_FateDesign.Start(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 13)
		{
			// INCAP PROBE: the game's incapacitation sequence next to ours, logged phase by phase
			m_IncapProbe = new ARAG_IncapProbe();
			m_IncapProbe.Start(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 12)
		{
			// JOINT DESIGN: the anatomical joint limits, by eye (it is a FATE DESIGN screen: the same keys and rows)
			m_FateDesign = new ARAG_JointDesign();
			m_FateDesign.Start(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 9)
		{
			m_PoseTest = new ARAG_PoseTest();
			m_PoseTest.Start(this);
			return;
		}
		if (m_bRagReplace && m_iRagReplaceMode == 8)
		{
			string pname = m_sTestName;
			if (pname.Trim().Length() == 0)
				pname = "latest";	// enf_test.py keeps $profile:ARAG_Tests/latest = the last test run
			m_Playback = new ARAG_NetPlayback();
			m_Playback.Start(this, pname, m_fPlaySpeed);
			return;
		}
		if (m_bOwnRagdoll || m_bRagReplace)
		{
			m_RagSource = SpawnAtFront(m_sCharacterPrefab, 0);
			m_fRagTimer = 0;
			return;
		}
		if (m_bBoneSetTest)
		{
			m_Puppet = SpawnAtFront(m_sCharacterPrefab, 0);
			m_fBoneTestTimer = 0;
			return;
		}
		if (m_bPuppetProbe)
		{
			SpawnPuppet();
			return;
		}

		Resource res = Resource.Load(m_sCharacterPrefab);
		if (!res || !res.IsValid())
		{
			ARAG_Log.V("[ActiveRagdoll] Invalid character prefab: " + m_sCharacterPrefab, LogLevel.ERROR);
			return;
		}

		for (int i = 0; i < m_iCount; i++)
		{
			float offset = (i - (m_iCount - 1) * 0.5) * m_fSpacing;
			IEntity dummy = SpawnAtFront(m_sCharacterPrefab, offset);
			if (!dummy)
				continue;
			m_aDummies.Insert(dummy);
			m_aControllers.Insert(new ARAG_ActiveRagdollTestController(dummy));
			m_aCountdowns.Insert(1.5 + i * m_fStagger);
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll] Spawned %1 dummies", m_aDummies.Count()));
	}

	//------------------------------------------------------------------------------------------------
	// Balance training: a row of soldiers, each taken over standing, running episodes for the trainer
	//------------------------------------------------------------------------------------------------
	//! Engine springs toward the standing build pose on top of the muscles (0 = off)
	static void ApplyStanceSprings(float k)
	{
		if (k > 0)
		{
			ARAG_RagdollSettings.s_fJointSpringK = k;
			ARAG_RagdollSettings.s_bSpringWithMuscles = true;
		}
	}

	protected void StartTraining()
	{
		m_Trainer = new ARAG_BalanceTrainer();
		m_Trainer.m_fAlpha = m_fTrainStep;
		m_Trainer.m_fSigma = m_fTrainNoise;
		m_Trainer.m_fStanceSprings = m_fStanceSprings;
		m_Trainer.m_bReflex = m_bTrainReflex;
		m_Trainer.m_bNet = m_bTrainNet;
		m_Trainer.Start(m_bTrainFresh);
		int n = Math.Max(m_iTrainWorkers, 1);
		for (int i = 0; i < n; i++)
		{
			ARAG_BalanceWorker w = new ARAG_BalanceWorker(i);
			m_aWorkers.Insert(w);
			SpawnWorker(w, n);
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][train] balance training with %1 soldiers, %2 episodes per generation (gravity x%3)",
			n, 2 * m_Trainer.m_iDirs, m_fGravityScale), LogLevel.WARNING);
	}

	//------------------------------------------------------------------------------------------------
	// Stance test: one soldier per stance setup, side by side
	//------------------------------------------------------------------------------------------------
	protected void StartStanceTest()
	{
		array<ref ARAG_StanceConfig> cfgs = {};
		ARAG_StanceTest.Configs(cfgs);
		for (int i = 0; i < cfgs.Count(); i++)
			m_aStance.Insert(new ARAG_StanceWorker(i, cfgs[i]));
		ARAG_Log.V(string.Format("[ActiveRagdoll][stance] %1 setups, %2 at a time, %3 trials each (gravity x%4)", cfgs.Count(), ARAG_StanceTest.BATCH, ARAG_StanceWorker.TRIALS, m_fGravityScale), LogLevel.WARNING);
		NextStanceBatch();
	}

	//! Clear the last batch's soldiers, start the next BATCH setups (false = none left)
	protected bool NextStanceBatch()
	{
		foreach (ARAG_StanceWorker old : m_aStanceLive)
		{
			if (old.m_Soldier)
				SCR_EntityHelper.DeleteEntityAndChildren(old.m_Soldier);
			old.m_Soldier = null;
		}
		m_aStanceLive.Clear();
		while (m_iStanceNext < m_aStance.Count() && m_aStanceLive.Count() < ARAG_StanceTest.BATCH)
		{
			m_aStanceLive.Insert(m_aStance[m_iStanceNext]);
			m_iStanceNext++;
		}
		foreach (ARAG_StanceWorker w : m_aStanceLive)
			SpawnStanceWorker(w);
		return !m_aStanceLive.IsEmpty();
	}

	protected void SpawnStanceWorker(ARAG_StanceWorker w)
	{
		if (w.m_Soldier)
			SCR_EntityHelper.DeleteEntityAndChildren(w.m_Soldier);
		int slot = m_aStanceLive.Find(w);
		float offset = (slot - (m_aStanceLive.Count() - 1) * 0.5) * TRAIN_SPACING;
		w.Begin(SpawnAtFront(m_sCharacterPrefab, offset));
	}

	protected string NbpGravityNote()
	{
		if (m_fGravityScale > 0.01)
			return " - NOTE: set Gravity Scale to 0 for the clean test";
		return "";
	}

	//! SET-LENGTH TEST log: every 0.5 s the posture error and spin; SETTLED = mean error < 5 deg, worst < 12 deg,
	//! mean spin < 0.2 rad/s, held for 1 s. 12 s in all
	protected void UpdateNbpTest(float timeSlice)
	{
		if (m_fNbpT < 0 || !m_NbpRag)
			return;
		m_fNbpT += timeSlice;
		m_fNbpLog += timeSlice;
		float meanErr;
		float maxErr;
		string worst;
		float spin;
		float twistErr;
		float ke;
		if (!m_NbpRag.PostureError(meanErr, maxErr, worst, spin, twistErr, ke))
			return;
		bool ok = meanErr < 5 && maxErr < 12 && spin < 0.2 && ke < 1;
		if (!ok)
			m_fNbpFirstSettled = -1;
		else if (m_fNbpFirstSettled < 0)
			m_fNbpFirstSettled = m_fNbpT;
		if (m_fNbpLog >= 0.5)
		{
			m_fNbpLog = 0;
			ARAG_Log.V(string.Format("[ActiveRagdoll][nbp] t %1 s | bend / sideways error mean %2 deg, worst %3 deg: %4 | twist error mean %5 deg | body spin %6 rad/s | ENERGY %7 J (settled ~0; growing = the muscles are pumping energy in)", Math.Round(m_fNbpT * 10) * 0.1, Math.Round(meanErr * 10) * 0.1, Math.Round(maxErr), worst, Math.Round(twistErr), Math.Round(spin * 100) * 0.01, Math.Round(ke * 10) * 0.1), LogLevel.WARNING);
		}
		if (m_fNbpT >= 12)
		{
			string verdict = "NOT SETTLED (see the error / spin lines: drifting = error grows, oscillating = spin stays up)";
			if (m_fNbpFirstSettled >= 0 && m_fNbpT - m_fNbpFirstSettled >= 1)
				verdict = string.Format("SETTLED into NBP after %1 s and held", Math.Round(m_fNbpFirstSettled * 10) * 0.1);
			ARAG_Log.V("[ActiveRagdoll][nbp] RESULT: " + verdict, LogLevel.WARNING);
			m_fNbpT = -1;
		}
	}

	protected void UpdateStanceTest(float timeSlice)
	{
		bool batchDone = true;
		foreach (ARAG_StanceWorker w : m_aStanceLive)
		{
			w.Update(timeSlice);
			if (w.m_bNeedSpawn)
				SpawnStanceWorker(w);
			if (!w.IsFinished())
				batchDone = false;
		}
		bool all = false;
		if (batchDone && !m_bStanceSummary)
			all = !NextStanceBatch();
		if (all && !m_bStanceSummary)
		{
			m_bStanceSummary = true;
			ARAG_Log.V("[ActiveRagdoll][stance] ===== SUMMARY =====", LogLevel.WARNING);
			foreach (ARAG_StanceWorker s : m_aStance)
				ARAG_Log.V(string.Format("[ActiveRagdoll][stance] %1 %2: %3", s.m_Cfg.m_sId, s.m_Cfg.m_sName, s.m_sResult), LogLevel.WARNING);
		}
	}

	protected void SpawnWorker(ARAG_BalanceWorker w, int count)
	{
		if (w.m_Soldier)
			SCR_EntityHelper.DeleteEntityAndChildren(w.m_Soldier);
		float offset = (w.m_iIndex - (count - 1) * 0.5) * TRAIN_SPACING;
		w.Begin(SpawnAtFront(m_sCharacterPrefab, offset));
	}

	protected void UpdateTraining(float timeSlice)
	{
		foreach (ARAG_BalanceWorker w : m_aWorkers)
		{
			w.Update(timeSlice, m_Trainer);
			if (w.m_bNeedSpawn)
				SpawnWorker(w, m_aWorkers.Count());
		}
	}

	//! NET TEST / PLAYBACK: a soldier in front of the director, 'offset' m to the side
	IEntity TestSpawn(float offset, ResourceName prefab = "")
	{
		if (prefab.IsEmpty())
			prefab = m_sCharacterPrefab;
		return SpawnAtFront(prefab, offset);
	}

	//! NET TEST on a slope: a soldier at pos (on the ground there), facing fwd (horizontal)
	IEntity TestSpawnAt(vector pos, vector fwd, ResourceName prefab = "")
	{
		if (prefab.IsEmpty())
			prefab = m_sCharacterPrefab;
		Resource res = Resource.Load(prefab);
		if (!res || !res.IsValid())
			return null;
		vector f = fwd;
		f[1] = 0;
		f.Normalize();
		vector right = Vector(f[2], 0, -f[0]);
		vector p = pos;
		p[1] = ARAG_SlopePatch.GroundAt(GetWorld(), p);
		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		params.Transform[0] = right;
		params.Transform[1] = vector.Up;
		params.Transform[2] = f;
		params.Transform[3] = p;
		return GetGame().SpawnEntityPrefab(res, GetWorld(), params);
	}

	//! RELEASE TEST: a soldier at exactly pos (on a box: no ground snap), facing fwd
	IEntity TestSpawnAbs(vector pos, vector fwd, ResourceName prefab = "")
	{
		if (prefab.IsEmpty())
			prefab = m_sCharacterPrefab;
		Resource res = Resource.Load(prefab);
		if (!res || !res.IsValid())
			return null;
		vector f = fwd;
		f[1] = 0;
		f.Normalize();
		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		params.Transform[0] = Vector(f[2], 0, -f[0]);
		params.Transform[1] = vector.Up;
		params.Transform[2] = f;
		params.Transform[3] = pos;
		return GetGame().SpawnEntityPrefab(res, GetWorld(), params);
	}

	//! JITTER LAB: another soldier (prefab) in front of the director
	IEntity LabSpawnPrefab(ResourceName prefab)
	{
		return SpawnAtFront(prefab, 0);
	}

	//! JITTER LAB: one soldier in front of the director
	IEntity LabSpawn()
	{
		return SpawnAtFront(m_sCharacterPrefab, 0);
	}

	//! JITTER LAB: back to this director's ragdoll settings before each job's overrides
	void LabPushSettings()
	{
		PushRagdollSettings();
	}

	float LabStanceSprings()
	{
		return m_fStanceSprings;
	}

	//! Spawns a prefab m_fDistance in front of the director, 'offset' m to the side, facing back toward it
	protected IEntity SpawnAtFront(ResourceName prefab, float offset)
	{
		Resource res = Resource.Load(prefab);
		if (!res || !res.IsValid())
		{
			ARAG_Log.V("[ActiveRagdoll] Invalid prefab: " + prefab, LogLevel.ERROR);
			return null;
		}

		vector mat[4];
		GetWorldTransform(mat);
		vector fwd = mat[2];
		fwd[1] = 0;
		if (fwd.LengthSq() < 0.001)
			fwd = vector.Forward;
		fwd.Normalize();
		vector right = Vector(fwd[2], 0, -fwd[0]);
		vector pos = mat[3] + fwd * m_fDistance + right * offset;
		pos[1] = GetWorld().GetSurfaceY(pos[0], pos[2]) + m_fSpawnHeight;

		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		params.Transform[0] = -right;
		params.Transform[1] = vector.Up;
		params.Transform[2] = -fwd;
		params.Transform[3] = pos;
		return GetGame().SpawnEntityPrefab(res, GetWorld(), params);
	}

	//------------------------------------------------------------------------------------------------
	// Standalone tests (Tests/ folder)
	//------------------------------------------------------------------------------------------------
	protected void SpawnPuppet()
	{
		m_Puppet = SpawnAtFront(m_sPuppetPrefab, 0);
		if (!m_Puppet)
			return;
		ARAG_Log.V(string.Format("[ActiveRagdoll][puppet] spawned %1 (%2)", m_Puppet.ClassName(), m_sPuppetPrefab), LogLevel.WARNING);
		m_PuppetProbe = new ARAG_PuppetProbe(m_Puppet);
	}

	//! Copies the Own Ragdoll attributes into the global settings every replacement uses
	protected void PushRagdollSettings()
	{
		ARAG_Mod.s_Director = this;	// our attributes win over the player's Options settings
		ARAG_RagdollSettings.s_bReplaceVanilla = m_bRagReplaceVanilla;
		ARAG_RagdollSettings.s_fStrength = m_fRagStrength;
		ARAG_RagdollSettings.s_fDampScale = m_fRagDamping;
		ARAG_RagdollSettings.s_fJointViscosity = m_fRagJointViscosity;
		ARAG_RagdollSettings.s_bCapsuleFeet = m_bRagCapsuleFeet;
		ARAG_RagdollSettings.s_bTwinSole = m_bRagTwinSole;
		ARAG_RagdollSettings.s_bSimpleBody = m_bRagSimpleBody;
		ARAG_RagdollSettings.s_bSprungAnkles = m_bRagSimpleBody && m_bRagSprungAnkles;
		ARAG_RagdollSettings.s_fAnkleSpringK = m_fRagAnkleSpringK;
		ARAG_RagdollSettings.s_fAnkleSpringD = m_fRagAnkleSpringD;
		// symmetric build-pose start for the SET-LENGTH TEST and BALANCE TRAINING (repeatable, within every limit)
		ARAG_RagdollSettings.s_bSymmetricStart = m_bRagReplace && (m_iRagReplaceMode == 3 || m_iRagReplaceMode == 5);
		ARAG_BalanceNet.s_iLayout = m_iNetLayout;
		ARAG_BalanceNet.s_bPoseServo = m_bNetPoseServo;
		ARAG_RagdollSettings.s_bFootGlue = m_bRagFootGlue;
		ARAG_RagdollSettings.s_bMuscleTorque = m_bRagMuscleTorque;
		ARAG_RagdollSettings.s_bMuscleNoTwist = m_bRagMuscleNoTwist;
		ARAG_RagdollSettings.s_fJointSpringK = m_fRagJointSpring;
		ARAG_RagdollSettings.s_fJointSpringDamp = m_fRagJointDamp;
		ARAG_RagdollSettings.s_bSpringRelaxedOnly = m_bRagSpringRelaxedOnly;
		ARAG_RagdollSettings.s_bExactLimits = m_bRagExactLimits;
		ARAG_RagdollSettings.s_bFlipFlexLimits = m_bRagFlipFlex;
		ARAG_RagdollSettings.s_bGripMaterials = m_bRagGripMaterials;
		ARAG_RagdollSettings.s_bDebugDraw = m_bDebugDraw;
		ARAG_RagdollSettings.s_bLabels = m_bLabels;
		ARAG_RagdollSettings.s_Behavior = m_RagBehavior;
		ARAG_RagdollSettings.s_bMuscles = m_bRagMuscles;
		ARAG_RagdollSettings.s_fMuscleStrength = m_fRagMuscleStrength;
		ARAG_RagdollSettings.s_fMuscleTone = m_fRagPostureTone;
		ARAG_RagdollSettings.s_fMuscleActive = m_fRagMuscleActive;
		ARAG_RagdollSettings.s_fMuscleDamping = m_fRagMusclePassiveDamping;
		ARAG_RagdollSettings.s_fMuscleHold = m_fRagMuscleHold;
		ARAG_RagdollSettings.s_fBodySpinDamping = m_fRagBodySpinDamping;
		ARAG_RagdollSettings.s_fTransitionScale = m_fRagTransitionScale;
		ARAG_RagdollSettings.s_Posture = m_RagPosture;
		// the lab / NET TEST choose the solver and the fade per soldier: only while the director RUNS them
		// ("Spawn test soldiers" on). Settings only (any world): our solver and the fade for every take-over
		bool labRuns = m_bSpawnTest && m_bRagReplace && (m_iRagReplaceMode == 6 || m_iRagReplaceMode == 7 || m_iRagReplaceMode == 10 || m_iRagReplaceMode == 11 || m_iRagReplaceMode == 12);
		ARAG_RagdollSettings.s_bFeatherstone = m_bFeatherstone && !(m_bSpawnTest && m_bRagReplace && m_iRagReplaceMode == 6);
		ARAG_RagdollSettings.s_bFsBalance = m_bFsBalance;
		ARAG_RagdollSettings.s_sFsPolicy = m_sFsBalanceNet;
		ARAG_RagdollSettings.s_vFsGoal = m_vFsGoal;
		ARAG_RagdollSettings.s_bFsGoalFromMotion = m_bFsGoalFromMotion;
		ARAG_RagdollSettings.s_bFate = m_bFate && !labRuns;
		ARAG_RagdollSettings.s_iLog = m_iLog;
		ARAG_RagdollSettings.s_bTestCam = m_bTestCam;
		ARAG_RagdollSettings.s_bHandBackDown = m_bHandBackDown;
		ARAG_RagdollSettings.s_bHitCollidersFollow = m_bHitCollidersFollow;
		ARAG_RagdollSettings.s_fContactMargin = m_fContactMargin;
		ARAG_RagdollSettings.s_fFriction = m_fFriction;
		ARAG_RagdollSettings.s_bDrawOurColliders = m_bDrawOurColliders;
		ARAG_RagdollSettings.s_bAnimateColliders = m_bAnimateColliders;
		ARAG_HitDebug.s_bDraw = m_bDrawHitZones;
		ARAG_RagdollManager.s_bDraw = m_bDrawManagerBoxes;
		ARAG_RagdollManager.s_bVehicleCheck = m_bManagerVehicles;
		ARAG_NetBudget.s_iMaxOurs = m_iManagerMaxOurs;
		ARAG_RagdollSettings.s_fHandEffGain = m_fHandEffGain;
		ARAG_FsAmpPolicy.ClearCache();
	}

	protected void UpdateStandaloneTests(float timeSlice)
	{
		// replace test: the soldier stands for 2 s, then our ragdoll takes over (he stays as the skin).
		// Wounded: at once, standing. Killed: the game kills him; the ragdoll waits for the game's ragdoll and
		// weapon drop, switches the game's ragdoll off and takes over.
		if (m_bRagReplace && m_RagSource && m_fRagTimer >= 0)
		{
			m_fRagTimer += timeSlice;
			if (m_fRagTimer < 2.0)
				return;
			m_fRagTimer = -1;
			if (m_iRagReplaceMode == 1)
			{
				// killed the vanilla way; the life-state hook (ARAG_CharacterHook) hands him to our ragdoll
				SCR_DamageManagerComponent dm = SCR_DamageManagerComponent.GetDamageManager(m_RagSource);
				if (dm)
					dm.Kill(Instigator.CreateInstigator(null));
				if (!m_bRagReplaceVanilla || !dm)
					ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, true);
				ARAG_Log.V("[ActiveRagdoll] test soldier killed", LogLevel.WARNING);
			}
			else if (m_iRagReplaceMode == 5)
			{
				// SET-LENGTH TEST: no pose, no springs - every muscle servos to its rest length (the neutral posture)
				ARAG_RagdollSettings.s_Behavior = null;
				ApplyStanceSprings(0);
				float keepHold = ARAG_RagdollSettings.s_fMuscleHold;
				bool keepNoTwist = ARAG_RagdollSettings.s_bMuscleNoTwist;
				if (!m_bNbpHold)
					ARAG_RagdollSettings.s_fMuscleHold = 0;
				ARAG_RagdollSettings.s_bMuscleNoTwist = !m_bNbpTwist;
				m_NbpRag = ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, false);
				ARAG_RagdollSettings.s_fMuscleHold = keepHold;
				ARAG_RagdollSettings.s_bMuscleNoTwist = keepNoTwist;
				if (m_NbpRag)
					m_NbpRag.m_fPostureServo = m_fNbpServo;
				m_fNbpT = 0;
				m_fNbpLog = 0;
				m_fNbpFirstSettled = -1;
				ARAG_Log.V(string.Format("[ActiveRagdoll][nbp] SET-LENGTH TEST started (gravity x%1%2): every muscle servos to its neutral-posture length; he should settle into NBP and stay | servo %3, holding term %4, muscle twist %5", m_fGravityScale, NbpGravityNote(), m_fNbpServo, m_bNbpHold, m_bNbpTwist), LogLevel.WARNING);
			}
			else if (m_bFeatherstone && (m_iRagReplaceMode == 0 || m_iRagReplaceMode == 2))
			{
				// OUR SOLVER: taken over upright; balancing with the trained net if ticked, else limp
				ARAG_RagdollEntity frag = ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, false, true);
				if (frag)
				{
					frag.m_bFsBalance = m_bFsBalance;
					frag.m_sFsPolicy = m_sFsBalanceNet;
				}
				ARAG_Log.V(string.Format("[ActiveRagdoll] test soldier taken over on our solver: balance %1 (%2)", m_bFsBalance, m_sFsBalanceNet), LogLevel.WARNING);
			}
			else if (m_iRagReplaceMode == 2)
			{
				// STANDING: taken over upright, every joint driven to the standing pose (balance training base)
				ARAG_RagdollSettings.s_Behavior = new ARAG_PoseStanding();
				ApplyStanceSprings(m_fStanceSprings);
				ARAG_RagdollEntity srag = ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, false);
				if (srag)
					srag.StartSpringRamp(ARAG_BalanceWorker.SPRING_RAMP);
				string how = "no balance policy";
				if (srag && m_bRagBalance)
				{
					m_PlayPolicy = new ARAG_BalancePolicy();
					if (m_bTrainNet)
					{
						m_PlayPolicy.m_sPath = ARAG_BalanceNet.Path();
						if (m_PlayPolicy.Load(ARAG_BalanceNet.ParamTotal(), 1))
						{
							srag.m_Controller = new ARAG_BalanceNet(m_PlayPolicy);
							how = string.Format("balancing with the trained NET (generation %1)", m_PlayPolicy.m_iGeneration);
						}
						else
							how = "no trained net saved yet";
					}
					else if (m_bTrainReflex)
					{
						m_PlayPolicy.m_sPath = ARAG_BalanceReflex.PATH;
						if (m_PlayPolicy.Load(ARAG_BalanceReflex.PARAMS, 1))
						{
							srag.m_Controller = new ARAG_BalanceReflex(m_PlayPolicy);
							how = string.Format("balancing with the trained REFLEX (generation %1)", m_PlayPolicy.m_iGeneration);
						}
						else
							how = "no trained reflex saved yet";
					}
					else if (m_PlayPolicy.Load(ARAG_BalanceIO.ObsCount(), ARAG_BalanceIO.ActionCount()))
					{
						srag.m_Controller = new ARAG_BalanceController(m_PlayPolicy);
						how = string.Format("balancing with the trained policy (generation %1)", m_PlayPolicy.m_iGeneration);
					}
					else
						how = "no trained policy saved yet";
				}
				ARAG_Log.V("[ActiveRagdoll] test soldier taken over standing: " + how, LogLevel.WARNING);
			}
			else
				ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, false);
			m_RagSource = null;
			return;
		}

		// own ragdoll: built once the reference soldier has initialised its skeleton
		if (m_bOwnRagdoll && m_RagSource && m_fRagTimer >= 0)
		{
			m_fRagTimer += timeSlice;
			if (m_fRagTimer >= 1.0)
			{
				m_fRagTimer = -1;
				// variants side by side: A bodies only, B + joints, C + motors (blockers dropped: free 6DOF joints exploded)
				array<string> tags = {"A", "B", "C"};
				array<int> stages = {0, 1, 2};
				array<bool> blockers = {false, false, false};
				vector srcMat[4];
				m_RagSource.GetWorldTransform(srcMat);
				for (int v = 0; v < tags.Count(); v++)
				{
					EntitySpawnParams params = new EntitySpawnParams();
					params.TransformMode = ETransformMode.WORLD;
					GetWorldTransform(params.Transform);
					ARAG_RagdollEntity rag = ARAG_RagdollEntity.Cast(GetGame().SpawnEntity(ARAG_RagdollEntity, GetWorld(), params));
					if (!rag)
					{
						ARAG_Log.V("[ActiveRagdoll][rag] could not spawn ARAG_RagdollEntity", LogLevel.ERROR);
						continue;
					}
					rag.m_sTag = tags[v];
					rag.m_iStage = stages[v];
					rag.m_bBlockers = blockers[v];
					rag.m_fStrength = m_fRagStrength;
					rag.m_fDampScale = m_fRagDamping;
					rag.m_fJointViscosity = m_fRagJointViscosity;
					rag.m_bCapsuleFeet = m_bRagCapsuleFeet;
					rag.m_bTwinSole = m_bRagTwinSole;
					rag.m_bSimpleBody = m_bRagSimpleBody;
					rag.m_bSprungAnkles = m_bRagSimpleBody && m_bRagSprungAnkles;
					rag.m_fAnkleSpringK = m_fRagAnkleSpringK;
					rag.m_fAnkleSpringD = m_fRagAnkleSpringD;
					rag.m_bFootGlue = m_bRagFootGlue;
					rag.m_bMuscleTorque = m_bRagMuscleTorque;
					rag.m_bMuscleNoTwist = m_bRagMuscleNoTwist;
					rag.m_bExactEngineLimits = m_bRagExactLimits;
					rag.m_Behavior = m_RagBehavior;
					rag.m_fJointSpringK = m_fRagJointSpring;
					rag.m_fJointSpringDamp = m_fRagJointDamp;
					rag.m_bSpringRelaxedOnly = m_bRagSpringRelaxedOnly;
					rag.m_bFlipFlexLimits = m_bRagFlipFlex;
					rag.m_bGripMaterials = m_bRagGripMaterials;
					rag.m_bMuscles = m_bRagMuscles;
					rag.m_fMuscleStrength = m_fRagMuscleStrength;
					rag.m_fMuscleTone = m_fRagPostureTone;
					rag.m_fMuscleActive = m_fRagMuscleActive;
					rag.m_fMuscleDamping = m_fRagMusclePassiveDamping;
					rag.m_fMuscleHold = m_fRagMuscleHold;
					rag.m_fBodySpinDamping = m_fRagBodySpinDamping;
					rag.m_fTransitionScale = m_fRagTransitionScale;
					rag.m_Posture = m_RagPosture;
					rag.m_bDebugDraw = m_bDebugDraw;
					rag.m_bLabels = m_bLabels;
					if (!rag.Build(m_RagSource, srcMat[0] * (m_fRagSideOffset * (v + 1)) + vector.Up * 0.05))
						ARAG_Log.V("[ActiveRagdoll][rag] build failed " + tags[v], LogLevel.ERROR);
					m_aRagdolls.Insert(rag);
				}
			}
		}

		if (m_bBoneSetTest && m_Puppet)
		{
			if (!m_BoneTest)
			{
				m_fBoneTestTimer += timeSlice;
				if (m_fBoneTestTimer >= 1.5)
					m_BoneTest = new ARAG_BoneOverrideTest(m_Puppet);
			}
			else
				m_BoneTest.Update(timeSlice);
		}

		if (!m_PuppetProbe)
			return;
		m_PuppetProbe.Update(timeSlice);
		// a puppet whose ragdoll never appeared -> retry once with the auto-enabled prefab
		if (m_PuppetProbe.IsFailed() && !m_bPuppetRetried && m_sPuppetPrefab != PUPPET_AUTO)
		{
			m_bPuppetRetried = true;
			if (m_Puppet)
				SCR_EntityHelper.DeleteEntityAndChildren(m_Puppet);
			m_PuppetProbe = null;
			m_sPuppetPrefab = PUPPET_AUTO;
			ARAG_Log.V("[ActiveRagdoll][puppet] retrying with " + PUPPET_AUTO, LogLevel.WARNING);
			SpawnPuppet();
		}
	}
}
