//------------------------------------------------------------------------------------------------
//! Active Ragdoll - TEST DIRECTOR (dev addon).
//!
//! Place one in a world. Its Ragdoll settings apply to every take-over in that world (they win over the
//! player's Options setting, ARAG_Mod). With "Spawn test soldiers" on it runs the chosen test mode in front of
//! itself: a single take-over (wounded / killed / standing), NET TEST, PLAYBACK, JITTER LAB (Python jobs),
//! POSETEST, TEST SUITE, FATE DESIGN, JOINT DESIGN or INCAP PROBE.
//------------------------------------------------------------------------------------------------
[EntityEditorProps(category: "ActiveRagdoll", description: "Active Ragdoll test director: ragdoll settings for this world, and the test modes.")]
class ARAG_TestDirectorEntityClass : GenericEntityClass
{
}

//------------------------------------------------------------------------------------------------
class ARAG_TestDirectorEntity : GenericEntity
{
	// Scenario -----------------------------------------------------------------------------------
	[Attribute("{6058AB54781A0C52}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_AMG.et", UIWidgets.ResourcePickerThumbnail, "Character prefab to spawn", "et", category: "Active Ragdoll")]
	protected ResourceName m_sCharacterPrefab;

	[Attribute("1", UIWidgets.CheckBox, "Spawn test soldiers. OFF = settings only (for a normal scene - Game Master, Arland...): the Ragdoll options apply to every soldier shot / killed there, nothing is spawned", category: "Active Ragdoll")]
	protected bool m_bSpawnTest;

	[Attribute("6", UIWidgets.EditBox, "Distance in front of the director to spawn the row (m)", category: "Active Ragdoll")]
	protected float m_fDistance;

	[Attribute("0", UIWidgets.EditBox, "Spawn height above the ground (m) - use with zero-g so they float free", category: "Active Ragdoll")]
	protected float m_fSpawnHeight;

	[Attribute("1.0", UIWidgets.Slider, "World gravity multiplier (0 = zero-g). GLOBAL: affects the whole world.", "0 1 0.05", category: "Active Ragdoll")]
	protected float m_fGravityScale;

	[Attribute("3.0", UIWidgets.EditBox, "Delay after game start before spawning (s)", category: "Active Ragdoll")]
	protected float m_fStartDelay;

	// Ragdoll ------------------------------------------------------------------------------------
	[Attribute("0", UIWidgets.CheckBox, "REPLACE a soldier with our ragdoll: after 2 s he is taken over (skinned from our bodies)", category: "Ragdoll")]
	protected bool m_bRagReplace;

	[Attribute("0", UIWidgets.ComboBox, "Replace: what happens to the soldier at 2 s", category: "Ragdoll", enums: { new ParamEnum("Wounded (taken over standing, keeps rifle)", "0"), new ParamEnum("Killed (the game kills him, ours takes over limp)", "1"), new ParamEnum("Standing (taken over upright)", "2"), new ParamEnum("NET TEST (the net on 7 soldiers - standing and walking starts, recorded to $profile:ARAG_Tests/<Test name>)", "7"), new ParamEnum("PLAYBACK (replays $profile:ARAG_Tests/<Test name> on skinned soldiers, looping)", "8"), new ParamEnum("JITTER LAB (Python drives it: jobs in $profile:ARAG_JitterLab - run jitterlab.py)", "6"), new ParamEnum("POSETEST (our solver: each Featherstone pose on its own soldier, plus the show of all of them)", "9"), new ParamEnum("TEST SUITE (menu: every test, its settings, run one / a suite / all; then: python release_test.py --eval latest)", "10"), new ParamEnum("FATE DESIGN (how soldiers go down: rules, fates, designed poses + reaches; play them out, save to the game)", "11"), new ParamEnum("JOINT DESIGN (joint limits by eye on a floating soldier: pick a joint and a limit, he holds it; save to the skeleton's joint file)", "12"), new ParamEnum("INCAP PROBE (vanilla vs ours through unconscious -> wake-up, every phase logged to $profile:ARAG_Tests/incap_probe.txt)", "13") })]
	protected int m_iRagReplaceMode;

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

	[Attribute("1.0", UIWidgets.Slider, "FRICTION of our ragdoll on the ground and objects (one value for every surface; the nets trained on 0.6 - 1.0)", "0.3 1.2 0.05", category: "Ragdoll")]
	protected float m_fFriction;

	[Attribute("0.05", UIWidgets.Slider, "BODY DAMPING, linear: every link braked against the world, f = -c m v (not physical - a stabiliser; the nets trained with 0.05; 0 = none)", "0 0.5 0.01", category: "Ragdoll")]
	protected float m_fLinDamp;

	[Attribute("0.85", UIWidgets.Slider, "BODY DAMPING, angular: every link's spin braked against the world, tau = -c Ic w (not physical: brakes tumbling; the nets trained with 0.85; 0 = none)", "0 2 0.05", category: "Ragdoll")]
	protected float m_fAngDamp;

	[Attribute("1", UIWidgets.CheckBox, "INCAPACITATED: once ours lies still, hand him back to the game LYING and still unconscious (the game plays its down pose and wake-up). Off = ours until he wakes, handed back standing (the game then replays its fall)", category: "Ragdoll")]
	protected bool m_bHandBackDown;

	[Attribute("1", UIWidgets.CheckBox, "HIT COLLIDERS FOLLOW HIM while ours: his physics stays in the collision world (not simulated, fire-geometry layers only) so it moves and tilts with him. Off = out of the world: colliders stay upright where he was taken over", category: "Ragdoll")]
	protected bool m_bHitCollidersFollow;

	[Attribute("0", UIWidgets.Slider, "CONTACT MARGIN (m): our ragdoll's floor and object surfaces this much further out (his mesh is bigger than our contact spheres). 0 = as trained", "0 0.15 0.005", category: "Ragdoll")]
	protected float m_fContactMargin;

	[Attribute("2", UIWidgets.Slider, "SOLVES PER STEP: 1 = the old lagged friction law, one solve (cheapest). 2-4 = exact friction (never past Coulomb), re-solving up to that many times. A ragdoll that shows a blow-up switches to 'after a blow-up'", "1 4 1", category: "Ragdoll")]
	protected int m_iCoulombPasses;

	[Attribute("4", UIWidgets.Slider, "SOLVES PER STEP after a blow-up (a big momentum / energy correction or a speed clamp), for the rest of that ragdoll's life", "1 4 1", category: "Ragdoll")]
	protected int m_iCoulombPassesBlown;

	[Attribute("4", UIWidgets.Slider, "MAX SOLVER STEPS PER FRAME (60 Hz): 4 keeps real time down to 15 fps; a slower frame drops the rest (slow motion) instead of owing it to the next", "1 8 1", category: "Ragdoll")]
	protected int m_iMaxStepsPerFrame;

	[Attribute("1", UIWidgets.CheckBox, "PROXIES ON THEIR OWN LAYER: our collision proxies hit the world but not each other (off: the Ragdoll layer - 1,000-7,500 wasted engine contacts a second per ragdoll)", category: "Ragdoll")]
	protected bool m_bProxyOwnLayer;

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

	// Debug --------------------------------------------------------------------------------------
	[Attribute("0", UIWidgets.CheckBox, "Debug draw: our solver's contact spheres (red = touching), bones and joints; the lab rigs too", category: "Debug")]
	protected bool m_bDebugDraw;

	[Attribute("60", UIWidgets.EditBox, "Physics update rate in Hz (0 = engine default). GLOBAL. The game runs 60; our solver steps at 60 Hz on its own clock either way", category: "Active Ragdoll")]
	protected int m_iPhysicsRate;

	// State --------------------------------------------------------------------------------------
	protected ref ARAG_NetTest m_NetTest;
	protected ref ARAG_NetPlayback m_Playback;
	protected ref ARAG_PoseTest m_PoseTest;
	protected ref ARAG_ReleaseRun m_ReleaseRun;
	protected ref ARAG_TestMenu m_TestMenu;
	protected ref ARAG_FateDesign m_FateDesign;
	protected ref ARAG_IncapProbe m_IncapProbe;
	protected ref ARAG_JitterLab m_Lab;

	protected IEntity m_RagSource;
	protected float m_fRagTimer = -1;
	protected bool m_bSpawned;
	protected float m_fClock;
	protected bool m_bAuthority;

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
		UpdateReplaceTest(timeSlice);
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
			ARAG_Log.L(string.Format("[ActiveRagdoll] director: SETTINGS ONLY - every soldier shot / killed here goes to our ragdoll (balance %1, fade %2, net %3)", ARAG_RagdollSettings.s_bFsBalance, ARAG_RagdollSettings.s_bFate, ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.s_sFsPolicy)), LogLevel.WARNING);
			return;
		}
		if (!m_bRagReplace)
			return;
		string pname = m_sTestName;
		if (pname.Trim().Length() == 0)
			pname = "latest";	// PLAYBACK: enf_test.py keeps $profile:ARAG_Tests/latest = the last test run
		switch (m_iRagReplaceMode)
		{
			case 6:
				m_Lab = new ARAG_JitterLab(this);
				return;
			case 7:
				m_NetTest = new ARAG_NetTest();
				m_NetTest.Start(this, m_sFsBalanceNet, m_sTestName, m_fTestDuration, "");
				return;
			case 8:
				m_Playback = new ARAG_NetPlayback();
				m_Playback.Start(this, pname, m_fPlaySpeed);
				return;
			case 9:
				m_PoseTest = new ARAG_PoseTest();
				m_PoseTest.Start(this);
				return;
			case 10:
				// the test MENU: pick a test (its settings page), a suite, or everything
				m_TestMenu = new ARAG_TestMenu();
				m_TestMenu.Start(this);
				return;
			case 11:
				// FATE DESIGN: the fate table and the pose library, edited and played out here
				m_FateDesign = new ARAG_FateDesign();
				m_FateDesign.Start(this);
				return;
			case 12:
				// JOINT DESIGN: the anatomical joint limits, by eye (it is a FATE DESIGN screen: the same keys and rows)
				m_FateDesign = new ARAG_JointDesign();
				m_FateDesign.Start(this);
				return;
			case 13:
				// INCAP PROBE: the game's incapacitation sequence next to ours, logged phase by phase
				m_IncapProbe = new ARAG_IncapProbe();
				m_IncapProbe.Start(this);
				return;
		}
		// 0 / 1 / 2: one soldier, taken over after 2 s
		m_RagSource = SpawnAtFront(m_sCharacterPrefab, 0);
		m_fRagTimer = 0;
	}

	//------------------------------------------------------------------------------------------------
	//! the soldier stands for 2 s, then ours takes over (he stays as the skin). Wounded / standing: at once,
	//! upright. Killed: the game kills him and the life-state hook (ARAG_CharacterHook) hands him to ours.
	protected void UpdateReplaceTest(float timeSlice)
	{
		if (!m_RagSource || m_fRagTimer < 0)
			return;
		m_fRagTimer += timeSlice;
		if (m_fRagTimer < 2.0)
			return;
		m_fRagTimer = -1;
		if (m_iRagReplaceMode == 1)
		{
			SCR_DamageManagerComponent dm = SCR_DamageManagerComponent.GetDamageManager(m_RagSource);
			if (dm)
				dm.Kill(Instigator.CreateInstigator(null));
			else
				ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, true);
			ARAG_Log.V("[ActiveRagdoll] test soldier killed", LogLevel.WARNING);
		}
		else
		{
			ARAG_RagdollEntity rag = ARAG_RagdollEntity.ReplaceCharacter(m_RagSource, false, false, true);
			if (rag)
			{
				rag.m_bFsBalance = m_bFsBalance;
				rag.m_sFsPolicy = m_sFsBalanceNet;
			}
			ARAG_Log.V(string.Format("[ActiveRagdoll] test soldier taken over: balance %1 (%2)", m_bFsBalance, m_sFsBalanceNet), LogLevel.WARNING);
		}
		m_RagSource = null;
	}

	//------------------------------------------------------------------------------------------------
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
	//! this director's attributes into the global settings every take-over uses
	protected void PushRagdollSettings()
	{
		ARAG_Mod.s_Director = this;	// our attributes win over the player's Options settings
		ARAG_RagdollSettings.s_bReplaceVanilla = true;
		ARAG_RagdollSettings.s_bDebugDraw = m_bDebugDraw;
		// the lab / NET TEST choose the fade per soldier: only while the director RUNS them ("Spawn test soldiers"
		// on). Settings only (any world): the fade for every take-over
		bool labRuns = m_bSpawnTest && m_bRagReplace && (m_iRagReplaceMode == 6 || m_iRagReplaceMode == 7 || m_iRagReplaceMode == 10 || m_iRagReplaceMode == 11 || m_iRagReplaceMode == 12);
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
		ARAG_RagdollSettings.s_iCoulombPasses = m_iCoulombPasses;
		ARAG_RagdollSettings.s_iCoulombPassesBlown = m_iCoulombPassesBlown;
		ARAG_RagdollSettings.s_iMaxStepsPerFrame = m_iMaxStepsPerFrame;
		ARAG_RagdollSettings.s_bProxyOwnLayer = m_bProxyOwnLayer;
		ARAG_RagdollSettings.s_fFriction = m_fFriction;
		ARAG_RagdollSettings.s_fLinDamp = m_fLinDamp;
		ARAG_RagdollSettings.s_fAngDamp = m_fAngDamp;
		ARAG_RagdollSettings.s_bDrawOurColliders = m_bDrawOurColliders;
		ARAG_RagdollSettings.s_bAnimateColliders = m_bAnimateColliders;
		ARAG_HitDebug.s_bDraw = m_bDrawHitZones;
		ARAG_RagdollManager.s_bDraw = m_bDrawManagerBoxes;
		ARAG_RagdollManager.s_bVehicleCheck = m_bManagerVehicles;
		ARAG_NetBudget.s_iMaxOurs = m_iManagerMaxOurs;
		ARAG_FsAmpPolicy.ClearCache();
	}
}
