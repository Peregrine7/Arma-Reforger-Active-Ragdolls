//------------------------------------------------------------------------------------------------
//! POSETEST (director mode): our Featherstone poses demonstrated. A row of soldiers in front of the director,
//! 2.5 m apart, left to right: STANDING, ATTENTION, FETAL, HANDS TO FACE, PROTECTIVE CURL, BRACE, KICK,
//! LEGPUMP, RELAXED - each holding its pose - then the SHOW (every pose in turn, looping) and RAGSHOW_RAND
//! (a random pose, then one more). Each is taken over by
//! our solver 1 s after spawning (no net). Every 20 s they are all respawned. With Debug draw on, each
//! soldier's pose name floats above it.
//------------------------------------------------------------------------------------------------
class ARAG_PoseTestSlot
{
	string m_sPose;
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	ref ARAG_FsPoseDriver m_Driver;
}

class ARAG_PoseTest
{
	static const float GAP = 2.5;
	static const float TAKE_AT = 1.0;
	static const float ROUND = 20.0;
	protected ARAG_TestDirectorEntity m_Dir;
	protected ref array<ref ARAG_PoseTestSlot> m_aSlots = {};
	protected float m_fT;
	protected int m_iRound;
	protected static ref array<string> s_aNames = {"STANDING", "ATTENTION", "FETAL", "HANDS TO FACE", "PROTECTIVE CURL", "BRACE", "KICK", "LEGPUMP", "RELAXED", "SHOW", "RAGSHOW_RAND"};

	void Start(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		Spawn();
	}

	protected void Clear()
	{
		foreach (ARAG_PoseTestSlot s : m_aSlots)
		{
			if (s.m_Rag)
				SCR_EntityHelper.DeleteEntityAndChildren(s.m_Rag);
			if (s.m_Soldier)
				SCR_EntityHelper.DeleteEntityAndChildren(s.m_Soldier);
		}
		m_aSlots.Clear();
	}

	protected void Spawn()
	{
		Clear();
		m_iRound++;
		m_fT = 0;
		int n = s_aNames.Count();
		string order = "";
		for (int i = 0; i < n; i++)
		{
			ARAG_PoseTestSlot s = new ARAG_PoseTestSlot();
			s.m_sPose = s_aNames[i];
			s.m_Soldier = m_Dir.TestSpawn((i - (n - 1) * 0.5) * GAP);
			m_aSlots.Insert(s);
			order += " | " + s.m_sPose;
		}
		Print(string.Format("[ActiveRagdoll] POSETEST round %1, left to right:%2", m_iRound, order), LogLevel.WARNING);
	}

	void Update(float dt)
	{
		m_fT += dt;
		if (ARAG_RagdollSettings.s_bTestCam)
		{
			if (m_aSlots.Count() > 0 && m_aSlots[0].m_Soldier && m_aSlots[m_aSlots.Count() - 1].m_Soldier)
				ARAG_DirectorCam.FocusOn((m_aSlots[0].m_Soldier.GetOrigin() + m_aSlots[m_aSlots.Count() - 1].m_Soldier.GetOrigin()) * 0.5, 16);
			array<string> lines = {};
			foreach (ARAG_PoseTestSlot hs : m_aSlots)
			{
				string st = "spawning";
				if (hs.m_Rag)
					st = hs.m_Rag.StateLine();
				lines.Insert(hs.m_sPose + ": " + st);
			}
			ARAG_TestHud.Show(string.Format("POSETEST round %1, %2 s", m_iRound, Math.Round(m_fT)), lines);
		}
		if (m_fT > ROUND)
		{
			Spawn();
			return;
		}
		foreach (ARAG_PoseTestSlot s : m_aSlots)
		{
			if (!s.m_Rag && s.m_Soldier && m_fT >= TAKE_AT)
				TakeOver(s);
			if (ARAG_RagdollSettings.s_bDebugDraw && s.m_Soldier)
			{
				string label = s.m_sPose;
				if (s.m_Driver && (s.m_sPose == "SHOW" || s.m_sPose == "RAGSHOW_RAND"))
					label = s.m_sPose + ": " + s.m_Driver.Name();
				vector p = s.m_Soldier.GetOrigin() + Vector(0, 2.1, 0);
				DebugTextWorldSpace.Create(m_Dir.GetWorld(), label, DebugTextFlags.CENTER | DebugTextFlags.ONCE | DebugTextFlags.FACE_CAMERA, p[0], p[1], p[2], 0.2, 0xffffffff, 0x80000000);
			}
		}
	}

	protected void TakeOver(ARAG_PoseTestSlot s)
	{
		s.m_Rag = ARAG_RagdollEntity.ReplaceCharacter(s.m_Soldier, false, false);
		if (!s.m_Rag)
		{
			s.m_Soldier = null;
			return;
		}
		s.m_Rag.m_bQuiet = true;
		s.m_Rag.m_bFsAuto = true;
		s.m_Rag.m_bFsBalance = false;
		s.m_Rag.m_bFate = false;
		s.m_Rag.m_sTag = s.m_sPose;
		if (s.m_sPose == "SHOW")
			s.m_Driver = ARAG_FsPoseDriver.Show();
		else if (s.m_sPose == "RAGSHOW_RAND")
		{
			s.m_Driver = ARAG_FsPoseDriver.ShowRand();
			Print("[ActiveRagdoll] POSETEST RAGSHOW_RAND: " + s.m_Driver.Sequence(), LogLevel.WARNING);
		}
		else
		{
			s.m_Driver = new ARAG_FsPoseDriver();
			s.m_Driver.Add(ARAG_FsPose.ByName(s.m_sPose));
		}
		s.m_Rag.m_FsPose = s.m_Driver;
	}
}
