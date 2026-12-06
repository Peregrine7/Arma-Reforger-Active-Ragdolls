//------------------------------------------------------------------------------------------------
//! FATE DESIGN (director mode): how soldiers go down, and what moves them - edited, played out, saved.
//!   BROWSE     inputs (state, cause, zone, trained) -> the rule that matches, each fate's odds and timeline
//!   RULES      the decision list: inputs -> fates with weights. The FIRST rule that matches wins
//!   FATES      TIMELINES: phases of net / pose / limp, each with its motion, length and end strength
//!   POSES      still poses: a mode per body part (FREE = not controlled, the net keeps it) + REACHES (IK)
//!   ANIMS      keyframe poses eased into each other (looping or once)
//!   SEQUENCES  poses / anims one after another (the last held)
//! Poses, anims and sequences all plug into a fate phase. Play spawns a soldier and plays it out.
//! SAVE: $profile:ARAG_Fates.txt + ARAG_Poses.txt (and the addon's ARAG_Data where it can; else fate_bundle.py)
//! Keys: Up / Down select, Left / Right change (Shift fine), Enter do, Backspace back, Tab next tab.
//------------------------------------------------------------------------------------------------
class ARAG_FatePlay
{
	string m_sState = "incap";
	string m_sCause = "bullet";
	string m_sZone = "chest";
	string m_sTrained = "yes";
	string m_sFate = "";			//!< forced fate ("" = drawn by the rules)
	string m_sPose = "";			//!< a pose / anim / sequence play instead of a fate
	bool m_bOverNet;				//!< the pose blended over the net (else alone, on a limp body)
	float m_fBlendW = 0.5;
	float m_fBlendDur = 3;
	float m_fDur = 8;
	// HOW HE STARTS: the game's own movement into the take-over, and a push added at it
	string m_sGait = "idle";		//!< idle | walk | run | sprint (the game's movement speed 0 / 1 / 2 / 3)
	string m_sDir = "fwd";			//!< his local direction of travel (ARAG_NetTest.MoveDir)
	string m_sStance = "stand";		//!< stand | crouch
	float m_fPushV;					//!< m/s added to his whole body the moment our solver has him
	string m_sPushDir = "back";		//!< ...in this local direction
	vector m_vPos;
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	int m_iState;
	float m_fT;
	bool m_bDone;
	string m_sNote = "";

	ARAG_FatePlay Again()
	{
		ARAG_FatePlay p = new ARAG_FatePlay();
		p.m_sState = m_sState;
		p.m_sCause = m_sCause;
		p.m_sZone = m_sZone;
		p.m_sTrained = m_sTrained;
		p.m_sFate = m_sFate;
		p.m_sPose = m_sPose;
		p.m_bOverNet = m_bOverNet;
		p.m_fBlendW = m_fBlendW;
		p.m_fBlendDur = m_fBlendDur;
		p.m_fDur = m_fDur;
		p.m_vPos = m_vPos;
		p.m_sGait = m_sGait;
		p.m_sDir = m_sDir;
		p.m_sStance = m_sStance;
		p.m_fPushV = m_fPushV;
		p.m_sPushDir = m_sPushDir;
		return p;
	}

	static const float WALK_UP = 2.0;	//!< s of the game's movement before the take-over (as the NET TEST)

	bool Moving()
	{
		return m_sGait != "idle";
	}

	float GaitSpeed()
	{
		if (m_sGait == "walk")
			return 1;
		if (m_sGait == "run")
			return 2;
		if (m_sGait == "sprint")
			return 3;
		return 0;
	}

	string StartText()
	{
		string s = m_sStance;
		if (Moving())
			s += string.Format(", %1 %2", m_sGait, m_sDir);
		else
			s += ", idle";
		if (m_fPushV > 0.001)
			s += string.Format(", pushed %1 m/s %2", Math.Round(m_fPushV * 10) * 0.1, m_sPushDir);
		return s;
	}

	//! every frame before the take-over: his stance, and the game's own movement
	protected void DriveStart()
	{
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(m_Soldier);
		if (!ch || !ch.GetCharacterController())
			return;
		if (m_sStance == "crouch")
		{
			// the crouch the clips were recorded in (ForceStance alone keeps him standing)
			ch.GetCharacterController().ForceStance(ECharacterStance.CROUCH);
			ch.GetCharacterController().SetDynamicStance(0.4);
		}
		if (Moving())
			ARAG_NetTest.DriveWalk(m_Soldier, string.Format("%1:%2", m_sDir, GaitSpeed()));
	}

	//! the push: added to the root's velocity (every link moves with it), in his facing frame
	protected void ApplyPush()
	{
		if (m_fPushV <= 0.001 || !m_Rag || !m_Rag.m_Fs)
			return;
		vector fwd = ARAG_TestCourse.s_vFwd;
		fwd[1] = 0;
		fwd.Normalize();
		vector right = Vector(fwd[2], 0, -fwd[0]);
		vector d = ARAG_NetTest.MoveDir(m_sPushDir);
		vector vw = (right * d[0] + fwd * d[2]) * m_fPushV;
		ARAG_FsLink root = m_Rag.m_Fs.m_aL[0];
		vector R[3];
		ARAG_FsRagdoll.QRot(root.m_Q, R);
		root.m_vQdL = root.m_vQdL + ARAG_FsRagdoll.MtV(R, vw);
	}

	string What()
	{
		if (m_sPose.Length() > 0)
		{
			if (m_bOverNet)
				return string.Format("%1 blended over the standing net (x%2 for %3 s)", m_sPose, m_fBlendW, m_fBlendDur);
			return m_sPose + " alone, on a limp body";
		}
		string f = "fate drawn by the rules";
		if (m_sFate.Length() > 0)
			f = "fate " + m_sFate;
		return string.Format("%1, %2, %3, trained %4  ->  %5  |  start: %6", m_sState, m_sCause, m_sZone, m_sTrained, f, StartText());
	}

	vector Live()
	{
		if (m_Rag && m_Rag.m_Fs && !m_Rag.m_bFsFailed)
			return m_Rag.m_Fs.ComWorld(0);
		if (m_Soldier)
			return m_Soldier.GetOrigin() + Vector(0, 0.9, 0);
		return m_vPos + Vector(0, 0.9, 0);
	}

	string StateLine()
	{
		if (m_iState == 0)
			return "spawning";
		if (m_iState == 1)
		{
			if (Moving())
				return string.Format("%1 %2 (the game) - taking over in a moment", m_sGait, m_sDir);
			return "standing (the game) - taking over in a moment";
		}
		if (!m_Rag)
			return "-";
		return string.Format("%1 s  |  %2", Math.Round(m_fT * 10) * 0.1, m_Rag.StateLine());
	}

	protected void Finish(string note)
	{
		m_sNote = note;
		m_bDone = true;
	}

	//! the cause, as if the game's damage had sent it (it decides the fate and pushes him)
	protected void Hit()
	{
		ARAG_Hit h = new ARAG_Hit();
		h.m_Char = m_Soldier;
		h.m_fTime = ARAG_Hits.Now();
		vector fwd = ARAG_TestCourse.s_vFwd;
		vector right = ARAG_TestCourse.s_vRight;
		float y = 1.2;
		float side = 0;
		h.m_iZone = 0;
		switch (m_sZone)
		{
			case "head": y = 1.65; h.m_iZone = ECharacterHitZoneGroup.HEAD; break;
			case "chest": y = 1.35; h.m_iZone = ECharacterHitZoneGroup.UPPERTORSO; break;
			case "stomach": y = 1.0; h.m_iZone = ECharacterHitZoneGroup.LOWERTORSO; break;
			case "arms": y = 1.3; side = -0.22; h.m_iZone = ECharacterHitZoneGroup.LEFTARM; break;
			case "legs": y = 0.6; side = -0.1; h.m_iZone = ECharacterHitZoneGroup.LEFTLEG; break;
		}
		h.m_vPos = m_Soldier.GetOrigin() + Vector(0, y, 0) + fwd * 0.12 + right * side;
		h.m_iKind = ARAG_Hits.KIND_OTHER;
		float j = 0;
		vector dir = -fwd;
		if (m_sCause == "bullet")
		{
			h.m_iKind = ARAG_Hits.KIND_BULLET;
			j = 8;
		}
		else if (m_sCause == "blast")
		{
			h.m_iKind = ARAG_Hits.KIND_BLAST;
			j = 60;
			dir = Vector(0, 0.5, 0) - fwd;
			dir.Normalize();
		}
		else if (m_sCause == "melee")
		{
			h.m_iKind = ARAG_Hits.KIND_MELEE;
			j = ARAG_Hits.s_fMelee;
		}
		h.m_vJ = dir * j;
		ARAG_Hits.Inject(h);
	}

	void Update(ARAG_TestDirectorEntity dir, float dt)
	{
		if (m_bDone)
			return;
		m_fT += dt;
		if (m_iState == 0)
		{
			m_Soldier = dir.TestSpawnAt(m_vPos, ARAG_TestCourse.s_vFwd);
			if (!m_Soldier)
			{
				Finish("soldier did not spawn");
				return;
			}
			m_iState = 1;
			m_fT = 0;
			return;
		}
		if (m_iState == 1)
		{
			// 0.5 s still, then the game's movement for WALK_UP s (idle: 1 s, as before)
			if (m_fT > 0.5 || m_sStance == "crouch")
				DriveStart();
			float wait = 1.0;
			if (Moving())
				wait = 0.5 + WALK_UP;
			if (m_fT < wait)
				return;
			bool fate = m_sPose.Length() == 0;
			bool dead = fate && m_sState == "killed";
			if (fate)
				Hit();
			m_Rag = ARAG_RagdollEntity.ReplaceCharacter(m_Soldier, false, dead, Moving());
			if (!m_Rag)
			{
				Finish("take-over failed");
				return;
			}
			m_Rag.m_bFsAuto = true;
			m_Rag.m_sTag = "design";
			m_Rag.m_sFsPolicy = ARAG_RagdollSettings.s_sFsPolicy;
			// the net's goal = his own motion at the take-over (as in the game); the FATE decides what becomes of it
			m_Rag.m_bFsGoalFromMotion = true;
			m_Rag.m_vFsGoal = vector.Zero;
			if (fate)
			{
				m_Rag.m_bFate = true;
				m_Rag.m_bFsBalance = m_sTrained == "yes";
				m_Rag.m_sForceFate = m_sFate;
			}
			else
			{
				m_Rag.m_bFate = false;
				m_Rag.m_bFsBalance = m_bOverNet;
			}
			m_iState = 2;
			m_fT = 0;
			return;
		}
		if (!m_Rag)
		{
			Finish("ragdoll gone");
			return;
		}
		if (m_iState == 2)
		{
			if (!m_Rag.m_Fs)
			{
				if (Moving() && m_Soldier)
					DriveStart();	// keeps moving through the few sampled frames
				if (m_fT > 5)
					Finish("our solver never started");
				return;
			}
			ApplyPush();
			m_iState = 3;
			m_fT = 0;
			return;
		}
		if (m_iState == 3 && m_sPose.Length() > 0 && m_fT > 0.6)
		{
			m_iState = 4;
			if (m_bOverNet)
				m_Rag.BlendPose(m_sPose, m_fBlendW, m_fBlendDur);
			else
				m_Rag.m_FsPose = ARAG_PoseLib.MakeDriver(m_sPose);
		}
		if (m_fT >= m_fDur)
			Finish("");
	}

	void Clear()
	{
		if (m_Rag)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Rag);
		if (m_Soldier)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Soldier);
		m_Rag = null;
		m_Soldier = null;
	}
}

class ARAG_FateDesign
{
	static const ref array<string> TABS = {"BROWSE", "RULES", "FATES", "POSES", "ANIMS", "SEQUENCES"};
	static const ref array<string> B_CAUSES = {"bullet", "blast", "melee", "other"};
	static const ref array<string> B_ZONES = {"head", "chest", "stomach", "arms", "legs", "none"};
	static const ref array<string> B_TRAINED = {"yes", "no"};
	static const ref array<string> PART_MODES = {"default", "free", "relaxed", "stiff", "active"};
	static const ref array<string> YES_NO = {"yes", "no"};
	static const ref array<string> GAITS = {"idle", "walk", "run", "sprint"};
	static const ref array<string> DIRS = {"fwd", "fwd-right", "right", "back-right", "back", "back-left", "left", "fwd-left"};
	static const ref array<string> STANCES = {"stand", "crouch"};
	static const ref array<string> GOAL_TEXT = {"inherit (his own velocity)", "zero (stand still)", "fade (his own, eased to 0)"};
	static const string ADDON_DATA = "$ActiveRagdoll:ARAG_Data/";
	// look
	static const int W = 760;			//!< content width, px
	static const int ROW = 20;
	static const int LABEL_W = 270;
	static const int FIELD_W = 300;
	static const float CHAR_W = 7.0;	//!< px per character of the debug font (labels are cut to their box)
	static const int TAG_W = 170;		//!< list rows: the name tag
	static const int LIST_PER_PAGE = 7;	//!< FATES list: fates per page
	static const int C_NONE = 0x00000000;
	static const int C_TITLE = 0xFF16202C;
	static const int C_SECTION = 0xFF243244;
	static const int C_TAB = 0xFF2B3747;
	static const int C_TAB_ON = 0xFF2F7BE0;
	static const int C_LABEL = 0x30FFFFFF;
	static const int C_FIELD = 0xFF33414F;
	static const int C_BTN = 0xFF2C3A4A;
	static const int C_SEL = 0xFF2F7BE0;
	static const int C_MARK = 0xFFF4A62A;
	static const int C_NET = 0xFF3A7BD5;
	static const int C_POSE = 0xFFD9822B;
	static const int C_LIMP = 0xFF5F6B7A;
	static const int C_OK = 0xFF2E9E5B;
	static const int C_WARN = 0xFFC2453A;
	static const ref array<int> C_ODDS = {0xFF3A7BD5, 0xFFD9822B, 0xFF2E9E5B, 0xFF9B59B6, 0xFFC2453A, 0xFF16A0A0};

	protected ARAG_TestDirectorEntity m_Dir;
	protected ref ARAG_FatePlay m_Play;
	protected int m_iTab;
	protected int m_iPage = -1;		//!< -1 = the tab's list, else the entry's index
	protected int m_iListPage;		//!< FATES list: which page of LIST_PER_PAGE
	protected string m_sMsg = "";
	protected bool m_bMsgBad;
	protected bool m_bDirty;
	// browse inputs (Play uses them)
	protected string m_sState = "incap";
	protected string m_sCause = "bullet";
	protected string m_sZone = "chest";
	protected string m_sTrained = "yes";
	protected float m_fPlayW = 0.5;
	protected float m_fPlayDur = 8;
	// how the played soldier starts (Play uses them)
	protected string m_sGait = "idle";
	protected string m_sDir = "fwd";
	protected string m_sStance = "stand";
	protected float m_fPushV = 0;
	protected string m_sPushDir = "back";
	// pages
	protected string m_sPart = "upperArmL";
	protected int m_iPhase;
	// keys
	protected int m_iSel;
	protected int m_iItems;
	protected int m_iItem;
	protected int m_iUid;
	protected bool m_bEnter;
	protected int m_iAdj;
	protected float m_fRepeat;
	// typing a name
	protected bool m_bTyping;
	protected string m_sTyped = "";
	protected string m_sTypeKind = "";		//!< fate | pose | anim | seq
	protected string m_sTypeOld = "";
	static const ref array<KeyCode> LETTER_KEYS = {KeyCode.KC_A, KeyCode.KC_B, KeyCode.KC_C, KeyCode.KC_D, KeyCode.KC_E, KeyCode.KC_F, KeyCode.KC_G, KeyCode.KC_H, KeyCode.KC_I, KeyCode.KC_J, KeyCode.KC_K, KeyCode.KC_L, KeyCode.KC_M, KeyCode.KC_N, KeyCode.KC_O, KeyCode.KC_P, KeyCode.KC_Q, KeyCode.KC_R, KeyCode.KC_S, KeyCode.KC_T, KeyCode.KC_U, KeyCode.KC_V, KeyCode.KC_W, KeyCode.KC_X, KeyCode.KC_Y, KeyCode.KC_Z, KeyCode.KC_0, KeyCode.KC_1, KeyCode.KC_2, KeyCode.KC_3, KeyCode.KC_4, KeyCode.KC_5, KeyCode.KC_6, KeyCode.KC_7, KeyCode.KC_8, KeyCode.KC_9, KeyCode.KC_SPACE, KeyCode.KC_MINUS};
	static const string LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _";

	void Start(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		if (!ARAG_SlopePatch.Exists())
			ARAG_SlopePatchBuild.Build(dir);
		ARAG_TestCourse.Build(dir);
		ARAG_FateTable.Get();
		ARAG_PoseLib.Get();
	}

	protected vector Spot()
	{
		return ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vFwd * 6;
	}

	// -- drawing ---------------------------------------------------------------------------------------
	//! a coloured box with a label (each one its own id, so equal labels don't clash)
	//! (Panel draws the frame only: the label is laid over it as text, then an invisible panel of the same size
	//! comes last, so a SameLine after it starts past the box, not past the text)
	protected void Box(string label, int w, int h, int color)
	{
		DbgUI.PushID(m_iUid);
		m_iUid++;
		DbgUI.Panel("p", w, h, color);
		if (label.Length() > 0)
		{
			DbgUI.SameSpot();
			DbgUI.Text(Fit(label, w));
			DbgUI.SameSpot();
			DbgUI.Panel("q", w, h, C_NONE);
		}
		DbgUI.PopID();
	}

	//! the label cut to what fits in w px ("..": cut)
	protected static string Fit(string label, int w)
	{
		int n = (w - 4) / CHAR_W;
		if (n < 3)
			n = 3;
		if (label.Length() <= n)
			return label;
		return label.Substring(0, n - 2) + "..";
	}

	protected void Section(string title)
	{
		DbgUI.Spacer(6);
		Box("  " + title, W, ROW, C_SECTION);
	}

	protected void Note(string txt)
	{
		DbgUI.Text("   " + txt);
	}

	protected int DriverColor(string drv)
	{
		if (drv == "net")
			return C_NET;
		if (drv == "pose")
			return C_POSE;
		return C_LIMP;
	}

	//! a fate's TIMELINE as blocks: width by length, colour by driver; under each, where its strength ends
	protected void Timeline(ARAG_FateDef d, int hilite = -1)
	{
		if (d.m_aPhases.IsEmpty())
		{
			Box("  limp at once", 160, ROW, C_LIMP);
			return;
		}
		float total = Math.Max(d.Length(), 0.01);
		int avail = W - 4 * d.m_aPhases.Count();
		array<int> ws = {};
		foreach (ARAG_FatePhaseDef p : d.m_aPhases)
		{
			int wv = Math.Max(90, avail * p.DurMean() / total);
			ws.Insert(wv);
		}
		int sum = 0;
		foreach (int w0 : ws)
			sum += w0;
		float k = 1;
		if (sum > avail)
			k = avail * 1.0 / sum;
		foreach (int i, ARAG_FatePhaseDef ph : d.m_aPhases)
		{
			if (i > 0)
				DbgUI.SameLine();
			string lbl = string.Format(" %1 %2", i + 1, ph.m_sDriver);
			if (ph.m_sDriver == "pose")
				lbl += " " + ph.m_sMotion;
			int c = DriverColor(ph.m_sDriver);
			if (i == hilite)
				c = C_MARK;
			int bw = ws[i] * k;
			Box(lbl, bw, ROW + 4, c);
		}
		foreach (int j, ARAG_FatePhaseDef pq : d.m_aPhases)
		{
			if (j > 0)
				DbgUI.SameLine();
			string sub = " " + pq.Dura();
			if (pq.m_sDriver != "limp")
				sub += " >" + (Math.Round(pq.m_fStrength * 100) * 0.01).ToString();
			if (pq.m_sDriver == "net" && pq.m_sBlend.Length() > 0)
				sub += " +" + pq.m_sBlend;
			int bw2 = ws[j] * k;
			Box(sub, bw2, ROW - 4, C_FIELD);
		}
	}

	//! a rule's odds as one bar
	protected void OddsBar(ARAG_FateRule r)
	{
		if (r.m_aFates.IsEmpty())
		{
			Box("  (no fates - he goes limp)", W, ROW, C_WARN);
			return;
		}
		int avail = W - 4 * r.m_aFates.Count();
		float tot = Math.Max(r.Total(), 1e-6);
		for (int i = 0; i < r.m_aFates.Count(); i++)
		{
			if (i > 0)
				DbgUI.SameLine();
			int w = Math.Max(70, avail * r.m_aWeights[i] / tot);
			Box(string.Format(" %1  %2", r.m_aFates[i], r.Pct(i)) + "%", w, ROW, C_ODDS[i % C_ODDS.Count()]);
		}
	}

	// -- keys and items ----------------------------------------------------------------------------------
	protected static bool Pressed(KeyCode k)
	{
		if (Debug.KeyState(k) == 0)
			return false;
		Debug.ClearKey(k);
		return true;
	}

	protected void ReadKeys(float dt)
	{
		m_bEnter = false;
		m_iAdj = 0;
		if (m_bTyping)
		{
			ReadTyping();
			return;
		}
		if (Pressed(KeyCode.KC_UP))
			m_iSel--;
		if (Pressed(KeyCode.KC_DOWN))
			m_iSel++;
		if (Pressed(KeyCode.KC_PRIOR))
			m_iSel -= 8;
		if (Pressed(KeyCode.KC_NEXT))
			m_iSel += 8;
		m_iSel = Math.ClampInt(m_iSel, 0, Math.Max(m_iItems - 1, 0));
		m_bEnter = Pressed(KeyCode.KC_RETURN) || Pressed(KeyCode.KC_NUMPADENTER);
		if (Pressed(KeyCode.KC_BACK) && !m_Play)
			Open(-1);
		int dir = 0;
		if (Debug.KeyState(KeyCode.KC_LEFT))
			dir = -1;
		else if (Debug.KeyState(KeyCode.KC_RIGHT))
			dir = 1;
		if (dir == 0)
			m_fRepeat = 0;
		else
		{
			if (m_fRepeat <= 0 || m_fRepeat > 0.35)
				m_iAdj = dir;
			m_fRepeat += dt;
			if (m_fRepeat > 0.35)
				m_fRepeat = 0.3;
		}
		if (Pressed(KeyCode.KC_TAB) && !m_Play)
		{
			m_iTab = (m_iTab + 1) % TABS.Count();
			Open(-1);
		}
	}

	protected void ReadTyping()
	{
		for (int i = 0; i < LETTER_KEYS.Count(); i++)
		{
			if (Pressed(LETTER_KEYS[i]) && m_sTyped.Length() < 24)
				m_sTyped += LETTERS.Substring(i, 1);
		}
		if (Pressed(KeyCode.KC_BACK) && m_sTyped.Length() > 0)
			m_sTyped = m_sTyped.Substring(0, m_sTyped.Length() - 1);
		if (Pressed(KeyCode.KC_ESCAPE))
			StopTyping(false);
		else if (Pressed(KeyCode.KC_RETURN) || Pressed(KeyCode.KC_NUMPADENTER))
			StopTyping(true);
	}

	protected void StartTyping(string kind, string old)
	{
		m_bTyping = true;
		m_sTypeKind = kind;
		m_sTypeOld = old;
		m_sTyped = old;
		m_sTyped.ToUpper();
		ARAG_DirectorCam.s_bKeysOff = true;
	}

	//! a new name: unique in its list, and everything that refers to the old one follows
	protected void StopTyping(bool apply)
	{
		m_bTyping = false;
		ARAG_DirectorCam.s_bKeysOff = false;
		string nm = m_sTyped.Trim();
		if (!apply || nm.Length() == 0 || nm == m_sTypeOld)
			return;
		ARAG_FateTable tab = ARAG_FateTable.Get();
		ARAG_PoseLib lib = ARAG_PoseLib.Get();
		if (m_sTypeKind == "fate")
		{
			nm.ToLower();
			if (nm == m_sTypeOld)
				return;
			if (tab.Find(nm))
			{
				Msg("a fate called " + nm + " already exists", true);
				return;
			}
			tab.Find(m_sTypeOld).m_sName = nm;
			tab.RenameFate(m_sTypeOld, nm);
		}
		else
		{
			if (lib.Find(nm) || lib.FindAnim(nm) || lib.FindSeq(nm))
			{
				Msg("a pose / anim / sequence called " + nm + " already exists", true);
				return;
			}
			if (m_sTypeKind == "pose")
				lib.Find(m_sTypeOld).m_sName = nm;
			else if (m_sTypeKind == "anim")
				lib.FindAnim(m_sTypeOld).m_sName = nm;
			else
				lib.FindSeq(m_sTypeOld).m_sName = nm;
			lib.RenamePose(m_sTypeOld, nm);
		}
		m_bDirty = true;
		Msg("renamed " + m_sTypeOld + " to " + nm + " (and everything that uses it)", false);
	}

	protected void Msg(string txt, bool bad)
	{
		m_sMsg = txt;
		m_bMsgBad = bad;
	}

	protected void Open(int page)
	{
		m_iPage = page;
		m_iSel = 0;
		m_iPhase = 0;
	}

	protected bool Sel()
	{
		return m_iItem == m_iSel;
	}

	protected void Marker(bool sel)
	{
		int c = C_NONE;
		if (sel)
			c = C_MARK;
		Box("", 5, ROW, c);
		DbgUI.SameLine();
	}

	//! a button row: Enter does it
	protected bool Item(string label, int width = 360)
	{
		bool sel = Sel();
		m_iItem++;
		Marker(sel);
		int c = C_BTN;
		if (sel)
			c = C_SEL;
		Box("  " + label, width, ROW, c);
		return sel && m_bEnter;
	}

	//! a list row: a coloured tag, then the text
	protected bool Entry(string tag, int tagColor, string label)
	{
		bool sel = Sel();
		m_iItem++;
		Marker(sel);
		Box(" " + tag, TAG_W, ROW, tagColor);
		DbgUI.SameLine();
		int c = C_BTN;
		if (sel)
			c = C_SEL;
		Box("  " + label, W - TAG_W - 10, ROW, c);
		return sel && m_bEnter;
	}

	protected void FieldRow(bool sel, string label, string value)
	{
		Marker(sel);
		Box("  " + label, LABEL_W, ROW, C_LABEL);
		DbgUI.SameLine();
		int c = C_FIELD;
		if (sel)
			c = C_SEL;
		Box("   <   " + value + "   >", FIELD_W, ROW, c);
	}

	//! a choice: Left / Right cycles it
	protected string Pick(string label, array<string> opts, string cur)
	{
		bool sel = Sel();
		m_iItem++;
		if (opts.IsEmpty())
			return cur;
		int i = opts.Find(cur);
		if (i < 0)
			i = 0;
		if (sel && m_iAdj != 0)
		{
			i = (i + m_iAdj + opts.Count()) % opts.Count();
			m_bDirty = true;
		}
		FieldRow(sel, label, opts[i]);
		return opts[i];
	}

	//! a number: Left / Right steps it (Shift: a tenth of the step)
	protected float Num(string label, float v, float lo, float hi, float step, string unit = "")
	{
		bool sel = Sel();
		m_iItem++;
		if (sel && m_iAdj != 0)
		{
			float st = step;
			if (Debug.KeyState(KeyCode.KC_LSHIFT))
				st = step * 0.1;
			v = Math.Clamp(v + m_iAdj * st, lo, hi);
			m_bDirty = true;
		}
		FieldRow(sel, label, (Math.Round(v * 1000) * 0.001).ToString() + unit);
		return v;
	}

	//! the name row: Enter to type a new one
	protected void NameRow(string kind, string name)
	{
		bool sel = Sel();
		m_iItem++;
		Marker(sel);
		Box("  name", LABEL_W, ROW, C_LABEL);
		DbgUI.SameLine();
		int c = C_FIELD;
		if (sel)
			c = C_SEL;
		if (m_bTyping && m_sTypeKind == kind && m_sTypeOld == name)
			Box("   " + m_sTyped + "_     (type; Enter keeps, Esc cancels)", FIELD_W + 160, ROW, C_MARK);
		else
		{
			string hint = "";
			if (sel)
				hint = "     Enter: rename";
			Box("   " + name + hint, FIELD_W, ROW, c);
		}
		if (sel && m_bEnter && !m_bTyping)
			StartTyping(kind, name);
	}

	// -- the screen ------------------------------------------------------------------------------------
	void Update(float dt)
	{
		ReadKeys(dt);
		if (m_Play)
		{
			m_Play.Update(m_Dir, dt);
			if (ARAG_RagdollSettings.s_bTestCam)
				ARAG_DirectorCam.FocusOn(m_Play.Live(), 5);
		}
		else if (ARAG_RagdollSettings.s_bTestCam)
			ARAG_DirectorCam.FocusOn(Spot() + Vector(0, 0.9, 0), 6);
		m_iItem = 0;
		m_iUid = 0;
		DbgUI.Begin("FATE DESIGN", 10, 120);
		Box("  ACTIVE RAGDOLL  -  FATE DESIGN", W, ROW + 6, C_TITLE);
		if (m_Play)
			DrawPlaying();
		else
		{
			DrawTabs();
			switch (m_iTab)
			{
				case 0: DrawBrowse(); break;
				case 1: DrawRules(); break;
				case 2: DrawFates(); break;
				case 3: DrawPoses(); break;
				case 4: DrawAnims(); break;
				case 5: DrawSeqs(); break;
			}
		}
		DbgUI.Spacer(8);
		Box("  Up/Down select   Left/Right change (Shift fine)   Enter do   Backspace back   Tab next tab   PgUp/PgDn jump", W, ROW - 2, C_TITLE);
		DbgUI.End();
		m_iItems = m_iItem;
	}

	protected void DrawTabs()
	{
		int tw = (W - 4 * (TABS.Count() - 1)) / TABS.Count();
		foreach (int ti, string t : TABS)
		{
			if (ti > 0)
				DbgUI.SameLine();
			int c = C_TAB;
			if (ti == m_iTab)
				c = C_TAB_ON;
			Box("  " + t, tw, ROW + 4, c);
		}
		// status: where it came from, unsaved, the last message
		ARAG_FateTable tab = ARAG_FateTable.Get();
		string st = "  fates: " + tab.m_sSource + "     poses: " + ARAG_PoseLib.Get().m_sSource;
		int sc = C_SECTION;
		if (m_bDirty)
		{
			st += "     UNSAVED CHANGES";
			sc = C_WARN;
		}
		Box(st, W, ROW - 2, sc);
		if (m_sMsg.Length() > 0)
		{
			int mc = C_OK;
			if (m_bMsgBad)
				mc = C_WARN;
			Box("  " + m_sMsg, W, ROW - 2, mc);
		}
		if (m_iPage >= 0)
			return;
		// the tab row is an item too: Left / Right on it changes tab
		bool sel = Sel();
		m_iItem++;
		if (sel && m_iAdj != 0)
			m_iTab = (m_iTab + m_iAdj + TABS.Count()) % TABS.Count();
		FieldRow(sel, "tab", TABS[m_iTab]);
		if (Item("SAVE everything", 200))
			Save();
		DbgUI.SameLine();
		if (Item("Reload from the files", 200))
		{
			ARAG_FateTable.Reload();
			ARAG_PoseLib.Reload();
			ARAG_FateTable.Get();
			ARAG_PoseLib.Get();
			m_bDirty = false;
			Msg("reloaded from the files", false);
		}
		DbgUI.SameLine();
		if (Item("Fates + rules: built-in defaults", 300))
		{
			tab.Defaults();
			m_bDirty = true;
			Msg("fates and rules back to the built-in defaults (not saved yet)", false);
		}
	}

	protected void Save()
	{
		ARAG_FateTable tab = ARAG_FateTable.Get();
		ARAG_PoseLib lib = ARAG_PoseLib.Get();
		bool a = tab.Save(ARAG_FateTable.FILE);
		bool b = lib.Save(ARAG_PoseLib.FILE);
		// the addon's shipped copies too, where the file system lets us (Workbench); else fate_bundle.py
		bool c = tab.Save(ADDON_DATA + "ARAG_Fates.txt");
		bool d = lib.Save(ADDON_DATA + "ARAG_Poses.txt");
		tab.m_sSource = ARAG_FateTable.FILE;
		lib.m_sSource = ARAG_PoseLib.FILE;
		m_bDirty = !(a && b);
		string m = "saved to the profile";
		if (c && d)
			m += " and the addon (ARAG_Data) - the game uses it";
		else
			m += " (the addon copy failed: run python fate_bundle.py)";
		if (!a || !b)
			m = "SAVE FAILED (profile)";
		Msg(m, !(a && b));
		ARAG_Log.L("[ActiveRagdoll][fate] " + m, LogLevel.WARNING);
	}

	protected void Play(string fate)
	{
		m_Play = new ARAG_FatePlay();
		m_Play.m_sState = m_sState;
		m_Play.m_sCause = m_sCause;
		m_Play.m_sZone = m_sZone;
		m_Play.m_sTrained = m_sTrained;
		m_Play.m_sFate = fate;
		m_Play.m_fDur = m_fPlayDur;
		m_Play.m_vPos = Spot();
		StartTo(m_Play);
		m_iSel = 0;
	}

	protected void StartTo(ARAG_FatePlay p)
	{
		p.m_sGait = m_sGait;
		p.m_sDir = m_sDir;
		p.m_sStance = m_sStance;
		p.m_fPushV = m_fPushV;
		p.m_sPushDir = m_sPushDir;
	}

	protected void PlayPose(string pose, bool overNet)
	{
		m_Play = new ARAG_FatePlay();
		m_Play.m_sPose = pose;
		m_Play.m_bOverNet = overNet;
		m_Play.m_fBlendW = m_fPlayW;
		m_Play.m_fBlendDur = Math.Max(m_fPlayDur - 2, 1);
		m_Play.m_fDur = m_fPlayDur;
		m_Play.m_vPos = Spot();
		StartTo(m_Play);
		m_iSel = 0;
	}

	protected void DrawPlaying()
	{
		Section("PLAYING");
		Box("  " + m_Play.What(), W, ROW, C_FIELD);
		int c = C_NET;
		if (m_Play.m_bDone)
			c = C_OK;
		Box("  " + m_Play.StateLine(), W, ROW, c);
		if (m_Play.m_sPose.Length() == 0 && m_Play.m_sFate.Length() > 0)
		{
			ARAG_FateDef d = ARAG_FateTable.Get().Find(m_Play.m_sFate);
			if (d)
				Timeline(d);
		}
		DbgUI.Spacer(4);
		if (m_Play.m_bDone)
		{
			if (m_Play.m_sNote.Length() > 0)
				Box("  " + m_Play.m_sNote, W, ROW, C_WARN);
			if (Item("Play it again", 200))
			{
				ARAG_FatePlay again = m_Play.Again();
				m_Play.Clear();
				m_Play = again;
				return;
			}
			DbgUI.SameLine();
		}
		if (Item("Back to the design (removes him)", 300))
		{
			m_Play.Clear();
			m_Play = null;
			m_iSel = 0;
		}
	}

	protected void Inputs()
	{
		bool dirty = m_bDirty;		// the browse inputs are not part of the design
		m_sState = Pick("state", ARAG_FateTable.STATES, m_sState);
		m_sCause = Pick("cause", B_CAUSES, m_sCause);
		m_sZone = Pick("hit zone", B_ZONES, m_sZone);
		m_sTrained = Pick("trained (a known state, a net free)", B_TRAINED, m_sTrained);
		m_fPlayDur = Num("play length", m_fPlayDur, 3, 30, 1, " s");
		StartInputs();
		m_bDirty = dirty;
	}

	//! how the played soldier starts: the game's movement into the take-over, his stance, a push at it
	protected void StartInputs()
	{
		bool dirty = m_bDirty;		// not part of the design
		m_sGait = Pick("start: moving", GAITS, m_sGait);
		if (m_sGait != "idle")
			m_sDir = Pick("start: direction (his facing)", DIRS, m_sDir);
		m_sStance = Pick("start: stance", STANCES, m_sStance);
		m_fPushV = Num("start: push at the take-over", m_fPushV, 0, 8, 0.5, " m/s");
		if (m_fPushV > 0.001)
			m_sPushDir = Pick("     push direction (his facing)", DIRS, m_sPushDir);
		if (m_sGait != "idle")
			Note(string.Format("the game's %1 (%2 s of it) into the take-over; the net's goal = his motion then", m_sGait, ARAG_FatePlay.WALK_UP));
		m_bDirty = dirty;
	}

	protected static array<string> FateNames()
	{
		array<string> names = {};
		foreach (ARAG_FateDef d : ARAG_FateTable.Get().m_aFates)
			names.Insert(d.m_sName);
		return names;
	}

	// -- BROWSE ------------------------------------------------------------------------------------
	protected void DrawBrowse()
	{
		Section("INPUTS - what happened to him");
		Inputs();
		ARAG_FateTable tab = ARAG_FateTable.Get();
		ARAG_FateRule r = tab.Match(m_sState, m_sCause, m_sZone, m_sTrained);
		if (!r)
		{
			Section("NO RULE MATCHES - he goes limp");
			if (Item("Play", 160))
				Play("");
			return;
		}
		int ri = tab.m_aRules.Find(r);
		Section(string.Format("RULE #%1 MATCHES (first match wins):  %2", ri + 1, r.Inputs()));
		OddsBar(r);
		Section("ITS FATES - Enter plays one");
		for (int i = 0; i < r.m_aFates.Count(); i++)
		{
			ARAG_FateDef d = tab.Find(r.m_aFates[i]);
			string what = "(missing fate!)";
			string drv = "limp";
			if (d)
			{
				what = d.Summary();
				drv = d.First();
			}
			if (Entry(r.Pct(i).ToString() + "%", DriverColor(drv), what))
				Play(r.m_aFates[i]);
			if (d)
				Timeline(d);
			DbgUI.Spacer(3);
		}
		if (Item("Play: drawn by the odds", 240))
			Play("");
		DbgUI.SameLine();
		if (Item("Edit this rule", 200))
		{
			m_iTab = 1;
			Open(ri);
		}
	}

	// -- RULES -------------------------------------------------------------------------------------
	protected void DrawRules()
	{
		ARAG_FateTable tab = ARAG_FateTable.Get();
		if (m_iPage >= tab.m_aRules.Count())
			m_iPage = -1;
		if (m_iPage >= 0)
		{
			DrawRule(tab, m_iPage);
			return;
		}
		Section("RULES - the first one that matches wins (order matters); Enter edits");
		foreach (int i, ARAG_FateRule r : tab.m_aRules)
		{
			int c = C_NET;
			if (r.m_sState == "killed")
				c = C_WARN;
			if (Entry(string.Format("#%1 %2", i + 1, r.m_sState), c, string.Format("cause %1 | zone %2 | trained %3     ->     %4", r.m_sCause, r.m_sZone, r.m_sTrained, r.Odds())))
				Open(i);
		}
		DbgUI.Spacer(4);
		if (Item("+ New rule (the BROWSE inputs, at the end)", 360))
		{
			ARAG_FateRule nr = new ARAG_FateRule();
			nr.m_sState = m_sState;
			nr.m_sCause = m_sCause;
			nr.m_sZone = m_sZone;
			nr.m_sTrained = m_sTrained;
			if (!tab.m_aFates.IsEmpty())
				ARAG_FateTable.AddFate(nr, tab.m_aFates[0].m_sName, 100);
			tab.m_aRules.Insert(nr);
			m_bDirty = true;
			Open(tab.m_aRules.Count() - 1);
		}
	}

	protected void DrawRule(ARAG_FateTable tab, int i)
	{
		ARAG_FateRule r = tab.m_aRules[i];
		Section(string.Format("RULE #%1 of %2 - when", i + 1, tab.m_aRules.Count()));
		r.m_sState = Pick("state", ARAG_FateTable.STATES, r.m_sState);
		r.m_sCause = Pick("cause", ARAG_FateTable.CAUSES, r.m_sCause);
		r.m_sZone = Pick("hit zone", ARAG_FateTable.ZONES, r.m_sZone);
		r.m_sTrained = Pick("trained", ARAG_FateTable.TRAINED, r.m_sTrained);
		Section("THEN - one of these fates, by weight");
		OddsBar(r);
		array<string> names = FateNames();
		for (int k = 0; k < r.m_aFates.Count(); k++)
		{
			r.m_aFates[k] = Pick(string.Format("fate %1", k + 1), names, r.m_aFates[k]);
			r.m_aWeights[k] = Num("     weight", r.m_aWeights[k], 0, 100, 5);
		}
		DbgUI.Spacer(4);
		if (Item("+ Add a fate", 180) && !names.IsEmpty())
		{
			ARAG_FateTable.AddFate(r, names[0], 50);
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("- Remove the last fate", 220) && !r.m_aFates.IsEmpty())
		{
			r.m_aFates.Remove(r.m_aFates.Count() - 1);
			r.m_aWeights.Remove(r.m_aWeights.Count() - 1);
			m_bDirty = true;
		}
		if (Item("Move earlier (wins first)", 220) && i > 0)
		{
			tab.m_aRules.SwapItems(i, i - 1);
			m_iPage = i - 1;
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("Move later", 160) && i < tab.m_aRules.Count() - 1)
		{
			tab.m_aRules.SwapItems(i, i + 1);
			m_iPage = i + 1;
			m_bDirty = true;
		}
		Section("");
		if (Item("Play this rule", 180))
		{
			m_sState = r.m_sState;
			if (r.m_sCause != "any")
				m_sCause = r.m_sCause;
			if (r.m_sZone != "any")
				m_sZone = r.m_sZone;
			if (r.m_sTrained != "any")
				m_sTrained = r.m_sTrained;
			Play("");
			return;
		}
		DbgUI.SameLine();
		if (Item("Delete this rule", 180))
		{
			tab.m_aRules.Remove(i);
			m_bDirty = true;
			Open(-1);
			return;
		}
		DbgUI.SameLine();
		if (Item("Back", 120))
			Open(-1);
	}

	// -- FATES (timelines) ---------------------------------------------------------------------------
	protected void DrawFates()
	{
		ARAG_FateTable tab = ARAG_FateTable.Get();
		if (m_iPage >= tab.m_aFates.Count())
			m_iPage = -1;
		if (m_iPage >= 0)
		{
			DrawFate(tab, tab.m_aFates[m_iPage]);
			return;
		}
		Section("FATES - timelines of phases; Enter edits");
		int nf = tab.m_aFates.Count();
		int pages = Math.Max(1, (nf + LIST_PER_PAGE - 1) / LIST_PER_PAGE);
		m_iListPage = Math.ClampInt(m_iListPage, 0, pages - 1);
		if (pages > 1)
		{
			// the page row: Left / Right turns the page
			bool psel = Sel();
			m_iItem++;
			if (psel && m_iAdj != 0)
				m_iListPage = Math.ClampInt(m_iListPage + m_iAdj, 0, pages - 1);
			FieldRow(psel, "page", string.Format("%1 of %2   (%3 fates)", m_iListPage + 1, pages, nf));
			DbgUI.Spacer(3);
		}
		int i0 = m_iListPage * LIST_PER_PAGE;
		int i1 = Math.Min(i0 + LIST_PER_PAGE, nf);
		for (int i = i0; i < i1; i++)
		{
			ARAG_FateDef d = tab.m_aFates[i];
			if (Entry(d.m_sName, DriverColor(d.First()), string.Format("%1 phases, about %2 s", d.m_aPhases.Count(), Math.Round(d.Length() * 10) * 0.1)))
				Open(i);
			Timeline(d);
			DbgUI.Spacer(3);
		}
		DbgUI.Spacer(4);
		if (Item("+ New fate (a pose, then fading)", 320))
		{
			ARAG_FateDef nd = new ARAG_FateDef();
			nd.m_sName = string.Format("fate_%1", tab.m_aFates.Count() + 1);
			nd.AddPhase("pose", "random", 1, 1, 1);
			nd.AddPhase("pose", "keep", 3, 3, 0);
			tab.m_aFates.Insert(nd);
			m_bDirty = true;
			m_iListPage = (tab.m_aFates.Count() - 1) / LIST_PER_PAGE;	// back from it: on its page
			Open(tab.m_aFates.Count() - 1);
		}
	}

	protected void DrawFate(ARAG_FateTable tab, ARAG_FateDef d)
	{
		Section("FATE");
		NameRow("fate", d.m_sName);
		Section("NET VELOCITY TARGET - what the net is asked to do with his motion at the take-over");
		int gi = Math.Max(ARAG_FateTable.GOALS.Find(d.m_sGoal), 0);
		string gt = Pick("velocity target", GOAL_TEXT, GOAL_TEXT[gi]);
		d.m_sGoal = ARAG_FateTable.GOALS[GOAL_TEXT.Find(gt)];
		if (d.m_sGoal == "fade")
		{
			d.m_fGoalHold = Num("     held first", d.m_fGoalHold, 0, 10, 0.1, " s");
			d.m_fGoalFade = Num("     then eased to 0 over", d.m_fGoalFade, 0.05, 10, 0.1, " s");
		}
		Note(d.GoalText() + " (net phases only; pose and limp phases ignore it)");
		Section("TIMELINE - the selected phase is highlighted");
		int n = d.m_aPhases.Count();
		m_iPhase = Math.ClampInt(m_iPhase, 0, Math.Max(n - 1, 0));
		Timeline(d, m_iPhase);
		DbgUI.Spacer(4);
		if (n > 0)
		{
			// the phase to edit
			bool sel = Sel();
			m_iItem++;
			if (sel && m_iAdj != 0)
				m_iPhase = (m_iPhase + m_iAdj + n) % n;
			FieldRow(sel, "edit phase", string.Format("%1 of %2", m_iPhase + 1, n));
			ARAG_FatePhaseDef ph = d.m_aPhases[m_iPhase];
			Section(string.Format("PHASE %1", m_iPhase + 1));
			ph.m_sDriver = Pick("driver", ARAG_FateTable.DRIVERS, ph.m_sDriver);
			if (ph.m_sDriver == "pose")
			{
				array<string> motions = {};
				ARAG_PoseLib.Motions(motions, true);
				ph.m_sMotion = Pick("motion (pose / anim / sequence)", motions, ph.m_sMotion);
			}
			if (ph.m_sDriver != "limp")
			{
				ph.m_fDurMin = Num("length: shortest", ph.m_fDurMin, 0.01, 20, 0.1, " s");
				ph.m_fDurMax = Num("length: longest", Math.Max(ph.m_fDurMax, ph.m_fDurMin), 0.01, 20, 0.1, " s");
				ph.m_fStrength = Num("strength at its end", ph.m_fStrength, 0, 1, 0.05);
			}
			if (ph.m_sDriver == "net")
			{
				array<string> blends = {"(none)"};
				array<string> ps = {};
				ARAG_FsPose.Names(ps);
				ARAG_PoseLib.Get().AnimNames(ps);
				foreach (string pn : ps)
					blends.Insert(pn);
				string cur = ph.m_sBlend;
				if (cur.Length() == 0)
					cur = "(none)";
				string b = Pick("pose / anim blended over the net", blends, cur);
				if (b == "(none)")
					ph.m_sBlend = "";
				else
					ph.m_sBlend = b;
				if (ph.m_sBlend.Length() > 0)
					ph.m_fBlendW = Num("     blend weight (FREE parts stay the net's)", ph.m_fBlendW, 0, 1, 0.05);
			}
			if (ph.m_sDriver == "limp")
				Note("limp: strength to 0 at once, the net off");
			if (ph.m_sDriver == "net")
				Note("net: if no net is possible, this phase keeps the pose that runs (or goes limp)");
			if (ph.m_sDriver == "pose" && ph.m_sMotion == "keep")
				Note("keep: carries on with what the last phase played");
		}
		DbgUI.Spacer(4);
		if (Item("+ Phase after this", 200))
		{
			if (n > 0)
			{
				ARAG_FatePhaseDef np = d.m_aPhases[m_iPhase].Copy();
				np.m_sMotion = "keep";
				np.m_fStrength = 0;
				d.m_aPhases.InsertAt(np, m_iPhase + 1);
				m_iPhase++;
			}
			else
				d.m_aPhases.Insert(new ARAG_FatePhaseDef());
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("- Remove this phase", 200) && n > 0)
		{
			d.m_aPhases.Remove(m_iPhase);
			m_iPhase = Math.Max(m_iPhase - 1, 0);
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("< Earlier", 120) && m_iPhase > 0)
		{
			d.m_aPhases.SwapItems(m_iPhase, m_iPhase - 1);
			m_iPhase--;
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("Later >", 120) && m_iPhase < n - 1)
		{
			d.m_aPhases.SwapItems(m_iPhase, m_iPhase + 1);
			m_iPhase++;
			m_bDirty = true;
		}
		Section("PLAY - how he starts");
		StartInputs();
		if (Item("Play this fate (the BROWSE inputs)", 300))
		{
			Play(d.m_sName);
			return;
		}
		DbgUI.SameLine();
		if (Item("Duplicate", 140))
		{
			tab.m_aFates.Insert(d.Copy(d.m_sName + "_copy"));
			m_bDirty = true;
			Open(tab.m_aFates.Count() - 1);
			return;
		}
		DbgUI.SameLine();
		if (Item("Delete (and from every rule)", 260))
		{
			foreach (ARAG_FateRule r : tab.m_aRules)
			{
				for (int j = r.m_aFates.Count() - 1; j >= 0; j--)
				{
					if (r.m_aFates[j] == d.m_sName)
					{
						r.m_aFates.Remove(j);
						r.m_aWeights.Remove(j);
					}
				}
			}
			tab.m_aFates.RemoveItem(d);
			m_bDirty = true;
			Open(-1);
			return;
		}
		if (Item("Back", 120))
			Open(-1);
	}

	// -- shared: play rows ----------------------------------------------------------------------------
	protected void PlayRows(string name, bool canBlend)
	{
		Section("PLAY");
		m_fPlayW = Num("blend weight over the net", m_fPlayW, 0, 1, 0.05);
		m_fPlayDur = Num("play length", m_fPlayDur, 3, 30, 1, " s");
		if (Item("Play alone (limp body, it drives him)", 340))
		{
			PlayPose(name, false);
			return;
		}
		if (canBlend)
		{
			DbgUI.SameLine();
			if (Item("Play blended over the standing net", 340))
				PlayPose(name, true);
		}
	}

	// -- POSES ---------------------------------------------------------------------------------------
	protected void DrawPoses()
	{
		ARAG_PoseLib lib = ARAG_PoseLib.Get();
		if (m_iPage >= lib.m_aPoses.Count())
			m_iPage = -1;
		if (m_iPage >= 0)
		{
			DrawPose(lib, lib.m_aPoses[m_iPage]);
			return;
		}
		Section("DESIGNED POSES - Enter edits (one with a built-in's name replaces it)");
		if (lib.m_aPoses.IsEmpty())
			Note("none yet - make one below, or copy a built-in");
		foreach (int i, ARAG_FsPose p : lib.m_aPoses)
		{
			if (Entry("designed", C_OK, p.m_sName + "     " + p.Controls()))
				Open(i);
		}
		Section("BUILT-IN - Enter copies it into the designed list");
		foreach (string b : ARAG_FsPose.BUILT_IN)
		{
			if (lib.Find(b))
				continue;
			ARAG_FsPose bp = ARAG_FsPose.BuiltIn(b);
			string tag = "built-in";
			string what = b;
			if (bp.IsCode())
			{
				tag = "code";
				what += "     (an animation in code: Enter plays it)";
			}
			if (Entry(tag, C_LIMP, what))
			{
				if (bp.IsCode())
					PlayPose(b, false);
				else
				{
					lib.m_aPoses.Insert(bp.ClonePose());
					m_bDirty = true;
					Open(lib.m_aPoses.Count() - 1);
				}
				return;
			}
		}
		DbgUI.Spacer(4);
		if (Item("+ New pose (nothing controlled yet)", 320))
		{
			ARAG_FsPose np = new ARAG_FsPose();
			np.m_sName = string.Format("POSE %1", lib.m_aPoses.Count() + 1);
			np.m_iDefMode = ARAG_FsPose.FREE;
			lib.m_aPoses.Insert(np);
			m_bDirty = true;
			Open(lib.m_aPoses.Count() - 1);
		}
	}

	protected void DrawPose(ARAG_PoseLib lib, ARAG_FsPose p)
	{
		Section("POSE");
		NameRow("pose", p.m_sName);
		string dm = Pick("every part not set below", ARAG_FsPose.MODES, ARAG_FsPose.MODES[p.m_iDefMode]);
		p.m_iDefMode = ARAG_FsPose.MODES.Find(dm);
		p.m_fDefLevel = Num("     their strength", p.m_fDefLevel, 0, 1, 0.05);
		p.m_fTransition = Num("blend-in time", p.m_fTransition, 0.05, 2, 0.05, " s");
		Box("  controls:  " + p.Controls(), W, ROW, C_FIELD);
		Note("FREE = not controlled (over a net the net keeps it at full strength)   RELAXED = flop (takes the net's strength)");
		Section("BODY PARTS - one at a time");
		m_sPart = Pick("body part", ARAG_PoseLib.PARTS, m_sPart);
		ARAG_FsPoseJoint ex = p.Exact(m_sPart);
		string pm = "default";
		if (ex)
			pm = ARAG_FsPose.MODES[ex.m_iMode];
		string pm2 = Pick("     its mode", PART_MODES, pm);
		if (pm2 != pm)
		{
			if (pm2 == "default")
			{
				if (ex)
					p.Joints().RemoveItem(ex);
				ex = null;
			}
			else
			{
				if (!ex)
				{
					// start from what it gets now (a prefix entry like "upperArm"), as its own entry
					ARAG_FsPoseJoint eff = p.Find(m_sPart);
					ex = new ARAG_FsPoseJoint();
					ex.m_sKey = m_sPart;
					if (eff)
					{
						ex.m_fFlex = eff.m_fFlex;
						ex.m_fAbd = eff.m_fAbd;
						ex.m_fTwist = eff.m_fTwist;
						ex.m_fLevel = eff.m_fLevel;
					}
					p.Joints().Insert(ex);
				}
				ex.m_iMode = ARAG_FsPose.MODES.Find(pm2);
			}
		}
		if (ex && ex.m_iMode == ARAG_FsPose.ACTIVE)
		{
			ex.m_fFlex = Num("     flex (+ forward / bend)", ex.m_fFlex, -160, 160, 5, " deg");
			ex.m_fAbd = Num("     out from the body", ex.m_fAbd, -90, 90, 5, " deg");
			ex.m_fTwist = Num("     twist", ex.m_fTwist, -90, 90, 5, " deg");
		}
		if (ex)
			ex.m_fLevel = Num("     strength (-1 = the pose's)", ex.m_fLevel, -1, 1, 0.05);
		else
		{
			ARAG_FsPoseJoint inh = p.Find(m_sPart);
			if (inh)
				Note("gets: " + inh.m_sKey + " " + ARAG_FsPose.MODES[inh.m_iMode]);
			else
				Note("gets: every part not set (" + ARAG_FsPose.MODES[p.m_iDefMode] + ")");
		}
		Section("REACHES - a hand / foot onto a body part (offset in that part's frame: x side, y up, z forward)");
		int drop = -1;
		foreach (int ri, ARAG_FsPoseReach r : p.m_aReach)
		{
			r.m_sEff = Pick(string.Format("reach %1", ri + 1), ARAG_PoseLib.EFFECTORS, r.m_sEff);
			r.m_sTo = Pick("     onto", ARAG_PoseLib.TARGETS, r.m_sTo);
			float ox = Num("     offset x (side)", r.m_vOff[0], -0.4, 0.4, 0.01, " m");
			float oy = Num("     offset y (up)", r.m_vOff[1], -0.4, 0.4, 0.01, " m");
			float oz = Num("     offset z (forward)", r.m_vOff[2], -0.4, 0.4, 0.01, " m");
			r.m_vOff = Vector(ox, oy, oz);
			r.m_fLevel = Num("     strength", r.m_fLevel, 0, 1, 0.05);
			if (Item(string.Format("- Remove reach %1", ri + 1), 200))
				drop = ri;
		}
		if (drop >= 0)
		{
			p.m_aReach.Remove(drop);
			m_bDirty = true;
		}
		if (Item("+ Add a reach (left hand onto the neck)", 340))
		{
			p.Reach("handL", "neck", Vector(0, 0, 0.06));
			m_bDirty = true;
		}
		PlayRows(p.m_sName, true);
		Section("");
		if (Item("Delete this pose", 200))
		{
			lib.m_aPoses.RemoveItem(p);
			m_bDirty = true;
			Open(-1);
			return;
		}
		DbgUI.SameLine();
		if (Item("Back", 120))
			Open(-1);
	}

	// -- ANIMS ---------------------------------------------------------------------------------------
	protected void DrawAnims()
	{
		ARAG_PoseLib lib = ARAG_PoseLib.Get();
		if (m_iPage >= lib.m_aAnims.Count())
			m_iPage = -1;
		if (m_iPage >= 0)
		{
			ARAG_PoseAnimDef pa = lib.m_aAnims[m_iPage];
			if (pa.m_bBuiltIn)
			{
				// built-ins are copied before editing (the copy replaces it by name)
				ARAG_PoseAnimDef cp = pa.Copy(pa.m_sName);
				lib.m_aAnims.Insert(cp);
				m_iPage = lib.m_aAnims.Count() - 1;
				m_bDirty = true;
				pa = cp;
			}
			DrawAnim(lib, pa);
			return;
		}
		Section("POSE ANIMS - keyframe poses eased into each other; Enter edits (a built-in is copied first)");
		foreach (int i, ARAG_PoseAnimDef a : lib.m_aAnims)
		{
			if (a.m_bBuiltIn && lib.FindAnim(a.m_sName) != a)
				continue;	// replaced by a designed one
			string tag = "designed";
			int c = C_OK;
			if (a.m_bBuiltIn)
			{
				tag = "built-in";
				c = C_LIMP;
			}
			if (Entry(tag, c, string.Format("%1     %2     (%3 s)", a.m_sName, a.Summary(), Math.Round(a.Period() * 10) * 0.1)))
				Open(i);
		}
		Note("code anims (KICK, LEGPUMP) are in the POSES tab");
		DbgUI.Spacer(4);
		if (Item("+ New anim (two keys, looping)", 300))
		{
			ARAG_PoseAnimDef na = lib.AddAnim(string.Format("ANIM %1", lib.m_aAnims.Count() + 1), true);
			na.Key("PROTECTIVE CURL", 0.8);
			na.Key("FETAL", 0.8);
			m_bDirty = true;
			Open(lib.m_aAnims.Count() - 1);
		}
	}

	protected void DrawAnim(ARAG_PoseLib lib, ARAG_PoseAnimDef a)
	{
		Section("POSE ANIM");
		NameRow("anim", a.m_sName);
		string loop = "no";
		if (a.m_bLoop)
			loop = "yes";
		a.m_bLoop = Pick("loops (else plays once and holds)", YES_NO, loop) == "yes";
		Box(string.Format("  %1     one cycle %2 s", a.Summary(), Math.Round(a.Period() * 100) * 0.01), W, ROW, C_FIELD);
		Section("KEYFRAMES - still poses; the time is to the NEXT key");
		array<string> poses = {};
		ARAG_FsPose.Names(poses);
		for (int k = 0; k < a.m_aKeys.Count(); k++)
		{
			a.m_aKeys[k] = Pick(string.Format("key %1", k + 1), poses, a.m_aKeys[k]);
			if (a.m_bLoop || k < a.m_aKeys.Count() - 1)
				a.m_aDur[k] = Num("     to the next key", a.m_aDur[k], 0.05, 10, 0.1, " s");
		}
		DbgUI.Spacer(4);
		if (Item("+ Add a key", 180))
		{
			a.Key("FETAL", 0.8);
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("- Remove the last key", 220) && a.m_aKeys.Count() > 1)
		{
			a.m_aKeys.Remove(a.m_aKeys.Count() - 1);
			a.m_aDur.Remove(a.m_aDur.Count() - 1);
			m_bDirty = true;
		}
		PlayRows(a.m_sName, true);
		Section("");
		if (Item("Delete this anim", 200))
		{
			lib.m_aAnims.RemoveItem(a);
			m_bDirty = true;
			Open(-1);
			return;
		}
		DbgUI.SameLine();
		if (Item("Back", 120))
			Open(-1);
	}

	// -- SEQUENCES -----------------------------------------------------------------------------------
	protected void DrawSeqs()
	{
		ARAG_PoseLib lib = ARAG_PoseLib.Get();
		if (m_iPage >= lib.m_aSeqs.Count())
			m_iPage = -1;
		if (m_iPage >= 0)
		{
			ARAG_PoseSeqDef ps = lib.m_aSeqs[m_iPage];
			if (ps.m_bBuiltIn)
			{
				ARAG_PoseSeqDef cp = ps.Copy(ps.m_sName);
				lib.m_aSeqs.Insert(cp);
				m_iPage = lib.m_aSeqs.Count() - 1;
				m_bDirty = true;
				ps = cp;
			}
			DrawSeq(lib, ps);
			return;
		}
		Section("POSE SEQUENCES - poses / anims one after another (the last held); Enter edits");
		foreach (int i, ARAG_PoseSeqDef q : lib.m_aSeqs)
		{
			if (q.m_bBuiltIn && lib.FindSeq(q.m_sName) != q)
				continue;
			string tag = "designed";
			int c = C_OK;
			if (q.m_bBuiltIn)
			{
				tag = "built-in";
				c = C_LIMP;
			}
			if (Entry(tag, c, q.m_sName + "     " + q.Summary()))
				Open(i);
		}
		DbgUI.Spacer(4);
		if (Item("+ New sequence", 220))
		{
			ARAG_PoseSeqDef nq = lib.AddSeq(string.Format("SEQUENCE %1", lib.m_aSeqs.Count() + 1));
			nq.Step("SIDE GRAB L", 1.0);
			nq.Step("FETAL", 1);
			m_bDirty = true;
			Open(lib.m_aSeqs.Count() - 1);
		}
	}

	protected void DrawSeq(ARAG_PoseLib lib, ARAG_PoseSeqDef q)
	{
		Section("POSE SEQUENCE");
		NameRow("seq", q.m_sName);
		// the steps as blocks
		int n = q.m_aSteps.Count();
		if (n > 0)
		{
			int bw = (W - 4 * (n - 1)) / n;
			for (int b = 0; b < n; b++)
			{
				if (b > 0)
					DbgUI.SameLine();
				string len = (Math.Round(q.m_aDur[b] * 100) * 0.01).ToString() + " s";
				if (b == n - 1)
					len = "held";
				int c = C_POSE;
				if (lib.FindAnim(q.m_aSteps[b]))
					c = C_NET;
				Box(string.Format(" %1 %2  (%3)", b + 1, q.m_aSteps[b], len), bw, ROW + 4, c);
			}
		}
		Section("STEPS - a pose or an anim each");
		array<string> motions = {};
		ARAG_FsPose.Names(motions);
		lib.AnimNames(motions);
		for (int k = 0; k < n; k++)
		{
			q.m_aSteps[k] = Pick(string.Format("step %1", k + 1), motions, q.m_aSteps[k]);
			if (k < n - 1)
				q.m_aDur[k] = Num("     for", q.m_aDur[k], 0.05, 20, 0.1, " s");
			else
				Note("the last step is held");
		}
		DbgUI.Spacer(4);
		if (Item("+ Add a step", 180))
		{
			q.Step("FETAL", 1.0);
			m_bDirty = true;
		}
		DbgUI.SameLine();
		if (Item("- Remove the last step", 220) && n > 1)
		{
			q.m_aSteps.Remove(n - 1);
			q.m_aDur.Remove(n - 1);
			m_bDirty = true;
		}
		PlayRows(q.m_sName, false);
		Section("");
		if (Item("Delete this sequence", 220))
		{
			lib.m_aSeqs.RemoveItem(q);
			m_bDirty = true;
			Open(-1);
			return;
		}
		DbgUI.SameLine();
		if (Item("Back", 120))
			Open(-1);
	}

	void Stop()
	{
		if (m_Play)
			m_Play.Clear();
		m_Play = null;
		ARAG_DirectorCam.s_bKeysOff = false;
	}
}
