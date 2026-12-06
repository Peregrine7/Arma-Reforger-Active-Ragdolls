//------------------------------------------------------------------------------------------------
//! RELEASE TEST MENU (director mode RELEASE TEST): tabs per suite, a page per test with its settings, run one /
//! a suite / everything. Keyboard (no mouse cursor in the game view): Up / Down select, Enter run / open,
//! Left / Right (or Tab) change tab - or the selected setting on a test page - Backspace back.
//! Settings are kept for the session and used whenever that test runs. Score: python release_test.py --eval latest
//------------------------------------------------------------------------------------------------
class ARAG_TestParam
{
	string m_sKey;
	string m_sLabel;
	float m_fMin;
	float m_fMax;

	void ARAG_TestParam(string key, string label, float lo, float hi)
	{
		m_sKey = key;
		m_sLabel = label;
		m_fMin = lo;
		m_fMax = hi;
	}
}

class ARAG_TestMenu
{
	static const ref array<string> SUITES = {"world", "poses", "net", "starts", "commands", "load"};
	//! what each test checks, by name prefix (first match wins)
	static const ref array<string> DESC = {
		"w0_|Trace diagnostic: which trace query / layer / flags hit the course slab.",
		"w2_|Limp drop on flat ground or a ramp: comes to rest, no sinking into the ground.",
		"w3_|Limp drop on a slab 1 m above the terrain (an entity floor): must rest ON it.",
		"w4_wall|Pushed back into a wall: must not go through it.",
		"w4_table|Pushed onto a table edge: must not go through it.",
		"w4_stairs|Pushed down the stairs: must not sink into the steps.",
		"p1_|Pose on a lying body: joint error to target, left / right symmetry.",
		"n1_|Net, walking from standing in one direction: speed vs goal, stays up.",
		"n3_|Net, standing, shoved from behind: stays up, steps, settles.",
		"n4_|Shove ladder: one shove of this strength - the highest held is reported.",
		"n5_|Upper-chest shot on one side (the real hit path): stays up, that hand grabs the wound.",
		"n6_|Walking with a hit every second: stays up, keeps walking.",
		"n7_|A weak pose blended over the net: stays up (hands to face: hands come closer).",
		"f9_|Knocked over from the side: fall net vs the walk net only (soft landing).",
		"s1_|Walking when we take over (the game walks him 2.5 s): the net keeps walking at his speed, stays up.",
		"s2_|Running when we take over (faster than the net was trained on): what happens - no solver failure.",
		"s3_|Crouched when we take over (still or crouch-walking): stays crouched, stays up.",
		"c1_|Commands: standing, walk forward, cross-fade to walking right, stop (every change eased over 2 s).",
		"c2_|Commands: forward speed ramped 0 -> 1.3x walking -> 0 over 6 s ramps.",
		"c3_|Commands: forward / back reversals every 4 s.",
		"c4_|Commands: turn on the spot at 1 rad/s (the student net turns; AMP nets have no turn input).",
		"c5_|Commands: walking into a 4 m circle to the left.",
		"c6_|Commands: crouch and stand up in place (the stance switches at once).",
		"c7_|Commands: crouch, crouch-walk forward, stop, stand up.",
		"c8_|Commands: walking, crouch while walking, stand up while walking, stop.",
		"c9_|Commands: walking, the ground's friction drops to 0.2 / 0.1 for 4 s.",
		"c10_|Commands: walking up / down the 4 or 8 degree ramp.",
		"l1_|LOAD: 8 soldiers on the net at once, each shoved: falls and frame time."};

	protected static ref map<string, float> s_mSet;	//!< "test|key" -> value (this session)
	protected ARAG_TestDirectorEntity m_Dir;
	protected ref ARAG_ReleaseRun m_Run;
	protected int m_iTab;
	protected string m_sPage = "";		//!< "" = the tab's list, else a test
	protected string m_sLast = "";
	// keyboard items
	protected int m_iSel;
	protected int m_iItems;
	protected int m_iItem;
	protected bool m_bEnter;
	protected int m_iAdj;
	protected float m_fRepeat;

	void Start(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		if (!s_mSet)
			s_mSet = new map<string, float>();
		if (!ARAG_SlopePatch.Exists())
			ARAG_SlopePatchBuild.Build(dir);
		ARAG_TestCourse.Build(dir);
	}

	static string Describe(string test)
	{
		foreach (string d : DESC)
		{
			int bar = d.IndexOf("|");
			if (test.StartsWith(d.Substring(0, bar)))
				return d.Substring(bar + 1, d.Length() - bar - 1);
		}
		return "";
	}

	//! the tests of a suite, in run order (the load batch shows as its first soldier)
	static void Tests(string suite, array<string> out_)
	{
		foreach (string b : ARAG_ReleaseRun.SuiteBatches(suite))
		{
			array<string> parts = {};
			b.Split("|", parts, false);
			array<string> names = {};
			parts[1].Split(";", names, true);
			out_.Insert(names[0].Trim());
		}
	}

	// -- settings ----------------------------------------------------------------------------------
	//! the settings a test has: only those its case uses
	static void Params(ARAG_ReleaseCase c, array<ref ARAG_TestParam> out_)
	{
		out_.Insert(new ARAG_TestParam("duration", "duration (s)", 1, 30));
		if (c.m_vPush.LengthSq() > 0)
			out_.Insert(new ARAG_TestParam("push", "shove (N s)", 0, 200));
		if (c.m_vPush.LengthSq() > 0 || c.m_sBlend.Length() > 0 || c.m_fHitEvery > 0 || c.m_iWoundSide != 0)
			out_.Insert(new ARAG_TestParam("push_at", "shove / blend / first hit at (s)", 0, 5));
		if (c.m_vGoal.LengthSq() > 0)
			out_.Insert(new ARAG_TestParam("goal", "goal speed (m/s)", 0, 7));
		if (c.m_sBlend.Length() > 0)
		{
			out_.Insert(new ARAG_TestParam("blend_w", "blend weight", 0, 1));
			out_.Insert(new ARAG_TestParam("blend_dur", "blend length (s)", 0.1, 5));
		}
		if (c.m_fHitEvery > 0 || c.m_iWoundSide != 0)
			out_.Insert(new ARAG_TestParam("hit_j", "hit (N s)", 0, 40));
		if (c.m_fHitEvery > 0)
			out_.Insert(new ARAG_TestParam("hit_every", "hit every (s)", 0.2, 5));
		if (c.m_sPose.Length() > 0)
			out_.Insert(new ARAG_TestParam("pose_at", "pose at (s)", 0, 5));
	}

	//! a case's value for a setting
	static float Get(ARAG_ReleaseCase c, string key)
	{
		switch (key)
		{
			case "duration": return c.m_fDur;
			case "push": return c.m_vPush.Length();
			case "push_at": return c.m_fPushAt;
			case "goal": return c.m_vGoal.Length();
			case "blend_w": return c.m_fBlendW;
			case "blend_dur": return c.m_fBlendDur;
			case "hit_j": return c.m_fHitJ;
			case "hit_every": return c.m_fHitEvery;
			case "pose_at": return c.m_fPoseAt;
		}
		return 0;
	}

	static void Set(ARAG_ReleaseCase c, string key, float v)
	{
		switch (key)
		{
			case "duration": c.m_fDur = v; break;
			case "push": if (c.m_vPush.LengthSq() > 0) c.m_vPush = c.m_vPush.Normalized() * v; break;
			case "push_at": c.m_fPushAt = v; break;
			case "goal": if (c.m_vGoal.LengthSq() > 0) c.m_vGoal = c.m_vGoal.Normalized() * v; break;
			case "blend_w": c.m_fBlendW = v; break;
			case "blend_dur": c.m_fBlendDur = v; break;
			case "hit_j": c.m_fHitJ = v; break;
			case "hit_every": c.m_fHitEvery = v; break;
			case "pose_at": c.m_fPoseAt = v; break;
		}
	}

	//! the user's settings onto a freshly made case (ARAG_ReleaseTest calls this for every case it runs)
	static void Apply(ARAG_ReleaseCase c)
	{
		if (!s_mSet)
			return;
		string pre = c.m_sName + "|";
		for (int i = 0; i < s_mSet.Count(); i++)
		{
			string k = s_mSet.GetKey(i);
			if (k.StartsWith(pre))
				Set(c, k.Substring(pre.Length(), k.Length() - pre.Length()), s_mSet.GetElement(i));
		}
	}

	// -- keyboard items ----------------------------------------------------------------------------
	protected static bool Pressed(KeyCode k)
	{
		if (Debug.KeyState(k) == 0)
			return false;
		Debug.ClearKey(k);
		return true;
	}

	protected void ReadKeys(float dt)
	{
		if (Pressed(KeyCode.KC_UP))
			m_iSel--;
		if (Pressed(KeyCode.KC_DOWN))
			m_iSel++;
		m_iSel = Math.ClampInt(m_iSel, 0, Math.Max(m_iItems - 1, 0));
		m_bEnter = Pressed(KeyCode.KC_RETURN) || Pressed(KeyCode.KC_NUMPADENTER);
		if (Pressed(KeyCode.KC_BACK) && !m_Run)
			Open("");
		// Left / Right: one step at once, then repeating while held; Tab = next tab
		int dir = 0;
		if (Debug.KeyState(KeyCode.KC_LEFT))
			dir = -1;
		else if (Debug.KeyState(KeyCode.KC_RIGHT))
			dir = 1;
		m_iAdj = 0;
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
		if (Pressed(KeyCode.KC_TAB) && m_sPage.Length() == 0)
			m_iAdj = 1;
	}

	protected void Open(string page)
	{
		m_sPage = page;
		m_iSel = 0;
	}

	//! a button: mouse click, or Enter while selected
	protected bool Item(string label, int width = 300)
	{
		bool sel = m_iItem == m_iSel;
		m_iItem++;
		if (sel)
			label = ">> " + label;
		bool hit = DbgUI.Button(label, width);
		return hit || (sel && m_bEnter);
	}

	//! a setting: Left / Right while selected (Shift: fine steps). Drawn as text + a bar - no DbgUI slider (its
	//! own stored value fought ours, and the game view has no mouse to drag it)
	protected float Slider(string label, float v, float lo, float hi, float def, bool changed)
	{
		bool sel = m_iItem == m_iSel;
		m_iItem++;
		if (sel && m_iAdj != 0)
		{
			float step = (hi - lo) / 40.0;
			if (Debug.KeyState(KeyCode.KC_LSHIFT))
				step = step * 0.1;
			v = Math.Clamp(v + m_iAdj * step, lo, hi);
		}
		float frac = Math.Clamp((v - lo) / Math.Max(hi - lo, 1e-6), 0, 1);
		int fill = frac * 20 + 0.5;
		string bar = "";
		for (int i = 0; i < 20; i++)
		{
			if (i < fill)
				bar += "#";
			else
				bar += "-";
		}
		string mark = "    ";
		if (sel)
			mark = ">>  ";
		string star = "";
		if (changed)
			star = " *";
		DbgUI.Text(string.Format("%1%2: %3 [%4] (default %5)%6", mark, label, Math.Round(v * 100) * 0.01, bar, Math.Round(def * 100) * 0.01, star));
		return v;
	}

	// -- the menu ----------------------------------------------------------------------------------
	void Update(float dt)
	{
		ReadKeys(dt);
		if (m_Run)
		{
			m_Run.Update(dt);
			if (m_Run.m_bDone)
			{
				m_sLast = m_Run.Summary();
				m_Run = null;
				m_iSel = 0;
			}
		}
		else if (ARAG_RagdollSettings.s_bTestCam)
			ARAG_DirectorCam.FocusOn(ARAG_TestCourse.Station(1), 22);	// the course, while you choose
		m_iItem = 0;
		DbgUI.Begin("Active Ragdoll - TEST SUITE", 10, 320);
		DbgUI.Text("Up/Down select | Enter run/open | Left/Right or Tab: tab / setting | Backspace back");
		if (m_Run)
			DrawRunning();
		else
		{
			if (m_sLast.Length() > 0)
			{
				DbgUI.Text("last run: " + m_sLast + "  (score: python release_test.py --eval latest)");
				DbgUI.Separator();
			}
			if (m_sPage.Length() > 0)
				DrawPage(m_sPage);
			else
				DrawList();
		}
		DbgUI.End();
		m_iItems = m_iItem;
	}

	protected void RunBatches(array<string> batches)
	{
		m_Run = new ARAG_ReleaseRun();
		m_Run.StartWith(m_Dir, batches);
		m_iSel = 0;
	}

	protected void DrawRunning()
	{
		DbgUI.Text("RUNNING - " + m_Run.Status());
		if (Item("Stop", 120))
		{
			m_Run.Abort();
			m_sLast = "stopped: " + m_Run.Summary();
			m_Run = null;
		}
	}

	protected void DrawList()
	{
		if (m_iAdj != 0)
			m_iTab = (m_iTab + m_iAdj + SUITES.Count()) % SUITES.Count();
		// the tabs (the current one in brackets)
		string tabs = "";
		foreach (int ti, string su : SUITES)
		{
			string t = su;
			t.ToUpper();		// in place (returns the length, not the string)
			if (ti == m_iTab)
				t = "[" + t + "]";
			tabs += t + "   ";
		}
		DbgUI.Text(tabs);
		string suite = SUITES[m_iTab];
		if (Item("Run ALL tests", 220))
			RunBatches(ARAG_ReleaseRun.AllBatches());
		if (Item("Run this tab's suite: " + suite, 220))
			RunBatches(ARAG_ReleaseRun.SuiteBatches(suite));
		DbgUI.Separator();
		array<string> tests = {};
		Tests(suite, tests);
		foreach (string n : tests)
		{
			if (Item(n + "   - " + Describe(n), 420))
				Open(n);
		}
	}

	protected void DrawPage(string name)
	{
		DbgUI.Text("TEST " + name + ": " + Describe(name));
		ARAG_ReleaseTest maker = new ARAG_ReleaseTest();
		ARAG_ReleaseCase c = maker.MakeCase(name, 0);		// with this session's settings applied
		ARAG_ReleaseCase c0 = maker.MakeDefault(name, 0);	// as it is out of the box
		if (c && c0)
		{
			DbgUI.Text("Left/Right: change the selected setting (hold Shift: fine) | * = changed from its default");
			array<ref ARAG_TestParam> ps = {};
			Params(c, ps);
			string runs = "";
			foreach (ARAG_TestParam p : ps)
			{
				float v0 = Get(c, p.m_sKey);
				bool changed = s_mSet.Contains(name + "|" + p.m_sKey);
				float v = Slider(p.m_sLabel, v0, p.m_fMin, p.m_fMax, Get(c0, p.m_sKey), changed);
				if (Math.AbsFloat(v - v0) > 1e-4)
					s_mSet.Set(name + "|" + p.m_sKey, v);
				runs += string.Format(" %1 %2", p.m_sKey, Math.Round(v * 100) * 0.01);
			}
			DbgUI.Text("will run with:" + runs);
			if (Item("Run this test", 160))
			{
				array<string> one = {ARAG_ReleaseRun.BatchOf(name)};
				RunBatches(one);
			}
			if (Item("Reset settings", 160))
			{
				foreach (ARAG_TestParam rp : ps)
					s_mSet.Remove(name + "|" + rp.m_sKey);
			}
		}
		if (Item("Back", 100))
			Open("");
	}
}
