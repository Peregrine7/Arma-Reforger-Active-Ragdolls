//------------------------------------------------------------------------------------------------
//! FATE TABLE: how soldiers go down, as data (edited in the director's FATE DESIGN mode, saved to
//! $profile:ARAG_Fates.txt; the addon ships ARAG_Data/ARAG_Fates.txt). Built-in defaults = the rules before.
//!   FATES - a TIMELINE of phases. Each phase: a driver (net / pose / limp), what moves him (a pose, pose anim or
//!           pose sequence from the library; "random" = two from the down pool; "keep" = what already runs), how
//!           long (a random range), the strength it ends at (ramped from the last), and - on the net - a pose
//!           blended weakly over it
//!   RULES - inputs (state, cause, zone, trained) -> fates with weights. The FIRST rule that matches wins.
//! File, one line each:
//!   fate|name=..|goal=inherit|goal_hold=0|goal_fade=1.5
//!     goal: the NET's velocity target - inherit (what he was doing at the take-over), zero (stand), fade (held
//!     goal_hold s, then eased to 0 over goal_fade s)
//!   phase|fate=..|driver=net|motion=random|dur=1.5|dur_max=1.5|str=1|blend=|blend_w=0.3
//!   rule|state=..|cause=..|zone=..|trained=..|fates=name:w,name:w
//! (old files: fate|name=..|driver=..|hold=..|fade_min=..|fade_max=..|poses=.. become two phases)
//------------------------------------------------------------------------------------------------
class ARAG_FatePhaseDef
{
	string m_sDriver = "net";		//!< net | pose | limp
	string m_sMotion = "random";	//!< pose driver: a pose / anim / sequence name, "random" or "keep"
	float m_fDurMin = 1.0;
	float m_fDurMax = 1.0;
	float m_fStrength = 1.0;		//!< at the end of the phase (ramped from where the last phase left it)
	string m_sBlend = "";			//!< net driver: a pose / anim blended over the net for this phase ("" = none)
	float m_fBlendW = 0.3;

	float Dur()
	{
		return Math.RandomFloat(m_fDurMin, Math.Max(m_fDurMin, m_fDurMax + 0.001));
	}

	float DurMean()
	{
		return 0.5 * (m_fDurMin + Math.Max(m_fDurMin, m_fDurMax));
	}

	string Line(string fate)
	{
		return string.Format("phase|fate=%1|driver=%2|motion=%3|dur=%4|dur_max=%5|str=%6|blend=%7|blend_w=%8", fate, m_sDriver, m_sMotion, m_fDurMin, m_fDurMax, m_fStrength, m_sBlend, m_fBlendW);
	}

	void Set(string k, string v)
	{
		switch (k)
		{
			case "driver": m_sDriver = v; break;
			case "motion": m_sMotion = v; break;
			case "dur": m_fDurMin = v.ToFloat(); break;
			case "dur_max": m_fDurMax = v.ToFloat(); break;
			case "str": m_fStrength = v.ToFloat(); break;
			case "blend": m_sBlend = v; break;
			case "blend_w": m_fBlendW = v.ToFloat(); break;
		}
	}

	string Dura()
	{
		float a = Math.Round(m_fDurMin * 100) * 0.01;
		float b = Math.Round(Math.Max(m_fDurMin, m_fDurMax) * 100) * 0.01;
		if (b - a < 0.005)
			return a.ToString() + " s";
		return a.ToString() + "-" + b.ToString() + " s";
	}

	string Summary()
	{
		if (m_sDriver == "limp")
			return "limp";
		string s = m_sDriver;
		if (m_sDriver == "pose")
			s += " " + m_sMotion;
		s += " " + Dura() + " -> " + (Math.Round(m_fStrength * 100) * 0.01).ToString();
		if (m_sDriver == "net" && m_sBlend.Length() > 0)
			s += string.Format(" (+%1 x%2)", m_sBlend, m_fBlendW);
		return s;
	}

	ARAG_FatePhaseDef Copy()
	{
		ARAG_FatePhaseDef c = new ARAG_FatePhaseDef();
		c.m_sDriver = m_sDriver;
		c.m_sMotion = m_sMotion;
		c.m_fDurMin = m_fDurMin;
		c.m_fDurMax = m_fDurMax;
		c.m_fStrength = m_fStrength;
		c.m_sBlend = m_sBlend;
		c.m_fBlendW = m_fBlendW;
		return c;
	}
}

class ARAG_FateDef
{
	string m_sName = "fate";
	string m_sGoal = "inherit";		//!< the net's velocity target: inherit | zero | fade
	float m_fGoalHold = 0;			//!< fade: s at the inherited target first
	float m_fGoalFade = 1.5;		//!< fade: s to ease it to 0
	ref array<ref ARAG_FatePhaseDef> m_aPhases = {};
	// old-format fields (read, turned into phases by Legacy)
	protected string m_sOldDriver = "";
	protected string m_sOldPoses = "random";
	protected float m_fOldHold = 1;
	protected float m_fOldFadeMin = 3;
	protected float m_fOldFadeMax = 3;
	protected string m_sOldBlend = "";
	protected float m_fOldBlendW = 0.3;

	ARAG_FatePhaseDef AddPhase(string driver, string motion, float durMin, float durMax, float strength)
	{
		ARAG_FatePhaseDef p = new ARAG_FatePhaseDef();
		p.m_sDriver = driver;
		p.m_sMotion = motion;
		p.m_fDurMin = durMin;
		p.m_fDurMax = durMax;
		p.m_fStrength = strength;
		m_aPhases.Insert(p);
		return p;
	}

	bool UsesNet()
	{
		foreach (ARAG_FatePhaseDef p : m_aPhases)
		{
			if (p.m_sDriver == "net")
				return true;
		}
		return false;
	}

	//! the net's velocity target, one line
	string GoalText()
	{
		if (m_sGoal == "zero")
			return "velocity target 0 (stand)";
		if (m_sGoal == "fade")
			return string.Format("velocity target: his own, held %1 s, eased to 0 over %2 s", Math.Round(m_fGoalHold * 100) * 0.01, Math.Round(m_fGoalFade * 100) * 0.01);
		return "velocity target: his own (inherited)";
	}

	//! what it starts with (the log, the browse list)
	string First()
	{
		if (m_aPhases.IsEmpty())
			return "limp";
		return m_aPhases[0].m_sDriver;
	}

	float Length()
	{
		float t = 0;
		foreach (ARAG_FatePhaseDef p : m_aPhases)
			t += p.DurMean();
		return t;
	}

	string Summary()
	{
		string s = m_sName + ":";
		if (m_aPhases.IsEmpty())
			return s + " limp";
		foreach (int i, ARAG_FatePhaseDef p : m_aPhases)
		{
			if (i > 0)
				s += "  |";
			s += " " + p.Summary();
		}
		return s;
	}

	void SetOld(string k, string v)
	{
		switch (k)
		{
			case "name": m_sName = v; break;
			case "goal": m_sGoal = v; break;
			case "goal_hold": m_fGoalHold = v.ToFloat(); break;
			case "goal_fade": m_fGoalFade = v.ToFloat(); break;
			case "driver": m_sOldDriver = v; break;
			case "poses": m_sOldPoses = v; break;
			case "hold": m_fOldHold = v.ToFloat(); break;
			case "fade_min": m_fOldFadeMin = v.ToFloat(); break;
			case "fade_max": m_fOldFadeMax = v.ToFloat(); break;
			case "blend": m_sOldBlend = v; break;
			case "blend_w": m_fOldBlendW = v.ToFloat(); break;
		}
	}

	//! an old-format fate (no phase lines): hold, then fade
	void Legacy()
	{
		if (!m_aPhases.IsEmpty() || m_sOldDriver.Length() == 0)
			return;
		if (m_sOldDriver == "limp")
		{
			AddPhase("limp", "", 0, 0, 0);
			return;
		}
		string motion = m_sOldPoses;
		if (motion.Length() == 0)
			motion = "random";
		if (m_fOldHold > 0)
		{
			ARAG_FatePhaseDef h = AddPhase(m_sOldDriver, motion, m_fOldHold, m_fOldHold, 1);
			h.m_sBlend = m_sOldBlend;
			h.m_fBlendW = m_fOldBlendW;
			motion = "keep";
		}
		AddPhase(m_sOldDriver, motion, m_fOldFadeMin, m_fOldFadeMax, 0);
	}

	ARAG_FateDef Copy(string name)
	{
		ARAG_FateDef c = new ARAG_FateDef();
		c.m_sName = name;
		c.m_sGoal = m_sGoal;
		c.m_fGoalHold = m_fGoalHold;
		c.m_fGoalFade = m_fGoalFade;
		foreach (ARAG_FatePhaseDef p : m_aPhases)
			c.m_aPhases.Insert(p.Copy());
		return c;
	}
}

class ARAG_FateRule
{
	string m_sState = "killed";	//!< killed | incap
	string m_sCause = "any";	//!< bullet | blast | melee | other | any
	string m_sZone = "any";		//!< head | chest | stomach | arms | legs | none | any    //Maybe convert to enum? Include neck? That way we can define in one spot
	string m_sTrained = "any";	//!< yes | no | any  (on his feet in a state the net knows, and a net free)
	ref array<string> m_aFates = {};
	ref array<float> m_aWeights = {};

	bool Matches(string state, string cause, string zone, string trained)
	{
		return m_sState == state && (m_sCause == "any" || m_sCause == cause) && (m_sZone == "any" || m_sZone == zone)
			&& (m_sTrained == "any" || m_sTrained == trained);
	}

	string Inputs()
	{
		return string.Format("%1 | cause %2 | zone %3 | trained %4", m_sState, m_sCause, m_sZone, m_sTrained);
	}

	float Total()
	{
		float t = 0;
		foreach (float w : m_aWeights)
			t += w;
		return t;
	}

	int Pct(int i)
	{
		return Math.Round(m_aWeights[i] / Math.Max(Total(), 1e-6) * 100);
	}

	string Odds()
	{
		string s = "";
		for (int i = 0; i < m_aFates.Count(); i++)
		{
			if (i > 0)
				s += "  ";
			s += m_aFates[i] + " " + Pct(i).ToString() + "%";
		}
		return s;
	}

	string Line()
	{
		string f = "";
		for (int i = 0; i < m_aFates.Count(); i++)
		{
			if (i > 0)
				f += ",";
			f += m_aFates[i] + ":" + m_aWeights[i].ToString();
		}
		return string.Format("rule|state=%1|cause=%2|zone=%3|trained=%4|fates=%5", m_sState, m_sCause, m_sZone, m_sTrained, f);
	}
}

class ARAG_FateTable
{
	static const string FILE = "$profile:ARAG_Fates.txt";
	static const ref array<string> STATES = {"killed", "incap"};
	static const ref array<string> CAUSES = {"any", "bullet", "blast", "melee", "other"};
	static const ref array<string> ZONES = {"any", "head", "chest", "stomach", "arms", "legs", "none"};
	static const ref array<string> TRAINED = {"any", "yes", "no"};
	static const ref array<string> DRIVERS = {"net", "pose", "limp"};
	static const ref array<string> GOALS = {"inherit", "zero", "fade"};

	ref array<ref ARAG_FateDef> m_aFates = {};
	ref array<ref ARAG_FateRule> m_aRules = {};
	string m_sSource = "built-in defaults";
	protected static ref ARAG_FateTable s_Table;

	//! the table in use (loaded once: profile copy, else the addon's, else the built-in defaults)
	static ARAG_FateTable Get()
	{
		if (!s_Table)
		{
			s_Table = new ARAG_FateTable();
			if (!s_Table.Load(ARAG_RagdollSettings.Resolve(FILE)))
				s_Table.Defaults();
		}
		return s_Table;
	}

	static void Reload()
	{
		s_Table = null;
	}

	// -- inputs from the game ------------------------------------------------------------------------
	static string ZoneOf(int zone)
	{
		switch (zone)
		{
			case ECharacterHitZoneGroup.HEAD: return "head";
			case ECharacterHitZoneGroup.UPPERTORSO: return "chest";
			case ECharacterHitZoneGroup.LOWERTORSO: return "stomach";
			case ECharacterHitZoneGroup.LEFTARM: return "arms";
			case ECharacterHitZoneGroup.RIGHTARM: return "arms";
			case ECharacterHitZoneGroup.LEFTLEG: return "legs";
			case ECharacterHitZoneGroup.RIGHTLEG: return "legs";
		}
		return "none";
	}

	static string CauseOf(int kind)
	{
		switch (kind)
		{
			case ARAG_Hits.KIND_BULLET: return "bullet";
			case ARAG_Hits.KIND_BLAST: return "blast";
			case ARAG_Hits.KIND_MELEE: return "melee";
		}
		return "other";
	}

	// -- lookup ----------------------------------------------------------------------------------------
	ARAG_FateRule Match(string state, string cause, string zone, string trained)
	{
		foreach (ARAG_FateRule r : m_aRules)
		{
			if (r.Matches(state, cause, zone, trained))
				return r;
		}
		return null;
	}

	ARAG_FateDef Find(string name)
	{
		foreach (ARAG_FateDef d : m_aFates)
		{
			if (d.m_sName == name)
				return d;
		}
		return null;
	}

	//! a fate for these inputs, drawn by the matching rule's weights (null: no rule matches)
	ARAG_FateDef Pick(string state, string cause, string zone, string trained, out ARAG_FateRule rule)
	{
		rule = Match(state, cause, zone, trained);
		if (!rule || rule.m_aFates.IsEmpty())
			return null;
		float x = Math.RandomFloat(0, Math.Max(rule.Total(), 1e-6)+0.001);
		for (int i = 0; i < rule.m_aFates.Count(); i++)
		{
			x -= rule.m_aWeights[i];
			if (x <= 0)
				return Find(rule.m_aFates[i]);
		}
		return Find(rule.m_aFates[rule.m_aFates.Count() - 1]);
	}

	//! a fate renamed: the rules follow
	void RenameFate(string from, string to)
	{
		foreach (ARAG_FateRule r : m_aRules)
		{
			for (int i = 0; i < r.m_aFates.Count(); i++)
			{
				if (r.m_aFates[i] == from)
					r.m_aFates[i] = to;
			}
		}
	}

	//! a pose / anim / sequence renamed: the phases follow
	void RenameMotion(string from, string to)
	{
		foreach (ARAG_FateDef d : m_aFates)
		{
			foreach (ARAG_FatePhaseDef p : d.m_aPhases)
			{
				if (p.m_sMotion == from)
					p.m_sMotion = to;
				if (p.m_sBlend == from)
					p.m_sBlend = to;
			}
		}
	}

	// -- defaults = the rules before the table -----------------------------------------------------------
	protected ARAG_FateDef Def(string name)
	{
		ARAG_FateDef d = new ARAG_FateDef();
		d.m_sName = name;
		m_aFates.Insert(d);
		return d;
	}

	protected ARAG_FateRule Rule(string state, string cause, string zone, string trained)
	{
		ARAG_FateRule r = new ARAG_FateRule();
		r.m_sState = state;
		r.m_sCause = cause;
		r.m_sZone = zone;
		r.m_sTrained = trained;
		m_aRules.Insert(r);
		return r;
	}

	static void AddFate(ARAG_FateRule r, string fate, float w)
	{
		r.m_aFates.Insert(fate);
		r.m_aWeights.Insert(w);
	}

	void Defaults()
	{
		m_aFates.Clear();
		m_aRules.Clear();
		m_sSource = "built-in defaults";
		Def("limp").AddPhase("limp", "", 0, 0, 0);
		Def("killed_pose").AddPhase("pose", "random", 0.05, 0.2, 0);
		ARAG_FateDef n = Def("incap_net");
		n.AddPhase("net", "", 1.5, 1.5, 1);
		n.AddPhase("net", "", 4, 4, 0);
		ARAG_FateDef p = Def("incap_pose");
		p.AddPhase("pose", "random", 1, 1, 1);
		p.AddPhase("pose", "keep", 3.5, 3.5, 0);
		AddFate(Rule("killed", "blast", "any", "any"), "limp", 100);
		AddFate(Rule("killed", "any", "any", "any"), "killed_pose", 100);
		ARAG_FateRule r = Rule("incap", "any", "any", "yes");
		AddFate(r, "incap_net", 75);
		AddFate(r, "incap_pose", 25);
		AddFate(Rule("incap", "any", "any", "no"), "incap_pose", 100);
	}

	// -- file ------------------------------------------------------------------------------------------
	protected static void KeyVals(array<string> parts, map<string, string> kv)
	{
		for (int i = 1; i < parts.Count(); i++)
		{
			int eq = parts[i].IndexOf("=");
			if (eq > 0)
				kv.Set(parts[i].Substring(0, eq), parts[i].Substring(eq + 1, parts[i].Length() - eq - 1));
		}
	}

	bool Load(string path)
	{
		if (!FileIO.FileExists(path))
			return false;
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		m_aFates.Clear();
		m_aRules.Clear();
		string line;
		while (f.ReadLine(line) >= 0)
		{
			line = line.Trim();
			if (line.Length() == 0 || line.StartsWith("#"))
				continue;
			array<string> parts = {};
			line.Split("|", parts, false);
			map<string, string> kv = new map<string, string>();
			KeyVals(parts, kv);
			if (parts[0] == "fate")
			{
				ARAG_FateDef d = new ARAG_FateDef();
				for (int i = 0; i < kv.Count(); i++)
					d.SetOld(kv.GetKey(i), kv.GetElement(i));
				m_aFates.Insert(d);
			}
			else if (parts[0] == "phase")
			{
				ARAG_FateDef owner = Find(kv.Get("fate"));
				if (!owner)
					continue;
				ARAG_FatePhaseDef ph = new ARAG_FatePhaseDef();
				for (int j = 0; j < kv.Count(); j++)
					ph.Set(kv.GetKey(j), kv.GetElement(j));
				owner.m_aPhases.Insert(ph);
			}
			else if (parts[0] == "rule")
			{
				ARAG_FateRule r = new ARAG_FateRule();
				r.m_sState = kv.Get("state");
				r.m_sCause = kv.Get("cause");
				r.m_sZone = kv.Get("zone");
				r.m_sTrained = kv.Get("trained");
				array<string> fw = {};
				kv.Get("fates").Split(",", fw, true);
				foreach (string one : fw)
				{
					int c = one.IndexOf(":");
					if (c > 0)
						AddFate(r, one.Substring(0, c), one.Substring(c + 1, one.Length() - c - 1).ToFloat());
				}
				m_aRules.Insert(r);
			}
		}
		f.Close();
		foreach (ARAG_FateDef ld : m_aFates)
			ld.Legacy();
		m_sSource = path;
		return !m_aRules.IsEmpty();
	}

	bool Save(string path = FILE)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return false;
		f.WriteLine("# Active Ragdoll fate table (director FATE DESIGN). Fates are timelines of phases. Rules: the FIRST match wins.");
		foreach (ARAG_FateDef d : m_aFates)
		{
			f.WriteLine(string.Format("fate|name=%1|goal=%2|goal_hold=%3|goal_fade=%4", d.m_sName, d.m_sGoal, d.m_fGoalHold, d.m_fGoalFade));
			foreach (ARAG_FatePhaseDef p : d.m_aPhases)
				f.WriteLine(p.Line(d.m_sName));
		}
		foreach (ARAG_FateRule r : m_aRules)
			f.WriteLine(r.Line());
		f.Close();
		return true;
	}
}
