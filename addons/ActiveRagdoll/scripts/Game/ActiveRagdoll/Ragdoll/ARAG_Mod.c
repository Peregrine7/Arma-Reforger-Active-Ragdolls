//------------------------------------------------------------------------------------------------
//! THE MOD: starts in every mission (vanilla ones too) - the first character of a new world starts it
//! (ARAG_CharacterHook -> ARAG_KnockWatch.Add -> Started). Nothing has to be placed in the world.
//! PLAYER SETTINGS (the game's Options menu, "Active Ragdoll" tab: ARAG_SettingsSubMenu), kept in
//! $profile:ActiveRagdoll_settings.txt as "key = value" lines:
//!   maxRagdolls  our ragdolls running at once (0 = off: every character gets the game's own ragdoll)
//! A dev TEST DIRECTOR in the world (ActiveRagdollDev) overrides them with its own attributes.
//------------------------------------------------------------------------------------------------
class ARAG_Mod
{
	static const string SETTINGS_FILE = "$profile:ActiveRagdoll_settings.txt";
	static const int MAX_RAGDOLLS_DEFAULT = 3;
	static const int MAX_RAGDOLLS_LIMIT = 10;

	static IEntity s_Director;		//!< the dev test director, while one is in the world (it owns the settings)
	protected static BaseWorld s_World;
	protected static bool s_bLoaded;
	protected static int s_iMaxRagdolls = MAX_RAGDOLLS_DEFAULT;

	//! a character of this world was just made: a new world = a new mission, start the mod for it
	static void Started(BaseWorld world)
	{
		if (!world || world == s_World)
			return;
		s_World = world;
		Load();
		Apply();
		string who = "";
		if (s_Director)
			who = " (the test director's settings win)";
		ARAG_Log.L(string.Format("[ActiveRagdoll] started: up to %1 of ours at once%2", s_iMaxRagdolls, who), LogLevel.NORMAL);
	}

	static int MaxRagdolls()
	{
		Load();
		return s_iMaxRagdolls;
	}

	//! the Options menu changed it: in effect at once (saved when the tab is left, or now)
	static void SetMaxRagdolls(int n, bool save = true)
	{
		Load();
		s_iMaxRagdolls = Math.ClampInt(n, 0, MAX_RAGDOLLS_LIMIT);
		Apply();
		if (save)
			Save();
	}

	//! the player's settings into the mod (not while a test director owns them)
	protected static void Apply()
	{
		if (s_Director)
			return;
		ARAG_NetBudget.s_iMaxOurs = s_iMaxRagdolls;
		ARAG_RagdollSettings.s_bReplaceVanilla = s_iMaxRagdolls > 0;
	}

	protected static void Load()
	{
		if (s_bLoaded)
			return;
		s_bLoaded = true;
		if (!FileIO.FileExists(SETTINGS_FILE))
			return;
		FileHandle f = FileIO.OpenFile(SETTINGS_FILE, FileMode.READ);
		if (!f)
			return;
		string line;
		while (f.ReadLine(line) >= 0)
		{
			line = line.Trim();
			if (line.Length() == 0 || line.StartsWith("#"))
				continue;
			int eq = line.IndexOf("=");
			if (eq < 0)
				continue;
			string key = line.Substring(0, eq).Trim();
			string val = line.Substring(eq + 1, line.Length() - eq - 1).Trim();
			if (key == "maxRagdolls")
				s_iMaxRagdolls = Math.ClampInt(val.ToInt(), 0, MAX_RAGDOLLS_LIMIT);
		}
		f.Close();
	}

	static void Save()
	{
		Load();	// never write the default over a file not read yet
		FileHandle f = FileIO.OpenFile(SETTINGS_FILE, FileMode.WRITE);
		if (!f)
			return;
		f.WriteLine("# Active Ragdoll settings (the game's Options menu, Active Ragdoll tab)");
		f.WriteLine(string.Format("maxRagdolls = %1", s_iMaxRagdolls));
		f.Close();
	}
}
