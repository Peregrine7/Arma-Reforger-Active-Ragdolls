//------------------------------------------------------------------------------------------------
//! LOGGING for the ragdoll (ARAG_RagdollSettings.s_iLog, director "Log"):
//!   NONE     nothing at all
//!   LITE     one line per event: take-over, how he goes down, death, wake-up, knockdowns, the director's
//!            settings - and every error
//!   VERBOSE  everything (bodies, joints, muscles, solver traces, hits, sleep, ...)
//------------------------------------------------------------------------------------------------
class ARAG_Log
{
	static const int NONE = 0;
	static const int LITE = 1;
	static const int VERBOSE = 2;

	//! an event line (LITE and VERBOSE)
	static void L(string msg, LogLevel level = LogLevel.NORMAL)
	{
		if (ARAG_RagdollSettings.s_iLog >= LITE)
			Print(msg, level);
	}

	//! a detail line (VERBOSE only; errors also in LITE)
	static void V(string msg, LogLevel level = LogLevel.NORMAL)
	{
		int need = VERBOSE;
		if (level == LogLevel.ERROR || level == LogLevel.FATAL)
			need = LITE;
		if (ARAG_RagdollSettings.s_iLog >= need)
			Print(msg, level);
	}

	static bool Verbose()
	{
		return ARAG_RagdollSettings.s_iLog >= VERBOSE;
	}
}
