//------------------------------------------------------------------------------------------------
//! Keeps many deaths at once from overwhelming the frame:
//!  - NETS: at most s_iMaxNets ragdolls run the net. A newcomer over the limit first hurries a STALE one
//!    (still for a while) on to its fade; if none is stale, the newcomer goes without the net (fetal, flop).
//!  - SOLVERS: at most s_iMaxActive ragdolls step our solver. Limp, still bodies SLEEP (frozen, no cost) and
//!    wake when hit or when something moving comes close. Over s_iMaxTakeOvers awake ones, new deaths are left
//!    to the game's own ragdoll.
//! Numbers are first guesses - profile later.
//------------------------------------------------------------------------------------------------
class ARAG_NetBudget
{
	static int s_iMaxNets = 4;
	static int s_iMaxActive = 10;
	static int s_iMaxTakeOvers = 16;
	static float s_fStillSpeed = 0.08;	//!< m/s: every link slower than this = still
	static float s_fStaleNet = 1.5;		//!< s still with the net = stale
	static float s_fSleepAfter = 1.0;	//!< s still and limp = asleep

	protected static ref array<ARAG_RagdollEntity> s_aRags = {};

	static void Register(ARAG_RagdollEntity rag)
	{
		Clean();
		if (!s_aRags.Contains(rag))
			s_aRags.Insert(rag);
	}

	static void Unregister(ARAG_RagdollEntity rag)
	{
		s_aRags.RemoveItem(rag);
	}

	protected static void Clean()
	{
		for (int i = s_aRags.Count() - 1; i >= 0; i--)
		{
			if (!s_aRags[i] || s_aRags[i].IsGone())
				s_aRags.Remove(i);
		}
	}

	static int NetsRunning()
	{
		Clean();
		int n = 0;
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (r.RunsNet())
				n++;
		}
		return n;
	}

	static int Awake()
	{
		Clean();
		int n = 0;
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (!r.IsAsleep())
				n++;
		}
		return n;
	}

	//! may this newcomer run the net? (hurries a stale one along if the budget is full)
	static bool TryNet(ARAG_RagdollEntity rag)
	{
		if (NetsRunning() < s_iMaxNets)
			return true;
		ARAG_RagdollEntity stalest;
		float st = 0;
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (r != rag && r.RunsNet() && r.StillFor() > st)
			{
				st = r.StillFor();
				stalest = r;
			}
		}
		if (stalest && st > 0.5)
			stalest.HurryFate();
		return false;
	}

	//! a new death: ours, or left to the game's ragdoll (too many awake already)
	static bool CanTakeOver()
	{
		if (Awake() < s_iMaxActive)
			return true;
		// put the stillest limp ones to sleep first
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (!r.IsAsleep() && !r.RunsNet() && r.StillFor() > 0.3 && r.Supported())
				r.Doze();
		}
		return Awake() < s_iMaxTakeOvers;
	}

	static string Summary()
	{
		return string.Format("%1 ragdolls, %2 awake, %3 nets", s_aRags.Count(), Awake(), NetsRunning());
	}
}
