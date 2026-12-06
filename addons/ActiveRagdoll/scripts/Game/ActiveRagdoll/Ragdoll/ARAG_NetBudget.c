//------------------------------------------------------------------------------------------------
//! Keeps many deaths at once from overwhelming the frame:
//!  - NETS: at most s_iMaxNets ragdolls run the net. A newcomer over the limit first hurries a STALE one
//!    (still for a while) on to its fade; if none is stale, the newcomer goes without the net (fetal, flop).
//!  - RUNNING: at most s_iMaxOurs of the game's take-overs (managed ones) are awake at once. Limp, still bodies
//!    SLEEP (frozen, no cost) and wake when hit or when something moving comes close - only if there is room.
//!    When full, a newcomer (or a sleeper waking) gets room by PRIORITY (ARAG_RagdollManager.Priority: killed by
//!    us > near us > the rest): still limp ones sleep first, then the least important running one of a WORSE
//!    tier is BUMPED: it goes LIMP and stays ours (no net, no fate) - the game's ragdoll can't start from our
//!    pose, so a hand-back mid-fall jumped. Bumped ones are off the cap; at most s_iMaxLimp of them awake (the
//!    oldest lying ones sleep first). Else the newcomer goes to the game's ragdoll (a sleeper stays asleep).
//!    Tests (not managed) do not count.
//!    NEW OVER OLD: before the tier rule, a NEWCOMER bumps a STALE one (ours for over s_fStale s), whatever its
//!    tier: the least important stale one, then the oldest. A sleeper waking does not (it is old itself).
//! Numbers are first guesses - profile later.
//------------------------------------------------------------------------------------------------
class ARAG_NetBudget
{
	static int s_iMaxNets = 4;
	static float s_fStale = 1.0;		//!< s: ours for longer than this = stale, a newcomer may bump it
	static int s_iMaxOurs = 3;
	static int s_iMaxLimp = 8;		//!< bumped (limp) ones awake at once, beyond the cap		//!< at most this many of OUR (managed) ragdolls running at once; the rest -> vanilla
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

	//! managed ones running (awake, or taking over), self not counted
	static int Running(ARAG_RagdollEntity self = null)
	{
		Clean();
		int n = 0;
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (r != self && r.m_bManaged && r.Runs() && !r.m_bBumped)
				n++;
		}
		return n;
	}

	//! bumped (limp) ones awake, self not counted
	static int Limp(ARAG_RagdollEntity self = null)
	{
		Clean();
		int n = 0;
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (r != self && r.m_bManaged && r.Runs() && r.m_bBumped)
				n++;
		}
		return n;
	}

	//! over s_iMaxLimp limp ones: the oldest lying ones sleep (self not counted, and not put to sleep)
	static void TrimLimp(ARAG_RagdollEntity self, int room)
	{
		while (Limp(self) > s_iMaxLimp - room)
		{
			ARAG_RagdollEntity old;
			foreach (ARAG_RagdollEntity r : s_aRags)
			{
				if (r == self || !r.m_bManaged || !r.Runs() || !r.m_bBumped || !r.Supported())
					continue;
				if (!old || r.Age() > old.Age())
					old = r;
			}
			if (!old)
				return;
			old.Doze();
		}
	}

	//! a bumped sleeper may wake? (room among the limp ones)
	static bool LimpRoom(ARAG_RagdollEntity self, out string why)
	{
		why = "";
		TrimLimp(self, 1);
		if (Limp(self) < s_iMaxLimp)
			return true;
		why = string.Format("%1 limp ones awake, none lying to put to sleep", Limp(self));
		return false;
	}

	//! bump: limp, off the cap
	protected static bool Bump(ARAG_RagdollEntity r, string why)
	{
		if (!r.GoLimp(why))
			return false;
		TrimLimp(r, 0);
		return true;
	}

	//! room for one more running one of priority prio (lower = more important)? Makes it if it can. self: a
	//! sleeper that wants to wake (null: a newcomer)
	static bool MakeRoom(float prio, ARAG_RagdollEntity self, out string why)
	{
		why = "";
		if (Running(self) < s_iMaxOurs)
			return true;
		// the still limp ones sleep first (costs nothing to see)
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (r != self && r.m_bManaged && r.Runs() && !r.RunsNet() && r.StillFor() > 0.3 && r.Supported())
				r.Doze();
		}
		if (Running(self) < s_iMaxOurs)
			return true;
		// NEW OVER OLD: a newcomer bumps a stale one (least important, then oldest)
		if (!self)
		{
			ARAG_RagdollEntity stale;
			float sp = -1;
			float sa = -1;
			foreach (ARAG_RagdollEntity r : s_aRags)
			{
				if (!r.m_bManaged || !r.Runs() || !r.CanBump() || r.Age() < s_fStale)
					continue;
				int rt = ARAG_RagdollManager.Tier(r.m_fPriority);
				int st = ARAG_RagdollManager.Tier(sp);
				if (!stale || rt > st || (rt == st && r.Age() > sa))
				{
					stale = r;
					sp = r.m_fPriority;
					sa = r.Age();
				}
			}
			if (stale && Bump(stale, string.Format("stale (ours %1 s) - bumped for a new one", Math.Round(sa * 10) * 0.1)))
			{
				ARAG_Log.L(string.Format("[ActiveRagdoll][manager] full (%1 running): stale %2 (%3 s) gone limp for a new one",
					s_iMaxOurs, stale.m_sPriority, Math.Round(sa * 10) * 0.1), LogLevel.WARNING);
				return true;
			}
		}
		// BUMP the least important running one of a worse TIER: limp, stays ours
		int tier = ARAG_RagdollManager.Tier(prio);
		ARAG_RagdollEntity worst;
		float wp = -1;
		foreach (ARAG_RagdollEntity r : s_aRags)
		{
			if (r == self || !r.m_bManaged || !r.Runs() || !r.CanBump())
				continue;
			if (ARAG_RagdollManager.Tier(r.m_fPriority) > tier && r.m_fPriority > wp)
			{
				wp = r.m_fPriority;
				worst = r;
			}
		}
		if (worst && Bump(worst, string.Format("bumped for a more important one (%1 < %2)", Math.Round(prio), Math.Round(wp))))
		{
			ARAG_Log.L(string.Format("[ActiveRagdoll][manager] full (%1 running): %2 gone limp for a more important one",
				s_iMaxOurs, worst.m_sPriority), LogLevel.WARNING);
			return true;
		}
		why = string.Format("%1 of ours running, none less important that can be let go", Running(self));
		return false;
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

	static string Summary()
	{
		return string.Format("%1 ragdolls, %2 awake, %3 of %4 game ones running, %5 limp (bumped), %6 nets", s_aRags.Count(), Awake(), Running(), s_iMaxOurs, Limp(), NetsRunning());
	}
}
