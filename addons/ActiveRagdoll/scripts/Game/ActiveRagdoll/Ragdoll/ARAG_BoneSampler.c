//------------------------------------------------------------------------------------------------
//! PRESAMPLED BONE VELOCITIES: our ragdoll starts with each joint's motion, not only his overall velocity -
//! WITHOUT delaying the take-over. The take-over freezes his animation at once (any animated frame after it lets
//! the game's own ragdoll start, and that one does not switch off again), so the motion is measured BEFORE it:
//! every frame (ARAG_KnockWatch.Tick) the bones of the characters most likely to be taken over are sampled -
//!  - everyone hit in the last HIT_WATCH s (ARAG_Hits), and
//!  - the NEAR_MAX nearest living characters within NEAR_M of us.
//! At the take-over Take() adds his current pose (the one frozen) and gives each bone's velocity over the last
//! WIN samples. No fresh history (just came near, a frame hitch): false - the caller keeps his overall velocity.
//------------------------------------------------------------------------------------------------
class ARAG_BoneTrack
{
	IEntity m_Char;
	ref array<int> m_aIdx = {};			//!< bone indices (BONES order), looked up once
	ref array<vector> m_aHist = {};		//!< RING rings of bone positions (world)
	ref array<float> m_aT = {};			//!< their times (s)
	int m_iN;							//!< samples stored so far
	float m_fUntil;						//!< hit: sampled until then whatever the distance
	bool m_bSeen;						//!< chosen in this tick
}

class ARAG_BoneSampler
{
	static const int WIN = 4;				//!< samples a velocity is measured over (one frame's difference jumps)
	static const int RING = 14;				//!< samples kept (~0.2 s): enough to look back past an impact
	static const float IMPACT_DECEL = 30;	//!< m/s^2 (3 g): his speed falling faster than this = an impact the game resolved
	static const float IMPACT_DV = 2;		//!< m/s: ...by at least this much
	static const float IMPACT_LOOK = 0.25;	//!< s: how far back the speed before an impact is looked for
	static const float MAX_AGE = 0.15;		//!< s: the newest sample before the take-over must be this fresh
	static const float HIT_WATCH = 3.0;		//!< s a hit character is sampled for
	static float s_fNearM = 40;			//!< m: characters this close to us are presampled
	static int s_iNearMax = 8;				//!< at most this many of them (the nearest)
	static ref array<string> BONES = {"Hips", "Spine1", "Spine3", "Spine5", "Neck1", "Head",
		"LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftLeg", "LeftKnee", "LeftFoot", "LeftToe",
		"RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightLeg", "RightKnee", "RightFoot", "RightToe"};

	protected static ref map<IEntity, ref ARAG_BoneTrack> s_mTracks;

	//! a hit on him (he may go down next): sample him for a while
	static void Watch(IEntity ch)
	{
		if (!ch)
			return;
		ARAG_BoneTrack t = Track(ch);
		t.m_fUntil = ARAG_Hits.Now() + HIT_WATCH;
	}

	protected static ARAG_BoneTrack Track(IEntity ch)
	{
		if (!s_mTracks)
			s_mTracks = new map<IEntity, ref ARAG_BoneTrack>();
		ARAG_BoneTrack t = s_mTracks.Get(ch);
		if (!t)
		{
			t = new ARAG_BoneTrack();
			t.m_Char = ch;
			s_mTracks.Set(ch, t);
		}
		return t;
	}

	//! once a frame, over every character (ARAG_KnockWatch's list): choose who is sampled, sample them
	static void Tick(array<IEntity> chars)
	{
		if (ARAG_NetBudget.s_iMaxOurs <= 0)
		{
			s_mTracks = null;	// the mod is off: nothing to keep
			return;
		}
		float now = ARAG_Hits.Now();
		vector us;
		bool haveUs = ARAG_RagdollManager.Us(us);
		// the nearest living characters not ours yet
		array<IEntity> nearC = {};
		array<float> nearD = {};
		foreach (IEntity ch : chars)
		{
			if (!ch || !Alive(ch) || ARAG_RagdollEntity.FindFor(ch))
				continue;
			float d = 1e9;
			if (haveUs)
				d = vector.Distance(us, ch.GetOrigin());
			if (d < s_fNearM)
			{
				nearC.Insert(ch);
				nearD.Insert(d);
			}
		}
		array<IEntity> pick = {};
		for (int p = 0; p < s_iNearMax && nearC.Count() > 0; p++)
		{
			int best = 0;
			for (int i = 1; i < nearC.Count(); i++)
			{
				if (nearD[i] < nearD[best])
					best = i;
			}
			pick.Insert(nearC[best]);
			nearC.Remove(best);
			nearD.Remove(best);
		}
		if (s_mTracks)
		{
			foreach (IEntity k, ARAG_BoneTrack t0 : s_mTracks)
				t0.m_bSeen = false;
		}
		foreach (IEntity c : pick)
			Track(c).m_bSeen = true;
		if (!s_mTracks)
			return;
		// sample the chosen (near or recently hit), drop the rest (their history would be stale)
		array<IEntity> drop = {};
		foreach (IEntity k2, ARAG_BoneTrack t : s_mTracks)
		{
			// a take-over in progress keeps being sampled (dead or not) until his animation is frozen
			bool pending = k2 && ARAG_RagdollEntity.IsPendingFor(k2);
			if (!k2 || (!pending && ((!t.m_bSeen && now > t.m_fUntil) || !Alive(k2) || ARAG_RagdollEntity.FindFor(k2))))
			{
				drop.Insert(k2);
				continue;
			}
			Sample(t, now);
		}
		foreach (IEntity d2 : drop)
			s_mTracks.Remove(d2);
	}

	protected static bool Alive(IEntity ch)
	{
		SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(ch);
		return sc && sc.GetCharacterController() && sc.GetCharacterController().GetLifeState() == ECharacterLifeState.ALIVE;
	}

	//! one sample of his bones now; skipped when his animation has not moved them since the last one (then the
	//! next real step is measured over the whole time since the last real one)
	protected static void Sample(ARAG_BoneTrack t, float now)
	{
		IEntity ch = t.m_Char;
		Animation a = ch.GetAnimation();
		if (!a)
			return;
		int n = BONES.Count();
		if (t.m_aIdx.Count() != n)
		{
			t.m_aIdx.Clear();
			foreach (string b : BONES)
				t.m_aIdx.Insert(a.GetBoneIndex(b));
			t.m_aHist.Clear();
			for (int h = 0; h < n * RING; h++)
				t.m_aHist.Insert(vector.Zero);
			t.m_aT.Clear();
			for (int w = 0; w < RING; w++)
				t.m_aT.Insert(0);
			t.m_iN = 0;
		}
		vector m[4];
		ch.GetWorldTransform(m);
		array<vector> pos = {};
		float moved = 0;
		int last = (t.m_iN - 1) % RING;
		vector bm[4];
		for (int k = 0; k < n; k++)
		{
			vector p = m[3];
			if (t.m_aIdx[k] >= 0 && a.GetBoneMatrix(t.m_aIdx[k], bm))
			{
				vector lp = bm[3];
				p = m[0] * lp[0] + m[1] * lp[1] + m[2] * lp[2] + m[3];
			}
			pos.Insert(p);
			if (t.m_iN > 0)
				moved = Math.Max(moved, vector.DistanceSq(p, t.m_aHist[last * n + k]));
		}
		if (t.m_iN > 0 && (moved < 1e-10 || now <= t.m_aT[last]))
			return;
		int slot = t.m_iN % RING;
		for (int k2 = 0; k2 < n; k2++)
			t.m_aHist[slot * n + k2] = pos[k2];
		t.m_aT[slot] = now;
		t.m_iN++;
	}

	//! AT THE TAKE-OVER (before his animation is frozen): his current pose as the last sample, then each named
	//! bone's position (now) and velocity (world, over the last WIN samples). span = the time measured over.
	//! False when there is no fresh history - he keeps his overall velocity.
	static string s_sLastImpact;	//!< the last Take's impact note ("" = none) - for the take-over log

	//! a bone's speed over the WIN samples ending at sample number endN (0 if the history does not reach)
	protected static float WindowSpeed(ARAG_BoneTrack t, int endN, int k, int n)
	{
		int firstN = Math.Max(endN - WIN + 1, Math.Max(0, t.m_iN - RING));
		if (firstN >= endN || k < 0)
			return 0;
		int a = firstN % RING;
		int b = endN % RING;
		float dt = t.m_aT[b] - t.m_aT[a];
		if (dt <= 1e-4)
			return 0;
		return vector.Distance(t.m_aHist[b * n + k], t.m_aHist[a * n + k]) / dt;
	}

	static bool Take(IEntity ch, array<string> names, notnull array<vector> pos, notnull array<vector> vel, out float span)
	{
		span = 0;
		s_sLastImpact = "";
		if (!s_mTracks || !ch)
			return false;
		ARAG_BoneTrack t = s_mTracks.Get(ch);
		if (!t || t.m_iN < 1)
			return false;
		float now = ARAG_Hits.Now();
		int n = BONES.Count();
		int prev = (t.m_iN - 1) % RING;
		if (now - t.m_aT[prev] > MAX_AGE)
			return false;		// his history is too old to be his motion now
		Sample(t, now);
		if (t.m_iN < 2)
			return false;
		int newest = (t.m_iN - 1) % RING;
		int hips = BONES.Find("Hips");
		// the velocity window: the last WIN samples...
		int endN = t.m_iN - 1;		// sample numbers (not ring slots)
		int lastN = endN;
		float vNow = WindowSpeed(t, endN, hips, n);
		// ...unless an IMPACT the game already resolved is in the recent history (his controller landed / hit and
		// stopped dead before the damage killed him): then the window before it, and our solver does the impact
		int bestN = -1;
		float bestV = vNow;
		for (int j = endN - 1; j >= 1 && j > t.m_iN - RING + WIN - 1; j--)
		{
			if (t.m_aT[newest] - t.m_aT[j % RING] > IMPACT_LOOK)
				break;
			float vj = WindowSpeed(t, j, hips, n);
			if (vj > bestV)
			{
				bestV = vj;
				bestN = j;
			}
		}
		if (bestN >= 0)
		{
			float dtI = Math.Max(t.m_aT[newest] - t.m_aT[bestN % RING], 1e-3);
			if (bestV - vNow > IMPACT_DV && (bestV - vNow) / dtI > IMPACT_DECEL)
			{
				lastN = bestN;
				s_sLastImpact = string.Format("impact before the take-over: %1 m/s -> %2 m/s in %3 s - starts at the speed before it", bestV, vNow, dtI);
			}
		}
		int lastSlot = lastN % RING;
		int firstN = Math.Max(lastN - WIN + 1, Math.Max(0, t.m_iN - RING));
		int oldest = firstN % RING;
		span = t.m_aT[lastSlot] - t.m_aT[oldest];
		if (span <= 1e-4)
			return false;
		pos.Clear();
		vel.Clear();
		foreach (string name : names)
		{
			int k = BONES.Find(name);
			if (k < 0)
			{
				pos.Insert(ch.GetOrigin());
				vel.Insert(vector.Zero);
				continue;
			}
			pos.Insert(t.m_aHist[newest * n + k]);
			vel.Insert((t.m_aHist[lastSlot * n + k] - t.m_aHist[oldest * n + k]) / span);
		}
		s_mTracks.Remove(ch);	// his: done (he is ours from now)
		return true;
	}
}
