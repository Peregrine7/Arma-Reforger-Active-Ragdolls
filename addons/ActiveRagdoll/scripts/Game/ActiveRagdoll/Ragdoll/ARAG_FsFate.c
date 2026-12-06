//------------------------------------------------------------------------------------------------
//! HOW a taken-over character goes down: a timeline of phases, each easing the net's share of the targets,
//! the muscle strength and the pose (ARAG_FsAmpPolicy m_fNetW / m_fStrength / m_iPose) to its end values.
//!  INCAPACITATED, trained state (standing / walking / crouched): the net keeps him up a moment, fades to
//!    the fetal curl while the muscles weaken, then flops.
//!  INCAPACITATED, untrained state (prone, falling, running, swimming...): no net - curls, then flops.
//!  DEAD (much faster): head - limp at once; chest/spine - one kick, then limp; stomach - a quick curl, then
//!    limp; anything else - a moment of the net, then limp. A blast: limp at once.
//! An incapacitated man who then dies switches to the dead timeline from where he is.
//------------------------------------------------------------------------------------------------
class ARAG_FatePhase
{
	float m_fDur;
	float m_fNetW;		//!< at the end of the phase
	float m_fStrength;
	int m_iPose;
	bool m_bNetOff;		//!< the net is not needed in this phase or after it
	// FATE TABLE phases: what drives him from this phase on (ARAG_RagdollEntity.EnterPhase)
	string m_sDriver = "";
	string m_sMotion = "";
	string m_sBlend = "";
	float m_fBlendW;
}

class ARAG_FsFate
{
	static const int INCAP = 0;
	static const int DEAD = 1;

	int m_iState;
	bool m_bTrained;
	bool m_bPose;		//!< a random POSE show instead of the net (its strength follows this timeline)
	int m_iZone;
	int m_iKind = -1;
	string m_sWhy;
	protected ref array<ref ARAG_FatePhase> m_aPh = {};
	protected int m_iPh;
	protected float m_fT;		//!< s into the current phase
	protected float m_fNet0 = 1;	//!< values when the phase began
	protected float m_fStr0 = 1;
	float m_fNetW = 1;
	float m_fStrength = 1;
	int m_iPose;
	bool m_bNetOff;
	// the NET's velocity target (ARAG_FateDef.m_sGoal): x the goal he had at the take-over
	string m_sGoal = "inherit";
	float m_fGoalHold;
	float m_fGoalFade = 1.5;
	protected float m_fGoalT;		//!< s since this fate began

	protected ARAG_FatePhase Add(float dur, float netW, float strength, int pose = 0, bool netOff = false)
	{
		ARAG_FatePhase p = new ARAG_FatePhase();
		p.m_fDur = dur;
		p.m_fNetW = netW;
		p.m_fStrength = strength;
		p.m_iPose = pose;
		p.m_bNetOff = netOff;
		m_aPh.Insert(p);
		return p;
	}

	protected int m_iEntered = -1;

	//! the phase just begun (once per phase), else null - the ragdoll switches driver / motion then
	ARAG_FatePhase Entered()
	{
		if (m_iPh == m_iEntered || m_iPh >= m_aPh.Count())
			return null;
		m_iEntered = m_iPh;
		ARAG_FatePhase p = m_aPh[m_iPh];
		if (p.m_sDriver == "limp")
		{
			m_fStrength = 0;
			m_fStr0 = 0;
		}
		return p;
	}

	//! the phase now (HUD): its index, count, and seconds into it
	string PhaseLine()
	{
		if (m_aPh.IsEmpty())
			return "-";
		if (m_iPh >= m_aPh.Count())
			return string.Format("done (strength %1)", Math.Round(m_fStrength * 100) * 0.01);
		ARAG_FatePhase p = m_aPh[m_iPh];
		string what = p.m_sDriver;
		if (p.m_sDriver == "pose")
			what += " " + p.m_sMotion;
		return string.Format("phase %1/%2 %3, %4 / %5 s, strength %6", m_iPh + 1, m_aPh.Count(), what, Math.Round(m_fT * 10) * 0.1, Math.Round(p.m_fDur * 10) * 0.1, Math.Round(m_fStrength * 100) * 0.01);
	}

	//! net: the net runs for him (trained state and within the budget)
	void Setup(int state, bool net, ARAG_Hit cause)
	{
		m_iState = state;
		m_bTrained = net;
		m_iZone = 0;
		m_iKind = -1;
		if (cause)
		{
			m_iZone = cause.m_iZone;
			m_iKind = cause.m_iKind;
		}
		Rebuild(true);
	}

	//! he was incapacitated and has now died
	void Die(ARAG_Hit cause)
	{
		if (m_iState == DEAD)
			return;
		m_iState = DEAD;
		if (cause)
		{
			m_iZone = cause.m_iZone;
			m_iKind = cause.m_iKind;
		}
		Rebuild(false);
	}

	//! BUMPED (the manager): limp from now on - every phase left is skipped
	void ForceLimp()
	{
		m_iPh = m_aPh.Count();
		ARAG_FatePhase p = Add(0.01, 0, 0, 0, true);
		p.m_sDriver = "limp";
		m_fT = 0;
		m_fNetW = 0;
		m_fStrength = 0;
		m_fNet0 = 0;
		m_fStr0 = 0;
		m_bNetOff = true;
	}

	//! STALE (still for a while): skip what is left of the net's hold
	void Hurry()
	{
		if (m_iPh < m_aPh.Count() && m_aPh[m_iPh].m_fNetW >= 0.99 && m_fNetW >= 0.99)
		{
			m_iPh++;
			m_fT = 0;
			m_fNet0 = m_fNetW;
			m_fStr0 = m_fStrength;
		}
	}

	//! PURE FEATHERSTONE for now: the net keeps running while its strength fades; no net = limp at once.
	//! (The fetal curl / spinal kick poses are parked until they are reworked for our solver.)
	protected void Rebuild(bool fresh)
	{
		m_aPh.Clear();
		m_iPh = 0;
		m_fT = 0;
		m_fNetW = 1;
		m_iPose = 0;
		if (fresh)
			m_fStrength = 1;
		if (m_bPose)
		{
			RebuildPose();
			return;
		}
		bool net = m_bTrained;
		if (!net)
		{
			m_sWhy = "untrained state: pure ragdoll";
			Limp();
			return;
		}
		m_fNet0 = 1;
		m_fStr0 = m_fStrength;
		if (m_iState == INCAP)
		{
			m_sWhy = "incapacitated: net, strength fades, flop";
			Add(1.5, 1, m_fStrength);
			Add(4.0, 1, 0);
			return;
		}
		// DEAD: much faster, by where he was hit
		if (m_iKind == ARAG_Hits.KIND_BLAST || m_iZone == ECharacterHitZoneGroup.HEAD)
		{
			m_sWhy = "dead (" + ARAG_Hits.ZoneName(m_iZone) + " / " + ARAG_Hits.KindName(m_iKind) + "): limp at once";
			Limp();
		}
		else if (m_iZone == ECharacterHitZoneGroup.UPPERTORSO)
		{
			m_sWhy = "dead (chest/spine): strength gone in 0.3 s";
			Add(0.3, 1, 0);
		}
		else if (m_iZone == ECharacterHitZoneGroup.LOWERTORSO)
		{
			m_sWhy = "dead (stomach): strength gone in 0.6 s";
			Add(0.6, 1, 0);
		}
		else
		{
			m_sWhy = "dead (" + ARAG_Hits.ZoneName(m_iZone) + "): a moment of the net, strength gone in 1 s";
			Add(0.3, 1, m_fStrength);
			Add(0.7, 1, 0);
		}
	}

	//! POSE responses: incapacitated - the pose a moment, then fading; killed - fading very quickly
	//! (head / blast still limp at once)
	protected void RebuildPose()
	{
		m_fNet0 = 1;
		m_fStr0 = m_fStrength;
		if (m_iState == INCAP)
		{
			m_sWhy = "incapacitated: a pose, strength fades, flop";
			Add(1.0, 1, m_fStrength);
			Add(3.5, 1, 0);
			return;
		}
		if (m_iKind == ARAG_Hits.KIND_BLAST)
		{
			m_sWhy = "dead (blast): limp at once";
			Limp();
			return;
		}
		float fade = Math.RandomFloat(0.05, 0.2);
		m_sWhy = string.Format("dead (%1): a pose, strength gone in %2 s", ARAG_Hits.ZoneName(m_iZone), Math.Round(fade * 100) * 0.01);
		Add(fade, 1, 0);
	}

	//! the TIMELINE of a FATE TABLE entry: its phases, each ramping the strength to its end value
	void SetupDef(ARAG_FateDef def, float strength)
	{
		m_aPh.Clear();
		m_iPh = 0;
		m_fT = 0;
		m_iPose = 0;
		m_iEntered = -1;
		m_bNetOff = false;
		m_fNetW = 1;
		m_fNet0 = 1;
		m_fStrength = strength;
		m_fStr0 = strength;
		m_bTrained = def.UsesNet();
		m_bPose = def.First() == "pose";
		m_sGoal = def.m_sGoal;
		m_fGoalHold = def.m_fGoalHold;
		m_fGoalFade = def.m_fGoalFade;
		m_fGoalT = 0;
		foreach (ARAG_FatePhaseDef pd : def.m_aPhases)
		{
			float st = pd.m_fStrength;
			if (pd.m_sDriver == "limp")
				st = 0;
			ARAG_FatePhase p = Add(Math.Max(pd.Dur(), 0.01), 1, st, 0, pd.m_sDriver != "net");
			p.m_sDriver = pd.m_sDriver;
			p.m_sMotion = pd.m_sMotion;
			p.m_sBlend = pd.m_sBlend;
			p.m_fBlendW = pd.m_fBlendW;
		}
		if (m_aPh.IsEmpty())
		{
			Limp();
			m_aPh[0].m_sDriver = "limp";
		}
	}

	protected void Limp()
	{
		m_fNetW = 0;
		m_fStrength = 0;
		m_fNet0 = 0;
		m_fStr0 = 0;
		m_bNetOff = true;
		Add(0.01, 0, 0, 0, true);
	}

	//! once a frame: the values for the policy
	void Update(float dt)
	{
		m_fGoalT += dt;
		if (m_iPh >= m_aPh.Count())
			return;
		ARAG_FatePhase p = m_aPh[m_iPh];
		m_fT += dt;
		float a = Math.Clamp(m_fT / Math.Max(p.m_fDur, 1e-3), 0, 1);
		a = a * a * (3 - 2 * a);
		m_fNetW = m_fNet0 + (p.m_fNetW - m_fNet0) * a;
		m_fStrength = m_fStr0 + (p.m_fStrength - m_fStr0) * a;
		m_iPose = p.m_iPose;
		m_bNetOff = p.m_bNetOff;
		if (m_fT >= p.m_fDur)
		{
			m_iPh++;
			m_fT = 0;
			m_fNet0 = m_fNetW;
			m_fStr0 = m_fStrength;
		}
	}

	//! the share of the take-over's velocity target in force now: 1 inherit, 0 zero, fade: held, then eased to 0
	float GoalScale()
	{
		if (m_sGoal == "zero")
			return 0;
		if (m_sGoal != "fade")
			return 1;
		float a = Math.Clamp((m_fGoalT - m_fGoalHold) / Math.Max(m_fGoalFade, 0.01), 0, 1);
		return 1 - a * a * (3 - 2 * a);
	}

	void ApplyTo(ARAG_FsAmpPolicy amp)
	{
		if (amp.m_bGoalTake)
			amp.m_vGoalW = amp.m_vGoalTake * GoalScale();
		amp.m_fNetW = m_fNetW;
		amp.m_fStrength = m_fStrength;
		amp.m_iPose = m_iPose;
		amp.m_bNetOff = amp.m_bNetOff || m_bNetOff;
	}

	bool Done()
	{
		return m_iPh >= m_aPh.Count() && m_fStrength <= 0.001;
	}

	//! the net is still wanted (budget)
	bool NeedsNet()
	{
		return m_bTrained && !m_bNetOff && m_fNetW > 0.001;
	}
}
