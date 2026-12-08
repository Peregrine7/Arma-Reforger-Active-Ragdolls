//------------------------------------------------------------------------------------------------
//! KNOCKDOWNS: a LIVING character the game ragdolls (hit by a vehicle, a blast, a fall) - not incapacitated,
//! not dead. The game has no event for it, so every character is checked once a frame (one cheap call each).
//! Ours takes over with the NET at full strength, goal = stand. He is handed back to the game:
//!  - upright and settled for STAND_HOLD s (the game carries on from standing), or
//!  - down and still for DOWN_HOLD s, or after MAX_TIME s: the game's own ragdoll gets him back and plays its
//!    get-up (we ignore that ragdoll for IGNORE_AFTER s).
//------------------------------------------------------------------------------------------------
class ARAG_KnockWatch
{
	static bool s_bEnabled = true;		//!< knockdowns go to our net (else: the game's ragdoll)
	static const float STAND_HOLD = 1.0;
	static const float DOWN_HOLD = 1.5;
	static const float MAX_TIME = 8.0;
	static const float IGNORE_AFTER = 6.0;

	protected static ref array<IEntity> s_aChars;
	protected static ref array<IEntity> s_aIgnore;
	protected static ref array<float> s_aIgnoreUntil;
	protected static BaseWorld s_World;
	protected static bool s_bTicking;

	static void Add(IEntity character)
	{
		if (!character)
			return;
		BaseWorld w = character.GetWorld();
		ARAG_Mod.Started(w);	// the first character of a new world starts the mod (every mission)
		if (!s_aChars || s_World != w)
		{
			s_aChars = {};
			s_aIgnore = {};
			s_aIgnoreUntil = {};
			s_World = w;
		}
		if (!s_aChars.Contains(character))
			s_aChars.Insert(character);
		if (!s_bTicking)
		{
			s_bTicking = true;
			GetGame().GetCallqueue().CallLater(Tick, 0, true);
		}
	}

	//! the game's ragdoll on him is ours to ignore for a while (he is getting up through it)
	static void Ignore(IEntity character, float seconds)
	{
		if (!s_aIgnore)
			return;
		int i = s_aIgnore.Find(character);
		float until = ARAG_Hits.Now() + seconds;
		if (i >= 0)
			s_aIgnoreUntil[i] = until;
		else
		{
			s_aIgnore.Insert(character);
			s_aIgnoreUntil.Insert(until);
		}
	}

	protected static bool Ignored(IEntity character)
	{
		int i = s_aIgnore.Find(character);
		if (i < 0)
			return false;
		if (ARAG_Hits.Now() < s_aIgnoreUntil[i])
			return true;
		s_aIgnore.Remove(i);
		s_aIgnoreUntil.Remove(i);
		return false;
	}

	static void Tick()
	{
		if (!s_aChars)
			return;
		if (ARAG_HitDebug.s_bDraw)
			ARAG_HitDebug.DrawMarks();
		for (int i = s_aChars.Count() - 1; i >= 0; i--)
		{
			IEntity ch = s_aChars[i];
			if (!ch)
			{
				s_aChars.Remove(i);
				continue;
			}
			// the MANAGER: its debug boxes, and vehicles reaching one of ours
			if (ARAG_RagdollManager.s_bDraw)
				ARAG_RagdollManager.Draw(ch);
			if (ARAG_RagdollEntity.FindFor(ch))
				ARAG_RagdollManager.WatchOurs(ch);
			// the hit-zone debug view (ARAG_HitDebug)
			if (ARAG_HitDebug.s_bDraw)
				ARAG_HitDebug.Draw(ch);
			if (!s_bEnabled)
				continue;
			CharacterAnimationComponent ca = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
			if (!ca || !ca.IsRagdollActive())
				continue;
			SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(ch);
			if (!sc || !sc.GetCharacterController() || sc.GetCharacterController().GetLifeState() != ECharacterLifeState.ALIVE)
				continue;	// incapacitated / dead: the life-state hook has him
			if (sc.GetCharacterController().IsUnconscious())
				continue;	// waking up (the game's wake-up plays): not a knockdown
			if (ARAG_RagdollEntity.FindFor(ch) || Ignored(ch))
				continue;
			string why;
			if (!ARAG_RagdollManager.Allow(ch, why))
			{
				ARAG_RagdollManager.Refused(ch, why, "knocked down");
				Ignore(ch, IGNORE_AFTER);	// the game's ragdoll has him: don't ask again every frame
				continue;
			}
			ARAG_RagdollEntity rag = ARAG_RagdollEntity.ReplaceCharacter(ch, false, false);
			if (rag)
			{
				rag.SetKnockdown();
				ARAG_RagdollManager.Adopt(rag, ch);
			}
		}
		// the bones of those likely to be taken over next (near us, just hit): their motion at the take-over
		ARAG_BoneSampler.Tick(s_aChars);
	}
}
