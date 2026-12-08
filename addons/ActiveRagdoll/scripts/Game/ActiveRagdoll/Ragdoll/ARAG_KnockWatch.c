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
	protected static ref array<IEntity> s_aWasRag;	//!< the game's ragdoll was on last tick (for the verbose log)
	protected static ref array<IEntity> s_aIgnore;
	protected static ref array<float> s_aIgnoreUntil;
	protected static BaseWorld s_World;
	protected static bool s_bTicking;
	protected static Game s_Game;		//!< the game instance the tick is scheduled in

	static void Add(IEntity character)
	{
		if (!character)
			return;
		BaseWorld w = character.GetWorld();
		ARAG_Mod.Started(w);	// the first character of a new world starts the mod (every mission)
		if (!s_aChars || s_World != w || s_Game != GetGame())
		{
			s_aChars = {};
			s_aIgnore = {};
			s_aWasRag = {};
			s_aIgnoreUntil = {};
			s_World = w;
			// a NEW world or game (Workbench "Reload Game" makes a new game: the old call queue went with it, but
			// statics stay): the tick must be scheduled again, or nothing is watched or presampled any more
			if (s_Game == GetGame())
				GetGame().GetCallqueue().Remove(Tick);
			s_Game = GetGame();
			s_bTicking = false;
		}
		if (!s_aChars.Contains(character))
		{
			s_aChars.Insert(character);
			ARAG_Log.V(string.Format("[ActiveRagdoll][knock] watching %1 (%2 characters)", character, s_aChars.Count()), LogLevel.NORMAL);
		}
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
			// the game's ragdoll on him: the animation's state OR the physics' (an impact ragdoll - a hard landing,
			// a fall at speed - may show in one before the other)
			CharacterAnimationComponent ca = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
			bool animRag = ca && ca.IsRagdollActive();
			bool physRag = false;
			CharacterEntity ce = CharacterEntity.Cast(ch);
			if (ce && ce.GetCharacterPhysicsComponent())
				physRag = ce.GetCharacterPhysicsComponent().IsRagdollEnabled();
			bool gameRag = animRag || physRag;
			bool was = s_aWasRag.Contains(ch);
			if (gameRag != was)
			{
				if (gameRag)
					s_aWasRag.Insert(ch);
				else
					s_aWasRag.RemoveItem(ch);
				SCR_ChimeraCharacter sl = SCR_ChimeraCharacter.Cast(ch);
				string ls = "?";
				bool unc = false;
				if (sl && sl.GetCharacterController())
				{
					ls = typename.EnumToString(ECharacterLifeState, sl.GetCharacterController().GetLifeState());
					unc = sl.GetCharacterController().IsUnconscious();
				}
				ARAG_Log.V(string.Format("[ActiveRagdoll][knock] %1: game ragdoll %2 (animation %3, physics %4) | life %5, unconscious %6, ours %7, ignored %8", ch, gameRag, animRag, physRag, ls, unc, ARAG_RagdollEntity.FindFor(ch) != null, Ignored(ch)), LogLevel.WARNING);
			}
			if (!gameRag)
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
