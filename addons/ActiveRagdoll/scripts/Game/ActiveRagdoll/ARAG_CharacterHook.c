//------------------------------------------------------------------------------------------------
//! Hands every character that goes unconscious or dies over to our ragdoll - immediately, so the vanilla
//! ragdoll never starts -
//! and gives a woken-up character back to the game.
//! Off with ARAG_RagdollSettings.s_bReplaceVanilla (director: "Replace vanilla ragdolls").
//! Single player / Workbench only for now: nothing here is replicated.
//------------------------------------------------------------------------------------------------
modded class SCR_CharacterControllerComponent
{
	//! every character: watched for KNOCKDOWNS (the game ragdolling him alive) - ARAG_KnockWatch
	override void OnInit(IEntity owner)
	{
		super.OnInit(owner);
		ARAG_KnockWatch.Add(owner);
	}

	override void OnLifeStateChanged(ECharacterLifeState previousLifeState, ECharacterLifeState newLifeState, bool isJIP)
	{
		super.OnLifeStateChanged(previousLifeState, newLifeState, isJIP);
		if (isJIP)
			return;
		IEntity character = GetCharacter();
		if (!character)
			return;

		if (newLifeState == ECharacterLifeState.ALIVE)
		{
			ARAG_RagdollEntity.ReleaseCharacter(character);	// woke up: back to the game
			return;
		}
		ARAG_RagdollEntity mine = ARAG_RagdollEntity.FindFor(character);
		if (mine)
		{
			// already ours (knocked down -> incapacitated / dead, or unconscious -> dead); killed by us now: more important
			ARAG_RagdollManager.Adopt(mine, character);
			mine.OnLifeLost(newLifeState == ECharacterLifeState.DEAD);
			return;
		}
		// the MANAGER decides whether ours runs at all (settings, vehicles in his box, budget...); else vanilla
		string why;
		if (!ARAG_RagdollManager.Allow(character, why))
		{
			ARAG_RagdollManager.Refused(character, why, typename.EnumToString(ECharacterLifeState, newLifeState));
			return;
		}

		// ours takes over AT ONCE (the game's ragdoll never starts); on death we drop the weapon ourselves
		// at once (a death starts the game's own ragdoll: sampling his bones over the next frames saw him already
		// collapsing). His pose = this frame's; his velocity = the character's own (ReplaceCharacter keeps it)
		ARAG_RagdollEntity rag = ARAG_RagdollEntity.ReplaceCharacter(character, false, newLifeState == ECharacterLifeState.DEAD);
		if (rag)
		{
			rag.m_bFate = ARAG_RagdollSettings.s_bFate;
			ARAG_RagdollManager.Adopt(rag, character);
		}
	}
}
