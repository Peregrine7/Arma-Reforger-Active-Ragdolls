//------------------------------------------------------------------------------------------------
//! HITS on characters: the game's damage (bullets, fragments, blasts, melee) turned into impulses on our ragdoll.
//! Read from the game's own damage context (impact velocity, hit position / direction, hit zone).
//! The killing hit usually arrives before our ragdoll exists: it waits here (s_aPending) and is applied when the
//! solver starts; it also decides HOW he dies (ARAG_FsFate: head, spine, stomach...).
//------------------------------------------------------------------------------------------------
class ARAG_Hit
{
	IEntity m_Char;
	vector m_vPos;			//!< world
	vector m_vJ;			//!< impulse, N s (world)
	int m_iKind;			//!< KIND_*
	int m_iZone;			//!< ECharacterHitZoneGroup (0 = unknown)
	float m_fTime;			//!< world time, s
	IEntity m_Src;			//!< the projectile (one bullet = one impulse, however many hit zones it damages)
}

class ARAG_Hits
{
	static const int KIND_BULLET = 0;
	static const int KIND_BLAST = 1;
	static const int KIND_MELEE = 2;
	static const int KIND_OTHER = 3;

	// BULLETS: impulse = mass x impact velocity (x gain, 1 = the bullet's own momentum). Capped.
	static float s_fBulletMass = 0.01;	//!< kg (5.56: 4 g, 7.62: 10 g)
	static float s_fBulletGain = 2;     // TEMP OVERRIDE
	static float s_fBulletMax = 20;		//!< N s
	// BLASTS: realistic and LOW - a lethal blast moves a body a metre or two, it does not launch it
	static float s_fBlastGain = 0.50;	//!< N s per damage point
	static float s_fBlastMax = 500;		//!< N s 
	static float s_fMelee = 15;			//!< N s
	static bool s_bLog = true;

	protected static ref array<ref ARAG_Hit> s_aPending = {};

	// WHO hurt him last (the manager: "killed by us" first)
	protected static ref array<IEntity> s_aByChar = {};
	protected static ref array<bool> s_aByUs = {};
	protected static ref array<float> s_aByT = {};

	protected static void NoteBy(IEntity character, Instigator ins)
	{
		bool us = ByLocalPlayer(ins);
		int i = s_aByChar.Find(character);
		if (i < 0)
		{
			for (int k = s_aByChar.Count() - 1; k >= 0; k--)
			{
				if (!s_aByChar[k])
				{
					s_aByChar.Remove(k);
					s_aByUs.Remove(k);
					s_aByT.Remove(k);
				}
			}
			s_aByChar.Insert(character);
			s_aByUs.Insert(us);
			s_aByT.Insert(Now());
			return;
		}
		s_aByUs[i] = us;
		s_aByT[i] = Now();
	}

	//! the damage came from the local player (his soldier, or his player id)
	static bool ByLocalPlayer(Instigator ins)
	{
		if (!ins)
			return false;
		PlayerController pc = GetGame().GetPlayerController();
		if (!pc)
			return false;
		IEntity me = pc.GetControlledEntity();
		IEntity by = ins.GetInstigatorEntity();
		if (me && by && (by == me || by.GetRootParent() == me))
			return true;
		int id = ins.GetInstigatorPlayerID();
		return id > 0 && id == pc.GetPlayerId();
	}

	//! the last damage on him (within the last s seconds) was ours
	static bool LastByUs(IEntity character, float within = 5)
	{
		int i = s_aByChar.Find(character);
		if (i < 0)
			return false;
		return s_aByUs[i] && Now() - s_aByT[i] <= within;
	}

	static float Now()
	{
		BaseWorld w = GetGame().GetWorld();
		if (!w)
			return 0;
		return w.GetWorldTime() * 0.001;
	}

	static int ZoneOf(BaseDamageContext ctx)
	{
		SCR_CharacterHitZone hz = SCR_CharacterHitZone.Cast(ctx.struckHitZone);
		if (!hz)
			return 0;
		return hz.GetHitZoneGroup();
	}

	static string ZoneName(int zone)
	{
		switch (zone)
		{
			case ECharacterHitZoneGroup.HEAD: return "head";
			case ECharacterHitZoneGroup.UPPERTORSO: return "chest/spine";
			case ECharacterHitZoneGroup.LOWERTORSO: return "stomach";
			case ECharacterHitZoneGroup.LEFTARM: return "left arm";
			case ECharacterHitZoneGroup.RIGHTARM: return "right arm";
			case ECharacterHitZoneGroup.LEFTLEG: return "left leg";
			case ECharacterHitZoneGroup.RIGHTLEG: return "right leg";
			//case ECharacterHitZoneGroup.NECK: return "neck"; // I'd quite liike to have this as a unique category... maybe get straight from the hit zone's name instead of the group? (the group is what the game uses for damage multipliers)
		}
		return "-";
	}

	//! every damage the game applies to a character (SCR_CharacterDamageManagerComponent.OnDamage)
	static void OnDamage(IEntity character, BaseDamageContext ctx)
	{
		if (!character || !ctx)
			return;
		NoteBy(character, ctx.instigator);
		if (SCR_BlastForceDamageEffect.Cast(ctx.damageEffect))
		{
			OnBlast(character, ctx);
			return;
		}
		EDamageType t = ctx.damageType;
		ARAG_Hit h = new ARAG_Hit();
		h.m_Char = character;
		h.m_vPos = ctx.hitPosition;
		h.m_iZone = ZoneOf(ctx);
		h.m_fTime = Now();
		h.m_Src = ctx.damageSource;
		if (t == EDamageType.KINETIC || t == EDamageType.FRAGMENTATION || t == EDamageType.PROCESSED_FRAGMENTATION)
		{
			h.m_iKind = KIND_BULLET;
			vector J = ctx.impactVelocity * (s_fBulletMass * s_fBulletGain);
			if (J.Length() > s_fBulletMax)
				J = J.Normalized() * s_fBulletMax;
			h.m_vJ = J;
		}
		else if (t == EDamageType.EXPLOSIVE)
		{
			OnBlast(character, ctx);
			return;
		}
		else if (t == EDamageType.MELEE)
		{
			h.m_iKind = KIND_MELEE;
			h.m_vJ = ctx.hitDirection.Normalized() * s_fMelee;
		}
		else
		{
			// bleeding, fire, collisions...: no push, but still the cause of death
			h.m_iKind = KIND_OTHER;
		}
		if (h.m_iKind == KIND_BULLET)
			ARAG_HitDebug.Mark(h.m_vPos);
		if (h.m_iKind == KIND_BULLET && Duplicate(h))
			return;
		Deliver(h);
	}

	//! a blast's force (vanilla: SCR_CharacterAnimationComponent.HandleDamage with SCR_BlastForceDamageEffect)
	static void OnBlast(IEntity character, BaseDamageContext ctx)
	{
		vector dir = ctx.hitDirection;
		if (dir.LengthSq() < 1e-6)
			dir = character.GetOrigin() - ctx.hitPosition;
		float dl = dir.Length();
		float dy = dir[1];
		dir[1] = Math.Max(dy, 0.15 * dl);	// a little lift, never down into the ground
		float mag = Math.Clamp(ctx.damageValue * s_fBlastGain, 0, s_fBlastMax);
		ARAG_Hit h = new ARAG_Hit();
		h.m_Char = character;
		h.m_vPos = ctx.hitPosition;
		h.m_vJ = dir.Normalized() * mag;
		h.m_iKind = KIND_BLAST;
		h.m_iZone = ZoneOf(ctx);
		h.m_fTime = Now();
		// one blast reaches every hit zone: keep the strongest, not the sum
		foreach (ARAG_Hit p : s_aPending)
		{
			if (p.m_Char == character && p.m_iKind == KIND_BLAST && h.m_fTime - p.m_fTime < 0.1)
			{
				if (mag > p.m_vJ.Length())
					p.m_vJ = h.m_vJ;
				return;
			}
		}
		Deliver(h);
	}

	protected static bool Duplicate(ARAG_Hit h)
	{
		if (!h.m_Src)
			return false;
		foreach (ARAG_Hit p : s_aPending)
		{
			if (p.m_Char == h.m_Char && p.m_Src == h.m_Src && h.m_fTime - p.m_fTime < 0.1)
				return true;
		}
		return false;
	}

	//! a hit made up by a test / FATE DESIGN play (as if the game's damage had sent it)
	static void Inject(ARAG_Hit h)
	{
		Deliver(h);
	}

	//! to his ragdoll now if it runs, else kept until it starts (also kept as the cause of death)
	protected static void Deliver(ARAG_Hit h)
	{
		Prune();
		ARAG_BoneSampler.Watch(h.m_Char);	// he may go down next: his bone motion is measured from now
		s_aPending.Insert(h);
		if (s_bLog && h.m_iKind != KIND_OTHER)
			ARAG_Log.V(string.Format("[ActiveRagdoll] hit %1: %2, %3, impulse %4 N s at %5 (%6 m from him)", h.m_Char, KindName(h.m_iKind), ZoneName(h.m_iZone), h.m_vJ.Length(), h.m_vPos, vector.Distance(h.m_vPos, h.m_Char.GetOrigin())), LogLevel.NORMAL);
		ARAG_RagdollEntity rag = ARAG_RagdollEntity.FindFor(h.m_Char);
		if (rag && rag.OnHit(h))
			h.m_vJ = vector.Zero;	// applied (kept for the cause of death only)
	}

	static string KindName(int k)
	{
		if (k == KIND_BULLET)
			return "bullet";
		if (k == KIND_BLAST)
			return "blast";
		if (k == KIND_MELEE)
			return "melee";
		return "other";
	}

	protected static void Prune()
	{
		float now = Now();
		for (int i = s_aPending.Count() - 1; i >= 0; i--)
		{
			if (!s_aPending[i].m_Char || now - s_aPending[i].m_fTime > 1.0)
				s_aPending.Remove(i);
		}
	}

	//! hits on this character in the last maxAge s not yet applied (impulse zeroed once taken)
	static void TakePending(IEntity character, float maxAge, array<ARAG_Hit> outHits)
	{
		float now = Now();
		foreach (ARAG_Hit p : s_aPending)
		{
			if (p.m_Char == character && now - p.m_fTime <= maxAge)
				outHits.Insert(p);
		}
	}

	//! the last hit on him that could have killed him (bullets / blasts / melee before 'other')
	static ARAG_Hit LastHit(IEntity character, float maxAge)
	{
		float now = Now();
		ARAG_Hit best;
		foreach (ARAG_Hit p : s_aPending)
		{
			if (p.m_Char != character || now - p.m_fTime > maxAge)
				continue;
			if (!best || p.m_iKind != KIND_OTHER || best.m_iKind == KIND_OTHER)
				best = p;
		}
		return best;
	}
}

//------------------------------------------------------------------------------------------------
modded class SCR_CharacterDamageManagerComponent
{
	protected override void OnDamage(notnull BaseDamageContext damageContext)
	{
		super.OnDamage(damageContext);
		if (ARAG_RagdollSettings.s_bReplaceVanilla)
			ARAG_Hits.OnDamage(GetOwner(), damageContext);
	}
}

//------------------------------------------------------------------------------------------------
modded class SCR_CharacterAnimationComponent
{
	override bool HandleDamage(BaseDamageContext damageContext, IEntity owner)
	{
		bool handled = super.HandleDamage(damageContext, owner);
		if (ARAG_RagdollSettings.s_bReplaceVanilla && damageContext && SCR_BlastForceDamageEffect.Cast(damageContext.damageEffect))
			ARAG_Hits.OnBlast(owner, damageContext);
		return handled;
	}
}

//------------------------------------------------------------------------------------------------
//! Vehicle impacts: never on our own body parts (and never on a material without sound info - the game's
//! code reads it unchecked)
modded class SCR_ImpactEffectComponent
{
	override void OnImpact(notnull IEntity other, float impulse, vector impactPosition, vector impactNormal, GameMaterial mat, vector velocityBefore = vector.Zero, vector velocityAfter = vector.Zero)
	{
		if (ARAG_RagPartEntity.Cast(other) || ARAG_RagdollEntity.Cast(other))
			return;
		if (!ChimeraCharacter.Cast(other) && (!mat || !mat.GetSoundInfo()))
			return;
		super.OnImpact(other, impulse, impactPosition, impactNormal, mat, velocityBefore, velocityAfter);
	}
}
