//------------------------------------------------------------------------------------------------
//! HIT DEBUG: where a character's HIT COLLIDERS are (the shapes bullets actually hit: the game's damage comes
//! only from them) against where he is drawn. While ours, his skin is posed by bone overrides; the colliders
//! only follow when GameAnimationUtils.AnimateColliders runs on it (ARAG_RagdollSettings.s_bAnimateColliders).
//!   colliders: red head, yellow torso, blue arms, green legs, grey the rest
//!   white:     his Head bone as drawn (the head collider should sit on it)
//!   magenta:   where the last bullets did damage (4 s) - a shot at the head with no magenta mark did nothing
//! SHAPES (boxes = each shape's bounds, his own physics body):
//!   red     only bullet / sight layers (a hit collider as it should be)
//!   orange  bullet / sight layers AND others (blocks movement / weapons too)
//!   yellow  other layers only (movement capsule etc. - blocks walkers, not bullets)
//!   grey    no layers (switched off)
//!   cyan    OUR bodies (the ragdoll proxies)
//! plus a panel per character of ours: every shape, its name and layers by name
//------------------------------------------------------------------------------------------------
class ARAG_HitDebug
{
	static bool s_bDraw = false;
	static const float MARK_TIME = 4.0;

	protected static ref array<vector> s_aMarkP = {};
	protected static ref array<float> s_aMarkT = {};

	//! a bullet that did damage (ARAG_Hits.OnDamage)
	static void Mark(vector p)
	{
		if (!s_bDraw)
			return;
		s_aMarkP.Insert(p);
		s_aMarkT.Insert(ARAG_Hits.Now());
		if (s_aMarkP.Count() > 32)
		{
			s_aMarkP.Remove(0);
			s_aMarkT.Remove(0);
		}
	}

	static void DrawMarks()
	{
		float now = ARAG_Hits.Now();
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;
		for (int i = s_aMarkP.Count() - 1; i >= 0; i--)
		{
			if (now - s_aMarkT[i] > MARK_TIME)
			{
				s_aMarkP.Remove(i);
				s_aMarkT.Remove(i);
				continue;
			}
			Shape.CreateSphere(0xFFFF30FF, sf, s_aMarkP[i], 0.05);
		}
	}

	//! a layer mask by name
	static string LayerNames(int mask)
	{
		if (mask == 0)
			return "none";
		string s = "";
		for (int i = 0; i < 31; i++)
		{
			int v = 1 << i;
			if ((mask & v) == 0)
				continue;
			string n = typename.EnumToString(EPhysicsLayerDefs, v);
			if (n.IsEmpty())
				n = v.ToString();
			s += n + " ";
		}
		return string.Format("%1(%2)", s, mask);
	}

	protected static int ZoneColor(int group)
	{
		switch (group)
		{
			case ECharacterHitZoneGroup.HEAD: return 0xFFFF3030;
			case ECharacterHitZoneGroup.UPPERTORSO: return 0xFFFFE040;
			case ECharacterHitZoneGroup.LOWERTORSO: return 0xFFFFB020;
			case ECharacterHitZoneGroup.LEFTARM: return 0xFF4090FF;
			case ECharacterHitZoneGroup.RIGHTARM: return 0xFF4090FF;
			case ECharacterHitZoneGroup.LEFTLEG: return 0xFF40E060;
			case ECharacterHitZoneGroup.RIGHTLEG: return 0xFF40E060;
		}
		return 0xFFA0A0A0;
	}

	//! his hit colliders (centres) and his Head bone as drawn
	static void Draw(IEntity ch)
	{
		if (!ch)
			return;
		SCR_CharacterDamageManagerComponent dm = SCR_CharacterDamageManagerComponent.Cast(ch.FindComponent(SCR_CharacterDamageManagerComponent));
		Physics ph = ch.GetPhysics();
		if (!dm || !ph)
			return;
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;
		array<HitZone> zones = {};
		dm.GetAllHitZones(zones);
		array<int> ids = {};
		foreach (HitZone z : zones)
		{
			SCR_CharacterHitZone cz = SCR_CharacterHitZone.Cast(z);
			if (!cz)
				continue;
			int c = ZoneColor(cz.GetHitZoneGroup());
			ids.Clear();
			z.GetColliderIDs(ids);
			foreach (int id : ids)
			{
				vector m[4];
				ph.GetGeomWorldTransform(id, m);
				float r = 0.035;
				if (cz.GetHitZoneGroup() == ECharacterHitZoneGroup.HEAD)
					r = 0.06;
				Shape.CreateSphere(c, sf, m[3], r);
			}
		}
		// every SHAPE of his body, by its layers
		bool panel = ARAG_RagdollEntity.FindFor(ch) != null;
		if (panel)
			DbgUI.Begin("HIT DEBUG: shapes of ours", 900, 120);
		int fire = EPhysicsLayerDefs.Projectile | EPhysicsLayerDefs.FireGeometry | EPhysicsLayerDefs.ViewGeometry;
		if (panel)
			DbgUI.Text(string.Format("his body: sim %1, body layers %2", typename.EnumToString(SimulationState, ph.GetSimulationState()), LayerNames(ph.GetInteractionLayer())));
		for (int g = 0; g < ph.GetNumGeoms(); g++)
		{
			int gl = ph.GetGeomInteractionLayer(g);
			int gc = 0xFF808080;
			if (gl != 0 && (gl & ~fire) == 0)
				gc = 0xFFFF3030;
			else if ((gl & fire) != 0)
				gc = 0xFFFF9020;
			else if (gl != 0)
				gc = 0xFFFFFF30;
			if (ph.GetSimulationState() != SimulationState.NONE)
			{
				vector gmn, gmx;
				ph.GetGeomWorldBounds(g, gmn, gmx);
				Shape.Create(ShapeType.BBOX, gc, sf, gmn, gmx);
			}
			if (panel)
				DbgUI.Text(string.Format("  %1 %2: %3", g, ph.GetGeomName(g), LayerNames(gl)));
		}
		// his head as drawn: ours -> our solver's head link (bone read-back does not see our overrides)
		ARAG_RagdollEntity rag = ARAG_RagdollEntity.FindFor(ch);
		if (rag)
		{
			rag.DrawBodyShapes();
			if (panel)
				DbgUI.Text("our bodies (cyan): " + LayerNames(rag.BodyLayers()));
		}
		if (panel)
			DbgUI.End();
		if (rag && rag.m_Fs)
		{
			foreach (ARAG_FsLink l : rag.m_Fs.m_aL)
			{
				if (l.m_sName != "head")
					continue;
				vector hc = rag.m_Fs.m_vOrigin + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_vCom);
				Shape.CreateSphere(0xFFFFFFFF, sf, hc, 0.09);
			}
			return;
		}
		Animation anim = ch.GetAnimation();
		if (anim)
		{
			TNodeId hb = anim.GetBoneIndex("Head");
			vector bm[4];
			if (anim.GetBoneMatrix(hb, bm))
			{
				vector em[4];
				ch.GetWorldTransform(em);
				vector bp = bm[3];
				vector hw = em[3] + em[0] * bp[0] + em[1] * bp[1] + em[2] * bp[2];
				Shape.CreateSphere(0xFFFFFFFF, sf, hw, 0.09);
			}
		}
	}
}
