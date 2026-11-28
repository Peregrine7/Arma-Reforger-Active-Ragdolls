//------------------------------------------------------------------------------------------------
//! The WORLD around our Featherstone ragdoll, once a frame (the solver itself only knows the terrain):
//!  - OBJECTS: walls, floors, rocks, props, vehicles. Each contact sphere is tested against the world with the
//!    game's own trace (sphere overlap, the vanilla RAGDOLL collision layer). A touching sphere gets a contact
//!    plane (point, normal, the object's velocity there); the solver pushes on it like the ground, and the
//!    impulse it puts into a movable object (a car, a crate) is handed back to that object.
//!  - FLOORS that are entities (buildings, bridges): one ray down from the pelvis - the net's height input.
//!  - WATER: buoyancy and drag per link (the game's water surface: ocean, ponds, rivers).
//! Cost: one whole-body overlap test per frame; links and spheres are only tested when that one hits.
//------------------------------------------------------------------------------------------------
class ARAG_FsWorld
{
	static float s_fBuoyancy = 1.02;	//!< x his weight when fully under (a body with lungs + clothing floats low)
	static float s_fWaterDrag = 2.0;	//!< linear water drag, 1/s (x link mass)
	static float s_fWaterDrag2 = 15.0;	//!< quadratic water drag per link, N s^2 / m^2
	static float s_fLightKg = 20;		//!< dynamic objects lighter than this are ignored (rifles, helmets, cans)
	static float s_fMargin = 0.02;		//!< m, test spheres this much bigger (contacts start just before touching)
	static float s_fMaxHandBack = 1200;	//!< N s per object per frame we may push back (80 kg at 15 m/s)
	static float s_fMaxSurfaceSpeed = 25;	//!< m/s, a contact surface faster than this is treated as this fast

	//! finite and not absurd
	static bool Sane(vector v, float lim)
	{
		for (int k = 0; k < 3; k++)
		{
			float x = v[k];
			if (!(x == x) || x > lim || x < -lim)
				return false;
		}
		return true;
	}

	ARAG_FsRagdoll m_Fs;
	IEntity m_Char;
	ref array<IEntity> m_aOwn = {};		//!< our own body entities (never collide with ourselves)
	bool m_bWater;
	float m_fWaterY;					//!< world y of the water surface (when m_bWater)
	float m_fWaterDepth;				//!< m of water above his pelvis (negative = pelvis above it)
	int m_iTouching;					//!< spheres touching an object this frame
	protected ref TraceSphere m_Tr = new TraceSphere();
	protected ref TraceParam m_Ray = new TraceParam();
	protected ref TraceSphere m_Sw = new TraceSphere();
	protected ref array<IEntity> m_aNear = {};	//!< this frame's candidate objects (entity query around the body)
	protected ref array<IEntity> m_aSticky = {};	//!< objects touched lately (kept as candidates STICKY_T s)
	protected ref array<float> m_aStickyT = {};
	protected float m_fClock;
	protected float m_fNextFull;			//!< next full-world sweep pass (finds what the entity query misses)
	static const float STICKY_T = 1.0;
	static const float FULL_EVERY = 0.2;
	static const float AHEAD = 0.02;			//!< m: each sweep ends this far past the sphere, against the surface
	protected ref array<vector> m_aPrev = {};	//!< per sphere (flat): its centre last frame (world)
	protected ref array<bool> m_aPrevOk = {};
	static const float LIFT = 0.08;
	static const float KEEP = 0.015;	//!< m: a contact is kept until its sphere is this far clear of the surface		//!< m: each sweep starts this far back along the surface it touched last frame
	protected ref array<IEntity> m_aEnt = {};	//!< per sphere (flat): the object it touches
	protected ref array<int> m_aBase = {};		//!< per link: its first sphere in m_aEnt

	void Init(ARAG_FsRagdoll fs, IEntity character, array<IEntity> own)
	{
		m_Fs = fs;
		m_Char = character;
		m_aOwn.Copy(own);
		fs.m_bWorld = true;
		int k = 0;
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			fs.EnsureWorld(l);
			m_aBase.Insert(k);
			for (int c = 0; c < l.m_aCp.Count(); c++)
			{
				m_aEnt.Insert(null);
				m_aPrev.Insert(vector.Zero);
				m_aPrevOk.Insert(false);
			}
			k += l.m_aCp.Count();
		}
	}

	//! trace filter: not us, not characters (their capsules / other bodies), not the analytic test ramps
	bool Filter(notnull IEntity e, vector start = "0 0 0", vector dir = "0 0 0")
	{
		IEntity root = e.GetRootParent();
		if (m_Char && (e == m_Char || root == m_Char))
			return false;
		if (m_aOwn.Contains(e))
			return false;
		if (ChimeraCharacter.Cast(e) || ChimeraCharacter.Cast(root))
			return false;
		if (ARAG_SlopePatch.IsRamp(e))
			return false;
		Physics ph = e.GetPhysics();
		if (ph && ph.IsDynamic() && ph.GetMass() < s_fLightKg)
			return false;
		return true;
	}

	//! sphere overlap at c (world): the object, its normal (pointing out of it, toward c) and how deep
	protected bool Overlap(vector c, float r, out vector n, out float depth, out IEntity ent)
	{
		m_Tr.Start = c;
		m_Tr.End = c;
		m_Tr.Radius = r;
		m_Tr.Flags = TraceFlags.ENTS;
		m_Tr.LayerMask = EPhysicsLayerDefs.Ragdoll;
		m_Tr.TraceEnt = null;
		m_Tr.ContactPoint = vector.Zero;
		m_Tr.TraceNorm = vector.Zero;
		float res = GetGame().GetWorld().TracePosition(m_Tr, Filter);
		if (res >= 0 || !m_Tr.TraceEnt)
			return false;
		ent = m_Tr.TraceEnt;
		depth = -res;
		if (!(depth == depth) || depth > 0.5)
			depth = 0.5;
		n = m_Tr.TraceNorm;
		if (n.LengthSq() < 1e-8)
			n = c - m_Tr.ContactPoint;
		if (n.LengthSq() < 1e-8)
			n = vector.Up;
		n.Normalize();
		if (m_Tr.ContactPoint.LengthSq() > 0 && vector.Dot(c - m_Tr.ContactPoint, n) < 0)
			n = -n;
		if (!Sane(n, 2))
			n = vector.Up;
		return true;
	}

	//! SWEPT sphere a -> b (world): the first surface it meets - fraction, the surface normal (facing back along
	//! the sweep) and the object. False when nothing is hit
	protected bool Sweep(vector a, vector b, float r, out float frac, out vector n, out IEntity ent)
	{
		m_Sw.Start = a;
		m_Sw.End = b;
		m_Sw.Radius = r;
		m_Sw.Flags = TraceFlags.ENTS;
		m_Sw.LayerMask = EPhysicsLayerDefs.Ragdoll;
		m_Sw.TraceEnt = null;
		m_Sw.TraceNorm = vector.Zero;
		frac = GetGame().GetWorld().TraceMove(m_Sw, Filter);
		if (!m_Sw.TraceEnt || !(frac == frac) || frac >= 1)
			return false;
		n = m_Sw.TraceNorm;
		if (!Sane(n, 2) || n.LengthSq() < 1e-6)
			return false;
		n.Normalize();
		if (vector.Dot(n, b - a) > 0)
			n = -n;
		ent = m_Sw.TraceEnt;
		return true;
	}

	//! once a frame, before the solver steps
	void Update(float dt)
	{
		if (!m_Fs)
			return;
		BaseWorld w = GetGame().GetWorld();
		vector org = m_Fs.m_vOrigin;
		HandBack();
		// OBJECTS: which entities are near the body at all (the engine's entity query: bounding boxes). The
		// sphere-overlap trace (TracePosition) never reports a hit (release test w0_trace) - it gated every
		// contact off. The sweeps below then trace only against these candidates.
		vector pelvis = m_Fs.ComWorld(0);
		float motion = Math.Min(m_Fs.MaxLinkSpeed() * dt, 1.0);
		m_fClock += dt;
		m_aNear.Clear();
		w.QueryEntitiesBySphere(pelvis, 1.3 + motion + LIFT, AddNear, null, EQueryEntitiesFlags.ALL);
		// + the objects touched lately (a body sliding off a box's centre kept losing it: the query uses bounds)
		for (int si = m_aSticky.Count() - 1; si >= 0; si--)
		{
			if (!m_aSticky[si] || m_fClock > m_aStickyT[si])
			{
				m_aSticky.Remove(si);
				m_aStickyT.Remove(si);
				continue;
			}
			if (!m_aNear.Contains(m_aSticky[si]))
				m_aNear.Insert(m_aSticky[si]);
		}
		// FULL pass now and then: every object in the world (no candidate list) - finds what the query misses
		bool full = m_fClock >= m_fNextFull;
		if (full)
			m_fNextFull = m_fClock + FULL_EVERY;
		bool any = full || !m_aNear.IsEmpty();
		if (full)
			m_Sw.IncludeArray = null;
		else
			m_Sw.IncludeArray = m_aNear;
		m_iTouching = 0;
		for (int i = 0; i < m_Fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = m_Fs.m_aL[i];
			int nc = l.m_aCp.Count();
			bool linkHit = any && nc > 0;
			for (int c = 0; c < nc; c++)
			{
				int k = m_aBase[i] + c;
				bool on = false;
				vector cw = org + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_aCp[c]);
				float r = l.m_aCr[c];
				if (linkHit)
				{
					// SWEEP from where it was last frame, backed off along the surface it touched then (or up):
					// resting, sliding and hitting all come back as the first surface met, with its real normal
					vector back = vector.Up;
					if (l.m_aWOn[c])
						back = l.m_aWn[c];
					vector prev = cw;
					if (m_aPrevOk[k])
						prev = m_aPrev[k];
					vector a = prev + back * LIFT;
					// LOOK AHEAD: to where the sphere will be by the next frame, and a little into the surface -
					// a fast fall at a low frame rate went deep into a floor before its contact existed
					vector vsp = ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_aCp[c]));
					vector ahead = vsp * Math.Min(dt, 0.1);
					if (ahead.Length() > 0.5)
						ahead = ahead.Normalized() * 0.5;
					vector bEnd = cw + ahead - back * AHEAD;
					float rs = r;
					float f;
					vector n;
					IEntity e;
					if (Sweep(a, bEnd, rs, f, n, e))
					{
						if (f <= 0.001)
						{
							// started inside something: keep last frame's plane (it is still the best we know)
							on = l.m_aWOn[c];
							if (on)
								e = m_aEnt[k];
						}
						else
						{
							vector hc = a + (bEnd - a) * f;
							vector qw = hc - n * rs;		// the surface point
							l.m_aWq[c] = qw - org;
							l.m_aWn[c] = n;
							vector vs = vector.Zero;
							Physics ph = e.GetPhysics();
							if (ph && ph.IsDynamic())
								vs = ph.GetVelocityAt(qw);
							if (!Sane(vs, 1e4))
								vs = vector.Zero;
							if (vs.Length() > s_fMaxSurfaceSpeed)
								vs = vs.Normalized() * s_fMaxSurfaceSpeed;
							l.m_aWv[c] = vs;
							m_aEnt[k] = e;
							on = true;
							Stick(e);
						}
					}
				}
				if (!on && l.m_aWOn[c] && m_aEnt[k])
				{
					// HYSTERESIS: no hit this frame, but still within KEEP of last frame's surface - keep it
					// (contacts flicking on and off every frame made bodies bounce)
					vector q0 = org + l.m_aWq[c];
					if (r - vector.Dot(l.m_aWn[c], cw - q0) > -KEEP)
						on = true;
				}
				m_aPrev[k] = cw;
				m_aPrevOk[k] = true;
				if (on)
					m_iTouching++;
				if (!on)
				{
					l.m_aWHas[c] = false;
					m_aEnt[k] = null;
				}
				l.m_aWOn[c] = on;
			}
		}
		// FLOOR (an entity under the pelvis, above the terrain): what the net measures his height from
		m_Ray.Start = pelvis;
		m_Ray.End = pelvis - Vector(0, 2.5, 0);
		m_Ray.Flags = TraceFlags.ENTS;
		m_Ray.LayerMask = EPhysicsLayerDefs.Ragdoll;
		m_Ray.TraceEnt = null;
		float fr = w.TraceMove(m_Ray, Filter);
		m_Fs.m_bSupport = false;
		if (m_Ray.TraceEnt && fr < 1)
		{
			vector hn = m_Ray.TraceNorm;
			if (hn[1] < 0)
				hn = -hn;
			if (hn[1] > 0.6)
			{
				m_Fs.m_bSupport = true;
				m_Fs.m_fSupportY = pelvis[1] - 2.5 * fr - org[1];
				m_Fs.m_vSupportN = hn;
			}
		}
		UpdateWater(w);
		if (ARAG_RagdollSettings.s_bDebugDraw)
			DrawContacts();
	}

	//! DEBUG (director "Debug draw"): every sphere touching an object - a red line along the surface normal from
	//! the surface point, a red dot where the sphere is; the floor under the pelvis in cyan
	protected void DrawContacts()
	{
		vector org = m_Fs.m_vOrigin;
		foreach (ARAG_FsLink l : m_Fs.m_aL)
		{
			for (int c = 0; c < l.m_aWOn.Count(); c++)
			{
				if (!l.m_aWOn[c])
					continue;
				vector q = org + l.m_aWq[c];
				vector pts[2];
				pts[0] = q;
				pts[1] = q + l.m_aWn[c] * 0.25;
				Shape.CreateLines(0xffff2020, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, pts, 2);
				Shape.CreateSphere(0xffff2020, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME, org + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_aCp[c]), l.m_aCr[c]);
			}
		}
		if (m_Fs.m_bSupport)
		{
			vector p = m_Fs.ComWorld(0);
			vector fl[2];
			fl[0] = p;
			fl[1] = Vector(p[0], org[1] + m_Fs.m_fSupportY, p[2]);
			Shape.CreateLines(0xff20ffff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, fl, 2);
		}
	}

	//! the impulses our contacts put into movable objects last frame (a body shoved by a car pushes back)
	protected void HandBack()
	{
		vector org = m_Fs.m_vOrigin;
		array<IEntity> ents = {};
		array<vector> js = {};
		array<vector> ps = {};
		for (int i = 0; i < m_Fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = m_Fs.m_aL[i];
			for (int c = 0; c < l.m_aWJ.Count(); c++)
			{
				vector J = l.m_aWJ[c];
				l.m_aWJ[c] = vector.Zero;
				if (J.LengthSq() == 0 || !Sane(J, 1e5))
					continue;
				IEntity e = m_aEnt[m_aBase[i] + c];
				if (!e)
					continue;
				vector pw = org + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_aCp[c]);
				if (!Sane(pw, 1e6))
					continue;
				int k = ents.Find(e);
				if (k < 0)
				{
					ents.Insert(e);
					js.Insert(J);
					ps.Insert(pw);
				}
				else
					js[k] = js[k] + J;
			}
		}
		for (int q = 0; q < ents.Count(); q++)
		{
			Physics ph = ents[q].GetPhysics();
			if (!ph || !ph.IsDynamic())
				continue;
			vector Jq = js[q];
			if (Jq.Length() > s_fMaxHandBack)
				Jq = Jq.Normalized() * s_fMaxHandBack;
			ph.ApplyImpulseAt(ps[q], Jq);
		}
	}

	//! the solver failed: never hand anything back again
	void Stop()
	{
		foreach (ARAG_FsLink l : m_Fs.m_aL)
		{
			for (int c = 0; c < l.m_aWJ.Count(); c++)
				l.m_aWJ[c] = vector.Zero;
		}
		m_Fs = null;
	}

	protected void UpdateWater(BaseWorld w)
	{
		vector pelvis = m_Fs.ComWorld(0);
		vector sp;
		EWaterSurfaceType wt;
		vector tws[4];
		vector ext;
		// ask from below him: true = that point is under water, sp = the surface above it
		m_bWater = ChimeraWorldUtils.TryGetWaterSurface(w, pelvis - Vector(0, 1.2, 0), sp, wt, tws, ext);
		m_fWaterY = sp[1];
		m_fWaterDepth = -1;
		if (m_bWater)
			m_fWaterDepth = m_fWaterY - pelvis[1];
		foreach (ARAG_FsLink l : m_Fs.m_aL)
		{
			if (!m_bWater)
			{
				l.m_vExtF = vector.Zero;
				continue;
			}
			vector cw = m_Fs.m_vOrigin + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_vCom);
			float r = Math.Max(l.m_fBr, 0.08);
			float sub = Math.Clamp((m_fWaterY - cw[1] + r) / (2 * r), 0, 1);
			if (sub <= 0)
			{
				l.m_vExtF = vector.Zero;
				continue;
			}
			vector v = ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_vCom));
			vector F = Vector(0, sub * l.m_fMass * ARAG_FsRagdoll.G * s_fBuoyancy, 0);
			F = F - v * (sub * l.m_fMass * s_fWaterDrag) - v * (sub * s_fWaterDrag2 * v.Length());
			l.m_vExtF = F;
		}
	}

	protected void Stick(IEntity e)
	{
		if (!e)
			return;
		int i = m_aSticky.Find(e);
		if (i >= 0)
			m_aStickyT[i] = m_fClock + STICKY_T;
		else
		{
			m_aSticky.Insert(e);
			m_aStickyT.Insert(m_fClock + STICKY_T);
		}
	}

	//! entity query callback: a candidate object (not us, not characters, has physics)
	bool AddNear(IEntity e)
	{
		if (!e || !e.GetPhysics())
			return true;
		if (GenericTerrainEntity.Cast(e))
			return true;	// the terrain: the solver's own ground contact
		if (!Filter(e))
			return true;
		m_aNear.Insert(e);
		return true;
	}

	//! a sleeping body: anything moving close by? (a vehicle about to hit it) - cheap, a few times a second
	bool SomethingMovingNear()
	{
		m_aNear.Clear();
		GetGame().GetWorld().QueryEntitiesBySphere(m_Fs.ComWorld(0), 2.0, AddNear, null, EQueryEntitiesFlags.DYNAMIC);
		foreach (IEntity e : m_aNear)
		{
			Physics ph = e.GetPhysics();
			if (ph && ph.IsDynamic() && ph.GetVelocity().Length() > 0.3)
				return true;
		}
		return false;
	}
}
