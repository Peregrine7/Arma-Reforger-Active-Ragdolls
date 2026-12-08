//------------------------------------------------------------------------------------------------
//! The WORLD around our Featherstone ragdoll (the solver itself only knows the terrain):
//!  - OBJECTS through the ENGINE: our body entities are PROXIES - dynamic bodies, no gravity, driven every frame to
//!    the solver's pose (SetTargetMatrix). The engine collides them with the real collision meshes (buildings,
//!    rocks, props, vehicles) natively and reports CONTACTS (EOnContact: point, normal). Each contact becomes a
//!    PLANE on that link. A plane is KEPT by geometry, not by the engine's reports: while a sphere of that link
//!    is near it and has not slid off sideways (a surface, once found, is there - the engine may skip a step, or
//!    be paused). Every frame each contact sphere takes the deepest plane within reach, and the solver pushes on
//!    it like the ground. The engine also pushes movable objects (a car, a crate) through the proxies,
//!    with the proxies' real masses - nothing is handed back by script.
//!  - FLOORS that are entities (buildings, bridges): one ray down from the pelvis - the net's height input.
//!  - WATER: buoyancy and drag per link (the game's water surface: ocean, ponds, rivers). The LIFT is in the
//!    CHEST (lungs): every other part is slightly heavier than water (s_fLimbBuoyancy), the chest carries the
//!    rest so the whole body still floats at s_fBuoyancy. DEAD: the chest's extra lift fades over s_fDeadFade s
//!    (lungs fill) - then he sinks slowly, like any part.
//! Cost: no script traces for contacts at all; one ray a frame for the floor.
//------------------------------------------------------------------------------------------------
class ARAG_FsWorld
{
	static float s_fBuoyancy = 1.02;	//!< x his weight when fully under (a body with lungs + clothing floats low)
	static float s_fLimbBuoyancy = 0.95;	//!< x its own weight, every part but the chest (slightly negative: sinks)
	static float s_fDeadFade = 4.0;		//!< s: dead, the chest's lift fades to s_fLimbBuoyancy over this
	bool m_bDead;				//!< he is dead (set by the ragdoll each frame)
	protected float m_fDeadT;		//!< s dead (in the water updates)
	static float s_fWaterDrag = 2.0;	//!< linear water drag, 1/s (x link mass)
	static float s_fWaterDrag2 = 15.0;	//!< quadratic water drag per link, N s^2 / m^2
	static float s_fReach = 0.03;		//!< m: a sphere takes a plane when it is within this of it (or inside)
	static float s_fKeep = 0.10;		//!< m: a plane is kept while some sphere of its link is within this of it
	static float s_fSlide = 0.30;		//!< m: ...and no further sideways from where it was last reported
	//! WALLS / SIDES are planes, but the object is not: past a box's edge its side does not go on forever. A sphere
	//! whose centre is further BEHIND a side than this is on another face (on a chair seat, the seat's side must not
	//! shove it off). FLOORS have no such limit - a body half through a floor must still be pushed up by it
	static float s_fBehindWall = 0.5;	//!< x the sphere's radius
	//! the SAME FLOOR from the wrong side: a horizontal surface under an upward one of the same object, at the same
	//! spot (its underside, or the floor seen from below) is not a floor for us
	static float s_fSameSpot = 0.15;	//!< m sideways
	static float s_fSlabDepth = 1.0;	//!< m: how far under a known floor its underside may be
	static float s_fPlaneLife = 30.0;	//!< s: a safety net only - refreshed by the engine at least this often (solver time)
	static float s_fGuessLife = 0.15;	//!< s: a plane the ray could not confirm (the proxy itself inside) lasts this long
	static float s_fLightKg = 20;		//!< dynamic objects lighter than this are ignored (rifles, helmets, cans)
	static float s_fMaxSurfaceSpeed = 60;	//!< m/s, a contact surface faster than this is treated as this fast (a 160 km/h heli is 44)
	static const int MAX_PLANES = 8;	//!< per link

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
	int m_iPlanes;						//!< contact planes alive this frame
	protected ref TraceParam m_Ray = new TraceParam();
	protected ref array<IEntity> m_aNear = {};
	// CONTACT PLANES (from the engine), flat: link, point (world), normal (out of the object, toward us), object, time
	protected ref array<int> m_aPl = {};
	protected ref array<vector> m_aPp = {};
	protected ref array<vector> m_aPn = {};
	protected ref array<vector> m_aPpL = {};	//!< the same in the OBJECT's frame (a plane on a car / a door moves with it)
	protected ref array<vector> m_aPnL = {};
	protected ref array<IEntity> m_aPe = {};
	protected ref array<float> m_aPt = {};
	protected ref array<bool> m_aPv = {};	//!< confirmed by a ray (else a guess, short-lived)
	protected ref array<vector> m_aPc = {};	//!< the object's closing velocity at the plane (walls of moving objects), once a frame
	protected ref array<ref array<int>> m_aByLink = {};	//!< each link's planes, rebuilt once a frame
	protected ref array<float> m_aPb = {};	//!< m: how far behind this (moving) wall a sphere may be - the most it ever allowed
	protected float m_fClock;
	protected IEntity m_eOnly;			//!< the ray's one object			//!< s: the solver's own time (planes age with it, not the game's)

	void Init(ARAG_FsRagdoll fs, IEntity character, array<IEntity> own)
	{
		m_Fs = fs;
		m_Char = character;
		m_aOwn.Copy(own);
		fs.m_bWorld = true;
		foreach (ARAG_FsLink l : fs.m_aL)
			fs.EnsureWorld(l);
	}

	protected float Now()
	{
		return m_fClock;
	}

	//! what our contacts may push on: not us, not characters (their capsules), not the analytic test ramps
	bool Wanted(IEntity e)
	{
		if (!e)
			return false;
		IEntity root = e.GetRootParent();
		if (m_Char && (e == m_Char || root == m_Char))
			return false;
		if (m_aOwn.Contains(e))
			return false;
		if (ChimeraCharacter.Cast(e) || ChimeraCharacter.Cast(root))
			return false;
		if (ARAG_SlopePatch.IsRamp(e))
			return false;
		if (GenericTerrainEntity.Cast(e))
			return false;	// the terrain: the solver's own ground contact
		// ANOTHER RAGDOLL's bodies: never a surface (their proxies lag and overlap deep: both pushed off hard and
		// launched). Ragdoll vs ragdoll is solver sphere against solver sphere (ARAG_FsRagdoll.CollidePair)
		if (ARAG_RagPartEntity.Cast(e) || ARAG_RagdollEntity.Cast(e))
			return false;
		Physics ph = e.GetPhysics();
		if (ph && ph.IsDynamic() && ph.GetMass() < s_fLightKg)
			return false;	// a rifle, a helmet, a can: pushed by the proxies, never pushing back on the body
		return true;
	}

	//! the confirming ray: only the contact's own object (or a part of the same thing)
	bool FilterOnly(notnull IEntity e, vector start = "0 0 0", vector dir = "0 0 0")
	{
		if (!m_eOnly)
			return false;
		return e == m_eOnly || e.GetRootParent() == m_eOnly.GetRootParent();
	}

	//! the same as a trace filter (the floor ray)
	bool Filter(notnull IEntity e, vector start = "0 0 0", vector dir = "0 0 0")
	{
		return Wanted(e);
	}

	//! MOVING OBJECTS (a car, a heli): their contacts come a step late and a frame moves them far (15 m/s = 25 cm),
	//! so a part is often well INSIDE before its plane exists. A wall of a moving object keeps a sphere this many
	//! seconds' worth of their closing speed behind it (else the plane was ignored, dropped, and he stayed inside
	//! the car - its proxies then shoved the car up from inside). The way out of such a surface is the way it moves
	static float s_fMoveLag = 0.06;		//!< s (about 3 frames at 60 Hz)
	static float s_fMoveOrient = 2.0;
	static float s_fGuessMatch = 0.5;	//!< m: a guess faces the way the same object's confirmed planes within this face	//!< m/s closing speed from which the normal faces the way the object moves

	//! link li's centre-of-mass velocity (world)
	vector LinkVel(int li)
	{
		ARAG_FsLink l = m_Fs.m_aL[li];
		return ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_vCom));
	}

	//! object e's velocity at p relative to link li (zero for a static object), capped at s_fMaxSurfaceSpeed
	vector Closing(IEntity e, vector p, int li)
	{
		if (!e)
			return vector.Zero;
		Physics ph = e.GetPhysics();
		if (!ph || !ph.IsDynamic())
			return vector.Zero;
		vector vo = ph.GetVelocityAt(p);
		if (!Sane(vo, 1e4))
			return vector.Zero;
		if (vo.Length() > s_fMaxSurfaceSpeed)
			vo = vo.Normalized() * s_fMaxSurfaceSpeed;
		return vo - LinkVel(li);
	}

	static float s_fUnderFloor = 0.25;	//!< m: a link this far below a floor-like plane is really under it
	static const float RAY_OUT = 0.3;	//!< m: the confirming ray starts this far out along the normal
	int m_iRays;						//!< confirming rays cast / confirmed (diagnostic)
	int m_iRaysOk;

	//! the ENGINE reports a contact on one of our proxies (link li, its proxy entity). A surface we already know
	//! (this object, here) is only refreshed. A NEW one is MEASURED: one ray from the proxy's centre (the engine
	//! keeps the proxy out of things) through the contact point - where it meets the object is the surface, its
	//! normal (facing the proxy) the way out. If the proxy is itself inside (a deep start) the ray cannot tell: the
	//! engine's normal is used (floor-like = up unless the link is clearly underneath) as a short-lived guess
	int m_iDynLog;		//!< DIAGNOSTIC: contacts with moving objects logged (the first few per ragdoll)

	//! DIAGNOSTIC (stuck in a car, no planes in the trace): a contact with a moving object, what became of it
	protected void LogDynContact(int li, IEntity other, Contact contact, string what)
	{
		if (m_iDynLog >= 20 || !other || !ARAG_Log.Verbose())
			return;
		Physics ph = other.GetPhysics();
		if (!ph || !ph.IsDynamic())
			return;
		m_iDynLog++;
		ARAG_Log.V(string.Format("[ActiveRagdoll][world] contact %1: link %2 with %3 (root %4, %5 kg, %6 m/s) at %7, engine normal %8 -> %9", m_iDynLog, li, other,
			other.GetRootParent(), ph.GetMass(), ph.GetVelocity().Length(), contact.Position, contact.Normal, what), LogLevel.WARNING);
	}

	void OnContact(int li, IEntity proxy, IEntity other, Contact contact)
	{
		if (!m_Fs || li < 0 || li >= m_Fs.m_aL.Count())
			return;
		if (!Wanted(other))
		{
			LogDynContact(li, other, contact, "NOT WANTED (filtered)");
			return;
		}
		vector p = contact.Position;
		vector n = contact.Normal;
		if (!Sane(p, 1e6) || !Sane(n, 2) || n.LengthSq() < 1e-6)
			return;
		n.Normalize();
		float now = Now();
		int oldest = -1;
		float oldT = 1e9;
		int count = 0;
		for (int i = 0; i < m_aPl.Count(); i++)
		{
			if (m_aPl[i] != li)
				continue;
			count++;
			if (m_aPe[i] == other && Math.AbsFloat(vector.Dot(m_aPn[i], n)) > 0.9 && vector.Distance(m_aPp[i], p) < 0.08)
			{
				m_aPt[i] = now;		// known: still there
				return;
			}
			if (m_aPt[i] < oldT)
			{
				oldT = m_aPt[i];
				oldest = i;
			}
		}
		// MEASURE it: along the contact's normal line, from RAY_OUT on the proxy's side (the proxy's own origin can
		// sit at or under the floor: a foot, a body lying flat) to just past the contact
		bool ok = false;
		string guessHow = "ray";
		// a MOVING object's wall: the way out is the way it moves (the proxy may already be inside it)
		vector vcl = Closing(other, p, li);
		bool movingWall = Math.AbsFloat(n[1]) <= 0.7 && vcl.Length() > s_fMoveOrient && Math.AbsFloat(vector.Dot(n, vcl.Normalized())) > 0.3;
		if (proxy)
		{
			vector pside = proxy.GetOrigin();
			ARAG_FsLink lk = m_Fs.m_aL[li];
			vector lc = m_Fs.m_vOrigin + lk.m_vP + ARAG_FsRagdoll.MV(lk.m_R, lk.m_vCom);
			float sp = vector.Dot(pside - p, n);
			if (Math.AbsFloat(sp) < 0.01)
				sp = vector.Dot(lc - p, n);
			vector ns = n;
			if (sp < 0)
				ns = -n;
			if (Math.AbsFloat(n[1]) > 0.7 && ns[1] < 0 && vector.Dot(lc - p, -ns) > -s_fUnderFloor)
				ns = -ns;		// a floor: from above, unless the link is clearly underneath
			if (movingWall)
			{
				ns = n;
				if (vector.Dot(ns, vcl) < 0)
					ns = -n;
			}
			vector a = p + ns * RAY_OUT;
			{
				vector b = p - ns * 0.15;
				m_eOnly = other;
				m_Ray.Start = a;
				m_Ray.End = b;
				m_Ray.Flags = TraceFlags.ENTS;
				m_Ray.LayerMask = EPhysicsLayerDefs.Ragdoll;
				m_Ray.TraceEnt = null;
				m_Ray.TraceNorm = vector.Zero;
				float fr = GetGame().GetWorld().TraceMove(m_Ray, FilterOnly);
				m_eOnly = null;
				m_iRays++;
				vector tn = m_Ray.TraceNorm;
				if (m_Ray.TraceEnt && fr > 0.001 && fr < 1 && Sane(tn, 2) && tn.LengthSq() > 1e-6)
				{
					p = a + (b - a) * fr;
					tn.Normalize();
					if (vector.Dot(tn, a - p) < 0)
						tn = -tn;
					n = tn;
					ok = true;
					m_iRaysOk++;
				}
			}
		}
		if (!ok)
		{
			// a GUESS: floor-like = up (unless the link is clearly underneath), else the proxy's side
			ARAG_FsLink l = m_Fs.m_aL[li];
			vector cw = m_Fs.m_vOrigin + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_vCom);
			if (Math.AbsFloat(n[1]) > 0.7)
			{
				if (n[1] < 0)
					n = -n;
				if (vector.Dot(cw - p, n) < -s_fUnderFloor)
					n = -n;
			}
			else
			{
				vector side = cw;
				if (proxy)
					side = proxy.GetOrigin();
				if (movingWall)
				{
					if (vector.Dot(n, vcl) < 0)
						n = -n;
				}
				else if (vector.Dot(side - p, n) < 0)
					n = -n;
			}
			// THE SAME OBJECT'S CONFIRMED SURFACES decide which way a guess faces: a guess comes when his proxy is
			// already inside, and the proxy's side then turned it INWARD (a car's bumper: three planes pushing him
			// into the car against the ray-confirmed ones pushing out - held there, the car stopped like on a post).
			// Else, for a moving object, the side away from its centre of mass
			guessHow = "guess";
			bool matched = false;
			for (int g = 0; g < m_aPl.Count(); g++)
			{
				if (!m_aPv[g] || m_aPe[g] != other || vector.Distance(m_aPp[g], p) > s_fGuessMatch)
					continue;
				float al = vector.Dot(m_aPn[g], n);
				if (Math.AbsFloat(al) < 0.5)
					continue;
				if (al < 0)
				{
					n = -n;
					guessHow = "guess, FLIPPED to match a confirmed plane";
				}
				else
					guessHow = "guess, matches a confirmed plane";
				matched = true;
				break;
			}
			Physics gph = other.GetPhysics();
			if (!matched && gph && gph.IsDynamic())
			{
				vector outw = p - FromObj(other, gph.GetCenterOfMass(), true);
				float ol = outw.Length();
				if (ol > 0.05 && Math.AbsFloat(vector.Dot(n, outw)) > 0.15 * ol)
				{
					if (vector.Dot(n, outw) < 0)
					{
						n = -n;
						guessHow = "guess, FLIPPED away from the object's centre";
					}
					else
						guessHow = "guess, faces away from the object's centre";
				}
			}
		}
		if (Math.AbsFloat(n[1]) > 0.7)
		{
			if (!FloorSurfaceOk(li, other, p, n))
			{
				if (m_iDynLog < 20 && ARAG_Log.Verbose())
					LogDynContact(li, other, contact, string.Format("floor-like %1 REJECTED (underside of a known floor)", n));
				return;
			}
			// it may have removed planes: count this link's again
			count = 0;
			oldest = -1;
			oldT = 1e9;
			for (int q = 0; q < m_aPl.Count(); q++)
			{
				if (m_aPl[q] != li)
					continue;
				count++;
				if (m_aPt[q] < oldT)
				{
					oldT = m_aPt[q];
					oldest = q;
				}
			}
		}
		int at = -1;
		if (count >= MAX_PLANES && oldest >= 0)
			at = oldest;
		else
		{
			m_aPl.Insert(li);
			m_aPp.Insert(p);
			m_aPn.Insert(n);
			m_aPpL.Insert(vector.Zero);
			m_aPnL.Insert(vector.Zero);
			m_aPe.Insert(other);
			m_aPt.Insert(now);
			m_aPv.Insert(ok);
			m_aPb.Insert(0);
			m_aPc.Insert(vector.Zero);
			at = m_aPl.Count() - 1;
		}
		m_aPl[at] = li;
		m_aPp[at] = p;
		m_aPn[at] = n;
		m_aPpL[at] = ToObj(other, p, true);
		m_aPnL[at] = ToObj(other, n, false);
		m_aPe[at] = other;
		m_aPt[at] = now;
		m_aPv[at] = ok;
		m_aPb[at] = 0;	// a new surface (a known one returned above)
		if (m_iDynLog < 20 && ARAG_Log.Verbose())
			LogDynContact(li, other, contact, string.Format("NEW plane at %1 normal %2 (%3, moving wall %4, closing %5 m/s)", p, n, guessHow, movingWall, vcl.Length()));
	}

	//! a HORIZONTAL surface (p, n) of object e for link li: is it a floor we may use? Not if this object already has
	//! an UPWARD surface for this link at the same spot that is higher (then this one is its underside, or - facing
	//! down at about that height - the floor seen from below). A new upward surface that is higher replaces those
	bool FloorSurfaceOk(int li, IEntity e, vector p, vector n)
	{
		for (int k = m_aPl.Count() - 1; k >= 0; k--)
		{
			if (m_aPl[k] != li || m_aPe[k] != e)
				continue;
			vector pn = m_aPn[k];
			if (pn[1] < 0.7)
				continue;		// only known FLOORS decide
			vector d = p - m_aPp[k];
			float dh = d[1];
			d[1] = 0;
			if (d.Length() > s_fSameSpot)
				continue;
			if (n[1] < 0 && Math.AbsFloat(dh) < 0.1)
				return false;	// the known floor, seen from below
			if (n[1] > 0 && dh < -0.05 && dh > -s_fSlabDepth)
				return false;	// under a known floor: its underside
		}
		if (n[1] > 0)
		{
			// a higher floor here: the lower "floors" and the downward copies of this one go
			for (int j = m_aPl.Count() - 1; j >= 0; j--)
			{
				if (m_aPl[j] != li || m_aPe[j] != e)
					continue;
				vector qn = m_aPn[j];
				if (Math.AbsFloat(qn[1]) < 0.7)
					continue;
				vector dq = m_aPp[j] - p;
				float dqh = dq[1];
				dq[1] = 0;
				if (dq.Length() > s_fSameSpot)
					continue;
				bool under = qn[1] > 0 && dqh < -0.05 && dqh > -s_fSlabDepth;
				bool below = qn[1] < 0 && Math.AbsFloat(dqh) < 0.1;
				if (under || below)
					RemovePlane(j);
			}
		}
		return true;
	}

	protected void RemovePlane(int k)
	{
		m_aPl.Remove(k);
		m_aPp.Remove(k);
		m_aPn.Remove(k);
		m_aPpL.Remove(k);
		m_aPnL.Remove(k);
		m_aPe.Remove(k);
		m_aPt.Remove(k);
		m_aPv.Remove(k);
		m_aPb.Remove(k);
		m_aPc.Remove(k);
	}

	//! DIAGNOSTIC: what link li's spheres stand on (world planes: confirmed / guessed; the ground)
	string LinkState(int li)
	{
		ARAG_FsLink l = m_Fs.m_aL[li];
		int onW = 0;
		int onG = 0;
		for (int c = 0; c < l.m_aCp.Count(); c++)
		{
			if (c < l.m_aWOn.Count() && l.m_aWOn[c])
				onW++;
			if (c < l.m_aHas.Count() && l.m_aHas[c])
				onG++;
		}
		int conf = 0;
		int guess = 0;
		for (int k = 0; k < m_aPl.Count(); k++)
		{
			if (m_aPl[k] != li)
				continue;
			if (m_aPv[k])
				conf++;
			else
				guess++;
		}
		return string.Format("%1 of %2 spheres on objects, %3 on the ground; planes %4 confirmed, %5 guessed", onW, l.m_aCp.Count(), onG, conf, guess);
	}

	//! DIAGNOSTIC (a blow-up): every plane, one line each
	string Dump()
	{
		string s = string.Format("%1 planes, %2 spheres touching, confirming rays %3 / %4 hit", m_aPl.Count(), m_iTouching, m_iRaysOk, m_iRays);
		for (int k = 0; k < m_aPl.Count(); k++)
		{
			string what = "?";
			if (m_aPe[k])
				what = m_aPe[k].ClassName();
			string conf = "guess";
			if (m_aPv[k])
				conf = "ray";
			s += string.Format("\n    %1: %2 n %3 at %4, %5, age %6 s", m_Fs.m_aL[m_aPl[k]].m_sName, what, m_aPn[k], m_aPp[k], conf, Math.Round((Now() - m_aPt[k]) * 100) * 0.01);
		}
		return s;
	}

	//! once a frame, before the solver steps: each sphere takes its deepest plane within reach
	void Update(float dt)
	{
		if (!m_Fs)
			return;
		BaseWorld w = GetGame().GetWorld();
		vector org = m_Fs.m_vOrigin;
		m_fClock += dt;
		float now = Now();
		// every plane where its object is NOW (it may have moved: a car, a door)
		IEntity peLast = null;
		vector peM[4];
		for (int pk = 0; pk < m_aPl.Count(); pk++)
		{
			m_aPc[pk] = vector.Zero;
			IEntity pe = m_aPe[pk];
			if (!pe)
				continue;
			if (pe != peLast)
			{
				pe.GetWorldTransform(peM);	// once per object (its planes are listed together, mostly)
				peLast = pe;
			}
			vector pnl = m_aPnL[pk];
			vector nw = peM[0] * pnl[0] + peM[1] * pnl[1] + peM[2] * pnl[2];
			if (nw.LengthSq() < 1e-8)
				continue;
			vector ppl = m_aPpL[pk];
			m_aPp[pk] = peM[0] * ppl[0] + peM[1] * ppl[1] + peM[2] * ppl[2] + peM[3];
			m_aPn[pk] = nw.Normalized();
			if (Math.AbsFloat(m_aPn[pk][1]) <= 0.7)
				m_aPc[pk] = Closing(pe, m_aPp[pk], m_aPl[pk]);	// a wall: once a frame, not per sphere
		}
		for (int e = m_aPl.Count() - 1; e >= 0; e--)
		{
			float life = s_fGuessLife;
			if (m_aPv[e])
				life = s_fPlaneLife;
			bool keep = m_aPe[e] && now - m_aPt[e] <= life && PlaneNear(e, s_fKeep);
			if (!keep)
			{
				m_aPl.Remove(e);
				m_aPp.Remove(e);
				m_aPn.Remove(e);
				m_aPpL.Remove(e);
				m_aPnL.Remove(e);
				m_aPv.Remove(e);
				m_aPb.Remove(e);
				m_aPc.Remove(e);
				m_aPe.Remove(e);
				m_aPt.Remove(e);
			}
		}
		m_iPlanes = m_aPl.Count();
		m_iTouching = 0;
		int nLinks = m_Fs.m_aL.Count();
		while (m_aByLink.Count() < nLinks)
			m_aByLink.Insert(new array<int>());
		for (int bl = 0; bl < nLinks; bl++)
			m_aByLink[bl].Clear();
		for (int bp = 0; bp < m_aPl.Count(); bp++)
		{
			if (m_aPl[bp] >= 0 && m_aPl[bp] < nLinks)
				m_aByLink[m_aPl[bp]].Insert(bp);
		}
		for (int i = 0; i < m_Fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = m_Fs.m_aL[i];
			for (int c = 0; c < l.m_aCp.Count(); c++)
			{
				vector cw = org + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_aCp[c]);
				float r = l.m_aCr[c];
				int best = -1;
				float bestPen = -s_fReach;
				array<int> mine = m_aByLink[i];
				for (int mk = 0; mk < mine.Count(); mk++)
				{
					int k = mine[mk];
					if (!OnPlane(k, cw, r))
						continue;
					float pen = r + m_Fs.m_fMargin - vector.Dot(m_aPn[k], cw - m_aPp[k]);
					if (pen > bestPen)
					{
						bestPen = pen;
						best = k;
					}
				}
				bool on = best >= 0;
				if (on)
				{
					l.m_aWq[c] = m_aPp[best] + m_aPn[best] * m_Fs.m_fMargin - org;	// the surface pushed out by the margin
					l.m_aWn[c] = m_aPn[best];
					vector vs = vector.Zero;
					Physics ph = m_aPe[best].GetPhysics();
					if (ph && ph.IsDynamic())
						vs = ph.GetVelocityAt(m_aPp[best]);
					if (!Sane(vs, 1e4))
						vs = vector.Zero;
					if (vs.Length() > s_fMaxSurfaceSpeed)
						vs = vs.Normalized() * s_fMaxSurfaceSpeed;
					l.m_aWv[c] = vs;
					m_iTouching++;
				}
				else
					l.m_aWHas[c] = false;
				l.m_aWOn[c] = on;
				l.m_aWJ[c] = vector.Zero;	// the engine pushes objects through the proxies; nothing to hand back
			}
		}
		// FLOOR (an entity under the pelvis, above the terrain): what the net measures his height from
		vector pelvis = m_Fs.ComWorld(0);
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
		m_fWaterDt = dt;
		UpdateWater(w);
		if (ARAG_RagdollSettings.s_bDebugDraw)
			DrawContacts();
	}

	//! world -> the object's own frame (its WORLD matrix: parts of buildings are child entities); point or direction
	protected static vector ToObj(IEntity e, vector v, bool point)
	{
		vector m[4];
		e.GetWorldTransform(m);
		if (point)
			v = v - m[3];
		return Vector(vector.Dot(m[0], v) / Math.Max(m[0].LengthSq(), 1e-9), vector.Dot(m[1], v) / Math.Max(m[1].LengthSq(), 1e-9), vector.Dot(m[2], v) / Math.Max(m[2].LengthSq(), 1e-9));
	}

	//! the object's own frame -> world
	protected static vector FromObj(IEntity e, vector v, bool point)
	{
		vector m[4];
		e.GetWorldTransform(m);
		vector w = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
		if (point)
			w = w + m[3];
		return w;
	}

	//! plane k is this sphere's (centre cw, radius r): no further sideways from its reported point than s_fSlide, and -
	//! for a WALL / SIDE only - not behind it (then the sphere is on another face of the object)
	protected bool OnPlane(int k, vector cw, float r)
	{
		vector d = cw - m_aPp[k];
		float h = vector.Dot(d, m_aPn[k]);
		vector lat = d - m_aPn[k] * h;
		if (lat.Length() > s_fSlide)
			return false;
		vector pn = m_aPn[k];
		if (Math.AbsFloat(pn[1]) > 0.7)
			return true;		// a floor / ceiling: any depth
		float behind = s_fBehindWall * r;
		float closing = vector.Dot(m_aPc[k], pn);	// (Update: once a frame)
		if (closing > 0)
			m_aPb[k] = Math.Max(m_aPb[k], closing * s_fMoveLag + r);	// a moving wall: he can be this far in
		// (kept while the plane lives: matched to the car's speed he is still inside, pushed out at the depenetration speed)
		behind = Math.Max(behind, m_aPb[k]);
		return h >= -behind;
	}

	//! some sphere of plane k's link is within gap of it (and over it)
	protected bool PlaneNear(int k, float gap)
	{
		ARAG_FsLink l = m_Fs.m_aL[m_aPl[k]];
		vector org = m_Fs.m_vOrigin;
		for (int c = 0; c < l.m_aCp.Count(); c++)
		{
			vector cw = org + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_aCp[c]);
			if (!OnPlane(k, cw, l.m_aCr[c]))
				continue;
			if (vector.Dot(m_aPn[k], cw - m_aPp[k]) - l.m_aCr[c] < gap)
				return true;
		}
		return false;
	}

	//! DEBUG (director "Debug draw"): every contact plane (a red line along its normal from its point), each sphere
	//! using one (red wire sphere); the floor under the pelvis in cyan
	protected void DrawContacts()
	{
		vector org = m_Fs.m_vOrigin;
		for (int k = 0; k < m_aPl.Count(); k++)
		{
			vector pts[2];
			pts[0] = m_aPp[k];
			pts[1] = m_aPp[k] + m_aPn[k] * 0.25;
			Shape.CreateLines(0xffff2020, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, pts, 2);
		}
		foreach (ARAG_FsLink l : m_Fs.m_aL)
		{
			for (int c = 0; c < l.m_aWOn.Count(); c++)
			{
				if (l.m_aWOn[c])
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

	//! the solver failed: no contacts from here on
	void Stop()
	{
		m_aPl.Clear();
		m_aPp.Clear();
		m_aPn.Clear();
		m_aPpL.Clear();
		m_aPnL.Clear();
		m_aPv.Clear();
		m_aPb.Clear();
		m_aPc.Clear();
		m_aPe.Clear();
		m_aPt.Clear();
		m_Fs = null;
	}

	protected float m_fWaterDt;

	protected void UpdateWater(BaseWorld w)
	{
		vector pelvis = m_Fs.ComWorld(0);
		vector sp;
		EWaterSurfaceType wt;
		vector tws[4];
		vector ext;
		// ask from below him: true = that point is under water, sp = the surface above it
		m_bWater = ChimeraWorldUtils.TryGetWaterSurface(w, pelvis - Vector(0, 1.2, 0), sp, wt, tws, ext);
		// the SEA under dry land: the point asked about is under the terrain, below sea level - not water
		if (m_bWater && sp[1] < w.GetSurfaceY(pelvis[0], pelvis[2]))
			m_bWater = false;
		m_fWaterY = sp[1];
		m_fWaterDepth = -1;
		if (m_bWater)
			m_fWaterDepth = m_fWaterY - pelvis[1];
		// the chest carries what the rest lacks: the whole body floats at s_fBuoyancy (alive)
		float mAll = m_Fs.TotalMass();
		float mChest = 0;
		foreach (ARAG_FsLink lc : m_Fs.m_aL)
		{
			if (lc.m_sName == "chest")
				mChest += lc.m_fMass;
		}
		float kChest = s_fLimbBuoyancy;
		if (mChest > 0)
			kChest = (s_fBuoyancy * mAll - s_fLimbBuoyancy * (mAll - mChest)) / mChest;
		// dead: the lungs' lift fades
		if (m_bDead)
		{
			if (m_bWater)
				m_fDeadT += m_fWaterDt;
			float fade = 1;
			if (s_fDeadFade > 0)
				fade = Math.Clamp(1 - m_fDeadT / s_fDeadFade, 0, 1);
			kChest = s_fLimbBuoyancy + (kChest - s_fLimbBuoyancy) * fade;
		}
		foreach (ARAG_FsLink l : m_Fs.m_aL)
		{
			if (!m_bWater)
			{
				l.m_vExtF = vector.Zero;
				continue;
			}
			float kb = s_fLimbBuoyancy;
			if (l.m_sName == "chest")
				kb = kChest;
			vector cw = m_Fs.m_vOrigin + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_vCom);
			float r = Math.Max(l.m_fBr, 0.08);
			float sub = Math.Clamp((m_fWaterY - cw[1] + r) / (2 * r), 0, 1);
			if (sub <= 0)
			{
				l.m_vExtF = vector.Zero;
				continue;
			}
			vector v = ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_vCom));
			vector F = Vector(0, sub * l.m_fMass * ARAG_FsRagdoll.G * kb, 0);
			F = F - v * (sub * l.m_fMass * s_fWaterDrag) - v * (sub * s_fWaterDrag2 * v.Length());
			l.m_vExtF = F;
		}
	}

	//! entity query callback (the sleep check)
	bool AddNear(IEntity e)
	{
		if (e && e.GetPhysics() && Wanted(e))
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
