//------------------------------------------------------------------------------------------------
//! SLOPE PATCH: a set of test ramps beside the director (2, 4, 6, 8 deg), for NET TESTs on sloped ground in a flat
//! world. Each ramp is ONE static box (collision: the game's characters walk up it before the take-over); our
//! solver reads the same surface as its ground (height + normal), exactly - no terrain involved.
//!
//! Built on the first slope job and kept for the session. Drawn (edges) with Debug draw.
//------------------------------------------------------------------------------------------------
class ARAG_SlopeRamp
{
	vector m_vStart;	//!< the foot of the ramp, middle of its width (world; y = the ground there)
	vector m_vUp;		//!< horizontal unit vector up the ramp
	vector m_vRight;	//!< horizontal, across
	float m_fTan;		//!< rise per m
	float m_fLen;		//!< horizontal length, m
	float m_fHalfW;
	IEntity m_Ent;
}

class ARAG_SlopePatch
{
	static ref array<ref ARAG_SlopeRamp> s_aRamps;
	static const float LEN = 30;
	static const float WIDTH = 16;		//!< 3 soldier lanes (ARAG_NetTest.LANE 5 m)
	static const float GAP = 4;
	static const float THICK = 2;		//!< box thickness under the surface

	static bool Exists()
	{
		return s_aRamps && !s_aRamps.IsEmpty();
	}

	//! one of our ramp boxes (the solver reads them exactly; world-object contacts skip them)
	static bool IsRamp(IEntity e)
	{
		if (!s_aRamps)
			return false;
		foreach (ARAG_SlopeRamp r : s_aRamps)
		{
			if (r.m_Ent == e)
				return true;
		}
		return false;
	}

	//! the four ramps, side by side, starting 20 m to the director's right, rising away from him
	static bool Build(ARAG_TestDirectorEntity dir)
	{
		if (Exists())
			return true;
		s_aRamps = {};
		vector mat[4];
		dir.GetWorldTransform(mat);
		vector fwd = mat[2];
		fwd[1] = 0;
		if (fwd.LengthSq() < 0.001)
			fwd = vector.Forward;
		fwd.Normalize();
		vector right = Vector(fwd[2], 0, -fwd[0]);
		array<float> deg = {2, 4, 6, 8};
		BaseWorld w = dir.GetWorld();
		for (int i = 0; i < deg.Count(); i++)
		{
			ARAG_SlopeRamp r = new ARAG_SlopeRamp();
			vector st = mat[3] + right * (20 + WIDTH * 0.5 + i * (WIDTH + GAP)) + fwd * 4;
			st[1] = w.GetSurfaceY(st[0], st[2]);
			r.m_vStart = st;
			r.m_vUp = fwd;
			r.m_vRight = right;
			r.m_fTan = Math.Tan(deg[i] * Math.DEG2RAD);
			r.m_fLen = LEN;
			r.m_fHalfW = WIDTH * 0.5;
			r.m_Ent = SpawnBox(w, r);
			if (!r.m_Ent)
			{
				ARAG_Log.V("[ActiveRagdoll][slope] a ramp did not build", LogLevel.ERROR);
				return false;
			}
			s_aRamps.Insert(r);
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][slope] SLOPE PATCH: ramps of 2, 4, 6, 8 deg, %1 m long, %2 m wide, from %3 m to the director's right", LEN, WIDTH, 20), LogLevel.WARNING);
		return true;
	}

	//! one static box whose top face is the ramp surface
	protected static IEntity SpawnBox(BaseWorld w, ARAG_SlopeRamp r)
	{
		float th = Math.Atan2(r.m_fTan, 1);
		vector ut = r.m_vUp * Math.Cos(th) + vector.Up * Math.Sin(th);	// up the slope, along the surface
		vector n = r.m_vUp * -Math.Sin(th) + vector.Up * Math.Cos(th);	// the surface normal
		vector x = Cross(n, ut);	// X x Y = Z with Y = n, Z = ut
		float sl = r.m_fLen / Math.Cos(th);
		vector topMid = r.m_vStart + r.m_vUp * (r.m_fLen * 0.5) + vector.Up * (r.m_fTan * r.m_fLen * 0.5);
		EntitySpawnParams p = new EntitySpawnParams();
		p.TransformMode = ETransformMode.WORLD;
		p.Transform[0] = x;
		p.Transform[1] = n;
		p.Transform[2] = ut;
		p.Transform[3] = topMid - n * (THICK * 0.5);
		IEntity e = GetGame().SpawnEntity(ARAG_LabFloor, w, p);
		if (!e)
			return null;
		ref PhysicsGeomDef geoms[1];
		autoptr PhysicsGeomDef gd = new PhysicsGeomDef("", PhysicsGeom.CreateBox(Vector(r.m_fHalfW * 2, THICK, sl)), ARAG_BenchLane.MAT_GRIP, EPhysicsLayerPresets.Main | EPhysicsLayerDefs.Ragdoll | EPhysicsLayerDefs.Dynamic);
		geoms[0] = gd;
		if (!Physics.CreateStaticEx(e, geoms))
		{
			SCR_EntityHelper.DeleteEntityAndChildren(e);
			return null;
		}
		return e;
	}

	protected static vector Cross(vector a, vector b)
	{
		return Vector(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
	}

	//! the highest ramp surface over this world point (false = not over a ramp); n = its normal
	static bool Surface(vector wp, out float h, out vector n)
	{
		h = -1e9;
		n = vector.Up;
		if (!Exists())
			return false;
		bool on = false;
		foreach (ARAG_SlopeRamp r : s_aRamps)
		{
			vector d = wp - r.m_vStart;
			d[1] = 0;
			float s = vector.Dot(d, r.m_vUp);
			float l = vector.Dot(d, r.m_vRight);
			if (s < 0 || s > r.m_fLen || Math.AbsFloat(l) > r.m_fHalfW)
				continue;
			float y = r.m_vStart[1] + s * r.m_fTan;
			if (y > h)
			{
				h = y;
				vector nn = r.m_vUp * -r.m_fTan + vector.Up;
				n = nn.Normalized();
				on = true;
			}
		}
		return on;
	}

	//! the ground at a world point: the terrain, or a ramp above it
	static float GroundAt(BaseWorld w, vector wp)
	{
		float t = w.GetSurfaceY(wp[0], wp[2]);
		float h;
		vector n;
		if (Surface(wp, h, n) && h > t)
			return h;
		return t;
	}

	//! where a NET TEST soldier stands: on the ramp nearest 'slope' (rise per m), 'offset' m across, 'up' m up it
	static bool Spot(float slope, float offset, float up, out vector pos, out vector uphill, out float tanUsed)
	{
		if (!Exists())
			return false;
		ARAG_SlopeRamp best;
		foreach (ARAG_SlopeRamp r : s_aRamps)
		{
			if (!best || Math.AbsFloat(r.m_fTan - slope) < Math.AbsFloat(best.m_fTan - slope))
				best = r;
		}
		pos = best.m_vStart + best.m_vRight * Math.Clamp(offset, -best.m_fHalfW + 1, best.m_fHalfW - 1) + best.m_vUp * up;
		pos[1] = best.m_vStart[1] + up * best.m_fTan;
		uphill = best.m_vUp;
		tanUsed = best.m_fTan;
		return true;
	}

	//! the ramps' outlines (Debug draw)
	static void Draw()
	{
		if (!Exists() || !ARAG_RagdollSettings.s_bDebugDraw)
			return;
		foreach (ARAG_SlopeRamp r : s_aRamps)
		{
			vector a = r.m_vStart - r.m_vRight * r.m_fHalfW;
			vector b = r.m_vStart + r.m_vRight * r.m_fHalfW;
			vector rise = r.m_vUp * r.m_fLen + vector.Up * (r.m_fTan * r.m_fLen);
			vector pts[5];
			pts[0] = a;
			pts[1] = b;
			pts[2] = b + rise;
			pts[3] = a + rise;
			pts[4] = a;
			Shape.CreateLines(0xff40ff40, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, pts, 5);
			for (int k = 1; k < 6; k++)
			{
				vector q[2];
				q[0] = a + rise * (k / 6.0);
				q[1] = b + rise * (k / 6.0);
				Shape.CreateLines(0xff40ff40, ShapeFlags.ONCE, q, 2);
			}
		}
	}
}
