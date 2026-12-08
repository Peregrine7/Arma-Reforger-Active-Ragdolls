//------------------------------------------------------------------------------------------------
//! SLOPE PATCH builder (dev): spawns the test ramps ARAG_SlopePatch reads (that part ships with the mod)
//------------------------------------------------------------------------------------------------
//! a static floor / ramp box the lab and release tests spawn
class ARAG_LabFloorClass : GenericEntityClass
{
}

class ARAG_LabFloor : GenericEntity
{
}

class ARAG_SlopePatchBuild
{
	static const string MAT_GRIP = "{5D19E7B3A2C64F12}Materials/ARAG_RagdollGrip.gamemat";

	//! the four ramps, side by side, starting 20 m to the director's right, rising away from him
	static bool Build(ARAG_TestDirectorEntity dir)
	{
		if (ARAG_SlopePatch.Exists())
			return true;
		ARAG_SlopePatch.s_aRamps = {};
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
			vector st = mat[3] + right * (20 + ARAG_SlopePatch.WIDTH * 0.5 + i * (ARAG_SlopePatch.WIDTH + ARAG_SlopePatch.GAP)) + fwd * 4;
			st[1] = w.GetSurfaceY(st[0], st[2]);
			r.m_vStart = st;
			r.m_vUp = fwd;
			r.m_vRight = right;
			r.m_fTan = Math.Tan(deg[i] * Math.DEG2RAD);
			r.m_fLen = ARAG_SlopePatch.LEN;
			r.m_fHalfW = ARAG_SlopePatch.WIDTH * 0.5;
			r.m_Ent = SpawnBox(w, r);
			if (!r.m_Ent)
			{
				ARAG_Log.V("[ActiveRagdoll][slope] a ramp did not build", LogLevel.ERROR);
				return false;
			}
			ARAG_SlopePatch.s_aRamps.Insert(r);
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][slope] SLOPE PATCH: ramps of 2, 4, 6, 8 deg, %1 m long, %2 m wide, from %3 m to the director's right", ARAG_SlopePatch.LEN, ARAG_SlopePatch.WIDTH, 20), LogLevel.WARNING);
		return true;
	}

	//! one static box whose top face is the ramp surface
	protected static IEntity SpawnBox(BaseWorld w, ARAG_SlopeRamp r)
	{
		float th = Math.Atan2(r.m_fTan, 1);
		vector ut = r.m_vUp * Math.Cos(th) + vector.Up * Math.Sin(th);	// up the slope, along the surface
		vector n = r.m_vUp * -Math.Sin(th) + vector.Up * Math.Cos(th);	// the surface normal
		vector x = ARAG_SlopePatch.Cross(n, ut);	// X x Y = Z with Y = n, Z = ut
		float sl = r.m_fLen / Math.Cos(th);
		vector topMid = r.m_vStart + r.m_vUp * (r.m_fLen * 0.5) + vector.Up * (r.m_fTan * r.m_fLen * 0.5);
		EntitySpawnParams p = new EntitySpawnParams();
		p.TransformMode = ETransformMode.WORLD;
		p.Transform[0] = x;
		p.Transform[1] = n;
		p.Transform[2] = ut;
		p.Transform[3] = topMid - n * (ARAG_SlopePatch.THICK * 0.5);
		IEntity e = GetGame().SpawnEntity(ARAG_LabFloor, w, p);
		if (!e)
			return null;
		ref PhysicsGeomDef geoms[1];
		autoptr PhysicsGeomDef gd = new PhysicsGeomDef("", PhysicsGeom.CreateBox(Vector(r.m_fHalfW * 2, ARAG_SlopePatch.THICK, sl)), ARAG_SlopePatchBuild.MAT_GRIP, EPhysicsLayerPresets.Main | EPhysicsLayerDefs.Ragdoll | EPhysicsLayerDefs.Dynamic);
		geoms[0] = gd;
		if (!Physics.CreateStaticEx(e, geoms))
		{
			SCR_EntityHelper.DeleteEntityAndChildren(e);
			return null;
		}
		return e;
	}
}
