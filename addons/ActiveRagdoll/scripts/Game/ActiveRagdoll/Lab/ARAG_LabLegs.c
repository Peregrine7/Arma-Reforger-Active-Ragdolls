//------------------------------------------------------------------------------------------------
//! JITTER LAB "legs" scenario: PELVIS DOWN, two legs, PASSIVE - the engine physics of the lower ragdoll with no
//! control at all. Seven bodies: pelvis (+ the upper body's weight as a box in the pelvis's own body), two
//! thighs, two shins, two four-sphere feet. Hips, knees and ankles are engine joints (type per joint, below).
//! Free standing by default (no harness). Recorded every physics step (rec_N.csv / meta_N.txt, tag "legs").
//! Debug drawn - no skin.
//!
//! Job keys (all optional):
//!   foot_mass 1.1  shin_mass 3.5  thigh_mass 8  pelvis_mass 10  load 30 (the upper body, part of the pelvis body)
//!   hip_j / knee_j / ankle_j   joint type: 0 LOCKED HINGE (about Right, limits lock_lo..lock_hi deg, default 0..0),
//!             1 locked 6DOF, 2 weld (fixed joint), 3 hinge with its normal range (hip -30..90, knee -130..0,
//!             ankle -45..25: passive, it will fold)
//!   lock_lo / lock_hi  deg, the locked hinge's limits;  hinge_soft 0.9 / hinge_bias 0.3 / hinge_relax 1
//!   sole_r 0.025  sole_len 0.26  sole_half 0.035  (four spheres per foot)   ankle_h 0.075   hip_half 0.10
//!   floor 1 = a static box floor instead of the terrain
//!   harness 1 = the pelvis held upright over its spot by a world joint, up / down free
//!   settle 1 s before recording starts
//------------------------------------------------------------------------------------------------
class ARAG_LabLegs : ARAG_BenchLane
{
	static const float SHIN_R = 0.045;
	static const float SHIN_H = 0.34;
	static const float THIGH_R = 0.06;
	static const float THIGH_H = 0.30;
	static const vector PELVIS_SIZE = "0.32 0.18 0.20";
	static const vector LOAD_SIZE = "0.30 0.40 0.20";

	// options (set before Build)
	float m_fFootMass = 1.1;
	float m_fShinMass = 3.5;
	float m_fThighMass = 8;
	float m_fPelvisMass = 10;
	float m_fLoad = 30;
	int m_iHipJ;
	int m_iKneeJ;
	int m_iAnkleJ;
	float m_fLockLo = 0;
	float m_fLockHi = 0;
	float m_fHingeSoft = 0.9;
	float m_fHingeBias = 0.3;
	float m_fHingeRelax = 1;
	float m_fSoleR = 0.025;
	float m_fSoleLen = 0.26;
	float m_fSoleHalf = 0.035;
	float m_fAnkleH = 0.075;
	float m_fHipHalf = 0.10;
	bool m_bFloor;
	bool m_bHarness;
	float m_fConeSwing;		//!< deg, cone-twist swing span (0 = locked)
	float m_fConeTwist;
	float m_fDofRange = 30;	//!< deg, type 6: the 6DOF's turning free within +-this
	int m_iChainN = 2;		//!< type 8: hinges in the chain (2 = flex + abduction, 3 = + twist)
	float m_fLinkMass = 1;	//!< kg, each link body between the chain's hinges
	float m_fLinkR = 0.02;	//!< m, link sphere radius (its turning inertia; it collides with nothing)
	float m_fLinkOff = 0;	//!< m, each next hinge of the chain this far BELOW the last (0 = all on one point)
	bool m_bChainFree;		//!< type 8: the hinges free within +-chain_range (else locked)
	float m_fChainRange = 30;
	float m_fMaxSpeed;

	protected ARAG_LabFloor m_Floor;
	protected vector m_vFloorTop;
	protected vector m_vPelvisCom;
	protected float m_fWeight;
	protected Physics6DOFJoint m_Harness;

	// bodies: 0 footL 1 footR 2 shinL 3 shinR 4 thighL 5 thighR 6 pelvis
	protected ref array<ARAG_LabLegBody> m_aB = {};
	protected ref array<string> m_aBName = {"footL", "footR", "shinL", "shinR", "thighL", "thighR", "pelvis"};
	protected ref array<float> m_aBMass = {};
	// joints: ankleL ankleR kneeL kneeR hipL hipR
	protected ref array<PhysicsJoint> m_aJ = {};
	protected ref array<string> m_aJName = {};
	protected ref array<ARAG_LabLegBody> m_aJA = {};
	protected ref array<ARAG_LabLegBody> m_aJB = {};
	protected ref array<vector> m_aJPa = {};	//!< pivot, body A local (entity coords)
	protected ref array<vector> m_aJPb = {};

	// recording
	protected ref FileHandle m_File;
	protected int m_iRows;
	protected int m_iStep;
	protected float m_fRecT;

	override protected ARAG_BenchBody NewBody(EntitySpawnParams params)
	{
		return ARAG_BenchBody.Cast(GetGame().SpawnEntity(ARAG_LabLegBody, GetGame().GetWorld(), params));
	}

	bool Recording()
	{
		return m_File != null;
	}

	bool Build(vector origin)
	{
		m_sId = "LEGS";
		m_vOrigin = origin;
		float g0 = Ground(origin);
		if (m_bFloor)
		{
			EntitySpawnParams fp = new EntitySpawnParams();
			fp.TransformMode = ETransformMode.WORLD;
			vector flm[4];
			Upright(Vector(origin[0], g0 + 0.10, origin[2]), flm);
			for (int fr = 0; fr < 4; fr++)
				fp.Transform[fr] = flm[fr];
			m_Floor = ARAG_LabFloor.Cast(GetGame().SpawnEntity(ARAG_LabFloor, GetGame().GetWorld(), fp));
			if (!m_Floor)
				return false;
			ref PhysicsGeomDef fgeoms[1];
			autoptr PhysicsGeomDef fgd = new PhysicsGeomDef("", PhysicsGeom.CreateBox(Vector(2, 0.2, 2)), MAT_BODY, EPhysicsLayerDefs.Ragdoll | EPhysicsLayerDefs.Dynamic);
			fgeoms[0] = fgd;
			if (!Physics.CreateStaticEx(m_Floor, fgeoms))
				return false;
			g0 = g0 + 0.20;
			m_vFloorTop = Vector(origin[0], g0, origin[2]);
		}

		// FEET first (body 0 is the lane clock): four spheres each, body-local x Right, y Forward, z Down
		vector size = Vector(m_fSoleR, m_fSoleLen, m_fSoleHalf);
		array<float> sides = {-1, 1};
		vector ankles[2];
		vector knees[2];
		vector hips[2];
		for (int s = 0; s < 2; s++)
		{
			vector c = Vector(origin[0], 0, origin[2]) + vector.Right * (sides[s] * m_fHipHalf);
			vector fm[4];
			fm[0] = vector.Right;
			fm[1] = vector.Forward;
			fm[2] = vector.Up * -1;
			fm[3] = Vector(c[0], g0 + m_fSoleR + 0.003, c[2]);
			ARAG_LabLegBody foot = ARAG_LabLegBody.Cast(SpawnBody(fm, 6, size, m_fFootMass, MAT_GRIP, 0));
			if (!foot)
				return false;
			m_aB.Insert(foot);
			ankles[s] = Vector(c[0], g0 + m_fAnkleH, c[2]) - vector.Forward * 0.05;
		}
		for (int s2 = 0; s2 < 2; s2++)
		{
			vector sm[4];
			Upright(ankles[s2] + vector.Up * (0.01 + SHIN_R + SHIN_H * 0.5), sm);
			ARAG_LabLegBody shin = ARAG_LabLegBody.Cast(SpawnBody(sm, 1, Vector(SHIN_R, SHIN_H, 0), m_fShinMass, MAT_BODY, 0));
			if (!shin)
				return false;
			m_aB.Insert(shin);
			knees[s2] = sm[3] + vector.Up * (SHIN_H * 0.5 + SHIN_R);
		}
		for (int s3 = 0; s3 < 2; s3++)
		{
			vector tm[4];
			Upright(knees[s3] + vector.Up * (0.01 + THIGH_R + THIGH_H * 0.5), tm);
			ARAG_LabLegBody thigh = ARAG_LabLegBody.Cast(SpawnBody(tm, 1, Vector(THIGH_R, THIGH_H, 0), m_fThighMass, MAT_BODY, 0));
			if (!thigh)
				return false;
			m_aB.Insert(thigh);
			hips[s3] = tm[3] + vector.Up * (THIGH_H * 0.5 + THIGH_R);
		}
		// PELVIS (+ the upper body's weight as a second box shape in the same body, centre of mass combined)
		vector hipMid = (hips[0] + hips[1]) * 0.5;
		vector pm[4];
		Upright(hipMid + vector.Up * (PELVIS_SIZE[1] * 0.5 + 0.01), pm);
		float pelvisMass = m_fPelvisMass;
		m_vPelvisCom = vector.Zero;
		if (m_fLoad > 0)
		{
			vector loadL = Vector(0, PELVIS_SIZE[1] * 0.5 + LOAD_SIZE[1] * 0.5 + 0.005, 0);
			m_aSpawnExtra = {};
			PhysicsGeomDef glb = new PhysicsGeomDef("", PhysicsGeom.CreateBox(LOAD_SIZE), MAT_BODY, EPhysicsLayerDefs.Ragdoll);
			glb.Frame[0] = Vector(1, 0, 0);
			glb.Frame[1] = Vector(0, 1, 0);
			glb.Frame[2] = Vector(0, 0, 1);
			glb.Frame[3] = loadL;
			m_aSpawnExtra.Insert(glb);
			pelvisMass = m_fPelvisMass + m_fLoad;
			m_vPelvisCom = loadL * (m_fLoad / pelvisMass);
			m_vSpawnCom = m_vPelvisCom;
		}
		ARAG_LabLegBody pelvis = ARAG_LabLegBody.Cast(SpawnBody(pm, 0, PELVIS_SIZE, pelvisMass, MAT_BODY, 0));
		m_vSpawnCom = vector.Zero;
		m_aSpawnExtra = null;
		if (!pelvis)
			return false;
		m_aB.Insert(pelvis);
		m_aBMass = {m_fFootMass, m_fFootMass, m_fShinMass, m_fShinMass, m_fThighMass, m_fThighMass, pelvisMass};
		m_fWeight = (2 * (m_fFootMass + m_fShinMass + m_fThighMass) + pelvisMass) * 9.81;

		// JOINTS (frames relative to each body's centre of mass: the engine anchors joints there)
		array<string> sideName = {"L", "R"};
		for (int j = 0; j < 2; j++)
		{
			if (!AddJoint("ankle" + sideName[j], m_iAnkleJ, m_aB[2 + j], vector.Zero, m_aB[j], vector.Zero, ankles[j], -45, 25))
				return false;
		}
		for (int j2 = 0; j2 < 2; j2++)
		{
			if (!AddJoint("knee" + sideName[j2], m_iKneeJ, m_aB[4 + j2], vector.Zero, m_aB[2 + j2], vector.Zero, knees[j2], -130, 0))
				return false;
		}
		for (int j3 = 0; j3 < 2; j3++)
		{
			if (!AddJoint("hip" + sideName[j3], m_iHipJ, pelvis, m_vPelvisCom, m_aB[4 + j3], vector.Zero, hips[j3], -30, 90))
				return false;
		}

		if (m_bHarness)
		{
			vector tmat[4];
			pelvis.GetWorldTransform(tmat);
			vector anchor[4];
			Math3D.MatrixIdentity4(anchor);
			anchor[3] = tmat[3];
			vector hm1[4];
			Math3D.MatrixInvMultiply4(tmat, anchor, hm1);
			hm1[3] = hm1[3] - m_vPelvisCom;
			IEntity world = null;
			m_Harness = PhysicsJoint.Create6DOF(pelvis, world, hm1, anchor, false, -1);
			if (!m_Harness)
				return false;
			for (int hx = 0; hx < 6; hx++)
				m_Harness.SetLimit(hx, 0, 0);
			m_Harness.SetLimit(1, 1, -1);	// up / down free: the whole weight goes through the feet
		}
		return true;
	}

	//! A joint frame at pos with its z axis = the hinge axis: 0 Right (flex), 1 Forward (abduction), 2 Up (twist)
	protected static void AxisFrame(int axis, vector pos, vector jm[4])
	{
		if (axis == 1)
		{
			jm[0] = vector.Up;
			jm[1] = vector.Right * -1;
			jm[2] = vector.Forward;
		}
		else if (axis == 2)
		{
			jm[0] = vector.Forward;
			jm[1] = vector.Right;
			jm[2] = vector.Up;
		}
		else
		{
			jm[0] = vector.Up;
			jm[1] = vector.Forward;
			jm[2] = vector.Right;
		}
		jm[3] = pos;
	}

	//! A CHAIN of hinges (type 8) between a and b at pos: Right, Forward (and Up) axes in series, with small
	//! link bodies (link_mass kg, no collision) between them. Locked (lock_lo..lock_hi) unless chain_free.
	protected bool AddChain(string name, ARAG_LabLegBody a, vector comA, ARAG_LabLegBody b, vector comB, vector pos)
	{
		int n = Math.Clamp(m_iChainN, 2, 3);
		ARAG_LabLegBody prev = a;
		vector prevCom = comA;
		for (int k = 0; k < n; k++)
		{
			ARAG_LabLegBody next = b;
			vector nextCom = comB;
			vector piv = pos - vector.Up * (k * m_fLinkOff);
			if (k < n - 1)
			{
				vector lm[4];
				Upright(pos - vector.Up * ((k + 0.5) * m_fLinkOff), lm);
				next = ARAG_LabLegBody.Cast(SpawnBody(lm, 2, Vector(m_fLinkR, 0, 0), m_fLinkMass, MAT_BODY, 0));
				if (!next)
					return false;
				Physics lph = next.GetPhysics();
				if (lph)
					lph.SetInteractionLayer(0);
				m_aB.Insert(next);
				m_aBName.Insert(string.Format("link%1", m_aB.Count()));
				m_aBMass.Insert(m_fLinkMass);
				nextCom = vector.Zero;
			}
			float lo = m_fLockLo;
			float hi = m_fLockHi;
			if (m_bChainFree)
			{
				lo = -m_fChainRange;
				hi = m_fChainRange;
			}
			if (!AddJoint(name + string.Format(".%1", k), 3, prev, prevCom, next, nextCom, piv, lo, hi, k))
				return false;
			prev = next;
			prevCom = nextCom;
		}
		return true;
	}

	//! One engine joint between a (the upper body) and b at the world point pos. Types: 0 locked hinge, 1 locked
	//! 6DOF, 2 weld, 3 hinge with range lo..hi, 4 BALL SOCKET (free), 5 CONE-TWIST (cone_swing / cone_twist deg,
	//! 0 = locked), 6 6DOF with the turning free within +-dof_range deg, 8 hinge chain (see AddChain)
	protected bool AddJoint(string name, int type, ARAG_LabLegBody a, vector comA, ARAG_LabLegBody b, vector comB, vector pos, float lo, float hi, int axis = 0)
	{
		if (type == 8)
			return AddChain(name, a, comA, b, comB, pos);
		vector am[4];
		a.GetWorldTransform(am);
		vector bm[4];
		b.GetWorldTransform(bm);
		PhysicsJoint res = null;
		if (type == 2)
			res = PhysicsJoint.CreateFixed(a, b, a.CoordToLocal(pos) - comA, b.CoordToLocal(pos) - comB, true, -1);
		else if (type == 4)
			res = PhysicsJoint.CreateBallSocket(a, b, a.CoordToLocal(pos) - comA, b.CoordToLocal(pos) - comB, true, -1);
		else
		{
			vector jm[4];
			if (type == 1 || type == 6)
				Upright(pos, jm);
			else
				AxisFrame(axis, pos, jm);
			vector j1[4];
			vector j2[4];
			Math3D.MatrixInvMultiply4(am, jm, j1);
			Math3D.MatrixInvMultiply4(bm, jm, j2);
			j1[3] = j1[3] - comA;
			j2[3] = j2[3] - comB;
			if (type == 1 || type == 6)
			{
				Physics6DOFSpringJoint d = PhysicsJoint.Create6DOFSpring(a, b, j1, j2, true, -1);
				if (d)
				{
					for (int l = 0; l < 6; l++)
						d.SetLimit(l, 0, 0);
					if (type == 6)
					{
						for (int l2 = 3; l2 < 6; l2++)
							d.SetLimit(l2, -m_fDofRange * Math.DEG2RAD, m_fDofRange * Math.DEG2RAD);
					}
				}
				res = d;
			}
			else if (type == 5)
			{
				// cone-twist: twist about the frame's x (= Up, along the limb), swing about the other two
				PhysicsConeTwistJoint ct = PhysicsJoint.CreateConeTwist(a, b, j1, j2, true, -1);
				if (ct)
					ct.SetLimits(m_fConeSwing * Math.DEG2RAD, m_fConeSwing * Math.DEG2RAD, m_fConeTwist * Math.DEG2RAD, m_fHingeSoft, m_fHingeBias, m_fHingeRelax);
				res = ct;
			}
			else
			{
				PhysicsHingeJoint h = PhysicsJoint.CreateHinge2(a, b, j1, j2, true, -1);
				if (h)
				{
					float l0 = m_fLockLo;
					float l1 = m_fLockHi;
					if (type == 3)
					{
						l0 = lo;
						l1 = hi;
					}
					h.SetLimits(l0 * Math.DEG2RAD, l1 * Math.DEG2RAD, m_fHingeSoft, m_fHingeBias, m_fHingeRelax);
				}
				res = h;
			}
		}
		if (!res)
		{
			Print("[ActiveRagdoll][lab] legs rig: the engine made no joint for " + name, LogLevel.ERROR);
			return false;
		}
		m_aJ.Insert(res);
		m_aJName.Insert(name);
		m_aJA.Insert(a);
		m_aJB.Insert(b);
		m_aJPa.Insert(a.CoordToLocal(pos));
		m_aJPb.Insert(b.CoordToLocal(pos));
		return true;
	}

	override void Sim(ARAG_BenchBody b, float dt)
	{
		if (m_aB.Count() < 7 || b != m_aB[0])
			return;
		if (m_File)
			Record(dt);
		m_iStep++;
		foreach (ARAG_LabLegBody lb : m_aB)
		{
			Physics ph = lb.GetPhysics();
			if (ph)
				m_fMaxSpeed = Math.Max(m_fMaxSpeed, Math.Max(ph.GetVelocity().Length(), ph.GetAngularVelocity().Length() * 0.1));
		}
	}

	// -- recording ------------------------------------------------------------------------------------
	bool Start(string csvPath, string metaPath)
	{
		WriteMeta(metaPath);
		m_File = FileIO.OpenFile(csvPath, FileMode.WRITE);
		if (!m_File)
			return false;
		string h = "t,step,dt,step_scale,ctrl,assist,spin_clamps";
		foreach (string n : m_aBName)
			h += string.Format(",%1.px,%1.py,%1.pz,%1.vx,%1.vy,%1.vz,%1.wx,%1.wy,%1.wz,%1.imp,%1.nc,%1.glued", n);
		foreach (string jn : m_aJName)
			h += ",gap." + jn;
		m_File.Write(h + ",pelvis.ux,pelvis.uy,pelvis.uz\n");
		m_iRows = 0;
		m_fRecT = 0;
		foreach (ARAG_LabLegBody lb : m_aB)
			lb.m_fImp = 0;
		return true;
	}

	int Stop()
	{
		if (m_File)
			m_File.Close();
		m_File = null;
		return m_iRows;
	}

	protected static string V(vector v)
	{
		return string.Format(",%1,%2,%3", v[0], v[1], v[2]);
	}

	protected void Record(float dt)
	{
		m_fRecT += dt;
		m_File.Write(string.Format("%1,%2,%3,1,0,0,0", m_fRecT, m_iStep, dt));
		foreach (ARAG_LabLegBody lb : m_aB)
		{
			Physics ph = lb.GetPhysics();
			m_File.Write(V(lb.GetOrigin()) + V(ph.GetVelocity()) + V(ph.GetAngularVelocity()) + string.Format(",%1,%2,0", lb.m_fImp, lb.m_iNc));
			lb.m_fImp = 0;
			lb.m_iNc = 0;
		}
		for (int j = 0; j < m_aJ.Count(); j++)
			m_File.Write(string.Format(",%1", vector.Distance(m_aJA[j].CoordToParent(m_aJPa[j]), m_aJB[j].CoordToParent(m_aJPb[j]))));
		vector pmat[4];
		m_aB[6].GetWorldTransform(pmat);
		m_File.Write(V(pmat[1]) + "\n");
		m_iRows++;
	}

	protected void WriteMeta(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return;
		f.WriteLine("tag legs");
		f.WriteLine(string.Format("phys_dt %1", PhysicsWorld.GetTimeSlice(m_aB[0])));
		f.WriteLine("muscles false");
		for (int i = 0; i < m_aB.Count(); i++)
			f.WriteLine(string.Format("body %1 %2 false", m_aBName[i], m_aBMass[i]));
		f.WriteLine(string.Format("tune legs.masses %1 %2 %3 %4 %5", m_fFootMass, m_fShinMass, m_fThighMass, m_fPelvisMass, m_fLoad));
		f.WriteLine(string.Format("tune legs.joints %1 %2 %3", m_iHipJ, m_iKneeJ, m_iAnkleJ));
		f.WriteLine(string.Format("tune legs.lock %1 %2 %3 %4 %5", m_fLockLo, m_fLockHi, m_fHingeSoft, m_fHingeBias, m_fHingeRelax));
		f.WriteLine(string.Format("tune legs.sole %1 %2 %3", m_fSoleR, m_fSoleLen, m_fSoleHalf));
		f.WriteLine(string.Format("tune legs.floor %1", m_bFloor));
		f.WriteLine(string.Format("tune legs.harness %1", m_bHarness));
		f.WriteLine(string.Format("tune legs.cone %1 %2 dof_range %3", m_fConeSwing, m_fConeTwist, m_fDofRange));
		f.WriteLine(string.Format("tune legs.chain n %1 link %2 free %3 range %4 r %5 off %6", m_iChainN, m_fLinkMass, m_bChainFree, m_fChainRange, m_fLinkR, m_fLinkOff));
		f.Close();
	}

	// -- debug drawing --------------------------------------------------------------------------------
	override void Frame(float dt)
	{
		m_sName = string.Format("pelvis down, joints hip %1 knee %2 ankle %3", m_iHipJ, m_iKneeJ, m_iAnkleJ);
		if (m_File)
			m_sLive = string.Format("rec %1 s", Math.Round(m_fRecT * 10) * 0.1);
		else
			m_sLive = "settling";
		super.Frame(dt);
		if (m_Floor)
		{
			vector c = m_vFloorTop;
			vector p[5];
			p[0] = c + Vector(-1, 0, -1);
			p[1] = c + Vector(1, 0, -1);
			p[2] = c + Vector(1, 0, 1);
			p[3] = c + Vector(-1, 0, 1);
			p[4] = p[0];
			Shape.CreateLines(0xff8080ff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, p, 5);
		}
		for (int j = 0; j < m_aJ.Count(); j++)
		{
			if (m_aJA[j])
				Shape.CreateSphere(0xffff8000, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME, m_aJA[j].CoordToParent(m_aJPa[j]), 0.015);
		}
		if (m_aB.Count() >= 7 && m_aB[6] && m_fLoad > 0)
		{
			// the upper-body box (a shape of the pelvis body the bench drawing does not show)
			vector pm[4];
			m_aB[6].GetWorldTransform(pm);
			vector lc = m_aB[6].CoordToParent(Vector(0, PELVIS_SIZE[1] * 0.5 + LOAD_SIZE[1] * 0.5 + 0.005, 0));
			vector hx = pm[0] * (LOAD_SIZE[0] * 0.5);
			vector hy = pm[1] * (LOAD_SIZE[1] * 0.5);
			vector q[5];
			q[0] = lc - hx - hy;
			q[1] = lc + hx - hy;
			q[2] = lc + hx + hy;
			q[3] = lc - hx + hy;
			q[4] = q[0];
			Shape.CreateLines(0xff60ff60, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, q, 5);
		}
	}

	void Destroy()
	{
		Stop();
		if (m_Floor)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Floor);
		m_Floor = null;
		foreach (PhysicsJoint pj : m_aJ)
		{
			if (pj)
				pj.Destroy();
		}
		m_aJ.Clear();
		if (m_Harness)
			m_Harness.Destroy();
		m_Harness = null;
		m_aB.Clear();
		Cleanup();
	}
}
