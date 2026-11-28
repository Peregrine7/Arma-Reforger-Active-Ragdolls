//------------------------------------------------------------------------------------------------
//! JITTER LAB "leg" scenario: the knee-down leg alone on the ground - the foot-vs-ground part of the
//! ragdoll with nothing else in the way. Shin + foot joined by the ragdoll's ankle (same engine joint,
//! limits and sole), the weight of the rest of him on the knee, held upright over its spot by a harness
//! (an engine joint to the world) that gives NO vertical support (the whole weight goes through the foot into the ground).
//! Recorded every physics step in the lab's format (rec_N.csv / meta_N.txt) so the Python analysis runs
//! on it unchanged. Debug drawn (wireframe bodies, ground-force bar, live label) - no skin.
//!
//! Job keys (all optional):
//!   foot_mass 1.1 kg   shin_mass 3.5 kg   load 37 kg (the rest of his weight on this leg)
//!   load_body 0 = the load is a downward force at the knee, 1 = a real body welded at the knee
//!             (what the solver sees in the ragdoll: a heavy chain above a light foot)
//!   foot_shape 0 twin sole (the ragdoll's), 1 single capsule, 2 box, 3 FOUR SPHERES (heel / ball, left / right:
//!             radius sole_r, sole_len apart heel to ball, sole_half out from the middle)
//!   ankle 0 free (limits only), 1 engine spring (ankle_k N m/rad, ankle_d 0..1), 2 locked,
//!         3 ankle muscles (servo + holding), 4 ankle muscles, no holding,
//!         5 STABLE-PD ankle torque (spd_k N m/rad, spd_d N m s/rad, spd_i kg m2: the inertia it solves against,
//!           0 = the leg side about the ankle, as when the foot is planted),
//!         6 ankle muscles (servo, no holding) as a TORQUE PAIR about the ankle (no point forces),
//!         7 STABLE-PD muscles (mus_k / mus_d: the ankle stiffness / damping the pair makes, N m/rad and
//!           N m s/rad; mus_pre N resting tension), 8 = 7 as a torque pair
//!         9 HINGE ankle (flex only) with the engine's MOTOR as a velocity servo inside the solver:
//!           target speed = hinge_kv x error (1/s), at most hinge_t N m (hinge_sign flips the motor direction),
//!         10 HINGE ankle, passive (limits only),
//!         11 HINGE ankle, the engine's own SetMotorTargetAngle (reach the target in hinge_tc s, at most hinge_t N m)
//!         12 the foot WELDED to the shin (engine fixed joint)
//!   load_body 2 = the load is part of the SHIN's body (one upper body: no knee weld)
//!   harness 0 = no harness at all (the leg stands free on its foot)
//!   rigid_body 1 = the WHOLE LEG as ONE rigid body (four-sphere sole + shin capsule + load box shapes, his
//!             whole weight, the right centre of mass), standing free on its sole: no joints, no harness
//!   foot_only 1 = JUST the foot body (foot_mass = his whole weight), no shin, no joint, no harness: pure contact
//!   sole_r / sole_len / sole_half  m: sole capsule radius, cylinder length, twin spacing (each capsule's centre
//!             line out from the middle); defaults are the ragdoll's 0.022 / 0.20 / 0.032
//!   com_up / com_fwd  m: the FOOT's centre of mass moved up / forward from the sole's middle (shape unchanged)
//!   ankle_h   m: the ankle pivot's height over the ground (0.075)
//!   floor     1 = stand on a static 2 x 2 m box (20 cm thick) instead of the terrain; floor_mat 0 body, 1 grip, 2 flesh
//!   sole_mat  0 grip (the ragdoll's), 1 body, 2 the game's flesh
//!   response  the foot's physics response index (-1 = leave as made; the default is logged in the meta)
//!   foot_inertia  x the foot's own inertia (armature: a heavier-turning foot, same mass)
//!   target    deg toe-down the ankle drives (all driven modes)
//!   balance 1 = the harness lets the leg tip forward / back about the ankle (it must hold itself up)
//!   visc 1 = our ankle damping (half the relative spin removed per step)
//!   push      from 3 s: a forward push on the leg growing by this x his weight per second (grip test)
//!   settle 1 s before recording starts
//------------------------------------------------------------------------------------------------
class ARAG_LabLegBodyClass : ARAG_BenchBodyClass
{
}

class ARAG_LabLegBody : ARAG_BenchBody
{
	float m_fImp;		//!< ground impulse since the last recorded row (N s)
	int m_iNc;			//!< ground contact events since the last row

	override protected void EOnContact(IEntity owner, IEntity other, Contact contact)
	{
		super.EOnContact(owner, other, contact);
		if (ARAG_BenchBody.Cast(other))
			return;
		m_fImp += contact.Impulse;
		m_iNc++;
	}
}

//! A static floor box (the "floor" option: stand on a box instead of the terrain heightmap)
class ARAG_LabFloorClass : GenericEntityClass
{
}

class ARAG_LabFloor : GenericEntity
{
}

class ARAG_LabLeg : ARAG_BenchLane
{
	static const float SOLE_R = 0.022;		//!< the ragdoll's twin sole (ARAG_Ragdoll SOLE_TWIN_R / _HALF)
	static const float SOLE_HALF = 0.032;
	static const float SOLE_LEN = 0.20;		//!< m, sole capsule cylinder (heel to toe)
	static const float ANKLE_H = 0.075;		//!< m, ankle above the ground
	static const float SHIN_R = 0.045;
	static const float SHIN_H = 0.34;
	static const float PUSH_T = 3;			//!< s into the recording the push starts

	// options (set before Build)
	float m_fFootMass = 1.1;
	float m_fShinMass = 3.5;
	float m_fLoad = 37;
	bool m_bLoadBody;
	int m_iFootShape;
	int m_iAnkle;
	float m_fAnkleK = 600;
	float m_fAnkleD = 0.5;
	bool m_bVisc;
	float m_fSway;
	float m_fPush;
	float m_fSpdK = 400;
	float m_fSpdD = 30;
	float m_fSpdI = 0;
	float m_fMusK = 400;
	float m_fMusD = 30;
	float m_fMusPre = 100;
	float m_fTarget;
	bool m_bBalance;
	float m_fHingeKv = 10;
	float m_fHingeT = 400;
	float m_fHingeSign = 1;
	float m_fFootInertia = 1;
	float m_fHingeTc = 0.1;
	float m_fHingeLo = -45;	//!< hinge limits, deg (lo = hi = 0: a LOCKED hinge)
	float m_fHingeHi = 25;
	float m_fHingeSoft = 0.9;	//!< the engine's limit softness / bias / relaxation
	float m_fHingeBias = 0.3;
	float m_fHingeRelax = 1;
	bool m_bFootOnly;
	bool m_bRigidBody;
	bool m_bLoadCompound;
	bool m_bNoHarness;
	protected vector m_vShinCom;	//!< the shin body's centre of mass (local): the engine anchors joints relative to it
	float m_fSoleR = 0.022;
	float m_fSoleLen = 0.20;
	float m_fSoleHalf = 0.032;
	int m_iSoleMat;
	float m_fComUp;
	float m_fComFwd;
	float m_fAnkleH = 0.075;
	bool m_bFloor;
	int m_iFloorMat;
	protected ARAG_LabFloor m_Floor;
	protected vector m_vFloorTop;
	int m_iResponse = -1;
	protected int m_iResponse0;
	protected float m_fGap;		//!< m, the ankle's two pivot points apart (how far the joint stretches)
	protected PhysicsHingeJoint m_Hinge;
	protected PhysicsJoint m_Knee2;		//!< ankle 12: the foot welded to the shin
	protected vector m_aFootAx[3];	//!< the foot's axes in the shin's frame at the target pose
	protected float m_fIeff;		//!< kg m2, the inertia the driven ankle solves against
	protected vector m_vMp;

	protected ARAG_LabLegBody m_Foot;
	protected ARAG_LabLegBody m_Shin;
	protected ARAG_LabLegBody m_LoadB;
	protected PhysicsJoint m_Ankle;
	protected PhysicsJoint m_Knee;
	protected Physics6DOFJoint m_Harness;
	protected bool m_bPushFree;
	protected vector m_vHome;
	protected vector m_vPivShin;
	protected vector m_vPivFoot;
	protected vector m_vKneeShin;
	protected float m_fWeight;
	protected ref array<ref ARAG_RagBody> m_aRB = {};
	protected ref array<ref ARAG_Muscle> m_aMus = {};

	// recording
	protected ref FileHandle m_File;
	protected int m_iRows;
	protected int m_iStep;
	protected float m_fRecT;
	protected vector m_vAng;		//!< joint angles (integrated relative spin, joint axes)
	protected vector m_vW;			//!< last step's relative spin (joint axes)
	protected vector m_vVi;			//!< last step's torques on the foot (joint axes)
	protected vector m_vMu;
	protected float m_fLastF;		//!< ground force, N (for the drawing)
	float m_fMaxSpeed;

	override protected ARAG_BenchBody NewBody(EntitySpawnParams params)
	{
		return ARAG_BenchBody.Cast(GetGame().SpawnEntity(ARAG_LabLegBody, GetGame().GetWorld(), params));
	}

	bool Recording()
	{
		return m_File != null;
	}

	protected ARAG_LabLegBody Top()
	{
		if (m_LoadB)
			return m_LoadB;
		return m_Shin;
	}

	bool Build(vector origin)
	{
		m_sId = "LEG";
		m_vOrigin = origin;
		float g0 = Ground(origin);
		if (m_bFloor)
		{
			// a STATIC BOX floor, its top 20 cm above the terrain: the rig stands on it, not on the heightmap
			EntitySpawnParams fp = new EntitySpawnParams();
			fp.TransformMode = ETransformMode.WORLD;
			vector flm[4];
			Upright(Vector(origin[0], g0 + 0.10, origin[2]), flm);
			for (int fr = 0; fr < 4; fr++)
				fp.Transform[fr] = flm[fr];
			m_Floor = ARAG_LabFloor.Cast(GetGame().SpawnEntity(ARAG_LabFloor, GetGame().GetWorld(), fp));
			if (!m_Floor)
				return false;
			string fmat = MAT_BODY;
			if (m_iFloorMat == 1)
				fmat = MAT_GRIP;
			else if (m_iFloorMat == 2)
				fmat = MAT_FLESH;
			ref PhysicsGeomDef fgeoms[1];
			autoptr PhysicsGeomDef fgd = new PhysicsGeomDef("", PhysicsGeom.CreateBox(Vector(2, 0.2, 2)), fmat, EPhysicsLayerDefs.Ragdoll | EPhysicsLayerDefs.Dynamic);
			fgeoms[0] = fgd;
			if (!Physics.CreateStaticEx(m_Floor, fgeoms))
			{
				Print("[ActiveRagdoll][lab] leg rig: the static floor did not build", LogLevel.ERROR);
				return false;
			}
			g0 = g0 + 0.20;
			m_vFloorTop = Vector(origin[0], g0, origin[2]);
		}
		// FOOT first (the first body is the lane clock; its simulate drives the rig)
		vector fm[4];
		string mat = MAT_GRIP;
		if (m_iSoleMat == 1)
			mat = MAT_BODY;
		else if (m_iSoleMat == 2)
			mat = MAT_FLESH;
		float halfH = m_fSoleR;
		if (m_iFootShape == 2)
		{
			halfH = 0.03;
			Upright(Vector(origin[0], g0 + halfH + 0.003, origin[2]), fm);
			m_Foot = ARAG_LabLegBody.Cast(SpawnBody(fm, 0, Vector(0.09, 0.06, 0.22), m_fFootMass, mat, 0));
		}
		else
		{
			vector size = Vector(m_fSoleR, m_fSoleLen, m_fSoleHalf);
			int shape = 5;
			if (m_iFootShape == 3)
				shape = 6;
			if (m_iFootShape == 1)
			{
				halfH = 0.035;
				if (m_fSoleR != 0.022)
					halfH = m_fSoleR;
				size = Vector(halfH, m_fSoleLen, 0);
				shape = 1;
			}
			fm[0] = vector.Right;
			fm[1] = vector.Forward;
			fm[2] = vector.Up * -1;
			fm[3] = Vector(origin[0], g0 + halfH + 0.003, origin[2]);
			// the foot's centre of mass, body-local (x Right, y Forward, z Down)
			m_vSpawnCom = Vector(0, m_fComFwd, -m_fComUp);
			if (m_bRigidBody)
			{
				// ONE BODY: the shin capsule (along local -z = up) and the load box on top, body-local; the
				// centre of mass where the three parts' masses put it
				float total = m_fFootMass + m_fShinMass + m_fLoad;
				float ankleUp = m_fAnkleH - halfH - 0.003;
				vector shinC = Vector(0, -0.05, -(ankleUp + 0.01 + SHIN_R + SHIN_H * 0.5));
				vector loadC = Vector(0, -0.05, -(ankleUp + 0.01 + 2 * SHIN_R + SHIN_H + 0.135));
				m_aSpawnExtra = {};
				PhysicsGeomDef gs = new PhysicsGeomDef("", PhysicsGeom.CreateCapsule(SHIN_R, SHIN_H), MAT_BODY, EPhysicsLayerDefs.Ragdoll);
				// capsule along local Y by default: turn it to local z (the leg's up)
				gs.Frame[0] = Vector(1, 0, 0);
				gs.Frame[1] = Vector(0, 0, -1);
				gs.Frame[2] = Vector(0, 1, 0);
				gs.Frame[3] = shinC;
				m_aSpawnExtra.Insert(gs);
				PhysicsGeomDef gl = new PhysicsGeomDef("", PhysicsGeom.CreateBox(Vector(0.25, 0.25, 0.25)), MAT_BODY, EPhysicsLayerDefs.Ragdoll);
				gl.Frame[0] = Vector(1, 0, 0);
				gl.Frame[1] = Vector(0, 1, 0);
				gl.Frame[2] = Vector(0, 0, 1);
				gl.Frame[3] = loadC;
				m_aSpawnExtra.Insert(gl);
				m_vSpawnCom = (shinC * m_fShinMass + loadC * m_fLoad) * (1 / total);
				m_fFootMass = total;
				m_iFootShape = 3;
				shape = 6;
			}
			m_Foot = ARAG_LabLegBody.Cast(SpawnBody(fm, shape, size, m_fFootMass, mat, 0));
			m_vSpawnCom = vector.Zero;
			m_aSpawnExtra = null;
		}
		if (m_bFootOnly || m_bRigidBody)
		{
			m_bFootOnly = true;
			// PURE CONTACT: the foot alone carries his whole weight - no shin, no joint, no harness
			m_fWeight = m_fFootMass * 9.81;
			return m_Foot != null;
		}
		vector ankle = Vector(origin[0], g0 + m_fAnkleH, origin[2]) - vector.Forward * 0.05;
		vector sm[4];
		Upright(ankle + vector.Up * (0.01 + SHIN_R + SHIN_H * 0.5), sm);
		float shinMass = m_fShinMass;
		if (m_bLoadCompound && m_fLoad > 0)
		{
			// the LOAD box as a second shape of the shin's own body (shin-local, y = up), centre of mass combined
			vector loadL = Vector(0, SHIN_H * 0.5 + SHIN_R + 0.135, 0);
			m_aSpawnExtra = {};
			PhysicsGeomDef glb = new PhysicsGeomDef("", PhysicsGeom.CreateBox(Vector(0.25, 0.25, 0.25)), MAT_BODY, EPhysicsLayerDefs.Ragdoll);
			glb.Frame[0] = Vector(1, 0, 0);
			glb.Frame[1] = Vector(0, 1, 0);
			glb.Frame[2] = Vector(0, 0, 1);
			glb.Frame[3] = loadL;
			m_aSpawnExtra.Insert(glb);
			shinMass = m_fShinMass + m_fLoad;
			m_vSpawnCom = loadL * (m_fLoad / shinMass);
			m_vShinCom = m_vSpawnCom;
		}
		m_Shin = ARAG_LabLegBody.Cast(SpawnBody(sm, 1, Vector(SHIN_R, SHIN_H, 0), shinMass, MAT_BODY, 0));
		m_vSpawnCom = vector.Zero;
		m_aSpawnExtra = null;
		if (!m_Foot || !m_Shin)
			return false;
		vector knee = sm[3] + vector.Up * (SHIN_H * 0.5 + SHIN_R);
		m_vKneeShin = m_Shin.CoordToLocal(knee);
		m_vPivShin = m_Shin.CoordToLocal(ankle);
		m_vPivFoot = m_Foot.CoordToLocal(ankle);
		m_fWeight = (m_fFootMass + m_fShinMass + m_fLoad) * 9.81;

		// ANKLE: the ragdoll's engine joint (linear locked; flex -45..25, twist +-4, abd +-10 deg)
		vector jm[4];
		Upright(ankle, jm);
		vector jm1[4];
		vector jm2[4];
		Math3D.MatrixInvMultiply4(sm, jm, jm1);
		Math3D.MatrixInvMultiply4(fm, jm, jm2);
		// joint frames are taken from the body's CENTRE OF MASS (measured: a moved centre of mass moved the joint
		// by exactly that much) - so give them relative to it
		jm1[3] = jm1[3] - m_vShinCom;
		Physics rph = m_Foot.GetPhysics();
		if (rph)
		{
			m_iResponse0 = rph.GetResponseIndex();
			if (m_iResponse >= 0)
				rph.SetResponseIndex(m_iResponse);
		}
		if (m_fFootInertia != 1)
		{
			Physics fph = m_Foot.GetPhysics();
			if (fph)
				fph.SetInertiaTensorV(m_Foot.Inertia() * m_fFootInertia);
		}
		if (m_iAnkle >= 9)
		{
			// HINGE ankle about the left-right axis (flex only), limits -45..25 deg. CreateHinge2: a joint FRAME in
			// each body's reference with the hinge on its z axis (the point / axis CreateHinge put the foot's pivot
			// in the wrong place: the foot was pulled 7 cm off the ankle). Frame: x Up, y Forward, z Right.
			vector hj[4];
			hj[0] = vector.Up;
			hj[1] = vector.Forward;
			hj[2] = vector.Right;
			hj[3] = ankle;
			vector hj1[4];
			vector hj2[4];
			Math3D.MatrixInvMultiply4(sm, hj, hj1);
			Math3D.MatrixInvMultiply4(fm, hj, hj2);
			hj1[3] = hj1[3] - m_vShinCom;
			m_Hinge = PhysicsJoint.CreateHinge2(m_Shin, m_Foot, hj1, hj2, true, -1);
			if (!m_Hinge)
				return false;
			m_Hinge.SetLimits(m_fHingeLo * Math.DEG2RAD, m_fHingeHi * Math.DEG2RAD, m_fHingeSoft, m_fHingeBias, m_fHingeRelax);
		}
		if (m_iAnkle == 12)
			m_Knee2 = PhysicsJoint.CreateFixed(m_Shin, m_Foot, m_vPivShin - m_vShinCom, m_vPivFoot, true, -1);
		Physics6DOFSpringJoint dof = null;
		if (m_iAnkle < 9)
			dof = PhysicsJoint.Create6DOFSpring(m_Shin, m_Foot, jm1, jm2, true, -1);
		if (!dof && m_iAnkle < 9)
			return false;
		if (dof)
		{
		for (int la = 0; la < 3; la++)
			dof.SetLimit(la, 0, 0);
		if (m_iAnkle == 2)
		{
			for (int lk = 3; lk < 6; lk++)
				dof.SetLimit(lk, 0, 0);
		}
		else
		{
			dof.SetLimit(3, -45 * Math.DEG2RAD, 25 * Math.DEG2RAD);
			dof.SetLimit(4, -4 * Math.DEG2RAD, 4 * Math.DEG2RAD);
			dof.SetLimit(5, -10 * Math.DEG2RAD, 10 * Math.DEG2RAD);
		}
		if (m_iAnkle == 1)
		{
			for (int ax = 3; ax < 6; ax++)
				dof.SetSpring(ax, m_fAnkleK, m_fAnkleD);
		}
		m_Ankle = dof;
		}

		// LOAD as a real body welded on at the knee (else: a force at the knee, see Sim)
		if (m_bLoadBody && m_fLoad > 0)
		{
			vector lm[4];
			Upright(knee + vector.Up * 0.135, lm);
			m_LoadB = ARAG_LabLegBody.Cast(SpawnBody(lm, 0, Vector(0.25, 0.25, 0.25), m_fLoad, MAT_BODY, 0));
			if (!m_LoadB)
				return false;
			m_Knee = PhysicsJoint.CreateFixed(m_Shin, m_LoadB, m_vKneeShin, m_LoadB.CoordToLocal(knee), true, -1);
		}
		ARAG_LabLegBody top = Top();
		m_vHome = top.GetOrigin();
		// HARNESS: the top body joined to the WORLD - sideways and all turning locked, up / down FREE (no
		// vertical support: the whole weight goes through the foot). Inside the solver, so it is rigid at any
		// physics rate (a script spring strong enough to stop a 37 kg inverted pendulum toppling is unstable
		// on a 3.5 kg shin). It holds the knee, not the foot: the foot is free on the ground.
		vector tmat[4];
		top.GetWorldTransform(tmat);
		vector anchor[4];
		Math3D.MatrixIdentity4(anchor);
		anchor[3] = tmat[3];
		vector hm1[4];
		Math3D.MatrixInvMultiply4(tmat, anchor, hm1);
		if (top == m_Shin)
			hm1[3] = hm1[3] - m_vShinCom;
		IEntity world = null;
		if (!m_bNoHarness)
			m_Harness = PhysicsJoint.Create6DOF(top, world, hm1, anchor, false, -1);
		if (!m_Harness && !m_bNoHarness)
		{
			Print("[ActiveRagdoll][lab] leg rig: the engine made no world joint for the harness", LogLevel.ERROR);
			return false;
		}
		if (m_Harness)
		{
		for (int hx = 0; hx < 6; hx++)
			m_Harness.SetLimit(hx, 0, 0);
		m_Harness.SetLimit(1, 1, -1);	// up / down free
		}
		if (m_bBalance && m_Harness)
		{
			// BALANCE: forward / back and tipping about the left-right axis free - an inverted pendulum on the ankle
			m_Harness.SetLimit(2, 1, -1);
			m_Harness.SetLimit(3, 1, -1);
		}
		// the target pose: the foot as built (flat), turned toe-down by m_fTarget, in the shin's frame
		vector shm[4];
		m_Shin.GetWorldTransform(shm);
		vector ffm[4];
		m_Foot.GetWorldTransform(ffm);
		float ca = Math.Cos(m_fTarget * Math.DEG2RAD);
		float sa = Math.Sin(m_fTarget * Math.DEG2RAD);
		for (int fa = 0; fa < 3; fa++)
		{
			// rotate about the world Right axis (toe down = forward end down)
			vector v = ffm[fa];
			vector rv = Vector(v[0], v[1] * ca + v[2] * sa, -v[1] * sa + v[2] * ca);
			m_aFootAx[fa] = Vector(vector.Dot(rv, shm[0]), vector.Dot(rv, shm[1]), vector.Dot(rv, shm[2]));
		}
		m_fIeff = m_fSpdI;
		if (m_fIeff <= 0)
			m_fIeff = LegInertia(ankle);
		if (m_iAnkle >= 3 && m_iAnkle != 5 && m_iAnkle < 9)
			BuildMuscles(ankle, halfH);
		return true;
	}

	protected void BuildMuscles(vector ankle, float halfH)
	{
		ARAG_RagBody shin = new ARAG_RagBody();
		shin.m_sName = "shin";
		shin.m_fMass = m_fShinMass;
		shin.m_Ent = m_Shin;
		ARAG_RagBody foot = new ARAG_RagBody();
		foot.m_sName = "foot";
		foot.m_fMass = m_fFootMass;
		foot.m_Ent = m_Foot;
		m_aRB.Insert(shin);
		m_aRB.Insert(foot);
		SampleRB();
		float dt = Math.Max(PhysicsWorld.GetTimeSlice(m_Foot), 0.001);
		float wMax = 0.4 / dt;
		vector ie = FootInertia(ankle);
		float ief = ie[0];
		vector sc = m_Shin.GetOrigin();
		vector fc = m_Foot.GetOrigin();
		// soleus: back of the shin -> heel; tibialis: front of the shin -> top of the foot (as the bench)
		AddMuscle("soleus", sc + Vector(0, -SHIN_H * 0.5 + 0.05, -SHIN_R), fc - vector.Forward * 0.11, ief, wMax, dt, ankle);
		AddMuscle("tibialis", sc + Vector(0, -SHIN_H * 0.5 + 0.10, SHIN_R), fc + vector.Up * halfH + vector.Forward * 0.04, ief, wMax, dt, ankle);
		foreach (ARAG_Muscle mu : m_aMus)
		{
			mu.m_bAsTorque = m_iAnkle == 6 || m_iAnkle == 8;
			if (m_iAnkle < 7)
				continue;
			// STABLE PD: each of the pair gives half the ankle stiffness / damping through its own moment arm,
			// solved against the leg-side inertia seen along its line
			vector pa = m_Shin.CoordToParent(mu.m_vLocalA);
			vector pb = m_Foot.CoordToParent(mu.m_vLocalB);
			vector u = (pb - pa).Normalized();
			vector arm = ankle - pa;
			float r = Math.Max((arm - u * vector.Dot(arm, u)).Length(), 0.01);
			mu.m_bImplicit = true;
			mu.m_fImpK = m_fMusK / (2 * r * r);
			mu.m_fImpD = m_fMusD / (2 * r * r);
			mu.m_fPre = m_fMusPre;
			mu.m_fEffMass = m_fIeff / (r * r);
			mu.m_fMaxForce = 4000;
		}
	}

	//! The leg side's inertia about the ankle's left-right axis (shin + load as rigid bodies about the pivot)
	protected float LegInertia(vector ankle)
	{
		float I = 0;
		array<ARAG_LabLegBody> parts = {m_Shin};
		if (m_LoadB)
			parts.Insert(m_LoadB);
		foreach (ARAG_LabLegBody p : parts)
		{
			vector pin = p.Inertia();
			vector d = p.GetOrigin() - ankle;
			d[0] = 0;
			I += Math.Max(pin[0], pin[2]) + p.m_fMass * d.LengthSq();
		}
		if (!m_LoadB && m_fLoad > 0)
		{
			vector dk = m_Shin.CoordToParent(m_vKneeShin) - ankle;
			I += m_fLoad * dk.LengthSq();
		}
		return I;
	}

	protected void AddMuscle(string name, vector pa, vector pb, float ie, float wMax, float dt, vector ankle)
	{
		ARAG_Muscle mu = new ARAG_Muscle();
		mu.m_sName = name;
		mu.m_iBodyA = 0;
		mu.m_vLocalA = m_Shin.CoordToLocal(pa);
		mu.m_iBodyB = 1;
		mu.m_vLocalB = m_Foot.CoordToLocal(pb);
		mu.m_fMaxForce = 1200;
		mu.m_fRestLength = vector.Distance(pa, pb);
		mu.SetTarget(mu.m_fRestLength, 0);
		mu.m_fServoDrive = 1;
		float r = Math.Max(Math.Min(vector.Distance(pa, ankle), vector.Distance(pb, ankle)), 0.02);
		mu.m_fStiffnessCap = 0.6 * ie * wMax * wMax / (r * r) / 2;
		mu.m_fDampingCap = 0.25 * ie / dt / (r * r) / 2;
		mu.m_fEffMass = Math.Max(mu.m_fStiffnessCap / (0.6 * wMax * wMax), mu.m_fDampingCap * dt / 0.25);
		m_aMus.Insert(mu);
	}

	//! The foot's inertia about the ankle, per joint axis (flex about Right, twist about Up, abd about Forward)
	protected vector FootInertia(vector ankle)
	{
		vector mat[4];
		m_Foot.GetWorldTransform(mat);
		vector I = m_Foot.Inertia();
		vector d = mat[3] - ankle;
		array<vector> axes = {vector.Right, vector.Up, vector.Forward};
		vector res = vector.Zero;
		for (int k = 0; k < 3; k++)
		{
			vector a = axes[k];
			float own = 0;
			for (int i = 0; i < 3; i++)
			{
				float c = vector.Dot(mat[i], a);
				own += c * c * I[i];
			}
			vector perp = d - a * vector.Dot(d, a);
			res[k] = own + m_fFootMass * perp.LengthSq();
		}
		return res;
	}

	protected void SampleRB()
	{
		foreach (ARAG_RagBody rb : m_aRB)
		{
			if (!rb.m_Ent)
				continue;
			vector mat[4];
			rb.m_Ent.GetWorldTransform(mat);
			rb.m_vAx0 = mat[0];
			rb.m_vAx1 = mat[1];
			rb.m_vAx2 = mat[2];
			rb.m_vPos = mat[3];
			Physics ph = rb.m_Ent.GetPhysics();
			if (ph)
			{
				rb.m_vVel = ph.GetVelocity();
				rb.m_vOmega = ph.GetAngularVelocity();
			}
		}
	}

	//! world vector -> the ankle's joint axes (the shin's frame: x flex, y twist, z abd)
	protected vector ToJoint(vector v)
	{
		vector sm[4];
		m_Shin.GetWorldTransform(sm);
		return Vector(vector.Dot(v, sm[0]), vector.Dot(v, sm[1]), vector.Dot(v, sm[2]));
	}

	//! Everything acts from the FOOT's simulate (one call per physics step for the rig)
	override void Sim(ARAG_BenchBody b, float dt)
	{
		if (b != m_Foot || !m_Foot)
			return;
		if (m_bFootOnly)
		{
			if (m_File)
				Record(dt);
			m_iStep++;
			Physics op = m_Foot.GetPhysics();
			if (op)
				m_fMaxSpeed = Math.Max(m_fMaxSpeed, Math.Max(op.GetVelocity().Length(), op.GetAngularVelocity().Length() * 0.1));
			return;
		}
		if (!m_Shin)
			return;
		Physics fp = m_Foot.GetPhysics();
		Physics sp = m_Shin.GetPhysics();
		ARAG_LabLegBody top = Top();
		Physics tp = top.GetPhysics();
		if (!fp || !sp || !tp)
			return;
		if (m_File)
			Record(dt);
		m_iStep++;
		m_fMaxSpeed = Math.Max(m_fMaxSpeed, Math.Max(fp.GetVelocity().Length(), fp.GetAngularVelocity().Length() * 0.1));

		// HARNESS = the world joint made in Build (rigid, inside the solver). Grip test: from PUSH_T the
		// forward direction is freed and a growing forward push replaces it
		if (m_fPush > 0 && m_File && m_fRecT > PUSH_T)
		{
			if (!m_bPushFree && m_Harness)
			{
				m_Harness.SetLimit(2, 1, -1);
				m_bPushFree = true;
			}
			tp.ApplyForce(vector.Forward * (m_fPush * m_fWeight * (m_fRecT - PUSH_T)));
		}

		// the LOAD as a force at the knee
		if (!m_LoadB && !m_bLoadCompound && m_fLoad > 0)
			sp.ApplyForceAt(m_Shin.CoordToParent(m_vKneeShin), vector.Up * (-m_fLoad * 9.81));

		vector rel = fp.GetAngularVelocity() - sp.GetAngularVelocity();
		m_vW = ToJoint(rel);
		m_vVi = vector.Zero;
		m_vMu = vector.Zero;
		m_vMp = vector.Zero;
		if (m_iAnkle == 9 && m_Hinge)
		{
			// HINGE MOTOR: a velocity servo the SOLVER enforces (with both bodies' real inertia and the
			// contacts), capped at hinge_t N m - the error is the foot's rotation to its target about Right
			vector hsm[4];
			m_Shin.GetWorldTransform(hsm);
			vector hfm[4];
			m_Foot.GetWorldTransform(hfm);
			vector herr = vector.Zero;
			for (int ha = 0; ha < 3; ha++)
			{
				vector hl = m_aFootAx[ha];
				vector htw = hsm[0] * hl[0] + hsm[1] * hl[1] + hsm[2] * hl[2];
				herr = herr + ARAG_RagdollEntity.Cross(hfm[ha], htw);
			}
			float ex = vector.Dot(herr * 0.5, hsm[0]);
			m_Hinge.SetMotor(true, m_fHingeSign * m_fHingeKv * ex, m_fHingeT * dt);
			m_vMp = Vector(ex, 0, 0);
		}
		if (m_iAnkle == 11 && m_Hinge)
			m_Hinge.SetMotorTargetAngle(m_fHingeSign * m_fTarget * Math.DEG2RAD, Math.Max(m_fHingeTc, dt), m_fHingeT * dt);
		m_fGap = vector.Distance(m_Shin.CoordToParent(m_vPivShin), m_Foot.CoordToParent(m_vPivFoot));
		if (m_iAnkle == 5)
		{
			// STABLE PD torque: drive the foot to its target in the shin's frame, computed for the end of this
			// step and solved against m_fIeff (stable at any gain for the inertia it is solved against)
			vector shm[4];
			m_Shin.GetWorldTransform(shm);
			vector ffm[4];
			m_Foot.GetWorldTransform(ffm);
			vector err = vector.Zero;
			for (int ta = 0; ta < 3; ta++)
			{
				vector fl = m_aFootAx[ta];
				vector tw = shm[0] * fl[0] + shm[1] * fl[1] + shm[2] * fl[2];
				err = err + ARAG_RagdollEntity.Cross(ffm[ta], tw);
			}
			err = err * 0.5;
			float den = 1 + dt * m_fSpdD / m_fIeff + dt * dt * m_fSpdK / m_fIeff;
			vector stq = (err * m_fSpdK - rel * (m_fSpdD + dt * m_fSpdK)) * (1 / den);
			fp.ApplyTorque(stq);
			sp.ApplyTorque(stq * -1);
			m_vMp = ToJoint(stq);
		}
		if (m_bVisc)
		{
			vector tq = m_Foot.InertiaApply(rel) * (-0.5 / dt);
			fp.ApplyTorque(tq);
			sp.ApplyTorque(tq * -1);
			m_vVi = ToJoint(tq);
		}
		if (m_iAnkle >= 3 && m_iAnkle != 5 && m_iAnkle < 9)
		{
			SampleRB();
			float hold = 1;
			if (m_iAnkle == 4)
				hold = 0;
			vector piv = m_Foot.CoordToParent(m_vPivFoot);
			vector mt = vector.Zero;
			foreach (ARAG_Muscle mu : m_aMus)
			{
				mu.m_vPivot = piv;
				mu.UpdateActivation(dt);
				mu.Apply(m_aRB, 1.0, 0.05, 1.0, 0.2, hold, dt, 1);
				vector d = mu.m_vWorldB - mu.m_vWorldA;
				if (d.Length() > 0.001 && mu.m_fTension > 0)
					mt = mt + ARAG_RagdollEntity.Cross(mu.m_vWorldB - piv, d.Normalized() * (-mu.m_fTension));
			}
			m_vMu = ToJoint(mt);
		}
	}

	// -- recording (the ragdoll's LabRecord format) -------------------------------------------------
	bool Start(string csvPath, string metaPath)
	{
		WriteMeta(metaPath);
		m_File = FileIO.OpenFile(csvPath, FileMode.WRITE);
		if (!m_File)
			return false;
		string h = "t,step,dt,step_scale,ctrl,assist,spin_clamps";
		array<string> names = {"foot", "shin", "load"};
		foreach (string n : names)
		{
			h += string.Format(",%1.px,%1.py,%1.pz,%1.vx,%1.vy,%1.vz,%1.wx,%1.wy,%1.wz,%1.imp,%1.nc,%1.glued", n);
			if (n == "foot")
				h += ",foot.sx,foot.sy,foot.sz";
		}
		h += ",ankle.w0,ankle.w1,ankle.w2,ankle.a0,ankle.a1,ankle.a2";
		array<string> srcs = {"mp", "md", "vi", "sb", "cl", "bo", "mu"};
		foreach (string src : srcs)
			h += string.Format(",ankle.%1.0,ankle.%1.1,ankle.%1.2", src);
		m_File.Write(h + ",ankle.gap\n");
		m_iRows = 0;
		m_fRecT = 0;
		m_vAng = vector.Zero;
		m_Foot.m_fImp = 0;
		if (m_Shin)
			m_Shin.m_fImp = 0;
		if (m_LoadB)
			m_LoadB.m_fImp = 0;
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

	protected string BodyCols(ARAG_LabLegBody b, vector pos)
	{
		Physics ph = b.GetPhysics();
		string s = V(pos) + V(ph.GetVelocity()) + V(ph.GetAngularVelocity()) + string.Format(",%1,%2,0", b.m_fImp, b.m_iNc);
		b.m_fImp = 0;
		b.m_iNc = 0;
		return s;
	}

	protected void Record(float dt)
	{
		m_fRecT += dt;
		m_fLastF = m_Foot.m_fImp / Math.Max(dt, 0.0001);
		m_File.Write(string.Format("%1,%2,%3,1,0,0,0", m_fRecT, m_iStep, dt));
		vector fpos = m_Foot.GetOrigin();
		m_File.Write(BodyCols(m_Foot, fpos) + V(fpos));
		if (m_bFootOnly)
		{
			// no shin / load: their columns repeat the foot with no mass (the meta gives them 0 kg)
			Physics op = m_Foot.GetPhysics();
			string dup = V(fpos) + V(op.GetVelocity()) + V(op.GetAngularVelocity()) + ",0,0,0";
			m_File.Write(dup + dup);
		}
		else
			m_File.Write(BodyCols(m_Shin, m_Shin.GetOrigin()));
		if (m_bFootOnly)
		{
		}
		else if (m_LoadB)
			m_File.Write(BodyCols(m_LoadB, m_LoadB.GetOrigin()));
		else
		{
			// the load as a force: a virtual body at the knee (so the analysis knows his whole weight)
			Physics sp = m_Shin.GetPhysics();
			m_File.Write(V(m_Shin.CoordToParent(m_vKneeShin)) + V(sp.GetVelocity()) + V(sp.GetAngularVelocity()) + ",0,0,0");
		}
		// joint columns = what was computed LAST step (the ragdoll's convention; the analysis shifts them)
		m_vAng = m_vAng + m_vW * dt;
		m_File.Write(V(m_vW) + V(m_vAng));
		m_File.Write(V(m_vMp) + V(vector.Zero) + V(m_vVi) + V(vector.Zero) + V(vector.Zero) + V(vector.Zero) + V(m_vMu));
		m_File.Write(string.Format(",%1\n", m_fGap));
		m_iRows++;
	}

	protected void WriteMeta(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return;
		float dt = PhysicsWorld.GetTimeSlice(m_Foot);
		f.WriteLine("tag leg");
		f.WriteLine(string.Format("phys_dt %1", dt));
		f.WriteLine(string.Format("muscles %1", m_iAnkle >= 3 && m_iAnkle != 5));
		f.WriteLine(string.Format("body foot %1 true", m_fFootMass));
		float shinM = m_fShinMass;
		float loadM = m_fLoad;
		if (m_bLoadCompound)
		{
			shinM = m_fShinMass + m_fLoad;
			loadM = 0;
		}
		if (m_bFootOnly)
		{
			shinM = 0;
			loadM = 0;
		}
		f.WriteLine(string.Format("body shin %1 false", shinM));
		f.WriteLine(string.Format("body load %1 false", loadM));
		vector ie = FootInertia(m_Foot.CoordToParent(m_vPivFoot));
		f.WriteLine(string.Format("joint ankle shin foot %1 %2 %3 0 0 0 0 0 0 0 0 0 0 false", ie[0], ie[1], ie[2]));
		foreach (ARAG_Muscle mu : m_aMus)
			f.WriteLine(string.Format("muscle %1 %2 %3 ankle", mu.m_sName, mu.m_fStiffnessCap, mu.m_fDampingCap));
		f.WriteLine(string.Format("tune leg.foot_mass %1", m_fFootMass));
		f.WriteLine(string.Format("tune leg.shin_mass %1", m_fShinMass));
		f.WriteLine(string.Format("tune leg.load %1", m_fLoad));
		f.WriteLine(string.Format("tune leg.load_body %1", m_bLoadBody));
		f.WriteLine(string.Format("tune leg.foot_shape %1", m_iFootShape));
		f.WriteLine(string.Format("tune leg.ankle %1", m_iAnkle));
		f.WriteLine(string.Format("tune leg.ieff %1", m_fIeff));
		f.WriteLine(string.Format("tune leg.balance %1", m_bBalance));
		f.WriteLine(string.Format("tune leg.response %1", m_iResponse));
		f.WriteLine(string.Format("tune leg.response_default %1", m_iResponse0));
		f.WriteLine(string.Format("tune leg.foot_inertia %1", m_fFootInertia));
		f.WriteLine(string.Format("tune leg.foot_only %1", m_bFootOnly));
		f.WriteLine(string.Format("tune leg.rigid_body %1", m_bRigidBody));
		f.WriteLine(string.Format("tune leg.load_compound %1", m_bLoadCompound));
		f.WriteLine(string.Format("tune leg.no_harness %1", m_bNoHarness));
		f.WriteLine(string.Format("tune leg.hinge_lim %1 %2 %3 %4 %5", m_fHingeLo, m_fHingeHi, m_fHingeSoft, m_fHingeBias, m_fHingeRelax));
		f.WriteLine(string.Format("tune leg.sole_r %1", m_fSoleR));
		f.WriteLine(string.Format("tune leg.sole_len %1", m_fSoleLen));
		f.WriteLine(string.Format("tune leg.sole_half %1", m_fSoleHalf));
		f.WriteLine(string.Format("tune leg.sole_mat %1", m_iSoleMat));
		f.WriteLine(string.Format("tune leg.com_up %1", m_fComUp));
		f.WriteLine(string.Format("tune leg.com_fwd %1", m_fComFwd));
		f.WriteLine(string.Format("tune leg.ankle_h %1", m_fAnkleH));
		f.WriteLine(string.Format("tune leg.floor %1", m_bFloor));
		f.WriteLine(string.Format("tune leg.floor_mat %1", m_iFloorMat));
		f.Close();
	}

	// -- debug drawing --------------------------------------------------------------------------------
	override void Frame(float dt)
	{
		m_sName = string.Format("foot %1 kg, ankle mode %2", m_fFootMass, m_iAnkle);
		if (m_File)
			m_sLive = string.Format("rec %1 s | ground force %2 x his weight", Math.Round(m_fRecT * 10) * 0.1, Math.Round(100 * m_fLastF / Math.Max(m_fWeight, 1)) * 0.01);
		else
			m_sLive = "settling";
		super.Frame(dt);
		if (m_Floor)
		{
			// the floor's top face, drawn as a square
			vector c = m_vFloorTop;
			vector p[5];
			p[0] = c + Vector(-1, 0, -1);
			p[1] = c + Vector(1, 0, -1);
			p[2] = c + Vector(1, 0, 1);
			p[3] = c + Vector(-1, 0, 1);
			p[4] = p[0];
			Shape.CreateLines(0xff8080ff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, p, 5);
		}
		if (!m_Foot || !m_Shin)
			return;
		// ground force bar: green up from the foot, 50 cm = his whole weight on it
		vector fpos = m_Foot.GetOrigin();
		float h = 0.5 * m_fLastF / Math.Max(m_fWeight, 1);
		Shape.CreateLine(0xff00ffff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, fpos, fpos + vector.Up * Math.Clamp(h, 0, 2));
		// ankle and knee points
		Shape.CreateSphere(0xffff8000, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME, m_Foot.CoordToParent(m_vPivFoot), 0.012);
		Shape.CreateSphere(0xffff8000, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME, m_Shin.CoordToParent(m_vKneeShin), 0.02);
	}

	void Destroy()
	{
		Stop();
		if (m_Floor)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Floor);
		m_Floor = null;
		if (m_Ankle)
			m_Ankle.Destroy();
		if (m_Knee)
			m_Knee.Destroy();
		if (m_Hinge)
			m_Hinge.Destroy();
		m_Hinge = null;
		if (m_Knee2)
			m_Knee2.Destroy();
		m_Knee2 = null;
		if (m_Harness)
			m_Harness.Destroy();
		m_Harness = null;
		m_Ankle = null;
		m_Knee = null;
		Cleanup();
	}
}
