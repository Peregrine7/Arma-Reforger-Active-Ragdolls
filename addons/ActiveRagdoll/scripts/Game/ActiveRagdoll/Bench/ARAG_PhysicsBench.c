//------------------------------------------------------------------------------------------------
//! PHYSICS BENCH: small isolated experiments, side by side, that each test ONE theory about the foot
//! jitter / missing grip. No ragdoll, no skin, no muscles unless a lane says so. Every lane draws its
//! bodies, shows a live label and prints one result line; a summary prints when all have finished.
//!
//!   A  FORCE      what ApplyForce / ApplyImpulse / ApplyTorque really deliver per physics step
//!                 (forces piling up over sub-steps would amplify every force the ragdoll applies)
//!   B  FRICTION   a horizontal push that grows slowly until the block slides: measured grip mu
//!                 (same as tilting a ramp until it slips) - per material and shape
//!   C  DROP       a foot-sized block dropped onto the ground: bounce, settle time, jitter once at rest
//!   D  FOOT       foot + a 40 kg "leg" on it, held upright by a harness (weight goes through the foot):
//!                 engine joint vs our own script joint, with / without damping, standing / swaying
//!   E  MUSCLE     the D foot with two ankle muscles (our PID) holding the ankle: does the controller
//!                 tap the foot against the ground?
//------------------------------------------------------------------------------------------------
class ARAG_BenchBodyClass : GenericEntityClass
{
}

class ARAG_BenchBody : GenericEntity
{
	ARAG_BenchLane m_Lane;
	int m_iShape;			//!< 0 box, 1 capsule (along local Y), 2 sphere, 5 TWIN capsules (along Y, +- size[2] along X)
	vector m_vSize;			//!< box: full size; capsule: radius, cylinder height; sphere: radius
	float m_fMass;
	int m_iSteps;
	int m_iGroundStep = -100;	//!< last step it touched something that is not another bench body
	bool m_bWasGround;
	int m_iTouchdowns;		//!< ground contact starting again after a gap (tap-dancing)
	int m_iContactEvents;	//!< every ground EOnContact call

	void ARAG_BenchBody(IEntitySource src, IEntity parent)
	{
		SetEventMask(EntityEvent.SIMULATE | EntityEvent.POSTSIMULATE | EntityEvent.CONTACT);
	}

	override protected void EOnSimulate(IEntity owner, float timeSlice)
	{
		if (m_Lane)
			m_Lane.Sim(this, timeSlice);
	}

	override protected void EOnPostSimulate(IEntity owner, float timeSlice)
	{
		m_iSteps++;
		bool ground = m_iSteps - m_iGroundStep <= 1;
		if (ground && !m_bWasGround)
			m_iTouchdowns++;
		m_bWasGround = ground;
		if (m_Lane)
			m_Lane.Post(this, timeSlice);
	}

	override protected void EOnContact(IEntity owner, IEntity other, Contact contact)
	{
		if (ARAG_BenchBody.Cast(other))
			return;
		m_iGroundStep = m_iSteps;
		m_iContactEvents++;
	}

	bool OnGround()
	{
		return m_iSteps - m_iGroundStep <= 1;
	}

	//! Principal inertias (local axes)
	vector Inertia()
	{
		float m = m_fMass;
		if (m_iShape == 0)
		{
			float x = m_vSize[0];
			float y = m_vSize[1];
			float z = m_vSize[2];
			return Vector(m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12);
		}
		if (m_iShape == 1)
		{
			float r = m_vSize[0];
			float h = m_vSize[1] + 2 * r;
			float perp = m * (3 * r * r + h * h) / 12;
			return Vector(perp, 0.5 * m * r * r, perp);
		}
		float s = 0.4 * m * m_vSize[0] * m_vSize[0];
		return Vector(s, s, s);
	}

	//! World-space inertia tensor applied to a vector
	vector InertiaApply(vector v)
	{
		vector mat[4];
		GetWorldTransform(mat);
		vector I = Inertia();
		vector o = vector.Zero;
		for (int a = 0; a < 3; a++)
			o = o + mat[a] * (vector.Dot(v, mat[a]) * I[a]);
		return o;
	}

	//! World-space inverse inertia applied to a vector
	vector InvInertia(vector v)
	{
		vector mat[4];
		GetWorldTransform(mat);
		vector I = Inertia();
		vector o = vector.Zero;
		for (int a = 0; a < 3; a++)
			o = o + mat[a] * (vector.Dot(v, mat[a]) / Math.Max(I[a], 0.000001));
		return o;
	}

	void Draw(int col)
	{
		vector mat[4];
		GetWorldTransform(mat);
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;
		if (m_iShape == 0)
		{
			vector hx = mat[0] * (m_vSize[0] * 0.5);
			vector hy = mat[1] * (m_vSize[1] * 0.5);
			vector hz = mat[2] * (m_vSize[2] * 0.5);
			vector p[24];
			int n = 0;
			for (int i = 0; i < 4; i++)
			{
				float sa = 1;
				float sb = 1;
				if (i == 1 || i == 2)
					sa = -1;
				if (i >= 2)
					sb = -1;
				p[n] = mat[3] + hx * sa + hz * sb - hy;		p[n + 1] = mat[3] + hx * sa + hz * sb + hy;		n += 2;
				p[n] = mat[3] + hy * sa + hz * sb - hx;		p[n + 1] = mat[3] + hy * sa + hz * sb + hx;		n += 2;
				p[n] = mat[3] + hx * sa + hy * sb - hz;		p[n + 1] = mat[3] + hx * sa + hy * sb + hz;		n += 2;
			}
			Shape.CreateSeparateLines(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, p, 24);
		}
		else if (m_iShape == 6)
		{
			vector smat[4];
			GetWorldTransform(smat);
			for (int sc = 0; sc < 4; sc++)
			{
				float ox = m_vSize[2];
				if (sc % 2 == 1)
					ox = -m_vSize[2];
				float oy = m_vSize[1] * 0.5;
				if (sc >= 2)
					oy = -m_vSize[1] * 0.5;
				Shape.CreateSphere(col, sf, smat[3] + smat[0] * ox + smat[1] * oy, m_vSize[0]);
			}
		}
		else if (m_iShape == 1 || m_iShape == 5)
		{
			float r = m_vSize[0];
			int nCaps = 1;
			if (m_iShape == 5)
				nCaps = 2;
			for (int ci = 0; ci < nCaps; ci++)
			{
				vector c = mat[3];
				if (m_iShape == 5)
				{
					float sd = -1;
					if (ci == 1)
						sd = 1;
					c = c + mat[0] * (m_vSize[2] * sd);
				}
				vector e0 = c - mat[1] * (m_vSize[1] * 0.5);
				vector e1 = c + mat[1] * (m_vSize[1] * 0.5);
				Shape.CreateSphere(col, sf, e0, r);
				Shape.CreateSphere(col, sf, e1, r);
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, e0 + mat[0] * r, e1 + mat[0] * r);
				Shape.CreateLine(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, e0 - mat[0] * r, e1 - mat[0] * r);
			}
		}
		else
			Shape.CreateSphere(col, sf, mat[3], m_vSize[0]);
	}
}

//------------------------------------------------------------------------------------------------
//! Base lane: owns its bodies, its clock (advanced after each physics step of its first body), a live
//! label and one result line
//------------------------------------------------------------------------------------------------
class ARAG_BenchLane
{
	static const string MAT_FLESH = "{DA94EA1EF2914EB7}Common/Materials/Game/flesh.gamemat";
	static const string MAT_BODY = "{5D19E7B3A2C64F13}Materials/ARAG_RagdollBody.gamemat";
	static const string MAT_GRIP = "{5D19E7B3A2C64F12}Materials/ARAG_RagdollGrip.gamemat";

	string m_sId;
	string m_sName;
	vector m_vOrigin;
	ref array<ARAG_BenchBody> m_aBodies = {};
	float m_fT;
	bool m_bDone;
	bool m_bReported;
	string m_sResult = "";
	string m_sLive = "";
	vector m_vSpawnCom;		//!< centre of mass (body-local) for the next SpawnBody (the lab moves the foot's)
	ref array<ref PhysicsGeomDef> m_aSpawnExtra;	//!< extra shapes for the next SpawnBody (sphere foot only)

	void Start()
	{
	}

	void Sim(ARAG_BenchBody b, float dt)
	{
	}

	void Post(ARAG_BenchBody b, float dt)
	{
		if (m_aBodies.Count() > 0 && b == m_aBodies[0])
			m_fT += dt;
	}

	void Frame(float dt)
	{
		int col = 0xff60ff60;
		if (m_bDone)
			col = 0xffffff60;
		foreach (ARAG_BenchBody b : m_aBodies)
		{
			if (b)
				b.Draw(col);
		}
		string txt = m_sId + " " + m_sName;
		if (m_bDone)
			txt += "\n" + m_sResult;
		else if (m_sLive != "")
			txt += "\n" + m_sLive;
		DebugTextFlags fl = DebugTextFlags.ONCE | DebugTextFlags.CENTER | DebugTextFlags.FACE_CAMERA;
		vector p = m_vOrigin + vector.Up * 1.3;
		DebugTextWorldSpace.Create(GetGame().GetWorld(), txt, fl, p[0], p[1], p[2], 10, 0xFFFFFFFF, 0xA0000000);
	}

	void Finish(string result)
	{
		if (m_bDone)
			return;
		m_bDone = true;
		m_sResult = result;
	}

	float Ground(vector p)
	{
		return GetGame().GetWorld().GetSurfaceY(p[0], p[2]);
	}

	//! The entity a body is spawned as (the lab's leg rig spawns a subclass that records contact force)
	protected ARAG_BenchBody NewBody(EntitySpawnParams params)
	{
		return ARAG_BenchBody.Cast(GetGame().SpawnEntity(ARAG_BenchBody, GetGame().GetWorld(), params));
	}

	//! A bench body: shape 0 box (size = full size), 1 capsule (size = radius, cylinder height; along
	//! local Y), 2 sphere (size[0] = radius)
	ARAG_BenchBody SpawnBody(vector mat[4], int shape, vector size, float mass, string material, float spinDamping)
	{
		EntitySpawnParams params = new EntitySpawnParams();
		params.TransformMode = ETransformMode.WORLD;
		for (int r = 0; r < 4; r++)
			params.Transform[r] = mat[r];
		ARAG_BenchBody b = NewBody(params);
		if (!b)
			return null;
		PhysicsGeom geom;
		if (shape == 0)
			geom = PhysicsGeom.CreateBox(size);
		else if (shape == 1 || shape == 5)
			geom = PhysicsGeom.CreateCapsule(size[0], size[1]);
		else
			geom = PhysicsGeom.CreateSphere(size[0]);
		ref PhysicsGeomDef geoms[1];
		autoptr PhysicsGeomDef gd = new PhysicsGeomDef("", geom, material, EPhysicsLayerDefs.Ragdoll);
		geoms[0] = gd;
		Physics ph;
		if (shape == 6)
		{
			// SPHERE FOOT: four spheres (radius size[0]) at the corners of a size[2] x size[1] rectangle in the
			// body's local X / Y (heel and ball of the foot, left and right) - one stable contact each, on any surface
			int nExtra = 0;
			if (m_aSpawnExtra)
				nExtra = m_aSpawnExtra.Count();
			ref PhysicsGeomDef geoms4[8];
			vector sid[4];
			Math3D.MatrixIdentity4(sid);
			for (int si = 0; si < 4; si++)
			{
				PhysicsGeomDef sg = new PhysicsGeomDef("", PhysicsGeom.CreateSphere(size[0]), material, EPhysicsLayerDefs.Ragdoll);
				for (int sr = 0; sr < 3; sr++)
					sg.Frame[sr] = sid[sr];
				float sx = size[2];
				if (si % 2 == 1)
					sx = -size[2];
				float sy = size[1] * 0.5;
				if (si >= 2)
					sy = -size[1] * 0.5;
				sg.Frame[3] = Vector(sx, sy, 0);
				geoms4[si] = sg;
			}
			// the one-body leg: the shin capsule and the load box in the SAME body (no joints)
			for (int ei = 0; ei < nExtra && ei < 4; ei++)
				geoms4[4 + ei] = m_aSpawnExtra[ei];
			if (nExtra == 0)
			{
				ref PhysicsGeomDef only4[4];
				for (int oi = 0; oi < 4; oi++)
					only4[oi] = geoms4[oi];
				ph = Physics.CreateDynamicEx(b, m_vSpawnCom, mass, only4);
			}
			else if (nExtra == 1)
			{
				ref PhysicsGeomDef g5[5];
				for (int o5 = 0; o5 < 5; o5++)
					g5[o5] = geoms4[o5];
				ph = Physics.CreateDynamicEx(b, m_vSpawnCom, mass, g5);
			}
			else
			{
				ref PhysicsGeomDef g6[6];
				for (int o6 = 0; o6 < 6; o6++)
					g6[o6] = geoms4[o6];
				ph = Physics.CreateDynamicEx(b, m_vSpawnCom, mass, g6);
			}
		}
		else if (shape == 5)
		{
			// TWIN SOLE: two capsules side by side, size[2] either side of the middle
			ref PhysicsGeomDef geoms2[2];
			autoptr PhysicsGeomDef gdA = new PhysicsGeomDef("", PhysicsGeom.CreateCapsule(size[0], size[1]), material, EPhysicsLayerDefs.Ragdoll);
			autoptr PhysicsGeomDef gdB = new PhysicsGeomDef("", PhysicsGeom.CreateCapsule(size[0], size[1]), material, EPhysicsLayerDefs.Ragdoll);
			vector fid[4];
			Math3D.MatrixIdentity4(fid);
			for (int fr = 0; fr < 3; fr++)
			{
				gdA.Frame[fr] = fid[fr];
				gdB.Frame[fr] = fid[fr];
			}
			gdA.Frame[3] = Vector(-size[2], 0, 0);
			gdB.Frame[3] = Vector(size[2], 0, 0);
			geoms2[0] = gdA;
			geoms2[1] = gdB;
			ph = Physics.CreateDynamicEx(b, m_vSpawnCom, mass, geoms2);
		}
		else if (m_aSpawnExtra && m_aSpawnExtra.Count() > 0)
		{
			// one shape + extras in the same body (the lab's shin + load as one body)
			ref PhysicsGeomDef gx2[2];
			gx2[0] = gd;
			gx2[1] = m_aSpawnExtra[0];
			ph = Physics.CreateDynamicEx(b, m_vSpawnCom, mass, gx2);
		}
		else
			ph = Physics.CreateDynamicEx(b, m_vSpawnCom, mass, geoms);
		if (!ph)
		{
			Print("[ActiveRagdoll][bench] CreateDynamicEx failed in " + m_sId, LogLevel.ERROR);
			return b;
		}
		ph.SetDamping(0, spinDamping);
		ph.SetActive(ActiveState.ALWAYS_ACTIVE);
		b.m_iShape = shape;
		b.m_vSize = size;
		b.m_fMass = mass;
		b.m_Lane = this;
		m_aBodies.Insert(b);
		return b;
	}

	static void Upright(vector pos, vector mat[4])
	{
		mat[0] = vector.Right;
		mat[1] = vector.Up;
		mat[2] = vector.Forward;
		mat[3] = pos;
	}

	void Cleanup()
	{
		foreach (ARAG_BenchBody b : m_aBodies)
		{
			if (b)
				SCR_EntityHelper.DeleteEntityAndChildren(b);
		}
		m_aBodies.Clear();
	}
}

//------------------------------------------------------------------------------------------------
//! A: a 1 kg cube high in the air (no damping). 0.1 - 0.6 s: a known push.
//!   mode 0 ApplyForce each physics step      mode 1 ApplyImpulse (F x dt) each step
//!   mode 2 ApplyForce once per FRAME         mode 3 ApplyTorque each step (spin about up)
//! Result: delivered / asked. 1.00 = as documented; >1 = forces pile up (every ragdoll force is too big)
//------------------------------------------------------------------------------------------------
class ARAG_LaneForce : ARAG_BenchLane
{
	static const float TAU = 0.05;
	static const float PAIR_F = 0.25;
	int m_iMode;
	protected bool m_bHave0;
	protected float m_fT0;
	protected vector m_vV0;
	protected vector m_vW0;
	protected int m_iPushes;

	void ARAG_LaneForce(string id, int mode)
	{
		m_sId = id;
		m_iMode = mode;
		if (mode == 0)
			m_sName = "ApplyForce per step";
		else if (mode == 1)
			m_sName = "ApplyImpulse per step";
		else if (mode == 2)
			m_sName = "ApplyForce per frame";
		else if (mode == 3)
			m_sName = "ApplyTorque per step";
		else if (mode == 4)
			m_sName = "ApplyForce TWICE per step";
		else if (mode == 5)
			m_sName = "ApplyTorque TWICE per step";
		else
			m_sName = "ApplyForceAt opposite pair per step";
	}

	override void Start()
	{
		vector mat[4];
		Upright(m_vOrigin + vector.Up * 30, mat);
		SpawnBody(mat, 0, Vector(0.2, 0.2, 0.2), 1.0, MAT_GRIP, 0);
	}

	protected bool Pushing()
	{
		return m_fT >= 0.1 && m_fT < 0.6;
	}

	protected vector Force()
	{
		return vector.Up * (2 * 9.81);
	}

	override void Sim(ARAG_BenchBody b, float dt)
	{
		if (m_bDone || !Pushing() || m_iMode == 2)
			return;
		Physics ph = b.GetPhysics();
		if (!ph)
			return;
		if (m_iMode == 0)
			ph.ApplyForce(Force());
		else if (m_iMode == 1)
			ph.ApplyImpulse(Force() * dt);
		else if (m_iMode == 3)
			ph.ApplyTorque(vector.Up * TAU);
		else if (m_iMode == 4)
		{
			ph.ApplyForce(Force());
			ph.ApplyForce(Force());
		}
		else if (m_iMode == 5)
		{
			ph.ApplyTorque(vector.Up * TAU);
			ph.ApplyTorque(vector.Up * TAU);
		}
		else
		{
			vector c = b.GetOrigin();
			ph.ApplyForceAt(c + vector.Up * 0.1, vector.Right * PAIR_F);
			ph.ApplyForceAt(c - vector.Up * 0.1, vector.Right * (-PAIR_F));
		}
		m_iPushes++;
	}

	override void Frame(float dt)
	{
		if (!m_bDone && m_iMode == 2 && Pushing() && m_aBodies.Count() > 0 && m_aBodies[0])
		{
			Physics ph = m_aBodies[0].GetPhysics();
			if (ph)
			{
				ph.ApplyForce(Force());
				m_iPushes++;
			}
		}
		super.Frame(dt);
	}

	override void Post(ARAG_BenchBody b, float dt)
	{
		super.Post(b, dt);
		if (m_bDone)
			return;
		Physics ph = b.GetPhysics();
		if (!ph)
			return;
		if (!m_bHave0 && m_fT >= 0.1)
		{
			m_bHave0 = true;
			m_fT0 = m_fT;
			m_vV0 = ph.GetVelocity();
			m_vW0 = ph.GetAngularVelocity();
		}
		if (m_bHave0 && m_fT >= 0.6)
		{
			float T = m_fT - m_fT0;
			vector I = b.Inertia();
			if (m_iMode == 3 || m_iMode == 5)
			{
				float alpha = (ph.GetAngularVelocity()[1] - m_vW0[1]) / T;
				float want = TAU / I[1];
				if (m_iMode == 5)
					want *= 2;
				Finish(string.Format("spin accel %1 / asked %2 = x%3 (x1 = every push counts)", alpha, want, alpha / want));
			}
			else if (m_iMode == 6)
			{
				// torque of the pair = 2 x (0.1 up x F right) = -0.05 about forward... measured along it
				vector tq = ARAG_RagdollEntity.Cross(vector.Up * 0.1, vector.Right * PAIR_F) * 2;
				vector n = tq.Normalized();
				float alpha6 = vector.Dot(ph.GetAngularVelocity() - m_vW0, n) / T;
				float want6 = tq.Length() / I[2];
				float lin = (ph.GetVelocity() - m_vV0 - PhysicsWorld.GetGravity(b) * T).Length();
				Finish(string.Format("spin accel %1 / asked %2 = x%3 | stray speed %4 m/s (0 = the pair cancels)", alpha6, want6, alpha6 / want6, lin));
			}
			else
			{
				float a = (ph.GetVelocity()[1] - m_vV0[1]) / T;
				float extra = a - PhysicsWorld.GetGravity(b)[1];
				float want = Force()[1] / b.m_fMass;
				if (m_iMode == 4)
					want *= 2;
				Finish(string.Format("accel %1 / asked %2 = x%3 (%4 pushes in %5 s; x1 = every push counts, x0.5 = the 2nd overwrites)", extra, want, extra / want, m_iPushes, T));
			}
			Cleanup();
		}
	}
}

//------------------------------------------------------------------------------------------------
//! B: a block resting on the ground; after 1 s a horizontal push grows at RATE x its weight per second.
//! It slides at push = mu x weight -> the static grip mu. (Equivalent to tilting a ramp until it slips.)
//! Modes: ALONG = pushed along a capsule's length (it can't roll: pure friction), ACROSS = pushed sideways
//! (a capsule can ROLL: what a sole does when the foot is pushed sideways), TWIST = a growing torque about
//! the vertical until it turns 10 deg (grip against PIVOTING: torque / weight, in cm = mu x the contact's
//! effective radius; a line contact has almost none).
//------------------------------------------------------------------------------------------------
class ARAG_LaneFriction : ARAG_BenchLane
{
	static const float RATE = 0.5;
	static const int ALONG = 0;
	static const int ACROSS = 1;
	static const int TWIST = 2;
	static const float TWIST_ARM = 0.1;	//!< m: the twist torque grows as RATE x weight x this per second
	int m_iMode;
	protected vector m_vAx0;
	protected float m_fTurn;
	string m_sMat;
	int m_iShape;
	vector m_vSize;
	float m_fMass;
	protected float m_fPush;
	protected bool m_bSlid;
	protected float m_fSlideT;
	protected float m_fMaxSpin;
	protected vector m_vStart;
	protected bool m_bHaveStart;
	protected float m_fRestV;
	protected int m_iRestN;

	void ARAG_LaneFriction(string id, string name, string mat, int shape, vector size, float mass, int mode = 0)
	{
		m_iMode = mode;
		m_sId = id;
		m_sName = name;
		m_sMat = mat;
		m_iShape = shape;
		m_vSize = size;
		m_fMass = mass;
	}

	override void Start()
	{
		vector mat[4];
		float half = m_vSize[1] * 0.5;
		if (m_iShape == 1 || m_iShape == 5)
		{
			// capsule lying along the push (forward): it slides, it can't roll
			mat[0] = vector.Right;
			mat[1] = vector.Forward;
			mat[2] = vector.Up * -1;
			half = m_vSize[0];
		}
		else
			Upright(vector.Zero, mat);
		vector start = m_vOrigin;
		start[1] = Ground(m_vOrigin) + half + 0.003;
		mat[3] = start;
		SpawnBody(mat, m_iShape, m_vSize, m_fMass, m_sMat, 0);
	}

	override void Sim(ARAG_BenchBody b, float dt)
	{
		if (m_bDone || m_bSlid || m_fT < 1.0)
			return;
		Physics ph = b.GetPhysics();
		if (!ph)
			return;
		m_fPush = RATE * (m_fT - 1.0) * m_fMass * 9.81;
		if (m_iMode == TWIST)
			ph.ApplyTorque(vector.Up * (m_fPush * TWIST_ARM));
		else if (m_iMode == ACROSS)
			ph.ApplyForce(vector.Right * m_fPush);
		else
			ph.ApplyForce(vector.Forward * m_fPush);
	}

	override void Post(ARAG_BenchBody b, float dt)
	{
		super.Post(b, dt);
		if (m_bDone)
			return;
		Physics ph = b.GetPhysics();
		if (!ph)
			return;
		float mu = m_fPush / (m_fMass * 9.81);
		if (m_fT > 0.5 && m_fT <= 1.0)
		{
			m_fRestV += ph.GetVelocity().LengthSq();
			m_iRestN++;
		}
		vector wm[4];
		b.GetWorldTransform(wm);
		if (!m_bHaveStart && m_fT >= 1.0)
		{
			m_bHaveStart = true;
			m_vStart = b.GetOrigin();
			m_vAx0 = wm[0];
		}
		vector pushDir = vector.Forward;
		if (m_iMode == ACROSS)
			pushDir = vector.Right;
		float moved = 0;
		if (m_bHaveStart)
			moved = vector.Dot(b.GetOrigin() - m_vStart, pushDir);
		if (m_iMode == TWIST)
		{
			if (m_bHaveStart)
			{
				vector a0 = m_vAx0;
				vector a1 = wm[0];
				a0[1] = 0;
				a1[1] = 0;
				if (a0.LengthSq() > 0.0001 && a1.LengthSq() > 0.0001)
				{
					a0.Normalize();
					a1.Normalize();
					m_fTurn = Math.Acos(Math.Clamp(vector.Dot(a0, a1), -1, 1)) * Math.RAD2DEG;
				}
			}
			float grip = mu * TWIST_ARM * 100;
			m_sLive = string.Format("twist %1 cm x weight  turned %2 deg", Math.Round(grip * 10) * 0.1, Math.Round(m_fTurn));
			if (m_fTurn > 10)
				Finish(string.Format("PIVOTS at torque = weight x %1 cm (mu x effective contact radius) | moved %2 cm while turning", grip, Math.Round(Math.AbsFloat(moved) * 1000) * 0.1));
			else if (m_fT > 1.0 + 3.0 / RATE)
				Finish(string.Format("no pivot up to weight x %1 cm", grip));
			if (m_bDone)
				Cleanup();
			return;
		}
		m_sLive = string.Format("push mu %1  moved %2 cm", Math.Round(mu * 100) * 0.01, Math.Round(moved * 1000) * 0.1);
		if (m_fT > 1.0)
			m_fMaxSpin = Math.Max(m_fMaxSpin, ph.GetAngularVelocity().Length());
		float restRms = Math.Sqrt(m_fRestV / Math.Max(m_iRestN, 1));
		if (!m_bSlid && moved > 0.02)
		{
			m_bSlid = true;
			m_fSlideT = m_fT;
			Finish(string.Format("slides at mu %1 | at rest before the push: RMS speed %2 m/s | max spin while pushed %3 rad/s", mu, restRms, m_fMaxSpin));
		}
		if (!m_bSlid && m_fT > 1.0 + 3.0 / RATE)
			Finish(string.Format("no slide up to mu 3 | at rest before the push: RMS speed %1 m/s", restRms));
		if (m_bDone)
			Cleanup();
	}
}

//------------------------------------------------------------------------------------------------
//! C: a block dropped 0.25 m onto the ground. Bounce = how high it comes back up above its final rest;
//! settle = time until it stays still; 2.5 - 4.5 s (at rest): RMS speed / spin and ground re-contacts.
//------------------------------------------------------------------------------------------------
class ARAG_LaneDrop : ARAG_BenchLane
{
	int m_iShape;
	vector m_vSize;
	float m_fMass;
	float m_fSpinDamp;
	float m_fTilt;
	string m_sMat;
	protected bool m_bHit;
	protected float m_fPeak = -1e9;
	protected float m_fStillSince = -1;
	protected float m_fSettle = -1;
	protected float m_fSumV;
	protected float m_fSumW;
	protected int m_iN;
	protected int m_iTd0 = -1;
	protected int m_iEv0 = -1;

	void ARAG_LaneDrop(string id, string name, int shape, vector size, float mass, float spinDamp, float tiltDeg, string mat)
	{
		m_sId = id;
		m_sName = name;
		m_iShape = shape;
		m_vSize = size;
		m_fMass = mass;
		m_fSpinDamp = spinDamp;
		m_fTilt = tiltDeg;
		m_sMat = mat;
	}

	override void Start()
	{
		vector mat[4];
		float a = m_fTilt * Math.DEG2RAD;
		mat[0] = vector.Right;
		mat[1] = Vector(0, Math.Cos(a), Math.Sin(a));
		mat[2] = Vector(0, -Math.Sin(a), Math.Cos(a));
		float half = m_vSize[1] * 0.5;
		if (m_iShape == 1)
			half = m_vSize[1] * 0.5 + m_vSize[0];
		else if (m_iShape == 2)
			half = m_vSize[0];
		vector start = m_vOrigin;
		start[1] = Ground(m_vOrigin) + half + 0.25;
		mat[3] = start;
		SpawnBody(mat, m_iShape, m_vSize, m_fMass, m_sMat, m_fSpinDamp);
	}

	override void Post(ARAG_BenchBody b, float dt)
	{
		super.Post(b, dt);
		if (m_bDone)
			return;
		Physics ph = b.GetPhysics();
		if (!ph)
			return;
		vector pos = b.GetOrigin();
		float v = ph.GetVelocity().Length();
		float w = ph.GetAngularVelocity().Length();
		if (b.OnGround())
			m_bHit = true;
		if (m_bHit && m_fT < 2.5)
			m_fPeak = Math.Max(m_fPeak, pos[1]);
		if (v < 0.02 && w < 0.1)
		{
			if (m_fStillSince < 0)
				m_fStillSince = m_fT;
			if (m_fSettle < 0 && m_fT - m_fStillSince > 0.3)
				m_fSettle = m_fStillSince;
		}
		else
			m_fStillSince = -1;
		if (m_fT >= 2.5)
		{
			if (m_iTd0 < 0)
			{
				m_iTd0 = b.m_iTouchdowns;
				m_iEv0 = b.m_iContactEvents;
			}
			m_fSumV += v * v;
			m_fSumW += w * w;
			m_iN++;
		}
		m_sLive = string.Format("v %1 w %2", Math.Round(v * 1000) * 0.001, Math.Round(w * 100) * 0.01);
		if (m_fT >= 4.5)
		{
			float bounce = m_fPeak - pos[1];
			string settle = "NEVER";
			if (m_fSettle >= 0)
				settle = string.Format("%1 s", m_fSettle);
			Finish(string.Format("bounce %1 cm | settled %2 | at rest RMS speed %3 m/s, spin %4 rad/s, re-contacts %5 | contact events/s %6 (steps/s %7)",
				Math.Round(bounce * 1000) * 0.1, settle, Math.Sqrt(m_fSumV / Math.Max(m_iN, 1)), Math.Sqrt(m_fSumW / Math.Max(m_iN, 1)), b.m_iTouchdowns - m_iTd0,
				(b.m_iContactEvents - m_iEv0) / 2.0, Math.Round(m_iN / 2.0)));
			Cleanup();
		}
	}
}

//------------------------------------------------------------------------------------------------
//! D / E: a foot (1.1 kg grip box) under a 40 kg "leg" (capsule) joined at the ankle. A harness holds
//! the leg upright and over its spot (no vertical help: all its weight goes through the foot).
//!   joint 0 = ENGINE 6DOF joint (ankle limits like the ragdoll), 1 = OUR script ball joint (velocity
//!   impulses, no engine joint); visc = our ankle damping torque; sway = the harness rocks the leg
//!   +-5 cm sideways at 0.5 Hz from 2 s; muscles 1 = soleus + tibialis (our PID, with holding),
//!   2 = same without holding (no I term)
//! 2 - 8 s: foot drift, RMS vertical speed / spin, ground re-contacts, ankle joint gap
//------------------------------------------------------------------------------------------------
class ARAG_LaneFoot : ARAG_BenchLane
{
	static const float LEG_MASS = 40;
	static const float LEG_R = 0.05;
	static const float LEG_H = 0.32;
	static const float FOOT_MASS = 1.1;
	static const float HK = 3000;
	static const float HC = 400;
	static const float HKR = 400;
	static const float HCR = 40;
	static const float BETA = 0.2;

	int m_iJoint;
	bool m_bVisc;
	bool m_bSway;
	int m_iMuscles;
	int m_iFootShape;		//!< 0 box, 1 capsule (lying along forward)
	float m_fFootMass;
	float m_fSpringK = 0;	//!< engine joint spring on the ankle's angular axes (N m/rad; 0 = none)
	float m_fSpringD = 0;	//!< engine joint spring damping 0..1
	float m_fViscFrac = 0.5;	//!< our damping: fraction of the relative spin removed per step
	bool m_bMuscleTorque;	//!< muscles as a torque pair about the ankle (no point forces)
	float m_fMuscleScale = 1;	//!< muscle max force multiplier

	protected ARAG_BenchBody m_Leg;
	protected ARAG_BenchBody m_Foot;
	protected PhysicsJoint m_Joint;
	protected vector m_vLegHome;
	protected vector m_vPivLeg;		//!< ankle in the leg's frame
	protected vector m_vPivFoot;	//!< ankle in the foot's frame
	protected vector m_vFoot2;
	protected bool m_bHave2;
	protected int m_iTd2;
	protected int m_iEv2;
	protected float m_fSumVy;
	protected float m_fSumW;
	protected int m_iN;
	protected float m_fMaxGap;
	protected float m_fMaxDrift;
	protected ref array<ref ARAG_RagBody> m_aRB = {};
	protected ref array<ref ARAG_Muscle> m_aMus = {};

	void ARAG_LaneFoot(string id, string name, int joint, bool visc, bool sway, int muscles, int footShape = 0, float footMass = 1.1)
	{
		m_sId = id;
		m_sName = name;
		m_iJoint = joint;
		m_bVisc = visc;
		m_bSway = sway;
		m_iMuscles = muscles;
		m_iFootShape = footShape;
		m_fFootMass = footMass;
	}

	override void Start()
	{
		float g0 = Ground(m_vOrigin);
		vector fm[4];
		float halfH = 0.03;
		if (m_iFootShape == 1)
		{
			halfH = 0.04;
			fm[0] = vector.Right;
			fm[1] = vector.Forward;
			fm[2] = vector.Up * -1;
			fm[3] = Vector(m_vOrigin[0], g0 + halfH + 0.003, m_vOrigin[2]);
			m_Foot = SpawnBody(fm, 1, Vector(0.04, 0.14, 0), m_fFootMass, MAT_GRIP, 0);
		}
		else
		{
			Upright(Vector(m_vOrigin[0], g0 + halfH + 0.003, m_vOrigin[2]), fm);
			m_Foot = SpawnBody(fm, 0, Vector(0.09, 0.06, 0.22), m_fFootMass, MAT_GRIP, 0);
		}
		vector ankle = fm[3] + vector.Up * halfH - vector.Forward * 0.05;
		vector lm[4];
		Upright(ankle + vector.Up * (0.01 + LEG_R + LEG_H * 0.5), lm);
		m_Leg = SpawnBody(lm, 1, Vector(LEG_R, LEG_H, 0), LEG_MASS, MAT_BODY, 0);
		// both spawned first: the first body is the lane clock (the foot)
		m_vLegHome = lm[3];
		if (!m_Leg || !m_Foot)
			return;
		m_vPivLeg = m_Leg.CoordToLocal(ankle);
		m_vPivFoot = m_Foot.CoordToLocal(ankle);
		if (m_iJoint == 0 && m_Leg && m_Foot)
		{
			vector jm[4];
			Upright(ankle, jm);
			vector jm1[4];
			vector jm2[4];
			Math3D.MatrixInvMultiply4(lm, jm, jm1);
			Math3D.MatrixInvMultiply4(fm, jm, jm2);
			Physics6DOFSpringJoint dof = PhysicsJoint.Create6DOFSpring(m_Leg, m_Foot, jm1, jm2, true, -1);
			if (dof)
			{
				dof.SetLimit(0, 0, 0);
				dof.SetLimit(1, 0, 0);
				dof.SetLimit(2, 0, 0);
				dof.SetLimit(3, -45 * Math.DEG2RAD, 25 * Math.DEG2RAD);
				dof.SetLimit(4, -5 * Math.DEG2RAD, 5 * Math.DEG2RAD);
				dof.SetLimit(5, -20 * Math.DEG2RAD, 20 * Math.DEG2RAD);
				if (m_fSpringK > 0)
				{
					for (int ax = 3; ax < 6; ax++)
						dof.SetSpring(ax, m_fSpringK, m_fSpringD);
				}
				m_Joint = dof;
			}
			else
				Print("[ActiveRagdoll][bench] engine joint failed in " + m_sId, LogLevel.ERROR);
		}
		if (m_iMuscles > 0)
			BuildMuscles(ankle, halfH);
	}

	protected void BuildMuscles(vector ankle, float halfH)
	{
		ARAG_RagBody leg = new ARAG_RagBody();
		leg.m_sName = "leg";
		leg.m_fMass = LEG_MASS;
		leg.m_Ent = m_Leg;
		ARAG_RagBody foot = new ARAG_RagBody();
		foot.m_sName = "foot";
		foot.m_fMass = m_fFootMass;
		foot.m_Ent = m_Foot;
		m_aRB.Insert(leg);
		m_aRB.Insert(foot);
		SampleRB();
		float dt = Math.Max(PhysicsWorld.GetTimeSlice(m_Foot), 0.001);
		float wMax = 0.4 / dt;
		// foot about the ankle (the 40 kg leg is the fixed side): pivot inertia
		vector fI = m_Foot.Inertia();
		vector d = m_Foot.GetOrigin() - ankle;
		float ie = Math.Min(fI[0], fI[2]) + m_fFootMass * (d[1] * d[1] + d[2] * d[2]);
		// soleus: back of the leg -> heel; tibialis: front of the leg -> top of the foot (world points)
		vector lc = m_Leg.GetOrigin();
		vector fc = m_Foot.GetOrigin();
		AddMuscle("soleus", lc + Vector(0, -LEG_H * 0.5 + 0.05, -LEG_R), fc - vector.Forward * 0.11, ie, wMax, dt);
		AddMuscle("tibialis", lc + Vector(0, -LEG_H * 0.5 + 0.10, LEG_R), fc + vector.Up * halfH + vector.Forward * 0.04, ie, wMax, dt);
	}

	protected void AddMuscle(string name, vector pa, vector pb, float ie, float wMax, float dt)
	{
		ARAG_Muscle mu = new ARAG_Muscle();
		mu.m_sName = name;
		mu.m_iBodyA = 0;
		mu.m_vLocalA = m_Leg.CoordToLocal(pa);
		mu.m_iBodyB = 1;
		mu.m_vLocalB = m_Foot.CoordToLocal(pb);
		mu.m_fMaxForce = 1200 * m_fMuscleScale;
		mu.m_bAsTorque = m_bMuscleTorque;
		mu.m_fRestLength = vector.Distance(pa, pb);
		mu.SetTarget(mu.m_fRestLength, 0);
		mu.m_fServoDrive = 1;
		vector ankle = m_Foot.CoordToParent(m_vPivFoot);
		float r = Math.Max(Math.Min(vector.Distance(pa, ankle), vector.Distance(pb, ankle)), 0.02);
		mu.m_fStiffnessCap = 0.6 * ie * wMax * wMax / (r * r) / 2;
		mu.m_fDampingCap = 0.25 * ie / dt / (r * r) / 2;
		mu.m_fEffMass = Math.Max(mu.m_fStiffnessCap / (0.6 * wMax * wMax), mu.m_fDampingCap * dt / 0.25);
		m_aMus.Insert(mu);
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

	//! Everything acts from the FOOT's simulate (one call per physics step for the pair)
	override void Sim(ARAG_BenchBody b, float dt)
	{
		if (m_bDone || b != m_Foot || !m_Leg || !m_Foot)
			return;
		Physics lp = m_Leg.GetPhysics();
		Physics fp = m_Foot.GetPhysics();
		if (!lp || !fp)
			return;
		vector lm[4];
		m_Leg.GetWorldTransform(lm);

		// HARNESS: leg over its spot (swaying if asked) and upright; no vertical force
		vector home = m_vLegHome;
		if (m_bSway && m_fT > 2)
			home = home + vector.Right * (0.05 * Math.Sin(Math.PI2 * 0.5 * (m_fT - 2)));
		vector off = home - lm[3];
		off[1] = 0;
		vector lv = lp.GetVelocity();
		lv[1] = 0;
		lp.ApplyForce(off * HK - lv * HC);
		vector rotErr = (ARAG_RagdollEntity.Cross(lm[0], vector.Right) + ARAG_RagdollEntity.Cross(lm[1], vector.Up) + ARAG_RagdollEntity.Cross(lm[2], vector.Forward)) * 0.5;
		lp.ApplyTorque(rotErr * HKR - lp.GetAngularVelocity() * HCR);

		// OUR ankle damping: removes half the relative spin per step, PER AXIS through the foot's own
		// inertia tensor (one coefficient for all axes over-damps the light long axis: v1 blew up)
		if (m_bVisc)
		{
			vector rel = fp.GetAngularVelocity() - lp.GetAngularVelocity();
			vector tq = m_Foot.InertiaApply(rel) * (-m_fViscFrac / dt);
			fp.ApplyTorque(tq);
			lp.ApplyTorque(tq * -1);
		}

		// OUR ball joint (no engine joint): velocity impulses toward a zero pivot gap (2 passes)
		if (m_iJoint == 1)
		{
			for (int it = 0; it < 2; it++)
				ScriptJoint(lp, fp, dt);
		}

		if (m_iMuscles > 0)
		{
			SampleRB();
			float hold = 1;
			if (m_iMuscles == 2)
				hold = 0;
			vector piv = m_Foot.CoordToParent(m_vPivFoot);
			foreach (ARAG_Muscle mu : m_aMus)
			{
				mu.m_vPivot = piv;
				mu.UpdateActivation(dt);
				mu.Apply(m_aRB, 1.0, 0.05, 1.0, 0.2, hold, dt, 1);
			}
		}
	}

	protected void ScriptJoint(Physics lp, Physics fp, float dt)
	{
		vector pA = m_Leg.CoordToParent(m_vPivLeg);
		vector pB = m_Foot.CoordToParent(m_vPivFoot);
		vector rA = pA - m_Leg.GetOrigin();
		vector rB = pB - m_Foot.GetOrigin();
		vector vA = lp.GetVelocity();
		vector wA = lp.GetAngularVelocity();
		vector vB = fp.GetVelocity();
		vector wB = fp.GetAngularVelocity();
		vector vrel = (vB + ARAG_RagdollEntity.Cross(wB, rB)) - (vA + ARAG_RagdollEntity.Cross(wA, rA));
		vector err = pB - pA;
		vector dv = err * (-BETA / dt) - vrel;
		float dl = dv.Length();
		if (dl < 0.00001)
			return;
		vector n = dv * (1 / dl);
		float k = 1 / LEG_MASS + 1 / m_fFootMass;
		k += vector.Dot(ARAG_RagdollEntity.Cross(m_Leg.InvInertia(ARAG_RagdollEntity.Cross(rA, n)), rA), n);
		k += vector.Dot(ARAG_RagdollEntity.Cross(m_Foot.InvInertia(ARAG_RagdollEntity.Cross(rB, n)), rB), n);
		vector P = n * (dl / Math.Max(k, 0.0001));
		fp.SetVelocity(vB + P * (1 / m_fFootMass));
		fp.SetAngularVelocity(wB + m_Foot.InvInertia(ARAG_RagdollEntity.Cross(rB, P)));
		lp.SetVelocity(vA - P * (1 / LEG_MASS));
		lp.SetAngularVelocity(wA - m_Leg.InvInertia(ARAG_RagdollEntity.Cross(rA, P)));
	}

	override void Post(ARAG_BenchBody b, float dt)
	{
		super.Post(b, dt);
		if (m_bDone || b != m_Foot || !m_Leg || !m_Foot)
			return;
		Physics fp = m_Foot.GetPhysics();
		if (!fp)
			return;
		float gap = vector.Distance(m_Leg.CoordToParent(m_vPivLeg), m_Foot.CoordToParent(m_vPivFoot));
		vector fpos = m_Foot.GetOrigin();
		if (m_fT >= 2)
		{
			if (!m_bHave2)
			{
				m_bHave2 = true;
				m_vFoot2 = fpos;
				m_iTd2 = m_Foot.m_iTouchdowns;
				m_iEv2 = m_Foot.m_iContactEvents;
			}
			vector drift = fpos - m_vFoot2;
			drift[1] = 0;
			m_fMaxDrift = Math.Max(m_fMaxDrift, drift.Length());
			float vy = fp.GetVelocity()[1];
			m_fSumVy += vy * vy;
			float w = fp.GetAngularVelocity().Length();
			m_fSumW += w * w;
			m_iN++;
			m_fMaxGap = Math.Max(m_fMaxGap, gap);
		}
		m_sLive = string.Format("drift %1 cm  gap %2 mm  taps %3", Math.Round(m_fMaxDrift * 1000) * 0.1, Math.Round(gap * 10000) * 0.1, m_Foot.m_iTouchdowns - m_iTd2);
		if (m_fT >= 8)
		{
			float n = Math.Max(m_iN, 1);
			Finish(string.Format("foot drift %1 cm | RMS vertical %2 m/s | RMS spin %3 rad/s | ground re-contacts %4 | contact events/s %5 | ankle gap max %6 mm",
				Math.Round(m_fMaxDrift * 1000) * 0.1, Math.Sqrt(m_fSumVy / n), Math.Sqrt(m_fSumW / n), m_Foot.m_iTouchdowns - m_iTd2, (m_Foot.m_iContactEvents - m_iEv2) / 6.0, Math.Round(m_fMaxGap * 10000) * 0.1));
			if (m_Joint)
				m_Joint.Destroy();
			m_Joint = null;
			Cleanup();
		}
	}
}

//------------------------------------------------------------------------------------------------
//! The bench: lays the lanes out in rows in front of the director and prints the results
//------------------------------------------------------------------------------------------------
class ARAG_PhysicsBench
{
	ref array<ref ARAG_BenchLane> m_aLanes = {};
	protected bool m_bSummary;

	void Start(IEntity director)
	{
		vector mat[4];
		director.GetWorldTransform(mat);
		vector fwd = mat[2];
		fwd[1] = 0;
		if (fwd.LengthSq() < 0.001)
			fwd = vector.Forward;
		fwd.Normalize();
		vector right = Vector(fwd[2], 0, -fwd[0]);
		vector base = mat[3];

		array<ref ARAG_BenchLane> rowA = {};
		rowA.Insert(new ARAG_LaneForce("A1", 0));
		rowA.Insert(new ARAG_LaneForce("A2", 1));
		rowA.Insert(new ARAG_LaneForce("A3", 2));
		rowA.Insert(new ARAG_LaneForce("A4", 3));
		rowA.Insert(new ARAG_LaneForce("A5", 4));
		rowA.Insert(new ARAG_LaneForce("A6", 5));
		rowA.Insert(new ARAG_LaneForce("A7", 6));
		Place(rowA, base + fwd * 3, right, 1.5);

		vector footBox = Vector(0.09, 0.06, 0.22);
		array<ref ARAG_BenchLane> rowB = {};
		vector footCap = Vector(0.04, 0.14, 0);
		rowB.Insert(new ARAG_LaneFriction("B1", "grip box 1.1 kg", ARAG_BenchLane.MAT_GRIP, 0, footBox, 1.1));
		rowB.Insert(new ARAG_LaneFriction("B2", "grip box 5 kg", ARAG_BenchLane.MAT_GRIP, 0, footBox, 5));
		rowB.Insert(new ARAG_LaneFriction("B3", "grip capsule", ARAG_BenchLane.MAT_GRIP, 1, footCap, 1.1));
		rowB.Insert(new ARAG_LaneFriction("B4", "body capsule", ARAG_BenchLane.MAT_BODY, 1, footCap, 1.1));
		rowB.Insert(new ARAG_LaneFriction("B5", "flesh capsule", ARAG_BenchLane.MAT_FLESH, 1, footCap, 1.1));
		rowB.Insert(new ARAG_LaneFriction("B6", "grip capsule 40 kg", ARAG_BenchLane.MAT_GRIP, 1, footCap, 40));
		rowB.Insert(new ARAG_LaneFriction("B7", "grip capsule pushed SIDEWAYS (can roll)", ARAG_BenchLane.MAT_GRIP, 1, footCap, 1.1, ARAG_LaneFriction.ACROSS));
		rowB.Insert(new ARAG_LaneFriction("B8", "grip box pushed SIDEWAYS", ARAG_BenchLane.MAT_GRIP, 0, footBox, 1.1, ARAG_LaneFriction.ACROSS));
		rowB.Insert(new ARAG_LaneFriction("B9", "grip capsule TWISTED 40 kg", ARAG_BenchLane.MAT_GRIP, 1, footCap, 40, ARAG_LaneFriction.TWIST));
		rowB.Insert(new ARAG_LaneFriction("B10", "grip box TWISTED 40 kg", ARAG_BenchLane.MAT_GRIP, 0, footBox, 40, ARAG_LaneFriction.TWIST));
		// TWIN SOLE (the ragdoll's feet now): two 2.2 cm capsules, centres 3.2 cm either side, 20 cm long
		vector footTwin = Vector(0.022, 0.16, 0.032);
		rowB.Insert(new ARAG_LaneFriction("B11", "TWIN sole pushed along", ARAG_BenchLane.MAT_GRIP, 5, footTwin, 1.1));
		rowB.Insert(new ARAG_LaneFriction("B12", "TWIN sole pushed SIDEWAYS", ARAG_BenchLane.MAT_GRIP, 5, footTwin, 1.1, ARAG_LaneFriction.ACROSS));
		rowB.Insert(new ARAG_LaneFriction("B13", "TWIN sole TWISTED 40 kg", ARAG_BenchLane.MAT_GRIP, 5, footTwin, 40, ARAG_LaneFriction.TWIST));
		Place(rowB, base + fwd * 5, right, 1.5);

		array<ref ARAG_BenchLane> rowC = {};
		rowC.Insert(new ARAG_LaneDrop("C1", "foot box", 0, footBox, 1.1, 0.6, 0, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C2", "foot box, no spin damping", 0, footBox, 1.1, 0, 0, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C3", "foot box 5 kg", 0, footBox, 5, 0.6, 0, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C4", "foot box, lands on a corner", 0, footBox, 1.1, 0.6, 15, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C5", "foot capsule", 1, Vector(0.04, 0.14, 0), 1.1, 0.6, 90, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C6", "flesh box", 0, footBox, 1.1, 0.6, 0, ARAG_BenchLane.MAT_FLESH));
		rowC.Insert(new ARAG_LaneDrop("C7", "foot capsule, no spin damping", 1, Vector(0.04, 0.14, 0), 1.1, 0, 90, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C8", "foot box 3 kg", 0, footBox, 3, 0.6, 0, ARAG_BenchLane.MAT_GRIP));
		rowC.Insert(new ARAG_LaneDrop("C9", "foot sphere", 2, Vector(0.05, 0, 0), 1.1, 0.6, 0, ARAG_BenchLane.MAT_GRIP));
		Place(rowC, base + fwd * 7, right, 1.5);

		array<ref ARAG_BenchLane> rowD = {};
		rowD.Insert(new ARAG_LaneFoot("D1", "box foot, engine joint", 0, false, false, 0));
		rowD.Insert(new ARAG_LaneFoot("D2", "box foot, engine joint + per-axis damping", 0, true, false, 0));
		rowD.Insert(new ARAG_LaneFoot("D3", "box foot, engine joint, swaying", 0, false, true, 0));
		rowD.Insert(new ARAG_LaneFoot("D4", "box foot, SCRIPT joint", 1, false, false, 0));
		rowD.Insert(new ARAG_LaneFoot("D5", "box foot 3 kg, engine joint", 0, false, false, 0, 0, 3));
		Place(rowD, base + fwd * 10, right, 2.5);

		array<ref ARAG_BenchLane> rowF = {};
		rowF.Insert(new ARAG_LaneFoot("F1", "CAPSULE foot, engine joint", 0, false, false, 0, 1));
		rowF.Insert(new ARAG_LaneFoot("F2", "capsule foot, engine joint + per-axis damping", 0, true, false, 0, 1));
		rowF.Insert(new ARAG_LaneFoot("F3", "capsule foot, engine joint, swaying", 0, false, true, 0, 1));
		rowF.Insert(new ARAG_LaneFoot("F4", "capsule foot, SCRIPT joint", 1, false, false, 0, 1));
		rowF.Insert(new ARAG_LaneFoot("F5", "capsule foot, SCRIPT joint, swaying", 1, false, true, 0, 1));
		Place(rowF, base + fwd * 16, right, 2.5);

		// G: WHERE the ankle damping lives - none / engine spring damping (solver side) / ours, swaying
		array<ref ARAG_BenchLane> rowG = {};
		rowG.Insert(FootLane("G1", "sway, no damping", false, 0, 0, 0, false, 0, 1));
		rowG.Insert(FootLane("G2", "sway, ENGINE spring k1 d0.1", false, 1, 0.1, 0, false, 0, 1));
		rowG.Insert(FootLane("G3", "sway, ENGINE spring k1 d0.5", false, 1, 0.5, 0, false, 0, 1));
		rowG.Insert(FootLane("G4", "sway, ENGINE spring k1 d1", false, 1, 1, 0, false, 0, 1));
		rowG.Insert(FootLane("G5", "sway, ENGINE spring k20 d0.5", false, 20, 0.5, 0, false, 0, 1));
		rowG.Insert(FootLane("G6", "sway, OUR damping x0.125", true, 0, 0, 0.125, false, 0, 1));
		Place(rowG, base + fwd * 19, right, 2.5);

		// H: HOW the muscles push - point forces vs a torque pair about the ankle; holding; strength
		array<ref ARAG_BenchLane> rowH = {};
		rowH.Insert(FootLane("H1", "muscles as FORCES, no holding", false, 0, 0, 0, false, 2, 1));
		rowH.Insert(FootLane("H2", "muscles as TORQUE, no holding", false, 0, 0, 0, true, 2, 1));
		rowH.Insert(FootLane("H3", "muscles as TORQUE + holding", false, 0, 0, 0, true, 1, 1));
		rowH.Insert(FootLane("H4", "muscles as TORQUE + holding, sway", false, 0, 0, 0, true, 1, 1, true));
		rowH.Insert(FootLane("H5", "muscles as FORCES x0.3, no holding", false, 0, 0, 0, false, 2, 0.3));
		rowH.Insert(FootLane("H6", "TORQUE + holding + engine spring k1 d0.5, sway", false, 1, 0.5, 0, true, 1, 1, true));
		Place(rowH, base + fwd * 22, right, 2.5);

		array<ref ARAG_BenchLane> rowE = {};
		rowE.Insert(new ARAG_LaneFoot("E1", "ankle muscles (PID + holding)", 0, false, false, 1));
		rowE.Insert(new ARAG_LaneFoot("E2", "ankle muscles, no holding", 0, false, false, 2));
		rowE.Insert(new ARAG_LaneFoot("E3", "ankle muscles + holding, swaying", 0, false, true, 1));
		rowE.Insert(new ARAG_LaneFoot("E4", "CAPSULE foot, ankle muscles + holding", 0, false, false, 1, 1));
		rowE.Insert(new ARAG_LaneFoot("E5", "capsule foot, ankle muscles, no holding", 0, false, false, 2, 1));
		rowE.Insert(new ARAG_LaneFoot("E6", "capsule foot, muscles + holding + damping, swaying", 0, true, true, 1, 1));
		Place(rowE, base + fwd * 13, right, 2.5);

		Print(string.Format("[ActiveRagdoll][bench] started %1 lanes (physics %2 Hz, gravity %3)",
			m_aLanes.Count(), PhysicsWorld.GetUpdateRate(director), PhysicsWorld.GetGravity(director)), LogLevel.WARNING);
		if (PhysicsWorld.GetGravity(director)[1] > -9)
			Print("[ActiveRagdoll][bench] gravity is not 1 g: friction / drop / foot results are off", LogLevel.WARNING);
	}

	//! Capsule foot, engine joint; sway forced on for the G row (its whole point), optional otherwise
	protected ARAG_LaneFoot FootLane(string id, string name, bool visc, float springK, float springD, float viscFrac, bool muscleTorque, int muscles, float muscleScale, bool sway = false)
	{
		bool sw = sway || id.StartsWith("G");
		ARAG_LaneFoot l = new ARAG_LaneFoot(id, name, 0, visc, sw, muscles, 1);
		l.m_fSpringK = springK;
		l.m_fSpringD = springD;
		if (viscFrac > 0)
			l.m_fViscFrac = viscFrac;
		l.m_bMuscleTorque = muscleTorque;
		l.m_fMuscleScale = muscleScale;
		return l;
	}

	protected void Place(array<ref ARAG_BenchLane> row, vector centre, vector right, float spacing)
	{
		for (int i = 0; i < row.Count(); i++)
		{
			ARAG_BenchLane l = row[i];
			l.m_vOrigin = centre + right * ((i - (row.Count() - 1) * 0.5) * spacing);
			m_aLanes.Insert(l);
			l.Start();
		}
	}

	void Frame(float dt)
	{
		bool all = true;
		foreach (ARAG_BenchLane l : m_aLanes)
		{
			l.Frame(dt);
			if (l.m_bDone && !l.m_bReported)
			{
				l.m_bReported = true;
				Print(string.Format("[ActiveRagdoll][bench] %1 %2: %3", l.m_sId, l.m_sName, l.m_sResult), LogLevel.WARNING);
			}
			if (!l.m_bDone)
				all = false;
		}
		if (all && !m_bSummary)
		{
			m_bSummary = true;
			Print("[ActiveRagdoll][bench] ===== SUMMARY =====", LogLevel.WARNING);
			foreach (ARAG_BenchLane s : m_aLanes)
				Print(string.Format("[ActiveRagdoll][bench] %1 %2: %3", s.m_sId, s.m_sName, s.m_sResult), LogLevel.WARNING);
		}
	}
}
