//------------------------------------------------------------------------------------------------
//! FEATHERSTONE ragdoll (articulated-body algorithm, reduced coordinates) - our own solver, no Bullet joints.
//! The Enforce port of ARAG_JitterLab/fs_ref.py (same model, same numbers: compare them step for step).
//!
//! 20 bodies, 47 DOF: free root (pelvis), 3-DOF QUATERNION joints (spine x3, neck, head, clavicles, shoulders,
//! hips), 1-DOF hinges about Right (elbows, wrists, knees, ankles). Joints exact by construction.
//! Joint drives, limits and base damping are IMPLICIT inside the ABA (stable at any gain). Ground contact is an
//! IMPLICIT spring-damper folded into the touching link's articulated inertia, on spheres (four per foot, a few
//! along every other body) against our plane a few mm ABOVE the real ground; friction = Coulomb stick / slip per
//! sphere: an anchored tangential spring while it sticks, an implicit drag of mu x the normal force while it slips.
//!
//! Maths on native vectors: spatial vectors as (angular, linear) pairs, 3x3 matrices as three ROW vectors,
//! spatial inertias as blocks [[A, B], [D, C]] (D = B^T but under an exact slipping contact), transforms as (E, r): E rotates parent coords into child coords,
//! r = the child's origin in parent coords. World: y up, x right, z forward; every link frame is world-aligned
//! in the rest pose, origin at its joint.
//------------------------------------------------------------------------------------------------
class ARAG_FsLink
{
	string m_sName;
	int m_iParent = -1;
	int m_iType;			//!< 0 free (root), 1 ball (quaternion), 2 hinge
	vector m_vAxis;			//!< hinge axis (link coords)
	vector m_vTree;			//!< the joint, in the parent's frame
	vector m_vCom;			//!< centre of mass, link coords
	float m_fMass;
	vector m_Ic[3];			//!< rotational inertia about the COM (link coords, rows)
	vector m_Rr[3];			//!< REST rotation: child frame in the parent's frame at q = rest (identity for world-aligned)
	float m_fJd = -1;		//!< joint damping N m s / rad (-1 = the ragdoll's base)
	vector m_I0[3];			//!< spatial inertia blocks about the link origin (constant)
	vector m_I1[3];
	vector m_I2[3];
	float m_fKp;
	float m_fKd;
	bool m_bVecGains;		//!< MUSCLES: per-axis gains (set by the policy) instead of m_fKp / m_fKd
	vector m_vKpv;			//!< per axis (a hinge uses [0])
	vector m_vKdv;
	float m_fTmax;			//!< N m, muscle strength: past it the gains shrink (0 = no cap)
	float m_fFn;			//!< ground force (world y) on this link last step
	bool m_bLim;
	vector m_vLo;			//!< limits, rad (x flex, y twist, z side); a hinge uses [0]
	vector m_vHi;
	// ANATOMICAL joint (ARAG_FsJointsSym.txt, fs_joints.py): 1 ball = swing-twist cone, 2 hinge = soft stops on m_vLo / Hi
	int m_iAnat;
	vector m_vAn;			//!< ball: the segment's NEUTRAL direction (rest coords)
	vector m_vAf;			//!< ball: flex axis (+ forward)
	vector m_vAa;			//!< ball: abduction axis (+ away from the midline)
	vector m_vAc;			//!< ball: the segment's long axis (child coords)
	vector m_vAs;			//!< ball: (flex-, flex+, abd-) rad
	vector m_vAt;			//!< ball: (abd+, twist-, twist+) rad
	float m_fAts = 1;		//!< ball: twist sign (+ = external rotation)
	ref array<vector> m_aCp = {};		//!< contact sphere centres, link coords
	ref array<float> m_aCr = {};
	ref array<vector> m_aAnchor = {};	//!< friction anchor per sphere (world)
	ref array<vector> m_aNrm = {};		//!< ground normal under each touching sphere (this step)
	ref array<bool> m_aHas = {};
	ref array<float> m_aGyC = {};		//!< terrain height under each sphere, measured once per step (re-solves reuse it)
	ref array<vector> m_aGnC = {};		//!< ...and its normal (one per link: zero = the sphere was not close)
	ref array<bool> m_aSlip = {};		//!< friction: slipping (Coulomb drag, no anchor spring)
	ref array<float> m_aFns = {};		//!< friction: last solved normal force (N)
	ref array<int> m_aGd = {};			//!< EXACT Coulomb, this step's re-solve guards: 1 released (it pulled), 2 sticks, 4 slips along m_aGdDir
	ref array<vector> m_aGdDir = {};
	ref array<vector> m_aSvAnchor = {};	//!< contact state at the start of the step (a re-solve starts from it again)
	ref array<bool> m_aSvHas = {};
	ref array<bool> m_aSvSlip = {};
	ref array<float> m_aSvFns = {};
	vector m_vBc;			//!< bounding sphere of its contact spheres (link coords) - self-collision broadphase
	// WORLD OBJECTS (ARAG_FsWorld fills these once a frame): per contact sphere, a contact plane against an
	// entity (walls, floors, vehicles, props) - a point on its surface, its normal and its velocity (moving objects)
	ref array<bool> m_aWOn = {};
	ref array<vector> m_aWq = {};
	ref array<vector> m_aWn = {};
	ref array<vector> m_aWv = {};
	ref array<vector> m_aWAnc = {};		//!< friction anchor on the object (moves with it)
	ref array<bool> m_aWHas = {};
	ref array<bool> m_aWSlip = {};
	ref array<float> m_aWFns = {};
	ref array<vector> m_aWJ = {};		//!< impulse we put on the object this frame (world, N s) - handed back to it
	ref array<int> m_aWGd = {};
	ref array<vector> m_aWGdDir = {};
	ref array<vector> m_aSvWq = {};
	ref array<vector> m_aSvWAnc = {};
	ref array<bool> m_aSvWHas = {};
	ref array<bool> m_aSvWSlip = {};
	ref array<float> m_aSvWFns = {};
	// EXTERNAL forces (world): persistent (water, re-set every frame) and one-step (hits: impulse / h)
	vector m_vExtF;			//!< at the centre of mass
	vector m_vImpF;
	vector m_vImpT;			//!< torque about the link origin (world)
	float m_fBr;

	// state
	float m_Q[4];			//!< ball / root orientation (w x y z)
	float m_Qt[4];			//!< ball target
	vector m_vPos;			//!< root position (world)
	vector m_vQd;			//!< ball: relative spin (child coords); hinge: [rate, 0, 0]; root: spin (body coords)
	vector m_vQdL;			//!< root: linear velocity of the origin (body coords)
	float m_fAng;
	float m_fAngT;

	// per step
	vector m_R[3];			//!< world = R * local (rows)
	vector m_vP;			//!< origin, world
	vector m_E[3];			//!< parent -> child coordinates
	vector m_vVw;
	vector m_vVl;
	vector m_vCw;
	vector m_vCl;
	vector m_A[3];
	vector m_B[3];
	vector m_C[3];
	vector m_D[3];			//!< lower-left block: B^T, except where an exact slipping contact makes IA non-symmetric
	vector m_vPn;
	vector m_vPf;
	vector m_Di[3];			//!< ball: D^-1
	float m_fDi;			//!< hinge: 1 / D
	vector m_vUw;			//!< hinge: U = IA S
	vector m_vUl;
	vector m_vWw;			//!< hinge: W = S^T IA (= U^T while IA is symmetric)
	vector m_vWl;
	vector m_vUu;			//!< ball: u (3); hinge: [u, 0, 0]
	vector m_vAw;
	vector m_vAl;
	vector m_vQdd;
	vector m_vQddL;
}

//! One active ground contact this step (for the friction update and the logged force)
class ARAG_FsContact
{
	int m_iLink;
	int m_iSphere;
	vector m_vRc;
	float m_fMn;
	float m_fMt;
	vector m_vF0;
	vector m_vN;
	bool m_bWorld;		//!< against a world object (its own anchor / impulse arrays)
	bool m_bEx;			//!< EXACT slipping contact: F = F0 - m_vT mn (n.a), m_vT = n - mu s^
	vector m_vT;
	vector m_vSh;		//!< its slide direction (world)
	float m_fVtn;		//!< its slide speed
}

class ARAG_FsRagdoll
{
	static const float G = 9.81;
	static const float V_STICK = 0.05;	//!< m/s: a slipping contact slower than this sticks again (fs_ref.V_STICK)

	ref array<ref ARAG_FsLink> m_aL = {};
	protected ref array<ref ARAG_FsContact> m_aCon = {};
	protected ref array<ref ARAG_FsContact> m_aConPool = {};	//!< reused contact records (no allocation per contact per solve)
	protected int m_iConUsed;

	//! a contact record from the pool, cleared
	protected ARAG_FsContact NewContact()
	{
		ARAG_FsContact c;
		if (m_iConUsed < m_aConPool.Count())
		{
			c = m_aConPool[m_iConUsed];
			c.m_bWorld = false;
			c.m_bEx = false;
			c.m_vT = vector.Zero;
			c.m_vSh = vector.Zero;
			c.m_fVtn = 0;
		}
		else
		{
			c = new ARAG_FsContact();
			m_aConPool.Insert(c);
		}
		m_iConUsed++;
		return c;
	}
	float m_fH = 1.0 / 60.0;
	float m_fKn = 200000;
	float m_fCn = 3000;
	float m_fKt = 100000;
	float m_fCt = 2000;
	float m_fMu = 1;
	//! FRICTION LAW (fs_ref coulomb='exact'): a slipping contact's friction is -mu s^ x the normal force of THIS
	//! solve (implicit in it: a non-symmetric contact 'mass' mn (n - mu s^) n^T), so it never passes Coulomb.
	//! Off = the old lagged law (the drag sized from the normal force of the step before: several times Coulomb
	//! after impacts and sinks - BUGS.md). Guards, each a re-solve of the step (at most COULOMB_PASSES solves): a
	//! contact found pulling is released (the ground only pushes); a slide its friction would reverse sticks; a
	//! stick holding more than mu x its normal force slips against that force.
	bool m_bExactCoulomb = true;
	static const int COULOMB_PASSES = 4;	//!< the most solves a step may take (fs_ref.Sim.COULOMB_PASSES)
	//! solves allowed per step, 1..COULOMB_PASSES. 1 = the LAGGED law (one solve, the old cost); 2+ = exact
	//! friction with up to that many solves. GAME: ARAG_RagdollSettings.s_iCoulombPasses, raised to
	//! s_iCoulombPassesBlown for a ragdoll once it shows a blow-up
	int m_iCoulombPasses = COULOMB_PASSES;
	int m_iCoulombRedos;	//!< re-solves so far (diagnostics)
	// CONTACT TRACE (diagnostics, last step): ground / world contacts, their normal and friction totals, slipping
	// exact contacts, and the worst friction / normal ratio of one contact since ResetTrace
	int m_iTrG;
	int m_iTrGSlip;
	float m_fTrGN;
	float m_fTrGT;
	int m_iTrW;
	int m_iTrWSlip;
	float m_fTrWN;
	float m_fTrWT;
	float m_fTrRatio;
	string m_sTrWorst;
	void ResetTrace()
	{
		m_fTrRatio = 0;
		m_sTrWorst = "";
		m_fMomFixMaxP = 0;
		m_fEnFixMax = 0;
	}
	float m_fGround;		//!< OUR contact plane (local y): the real ground + skin (flat mode)
	bool m_bTerrain;		//!< follow the TERRAIN under each sphere (height + slope) instead of the flat plane
	bool m_bFlat;			//!< the training's ground: a flat plane at local y 0 (contacts at m_fGround, the net's height above 0) - the eval replay
	float m_fSkin = 0.003;	//!< our contact surface this far above the real ground
	float m_fMargin;		//!< GAME only (ARAG_RagdollSettings.s_fContactMargin): the floor and object surfaces this much further out. 0 = as trained
	bool m_bWorld;			//!< world-object contacts on (ARAG_FsWorld fills them)
	static float WORLD_K = 0.5;		//!< world-object contact stiffness, x the ground's
	static float WORLD_C = 1.5;		//!< ...and damping, x the ground's (well damped: planes come from the engine a step late)
	//! DEPENETRATION: a sphere that starts inside something (half through a floor, a car on top of him) is pushed
	//! out no faster than this. The contact's spring term is capped at the depth whose push balances its damping at
	//! this speed: d <= v (h + c / k) - the same law as before for shallow contacts, a steady push-out for deep ones
	static float s_fDepenSpeed = 1.5;	//!< m/s

	//! the deepest penetration a contact spring (k, c) may act on at step h
	static float DepenCap(float k, float c, float h)
	{
		return s_fDepenSpeed * (h + c / k);
	}
	bool m_bSupport;		//!< a floor that is an ENTITY (building, bridge) under him: the net's height / slope use it
	float m_fSupportY;		//!< its height (local y)
	vector m_vSupportN = "0 1 0";
	float m_fBaseKd = 2;
	float m_fLinDamp = 0.05;	//!< body damping: f = -c m v at the COM (implicit)
	float m_fAngDamp = 0.85;	//!< body damping: tau = -c Ic w (implicit)
	float m_fLimKp = 1500;		//!< the HARD stop past a limit (N m / rad)
	float m_fLimKd = 60;
	float m_fLimSoftK = 100;	//!< anatomical joints: the SOFT band's spring stiffness where it reaches the limit
	float m_fLimBand = 0.174533;	//!< anatomical joints: soft band inside each limit (rad, at most a quarter of the range)
	vector m_vForce;		//!< total ground force last step (world)
	vector m_vOrigin;		//!< where he stands (x, z); y = the real ground
	vector m_vPush;			//!< extra world force on the chest's centre of mass (push test)
	int m_iChest = -1;
	float m_fSelfK = 50000;	//!< self-collision stiffness / damping (each side implicit; stiffer goes unstable)
	float m_fSelfC = 600;
	float m_fSelfPen;		//!< deepest self-overlap last step (m)
	// self-collision: link pairs (not joined) and their sphere pairs (minus those touching at rest)
	protected ref array<int> m_aLpA = {};
	protected ref array<int> m_aLpB = {};
	protected ref array<int> m_aLpStart = {};
	protected ref array<int> m_aLpCount = {};
	protected ref array<int> m_aSpA = {};
	protected ref array<int> m_aSpB = {};
	//! MOMENTUM BUDGET: semi-implicit Euler in joint coordinates is not momentum-conserving (a fast-spinning body
	//! gains speed by itself, ~(h w)^2 / 2 a step; a joint slamming its limit kicks the whole body), and the
	//! self-collision pairs are each solved against a fixed partner (their pushes do not cancel). After each step
	//! the error is projected out: total linear and angular momentum change by the EXTERNAL wrench of the solve only
	//! (contacts, gravity, damping, pushes, hits; the pair forces are internal), as one rigid motion of the whole
	//! body through the root. fs_ref.Sim(momentum_fix) the same (2026-12-08)
	bool m_bMomentumFix = true;
	protected vector m_vMomP;	//!< target linear momentum after this step (world)
	protected vector m_vMomL;	//!< target angular momentum about the centre of mass after this step (world)
	float m_fMomFixP;			//!< last step's correction: linear (kg m/s) / angular (kg m^2/s) - diagnostic
	float m_fMomFixL;
	float m_fMomFixMaxP;		//!< the largest since ResetTrace
	//! ENERGY BUDGET (with the momentum budget): the explicit velocity-product terms make energy when joints spin
	//! fast (a spine joint at 20 rad/s: NaN in 20 steps, no damping; a soldier hit by a car flailed at the speed
	//! clamps for 9 s). The kinetic energy may only grow by the work the forces did this step; the excess comes
	//! out of the INTERNAL motion (joint rates; momentum put back through the root). Never adds energy.
	//! fs_ref.Sim(energy_fix) the same (2026-12-08)
	bool m_bEnergyFix = true;
	protected float m_fEnTarget;	//!< kinetic energy allowed after this step (J)
	float m_fEnFix;				//!< last step's energy taken out (J) - diagnostic
	float m_fEnFixMax;			//!< the largest since ResetTrace
	protected ref array<vector> m_aKR0 = {};	//!< scratch kinematics (rows of R, origin, velocity) for the budget
	protected ref array<vector> m_aKR1 = {};
	protected ref array<vector> m_aKR2 = {};
	protected ref array<vector> m_aKP = {};
	protected ref array<vector> m_aKVw = {};
	protected ref array<vector> m_aKVl = {};

	// -- 3x3 / vector helpers (rows) ---------------------------------------------------------------------
	static vector MV(vector M[3], vector v)
	{
		return Vector(vector.Dot(M[0], v), vector.Dot(M[1], v), vector.Dot(M[2], v));
	}

	//! M^T v
	static vector MtV(vector M[3], vector v)
	{
		return M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
	}

	static vector Cr(vector a, vector b)
	{
		return Vector(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
	}

	//! C = A B
	static void Mul(vector A[3], vector B[3], out vector C[3])
	{
		vector a0 = A[0];
		vector a1 = A[1];
		vector a2 = A[2];
		vector b0 = B[0];
		vector b1 = B[1];
		vector b2 = B[2];
		vector r0 = b0 * a0[0] + b1 * a0[1] + b2 * a0[2];
		vector r1 = b0 * a1[0] + b1 * a1[1] + b2 * a1[2];
		vector r2 = b0 * a2[0] + b1 * a2[1] + b2 * a2[2];
		C[0] = r0;
		C[1] = r1;
		C[2] = r2;
	}

	//! C = A^T B
	static void MulTA(vector A[3], vector B[3], out vector C[3])
	{
		vector a0 = A[0];
		vector a1 = A[1];
		vector a2 = A[2];
		vector b0 = B[0];
		vector b1 = B[1];
		vector b2 = B[2];
		vector r0 = b0 * a0[0] + b1 * a1[0] + b2 * a2[0];
		vector r1 = b0 * a0[1] + b1 * a1[1] + b2 * a2[1];
		vector r2 = b0 * a0[2] + b1 * a1[2] + b2 * a2[2];
		C[0] = r0;
		C[1] = r1;
		C[2] = r2;
	}

	//! C = A B^T
	static void MulBT(vector A[3], vector B[3], out vector C[3])
	{
		vector r0 = Vector(vector.Dot(A[0], B[0]), vector.Dot(A[0], B[1]), vector.Dot(A[0], B[2]));
		vector r1 = Vector(vector.Dot(A[1], B[0]), vector.Dot(A[1], B[1]), vector.Dot(A[1], B[2]));
		vector r2 = Vector(vector.Dot(A[2], B[0]), vector.Dot(A[2], B[1]), vector.Dot(A[2], B[2]));
		C[0] = r0;
		C[1] = r1;
		C[2] = r2;
	}

	static void Transpose(vector M[3], out vector T[3])
	{
		vector m0 = M[0];
		vector m1 = M[1];
		vector m2 = M[2];
		T[0] = Vector(m0[0], m1[0], m2[0]);
		T[1] = Vector(m0[1], m1[1], m2[1]);
		T[2] = Vector(m0[2], m1[2], m2[2]);
	}

	static void Skew(vector v, out vector S[3])
	{
		S[0] = Vector(0, -v[2], v[1]);
		S[1] = Vector(v[2], 0, -v[0]);
		S[2] = Vector(-v[1], v[0], 0);
	}

	static void Copy3(vector A[3], out vector B[3])
	{
		B[0] = A[0];
		B[1] = A[1];
		B[2] = A[2];
	}

	//! inverse of a 3x3 (rows)
	static void Inv3(vector M[3], out vector R[3])
	{
		vector c0 = Cr(M[1], M[2]);
		vector c1 = Cr(M[2], M[0]);
		vector c2 = Cr(M[0], M[1]);
		float det = vector.Dot(M[0], c0);
		if (Math.AbsFloat(det) < 1e-12)
			det = 1e-12;
		float id = 1.0 / det;
		// the inverse's COLUMNS are c0, c1, c2 / det
		R[0] = Vector(c0[0], c1[0], c2[0]) * id;
		R[1] = Vector(c0[1], c1[1], c2[1]) * id;
		R[2] = Vector(c0[2], c1[2], c2[2]) * id;
	}

	// -- quaternions (w x y z) ---------------------------------------------------------------------------
	static void QMul(float a[4], float b[4], out float r[4])
	{
		float w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
		float x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
		float y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
		float z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
		r[0] = w;
		r[1] = x;
		r[2] = y;
		r[3] = z;
	}

	//! q = q * exp(w h) (w in the body's own frame), normalised
	static void QIntegrate(float q[4], vector w, float h)
	{
		float e[4];
		float ang = w.Length() * h;
		if (ang < 1e-9)
		{
			e[0] = 1;
			e[1] = 0.5 * h * w[0];
			e[2] = 0.5 * h * w[1];
			e[3] = 0.5 * h * w[2];
		}
		else
		{
			vector ax = w.Normalized();
			float sh = Math.Sin(ang * 0.5);
			e[0] = Math.Cos(ang * 0.5);
			e[1] = sh * ax[0];
			e[2] = sh * ax[1];
			e[3] = sh * ax[2];
		}
		float r[4];
		QMul(q, e, r);
		float n = Math.Sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
		for (int k = 0; k < 4; k++)
			q[k] = r[k] / n;
	}

	//! rotation vector (shortest way)
	static vector QLog(float q[4])
	{
		float w = q[0];
		vector v = Vector(q[1], q[2], q[3]);
		if (w < 0)
		{
			w = -w;
			v = v * -1;
		}
		float s = v.Length();
		if (s < 1e-9)
			return v * 2;
		return v * (2 * Math.Atan2(s, w) / s);
	}

	//! quaternion (w x y z) of a rotation (rows, world = R * local) - the inverse of QRot
	static void RowsToQuat(vector R[3], out float q[4])
	{
		vector r0 = R[0];
		vector r1 = R[1];
		vector r2 = R[2];
		float tr = r0[0] + r1[1] + r2[2];
		float w;
		float x;
		float y;
		float z;
		if (tr > 0)
		{
			float s = Math.Sqrt(tr + 1) * 2;
			w = 0.25 * s;
			x = (r2[1] - r1[2]) / s;
			y = (r0[2] - r2[0]) / s;
			z = (r1[0] - r0[1]) / s;
		}
		else if (r0[0] > r1[1] && r0[0] > r2[2])
		{
			float s1 = Math.Sqrt(1 + r0[0] - r1[1] - r2[2]) * 2;
			w = (r2[1] - r1[2]) / s1;
			x = 0.25 * s1;
			y = (r0[1] + r1[0]) / s1;
			z = (r0[2] + r2[0]) / s1;
		}
		else if (r1[1] > r2[2])
		{
			float s2 = Math.Sqrt(1 + r1[1] - r0[0] - r2[2]) * 2;
			w = (r0[2] - r2[0]) / s2;
			x = (r0[1] + r1[0]) / s2;
			y = 0.25 * s2;
			z = (r1[2] + r2[1]) / s2;
		}
		else
		{
			float s3 = Math.Sqrt(1 + r2[2] - r0[0] - r1[1]) * 2;
			w = (r1[0] - r0[1]) / s3;
			x = (r0[2] + r2[0]) / s3;
			y = (r1[2] + r2[1]) / s3;
			z = 0.25 * s3;
		}
		if (w < 0)
		{
			w = -w;
			x = -x;
			y = -y;
			z = -z;
		}
		q[0] = w;
		q[1] = x;
		q[2] = y;
		q[3] = z;
	}

	//! rotation (rows) of a unit quaternion: world = R * local
	static void QRot(float q[4], out vector R[3])
	{
		float w = q[0];
		float x = q[1];
		float y = q[2];
		float z = q[3];
		R[0] = Vector(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y));
		R[1] = Vector(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x));
		R[2] = Vector(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
	}

	static void AxisRot(vector a, float th, out vector R[3])
	{
		float c = Math.Cos(th);
		float s = Math.Sin(th);
		float t = 1 - c;
		R[0] = Vector(c + t * a[0] * a[0], t * a[0] * a[1] - s * a[2], t * a[0] * a[2] + s * a[1]);
		R[1] = Vector(t * a[0] * a[1] + s * a[2], c + t * a[1] * a[1], t * a[1] * a[2] - s * a[0]);
		R[2] = Vector(t * a[0] * a[2] - s * a[1], t * a[1] * a[2] + s * a[0], c + t * a[2] * a[2]);
	}

	//! the real ground under a LOCAL point (local y)
	float GroundY(vector pLocal)
	{
		if (m_bFlat)
			return 0;
		// the terrain - or a SLOPE PATCH ramp above it (test ramps: the same surface the game's characters walk on)
		vector w = pLocal + m_vOrigin;
		return ARAG_SlopePatch.GroundAt(GetGame().GetWorld(), w) - m_vOrigin[1];
	}

	//! what he stands on for the NET's inputs: the terrain, or an entity floor found under the pelvis this frame
	float SupportY(vector pLocal)
	{
		float gy = GroundY(pLocal);
		if (m_bSupport && m_fSupportY > gy)
			return m_fSupportY + m_fMargin + vector.Dot(Vector(-m_vSupportN[0], 0, -m_vSupportN[2]) / Math.Max(m_vSupportN[1], 0.3), pLocal - m_aL[0].m_vP);
		return gy + m_fMargin;
	}

	vector GroundNormal(vector pLocal)
	{
		vector wp = pLocal + m_vOrigin;
		float rh;
		vector rn;
		if (ARAG_SlopePatch.Surface(wp, rh, rn) && rh >= GetGame().GetWorld().GetSurfaceY(wp[0], wp[2]))
			return rn;	// on a ramp: its plane
		float e = 0.1;
		float hx0 = GroundY(pLocal - Vector(e, 0, 0));
		float hx1 = GroundY(pLocal + Vector(e, 0, 0));
		float hz0 = GroundY(pLocal - Vector(0, 0, e));
		float hz1 = GroundY(pLocal + Vector(0, 0, e));
		vector n = Vector((hx0 - hx1) / (2 * e), 1, (hz0 - hz1) / (2 * e));
		return n.Normalized();
	}

	// -- the model (fs_ref.build_20body) ---------------------------------------------------------------
	protected int Add(string name, int parent, int type, vector pivot, float mass, vector comW, vector icDiag, vector axis = "1 0 0")
	{
		ARAG_FsLink l = new ARAG_FsLink();
		l.m_sName = name;
		l.m_iParent = parent;
		l.m_iType = type;
		l.m_vAxis = axis;
		l.m_fMass = mass;
		l.m_vCom = comW - pivot;
		l.m_Ic[0] = Vector(icDiag[0], 0, 0);
		l.m_Ic[1] = Vector(0, icDiag[1], 0);
		l.m_Ic[2] = Vector(0, 0, icDiag[2]);
		Math3D.MatrixIdentity3(l.m_Rr);
		Math3D.MatrixIdentity3(l.m_R);
		// pivot kept (world, rest) in m_vP until Finalise turns it into m_vTree
		l.m_vP = pivot;
		vector cx[3];
		Skew(l.m_vCom, cx);
		vector cxt[3];
		MulBT(cx, cx, cxt);		// cx cx^T
		l.m_I0[0] = Vector(icDiag[0], 0, 0) + cxt[0] * mass;
		l.m_I0[1] = Vector(0, icDiag[1], 0) + cxt[1] * mass;
		l.m_I0[2] = Vector(0, 0, icDiag[2]) + cxt[2] * mass;
		l.m_I1[0] = cx[0] * mass;
		l.m_I1[1] = cx[1] * mass;
		l.m_I1[2] = cx[2] * mass;
		l.m_I2[0] = Vector(mass, 0, 0);
		l.m_I2[1] = Vector(0, mass, 0);
		l.m_I2[2] = Vector(0, 0, mass);
		l.m_Q[0] = 1;
		l.m_Qt[0] = 1;
		m_aL.Insert(l);
		return m_aL.Count() - 1;
	}

	static vector Cyl(float m, float r, float len, int axis)
	{
		float lg = 0.5 * m * r * r;
		float ac = m * (3 * r * r + len * len) / 12;
		vector d = Vector(ac, ac, ac);
		d[axis] = lg;
		return d;
	}

	protected void Sph(int li, vector p, float r)
	{
		ARAG_FsLink l = m_aL[li];
		l.m_aCp.Insert(p);
		l.m_aCr.Insert(r);
		l.m_aAnchor.Insert(vector.Zero);
		l.m_aNrm.Insert(vector.Up);
		l.m_aHas.Insert(false);
		l.m_aGyC.Insert(0);
		l.m_aGnC.Insert(vector.Up);
		l.m_aSlip.Insert(false);
		l.m_aFns.Insert(0);
		l.m_aGd.Insert(0);
		l.m_aGdDir.Insert(vector.Zero);
	}

	//! a stop x rad into its soft band (the limit at x = band): torque magnitude and stiffness (fs_joints.soft_stop)
	void SoftStop(float x, float band, out float T, out float k)
	{
		T = 0;
		k = 0;
		if (x <= 0)
			return;
		if (x <= band)
		{
			T = m_fLimSoftK * x * x / (2 * band);
			k = m_fLimSoftK * x / band;
			return;
		}
		T = m_fLimSoftK * band * 0.5 + (m_fLimSoftK + m_fLimKp) * (x - band);
		k = m_fLimSoftK + m_fLimKp;
	}

	//! ANATOMICAL ball limit (fs_joints.ball_terms): the swing of the segment from its neutral direction inside an
	//! elliptical cone (flex / abduction, each side its own range), the twist about the segment in its range; soft
	//! band + hard stop, implicit. Adds the generalized torque (child coords) to tau and its matrix to Dadd.
	protected void AnatBall(ARAG_FsLink l, float h, inout vector tau, out vector Dadd[3])
	{
		Dadd[0] = vector.Zero;
		Dadd[1] = vector.Zero;
		Dadd[2] = vector.Zero;
		float q[4];
		for (int k = 0; k < 4; k++)
			q[k] = l.m_Q[k];
		if (q[0] < 0)
		{
			for (int k2 = 0; k2 < 4; k2++)
				q[k2] = -q[k2];
		}
		vector Rq[3];
		QRot(q, Rq);
		vector d = MV(Rq, l.m_vAc);
		vector cr = Cr(l.m_vAn, d);
		float sn = cr.Length();
		vector qd = l.m_vQd;
		if (sn > 1e-9)
		{
			float ang = Math.Atan2(sn, vector.Dot(l.m_vAn, d));
			vector u = cr / sn;
			float f = ang * vector.Dot(u, l.m_vAf);
			float a = ang * vector.Dot(u, l.m_vAa);
			float F = -l.m_vAs[0];
			if (f > 0)
				F = l.m_vAs[1];
			float A = -l.m_vAs[2];
			if (a > 0)
				A = l.m_vAt[0];
			float fr = f / Math.Max(F, 0.001);
			float ar = a / Math.Max(A, 0.001);
			float r = Math.Sqrt(fr * fr + ar * ar);
			if (r > 1e-9)
			{
				float rlim = ang / r;
				float b = Math.Min(m_fLimBand, 0.25 * rlim);
				float x = ang - (rlim - b);
				if (x > 0)
				{
					float T;
					float ks;
					SoftStop(x, b, T, ks);
					float dl = m_fLimKd * Math.Min(x / b, 1);
					vector uc = MtV(Rq, u);
					float v = vector.Dot(qd, uc);
					tau = tau - uc * (T + ks * h * v + dl * v);
					float m = h * dl + h * h * ks;
					Dadd[0] = Dadd[0] + uc * (m * uc[0]);
					Dadd[1] = Dadd[1] + uc * (m * uc[1]);
					Dadd[2] = Dadd[2] + uc * (m * uc[2]);
				}
			}
		}
		vector c = l.m_vAc;
		float tw = l.m_fAts * 2 * Math.Atan2(q[1] * c[0] + q[2] * c[1] + q[3] * c[2], q[0]);
		float tmin = l.m_vAt[1];
		float tmax = l.m_vAt[2];
		float bt = Math.Min(m_fLimBand, 0.25 * (tmax - tmin));
		float qc = vector.Dot(qd, c);
		for (int side = 0; side < 2; side++)
		{
			float sgm = 1;
			float xt = tw - (tmax - bt);
			if (side == 1)
			{
				sgm = -1;
				xt = (tmin + bt) - tw;
			}
			if (xt <= 0)
				continue;
			float Tt;
			float kt;
			SoftStop(xt, bt, Tt, kt);
			float dlt = m_fLimKd * Math.Min(xt / bt, 1);
			float gs = sgm * l.m_fAts;
			float vt = gs * qc;
			tau = tau - c * (gs * (Tt + kt * h * vt + dlt * vt));
			float mt = h * dlt + h * h * kt;
			Dadd[0] = Dadd[0] + c * (mt * c[0]);
			Dadd[1] = Dadd[1] + c * (mt * c[1]);
			Dadd[2] = Dadd[2] + c * (mt * c[2]);
		}
	}

	//! the ANATOMICAL JOINTS file (fs_joints.py): swing-twist cones on the balls, ranges + soft stops on the hinges.
	//! Lines: "joints n soft K band B", "ball i name n(3) flex(3) abd(3) seg(3) ranges(6) tsign", "hinge i name lo hi"
	bool LoadJoints(string path)
	{
		if (!FileIO.FileExists(path))
			return false;
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		int nOk = 0;
		string line;
		while (f.ReadLine(line) >= 0)
		{
			array<string> t = {};
			line.Split(" ", t, true);
			if (t.IsEmpty() || t[0].StartsWith("#"))
				continue;
			if (t[0] == "joints")
			{
				for (int k = 1; k + 1 < t.Count(); k++)
				{
					if (t[k] == "soft")
						m_fLimSoftK = t[k + 1].ToFloat();
					else if (t[k] == "band")
						m_fLimBand = t[k + 1].ToFloat();
				}
				continue;
			}
			if (t.Count() < 3)
				continue;
			int li = t[1].ToInt();
			if (li < 0 || li >= m_aL.Count() || m_aL[li].m_sName != t[2])
				continue;
			ARAG_FsLink l = m_aL[li];
			if (t[0] == "ball" && t.Count() >= 22 && l.m_iType == 1)
			{
				l.m_vAn = Vector(t[3].ToFloat(), t[4].ToFloat(), t[5].ToFloat());
				l.m_vAf = Vector(t[6].ToFloat(), t[7].ToFloat(), t[8].ToFloat());
				l.m_vAa = Vector(t[9].ToFloat(), t[10].ToFloat(), t[11].ToFloat());
				l.m_vAc = Vector(t[12].ToFloat(), t[13].ToFloat(), t[14].ToFloat());
				l.m_vAs = Vector(t[15].ToFloat(), t[16].ToFloat(), t[17].ToFloat());
				l.m_vAt = Vector(t[18].ToFloat(), t[19].ToFloat(), t[20].ToFloat());
				l.m_fAts = t[21].ToFloat();
				l.m_iAnat = 1;
				l.m_bLim = false;
				nOk++;
			}
			else if (t[0] == "hinge" && t.Count() >= 5 && l.m_iType == 2)
			{
				l.m_vLo = Vector(t[3].ToFloat(), 0, 0);
				l.m_vHi = Vector(t[4].ToFloat(), 0, 0);
				l.m_bLim = true;
				l.m_iAnat = 2;
				nOk++;
			}
		}
		f.Close();
		return nOk > 0;
	}

	protected void Lim(int li, vector lo, vector hi)
	{
		ARAG_FsLink l = m_aL[li];
		l.m_bLim = true;
		l.m_vLo = lo * Math.DEG2RAD;
		l.m_vHi = hi * Math.DEG2RAD;
	}

	//! Build the 20-body man standing at origin (x, z), the real ground at origin[1]. Rest-pose coords below are
	//! relative to his feet (fs_ref.py); they are shifted to the origin.
	void Build(vector origin, float footMass, float upper, float skin)
	{
		// simulated in a LOCAL frame (origin = where he stands): float32 world coords (~km) would round his state
		m_vOrigin = origin;
		m_fGround = skin;
		float su = upper;
		int pel = Add("pelvis", -1, 0, "0 0.95 0", 11 * su, "0 0.97 0", Vector(0.04, 0.04, 0.03) * su);
		int sl = Add("spineLow", pel, 1, "0 1.02 0", 8 * su, "0 1.085 0", Cyl(8 * su, 0.12, 0.13, 1));
		int sh = Add("spineHigh", sl, 1, "0 1.15 0", 9 * su, "0 1.215 0", Cyl(9 * su, 0.13, 0.13, 1));
		int ch = Add("chest", sh, 1, "0 1.28 0", 10 * su, "0 1.39 0", Cyl(10 * su, 0.14, 0.22, 1));
		m_iChest = ch;
		int nk = Add("neck", ch, 1, "0 1.50 0", 1.2 * su, "0 1.54 0", Cyl(1.2 * su, 0.045, 0.08, 1));
		float hi = 0.4 * 5 * su * 0.01;
		int hd = Add("head", nk, 1, "0 1.58 0", 5 * su, "0 1.68 0", Vector(hi, hi, hi));
		Sph(pel, "-0.10 0.02 0", 0.10);
		Sph(pel, "0.10 0.02 0", 0.10);
		Sph(pel, "0 0.04 0", 0.11);
		Sph(sl, "0 0.065 0", 0.11);
		Sph(sh, "0 0.065 0", 0.12);
		Sph(ch, "0 0.07 0", 0.13);
		Sph(ch, "0 0.17 0", 0.12);
		Sph(nk, "0 0.04 0", 0.045);
		Sph(hd, "0 0.10 0", 0.10);
		Lim(sl, "-15 -15 -15", "30 15 15");
		Lim(sh, "-15 -15 -20", "30 15 20");
		Lim(ch, "-10 -10 -15", "20 10 15");
		Lim(nk, "-30 -40 -25", "40 40 25");
		Lim(hd, "-20 -30 -15", "25 30 15");
		for (int s = 0; s < 2; s++)
		{
			float sx = -1;
			string t = "L";
			if (s == 1)
			{
				sx = 1;
				t = "R";
			}
			int cl = Add("clavicle" + t, ch, 1, Vector(0.03 * sx, 1.45, 0), 1.5 * su, Vector(0.105 * sx, 1.45, 0), Cyl(1.5 * su, 0.04, 0.15, 0));
			int ua = Add("upperArm" + t, cl, 1, Vector(0.18 * sx, 1.45, 0), 2.2 * su, Vector(0.18 * sx, 1.31, 0), Cyl(2.2 * su, 0.05, 0.28, 1));
			int fa = Add("foreArm" + t, ua, 2, Vector(0.18 * sx, 1.17, 0), 1.4 * su, Vector(0.18 * sx, 1.05, 0), Cyl(1.4 * su, 0.042, 0.24, 1));
			int hn = Add("hand" + t, fa, 2, Vector(0.18 * sx, 0.93, 0), 0.5 * su, Vector(0.18 * sx, 0.89, 0), Cyl(0.5 * su, 0.04, 0.08, 1));
			Sph(cl, Vector(0.075 * sx, 0, 0), 0.04);
			Sph(ua, "0 -0.06 0", 0.05);
			Sph(ua, "0 -0.22 0", 0.05);
			Sph(fa, "0 -0.05 0", 0.042);
			Sph(fa, "0 -0.19 0", 0.042);
			Sph(hn, "0 -0.05 0", 0.04);
			Lim(cl, "-15 -15 -15", "15 15 15");
			Lim(ua, "-160 -40 -100", "50 40 100");
			Lim(fa, "-145 0 0", "0 0 0");
			Lim(hn, "-60 0 0", "60 0 0");
		}
		for (int s2 = 0; s2 < 2; s2++)
		{
			float sx2 = -1;
			string t2 = "L";
			if (s2 == 1)
			{
				sx2 = 1;
				t2 = "R";
			}
			int th = Add("thigh" + t2, pel, 1, Vector(0.09 * sx2, 0.90, 0), 8, Vector(0.09 * sx2, 0.70, 0), Cyl(8, 0.07, 0.40, 1));
			int sn = Add("shin" + t2, th, 2, Vector(0.09 * sx2, 0.50, 0), 3.5, Vector(0.09 * sx2, 0.29, 0), Cyl(3.5, 0.05, 0.42, 1));
			float fk = footMass / 1.1;
			int ft = Add("foot" + t2, sn, 2, Vector(0.09 * sx2, 0.08, 0), footMass, Vector(0.09 * sx2, 0.04, 0.05), Vector(0.0055, 0.0060, 0.0012) * fk);
			Sph(th, "0 -0.08 0", 0.07);
			Sph(th, "0 -0.30 0", 0.065);
			Sph(sn, "0 -0.10 0", 0.05);
			Sph(sn, "0 -0.30 0", 0.05);
			// four sole spheres: heel / ball, left / right
			Sph(ft, "-0.035 -0.055 -0.06", 0.025);
			Sph(ft, "0.035 -0.055 -0.06", 0.025);
			Sph(ft, "-0.035 -0.055 0.15", 0.025);
			Sph(ft, "0.035 -0.055 0.15", 0.025);
			Lim(th, "-120 -40 -40", "20 40 40");
			Lim(sn, "0 0 0", "140 0 0");
			Lim(ft, "-25 0 0", "45 0 0");
		}
		// joints in the parent's frame (all frames world-aligned at rest); root placed at the origin
		for (int i = m_aL.Count() - 1; i >= 0; i--)
		{
			ARAG_FsLink l = m_aL[i];
			if (l.m_iParent >= 0)
				l.m_vTree = l.m_vP - m_aL[l.m_iParent].m_vP;
		}
		BuildPairs();
		ARAG_FsLink root = m_aL[0];
		root.m_vPos = root.m_vP;
		// per-joint damping (ragdoll practice 0.2..2, higher on the light ends)
		foreach (ARAG_FsLink jl : m_aL)
		{
			string jn = jl.m_sName;
			jl.m_fJd = 0.5;
			if (jn.IndexOf("foreArm") == 0 || jn.IndexOf("shin") == 0)
				jl.m_fJd = 1;
			if (jn.IndexOf("hand") == 0 || jn.IndexOf("foot") == 0)
				jl.m_fJd = 2;
		}
	}

	protected void BuildPairs()
	{
		int n = m_aL.Count();
		foreach (ARAG_FsLink bl : m_aL)
		{
			vector bc = vector.Zero;
			int nb = bl.m_aCp.Count();
			for (int q = 0; q < nb; q++)
				bc = bc + bl.m_aCp[q];
			if (nb > 0)
				bc = bc * (1.0 / nb);
			float br = 0;
			for (int q2 = 0; q2 < nb; q2++)
				br = Math.Max(br, vector.Distance(bl.m_aCp[q2], bc) + bl.m_aCr[q2]);
			bl.m_vBc = bc;
			bl.m_fBr = br;
		}
		for (int a = 0; a < n; a++)
		{
			for (int b = a + 1; b < n; b++)
			{
				ARAG_FsLink la = m_aL[a];
				ARAG_FsLink lb = m_aL[b];
				if (lb.m_iParent == a || la.m_iParent == b)
					continue;
				int start = m_aSpA.Count();
				for (int ia = 0; ia < la.m_aCp.Count(); ia++)
				{
					for (int ib = 0; ib < lb.m_aCp.Count(); ib++)
					{
						float d0 = vector.Distance(la.m_vP + MV(la.m_R, la.m_aCp[ia]), lb.m_vP + MV(lb.m_R, lb.m_aCp[ib]));
						if (d0 > la.m_aCr[ia] + lb.m_aCr[ib] + 0.005)
						{
							m_aSpA.Insert(ia);
							m_aSpB.Insert(ib);
						}
					}
				}
				int cnt = m_aSpA.Count() - start;
				if (cnt > 0)
				{
					m_aLpA.Insert(a);
					m_aLpB.Insert(b);
					m_aLpStart.Insert(start);
					m_aLpCount.Insert(cnt);
				}
			}
		}
	}

	int Find(string name)
	{
		for (int i = 0; i < m_aL.Count(); i++)
		{
			if (m_aL[i].m_sName == name)
				return i;
		}
		return -1;
	}

	//! a ball joint's target as a rotation vector (rad), or a hinge's target angle (rv[0])
	void SetTarget(string name, vector rv, float gainScale = 1)
	{
		int i = Find(name);
		if (i < 0)
			return;
		ARAG_FsLink l = m_aL[i];
		l.m_fKp = l.m_fKp * gainScale;
		l.m_fKd = l.m_fKd * gainScale;
		if (l.m_iType == 2)
		{
			l.m_fAngT = rv[0];
			return;
		}
		float a = rv.Length();
		if (a < 1e-9)
			return;
		vector ax = rv / a;
		float sh = Math.Sin(a * 0.5);
		l.m_Qt[0] = Math.Cos(a * 0.5);
		l.m_Qt[1] = sh * ax[0];
		l.m_Qt[2] = sh * ax[1];
		l.m_Qt[3] = sh * ax[2];
	}

	//! BUILD FROM OUTSIDE (the ragdoll entity): one link. tree = joint in the parent's frame, rr = this frame in
	//! the parent's frame at rest, com / ic in this frame; restR / restP = this frame's rest pose (local frame,
	//! for the self-collision rest check). type 0 free (root), 1 ball, 2 hinge about axis.
	int AddLink(string name, int parent, int type, vector tree, vector rr[3], vector com, float mass, vector ic[3], vector axis, vector restR[3], vector restP)
	{
		ARAG_FsLink l = new ARAG_FsLink();
		l.m_sName = name;
		l.m_iParent = parent;
		l.m_iType = type;
		l.m_vAxis = axis;
		l.m_fMass = mass;
		l.m_vCom = com;
		l.m_vTree = tree;
		Copy3(rr, l.m_Rr);
		Copy3(ic, l.m_Ic);
		Copy3(restR, l.m_R);
		l.m_vP = restP;
		vector cx[3];
		Skew(com, cx);
		vector cxt[3];
		MulBT(cx, cx, cxt);
		for (int r = 0; r < 3; r++)
		{
			l.m_I0[r] = ic[r] + cxt[r] * mass;
			l.m_I1[r] = cx[r] * mass;
		}
		l.m_I2[0] = Vector(mass, 0, 0);
		l.m_I2[1] = Vector(0, mass, 0);
		l.m_I2[2] = Vector(0, 0, mass);
		l.m_Q[0] = 1;
		l.m_Qt[0] = 1;
		m_aL.Insert(l);
		if (name == "chest")
			m_iChest = m_aL.Count() - 1;
		return m_aL.Count() - 1;
	}

	//! a point mass m (kg) rigidly on link li at p (link coords): mass, centre of mass, its rotational inertia and the
	//! spatial inertia blocks about the link origin (+ m [px px^T, px; px^T, I])
	void AddPointMass(int li, vector p, float m)
	{
		if (m <= 0)
			return;
		ARAG_FsLink l = m_aL[li];
		float m0 = l.m_fMass;
		vector c0 = l.m_vCom;
		float mt = m0 + m;
		vector cn = (c0 * m0 + p * m) / mt;
		vector a = c0 - cn;
		vector b = p - cn;
		float aa = vector.Dot(a, a);
		float bb = vector.Dot(b, b);
		for (int r = 0; r < 3; r++)
		{
			vector er = vector.Zero;
			er[r] = 1;
			l.m_Ic[r] = l.m_Ic[r] + (er * aa - a * a[r]) * m0 + (er * bb - b * b[r]) * m;
		}
		l.m_fMass = mt;
		l.m_vCom = cn;
		vector px[3];
		Skew(p, px);
		vector pxt[3];
		MulBT(px, px, pxt);
		for (int k = 0; k < 3; k++)
		{
			l.m_I0[k] = l.m_I0[k] + pxt[k] * m;
			l.m_I1[k] = l.m_I1[k] + px[k] * m;
			vector ek = vector.Zero;
			ek[k] = m;
			l.m_I2[k] = l.m_I2[k] + ek;
		}
	}

	void AddSphere(int li, vector p, float r)
	{
		Sph(li, p, r);
	}

	//! world-object contact arrays sized to the link's spheres (spheres can be added after the build)
	void EnsureWorld(ARAG_FsLink l)
	{
		int nc = l.m_aCp.Count();
		while (l.m_aWOn.Count() < nc)
		{
			l.m_aWOn.Insert(false);
			l.m_aWq.Insert(vector.Zero);
			l.m_aWn.Insert(vector.Up);
			l.m_aWv.Insert(vector.Zero);
			l.m_aWAnc.Insert(vector.Zero);
			l.m_aWHas.Insert(false);
			l.m_aWSlip.Insert(false);
			l.m_aWFns.Insert(0);
			l.m_aWJ.Insert(vector.Zero);
			l.m_aWGd.Insert(0);
			l.m_aWGdDir.Insert(vector.Zero);
		}
	}

	//! an IMPULSE (N s, world) at a WORLD point on link li - applied over the next step as J / h
	void AddImpulse(int li, vector pointW, vector J)
	{
		if (li < 0 || li >= m_aL.Count())
			return;
		ARAG_FsLink l = m_aL[li];
		vector F = J / m_fH;
		l.m_vImpF = l.m_vImpF + F;
		// the lever arm from the link origin, never longer than the link itself (a hit position the game
		// reports far away - or zero - spun a limb at millions of N m: the solver went to NaN at once)
		vector com = MV(l.m_R, l.m_vCom);
		vector arm = pointW - m_vOrigin - l.m_vP;
		vector off = arm - com;
		if (off.Length() > 1.0)
			arm = com;
		else if (off.Length() > 0.25)
			arm = com + off.Normalized() * 0.25;
		l.m_vImpT = l.m_vImpT + Cr(arm, F);
	}

	//! the whole body's centre-of-mass velocity (world, m/s)
	vector ComVelocity()
	{
		vector p = vector.Zero;
		float m = 0;
		foreach (ARAG_FsLink l : m_aL)
		{
			p = p + MV(l.m_R, l.m_vVl + Cr(l.m_vVw, l.m_vCom)) * l.m_fMass;
			m += l.m_fMass;
		}
		if (m <= 0)
			return vector.Zero;
		return p / m;
	}

	//! RAGDOLL vs RAGDOLL: a's contact spheres against b's, when their bounding boxes overlap. Per touching link
	//! pair only the deepest sphere pair; equal and opposite impulses that bring the two points apart at most
	//! vmax (an approach is stopped, the overlap eased out at beta per step - never a launch). A side that does
	//! not move (bMoves false: asleep) is a wall: only the other is pushed. Returns the impulse total (N s)
	static float CollidePair(ARAG_FsRagdoll a, ARAG_FsRagdoll b, bool aMoves, bool bMoves, float beta, float vmax)
	{
		if (!a || !b || a == b || (!aMoves && !bMoves))
			return 0;
		int na = a.m_aL.Count();
		int nb = b.m_aL.Count();
		// the bounding boxes of the two bodies (link bounding spheres, world)
		array<vector> ca = {};
		array<vector> cb = {};
		vector amn = Vector(100000, 100000, 100000);
		vector amx = Vector(-100000, -100000, -100000);
		vector bmn = Vector(100000, 100000, 100000);
		vector bmx = Vector(-100000, -100000, -100000);
		for (int i = 0; i < na; i++)
		{
			ARAG_FsLink l = a.m_aL[i];
			vector c = a.m_vOrigin + l.m_vP + MV(l.m_R, l.m_vBc);
			ca.Insert(c);
			for (int x = 0; x < 3; x++)
			{
				amn[x] = Math.Min(amn[x], c[x] - l.m_fBr);
				amx[x] = Math.Max(amx[x], c[x] + l.m_fBr);
			}
		}
		for (int j = 0; j < nb; j++)
		{
			ARAG_FsLink m = b.m_aL[j];
			vector d = b.m_vOrigin + m.m_vP + MV(m.m_R, m.m_vBc);
			cb.Insert(d);
			for (int y = 0; y < 3; y++)
			{
				bmn[y] = Math.Min(bmn[y], d[y] - m.m_fBr);
				bmx[y] = Math.Max(bmx[y], d[y] + m.m_fBr);
			}
		}
		for (int z = 0; z < 3; z++)
		{
			if (amx[z] < bmn[z] || bmx[z] < amn[z])
				return 0;
		}
		float total = 0;
		for (int ia = 0; ia < na; ia++)
		{
			ARAG_FsLink la = a.m_aL[ia];
			if (la.m_aCp.Count() == 0)
				continue;
			for (int ib = 0; ib < nb; ib++)
			{
				ARAG_FsLink lb = b.m_aL[ib];
				if (lb.m_aCp.Count() == 0)
					continue;
				float rr = la.m_fBr + lb.m_fBr;
				if (vector.DistanceSq(ca[ia], cb[ib]) > rr * rr)
					continue;
				// the deepest sphere pair of these two links
				float best = 0;
				int sa = -1;
				int sb = -1;
				vector bpa;
				vector bpb;
				for (int p = 0; p < la.m_aCp.Count(); p++)
				{
					vector pa = a.m_vOrigin + la.m_vP + MV(la.m_R, la.m_aCp[p]);
					for (int q = 0; q < lb.m_aCp.Count(); q++)
					{
						vector pb = b.m_vOrigin + lb.m_vP + MV(lb.m_R, lb.m_aCp[q]);
						float pen = la.m_aCr[p] + lb.m_aCr[q] - vector.Distance(pa, pb);
						if (pen > best)
						{
							best = pen;
							sa = p;
							sb = q;
							bpa = pa;
							bpb = pb;
						}
					}
				}
				if (sa < 0)
					continue;
				vector dv = bpa - bpb;
				float dist = dv.Length();
				vector nrm = vector.Up;
				if (dist > 0.000001)
					nrm = dv / dist;	// from b to a
				vector va = MV(la.m_R, la.m_vVl + Cr(la.m_vVw, la.m_aCp[sa]));
				vector vb = MV(lb.m_R, lb.m_vVl + Cr(lb.m_vVw, lb.m_aCp[sb]));
				float vn = vector.Dot(va - vb, nrm);		// > 0: already parting
				float want = Math.Min(best * beta / a.m_fH, vmax);
				float dvn = want - vn;
				if (dvn <= 0)
					continue;
				// the two links' masses (a side that does not move: a wall)
				float inv = 0;
				if (aMoves)
					inv += 1.0 / Math.Max(la.m_fMass, 0.1);
				if (bMoves)
					inv += 1.0 / Math.Max(lb.m_fMass, 0.1);
				float J = dvn / inv;
				vector pt = (bpa + bpb) * 0.5;
				if (aMoves)
					a.AddImpulse(ia, pt, nrm * J);
				if (bMoves)
					b.AddImpulse(ib, pt, nrm * -J);
				total += J;
			}
		}
		return total;
	}

	//! the link whose contact spheres are nearest a world point
	int NearestLink(vector pointW)
	{
		vector pl = pointW - m_vOrigin;
		int best = 0;
		float bd = 1e9;
		for (int i = 0; i < m_aL.Count(); i++)
		{
			ARAG_FsLink l = m_aL[i];
			for (int c = 0; c < l.m_aCp.Count(); c++)
			{
				float d = vector.Distance(l.m_vP + MV(l.m_R, l.m_aCp[c]), pl) - l.m_aCr[c];
				if (d < bd)
				{
					bd = d;
					best = i;
				}
			}
		}
		return best;
	}

	//! fastest centre of mass of any link (m/s) - the stillness test
	float MaxLinkSpeed()
	{
		float mx = 0;
		foreach (ARAG_FsLink l : m_aL)
		{
			vector v = MV(l.m_R, l.m_vVl + Cr(l.m_vVw, l.m_vCom));
			mx = Math.Max(mx, v.Length());
		}
		return mx;
	}

	//! limits in deg (x flex, y twist, z side; a hinge uses x)
	void SetLimitDeg(int li, vector lo, vector hi)
	{
		Lim(li, lo, hi);
	}

	//! root orientation (w x y z) and position (local frame)
	void SetRoot(float q[4], vector pos)
	{
		ARAG_FsLink rt = m_aL[0];
		for (int k = 0; k < 4; k++)
			rt.m_Q[k] = q[k];
		rt.m_vPos = pos;
	}

	void Finalise(vector origin, float skin)
	{
		m_vOrigin = origin;
		m_fGround = skin;
		m_fSkin = skin;
		m_bTerrain = true;
		BuildPairs();
	}

	//! link frames (m_R, m_vP) from the CURRENT state. A Step leaves them at the state it started from (one step
	//! old); this brings them up to date (the next Step recomputes them anyway, so the physics is unchanged)
	void Kinematics()
	{
		int n = m_aL.Count();
		for (int i = 0; i < n; i++)
		{
			ARAG_FsLink l = m_aL[i];
			if (l.m_iType == 0)
			{
				QRot(l.m_Q, l.m_R);
				l.m_vP = l.m_vPos;
				continue;
			}
			ARAG_FsLink p = m_aL[l.m_iParent];
			vector Rq[3];
			if (l.m_iType == 1)
				QRot(l.m_Q, Rq);
			else
				AxisRot(l.m_vAxis, l.m_fAng, Rq);
			vector Rj[3];
			Mul(l.m_Rr, Rq, Rj);
			Mul(p.m_R, Rj, l.m_R);
			l.m_vP = p.m_vP + MV(p.m_R, l.m_vTree);
		}
	}

	//! a link frame as an ENTITY matrix (axes as mat[0..2], world): valid after a Step
	void LinkMatrix(int i, out vector mat[4])
	{
		ARAG_FsLink l = m_aL[i];
		Transpose(l.m_R, mat);
		mat[3] = m_vOrigin + l.m_vP;
	}

	//! world rotation (rows) and local origin of a link
	void LinkPose(int i, out vector R[3], out vector P)
	{
		ARAG_FsLink l = m_aL[i];
		Copy3(l.m_R, R);
		P = l.m_vP;
	}

	FileHandle m_Rec;		//!< if set: one row per step (t, ground force, every link's COM in the local frame)
	protected float m_fRecT;

	void RecordHeader()
	{
		if (!m_Rec)
			return;
		string hd = "t,fx,fy,fz";
		foreach (ARAG_FsLink l : m_aL)
			hd += string.Format(",%1.x,%1.y,%1.z", l.m_sName);
		m_Rec.Write(hd + "\n");
		m_fRecT = 0;
	}

	protected void RecordRow()
	{
		m_fRecT += m_fH;
		string row = string.Format("%1,%2,%3,%4", m_fRecT, m_vForce[0], m_vForce[1], m_vForce[2]);
		for (int i = 0; i < m_aL.Count(); i++)
		{
			vector c = ComLocal(i);
			row += string.Format(",%1,%2,%3", c[0], c[1], c[2]);
		}
		m_Rec.Write(row + "\n");
	}

	protected static string V3(vector v)
	{
		return string.Format(" %1 %2 %3", v[0], v[1], v[2]);
	}

	//! write the model as built (for the Python twin: fs_ref.load_model) - one line per link / sphere / limit
	void Export(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return;
		f.WriteLine(string.Format("fsmodel 1 links %1 skin %2 h %3", m_aL.Count(), m_fSkin, m_fH));
		for (int i = 0; i < m_aL.Count(); i++)
		{
			ARAG_FsLink l = m_aL[i];
			string ln = string.Format("link %1 %2 %3 %4", i, l.m_sName, l.m_iParent, l.m_iType);
			ln += V3(l.m_vAxis) + V3(l.m_vTree);
			ln += V3(l.m_Rr[0]) + V3(l.m_Rr[1]) + V3(l.m_Rr[2]);
			ln += V3(l.m_vCom) + string.Format(" %1", l.m_fMass);
			ln += V3(l.m_Ic[0]) + V3(l.m_Ic[1]) + V3(l.m_Ic[2]);
			ln += V3(l.m_R[0]) + V3(l.m_R[1]) + V3(l.m_R[2]) + V3(l.m_vP);
			f.WriteLine(ln);
			for (int c = 0; c < l.m_aCp.Count(); c++)
				f.WriteLine(string.Format("sphere %1", i) + V3(l.m_aCp[c]) + string.Format(" %1", l.m_aCr[c]));
			if (l.m_bLim)
				f.WriteLine(string.Format("limit %1", i) + V3(l.m_vLo) + V3(l.m_vHi));
			if (l.m_iAnat == 1)
				f.WriteLine(string.Format("anat %1 ball", i) + V3(l.m_vAn) + V3(l.m_vAf) + V3(l.m_vAa) + V3(l.m_vAc) + V3(l.m_vAs) + V3(l.m_vAt) + string.Format(" %1", l.m_fAts));
		}
		f.WriteLine("root" + V3(m_aL[0].m_vPos));
		f.Close();
	}

	int SelfPairs()
	{
		return m_aSpA.Count();
	}

	//! a point contact on l (implicit): 'mass' mn along the world normal nW at rc, explicit world force f0
	//! a point 'mass' K (link coords, F = -K a_point) at rc into the articulated inertia: [[-rx K rx, rx K], [-K rx, K]]
	//! (K need not be symmetric: an exact slipping contact's is not)
	protected static void AddK(ARAG_FsLink l, vector rc, vector K[3])
	{
		vector rx[3];
		Skew(rc, rx);
		vector rk[3];
		Mul(rx, K, rk);
		vector rkr[3];
		Mul(rk, rx, rkr);
		vector kr[3];
		Mul(K, rx, kr);
		for (int r = 0; r < 3; r++)
		{
			l.m_A[r] = l.m_A[r] - rkr[r];
			l.m_B[r] = l.m_B[r] + rk[r];
			l.m_D[r] = l.m_D[r] - kr[r];
			l.m_C[r] = l.m_C[r] + K[r];
		}
	}

	protected void AddPoint(ARAG_FsLink l, vector rc, vector nW, float mn, vector f0)
	{
		vector nL = MtV(l.m_R, nW);
		vector K[3];
		K[0] = nL * (mn * nL[0]);
		K[1] = nL * (mn * nL[1]);
		K[2] = nL * (mn * nL[2]);
		AddK(l, rc, K);
		vector fl = MtV(l.m_R, f0);
		l.m_vPn = l.m_vPn - Cr(rc, fl);
		l.m_vPf = l.m_vPf - fl;
	}

	// SELF-COLLISION of the step's first solve, replayed by a re-solve (the same pose and velocities)
	protected ref array<int> m_aScL = {};
	protected ref array<vector> m_aScRc = {};
	protected ref array<vector> m_aScN = {};
	protected ref array<float> m_aScMn = {};
	protected ref array<vector> m_aScF = {};

	protected void AddSelfPoint(ARAG_FsLink l, int li, vector rc, vector nW, float mn, vector f0)
	{
		AddPoint(l, rc, nW, mn, f0);
		m_aScL.Insert(li);
		m_aScRc.Insert(rc);
		m_aScN.Insert(nW);
		m_aScMn.Insert(mn);
		m_aScF.Insert(f0);
	}

	//! SELF-COLLISION: each side implicit against the other's point moving at its current velocity
	protected void SelfCollide()
	{
		if (m_bGroundFresh)
		{
			// a re-solve: the first solve's pairs, as they were
			for (int sr = 0; sr < m_aScL.Count(); sr++)
				AddPoint(m_aL[m_aScL[sr]], m_aScRc[sr], m_aScN[sr], m_aScMn[sr], m_aScF[sr]);
			return;
		}
		m_aScL.Clear();
		m_aScRc.Clear();
		m_aScN.Clear();
		m_aScMn.Clear();
		m_aScF.Clear();
		m_fSelfPen = 0;
		float h = m_fH;
		float mn = h * h * m_fSelfK + h * m_fSelfC;
		vector gup = Vector(0, G, 0);
		for (int p = 0; p < m_aLpA.Count(); p++)
		{
			ARAG_FsLink la = m_aL[m_aLpA[p]];
			ARAG_FsLink lb = m_aL[m_aLpB[p]];
			// broadphase: the two bodies' bounding spheres
			vector ca = la.m_vP + MV(la.m_R, la.m_vBc);
			vector cb = lb.m_vP + MV(lb.m_R, lb.m_vBc);
			float rr = la.m_fBr + lb.m_fBr;
			if (vector.DistanceSq(ca, cb) > rr * rr)
				continue;
			int st = m_aLpStart[p];
			int en = st + m_aLpCount[p];
			for (int k = st; k < en; k++)
			{
				vector rca = la.m_aCp[m_aSpA[k]];
				vector rcb = lb.m_aCp[m_aSpB[k]];
				vector pa = la.m_vP + MV(la.m_R, rca);
				vector pb = lb.m_vP + MV(lb.m_R, rcb);
				vector dv = pa - pb;
				float dist = dv.Length();
				float pen = la.m_aCr[m_aSpA[k]] + lb.m_aCr[m_aSpB[k]] - dist;
				if (pen <= 0)
					continue;
				m_fSelfPen = Math.Max(m_fSelfPen, pen);
				if (m_fSelfK <= 0)
					continue;
				vector nrm = vector.Up;
				if (dist > 0.000001)
					nrm = dv / dist;
				vector va = MV(la.m_R, la.m_vVl + Cr(la.m_vVw, rca));
				vector vb = MV(lb.m_R, lb.m_vVl + Cr(lb.m_vVw, rcb));
				float vn = vector.Dot(va - vb, nrm);
				float f = m_fSelfK * (pen - h * vn) - m_fSelfC * vn;
				// + K g_up: undo the fake +g base acceleration
				float gn = mn * vector.Dot(nrm, gup);
				AddSelfPoint(la, m_aLpA[p], rca, nrm, mn, nrm * (f + gn));
				vector nb = nrm * -1;
				AddSelfPoint(lb, m_aLpB[p], rcb, nb, mn, nb * f + nrm * gn);
			}
		}
	}

	//! Standing gains (fs_ref.set_gains)
	void SetGains(float scale, float ankle)
	{
		foreach (ARAG_FsLink l : m_aL)
		{
			if (l.m_iType == 0)
				continue;
			float k = 0;
			string n = l.m_sName;
			if (n.IndexOf("spineLow") == 0)
				k = 1500;
			else if (n.IndexOf("spineHigh") == 0)
				k = 1200;
			else if (n.IndexOf("chest") == 0)
				k = 1000;
			else if (n.IndexOf("neck") == 0)
				k = 150;
			else if (n.IndexOf("head") == 0)
				k = 80;
			else if (n.IndexOf("clavicle") == 0 || n.IndexOf("upperArm") == 0)
				k = 150;
			else if (n.IndexOf("foreArm") == 0)
				k = 60;
			else if (n.IndexOf("hand") == 0)
				k = 15;
			else if (n.IndexOf("thigh") == 0 || n.IndexOf("shin") == 0)
				k = 2000;
			else if (n.IndexOf("foot") == 0)
			{
				k = 1200;
				if (ankle > 0)
					k = ankle;
			}
			l.m_fKp = k * scale;
			l.m_fKd = 0.1 * k * scale;
		}
	}

	// -- one step ---------------------------------------------------------------------------------------
	void Step()
	{
		int passes = Math.ClampInt(m_iCoulombPasses, 1, COULOMB_PASSES);
		// exact friction needs its guards (a re-solve): in one solve it let pulling contacts and reversed slides
		// through (fs_ref, a tumble on the ground: up to 1 kJ gained, 17 m/s). One solve = the lagged law
		bool exact = m_bExactCoulomb && m_fMu > 0 && passes > 1;
		if (exact)
			SaveContacts();
		m_bGroundFresh = false;
		for (int pass = 0; pass < passes; pass++)
		{
			if (pass > 0)
				RestoreContacts();
			Solve(exact);
			if (!exact || pass == passes - 1)
				break;
			if (CoulombGuards() == 0)
				break;
			m_iCoulombRedos++;
		}
		foreach (ARAG_FsLink li : m_aL)
		{
			// one step only (a hit)
			li.m_vImpF = vector.Zero;
			li.m_vImpT = vector.Zero;
		}
		Finish();
	}

	//! contact state at the start of the step; the guards cleared
	protected void SaveContacts()
	{
		foreach (ARAG_FsLink l : m_aL)
		{
			int nc = l.m_aCp.Count();
			if (nc == 0)
				continue;
			l.m_aSvAnchor.Copy(l.m_aAnchor);
			l.m_aSvHas.Copy(l.m_aHas);
			l.m_aSvSlip.Copy(l.m_aSlip);
			l.m_aSvFns.Copy(l.m_aFns);
			for (int c = 0; c < nc; c++)
				l.m_aGd[c] = 0;
			int nw = l.m_aWOn.Count();
			if (nw == 0)
				continue;
			l.m_aSvWq.Copy(l.m_aWq);
			l.m_aSvWAnc.Copy(l.m_aWAnc);
			l.m_aSvWHas.Copy(l.m_aWHas);
			l.m_aSvWSlip.Copy(l.m_aWSlip);
			l.m_aSvWFns.Copy(l.m_aWFns);
			for (int w = 0; w < nw; w++)
				l.m_aWGd[w] = 0;
		}
	}

	protected void RestoreContacts()
	{
		foreach (ARAG_FsLink l : m_aL)
		{
			if (l.m_aCp.Count() == 0)
				continue;
			l.m_aAnchor.Copy(l.m_aSvAnchor);
			l.m_aHas.Copy(l.m_aSvHas);
			l.m_aSlip.Copy(l.m_aSvSlip);
			l.m_aFns.Copy(l.m_aSvFns);
			if (l.m_aWOn.Count() == 0)
				continue;
			l.m_aWq.Copy(l.m_aSvWq);
			l.m_aWAnc.Copy(l.m_aSvWAnc);
			l.m_aWHas.Copy(l.m_aSvWHas);
			l.m_aWSlip.Copy(l.m_aSvWSlip);
			l.m_aWFns.Copy(l.m_aSvWFns);
		}
	}

	//! EXACT Coulomb, after a solve: new guards (fs_ref Sim.step). Returns how many changed (0 = the solve stands).
	protected int CoulombGuards()
	{
		float h = m_fH;
		int changed = 0;
		vector gup = Vector(0, G, 0);
		foreach (ARAG_FsContact cn : m_aCon)
		{
			ARAG_FsLink lc = m_aL[cn.m_iLink];
			int si = cn.m_iSphere;
			int gd = lc.m_aGd[si];
			if (cn.m_bWorld)
				gd = lc.m_aWGd[si];
			// the point's acceleration as solved (fake frame: + g)
			vector aw = MV(lc.m_R, lc.m_vAl + Cr(lc.m_vAw, cn.m_vRc));
			vector nn = cn.m_vN;
			if (cn.m_bEx)
			{
				vector Fc = cn.m_vF0 - cn.m_vT * (cn.m_fMn * vector.Dot(nn, aw));
				vector at = aw - gup;
				at = at - nn * vector.Dot(at, nn);
				if (vector.Dot(Fc, nn) < 0 && (gd & 1) == 0)
					gd = gd | 1;		// pulling: released
				else if (cn.m_fVtn + h * vector.Dot(at, cn.m_vSh) < 0 && (gd & 2) == 0)
					gd = gd | 2;		// its friction would reverse the slide: sticks
				else
					continue;
			}
			else
			{
				if ((gd & 4) != 0)
					continue;
				vector F = cn.m_vF0 - aw * cn.m_fMt - nn * ((cn.m_fMn - cn.m_fMt) * vector.Dot(nn, aw));
				float fn = vector.Dot(F, nn);
				vector ftv = F - nn * fn;
				float ftn = ftv.Length();
				if (fn < 0)
				{
					// pulling: released
					if ((gd & 1) != 0)
						continue;
					gd = gd | 1;
					if (cn.m_bWorld)
						lc.m_aWGd[si] = gd;
					else
						lc.m_aGd[si] = gd;
					changed++;
					continue;
				}
				if (ftn <= m_fMu * fn * 1.02 + 1)
					continue;
				// a stick holding more than mu x its normal force: slips in this step, against that force
				gd = gd | 4;
				if ((gd & 2) != 0)
					gd = gd - 2;
				if (cn.m_bWorld)
					lc.m_aWGdDir[si] = ftv * (-1 / ftn);
				else
					lc.m_aGdDir[si] = ftv * (-1 / ftn);
			}
			if (cn.m_bWorld)
				lc.m_aWGd[si] = gd;
			else
				lc.m_aGd[si] = gd;
			changed++;
		}
		return changed;
	}

	//! the step's first solve is done: a re-solve starts from the same pose and velocities, so it reuses that
	//! solve's terrain heights (engine queries: the costliest part of a solve in script) and self-collision
	protected bool m_bGroundFresh;

	//! one solve of the step: kinematics, contacts, articulated inertias, accelerations (no state advanced but the
	//! contacts' stick / slip bookkeeping, which a re-solve restores first)
	protected void Solve(bool exact)
	{
		float h = m_fH;
		int n = m_aL.Count();
		m_aCon.Clear();
		m_iConUsed = 0;
		vector gupL;
		// PASS 1: kinematics, velocities, bias, contacts
		for (int i = 0; i < n; i++)
		{
			ARAG_FsLink l = m_aL[i];
			vector vJw = vector.Zero;
			vector vJl = vector.Zero;
			if (l.m_iType == 0)
			{
				QRot(l.m_Q, l.m_R);
				l.m_vP = l.m_vPos;
				// E = R^T (world -> body)
				Transpose(l.m_R, l.m_E);
				l.m_vVw = l.m_vQd;
				l.m_vVl = l.m_vQdL;
				vJw = l.m_vQd;
				vJl = l.m_vQdL;
			}
			else
			{
				ARAG_FsLink p = m_aL[l.m_iParent];
				vector Rq[3];
				if (l.m_iType == 1)
				{
					QRot(l.m_Q, Rq);
					vJw = l.m_vQd;
				}
				else
				{
					AxisRot(l.m_vAxis, l.m_fAng, Rq);
					vJw = l.m_vAxis * l.m_vQd[0];
				}
				vector Rj[3];
				Mul(l.m_Rr, Rq, Rj);
				Mul(p.m_R, Rj, l.m_R);
				l.m_vP = p.m_vP + MV(p.m_R, l.m_vTree);
				Transpose(Rj, l.m_E);
				// v = X v_p + vJ
				l.m_vVw = MV(l.m_E, p.m_vVw) + vJw;
				l.m_vVl = MV(l.m_E, p.m_vVl - Cr(l.m_vTree, p.m_vVw));
			}
			// c = v x vJ (motion cross)
			l.m_vCw = Cr(l.m_vVw, vJw);
			l.m_vCl = Cr(l.m_vVw, vJl) + Cr(l.m_vVl, vJw);
			Copy3(l.m_I0, l.m_A);
			Copy3(l.m_I1, l.m_B);
			Copy3(l.m_I2, l.m_C);
			Transpose(l.m_I1, l.m_D);
			// pA = v x* (I v)
			vector ivn = MV(l.m_I0, l.m_vVw) + MV(l.m_I1, l.m_vVl);
			vector ivf = MtV(l.m_I1, l.m_vVw) + MV(l.m_I2, l.m_vVl);
			l.m_vPn = Cr(l.m_vVw, ivn) + Cr(l.m_vVl, ivf);
			l.m_vPf = Cr(l.m_vVw, ivf);
			if (m_fLinDamp > 0 || m_fAngDamp > 0)
			{
				// BODY DAMPING, implicit: f = -cl m (v_com + h a_com) at the COM, tau = -ca Ic (w + h alpha)
				vector rcm = l.m_vCom;
				float kc = h * m_fLinDamp * l.m_fMass;
				vector rxc[3];
				Skew(rcm, rxc);
				vector rr[3];
				Mul(rxc, rxc, rr);
				float ha = h * m_fAngDamp;
				l.m_A[0] = l.m_A[0] - rr[0] * kc + l.m_Ic[0] * ha;
				l.m_A[1] = l.m_A[1] - rr[1] * kc + l.m_Ic[1] * ha;
				l.m_A[2] = l.m_A[2] - rr[2] * kc + l.m_Ic[2] * ha;
				l.m_B[0] = l.m_B[0] + rxc[0] * kc;
				l.m_B[1] = l.m_B[1] + rxc[1] * kc;
				l.m_B[2] = l.m_B[2] + rxc[2] * kc;
				l.m_D[0] = l.m_D[0] - rxc[0] * kc;
				l.m_D[1] = l.m_D[1] - rxc[1] * kc;
				l.m_D[2] = l.m_D[2] - rxc[2] * kc;
				l.m_C[0] = l.m_C[0] + Vector(kc, 0, 0);
				l.m_C[1] = l.m_C[1] + Vector(0, kc, 0);
				l.m_C[2] = l.m_C[2] + Vector(0, 0, kc);
				vector vcm = l.m_vVl + Cr(l.m_vVw, rcm);
				// + undo the fake +g base acceleration
				vector fd = vcm * (-m_fLinDamp * l.m_fMass) + MtV(l.m_R, Vector(0, G, 0)) * kc;
				l.m_vPn = l.m_vPn - Cr(rcm, fd);
				l.m_vPf = l.m_vPf - fd;
				l.m_vPn = l.m_vPn + MV(l.m_Ic, l.m_vVw) * m_fAngDamp;
			}
			if (i == m_iChest && m_vPush.LengthSq() > 0)
			{
				vector fpl = MtV(l.m_R, m_vPush);
				l.m_vPn = l.m_vPn - Cr(l.m_vCom, fpl);
				l.m_vPf = l.m_vPf - fpl;
			}
			if (l.m_vExtF.LengthSq() > 0)
			{
				vector fel = MtV(l.m_R, l.m_vExtF);
				l.m_vPn = l.m_vPn - Cr(l.m_vCom, fel);
				l.m_vPf = l.m_vPf - fel;
			}
			if (l.m_vImpF.LengthSq() > 0)
			{
				// one step only (a hit)
				l.m_vPn = l.m_vPn - MtV(l.m_R, l.m_vImpT);
				l.m_vPf = l.m_vPf - MtV(l.m_R, l.m_vImpF);
			}
			// GROUND CONTACT
			int nc = l.m_aCp.Count();
			if (nc == 0)
				continue;
			vector nL;
			bool lnDone = false;	// the link's terrain normal: measured once, at its centre of mass, when a sphere is close
			vector lnGround = vector.Up;
			float mn = h * h * m_fKn + h * m_fCn;
			float mt = h * h * m_fKt + h * m_fCt;
			for (int ci = 0; ci < nc; ci++)
			{
				vector rc = l.m_aCp[ci];
				vector pw = l.m_vP + MV(l.m_R, rc);
				vector gn = vector.Up;
				float d = m_fGround - (pw[1] - l.m_aCr[ci]);
				if (m_bTerrain)
				{
					// the terrain under this sphere: height, and its slope only when close (the slope is the LINK's:
					// four terrain queries per link, not per sphere - the terrain is smooth over a body part)
					float gy;
					if (m_bGroundFresh)
						gy = l.m_aGyC[ci];
					else
					{
						gy = GroundY(pw);
						l.m_aGyC[ci] = gy;
						if (gy + m_fSkin + m_fMargin - (pw[1] - l.m_aCr[ci]) > -0.05)
						{
							if (!lnDone)
							{
								lnGround = GroundNormal(l.m_vP + MV(l.m_R, l.m_vCom));
								lnDone = true;
							}
							l.m_aGnC[ci] = lnGround;
						}
					}
					d = gy + m_fSkin + m_fMargin - (pw[1] - l.m_aCr[ci]);
					if (d > -0.05)
					{
						gn = l.m_aGnC[ci];
						d = l.m_aCr[ci] - vector.Dot(gn, pw - Vector(pw[0], gy + m_fSkin + m_fMargin, pw[2]));
					}
				}
				if (d <= 0)
				{
					l.m_aHas[ci] = false;
					continue;
				}
				if (exact && (l.m_aGd[ci] & 1) != 0)
				{
					// released: its solved normal force pulled (the ground only pushes)
					l.m_aHas[ci] = false;
					continue;
				}
				d = Math.Min(d, DepenCap(m_fKn, m_fCn, h));
				l.m_aNrm[ci] = gn;
				vector vl = l.m_vVl + Cr(l.m_vVw, rc);
				vector vw = MV(l.m_R, vl);
				float vn = vector.Dot(vw, gn);
				vector vt = vw - gn * vn;
				float vtn = vt.Length();
				float fn0 = m_fKn * (d - h * vn) - m_fCn * vn;
				// FRICTION, stick / slip (Coulomb; fs_ref). Stick: anchored spring-damper. Slip: no spring, an implicit
				// drag of mu x the last normal force at this slip speed; sticks again below V_STICK. A contact that
				// lands with a sideways speed starts slipping.
				if (!l.m_aHas[ci])
				{
					l.m_aAnchor[ci] = pw;
					l.m_aHas[ci] = true;
					l.m_aSlip[ci] = vtn > V_STICK;
					l.m_aFns[ci] = Math.Max(fn0, 0);
				}
				int gd = 0;
				if (exact)
					gd = l.m_aGd[ci];
				bool held = (gd & 2) != 0;
				if (held && l.m_aSlip[ci])
				{
					// the friction would reverse its slide: sticks here
					l.m_aSlip[ci] = false;
					l.m_aAnchor[ci] = pw;
				}
				if ((gd & 4) != 0)
					l.m_aSlip[ci] = true;		// held more than mu x its normal force: slips now
				if (l.m_aSlip[ci] && vtn < V_STICK && (gd & 4) == 0)
				{
					l.m_aSlip[ci] = false;
					l.m_aAnchor[ci] = pw;
				}
				float mtc = mt;
				vector ft0;
				if (!l.m_aSlip[ci])
				{
					vector sraw = pw - l.m_aAnchor[ci];
					vector sv = sraw - gn * vector.Dot(sraw, gn);
					ft0 = (sv + vt * h) * -m_fKt - vt * m_fCt;
					// would hold more than Coulomb allows while moving: slips now
					if (!held && vtn > V_STICK && ft0.Length() > m_fMu * l.m_aFns[ci])
						l.m_aSlip[ci] = true;
				}
				nL = MtV(l.m_R, gn);
				vector K[3];
				vector f0;
				ARAG_FsContact con = NewContact();
				if (l.m_aSlip[ci] && exact)
				{
					// EXACT Coulomb: F = (n - mu s^) Fn, Fn = fn0 - mn n.a of THIS solve (+ Kw g_up: the gravity trick)
					vector sh;
					if ((gd & 4) != 0)
						sh = l.m_aGdDir[ci];
					else
						sh = vt / vtn;
					vector td = gn - sh * m_fMu;
					f0 = td * (fn0 + mn * gn[1] * G);
					vector tL = MtV(l.m_R, td);
					K[0] = nL * (mn * tL[0]);
					K[1] = nL * (mn * tL[1]);
					K[2] = nL * (mn * tL[2]);
					mtc = 0;
					con.m_bEx = true;
					con.m_vT = td;
					con.m_vSh = sh;
					con.m_fVtn = vtn;
				}
				else
				{
					if (l.m_aSlip[ci])
					{
						float cs = m_fMu * l.m_aFns[ci] / vtn;
						mtc = h * cs;
						ft0 = vt * -cs;
					}
					float dm = mn - mtc;
					// + Kw * g_up: undo the fake +g base acceleration (the gravity trick); Kw = mt I + dm n n^T
					f0 = gn * fn0 + ft0 + Vector(0, mtc * G, 0) + gn * (dm * gn[1] * G);
					// implicit part: an anisotropic 'mass' K = mt I + dm n n^T at rc, into the articulated inertia
					K[0] = Vector(mtc, 0, 0) + nL * (dm * nL[0]);
					K[1] = Vector(0, mtc, 0) + nL * (dm * nL[1]);
					K[2] = Vector(0, 0, mtc) + nL * (dm * nL[2]);
				}
				AddK(l, rc, K);
				vector fl = MtV(l.m_R, f0);
				l.m_vPn = l.m_vPn - Cr(rc, fl);
				l.m_vPf = l.m_vPf - fl;
				con.m_iLink = i;
				con.m_iSphere = ci;
				con.m_vRc = rc;
				con.m_fMn = mn;
				con.m_fMt = mtc;
				con.m_vF0 = f0;
				con.m_vN = gn;
				m_aCon.Insert(con);
			}
			if (m_bWorld && l.m_aWOn.Count() == nc)
			{
				float mnw = h * h * WORLD_K * m_fKn + h * WORLD_C * m_fCn;
				float mtw = h * h * WORLD_K * m_fKt + h * WORLD_C * m_fCt;
				for (int wi = 0; wi < nc; wi++)
				{
					if (!l.m_aWOn[wi])
						continue;
					vector rcw = l.m_aCp[wi];
					vector pww = l.m_vP + MV(l.m_R, rcw);
					vector wn = l.m_aWn[wi];
					vector wv = l.m_aWv[wi];
					// the object's surface moves with it over the frame
					l.m_aWq[wi] = l.m_aWq[wi] + wv * h;
					float dw = l.m_aCr[wi] - vector.Dot(wn, pww - l.m_aWq[wi]);
					if (dw <= 0 || (exact && (l.m_aWGd[wi] & 1) != 0))
					{
						l.m_aWHas[wi] = false;
						continue;
					}
					dw = Math.Min(dw, DepenCap(WORLD_K * m_fKn, WORLD_C * m_fCn, h));
					vector vrel = MV(l.m_R, l.m_vVl + Cr(l.m_vVw, rcw)) - wv;
					float vnw = vector.Dot(vrel, wn);
					vector vtw = vrel - wn * vnw;
					float vtnw = vtw.Length();
					vnw = Math.Clamp(vnw, -ARAG_FsWorld.s_fMaxSurfaceSpeed, ARAG_FsWorld.s_fMaxSurfaceSpeed);	// (was 15: a faster car outran its plane)
					// softer and better damped than the ground (planes refreshed once a frame, mesh normals vary)
					float fnw = Math.Clamp(WORLD_K * m_fKn * (dw - h * vnw) - WORLD_C * m_fCn * vnw, 0, 8000);
					// friction: stick / slip as the ground's, relative to the object
					if (!l.m_aWHas[wi])
					{
						l.m_aWAnc[wi] = pww;
						l.m_aWHas[wi] = true;
						l.m_aWSlip[wi] = vtnw > V_STICK;
						l.m_aWFns[wi] = fnw;
					}
					else
						l.m_aWAnc[wi] = l.m_aWAnc[wi] + wv * h;
					int gdw = 0;
					if (exact)
						gdw = l.m_aWGd[wi];
					bool heldw = (gdw & 2) != 0;
					if (heldw && l.m_aWSlip[wi])
					{
						l.m_aWSlip[wi] = false;
						l.m_aWAnc[wi] = pww;
					}
					if ((gdw & 4) != 0)
						l.m_aWSlip[wi] = true;
					if (l.m_aWSlip[wi] && vtnw < V_STICK && (gdw & 4) == 0)
					{
						l.m_aWSlip[wi] = false;
						l.m_aWAnc[wi] = pww;
					}
					float mtwc = mtw;
					vector ftw;
					if (!l.m_aWSlip[wi])
					{
						vector swr = pww - l.m_aWAnc[wi];
						vector svw = swr - wn * vector.Dot(swr, wn);
						ftw = (svw + vtw * h) * -(WORLD_K * m_fKt) - vtw * (WORLD_C * m_fCt);
						if (!heldw && vtnw > V_STICK && ftw.Length() > m_fMu * l.m_aWFns[wi])
							l.m_aWSlip[wi] = true;
					}
					vector nLw = MtV(l.m_R, wn);
					vector Kw[3];
					vector f0w;
					ARAG_FsContact cw = NewContact();
					if (l.m_aWSlip[wi] && exact)
					{
						// EXACT Coulomb, as the ground's (relative to the object)
						vector shw;
						if ((gdw & 4) != 0)
							shw = l.m_aWGdDir[wi];
						else
							shw = vtw / vtnw;
						vector tdw = wn - shw * m_fMu;
						f0w = tdw * (fnw + mnw * wn[1] * G);
						vector tLw = MtV(l.m_R, tdw);
						Kw[0] = nLw * (mnw * tLw[0]);
						Kw[1] = nLw * (mnw * tLw[1]);
						Kw[2] = nLw * (mnw * tLw[2]);
						mtwc = 0;
						cw.m_bEx = true;
						cw.m_vT = tdw;
						cw.m_vSh = shw;
						cw.m_fVtn = vtnw;
					}
					else
					{
						if (l.m_aWSlip[wi])
						{
							float csw = m_fMu * l.m_aWFns[wi] / vtnw;
							mtwc = h * csw;
							ftw = vtw * -csw;
						}
						float dmw = mnw - mtwc;
						f0w = wn * fnw + ftw + Vector(0, mtwc * G, 0) + wn * (dmw * wn[1] * G);
						Kw[0] = Vector(mtwc, 0, 0) + nLw * (dmw * nLw[0]);
						Kw[1] = Vector(0, mtwc, 0) + nLw * (dmw * nLw[1]);
						Kw[2] = Vector(0, 0, mtwc) + nLw * (dmw * nLw[2]);
					}
					AddK(l, rcw, Kw);
					vector flw = MtV(l.m_R, f0w);
					l.m_vPn = l.m_vPn - Cr(rcw, flw);
					l.m_vPf = l.m_vPf - flw;
					cw.m_iLink = i;
					cw.m_iSphere = wi;
					cw.m_vRc = rcw;
					cw.m_fMn = mnw;
					cw.m_fMt = mtwc;
					cw.m_vF0 = f0w;
					cw.m_vN = wn;
					cw.m_bWorld = true;
					m_aCon.Insert(cw);
				}
			}
		}
		SelfCollide();
		// PASS 2: articulated inertias, leaf to root
		for (int j = n - 1; j >= 0; j--)
		{
			ARAG_FsLink lj = m_aL[j];
			if (lj.m_iType == 0)
				continue;
			vector Ia0[3];
			vector Ia1[3];
			vector Ia2[3];
			vector Ia3[3];			// lower-left
			vector pan;
			vector paf;
			if (lj.m_iType == 1)
			{
				// BALL: S = [I; 0] -> U = [A; B^T], D = A (+ drives / limits / damping)
				float jdb = m_fBaseKd;
				if (lj.m_fJd >= 0)
					jdb = lj.m_fJd;
				vector kpv = Vector(lj.m_fKp, lj.m_fKp, lj.m_fKp);
				vector kdv = Vector(lj.m_fKd, lj.m_fKd, lj.m_fKd);
				if (lj.m_bVecGains)
				{
					kpv = lj.m_vKpv;
					kdv = lj.m_vKdv;
				}
				vector err = vector.Zero;
				if (kpv[0] > 0 || kpv[1] > 0 || kpv[2] > 0)
				{
					float qc[4];
					qc[0] = lj.m_Qt[0];
					qc[1] = -lj.m_Qt[1];
					qc[2] = -lj.m_Qt[2];
					qc[3] = -lj.m_Qt[3];
					float qe[4];
					QMul(qc, lj.m_Q, qe);
					err = QLog(qe);
				}
				vector tau;
				vector kdd;
				vector kpd;
				vector qdb = lj.m_vQd;
				for (int bx = 0; bx < 3; bx++)
				{
					float tp = -kpv[bx] * (err[bx] + h * qdb[bx]) - kdv[bx] * qdb[bx];
					float kpx = kpv[bx];
					float kdx = kdv[bx];
					if (lj.m_fTmax > 0 && Math.AbsFloat(tp) > lj.m_fTmax)
					{
						// MUSCLE STRENGTH: the gains shrink past the max torque (still implicit, still stable)
						float sc = lj.m_fTmax / Math.AbsFloat(tp);
						tp = tp * sc;
						kpx = kpx * sc;
						kdx = kdx * sc;
					}
					tau[bx] = tp - jdb * qdb[bx];
					kdd[bx] = kdx + jdb;
					kpd[bx] = kpx;
				}
				vector Dadd[3];
				if (lj.m_iAnat == 1)
					AnatBall(lj, h, tau, Dadd);
				else if (lj.m_bLim)
				{
					vector ang = QLog(lj.m_Q);
					for (int ax = 0; ax < 3; ax++)
					{
						float ex = 0;
						if (ang[ax] > lj.m_vHi[ax])
							ex = ang[ax] - lj.m_vHi[ax];
						else if (ang[ax] < lj.m_vLo[ax])
							ex = ang[ax] - lj.m_vLo[ax];
						if (ex != 0)
						{
							tau[ax] = tau[ax] - m_fLimKp * (ex + h * lj.m_vQd[ax]) - m_fLimKd * lj.m_vQd[ax];
							kdd[ax] = kdd[ax] + m_fLimKd;
							kpd[ax] = kpd[ax] + m_fLimKp;
						}
					}
				}
				vector D[3];
				Copy3(lj.m_A, D);
				D[0] = D[0] + Vector(h * kdd[0] + h * h * kpd[0], 0, 0);
				D[1] = D[1] + Vector(0, h * kdd[1] + h * h * kpd[1], 0);
				D[2] = D[2] + Vector(0, 0, h * kdd[2] + h * h * kpd[2]);
				D[0] = D[0] + Dadd[0];
				D[1] = D[1] + Dadd[1];
				D[2] = D[2] + Dadd[2];
				Inv3(D, lj.m_Di);
				lj.m_vUu = tau - lj.m_vPn;
				// Ia = IA - U Di W (U = [A; D], W = [A, B]): A - A Di A, B - A Di B, D - D Di A, C - D Di B
				vector ADi[3];
				Mul(lj.m_A, lj.m_Di, ADi);
				vector t0[3];
				Mul(ADi, lj.m_A, t0);
				vector t1[3];
				Mul(ADi, lj.m_B, t1);
				vector DDi[3];
				Mul(lj.m_D, lj.m_Di, DDi);
				vector t2[3];
				Mul(DDi, lj.m_B, t2);
				vector t3[3];
				Mul(DDi, lj.m_A, t3);
				for (int r = 0; r < 3; r++)
				{
					Ia0[r] = lj.m_A[r] - t0[r];
					Ia1[r] = lj.m_B[r] - t1[r];
					Ia2[r] = lj.m_C[r] - t2[r];
					Ia3[r] = lj.m_D[r] - t3[r];
				}
				// pa = pA + Ia c + U Di u
				vector diu = MV(lj.m_Di, lj.m_vUu);
				pan = lj.m_vPn + MV(Ia0, lj.m_vCw) + MV(Ia1, lj.m_vCl) + MV(lj.m_A, diu);
				paf = lj.m_vPf + MV(Ia3, lj.m_vCw) + MV(Ia2, lj.m_vCl) + MV(lj.m_D, diu);
			}
			else
			{
				// HINGE: S = [s; 0] -> U = IA S = (A s, D s), W = S^T IA = (A^T s, B^T s), D = s.A.s (+ drives / limits / damping)
				vector s = lj.m_vAxis;
				lj.m_vUw = MV(lj.m_A, s);
				lj.m_vUl = MV(lj.m_D, s);
				lj.m_vWw = MtV(lj.m_A, s);
				lj.m_vWl = MtV(lj.m_B, s);
				float jdh = m_fBaseKd;
				if (lj.m_fJd >= 0)
					jdh = lj.m_fJd;
				float kp1 = lj.m_fKp;
				float kdp = lj.m_fKd;
				if (lj.m_bVecGains)
				{
					kp1 = lj.m_vKpv[0];
					kdp = lj.m_vKdv[0];
				}
				float qd1 = lj.m_vQd[0];
				float tp1 = -kp1 * (lj.m_fAng - lj.m_fAngT + h * qd1) - kdp * qd1;
				if (lj.m_fTmax > 0 && Math.AbsFloat(tp1) > lj.m_fTmax)
				{
					float sc1 = lj.m_fTmax / Math.AbsFloat(tp1);
					tp1 = tp1 * sc1;
					kp1 = kp1 * sc1;
					kdp = kdp * sc1;
				}
				float kd1 = kdp + jdh;
				float tau1 = tp1 - jdh * qd1;
				if (lj.m_iAnat == 2)
				{
					// ANATOMICAL hinge: soft band inside the range, hard stop past it
					float lo1 = lj.m_vLo[0];
					float hi1 = lj.m_vHi[0];
					float b1 = Math.Min(m_fLimBand, 0.25 * (hi1 - lo1));
					for (int hs = 0; hs < 2; hs++)
					{
						float sg1 = 1;
						float x1 = lj.m_fAng - (hi1 - b1);
						if (hs == 1)
						{
							sg1 = -1;
							x1 = (lo1 + b1) - lj.m_fAng;
						}
						if (x1 <= 0)
							continue;
						float T1;
						float k1;
						SoftStop(x1, b1, T1, k1);
						float dl1 = m_fLimKd * Math.Min(x1 / b1, 1);
						float v1 = sg1 * qd1;
						tau1 = tau1 - sg1 * (T1 + k1 * h * v1 + dl1 * v1);
						kd1 = kd1 + dl1;
						kp1 = kp1 + k1;
					}
				}
				else if (lj.m_bLim)
				{
					float ex1 = 0;
					if (lj.m_fAng > lj.m_vHi[0])
						ex1 = lj.m_fAng - lj.m_vHi[0];
					else if (lj.m_fAng < lj.m_vLo[0])
						ex1 = lj.m_fAng - lj.m_vLo[0];
					if (ex1 != 0)
					{
						tau1 = tau1 - m_fLimKp * (ex1 + h * qd1) - m_fLimKd * qd1;
						kd1 = kd1 + m_fLimKd;
						kp1 = kp1 + m_fLimKp;
					}
				}
				float D1 = vector.Dot(s, lj.m_vUw) + h * kd1 + h * h * kp1;
				lj.m_fDi = 1.0 / D1;
				float u1 = tau1 - vector.Dot(s, lj.m_vPn);
				lj.m_vUu = Vector(u1, 0, 0);
				float di = lj.m_fDi;
				for (int r1 = 0; r1 < 3; r1++)
				{
					Ia0[r1] = lj.m_A[r1] - lj.m_vWw * (lj.m_vUw[r1] * di);
					Ia1[r1] = lj.m_B[r1] - lj.m_vWl * (lj.m_vUw[r1] * di);
					Ia2[r1] = lj.m_C[r1] - lj.m_vWl * (lj.m_vUl[r1] * di);
					Ia3[r1] = lj.m_D[r1] - lj.m_vWw * (lj.m_vUl[r1] * di);
				}
				float sc = u1 * di;
				pan = lj.m_vPn + MV(Ia0, lj.m_vCw) + MV(Ia1, lj.m_vCl) + lj.m_vUw * sc;
				paf = lj.m_vPf + MV(Ia3, lj.m_vCw) + MV(Ia2, lj.m_vCl) + lj.m_vUl * sc;
			}
			// into the parent: IA_p += X^T Ia X, pA_p += X^T pa  (X = (E, r))
			ARAG_FsLink pj = m_aL[lj.m_iParent];
			vector tA[3];
			vector rA[3];
			Mul(Ia0, lj.m_E, tA);
			MulTA(lj.m_E, tA, rA);
			vector tB[3];
			vector rB[3];
			Mul(Ia1, lj.m_E, tB);
			MulTA(lj.m_E, tB, rB);
			vector tC[3];
			vector rC[3];
			Mul(Ia2, lj.m_E, tC);
			MulTA(lj.m_E, tC, rC);
			vector tD[3];
			vector rD[3];
			Mul(Ia3, lj.m_E, tD);
			MulTA(lj.m_E, tD, rD);
			// X^T [[rA, rB], [rD, rC]] X, X = [[1, 0], [-rx, 1]]: A + rx D - (B + rx C) rx, B + rx C, D - C rx, C
			vector rx2[3];
			Skew(lj.m_vTree, rx2);
			vector rxC[3];
			Mul(rx2, rC, rxC);
			vector nB[3];
			nB[0] = rB[0] + rxC[0];
			nB[1] = rB[1] + rxC[1];
			nB[2] = rB[2] + rxC[2];
			vector rxD[3];
			Mul(rx2, rD, rxD);
			vector nBrx[3];
			Mul(nB, rx2, nBrx);
			vector Crx[3];
			Mul(rC, rx2, Crx);
			for (int r2 = 0; r2 < 3; r2++)
			{
				pj.m_A[r2] = pj.m_A[r2] + rA[r2] + rxD[r2] - nBrx[r2];
				pj.m_B[r2] = pj.m_B[r2] + nB[r2];
				pj.m_D[r2] = pj.m_D[r2] + rD[r2] - Crx[r2];
				pj.m_C[r2] = pj.m_C[r2] + rC[r2];
			}
			vector fp = MtV(lj.m_E, paf);
			pj.m_vPn = pj.m_vPn + MtV(lj.m_E, pan) + Cr(lj.m_vTree, fp);
			pj.m_vPf = pj.m_vPf + fp;
		}
		// PASS 3: accelerations, root to leaf (gravity as a fake +g base acceleration)
		ARAG_FsLink rt = m_aL[0];
			// a_root = -IA^-1 pA (6x6 by the Schur complement on the mass block; IA = [[A, B], [D, C]], general)
			vector Ci[3];
			Inv3(rt.m_C, Ci);
			vector BCi[3];
			Mul(rt.m_B, Ci, BCi);
			vector BCiD[3];
			Mul(BCi, rt.m_D, BCiD);
			vector Sc[3];
			Sc[0] = rt.m_A[0] - BCiD[0];
			Sc[1] = rt.m_A[1] - BCiD[1];
			Sc[2] = rt.m_A[2] - BCiD[2];
			vector Si[3];
			Inv3(Sc, Si);
			vector pp = rt.m_vPn * -1;
			vector pq = rt.m_vPf * -1;
			vector xw = MV(Si, pp - MV(BCi, pq));
			vector xl = MV(Ci, pq - MV(rt.m_D, xw));
			rt.m_vAw = xw;
			rt.m_vAl = xl;
			gupL = MV(rt.m_E, Vector(0, G, 0));
			rt.m_vQdd = xw;
			rt.m_vQddL = xl - gupL;
		for (int k = 1; k < n; k++)
		{
			ARAG_FsLink lk = m_aL[k];
			ARAG_FsLink pk = m_aL[lk.m_iParent];
			vector apw = MV(lk.m_E, pk.m_vAw) + lk.m_vCw;
			vector apl = MV(lk.m_E, pk.m_vAl - Cr(lk.m_vTree, pk.m_vAw)) + lk.m_vCl;
			if (lk.m_iType == 1)
			{
				vector uta = MV(lk.m_A, apw) + MV(lk.m_B, apl);
				vector qdd = MV(lk.m_Di, lk.m_vUu - uta);
				lk.m_vQdd = qdd;
				lk.m_vAw = apw + qdd;
				lk.m_vAl = apl;
			}
			else
			{
				float qdd1 = (lk.m_vUu[0] - vector.Dot(lk.m_vWw, apw) - vector.Dot(lk.m_vWl, apl)) * lk.m_fDi;
				lk.m_vQdd = Vector(qdd1, 0, 0);
				lk.m_vAw = apw + lk.m_vAxis * qdd1;
				lk.m_vAl = apl;
			}
		}
		m_bGroundFresh = true;
	}

	//! after the accepted solve: friction anchors, logged force, integrate
	protected void Finish()
	{
		float h = m_fH;
		int n = m_aL.Count();
		if (m_bMomentumFix)
			MomentumTarget();
		// contact forces as solved: friction anchors, logged force
		m_vForce = vector.Zero;
		m_iTrG = 0;
		m_iTrGSlip = 0;
		m_fTrGN = 0;
		m_fTrGT = 0;
		m_iTrW = 0;
		m_iTrWSlip = 0;
		m_fTrWN = 0;
		m_fTrWT = 0;
		foreach (ARAG_FsLink lz : m_aL)
			lz.m_fFn = 0;
		foreach (ARAG_FsContact cn : m_aCon)
		{
			ARAG_FsLink lc = m_aL[cn.m_iLink];
			vector al = lc.m_vAl + Cr(lc.m_vAw, cn.m_vRc);
			vector aw = MV(lc.m_R, al);
			vector cnn = cn.m_vN;
			vector F = cn.m_vF0 - aw * cn.m_fMt - cnn * ((cn.m_fMn - cn.m_fMt) * vector.Dot(cnn, aw));
			if (cn.m_bEx)
				F = cn.m_vF0 - cn.m_vT * (cn.m_fMn * vector.Dot(cnn, aw));
			m_vForce = m_vForce + F;
			lc.m_fFn = lc.m_fFn + F[1];
			float fnn = vector.Dot(F, cnn);
			float ftr = (F - cnn * fnn).Length();
			if (cn.m_bWorld)
			{
				m_iTrW++;
				m_fTrWN = m_fTrWN + fnn;
				m_fTrWT = m_fTrWT + ftr;
				if (lc.m_aWSlip[cn.m_iSphere])
					m_iTrWSlip++;
			}
			else
			{
				m_iTrG++;
				m_fTrGN = m_fTrGN + fnn;
				m_fTrGT = m_fTrGT + ftr;
				if (lc.m_aSlip[cn.m_iSphere])
					m_iTrGSlip++;
			}
			if (fnn > 5 && ftr / fnn > m_fTrRatio)
			{
				m_fTrRatio = ftr / fnn;
				string kindTr = "ground";
				if (cn.m_bWorld)
					kindTr = "world";
				string stTr = "stick";
				if (cn.m_bEx)
					stTr = "slip";
				m_sTrWorst = string.Format("%1 %2 #%3 %4 N %5 N %6", lc.m_sName, kindTr, cn.m_iSphere, Math.Round(fnn), Math.Round(ftr), stTr);
			}
			if (cn.m_bWorld)
			{
				if (fnn <= 0)
				{
					lc.m_aWHas[cn.m_iSphere] = false;
					continue;
				}
				lc.m_aWJ[cn.m_iSphere] = lc.m_aWJ[cn.m_iSphere] - F * h;
				lc.m_aWFns[cn.m_iSphere] = fnn;
				vector ftw2 = F - cnn * fnn;
				if (ftw2.Length() > m_fMu * fnn && !lc.m_aWSlip[cn.m_iSphere])
				{
					lc.m_aWSlip[cn.m_iSphere] = true;
					vector pw3 = lc.m_vP + MV(lc.m_R, cn.m_vRc);
					vector s3r = pw3 - lc.m_aWAnc[cn.m_iSphere];
					vector s3 = s3r - cnn * vector.Dot(s3r, cnn);
					float sl3 = s3.Length();
					if (sl3 > 1e-9)
						lc.m_aWAnc[cn.m_iSphere] = pw3 - s3 * (m_fMu * fnn / (WORLD_K * m_fKt * sl3));
				}
				continue;
			}
			if (fnn <= 0)
			{
				lc.m_aHas[cn.m_iSphere] = false;
				continue;
			}
			lc.m_aFns[cn.m_iSphere] = fnn;
			vector ftv = F - cnn * fnn;
			float ftn = ftv.Length();
			if (ftn > m_fMu * fnn && !lc.m_aSlip[cn.m_iSphere])
			{
				// held more than mu x the normal force: slips from the next step
				lc.m_aSlip[cn.m_iSphere] = true;
				vector pw2 = lc.m_vP + MV(lc.m_R, cn.m_vRc);
				vector s2r = pw2 - lc.m_aAnchor[cn.m_iSphere];
				vector s2 = s2r - cnn * vector.Dot(s2r, cnn);
				float sl2 = s2.Length();
				if (sl2 > 1e-9)
					lc.m_aAnchor[cn.m_iSphere] = pw2 - s2 * (m_fMu * fnn / (m_fKt * sl2));
			}
		}
		// INTEGRATE (semi-implicit Euler)
		for (int m = 0; m < n; m++)
		{
			ARAG_FsLink lm = m_aL[m];
			lm.m_vQd = lm.m_vQd + lm.m_vQdd * h;
			if (lm.m_iType == 0)
			{
				lm.m_vQdL = lm.m_vQdL + lm.m_vQddL * h;
				vector Ro[3];
				QRot(lm.m_Q, Ro);
				lm.m_vPos = lm.m_vPos + MV(Ro, lm.m_vQdL) * h;
				QIntegrate(lm.m_Q, lm.m_vQd, h);
			}
			else if (lm.m_iType == 1)
				QIntegrate(lm.m_Q, lm.m_vQd, h);
			else
				lm.m_fAng = lm.m_fAng + lm.m_vQd[0] * h;
		}
		if (m_bMomentumFix)
		{
			ProjectMomentum();
			if (m_bEnergyFix)
				ProjectEnergy();
		}
		ClampSpeeds();
		if (m_Rec)
			RecordRow();
	}

	//! MOMENTUM BUDGET, before the integration (the accepted solve's velocities and accelerations, link coords): the
	//! momenta now and their rates - the sum of m a_com and of the links' angular rates (Newton-Euler: the joint
	//! forces cancel). The self-collision forces stay in: each pair is implicit against a fixed partner, so its
	//! two sides do not cancel exactly, and correcting that as one rigid motion put energy in at landings - the
	//! budget removes only the integrator's drift (symmetric pairs: later). Gravity enters as the fake +g base
	//! acceleration: real accelerations are the solved ones minus g up
	protected void MomentumTarget()
	{
		float h = m_fH;
		vector gup = Vector(0, G, 0);
		float mt = 0;
		vector com = vector.Zero;
		foreach (ARAG_FsLink l0 : m_aL)
		{
			com = com + (l0.m_vP + MV(l0.m_R, l0.m_vCom)) * l0.m_fMass;
			mt += l0.m_fMass;
		}
		if (mt <= 0)
			return;
		com = com / mt;
		vector P = vector.Zero;
		vector L = vector.Zero;
		vector F = vector.Zero;
		vector T = vector.Zero;
		foreach (ARAG_FsLink l : m_aL)
		{
			vector rc = l.m_vCom;
			vector w = l.m_vVw;
			vector vc = l.m_vVl + Cr(w, rc);
			vector acl = l.m_vAl + Cr(l.m_vAw, rc) + Cr(w, vc);
			vector r = l.m_vP + MV(l.m_R, rc) - com;
			vector v = MV(l.m_R, vc) * l.m_fMass;
			vector a = (MV(l.m_R, acl) - gup) * l.m_fMass;
			vector iw = MV(l.m_Ic, w);
			P = P + v;
			F = F + a;
			L = L + Cr(r, v) + MV(l.m_R, iw);
			T = T + Cr(r, a) + MV(l.m_R, MV(l.m_Ic, l.m_vAw) + Cr(w, iw));
		}
		m_vMomP = P + F * h;
		m_vMomL = L + T * h;
		if (!m_bEnergyFix)
			return;
		// ENERGY BUDGET: the work the forces did = h x sum over links of v_mid . f, f = I a + v x* I v (the net force
		// on the link as solved, real accelerations); v_mid at this configuration with the mean of the old and new
		// joint rates - joint constraint forces do no work and drop out, the velocity-product terms are not counted
		int n = m_aL.Count();
		m_aKVw.Resize(n);
		m_aKVl.Resize(n);
		float E0 = 0;
		float Wk = 0;
		for (int i = 0; i < n; i++)
		{
			ARAG_FsLink lk = m_aL[i];
			vector v1w;
			vector v1l;
			if (lk.m_iType == 0)
			{
				v1w = lk.m_vQd + lk.m_vQdd * h;
				v1l = lk.m_vQdL + lk.m_vQddL * h;
			}
			else
			{
				vector vjw;
				if (lk.m_iType == 1)
					vjw = lk.m_vQd + lk.m_vQdd * h;
				else
					vjw = lk.m_vAxis * (lk.m_vQd[0] + lk.m_vQdd[0] * h);
				int par = lk.m_iParent;
				v1w = MV(lk.m_E, m_aKVw[par]) + vjw;
				v1l = MV(lk.m_E, m_aKVl[par] - Cr(lk.m_vTree, m_aKVw[par]));
			}
			m_aKVw[i] = v1w;
			m_aKVl[i] = v1l;
			vector w0 = lk.m_vVw;
			vector vl0 = lk.m_vVl;
			// I v0 and v0 x* I v0 (as pass 1)
			vector ivn = MV(lk.m_I0, w0) + MV(lk.m_I1, vl0);
			vector ivf = MtV(lk.m_I1, w0) + MV(lk.m_I2, vl0);
			vector pn = Cr(w0, ivn) + Cr(vl0, ivf);
			vector pf = Cr(w0, ivf);
			// I a (real: minus the fake +g)
			vector aw = lk.m_vAw;
			vector al = lk.m_vAl - MtV(lk.m_R, gup);
			vector ian = MV(lk.m_I0, aw) + MV(lk.m_I1, al);
			vector iaf = MtV(lk.m_I1, aw) + MV(lk.m_I2, al);
			vector fn = ian + pn;
			vector ff = iaf + pf;
			Wk += 0.5 * (vector.Dot(w0 + v1w, fn) + vector.Dot(vl0 + v1l, ff));
			E0 += 0.5 * (vector.Dot(w0, ivn) + vector.Dot(vl0, ivf));
		}
		m_fEnTarget = E0 + h * Wk;
	}

	//! the NEW state (after the integration), in scratch - the links' frames stay those of the solve, as the rest of
	//! the game expects after a Step: momenta (L about the centre of mass), composite inertia about it, kinetic
	//! energy. Returns the total mass
	protected float MeasureState(out vector P, out vector L, out vector com, out vector Ic[3], out float E)
	{
		int n = m_aL.Count();
		m_aKR0.Resize(n);
		m_aKR1.Resize(n);
		m_aKR2.Resize(n);
		m_aKP.Resize(n);
		m_aKVw.Resize(n);
		m_aKVl.Resize(n);
		float mt = 0;
		com = vector.Zero;
		for (int i = 0; i < n; i++)
		{
			ARAG_FsLink l = m_aL[i];
			vector R[3];
			if (l.m_iType == 0)
			{
				QRot(l.m_Q, R);
				m_aKP[i] = l.m_vPos;
				m_aKVw[i] = l.m_vQd;
				m_aKVl[i] = l.m_vQdL;
			}
			else
			{
				int par = l.m_iParent;
				vector Rp[3];
				Rp[0] = m_aKR0[par];
				Rp[1] = m_aKR1[par];
				Rp[2] = m_aKR2[par];
				vector Rq[3];
				vector vJw;
				if (l.m_iType == 1)
				{
					QRot(l.m_Q, Rq);
					vJw = l.m_vQd;
				}
				else
				{
					AxisRot(l.m_vAxis, l.m_fAng, Rq);
					vJw = l.m_vAxis * l.m_vQd[0];
				}
				vector Rj[3];
				Mul(l.m_Rr, Rq, Rj);
				Mul(Rp, Rj, R);
				m_aKP[i] = m_aKP[par] + MV(Rp, l.m_vTree);
				// v = X v_p + vJ (E = Rj^T)
				m_aKVw[i] = MtV(Rj, m_aKVw[par]) + vJw;
				m_aKVl[i] = MtV(Rj, m_aKVl[par] - Cr(l.m_vTree, m_aKVw[par]));
			}
			m_aKR0[i] = R[0];
			m_aKR1[i] = R[1];
			m_aKR2[i] = R[2];
			com = com + (m_aKP[i] + MV(R, l.m_vCom)) * l.m_fMass;
			mt += l.m_fMass;
		}
		P = vector.Zero;
		L = vector.Zero;
		E = 0;
		Ic[0] = vector.Zero;
		Ic[1] = vector.Zero;
		Ic[2] = vector.Zero;
		if (mt <= 0)
			return 0;
		com = com / mt;
		for (int k = 0; k < n; k++)
		{
			ARAG_FsLink lk = m_aL[k];
			vector Rk[3];
			Rk[0] = m_aKR0[k];
			Rk[1] = m_aKR1[k];
			Rk[2] = m_aKR2[k];
			vector rc = lk.m_vCom;
			vector w = m_aKVw[k];
			vector vl = m_aKVl[k];
			vector r = m_aKP[k] + MV(Rk, rc) - com;
			vector v = MV(Rk, vl + Cr(w, rc)) * lk.m_fMass;
			P = P + v;
			L = L + Cr(r, v) + MV(Rk, MV(lk.m_Ic, w));
			vector ivn = MV(lk.m_I0, w) + MV(lk.m_I1, vl);
			vector ivf = MtV(lk.m_I1, w) + MV(lk.m_I2, vl);
			E += 0.5 * (vector.Dot(w, ivn) + vector.Dot(vl, ivf));
			// composite inertia about the COM: R Ic R^T + m (|r|^2 1 - r r^T)
			vector RI[3];
			Mul(Rk, lk.m_Ic, RI);
			vector Iw[3];
			MulBT(RI, Rk, Iw);
			float rr = vector.Dot(r, r);
			for (int a = 0; a < 3; a++)
			{
				vector e = vector.Zero;
				e[a] = rr;
				Ic[a] = Ic[a] + Iw[a] + (e - r * r[a]) * lk.m_fMass;
			}
		}
		return mt;
	}

	//! after the integration: the new state's momenta against the budget; the difference goes back as one rigid
	//! motion of the whole body - a spin about the centre of mass and a drift - via the root
	protected void ProjectMomentum()
	{
		vector P;
		vector L;
		vector com;
		vector Ic[3];
		float E;
		float mt = MeasureState(P, L, com, Ic, E);
		if (mt <= 0)
			return;
		vector dP = m_vMomP - P;
		vector dL = m_vMomL - L;
		m_fMomFixP = dP.Length();
		m_fMomFixL = dL.Length();
		m_fMomFixMaxP = Math.Max(m_fMomFixMaxP, m_fMomFixP);
		if (!(m_fMomFixP == m_fMomFixP) || !(m_fMomFixL == m_fMomFixL))
			return;		// a broken step: the clamps' business
		vector Ici[3];
		Inv3(Ic, Ici);
		vector dw = MV(Ici, dL);
		vector dv = dP / mt;
		ARAG_FsLink rt = m_aL[0];
		vector R0[3];
		R0[0] = m_aKR0[0];
		R0[1] = m_aKR1[0];
		R0[2] = m_aKR2[0];
		// root spin and origin velocity are in its own coords
		rt.m_vQd = rt.m_vQd + MtV(R0, dw);
		rt.m_vQdL = rt.m_vQdL + MtV(R0, dv + Cr(dw, m_aKP[0] - com));
	}

	//! after the momentum projection: kinetic energy above the work budget was made by the integration - taken out
	//! of the INTERNAL motion. Internal energy (beyond the rigid part P^2 / 2M + L Ic^-1 L / 2) scales with the
	//! square of the joint rates; then the momenta are put back through the root. Never adds energy
	protected void ProjectEnergy()
	{
		m_fEnFix = 0;
		vector P;
		vector L;
		vector com;
		vector Ic[3];
		float E;
		float mt = MeasureState(P, L, com, Ic, E);
		if (mt <= 0 || !(E == E) || E <= m_fEnTarget * 1.001 + 0.01)
			return;
		vector Ici[3];
		Inv3(Ic, Ici);
		float erig = 0.5 * vector.Dot(m_vMomP, m_vMomP) / mt + 0.5 * vector.Dot(m_vMomL, MV(Ici, m_vMomL));
		float eint = E - erig;
		if (eint <= 0.000000001)
			return;
		float sc = Math.Sqrt(Math.Max(m_fEnTarget - erig, 0) / eint);
		m_fEnFix = E - m_fEnTarget;
		m_fEnFixMax = Math.Max(m_fEnFixMax, m_fEnFix);
		for (int i = 1; i < m_aL.Count(); i++)
			m_aL[i].m_vQd = m_aL[i].m_vQd * sc;
		ProjectMomentum();
	}

	//! BACKSTOP: no link spins or moves faster than a body ever could (a bad step can't grow into NaN)
	static const float MAX_JOINT_RATE = 60;	//!< rad/s
	static const float MAX_ROOT_SPEED = 100;	//!< m/s (a long fall reaches 50+, a fast helicopter 80)
	static const float MAX_ROOT_SPIN = 40;	//!< rad/s
	int m_iClamped;
	protected void ClampSpeeds()
	{
		foreach (ARAG_FsLink l : m_aL)
		{
			float w = l.m_vQd.Length();
			if (!(w == w))
			{
				l.m_vQd = vector.Zero;
				m_iClamped++;
			}
			else if (l.m_iType == 0)
			{
				if (w > MAX_ROOT_SPIN)
				{
					l.m_vQd = l.m_vQd * (MAX_ROOT_SPIN / w);
					m_iClamped++;
				}
				float v = l.m_vQdL.Length();
				if (!(v == v))
				{
					l.m_vQdL = vector.Zero;
					m_iClamped++;
				}
				else if (v > MAX_ROOT_SPEED)
				{
					l.m_vQdL = l.m_vQdL * (MAX_ROOT_SPEED / v);
					m_iClamped++;
				}
			}
			else if (w > MAX_JOINT_RATE)
			{
				l.m_vQd = l.m_vQd * (MAX_JOINT_RATE / w);
				m_iClamped++;
			}
		}
	}

	//! a link's centre of mass in his LOCAL frame (valid after a Step)
	vector ComLocal(int i)
	{
		ARAG_FsLink l = m_aL[i];
		return l.m_vP + MV(l.m_R, l.m_vCom);
	}

	vector ComWorld(int i)
	{
		return ComLocal(i) + m_vOrigin;
	}

	float TotalMass()
	{
		float m = 0;
		foreach (ARAG_FsLink l : m_aL)
			m += l.m_fMass;
		return m;
	}

	//! debug drawing: contact spheres (the body shapes), bones, joints
	//! DEBUG: our collision spheres (ground contact + self-collision) coloured by body part, see-through;
	//! white = touching the ground. A panel lists each part's spheres (radius, cm)
	void DrawColliders(bool panel)
	{
		ShapeFlags fl = ShapeFlags.ONCE | ShapeFlags.WIREFRAME | ShapeFlags.NOZBUFFER;
		if (panel)
			DbgUI.Begin("OUR COLLIDERS (solver spheres, radius cm)", 900, 420);
		foreach (ARAG_FsLink l : m_aL)
		{
			int col = PartColor(l.m_sName);
			string radii = "";
			for (int ci = 0; ci < l.m_aCp.Count(); ci++)
			{
				int c = col;
				if (ci < l.m_aHas.Count() && l.m_aHas[ci])
					c = 0xFFFFFFFF;
				Shape.CreateSphere(c, fl, m_vOrigin + l.m_vP + MV(l.m_R, l.m_aCp[ci]), l.m_aCr[ci]);
				radii += " " + Math.Round(l.m_aCr[ci] * 100).ToString();
			}
			if (panel)
				DbgUI.Text(string.Format("%1: %2 spheres:%3", l.m_sName, l.m_aCp.Count(), radii));
		}
		if (panel)
		{
			DbgUI.Text(string.Format("self-collision: %1 link pairs", SelfPairs()));
			DbgUI.End();
		}
	}

	protected static int PartColor(string n)
	{
		if (n == "head" || n == "neck")
			return 0xFFFF4040;
		if (n.Contains("spine") || n == "pelvis" || n == "chest")
			return 0xFFFFD040;
		if (n.Contains("Arm") || n.Contains("hand") || n.Contains("clavicle") || n.Contains("Hand") || n.Contains("Clav"))
			return 0xFF40A0FF;
		return 0xFF40E060;
	}

	void Draw()
	{
		ShapeFlags fl = ShapeFlags.ONCE | ShapeFlags.WIREFRAME | ShapeFlags.NOZBUFFER;
		foreach (ARAG_FsLink l : m_aL)
		{
			for (int ci = 0; ci < l.m_aCp.Count(); ci++)
			{
				int col = 0xff60ff60;
				if (l.m_aHas[ci])
					col = 0xffff6060;
				Shape.CreateSphere(col, fl, m_vOrigin + l.m_vP + MV(l.m_R, l.m_aCp[ci]), l.m_aCr[ci]);
			}
			if (l.m_iParent >= 0)
			{
				vector pts[2];
				pts[0] = m_vOrigin + m_aL[l.m_iParent].m_vP;
				pts[1] = m_vOrigin + l.m_vP;
				Shape.CreateLines(0xffffff00, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, pts, 2);
			}
			Shape.CreateSphere(0xffff8000, fl, m_vOrigin + l.m_vP, 0.012);
		}
		// our contact plane under him
		vector c = m_vOrigin + Vector(0, m_fGround, 0);
		vector sq[5];
		sq[0] = c + Vector(-1, 0, -1);
		sq[1] = c + Vector(1, 0, -1);
		sq[2] = c + Vector(1, 0, 1);
		sq[3] = c + Vector(-1, 0, 1);
		sq[4] = sq[0];
		Shape.CreateLines(0xff8080ff, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, sq, 5);
	}
}
