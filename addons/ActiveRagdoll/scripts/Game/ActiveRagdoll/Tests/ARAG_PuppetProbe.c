//------------------------------------------------------------------------------------------------
//! Direct-body ragdoll probe.
//!
//! Spawns a copy of the engine's own standalone ragdoll prefab (RagdollTestEntity + Ragdoll component,
//! Prefabs/RagdollEditor/RagdollTest.et, using the real character.ragdoll definition) and drives its
//! rigid bodies DIRECTLY through PhysicsRagdoll.GetBoneRigidBody -> Physics.ApplyTorque.
//! No effector spheres: every joint torque is +tau on the child body and -tau on the parent body,
//! so total force is exactly zero and total torque is exactly zero by construction.
//!
//! Sequence (logged with [ActiveRagdoll][puppet]):
//!   find ragdoll + list bodies -> zero velocities -> per-joint +/- torque probe -> PD hold of the spawn
//!   pose -> random kicks -> PD hold again (convergence check) -> repeat
//------------------------------------------------------------------------------------------------
class ARAG_PuppetBody
{
	string m_sName;
	int m_iIndex = -1;	//!< ragdoll body index (Physics pointers may not be kept across frames)
	float m_fMass;
	ref array<vector> m_aMat = {};

	void ARAG_PuppetBody()
	{
		for (int i = 0; i < 4; i++)
			m_aMat.Insert(vector.Zero);
	}
	vector m_vOmega;
	vector m_vVel;
}

class ARAG_PuppetJoint
{
	string m_sName;
	ARAG_PuppetBody m_Parent;
	ARAG_PuppetBody m_Child;
	vector m_vTa;	//!< target child axes expressed in the parent frame
	vector m_vTb;
	vector m_vTc;
	float m_fErrDeg;

	// spawn pose (parent frame) - animation targets are rotations away from it
	vector m_vSa;
	vector m_vSb;
	vector m_vSc;
	vector m_vSX;	//!< child X axis at spawn (flex axis found by the joint test)
	vector m_vSZ;	//!< child Z axis at spawn
	float m_fAx;	//!< current (slewed) target angles, deg
	float m_fAz;
	float m_fGoalX;	//!< goal angles for this animation step, deg
	float m_fGoalZ;
	float m_fErrSum;
	int m_iErrN;
}

class ARAG_PuppetProbe
{
	// body names as in character.ragdoll
	protected ref array<string> BODY_NAMES = {};

	static const float SETTLE = 1.0;
	static const float JTEST_SLOT = 2.0;
	static const float JTEST_PUSH = 0.5;
	static const float JTEST_TAU_PER_KG = 1.5;	//!< probe torque = this * child mass (N m)
	static const float HOLD_TIME = 4.0;
	static const float KICK_TIME = 2.0;
	static const float PD_WN = 14.0;			//!< rad/s
	static const float PD_ZETA = 0.9;
	static const float PD_INERTIA_PER_KG = 0.04;	//!< rough I/m for a limb segment (m^2)
	static const float PD_TAU_PER_KG = 60.0;	//!< torque cap = this * child mass (the def's joint springs resist)
	static const bool RUN_JOINT_TEST = false;	//!< joint-by-joint torque test (done) - go straight to animations
	static const float ANIM_RAMP = 120.0;		//!< deg/s target slew

	protected IEntity m_Puppet;
	protected int m_iNumBones;
	protected ref array<ref ARAG_PuppetBody> m_aBodies = {};
	protected ref array<ref ARAG_PuppetJoint> m_aJoints = {};
	protected ref array<int> m_aExtra = {};	//!< bodies beyond the first 11 (second copy), not driven
	protected bool m_bEnabledByUs;
	protected float m_fMaxSpeedSeen;
	protected float m_fTime;
	protected float m_fWaitTime;
	protected bool m_bReady;
	protected bool m_bFailed;
	protected float m_fLogTimer;

	protected int m_iPhase;			//!< 0 settle, 1 joint test, 2 hold, 3 kick, 4 hold
	protected float m_fPhaseTime;
	protected int m_iLoop;

	// joint test state
	protected int m_iTestIdx = -1;
	protected int m_iTestAxis;
	protected float m_fTestA0;
	protected float m_fTestA1;
	protected vector m_vTestMom0;
	protected bool m_bTestMid;
	protected bool m_bTestDone;
	protected float m_fTorqueCarry;

	// kick state
	protected ref array<vector> m_aKick = {};
	protected float m_fKickTimer;
	protected float m_fErrSum;
	protected int m_iErrN;
	protected float m_fErrMax;

	//------------------------------------------------------------------------------------------------
	void ARAG_PuppetProbe(IEntity puppet)
	{
		m_Puppet = puppet;
		BODY_NAMES.Insert("Hips");
		BODY_NAMES.Insert("Spine3");
		BODY_NAMES.Insert("Head");
		BODY_NAMES.Insert("LeftArm");
		BODY_NAMES.Insert("LeftForeArm");
		BODY_NAMES.Insert("RightArm");
		BODY_NAMES.Insert("RightForeArm");
		BODY_NAMES.Insert("LeftLeg");
		BODY_NAMES.Insert("LeftKnee");
		BODY_NAMES.Insert("RightLeg");
		BODY_NAMES.Insert("RightKnee");
	}

	//------------------------------------------------------------------------------------------------
	protected static vector Cross(vector a, vector b)
	{
		return Vector(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
	}

	protected static vector ToFrame(vector v, vector a0, vector a1, vector a2)
	{
		return Vector(vector.Dot(v, a0), vector.Dot(v, a1), vector.Dot(v, a2));
	}

	protected static vector FromFrame(vector v, vector a0, vector a1, vector a2)
	{
		return a0 * v[0] + a1 * v[1] + a2 * v[2];
	}

	//------------------------------------------------------------------------------------------------
	bool IsFailed()
	{
		return m_bFailed;
	}

	void Update(float dt)
	{
		if (m_bFailed || !m_Puppet)
			return;

		if (!m_bReady)
		{
			m_fWaitTime += dt;
			if (!TryResolve())
			{
				if (m_fWaitTime > 3.0)
				{
					m_bFailed = true;
					DumpFailure();
				}
				return;
			}
			m_bReady = true;
			SetPhase(0);
		}

		PhysicsRagdoll live = PhysicsRagdoll.GetRagdoll(m_Puppet);
		if (!live || live.GetNumBones() != m_iNumBones)
		{
			int now = -1;
			if (live)
				now = live.GetNumBones();
			Log(string.Format("RAGDOLL CHANGED under us: bones %1 -> %2 (t=%3) -> probe stopped", m_iNumBones, now, m_fTime), LogLevel.ERROR);
			m_bFailed = true;
			return;
		}

		Sample();
		if (!CheckSane())
			return;
		m_fTime += dt;
		m_fPhaseTime += dt;

		// ApplyTorque is cleared by the engine after each step (measured: nothing carries to the next frame)
		foreach (ARAG_PuppetBody b : m_aBodies)
		{
			Physics tb = BodyAt(b.m_iIndex);
			if (tb)
				m_fTorqueCarry = Math.Max(m_fTorqueCarry, tb.GetTotalTorque().Length());
		}

		switch (m_iPhase)
		{
			case 0:
			{
				ZeroVelocities();
				if (m_fPhaseTime >= SETTLE)
				{
					CaptureTargets();
					Log(string.Format("settled. momentum=%1 kg m/s", Momentum()));
					CaptureSpawn();
					if (RUN_JOINT_TEST)
						SetPhase(1);
					else
						SetPhase(5);
				}
				break;
			}
			case 1:
			{
				UpdateJointTest(dt);
				break;
			}
			case 2:
			case 4:
			{
				ApplyPD(1.0);
				TrackError();
				if (m_fPhaseTime >= HOLD_TIME)
				{
					ReportError();
					if (m_iPhase == 2)
						SetPhase(3);
					else
					{
						m_iLoop++;
						SetPhase(2);
					}
				}
				break;
			}
			case 5:
			{
				UpdateAnim(dt);
				break;
			}
			case 3:
			{
				UpdateKick(dt);
				if (m_fPhaseTime >= KICK_TIME)
					SetPhase(4);
				break;
			}
		}

		m_fLogTimer -= dt;
		if (m_fLogTimer <= 0)
		{
			m_fLogTimer = 0.5;
			Log(string.Format("t=%1 phase=%2 p(driven)=%3 p(extra copy)=%4 maxSpeed=%5  skeleton follows bodies? %6  joint err: %7",
				m_fTime, m_iPhase, Momentum(), ExtraMomentum(), m_fMaxSpeedSeen, FollowString(), ErrString()));
			m_fMaxSpeedSeen = 0;
			m_fTorqueCarry = 0;
		}
	}

	//------------------------------------------------------------------------------------------------
	protected void SetPhase(int p)
	{
		m_iPhase = p;
		m_fPhaseTime = 0;
		m_fErrSum = 0;
		m_iErrN = 0;
		m_fErrMax = 0;
		m_iTestIdx = -1;
		string names = "settle (zero velocities)";
		if (p == 1)
			names = "JOINT TORQUE TEST (+tau child / -tau parent, one joint and axis at a time)";
		else if (p == 2)
			names = "PD HOLD spawn pose";
		else if (p == 3)
			names = "RANDOM KICKS (PD off, random joint torques)";
		else if (p == 4)
			names = "PD HOLD after kicks (should converge back)";
		else if (p == 5)
			names = "ANIMATION LOOP (PD toward posed targets)";
		Log(string.Format("PHASE %1 (loop %2): %3", p, m_iLoop, names));
	}

	//------------------------------------------------------------------------------------------------
	protected bool TryResolve()
	{
		PhysicsRagdoll rd = PhysicsRagdoll.GetRagdoll(m_Puppet);
		if (!rd)
			return false;

		int n = rd.GetNumBones();
		if (!m_bEnabledByUs)
		{
			// with EnabledOnStart 0 we enable it ourselves: tells us whether the double copy comes from that
			m_bEnabledByUs = true;
			if (n <= 0)
			{
				bool en = rd.Enable();
				Log(string.Format("PhysicsRagdoll found disabled: Enable() returned %1, bones now %2", en, rd.GetNumBones()));
			}
			else
				Log(string.Format("PhysicsRagdoll found already enabled with %1 bones", n));
			n = rd.GetNumBones();
		}
		if (n <= 0)
			return false;

		Animation anim = m_Puppet.GetAnimation();
		Log(string.Format("FOUND PhysicsRagdoll on puppet: %1 bones, animation=%2, entity physics=%3", n, anim != null, m_Puppet.GetPhysics() != null));

		// character.ragdoll order (verified in-game: index i sits at bone BODY_NAMES[i]).
		// RagdollTestEntity builds a 2nd overlapping copy -> 22 bodies; only the first 11 are driven.
		if (n != BODY_NAMES.Count())
			Log(string.Format("  expected %1 bodies, got %2 - driving the first %1 only (extra copy will collide with ours!)", BODY_NAMES.Count(), n), LogLevel.ERROR);
		m_aBodies.Clear();
		for (int bi = 0; bi < BODY_NAMES.Count() && bi < n; bi++)
		{
			ARAG_PuppetBody pb = new ARAG_PuppetBody();
			pb.m_sName = BODY_NAMES[bi];
			Physics body = rd.GetBoneRigidBody(bi);
			if (body)
			{
				pb.m_iIndex = bi;
				pb.m_fMass = body.GetMass();
				body.SetActive(ActiveState.ALWAYS_ACTIVE);	// never sleeps
			}
			m_aBodies.Insert(pb);
		}

		// 2) list by ragdoll index, matched to the nearest named bone (cross-check / fallback)
		float total = 0;
		for (int i = 0; i < n; i++)
		{
			Physics b = rd.GetBoneRigidBody(i);
			if (!b)
			{
				Log(string.Format("  ragdoll body %1: null", i));
				continue;
			}
			vector mat[4];
			b.GetWorldTransform(mat);
			total += b.GetMass();
			string nearest = "?";
			float best = 1e9;
			if (anim)
			{
				foreach (string nm : BODY_NAMES)
				{
					vector bm[4];
					if (!anim.GetBoneMatrix(anim.GetBoneIndex(nm), bm))
						continue;
					float d = vector.Distance(m_Puppet.CoordToParent(bm[3]), mat[3]);
					if (d < best)
					{
						best = d;
						nearest = nm;
					}
				}
			}
			string drivenAs = "-";
			if (i < m_aBodies.Count())
				drivenAs = m_aBodies[i].m_sName;
			Log(string.Format("  ragdoll body %1: mass=%2 dynamic=%3 pos=%4 | driven as %5 | nearest bone=%6 (%7 m)",
				i, b.GetMass(), b.IsDynamic(), mat[3], drivenAs, nearest, best));
		}
		Log(string.Format("  total mass %1 kg", total));

		m_aExtra.Clear();
		for (int x = BODY_NAMES.Count(); x < n; x++)
		{
			m_aExtra.Insert(x);
		}

		for (int z = m_aBodies.Count() - 1; z >= 0; z--)
		{
			if (m_aBodies[z].m_iIndex < 0)
				m_aBodies.Remove(z);
		}

		// joint tree from character.ragdoll
		AddJoint("spine", "Hips", "Spine3");
		AddJoint("neck", "Spine3", "Head");
		AddJoint("shoulderL", "Spine3", "LeftArm");
		AddJoint("elbowL", "LeftArm", "LeftForeArm");
		AddJoint("shoulderR", "Spine3", "RightArm");
		AddJoint("elbowR", "RightArm", "RightForeArm");
		AddJoint("hipL", "Hips", "LeftLeg");
		AddJoint("kneeL", "LeftLeg", "LeftKnee");
		AddJoint("hipR", "Hips", "RightLeg");
		AddJoint("kneeR", "RightLeg", "RightKnee");
		m_iNumBones = n;
		Log(string.Format("  %1 bodies, %2 joints", m_aBodies.Count(), m_aJoints.Count()));
		return m_aJoints.Count() > 0;
	}

	protected ARAG_PuppetBody FindBody(string name)
	{
		foreach (ARAG_PuppetBody b : m_aBodies)
		{
			if (b.m_sName == name)
				return b;
		}
		return null;
	}

	protected void AddJoint(string name, string parent, string child)
	{
		ARAG_PuppetBody p = FindBody(parent);
		ARAG_PuppetBody c = FindBody(child);
		if (!p || !c)
		{
			Log("  joint " + name + " missing a body", LogLevel.ERROR);
			return;
		}
		ARAG_PuppetJoint j = new ARAG_PuppetJoint();
		j.m_sName = name;
		j.m_Parent = p;
		j.m_Child = c;
		m_aJoints.Insert(j);
	}

	protected void DumpFailure()
	{
		Log(string.Format("FAILED: PhysicsRagdoll.GetRagdoll(puppet)=%1 entity physics=%2 animation=%3", PhysicsRagdoll.GetRagdoll(m_Puppet) != null, m_Puppet.GetPhysics() != null, m_Puppet.GetAnimation() != null), LogLevel.ERROR);
	}

	//------------------------------------------------------------------------------------------------
	protected void Sample()
	{
		foreach (ARAG_PuppetBody b : m_aBodies)
		{
			vector mat[4];
			Physics body = BodyAt(b.m_iIndex);
			if (!body)
				continue;
			body.GetWorldTransform(mat);
			for (int i = 0; i < 4; i++)
				b.m_aMat[i] = mat[i];
			b.m_vOmega = body.GetAngularVelocity();
			b.m_vVel = body.GetVelocity();
		}
	}

	//! Stop driving (and say so) the moment any body runs away or goes NaN - the crashes are in AnimUpdate
	protected bool CheckSane()
	{
		foreach (ARAG_PuppetBody b : m_aBodies)
		{
			float v = b.m_vVel.Length();
			float w = b.m_vOmega.Length();
			m_fMaxSpeedSeen = Math.Max(m_fMaxSpeedSeen, v);
			// NaN fails every comparison
			bool ok = (v < 30) && (w < 200) && (b.m_aMat[3][1] > -1000) && (b.m_aMat[3][1] < 10000);
			if (!ok)
			{
				Log(string.Format("RUNAWAY body %1: vel=%2 omega=%3 pos=%4 (t=%5 phase=%6) -> probe stopped", b.m_sName, b.m_vVel, b.m_vOmega, b.m_aMat[3], m_fTime, m_iPhase), LogLevel.ERROR);
				m_bFailed = true;
				return false;
			}
		}
		return true;
	}

	//! Fresh pointer every call - the engine may rebuild bodies, so never cache Physics/PhysicsRagdoll
	protected Physics BodyAt(int idx)
	{
		PhysicsRagdoll rd = PhysicsRagdoll.GetRagdoll(m_Puppet);
		if (!rd || idx < 0 || idx >= rd.GetNumBones())
			return null;
		return rd.GetBoneRigidBody(idx);
	}

	protected vector ExtraMomentum()
	{
		vector p = vector.Zero;
		foreach (int xi : m_aExtra)
		{
			Physics xb = BodyAt(xi);
			if (xb)
				p = p + xb.GetVelocity() * xb.GetMass();
		}
		return p;
	}

	protected vector Momentum()
	{
		vector p = vector.Zero;
		foreach (ARAG_PuppetBody b : m_aBodies)
			p = p + b.m_vVel * b.m_fMass;
		return p;
	}

	protected void ZeroVelocities()
	{
		foreach (ARAG_PuppetBody b : m_aBodies)
		{
			Physics body = BodyAt(b.m_iIndex);
			if (!body)
				continue;
			body.SetVelocity(vector.Zero);
			body.SetAngularVelocity(vector.Zero);
		}
	}

	//------------------------------------------------------------------------------------------------
	//! Internal joint torque: equal and opposite on the two bodies
	protected void ApplyJointTorque(ARAG_PuppetJoint j, vector tau)
	{
		Physics c = BodyAt(j.m_Child.m_iIndex);
		Physics p = BodyAt(j.m_Parent.m_iIndex);
		if (!c || !p)
			return;	// apply both or neither, so nothing is ever one-sided
		c.ApplyTorque(tau);
		p.ApplyTorque(-tau);
	}

	//! Rotation (world axis-angle vector) that takes the child's current orientation to the target
	protected vector RotError(ARAG_PuppetJoint j)
	{
		ARAG_PuppetBody p = j.m_Parent;
		ARAG_PuppetBody c = j.m_Child;
		vector ta = FromFrame(j.m_vTa, p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
		vector tb = FromFrame(j.m_vTb, p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
		vector tc = FromFrame(j.m_vTc, p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
		return (Cross(c.m_aMat[0], ta) + Cross(c.m_aMat[1], tb) + Cross(c.m_aMat[2], tc)) * 0.5;
	}

	protected void CaptureSpawn()
	{
		foreach (ARAG_PuppetJoint j : m_aJoints)
		{
			ARAG_PuppetBody p = j.m_Parent;
			ARAG_PuppetBody c = j.m_Child;
			j.m_vSa = ToFrame(c.m_aMat[0], p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
			j.m_vSb = ToFrame(c.m_aMat[1], p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
			j.m_vSc = ToFrame(c.m_aMat[2], p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
			j.m_vSX = j.m_vSa;
			j.m_vSZ = j.m_vSc;
		}
	}

	//! Rodrigues: rotate v about unit axis k by deg
	protected static vector RotAbout(vector v, vector k, float deg)
	{
		float r = deg * Math.DEG2RAD;
		float c = Math.Cos(r);
		float s = Math.Sin(r);
		return v * c + Cross(k, v) * s + k * (vector.Dot(k, v) * (1 - c));
	}

	//! Target = spawn pose rotated about the child's spawn X by ax, then about the (rotated) Z by az
	protected void SetJointTarget(ARAG_PuppetJoint j, float ax, float az)
	{
		vector a = RotAbout(j.m_vSa, j.m_vSX, ax);
		vector b = RotAbout(j.m_vSb, j.m_vSX, ax);
		vector c = RotAbout(j.m_vSc, j.m_vSX, ax);
		vector z = RotAbout(j.m_vSZ, j.m_vSX, ax);
		j.m_vTa = RotAbout(a, z, az);
		j.m_vTb = RotAbout(b, z, az);
		j.m_vTc = RotAbout(c, z, az);
	}

	protected void CaptureTargets()
	{
		foreach (ARAG_PuppetJoint j : m_aJoints)
		{
			ARAG_PuppetBody p = j.m_Parent;
			ARAG_PuppetBody c = j.m_Child;
			j.m_vTa = ToFrame(c.m_aMat[0], p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
			j.m_vTb = ToFrame(c.m_aMat[1], p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
			j.m_vTc = ToFrame(c.m_aMat[2], p.m_aMat[0], p.m_aMat[1], p.m_aMat[2]);
		}
	}

	//! Signed angle of the child about a world axis relative to the parent (for the torque test)
	protected float RelAngle(ARAG_PuppetJoint j, vector axis)
	{
		vector e = RotError(j);	// target -> current, negated
		return -vector.Dot(e, axis);
	}

	//------------------------------------------------------------------------------------------------
	protected void ApplyPD(float gain)
	{
		foreach (ARAG_PuppetJoint j : m_aJoints)
		{
			vector e = RotError(j);
			float s = e.Length();
			if (s > 1)
				s = 1;
			j.m_fErrDeg = Math.Asin(s) * Math.RAD2DEG;

			vector relOmega = j.m_Child.m_vOmega - j.m_Parent.m_vOmega;
			float m = j.m_Child.m_fMass;
			float inertia = m * PD_INERTIA_PER_KG;
			vector tau = (e * (PD_WN * PD_WN) - relOmega * (2 * PD_ZETA * PD_WN)) * (inertia * gain);
			float cap = PD_TAU_PER_KG * m;
			float tl = tau.Length();
			if (tl > cap)
				tau = tau * (cap / tl);
			ApplyJointTorque(j, tau);
		}
	}

	protected void TrackError()
	{
		foreach (ARAG_PuppetJoint j : m_aJoints)
		{
			m_fErrSum += j.m_fErrDeg;
			m_iErrN++;
			m_fErrMax = Math.Max(m_fErrMax, j.m_fErrDeg);
		}
	}

	protected void ReportError()
	{
		float mean = 0;
		if (m_iErrN > 0)
			mean = m_fErrSum / m_iErrN;
		Log(string.Format("PD HOLD RESULT (phase %1): mean joint error %2 deg, max %3 deg, final: %4  momentum=%5",
			m_iPhase, mean, m_fErrMax, ErrString(), Momentum()), LogLevel.WARNING);
	}

	//! Is the VISIBLE skeleton following our bodies? distance body -> its bone, for hips / forearm / shin.
	//! Small and steady while the body moves = the mesh is driven by these bodies.
	protected string FollowString()
	{
		Animation anim = m_Puppet.GetAnimation();
		if (!anim)
			return "no animation";
		string s = "";
		foreach (ARAG_PuppetBody b : m_aBodies)
		{
			if (b.m_sName != "Hips" && b.m_sName != "LeftForeArm" && b.m_sName != "RightKnee")
				continue;
			vector bm[4];
			if (!anim.GetBoneMatrix(anim.GetBoneIndex(b.m_sName), bm))
				continue;
			s += string.Format("%1=%2m ", b.m_sName, Math.Round(vector.Distance(m_Puppet.CoordToParent(bm[3]), b.m_aMat[3]) * 1000) / 1000);
		}
		return s;
	}

	//------------------------------------------------------------------------------------------------
	// Animation loop: each step sets goal angles (deg about the child's spawn X / Z) per joint; targets
	// slew toward them at ANIM_RAMP and the PD tracks the targets. Joint order:
	// 0 spine, 1 neck, 2 shoulderL, 3 elbowL, 4 shoulderR, 5 elbowR, 6 hipL, 7 kneeL, 8 hipR, 9 kneeR
	//------------------------------------------------------------------------------------------------
	protected int m_iAnimStep = -1;
	protected float m_fAnimStepT;
	protected float m_fFlailTimer;

	static const int ANIM_STEPS = 9;

	protected string AnimName(int k)
	{
		switch (k)
		{
			case 0: return "REST (spawn pose)";
			case 1: return "CURL A: every joint +45 about X, knees bent (fetal if +X is forward)";
			case 2: return "REST";
			case 3: return "CURL B: every joint -45 about X, knees bent (fetal if -X is forward)";
			case 4: return "REST";
			case 5: return "ARM WAVE (shoulders about Z, elbows about X, sine)";
			case 6: return "LEG KICK (hips/knees alternating, sine)";
			case 7: return "FLAIL (random targets every 0.4 s)";
			case 8: return "REST";
		}
		return "?";
	}

	protected float AnimDuration(int k)
	{
		if (k == 0 || k == 2 || k == 4 || k == 8)
			return 2.5;
		return 4.0;
	}

	protected void SetGoal(int ji, float gx, float gz)
	{
		if (ji < m_aJoints.Count())
		{
			m_aJoints[ji].m_fGoalX = gx;
			m_aJoints[ji].m_fGoalZ = gz;
		}
	}

	protected void UpdateAnim(float dt)
	{
		if (m_iAnimStep < 0 || m_fAnimStepT >= AnimDuration(m_iAnimStep))
		{
			if (m_iAnimStep >= 0)
				ReportAnimStep();
			m_iAnimStep = (m_iAnimStep + 1) % ANIM_STEPS;
			m_fAnimStepT = 0;
			m_fFlailTimer = 0;
			foreach (ARAG_PuppetJoint jr : m_aJoints)
			{
				jr.m_fErrSum = 0;
				jr.m_iErrN = 0;
			}
			Log(string.Format("ANIM %1: %2 (%3 s)", m_iAnimStep, AnimName(m_iAnimStep), AnimDuration(m_iAnimStep)));
		}
		m_fAnimStepT += dt;
		float t = m_fAnimStepT;
		int k = m_iAnimStep;

		if (k == 7)
		{
			// flail keeps its random goals between re-rolls
			m_fFlailTimer -= dt;
			if (m_fFlailTimer <= 0)
			{
				m_fFlailTimer = 0.4;
				foreach (ARAG_PuppetJoint jf : m_aJoints)
				{
					jf.m_fGoalX = Math.RandomFloat(-50, 50);
					jf.m_fGoalZ = Math.RandomFloat(-35, 35);
				}
				SetGoal(7, Math.RandomFloat(-60, 0), 0);
				SetGoal(9, Math.RandomFloat(-60, 0), 0);
			}
		}
		else
		{
			for (int i = 0; i < m_aJoints.Count(); i++)
				SetGoal(i, 0, 0);
			if (k == 1 || k == 3)
			{
				float sg = 1;
				if (k == 3)
					sg = -1;
				for (int c = 0; c < m_aJoints.Count(); c++)
					SetGoal(c, 45 * sg, 0);
				SetGoal(7, -55, 0);		// knees only bend one way (joint test: -X)
				SetGoal(9, -55, 0);
			}
			else if (k == 5)
			{
				float w = Math.Sin(t * 0.8 * Math.PI2);
				SetGoal(2, 0, 50 * w);
				SetGoal(4, 0, -50 * w);
				SetGoal(3, 40 * w, 0);
				SetGoal(5, 40 * w, 0);
			}
			else if (k == 6)
			{
				float l = Math.Sin(t * 0.7 * Math.PI2);
				SetGoal(6, 35 * l, 0);
				SetGoal(8, -35 * l, 0);
				SetGoal(7, -30 - 25 * l, 0);
				SetGoal(9, -30 + 25 * l, 0);
			}
		}

		// slew targets, PD toward them
		float maxStep = ANIM_RAMP * dt;
		if (k == 7)
			maxStep = maxStep * 3;	// flail = snappy
		foreach (ARAG_PuppetJoint j : m_aJoints)
		{
			j.m_fAx = j.m_fAx + Math.Clamp(j.m_fGoalX - j.m_fAx, -maxStep, maxStep);
			j.m_fAz = j.m_fAz + Math.Clamp(j.m_fGoalZ - j.m_fAz, -maxStep, maxStep);
			SetJointTarget(j, j.m_fAx, j.m_fAz);
		}
		ApplyPD(1.0);
		if (t > 1.0)
		{
			foreach (ARAG_PuppetJoint je : m_aJoints)
			{
				je.m_fErrSum += je.m_fErrDeg;
				je.m_iErrN++;
			}
		}
	}

	protected void ReportAnimStep()
	{
		string s = "";
		foreach (ARAG_PuppetJoint j : m_aJoints)
		{
			float e = 0;
			if (j.m_iErrN > 0)
				e = j.m_fErrSum / j.m_iErrN;
			s += string.Format("%1=%2 ", j.m_sName, Math.Round(e));
		}
		Log(string.Format("ANIM %1 RESULT (%2): mean tracking error deg (after 1 s): %3 | momentum %4", m_iAnimStep, AnimName(m_iAnimStep), s, Momentum()), LogLevel.WARNING);
	}

	protected string ErrString()
	{
		string s = "";
		foreach (ARAG_PuppetJoint j : m_aJoints)
			s += string.Format("%1=%2 ", j.m_sName, Math.Round(j.m_fErrDeg));
		return s;
	}

	//------------------------------------------------------------------------------------------------
	protected void UpdateJointTest(float dt)
	{
		int nTests = m_aJoints.Count() * 2;
		float slotF = Math.Floor(m_fPhaseTime / JTEST_SLOT);
		int k = slotF;
		float phase = m_fPhaseTime - slotF * JTEST_SLOT;
		if (k >= nTests)
		{
			SetPhase(2);
			return;
		}

		ARAG_PuppetJoint j = m_aJoints[k / 2];
		int axisIdx = 0;			// child body X
		if (k % 2 == 1)
			axisIdx = 2;			// child body Z
		vector axis = j.m_Child.m_aMat[axisIdx];

		if (k != m_iTestIdx)
		{
			m_iTestIdx = k;
			m_bTestMid = false;
			m_bTestDone = false;
			CaptureTargets();
			m_fTestA0 = 0;
			m_vTestMom0 = Momentum();
		}

		float tau = JTEST_TAU_PER_KG * j.m_Child.m_fMass;
		if (phase < JTEST_PUSH)
			ApplyJointTorque(j, axis * tau);
		else if (phase < 2 * JTEST_PUSH)
		{
			if (!m_bTestMid)
			{
				m_bTestMid = true;
				m_fTestA1 = RelAngle(j, axis);
			}
			ApplyJointTorque(j, axis * -tau);
		}
		else
		{
			if (!m_bTestDone)
			{
				m_bTestDone = true;
				float a2 = RelAngle(j, axis);
				string ax = "X";
				if (axisIdx == 2)
					ax = "Z";
				Log(string.Format("[jtest] %1 about child %2: tau=%3 N m -> +tau moved %4 deg, -tau moved %5 deg  | momentum change %6 (should be ~0)",
					j.m_sName, ax, tau, (m_fTestA1 - m_fTestA0) * Math.RAD2DEG, (a2 - m_fTestA1) * Math.RAD2DEG, Momentum() - m_vTestMom0), LogLevel.WARNING);
			}
			// hold everything still between tests
			ApplyPD(1.0);
		}
	}

	//------------------------------------------------------------------------------------------------
	protected void UpdateKick(float dt)
	{
		m_fKickTimer -= dt;
		if (m_fKickTimer <= 0 || m_aKick.Count() != m_aJoints.Count())
		{
			m_fKickTimer = 0.3;
			m_aKick.Clear();
			foreach (ARAG_PuppetJoint j : m_aJoints)
			{
				vector r = Vector(Math.RandomFloat(-1, 1), Math.RandomFloat(-1, 1), Math.RandomFloat(-1, 1));
				m_aKick.Insert(r * (PD_TAU_PER_KG * 0.5 * j.m_Child.m_fMass));
			}
		}
		for (int i = 0; i < m_aJoints.Count(); i++)
			ApplyJointTorque(m_aJoints[i], m_aKick[i]);
	}

	//------------------------------------------------------------------------------------------------
	protected void Log(string s, LogLevel lvl = LogLevel.WARNING)
	{
		Print("[ActiveRagdoll][puppet] " + s, lvl);
	}
}
