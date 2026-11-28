//------------------------------------------------------------------------------------------------
//! FEATHERSTONE POSES - the old Bullet/muscle poses (Behaviors/ARAG_Poses.c) rebuilt for our solver.
//! A pose gives each joint a MODE and an activation level:
//!   ACTIVE: drive to its target   STIFF: hold the angle it had when the pose began
//!   RELAXED: flop (over a net too: it takes that joint's strength away)
//!   FREE: NOT CONTROLLED - alone it flops, but blended over a net the net keeps that joint at full strength
//! REACHES put a hand / foot ON a body part (left hand -> neck): a two-bone IK solved every step on the live
//! body sets the upper arm / thigh and elbow / knee targets. ACTIVE joints get anatomical angles in degrees:
//!   flex + = bend forward / curl (knee, elbow: bend), abd + = away from the body, twist (unused so far).
//! They are turned into our joint targets (relative to the reference stance) with the signs measured from
//! the clips and the joint limits: hips / arms forward = -x, out = side x z (left -, right +); spine, chest,
//! neck, head forward = +x; knee bend = +, elbow bend = -. Ankles and wrists stay neutral (their signs
//! are not pinned down yet).
//! Keys match our link names by prefix ("thigh" = both, "thighL" = left only); later entries win.
//------------------------------------------------------------------------------------------------
class ARAG_FsPoseJoint
{
	string m_sKey;
	int m_iMode;
	float m_fFlex;
	float m_fAbd;
	float m_fTwist;
	float m_fLevel = -1;
}

//! a REACH: the effector (handL / handR / footL / footR - its centre of mass) onto a point on a body part, the
//! offset in that part's own frame (m; at rest x side, y up, z forward - tune it in FATE DESIGN)
class ARAG_FsPoseReach
{
	string m_sEff = "handL";
	string m_sTo = "neck";
	vector m_vOff;
	float m_fLevel = 1.0;
	// solver state (each pose instance has its own)
	float m_Q[4];
	bool m_bInit;
}

class ARAG_FsPose
{
	static const int RELAXED = 0;
	static const int STIFF = 1;
	static const int ACTIVE = 2;
	static const int FREE = 3;
	static const ref array<string> MODES = {"relaxed", "stiff", "active", "free"};

	string m_sName = "POSE";
	int m_iDefMode = RELAXED;
	float m_fDefLevel = 1.0;
	float m_fTransition = 0.4;		//!< s to blend in from wherever the body is
	protected ref array<ref ARAG_FsPoseJoint> m_aJ = {};
	ref array<ref ARAG_FsPoseReach> m_aReach = {};
	// the reach IK's answer this step, per link index
	protected ref array<vector> m_aIkGoal = {};
	protected ref array<float> m_aIkLevel = {};
	protected ref array<bool> m_aIkOn = {};

	array<ref ARAG_FsPoseJoint> Joints()
	{
		return m_aJ;
	}

	//! the entry for exactly this key (the designer edits these), or null
	ARAG_FsPoseJoint Exact(string key)
	{
		foreach (ARAG_FsPoseJoint d : m_aJ)
		{
			if (d.m_sKey == key)
				return d;
		}
		return null;
	}

	void Reach(string eff, string to, vector off, float level = 1)
	{
		ARAG_FsPoseReach r = new ARAG_FsPoseReach();
		r.m_sEff = eff;
		r.m_sTo = to;
		r.m_vOff = off;
		r.m_fLevel = level;
		m_aReach.Insert(r);
	}

	//! a fresh copy (its own IK state). Only plain poses - KICK / LEGPUMP are code
	ARAG_FsPose ClonePose()
	{
		ARAG_FsPose c = new ARAG_FsPose();
		c.m_sName = m_sName;
		c.m_iDefMode = m_iDefMode;
		c.m_fDefLevel = m_fDefLevel;
		c.m_fTransition = m_fTransition;
		foreach (ARAG_FsPoseJoint d : m_aJ)
		{
			ARAG_FsPoseJoint e = new ARAG_FsPoseJoint();
			e.m_sKey = d.m_sKey;
			e.m_iMode = d.m_iMode;
			e.m_fFlex = d.m_fFlex;
			e.m_fAbd = d.m_fAbd;
			e.m_fTwist = d.m_fTwist;
			e.m_fLevel = d.m_fLevel;
			c.m_aJ.Insert(e);
		}
		foreach (ARAG_FsPoseReach r : m_aReach)
			c.Reach(r.m_sEff, r.m_sTo, r.m_vOff, r.m_fLevel);
		return c;
	}

	bool IsCode()
	{
		return false;
	}

	//! which parts it controls (for the designer / logs)
	string Controls()
	{
		string s = "default " + MODES[m_iDefMode];
		foreach (ARAG_FsPoseJoint d : m_aJ)
			s += " | " + d.m_sKey + " " + MODES[d.m_iMode];
		foreach (ARAG_FsPoseReach r : m_aReach)
			s += string.Format(" | REACH %1 -> %2", r.m_sEff, r.m_sTo);
		return s;
	}

	// -- REACH IK ----------------------------------------------------------------------------------
	//! the IK answer for link i this step (after Solve)
	bool IkGoal(int i, out vector goal, out float level)
	{
		if (i >= m_aIkOn.Count() || !m_aIkOn[i])
			return false;
		goal = m_aIkGoal[i];
		level = m_aIkLevel[i];
		return true;
	}

	//! every reach on the live body (link frames from the last step)
	void Solve(ARAG_FsRagdoll fs)
	{
		if (m_aReach.IsEmpty())
			return;
		int n = fs.m_aL.Count();
		if (m_aIkOn.Count() != n)
		{
			m_aIkOn.Clear();
			m_aIkGoal.Clear();
			m_aIkLevel.Clear();
			for (int i = 0; i < n; i++)
			{
				m_aIkOn.Insert(false);
				m_aIkGoal.Insert(vector.Zero);
				m_aIkLevel.Insert(0);
			}
		}
		for (int j = 0; j < n; j++)
			m_aIkOn[j] = false;
		foreach (ARAG_FsPoseReach r : m_aReach)
			SolveReach(fs, r);
	}

	//! the effector point (forearm / shin coords) at elbow / knee angle th, in the upper arm's / thigh's coords
	protected static vector Bent(ARAG_FsLink lf, vector pe, float th)
	{
		vector A[3];
		ARAG_FsRagdoll.AxisRot(lf.m_vAxis, th, A);
		return lf.m_vTree + ARAG_FsRagdoll.MV(lf.m_Rr, ARAG_FsRagdoll.MV(A, pe));
	}

	//! the shortest rotation taking a onto b (quaternion w x y z)
	protected static void FromTo(vector a, vector b, out float q[4])
	{
		a.Normalize();
		b.Normalize();
		float d = vector.Dot(a, b);
		vector c = ARAG_FsRagdoll.Cr(a, b);
		if (d < -0.9999)
		{
			c = ARAG_FsRagdoll.Cr(a, Vector(1, 0, 0));
			if (c.LengthSq() < 1e-6)
				c = ARAG_FsRagdoll.Cr(a, Vector(0, 1, 0));
			c.Normalize();
			q[0] = 0;
			q[1] = c[0];
			q[2] = c[1];
			q[3] = c[2];
			return;
		}
		float w = 1 + d;
		float len = Math.Sqrt(w * w + c.LengthSq());
		q[0] = w / len;
		q[1] = c[0] / len;
		q[2] = c[1] / len;
		q[3] = c[2] / len;
	}

	protected static void QExp(vector rv, out float q[4])
	{
		float th = rv.Length();
		if (th < 1e-9)
		{
			q[0] = 1;
			q[1] = 0;
			q[2] = 0;
			q[3] = 0;
			return;
		}
		vector ax = rv / th;
		float sh = Math.Sin(th * 0.5);
		q[0] = Math.Cos(th * 0.5);
		q[1] = sh * ax[0];
		q[2] = sh * ax[1];
		q[3] = sh * ax[2];
	}

	//! two-bone IK: elbow / knee angle from the shoulder-target distance (searched over its range), then the
	//! shortest turn of the upper arm / thigh that points the bent limb at the target (kept from step to step,
	//! so the twist stays put). Joint limits clamp it; the hand / foot itself is left to the pose's own entry
	protected void SolveReach(ARAG_FsRagdoll fs, ARAG_FsPoseReach r)
	{
		int e = fs.Find(r.m_sEff);
		int t = fs.Find(r.m_sTo);
		if (e < 0 || t < 0)
			return;
		ARAG_FsLink le = fs.m_aL[e];
		int fi = le.m_iParent;
		if (fi < 0)
			return;
		ARAG_FsLink lf = fs.m_aL[fi];
		int ui = lf.m_iParent;
		if (ui < 0)
			return;
		ARAG_FsLink lu = fs.m_aL[ui];
		if (lf.m_iType != 2 || lu.m_iType != 1 || lu.m_iParent < 0)
			return;
		ARAG_FsLink lp = fs.m_aL[lu.m_iParent];
		ARAG_FsLink lt = fs.m_aL[t];
		vector target = lt.m_vP + ARAG_FsRagdoll.MV(lt.m_R, r.m_vOff);
		vector S = lu.m_vP;
		vector pe = le.m_vTree + ARAG_FsRagdoll.MV(le.m_Rr, le.m_vCom);
		float D = vector.Distance(target, S);
		// elbow / knee: the angle whose reach matches the distance
		float lo = -2.8;
		float hi = 2.8;
		if (lf.m_bLim)
		{
			lo = lf.m_vLo[0];
			hi = lf.m_vHi[0];
		}
		float best = lo;
		float bestE = 1e9;
		for (int k = 0; k <= 24; k++)
		{
			float th = lo + (hi - lo) * k / 24.0;
			float err = Math.AbsFloat(Bent(lf, pe, th).Length() - D);
			if (err < bestE)
			{
				bestE = err;
				best = th;
			}
		}
		float span = (hi - lo) / 24.0;
		for (int it = 0; it < 6; it++)
		{
			span = span * 0.5;
			for (int sg = -1; sg <= 1; sg += 2)
			{
				float th2 = Math.Clamp(best + sg * span, lo, hi);
				float err2 = Math.AbsFloat(Bent(lf, pe, th2).Length() - D);
				if (err2 < bestE)
				{
					bestE = err2;
					best = th2;
				}
			}
		}
		vector wl = Bent(lf, pe, best);
		// shoulder / hip: turn the bent limb onto the target, in the joint's own frame (parent x rest)
		vector M[3];
		ARAG_FsRagdoll.Mul(lp.m_R, lu.m_Rr, M);
		vector want = ARAG_FsRagdoll.MtV(M, target - S);
		if (!r.m_bInit)
		{
			for (int c = 0; c < 4; c++)
				r.m_Q[c] = lu.m_Q[c];
			r.m_bInit = true;
		}
		vector Rq[3];
		ARAG_FsRagdoll.QRot(r.m_Q, Rq);
		vector cur = ARAG_FsRagdoll.MV(Rq, wl);
		float qa[4];
		FromTo(cur, want, qa);
		float qn[4];
		ARAG_FsRagdoll.QMul(qa, r.m_Q, qn);
		vector rv = ARAG_FsRagdoll.QLog(qn);
		if (lu.m_bLim)
		{
			rv = Vector(Math.Clamp(rv[0], lu.m_vLo[0], lu.m_vHi[0]), Math.Clamp(rv[1], lu.m_vLo[1], lu.m_vHi[1]), Math.Clamp(rv[2], lu.m_vLo[2], lu.m_vHi[2]));
		}
		QExp(rv, r.m_Q);
		m_aIkOn[ui] = true;
		m_aIkGoal[ui] = rv;
		m_aIkLevel[ui] = r.m_fLevel;
		m_aIkOn[fi] = true;
		m_aIkGoal[fi] = Vector(best, 0, 0);
		m_aIkLevel[fi] = r.m_fLevel;
	}

	void J(string key, float flex, float abd = 0, float twist = 0, float level = -1)
	{
		ARAG_FsPoseJoint d = new ARAG_FsPoseJoint();
		d.m_sKey = key;
		d.m_iMode = ACTIVE;
		d.m_fFlex = flex;
		d.m_fAbd = abd;
		d.m_fTwist = twist;
		d.m_fLevel = level;
		m_aJ.Insert(d);
	}

	void Mode(string key, int mode, float level = -1)
	{
		ARAG_FsPoseJoint d = new ARAG_FsPoseJoint();
		d.m_sKey = key;
		d.m_iMode = mode;
		d.m_fLevel = level;
		m_aJ.Insert(d);
	}

	ARAG_FsPoseJoint Find(string link)
	{
		ARAG_FsPoseJoint found;
		foreach (ARAG_FsPoseJoint d : m_aJ)
		{
			if (link.StartsWith(d.m_sKey))
				found = d;
		}
		return found;
	}

	//! per joint at time t (s since the pose began): mode, level, anatomical target (deg)
	void Target(string link, int side, float t, out int mode, out float level, out float flex, out float abd, out float twist)
	{
		ARAG_FsPoseJoint d = Find(link);
		mode = m_iDefMode;
		level = m_fDefLevel;
		flex = 0;
		abd = 0;
		twist = 0;
		if (!d)
			return;
		mode = d.m_iMode;
		if (d.m_fLevel >= 0)
			level = d.m_fLevel;
		flex = d.m_fFlex;
		abd = d.m_fAbd;
		twist = d.m_fTwist;
	}

	//! anatomical (deg) -> our joint target: a rotation vector (balls) or an angle in [0] (hinges), rad
	static vector ToJoint(string n, int side, float flex, float abd, float twist)
	{
		float f = flex * Math.DEG2RAD;
		float a = abd * Math.DEG2RAD;
		float tw = twist * Math.DEG2RAD;
		if (n.StartsWith("thigh") || n.StartsWith("upperArm"))
			return Vector(-f, tw, side * a);
		if (n.StartsWith("spine") || n.StartsWith("chest") || n.StartsWith("neck") || n.StartsWith("head"))
			return Vector(f, tw, a);
		if (n.StartsWith("shin"))
			return Vector(f, 0, 0);
		if (n.StartsWith("foreArm"))
			return Vector(-f, 0, 0);
		return vector.Zero;		// clavicles, hands, feet: neutral
	}

	// -- the poses ---------------------------------------------------------------------------------
	//! STANDING: natural upright stance - knees soft, hips a touch flexed, feet apart, arms hanging relaxed
	static ARAG_FsPose Standing()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "STANDING";
		p.m_iDefMode = ACTIVE;
		p.m_fTransition = 0.3;
		p.J("spine", 0, 0, 0, 0.9);
		p.J("chest", 0, 0, 0, 0.9);
		p.J("neck", 0, 0, 0, 0.6);
		p.J("head", 0, 0, 0, 0.6);
		p.J("clavicle", 0, 0, 0, 0.3);
		p.J("upperArm", 0, 8, 0, 0.3);
		p.J("foreArm", 15, 0, 0, 0.3);
		p.J("hand", 0, 0, 0, 0.3);
		p.J("thigh", 5, 8, 0, 1.0);
		p.J("shin", 10, 0, 0, 1.0);
		p.J("foot", 0, 0, 0, 1.0);
		return p;
	}

	//! ATTENTION: every joint to neutral - straight body, arms at the sides
	static ARAG_FsPose Attention()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "ATTENTION";
		p.m_iDefMode = ACTIVE;
		return p;
	}

	//! FETAL: curled up - spine and neck forward, arms up (hands toward the face), hips and knees in
	static ARAG_FsPose Fetal()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "FETAL";
		p.m_iDefMode = ACTIVE;
		p.m_fDefLevel = 0.6;
		p.J("spine", 15);
		p.J("chest", 10);
		p.J("neck", 25);
		p.J("head", 15);
		p.J("upperArm", 70, 10);
		p.J("foreArm", 120);
		p.J("thigh", 110);
		p.J("shin", 130);
		return p;
	}

	//! HANDS TO FACE: arms up, elbows bent, hands in front of the face; nothing else controlled
	static ARAG_FsPose HandsToFace()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "HANDS TO FACE";
		p.m_iDefMode = FREE;
		p.J("upperArm", 60, 15);
		p.J("foreArm", 140);
		p.J("hand", 0);
		return p;
	}

	//! PROTECTIVE CURL: head and belly protected - trunk curled, chin tucked, elbows in, hips and knees up
	static ARAG_FsPose ProtectiveCurl()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "PROTECTIVE CURL";
		p.m_iDefMode = ACTIVE;
		p.J("spine", 20, 0, 0, 0.8);
		p.J("chest", 15, 0, 0, 0.8);
		p.J("neck", 30, 0, 0, 0.7);
		p.J("head", 15, 0, 0, 0.7);
		p.Mode("clavicle", RELAXED);
		p.J("upperArm", 60, 5, 0, 0.8);
		p.J("foreArm", 115, 0, 0, 0.8);
		p.J("thigh", 90, 0, 0, 0.7);
		p.J("shin", 100, 0, 0, 0.7);
		return p;
	}

	//! BRACE: every joint STIFF - holds whatever pose the body had when the brace began
	static ARAG_FsPose Brace()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "BRACE";
		p.m_iDefMode = STIFF;
		p.m_fDefLevel = 0.6;
		return p;
	}

	//! RELAXED: no muscles at all (the pure ragdoll)
	static ARAG_FsPose Relaxed()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "RELAXED";
		p.m_iDefMode = RELAXED;
		p.m_fDefLevel = 0;
		return p;
	}

	//! NECK GRAB L: the left hand onto the neck (a reach); nothing else controlled
	static ARAG_FsPose NeckGrabL()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "NECK GRAB L";
		p.m_iDefMode = FREE;
		p.m_fTransition = 0.3;
		p.Reach("handL", "neck", Vector(0, 0, 0.06));
		p.J("handL", 0, 0, 0, 0.5);
		return p;
	}

	//! SIDE GRAB L / R: that hand onto the side of the upper chest (a reach); nothing else controlled
	static ARAG_FsPose SideGrab(int side)
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_iDefMode = FREE;
		p.m_fTransition = 0.25;
		if (side < 0)
		{
			p.m_sName = "SIDE GRAB L";
			p.Reach("handL", "chest", Vector(-0.13, 0, 0.06));
			p.J("handL", 0, 0, 0, 0.5);
		}
		else
		{
			p.m_sName = "SIDE GRAB R";
			p.Reach("handR", "chest", Vector(0.13, 0, 0.06));
			p.J("handR", 0, 0, 0, 0.5);
		}
		return p;
	}

	//! FACE COVER: both hands onto the front of the head (reaches) - HANDS TO FACE without guessing arm signs
	static ARAG_FsPose FaceCover()
	{
		ARAG_FsPose p = new ARAG_FsPose();
		p.m_sName = "FACE COVER";
		p.m_iDefMode = FREE;
		p.Reach("handL", "head", Vector(-0.05, 0.02, 0.14));
		p.Reach("handR", "head", Vector(0.05, 0.02, 0.14));
		p.J("hand", 0, 0, 0, 0.5);
		return p;
	}

	//! every pose by name: the designed library (ARAG_PoseLib) first, then these
	static const ref array<string> BUILT_IN = {"STANDING", "ATTENTION", "FETAL", "HANDS TO FACE", "PROTECTIVE CURL", "BRACE", "RELAXED", "KICK", "LEGPUMP", "NECK GRAB L", "SIDE GRAB L", "SIDE GRAB R", "FACE COVER"};

	static void Names(array<string> names)
	{
		names.Clear();
		ARAG_PoseLib.Get().Names(names);
		foreach (string b : BUILT_IN)
		{
			if (names.Find(b) < 0)
				names.Insert(b);
		}
	}

	//! a pose or a pose ANIM by name (sequences: ARAG_PoseLib.MakeDriver)
	static ARAG_FsPose ByName(string n)
	{
		n.ToUpper();
		ARAG_PoseAnimDef an = ARAG_PoseLib.Get().FindAnim(n);
		if (an)
			return an.Make();
		return PoseByName(n);
	}

	//! a still pose only (anim keyframes use these - no anims inside anims)
	static ARAG_FsPose PoseByName(string n)
	{
		n.ToUpper();
		ARAG_FsPose lib = ARAG_PoseLib.Get().Find(n);
		if (lib)
			return lib.ClonePose();
		return BuiltIn(n);
	}

	static ARAG_FsPose BuiltIn(string n)
	{
		n.ToUpper();
		if (n == "NECK GRAB L")
			return NeckGrabL();
		if (n == "SIDE GRAB L")
			return SideGrab(-1);
		if (n == "SIDE GRAB R")
			return SideGrab(1);
		if (n == "FACE COVER")
			return FaceCover();
		if (n == "STANDING")
			return Standing();
		if (n == "ATTENTION")
			return Attention();
		if (n == "FETAL")
			return Fetal();
		if (n == "HANDS TO FACE" || n == "HANDS")
			return HandsToFace();
		if (n == "PROTECTIVE CURL" || n == "CURL")
			return ProtectiveCurl();
		if (n == "BRACE")
			return Brace();
		if (n == "KICK")
			return new ARAG_FsPoseKick();
		if (n == "LEGPUMP" || n == "LEG PUMP")
			return new ARAG_FsPoseLegPump();
		return Relaxed();
	}
}

//! KICK: legs "running" while lying down - each hip swings around a centre, the knee leads it by a quarter
//! cycle, left and right half a cycle apart. Torso stiff, arms relaxed
class ARAG_FsPoseKick : ARAG_FsPose
{
	static const float FREQ = 1.6;
	static const float HIP_CENTRE = 10;
	static const float HIP_AMP = 40;
	static const float KNEE_CENTRE = 60;
	static const float KNEE_AMP = 50;

	void ARAG_FsPoseKick()
	{
		m_sName = "KICK";
		m_fTransition = 0.3;
	}

	override bool IsCode()
	{
		return true;
	}

	//! both legs together (LEGPUMP) or half a cycle apart (KICK)
	protected bool InSync()
	{
		return false;
	}

	override void Target(string link, int side, float t, out int mode, out float level, out float flex, out float abd, out float twist)
	{
		flex = 0;
		abd = 0;
		twist = 0;
		level = 1;
		mode = RELAXED;
		float ph = t * FREQ * Math.PI2;
		if (side > 0 && !InSync())
			ph += Math.PI;
		if (link.StartsWith("thigh"))
		{
			mode = ACTIVE;
			flex = HIP_CENTRE + HIP_AMP * Math.Sin(ph);
		}
		else if (link.StartsWith("shin"))
		{
			mode = ACTIVE;
			flex = KNEE_CENTRE + KNEE_AMP * Math.Sin(ph + Math.PI * 0.5);
		}
		else if (link.StartsWith("foot"))
			mode = ACTIVE;
		else if (link.StartsWith("spine") || link.StartsWith("chest") || link.StartsWith("neck") || link.StartsWith("head"))
		{
			mode = STIFF;
			level = 0.7;
		}
	}
}

//! LEGPUMP: like KICK but both legs in sync - hips and knees pumping together
class ARAG_FsPoseLegPump : ARAG_FsPoseKick
{
	void ARAG_FsPoseLegPump()
	{
		m_sName = "LEGPUMP";
	}

	override protected bool InSync()
	{
		return true;
	}
}

//------------------------------------------------------------------------------------------------
//! POSE ANIM: keyframe poses, each eased into the next over its time (looping, or once and held). Per joint:
//! both keys ACTIVE = their angles blended; one ACTIVE = it fades in / out; neither = the nearer key's mode.
//! Reaches blend the same way.
//------------------------------------------------------------------------------------------------
class ARAG_FsPoseAnim : ARAG_FsPose
{
	ref array<ref ARAG_FsPose> m_aKey = {};
	ref array<float> m_aKeyDur = {};	//!< s from this key to the next
	bool m_bLoop = true;
	protected float m_fLastT;
	protected int m_iA;
	protected int m_iB;
	protected float m_fA;

	override bool IsCode()
	{
		return true;
	}

	//! the keys around t and how far between them (eased)
	protected void At(float t, out int i, out int j, out float a)
	{
		int n = m_aKey.Count();
		i = 0;
		j = 0;
		a = 0;
		if (n < 2)
			return;
		int segs = n;
		if (!m_bLoop)
			segs = n - 1;
		float per = 0;
		for (int k = 0; k < segs; k++)
			per += Math.Max(m_aKeyDur[k], 0.01);
		if (m_bLoop)
			t = t - Math.Floor(t / per) * per;
		else if (t >= per)
		{
			i = n - 1;
			j = n - 1;
			return;
		}
		for (int q = 0; q < segs; q++)
		{
			float d = Math.Max(m_aKeyDur[q], 0.01);
			if (t < d || q == segs - 1)
			{
				i = q;
				j = (q + 1) % n;
				a = Math.Clamp(t / d, 0, 1);
				a = a * a * (3 - 2 * a);
				return;
			}
			t -= d;
		}
	}

	override void Target(string link, int side, float t, out int mode, out float level, out float flex, out float abd, out float twist)
	{
		m_fLastT = t;
		mode = FREE;
		level = 0;
		flex = 0;
		abd = 0;
		twist = 0;
		if (m_aKey.IsEmpty())
			return;
		int i;
		int j;
		float a;
		At(t, i, j, a);
		int mi;
		int mj;
		float li;
		float lj;
		float fi;
		float fj;
		float ai;
		float aj;
		float ti;
		float tj;
		m_aKey[i].Target(link, side, t, mi, li, fi, ai, ti);
		m_aKey[j].Target(link, side, t, mj, lj, fj, aj, tj);
		bool acti = mi == ACTIVE;
		bool actj = mj == ACTIVE;
		if (acti && actj)
		{
			mode = ACTIVE;
			level = li + (lj - li) * a;
			flex = fi + (fj - fi) * a;
			abd = ai + (aj - ai) * a;
			twist = ti + (tj - ti) * a;
		}
		else if (acti)
		{
			mode = ACTIVE;
			level = li * (1 - a);
			flex = fi;
			abd = ai;
			twist = ti;
		}
		else if (actj)
		{
			mode = ACTIVE;
			level = lj * a;
			flex = fj;
			abd = aj;
			twist = tj;
		}
		else if (a < 0.5)
		{
			mode = mi;
			level = li;
		}
		else
		{
			mode = mj;
			level = lj;
		}
	}

	override void Solve(ARAG_FsRagdoll fs)
	{
		if (m_aKey.IsEmpty())
			return;
		At(m_fLastT, m_iA, m_iB, m_fA);
		m_aKey[m_iA].Solve(fs);
		if (m_iB != m_iA)
			m_aKey[m_iB].Solve(fs);
	}

	override bool IkGoal(int i, out vector goal, out float level)
	{
		if (m_aKey.IsEmpty())
			return false;
		vector gi;
		vector gj;
		float li;
		float lj;
		bool hi = m_aKey[m_iA].IkGoal(i, gi, li);
		bool hj = m_aKey[m_iB].IkGoal(i, gj, lj);
		if (hi && hj)
		{
			goal = gi + (gj - gi) * m_fA;
			level = li + (lj - li) * m_fA;
			return true;
		}
		if (hi)
		{
			goal = gi;
			level = li * (1 - m_fA);
			return true;
		}
		if (hj)
		{
			goal = gj;
			level = lj * m_fA;
			return true;
		}
		return false;
	}
}

//------------------------------------------------------------------------------------------------
//! Drives our solver's joints with a pose, or a SEQUENCE of poses (each blends in from wherever the body
//! is). Called before every physics step, in place of the net.
//------------------------------------------------------------------------------------------------
class ARAG_FsPoseDriver
{
	float m_fStrength = 1.0;
	bool m_bLoop = true;
	protected ref array<ref ARAG_FsPose> m_aPoses = {};
	protected ref array<float> m_aDur = {};
	protected int m_iStep = -1;
	protected float m_fT;			//!< s in the current step
	protected ref array<vector> m_aFrom = {};	//!< per link: its joint value when the step began
	protected bool m_bReady;

	void Add(ARAG_FsPose pose, float duration = 1e9)
	{
		m_aPoses.Insert(pose);
		m_aDur.Insert(duration);
	}

	//! the show: every pose in turn, as the old Bullet show (ARAG_SeqShow)
	static ARAG_FsPoseDriver Show()
	{
		ARAG_FsPoseDriver d = new ARAG_FsPoseDriver();
		d.Add(ARAG_FsPose.Standing(), 3);
		d.Add(ARAG_FsPose.Attention(), 3);
		d.Add(ARAG_FsPose.Fetal(), 4);
		d.Add(ARAG_FsPose.Relaxed(), 2);
		d.Add(new ARAG_FsPoseKick(), 5);
		d.Add(ARAG_FsPose.HandsToFace(), 4);
		d.Add(ARAG_FsPose.Brace(), 3);
		d.Add(ARAG_FsPose.Relaxed(), 2);
		d.Add(ARAG_FsPose.ProtectiveCurl(), 4);
		return d;
	}

	//! RAGSHOW_RAND: a random start pose, then one more (different), held. 'down' = only the poses that make
	//! sense going down (no STANDING / ATTENTION) - the killed / wounded responses use it
	static ARAG_FsPoseDriver ShowRand(bool down = false)
	{
		array<string> pool = {"FETAL", "HANDS TO FACE", "PROTECTIVE CURL", "BRACE", "KICK", "LEGPUMP", "FACE COVER"};
		if (!down)
		{
			pool.Insert("STANDING");
			pool.Insert("ATTENTION");
		}
		int a = Math.RandomInt(0, pool.Count());
		int b = Math.RandomInt(0, pool.Count() - 1);
		if (b >= a)
			b++;
		ARAG_FsPoseDriver d = new ARAG_FsPoseDriver();
		d.m_bLoop = false;
		d.Add(ARAG_FsPose.ByName(pool[a]), Math.RandomFloat(0.8, 2.0));
		d.Add(ARAG_FsPose.ByName(pool[b]));
		return d;
	}

	string Sequence()
	{
		string s = "";
		foreach (ARAG_FsPose p : m_aPoses)
		{
			if (s.Length() > 0)
				s += " -> ";
			s += p.m_sName;
		}
		return s;
	}

	string Name()
	{
		if (m_iStep < 0 || m_iStep >= m_aPoses.Count())
			return "-";
		return m_aPoses[m_iStep].m_sName;
	}

	//! OVERLAY on the net: after the net has set its targets, pull every ACTIVE joint of the current pose a
	//! share w (0..1) of the way to the pose's target. The net's gains stay (a weak blend, he keeps balancing)
	protected float m_fBlendT;
	void Blend(ARAG_FsRagdoll fs, float w, float dt)
	{
		if (m_aPoses.IsEmpty() || w <= 0)
			return;
		if (m_iStep < 0)
			m_iStep = 0;
		m_fBlendT += dt;
		ARAG_FsPose p = m_aPoses[m_iStep];
		w = Math.Clamp(w, 0, 1);
		p.Solve(fs);
		foreach (int li, ARAG_FsLink l : fs.m_aL)
		{
			if (l.m_iType == 0)
				continue;
			int mode;
			float level;
			float fx;
			float ab;
			float tw;
			p.Target(l.m_sName, Side(l.m_sName), m_fBlendT, mode, level, fx, ab, tw);
			vector goal;
			vector ik;
			float ikLevel;
			if (p.IkGoal(li, ik, ikLevel))
			{
				mode = ARAG_FsPose.ACTIVE;
				goal = ik;
				level = ikLevel;
			}
			else if (mode == ARAG_FsPose.ACTIVE)
				goal = ARAG_FsPose.ToJoint(l.m_sName, Side(l.m_sName), fx, ab, tw);
			// FREE / STIFF: the net's joint as it is. RELAXED: the net's strength there goes by w
			if (mode == ARAG_FsPose.RELAXED)
			{
				l.m_vKpv = l.m_vKpv * (1 - w);
				l.m_vKdv = l.m_vKdv * (1 - w);
				continue;
			}
			if (mode != ARAG_FsPose.ACTIVE)
				continue;
			float wj = w * Math.Clamp(level, 0, 1);
			if (l.m_iType == 2)
			{
				l.m_fAngT = l.m_fAngT + (goal[0] - l.m_fAngT) * wj;
				continue;
			}
			vector rv = ARAG_FsRagdoll.QLog(l.m_Qt);
			rv = rv + (goal - rv) * wj;
			float th = rv.Length();
			if (th < 1e-9)
			{
				l.m_Qt[0] = 1;
				l.m_Qt[1] = 0;
				l.m_Qt[2] = 0;
				l.m_Qt[3] = 0;
				continue;
			}
			vector ax = rv / th;
			float sh = Math.Sin(th * 0.5);
			l.m_Qt[0] = Math.Cos(th * 0.5);
			l.m_Qt[1] = sh * ax[0];
			l.m_Qt[2] = sh * ax[1];
			l.m_Qt[3] = sh * ax[2];
		}
	}

	protected void Begin(ARAG_FsRagdoll fs, int step)
	{
		m_iStep = step;
		m_fT = 0;
		m_aFrom.Clear();
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			if (l.m_iType == 1)
				m_aFrom.Insert(ARAG_FsRagdoll.QLog(l.m_Q));
			else if (l.m_iType == 2)
				m_aFrom.Insert(Vector(l.m_fAng, 0, 0));
			else
				m_aFrom.Insert(vector.Zero);
		}
	}

	protected static int Side(string n)
	{
		if (n.EndsWith("L"))
			return -1;
		if (n.EndsWith("R"))
			return 1;
		return 0;
	}

	//! before every physics step
	void Act(ARAG_FsRagdoll fs)
	{
		if (m_aPoses.IsEmpty())
			return;
		if (!m_bReady)
		{
			m_bReady = true;
			Begin(fs, 0);
		}
		m_fT += fs.m_fH;
		if (m_fT > m_aDur[m_iStep])
		{
			int next = m_iStep + 1;
			if (next >= m_aPoses.Count())
			{
				if (!m_bLoop)
					next = m_iStep;
				else
					next = 0;
			}
			Begin(fs, next);
			ARAG_Log.V(string.Format("[ActiveRagdoll][pose] -> %1", Name()), LogLevel.NORMAL);
		}
		ARAG_FsPose p = m_aPoses[m_iStep];
		p.Solve(fs);
		float a = Math.Clamp(m_fT / Math.Max(p.m_fTransition, 1e-3), 0, 1);
		a = a * a * (3 - 2 * a);
		for (int i = 0; i < fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = fs.m_aL[i];
			if (l.m_iType == 0)
				continue;
			int mode;
			float level;
			float fx;
			float ab;
			float tw;
			p.Target(l.m_sName, Side(l.m_sName), m_fT, mode, level, fx, ab, tw);
			if (mode == ARAG_FsPose.FREE)
				mode = ARAG_FsPose.RELAXED;	// nothing else drives him: not controlled = flops
			vector from = m_aFrom[i];
			vector goal = from;		// STIFF: where it was
			vector ik;
			float ikLevel;
			if (p.IkGoal(i, ik, ikLevel))
			{
				mode = ARAG_FsPose.ACTIVE;
				goal = ik;
				level = ikLevel;
			}
			else if (mode == ARAG_FsPose.ACTIVE)
				goal = ARAG_FsPose.ToJoint(l.m_sName, Side(l.m_sName), fx, ab, tw);
			vector tgt = from + (goal - from) * a;
			float k = ARAG_FsAmpPolicy.Kmax(l.m_sName) * Math.Clamp(level, 0, 1) * m_fStrength;
			if (mode == ARAG_FsPose.RELAXED)
				k = 0;
			l.m_bVecGains = true;
			l.m_fTmax = ARAG_FsAmpPolicy.Tmax(l.m_sName);
			l.m_vKpv = Vector(k, k, k);
			float kd = 0.08 * k + 2;
			if (mode == ARAG_FsPose.RELAXED)
				kd = 0;
			l.m_vKdv = Vector(kd, kd, kd);
			if (l.m_iType == 1)
			{
				float th = tgt.Length();
				if (th < 1e-9)
				{
					l.m_Qt[0] = 1;
					l.m_Qt[1] = 0;
					l.m_Qt[2] = 0;
					l.m_Qt[3] = 0;
				}
				else
				{
					vector ax = tgt / th;
					float sh = Math.Sin(th * 0.5);
					l.m_Qt[0] = Math.Cos(th * 0.5);
					l.m_Qt[1] = sh * ax[0];
					l.m_Qt[2] = sh * ax[1];
					l.m_Qt[3] = sh * ax[2];
				}
			}
			else
				l.m_fAngT = tgt[0];
		}
	}
}

//------------------------------------------------------------------------------------------------
//! POSE LIBRARY: poses designed in FATE DESIGN (Poses tab), saved to $profile:ARAG_Poses.txt (the addon
//! ships ARAG_Data/ARAG_Poses.txt). A designed pose with a built-in's name replaces it. One line each:
//!   pose|name=..|def=free|level=1|trans=0.4
//!   pj|pose=..|key=upperArmL|mode=active|flex=..|abd=..|twist=..|level=..   (key: a link name or prefix)
//!   reach|pose=..|eff=handL|to=neck|off=x y z|level=1
//------------------------------------------------------------------------------------------------
class ARAG_PoseLib
{
	static const string FILE = "$profile:ARAG_Poses.txt";
	static const ref array<string> PARTS = {"spineLow", "spineHigh", "chest", "neck", "head", "clavicleL", "clavicleR", "upperArmL", "upperArmR", "foreArmL", "foreArmR", "handL", "handR", "thighL", "thighR", "shinL", "shinR", "footL", "footR"};
	static const ref array<string> EFFECTORS = {"handL", "handR", "footL", "footR"};
	static const ref array<string> TARGETS = {"head", "neck", "chest", "spineHigh", "spineLow", "pelvis", "upperArmL", "upperArmR", "foreArmL", "foreArmR", "thighL", "thighR", "shinL", "shinR"};

	ref array<ref ARAG_FsPose> m_aPoses = {};
	ref array<ref ARAG_PoseAnimDef> m_aAnims = {};
	ref array<ref ARAG_PoseSeqDef> m_aSeqs = {};
	string m_sSource = "(none)";
	protected static ref ARAG_PoseLib s_Lib;

	static ARAG_PoseLib Get()
	{
		if (!s_Lib)
		{
			s_Lib = new ARAG_PoseLib();
			s_Lib.BuiltIns();
			s_Lib.Load(ARAG_RagdollSettings.Resolve(FILE));
		}
		return s_Lib;
	}

	//! examples shipped in code (a designed one of the same name replaces it; only designed ones are saved)
	protected void BuiltIns()
	{
		ARAG_PoseAnimDef w = AddAnim("WRITHE", true, true);
		w.Key("PROTECTIVE CURL", 0.9);
		w.Key("FETAL", 0.9);
		ARAG_PoseAnimDef c = AddAnim("CLUTCH NECK", true, true);
		c.Key("NECK GRAB L", 0.6);
		c.Key("FACE COVER", 0.6);
		ARAG_PoseSeqDef s1 = AddSeq("CURL THEN KICK", true);
		s1.Step("PROTECTIVE CURL", 1.2);
		s1.Step("KICK", 1);
		ARAG_PoseSeqDef s2 = AddSeq("GRAB THEN FOLD", true);
		s2.Step("SIDE GRAB L", 1.0);
		s2.Step("FETAL", 1);
	}

	ARAG_PoseAnimDef AddAnim(string name, bool loop, bool builtIn = false)
	{
		ARAG_PoseAnimDef a = new ARAG_PoseAnimDef();
		a.m_sName = name;
		a.m_bLoop = loop;
		a.m_bBuiltIn = builtIn;
		m_aAnims.Insert(a);
		return a;
	}

	ARAG_PoseSeqDef AddSeq(string name, bool builtIn = false)
	{
		ARAG_PoseSeqDef q = new ARAG_PoseSeqDef();
		q.m_sName = name;
		q.m_bBuiltIn = builtIn;
		m_aSeqs.Insert(q);
		return q;
	}

	//! a designed one first, else the built-in
	ARAG_PoseAnimDef FindAnim(string name)
	{
		ARAG_PoseAnimDef bi;
		foreach (ARAG_PoseAnimDef a : m_aAnims)
		{
			if (a.m_sName != name)
				continue;
			if (!a.m_bBuiltIn)
				return a;
			bi = a;
		}
		return bi;
	}

	ARAG_PoseSeqDef FindSeq(string name)
	{
		ARAG_PoseSeqDef bi;
		foreach (ARAG_PoseSeqDef q : m_aSeqs)
		{
			if (q.m_sName != name)
				continue;
			if (!q.m_bBuiltIn)
				return q;
			bi = q;
		}
		return bi;
	}

	//! names to pick from (each once)
	void AnimNames(array<string> names)
	{
		foreach (ARAG_PoseAnimDef a : m_aAnims)
		{
			if (names.Find(a.m_sName) < 0)
				names.Insert(a.m_sName);
		}
	}

	void SeqNames(array<string> names)
	{
		foreach (ARAG_PoseSeqDef q : m_aSeqs)
		{
			if (names.Find(q.m_sName) < 0)
				names.Insert(q.m_sName);
		}
	}

	//! what a fate phase can play: "random", "keep", every pose, anim and sequence
	static void Motions(array<string> names, bool withKeep)
	{
		names.Clear();
		names.Insert("random");
		if (withKeep)
			names.Insert("keep");
		array<string> ps = {};
		ARAG_FsPose.Names(ps);
		foreach (string p : ps)
			names.Insert(p);
		Get().AnimNames(names);
		Get().SeqNames(names);
	}

	//! the driver for a motion: a sequence's steps, or one pose / anim; "random" = two from the down pool
	static ARAG_FsPoseDriver MakeDriver(string motion)
	{
		if (motion.Length() == 0 || motion == "random" || motion == "keep")
			return ARAG_FsPoseDriver.ShowRand(true);
		ARAG_PoseSeqDef q = Get().FindSeq(motion);
		if (q)
			return q.Make();
		ARAG_FsPoseDriver d = new ARAG_FsPoseDriver();
		d.m_bLoop = false;
		d.Add(ARAG_FsPose.ByName(motion));
		return d;
	}

	//! a pose renamed: anims and sequences follow (and the fate table)
	void RenamePose(string from, string to)
	{
		foreach (ARAG_PoseAnimDef a : m_aAnims)
		{
			for (int i = 0; i < a.m_aKeys.Count(); i++)
			{
				if (a.m_aKeys[i] == from)
					a.m_aKeys[i] = to;
			}
		}
		foreach (ARAG_PoseSeqDef q : m_aSeqs)
		{
			for (int j = 0; j < q.m_aSteps.Count(); j++)
			{
				if (q.m_aSteps[j] == from)
					q.m_aSteps[j] = to;
			}
		}
		ARAG_FateTable.Get().RenameMotion(from, to);
	}

	static void Reload()
	{
		s_Lib = null;
	}

	void Names(array<string> names)
	{
		foreach (ARAG_FsPose p : m_aPoses)
			names.Insert(p.m_sName);
	}

	ARAG_FsPose Find(string name)
	{
		foreach (ARAG_FsPose p : m_aPoses)
		{
			if (p.m_sName == name)
				return p;
		}
		return null;
	}

	static int ModeOf(string m)
	{
		int i = ARAG_FsPose.MODES.Find(m);
		if (i < 0)
			return ARAG_FsPose.FREE;
		return i;
	}

	static vector Vec(string v)
	{
		array<string> c = {};
		v.Split(" ", c, true);
		if (c.Count() < 3)
			return vector.Zero;
		return Vector(c[0].ToFloat(), c[1].ToFloat(), c[2].ToFloat());
	}

	protected static void KeyVals(string line, map<string, string> kv)
	{
		array<string> parts = {};
		line.Split("|", parts, false);
		for (int i = 1; i < parts.Count(); i++)
		{
			int eq = parts[i].IndexOf("=");
			if (eq > 0)
				kv.Set(parts[i].Substring(0, eq), parts[i].Substring(eq + 1, parts[i].Length() - eq - 1));
		}
	}

	protected static void NamesDurs(string v, array<string> names, array<float> durs)
	{
		array<string> parts = {};
		v.Split(",", parts, true);
		foreach (string one : parts)
		{
			int c = one.IndexOf(":");
			if (c > 0)
			{
				names.Insert(one.Substring(0, c));
				durs.Insert(one.Substring(c + 1, one.Length() - c - 1).ToFloat());
			}
			else
			{
				names.Insert(one);
				durs.Insert(1.0);
			}
		}
	}

	bool Load(string path)
	{
		m_aPoses.Clear();
		if (!FileIO.FileExists(path))
			return false;
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		while (f.ReadLine(line) >= 0)
		{
			line = line.Trim();
			if (line.Length() == 0 || line.StartsWith("#"))
				continue;
			map<string, string> kv = new map<string, string>();
			KeyVals(line, kv);
			if (line.StartsWith("anim|"))
			{
				ARAG_PoseAnimDef an = AddAnim(kv.Get("name"), kv.Get("loop") != "0");
				NamesDurs(kv.Get("keys"), an.m_aKeys, an.m_aDur);
				continue;
			}
			if (line.StartsWith("seq|"))
			{
				ARAG_PoseSeqDef sq = AddSeq(kv.Get("name"));
				NamesDurs(kv.Get("steps"), sq.m_aSteps, sq.m_aDur);
				continue;
			}
			if (line.StartsWith("pose|"))
			{
				ARAG_FsPose p = new ARAG_FsPose();
				p.m_sName = kv.Get("name");
				p.m_iDefMode = ModeOf(kv.Get("def"));
				if (kv.Contains("level"))
					p.m_fDefLevel = kv.Get("level").ToFloat();
				if (kv.Contains("trans"))
					p.m_fTransition = kv.Get("trans").ToFloat();
				m_aPoses.Insert(p);
				continue;
			}
			ARAG_FsPose owner = Find(kv.Get("pose"));
			if (!owner)
				continue;
			if (line.StartsWith("pj|"))
			{
				int mode = ModeOf(kv.Get("mode"));
				if (mode == ARAG_FsPose.ACTIVE)
					owner.J(kv.Get("key"), kv.Get("flex").ToFloat(), kv.Get("abd").ToFloat(), kv.Get("twist").ToFloat(), kv.Get("level").ToFloat());
				else
					owner.Mode(kv.Get("key"), mode, kv.Get("level").ToFloat());
			}
			else if (line.StartsWith("reach|"))
				owner.Reach(kv.Get("eff"), kv.Get("to"), Vec(kv.Get("off")), kv.Get("level").ToFloat());
		}
		f.Close();
		m_sSource = path;
		return true;
	}

	bool Save(string path = FILE)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return false;
		f.WriteLine("# Active Ragdoll designed poses (director FATE DESIGN, Poses tab)");
		foreach (ARAG_FsPose p : m_aPoses)
		{
			f.WriteLine(string.Format("pose|name=%1|def=%2|level=%3|trans=%4", p.m_sName, ARAG_FsPose.MODES[p.m_iDefMode], p.m_fDefLevel, p.m_fTransition));
			foreach (ARAG_FsPoseJoint d : p.Joints())
				f.WriteLine(string.Format("pj|pose=%1|key=%2|mode=%3|flex=%4|abd=%5|twist=%6|level=%7", p.m_sName, d.m_sKey, ARAG_FsPose.MODES[d.m_iMode], d.m_fFlex, d.m_fAbd, d.m_fTwist, d.m_fLevel));
			foreach (ARAG_FsPoseReach r : p.m_aReach)
				f.WriteLine(string.Format("reach|pose=%1|eff=%2|to=%3|off=%4 %5 %6|level=%7", p.m_sName, r.m_sEff, r.m_sTo, r.m_vOff[0], r.m_vOff[1], r.m_vOff[2], r.m_fLevel));
		}
		foreach (ARAG_PoseAnimDef a : m_aAnims)
		{
			if (!a.m_bBuiltIn)
				f.WriteLine(a.Line());
		}
		foreach (ARAG_PoseSeqDef q : m_aSeqs)
		{
			if (!q.m_bBuiltIn)
				f.WriteLine(q.Line());
		}
		f.Close();
		m_sSource = path;
		return true;
	}
}

//! a POSE ANIM as data: keyframe poses (still poses), seconds to the next, looping or not
class ARAG_PoseAnimDef
{
	string m_sName = "ANIM";
	ref array<string> m_aKeys = {};
	ref array<float> m_aDur = {};
	bool m_bLoop = true;
	bool m_bBuiltIn;

	void Key(string pose, float dur)
	{
		m_aKeys.Insert(pose);
		m_aDur.Insert(dur);
	}

	ARAG_FsPoseAnim Make()
	{
		ARAG_FsPoseAnim a = new ARAG_FsPoseAnim();
		a.m_sName = m_sName;
		a.m_bLoop = m_bLoop;
		a.m_fTransition = 0.3;
		for (int i = 0; i < m_aKeys.Count(); i++)
		{
			a.m_aKey.Insert(ARAG_FsPose.PoseByName(m_aKeys[i]));
			a.m_aKeyDur.Insert(m_aDur[i]);
		}
		return a;
	}

	float Period()
	{
		float t = 0;
		int n = m_aKeys.Count();
		for (int i = 0; i < n; i++)
		{
			if (m_bLoop || i < n - 1)
				t += m_aDur[i];
		}
		return t;
	}

	string Line()
	{
		string loop = "0";
		if (m_bLoop)
			loop = "1";
		return "anim|name=" + m_sName + "|loop=" + loop + "|keys=" + ARAG_PoseSeqDef.Join(m_aKeys, m_aDur);
	}

	string Summary()
	{
		string s = "";
		foreach (int i, string k : m_aKeys)
		{
			if (i > 0)
				s += " > ";
			s += k;
		}
		if (m_bLoop)
			s += " (loops)";
		return s;
	}

	ARAG_PoseAnimDef Copy(string name)
	{
		ARAG_PoseAnimDef c = new ARAG_PoseAnimDef();
		c.m_sName = name;
		c.m_bLoop = m_bLoop;
		for (int i = 0; i < m_aKeys.Count(); i++)
			c.Key(m_aKeys[i], m_aDur[i]);
		return c;
	}
}

//! a POSE SEQUENCE: poses / anims one after another, each for its time (the last held)
class ARAG_PoseSeqDef
{
	string m_sName = "SEQUENCE";
	ref array<string> m_aSteps = {};
	ref array<float> m_aDur = {};
	bool m_bBuiltIn;

	void Step(string motion, float dur)
	{
		m_aSteps.Insert(motion);
		m_aDur.Insert(dur);
	}

	ARAG_FsPoseDriver Make()
	{
		ARAG_FsPoseDriver d = new ARAG_FsPoseDriver();
		d.m_bLoop = false;
		for (int i = 0; i < m_aSteps.Count(); i++)
		{
			float dur = m_aDur[i];
			if (i == m_aSteps.Count() - 1)
				dur = 1e9;
			d.Add(ARAG_FsPose.ByName(m_aSteps[i]), dur);
		}
		return d;
	}

	static string Join(array<string> names, array<float> durs)
	{
		string s = "";
		for (int i = 0; i < names.Count(); i++)
		{
			if (i > 0)
				s += ",";
			s += names[i] + ":" + (Math.Round(durs[i] * 100) * 0.01).ToString();
		}
		return s;
	}

	string Line()
	{
		return "seq|name=" + m_sName + "|steps=" + Join(m_aSteps, m_aDur);
	}

	string Summary()
	{
		string s = "";
		foreach (int i, string k : m_aSteps)
		{
			if (i > 0)
				s += " > ";
			s += k;
		}
		return s;
	}

	ARAG_PoseSeqDef Copy(string name)
	{
		ARAG_PoseSeqDef c = new ARAG_PoseSeqDef();
		c.m_sName = name;
		for (int i = 0; i < m_aSteps.Count(); i++)
			c.Step(m_aSteps[i], m_aDur[i]);
		return c;
	}
}
