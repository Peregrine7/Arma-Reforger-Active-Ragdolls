//------------------------------------------------------------------------------------------------
//! JOINT DESIGN (director mode): the anatomical joint limits, designed BY EYE on a soldier floating in the air.
//!   A soldier is taken over by our solver and frozen (no physics), lifted 1 m, in the reference stance.
//!   Pick a joint (left and right are designed together: the model is symmetric), then a limit row:
//!   the joint goes to that limit and stays there while Left / Right moves the limit (Shift: fine).
//!   On the joint row it sweeps through all of its limits; the "cone" row runs round the swing cone's rim.
//!   Gizmos: the swing cone's rim (yellow), neutral direction (grey), the shown limit (orange), the twist range
//!   (cyan arc), a hinge's range (yellow arc). The camera eases onto the selected joint.
//! SAVE writes the SKELETON's joint file (ARAG_FsJointsSym.txt / ARAG_FsJoints.txt, as the game loads it) and
//! ARAG_JointLimits.txt (the ranges in degrees): fs_joints.py reads that one, so Python (training, clips clamped to
//! the ranges, `python fs_joints.py`) uses the same limits. New takeovers in the game load the saved file.
//! Ball limits: flex-, flex+, abd-, abd+, twist-, twist+ (deg from neutral, fs_joints.ROM); hinges: lo, hi
//! (anatomical: 0 = straight). Keys as FATE DESIGN: Up / Down select, Left / Right change, Enter do.
//------------------------------------------------------------------------------------------------

//! one line of the joint file (one link)
class ARAG_JdLine
{
	string m_sKind;			//!< ball | hinge
	int m_iLink;
	string m_sName;
	string m_sKey;			//!< fs_joints.ROM key (thighL -> thigh)
	ref array<string> m_aTok = {};	//!< the line's tokens as read
	float m_fSgn = 1;		//!< hinge: + anatomical flexion = sgn x the joint angle
	float m_fRef;			//!< hinge: the reference stance's anatomical angle (rad)
	bool m_bAnat;			//!< hinge: sgn / ref known (fs_joints.py writes them) - else edited as the joint's own angle
}

//! one joint as designed (both sides): its ranges in degrees
class ARAG_JdJoint
{
	string m_sKey;
	bool m_bBall;
	ref array<float> m_aV = {};			//!< ball: 6 (flex-, flex+, abd-, abd+, twist-, twist+); hinge: 2 (lo, hi)
	ref array<int> m_aLines = {};		//!< ARAG_JdLine indices (L and R)
}

class ARAG_JointDesign : ARAG_FateDesign
{
	//! the clinical (AAOS) defaults, as fs_joints.ROM ships them
	static const ref array<string> KEYS = {"spineLow", "spineHigh", "chest", "neck", "head", "clavicle", "upperArm", "foreArm", "hand", "thigh", "shin", "foot"};
	static const ref array<string> CLINICAL = {"-15 30 -15 15 -10 10", "-10 25 -12 12 -15 15", "-10 20 -10 10 -15 15", "-30 35 -25 25 -40 40", "-25 20 -15 15 -30 30", "-15 15 -10 30 -5 5", "-50 170 -35 160 -80 60", "0 145", "-60 60", "-20 120 -25 45 -35 45", "0 140", "-50 20"};
	static const ref array<string> SIDES = {"left", "right"};
	static const string LIMITS_FILE = "ARAG_JointLimits.txt";
	static const float LIFT = 1.0;
	static const float CAM_DIST = 2.2;

	protected ref array<ref ARAG_JdLine> m_aLine = {};
	protected ref array<ref ARAG_JdJoint> m_aJ = {};
	protected ref array<string> m_aHead = {};		//!< the file's header lines (comments, "joints ...")
	protected string m_sFile = "";					//!< where it was read from
	protected string m_sKey = "thigh";
	protected string m_sSide = "left";
	protected int m_iShow = -1;						//!< the limit row shown (-1 = the sweep, 6 = the cone's rim)
	protected float m_fSweep;
	protected vector m_vShow;						//!< displayed (flex, abd, twist) rad - eased toward the target
	protected float m_fHinge;						//!< displayed hinge angle (anatomical, rad)
	protected bool m_bShowInit;
	// the soldier
	protected IEntity m_Soldier;
	protected ARAG_RagdollEntity m_Rag;
	protected int m_iPup;							//!< 0 spawned, 1 taken over, 2 ready, 3 failed
	protected float m_fPupT;
	protected vector m_vRoot;						//!< root position (solver local) at the take-over, lifted

	override void Start(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		if (!ARAG_TestCourse.Exists())
			ARAG_TestCourse.Build(dir);
		Load();
		m_Soldier = dir.TestSpawnAt(Spot(), ARAG_TestCourse.s_vFwd);
	}

	// -- the file ------------------------------------------------------------------------------------------
	protected string JointsPath()
	{
		return ARAG_RagdollSettings.Resolve(ARAG_RagdollSettings.JointsFile());
	}

	static string KeyOf(string name)
	{
		foreach (string k : KEYS)
		{
			if (name.StartsWith(k))
				return k;
		}
		return "";
	}

	protected ARAG_JdJoint FindJ(string key)
	{
		foreach (ARAG_JdJoint j : m_aJ)
		{
			if (j.m_sKey == key)
				return j;
		}
		return null;
	}

	protected void Load()
	{
		m_aLine.Clear();
		m_aJ.Clear();
		m_aHead.Clear();
		m_sFile = JointsPath();
		FileHandle f = FileIO.OpenFile(m_sFile, FileMode.READ);
		if (!f)
		{
			Msg("no joint file at " + m_sFile + " (run python fs_joints.py)", true);
			return;
		}
		string line;
		while (f.ReadLine(line) >= 0)
		{
			array<string> t = {};
			line.Split(" ", t, true);
			if (t.Count() < 3 || (t[0] != "ball" && t[0] != "hinge"))
			{
				if (line.Trim().Length() > 0)
					m_aHead.Insert(line);
				continue;
			}
			ARAG_JdLine l = new ARAG_JdLine();
			l.m_sKind = t[0];
			l.m_iLink = t[1].ToInt();
			l.m_sName = t[2];
			l.m_sKey = KeyOf(l.m_sName);
			foreach (string tk : t)
				l.m_aTok.Insert(tk);
			if (l.m_sKind == "hinge" && t.Count() >= 7)
			{
				l.m_fSgn = t[5].ToFloat();
				l.m_fRef = t[6].ToFloat();
				l.m_bAnat = true;
			}
			if ((l.m_sKind == "ball" && t.Count() < 22) || (l.m_sKind == "hinge" && t.Count() < 5) || l.m_sKey.IsEmpty())
				continue;
			m_aLine.Insert(l);
			int li = m_aLine.Count() - 1;
			ARAG_JdJoint j = FindJ(l.m_sKey);
			if (!j)
			{
				// the first side read sets the ranges (fs_joints.py writes both sides from one ROM row)
				j = new ARAG_JdJoint();
				j.m_sKey = l.m_sKey;
				j.m_bBall = l.m_sKind == "ball";
				if (j.m_bBall)
				{
					for (int k = 0; k < 6; k++)
						j.m_aV.Insert(t[15 + k].ToFloat() * Math.RAD2DEG);
				}
				else
				{
					float a = l.m_fSgn * t[3].ToFloat() + l.m_fRef;
					float b = l.m_fSgn * t[4].ToFloat() + l.m_fRef;
					j.m_aV.Insert(Math.Min(a, b) * Math.RAD2DEG);
					j.m_aV.Insert(Math.Max(a, b) * Math.RAD2DEG);
				}
				m_aJ.Insert(j);
			}
			j.m_aLines.Insert(li);
		}
		f.Close();
		// keep the KEYS order
		array<ref ARAG_JdJoint> ord = {};
		foreach (string key : KEYS)
		{
			ARAG_JdJoint jj = FindJ(key);
			if (jj)
				ord.Insert(jj);
		}
		m_aJ = ord;
		if (!FindJ(m_sKey) && !m_aJ.IsEmpty())
			m_sKey = m_aJ[0].m_sKey;
		m_bDirty = false;
	}

	protected string V3(array<string> t, int i)
	{
		return string.Format(" %1 %2 %3", t[i], t[i + 1], t[i + 2]);
	}

	protected string F6(float v)
	{
		return (Math.Round(v * 1000000) * 0.000001).ToString();
	}

	//! the line for one link, from the designed ranges
	protected string LineOf(ARAG_JdLine l)
	{
		ARAG_JdJoint j = FindJ(l.m_sKey);
		array<string> t = l.m_aTok;
		string s = string.Format("%1 %2 %3", l.m_sKind, l.m_iLink, l.m_sName);
		if (l.m_sKind == "ball")
		{
			s += V3(t, 3) + V3(t, 6) + V3(t, 9) + V3(t, 12);
			for (int k = 0; k < 6; k++)
				s += " " + F6(j.m_aV[k] * Math.DEG2RAD);
			s += " " + t[21];
			return s;
		}
		// hinge: anatomical -> the joint's own angle: (anat - ref) / sgn
		float a = (j.m_aV[0] * Math.DEG2RAD - l.m_fRef) / l.m_fSgn;
		float b = (j.m_aV[1] * Math.DEG2RAD - l.m_fRef) / l.m_fSgn;
		s += " " + F6(Math.Min(a, b)) + " " + F6(Math.Max(a, b));
		if (l.m_bAnat)
			s += " " + F6(l.m_fSgn) + " " + F6(l.m_fRef);
		return s;
	}

	protected bool WriteJoints(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return false;
		foreach (string h : m_aHead)
		{
			if (h.StartsWith("#"))
				f.WriteLine("# ARAG anatomical joints - limits designed in the director's JOINT DESIGN (fs_joints.py writes the same from ARAG_JointLimits.txt)");
			else
				f.WriteLine(h);
		}
		foreach (ARAG_JdLine l : m_aLine)
			f.WriteLine(LineOf(l));
		f.Close();
		return true;
	}

	protected bool WriteLimits(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.WRITE);
		if (!f)
			return false;
		f.WriteLine("# ARAG joint limits, degrees from neutral (director JOINT DESIGN). fs_joints.py reads this over its ROM table.");
		f.WriteLine("# ball: flex- flex+ abd- abd+ twist- twist+     hinge: lo hi (anatomical, 0 = straight)");
		foreach (ARAG_JdJoint j : m_aJ)
		{
			string s = "rom " + j.m_sKey;
			foreach (float v : j.m_aV)
				s += " " + (Math.Round(v * 100) * 0.01).ToString();
			f.WriteLine(s);
		}
		f.Close();
		return true;
	}

	//! the skeleton's joint file where the game reads it (the addon's ARAG_Data; a $profile copy too if one shadows
	//! it), and the degrees for Python
	override protected void Save()
	{
		string name = ARAG_RagdollSettings.JointsFile();
		int c = name.LastIndexOf(":");
		string bare = name.Substring(c + 1, name.Length() - c - 1);
		bool addon = WriteJoints(ADDON_DATA + bare);
		bool lim = WriteLimits(ADDON_DATA + LIMITS_FILE);
		bool prof = true;
		if (FileIO.FileExists(name) || !addon)
			prof = WriteJoints(name);
		if (!lim)
			lim = WriteLimits("$profile:" + LIMITS_FILE);
		m_bDirty = !(prof && (addon || FileIO.FileExists(name)));
		string m;
		if (addon)
			m = "saved " + bare + " and " + LIMITS_FILE + " to the addon (ARAG_Data) - new takeovers and Python use them";
		else if (prof)
			m = "saved to the profile only (" + name + "); the addon copy failed - copy it to ARAG_Data by hand";
		else
			m = "SAVE FAILED";
		if (!lim)
			m += "; " + LIMITS_FILE + " FAILED (Python keeps its old ranges)";
		Msg(m, !addon || !lim);
		ARAG_Log.L("[ActiveRagdoll][joints] " + m, LogLevel.WARNING);
	}

	// -- the soldier ----------------------------------------------------------------------------------------
	protected void Puppet(float dt)
	{
		m_fPupT += dt;
		if (m_iPup == 0 && m_fPupT > 1.0 && m_Soldier)
		{
			m_Rag = ARAG_RagdollEntity.ReplaceCharacter(m_Soldier, false, false);
			if (!m_Rag)
			{
				m_iPup = 3;
				return;
			}
			m_Rag.m_bQuiet = true;
			m_Rag.m_bFsBalance = false;
			m_Rag.m_bFate = false;
			m_Rag.m_sTag = "jointdesign";
			m_iPup = 1;
		}
		else if (m_iPup == 1)
		{
			if (!m_Rag)
			{
				m_iPup = 3;
				return;
			}
			if (!m_Rag.IsReady())
				return;
			if (!m_Rag.m_Fs && !m_Rag.StartFeatherstone(0))
			{
				m_iPup = 3;
				return;
			}
			m_Rag.m_bFsFrozen = true;
			ApplyLines(m_Rag.m_Fs);
			ARAG_FsLink root = m_Rag.m_Fs.m_aL[0];
			m_vRoot = root.m_vPos + Vector(0, LIFT, 0);
			m_iPup = 2;
		}
		if (m_iPup < 2 && m_fPupT > 15)
			m_iPup = 3;
	}

	//! the file's joint frames onto the model (the puppet shows them even with the game's anatomical joints off)
	protected void ApplyLines(ARAG_FsRagdoll fs)
	{
		foreach (ARAG_JdLine l : m_aLine)
		{
			if (l.m_sKind != "ball" || l.m_iLink >= fs.m_aL.Count())
				continue;
			ARAG_FsLink fl = fs.m_aL[l.m_iLink];
			if (fl.m_sName != l.m_sName || fl.m_iType != 1)
				continue;
			array<string> t = l.m_aTok;
			fl.m_vAn = Vector(t[3].ToFloat(), t[4].ToFloat(), t[5].ToFloat());
			fl.m_vAf = Vector(t[6].ToFloat(), t[7].ToFloat(), t[8].ToFloat());
			fl.m_vAa = Vector(t[9].ToFloat(), t[10].ToFloat(), t[11].ToFloat());
			fl.m_vAc = Vector(t[12].ToFloat(), t[13].ToFloat(), t[14].ToFloat());
			fl.m_fAts = t[21].ToFloat();
			fl.m_iAnat = 1;
		}
	}

	//! the joint lines of one side (the link on that side; spine / neck / head have one)
	protected ARAG_JdLine SideLine(ARAG_JdJoint j)
	{
		string suf = "L";
		if (m_sSide == "right")
			suf = "R";
		ARAG_JdLine first = null;
		foreach (int li : j.m_aLines)
		{
			ARAG_JdLine l = m_aLine[li];
			if (!first)
				first = l;
			if (l.m_sName.EndsWith(suf))
				return l;
		}
		return first;
	}

	//! quaternion of a ball joint at anatomical (flex, abd, twist) - swing of the segment from its neutral
	//! direction, then the twist about it (fs_joints.ball_angles inverted)
	static void BallQ(ARAG_FsLink l, vector fat, out float q[4])
	{
		float f = fat[0];
		float a = fat[1];
		float ang = Math.Sqrt(f * f + a * a);
		vector d = l.m_vAn;
		if (ang > 1e-6)
		{
			vector u = (l.m_vAf * f + l.m_vAa * a) / ang;
			u.Normalize();
			vector R[3];
			ARAG_FsRagdoll.AxisRot(u, ang, R);
			d = ARAG_FsRagdoll.MV(R, l.m_vAn);
		}
		vector c = l.m_vAc;
		vector cr = ARAG_FsRagdoll.Cr(c, d);
		float sw[4];
		sw[0] = 1 + vector.Dot(c, d);
		sw[1] = cr[0];
		sw[2] = cr[1];
		sw[3] = cr[2];
		float n = Math.Sqrt(sw[0] * sw[0] + sw[1] * sw[1] + sw[2] * sw[2] + sw[3] * sw[3]);
		if (n < 1e-6)
		{
			sw[0] = 0;
			sw[1] = l.m_vAf[0];
			sw[2] = l.m_vAf[1];
			sw[3] = l.m_vAf[2];
			n = 1;
		}
		for (int k = 0; k < 4; k++)
			sw[k] = sw[k] / n;
		float tr = fat[2] * l.m_fAts * 0.5;
		float tw[4];
		tw[0] = Math.Cos(tr);
		tw[1] = Math.Sin(tr) * c[0];
		tw[2] = Math.Sin(tr) * c[1];
		tw[3] = Math.Sin(tr) * c[2];
		ARAG_FsRagdoll.QMul(sw, tw, q);
	}

	//! the shown limit -> the target (flex, abd, twist) rad of a ball; t = the sweep's clock
	protected vector BallTarget(ARAG_JdJoint j, int row, float t)
	{
		array<float> v = j.m_aV;
		if (row >= 0 && row < 6)
		{
			float x = v[row] * Math.DEG2RAD;
			if (row < 2)
				return Vector(x, 0, 0);
			if (row < 4)
				return Vector(0, x, 0);
			return Vector(0, 0, x);
		}
		if (row == 6)
			return Rim(j, t * 0.8);
		// the sweep: each limit in turn, 1.6 s each, the rim once
		float fp = Math.Floor(t / 1.6);
		int ph = fp;
		ph = ph % 7;
		return BallTarget(j, ph, t);
	}

	//! a point of the swing cone's rim (phi rad round it)
	static vector Rim(ARAG_JdJoint j, float phi)
	{
		float cf = Math.Cos(phi);
		float sa = Math.Sin(phi);
		float F = -j.m_aV[0];
		if (cf > 0)
			F = j.m_aV[1];
		float A = -j.m_aV[2];
		if (sa > 0)
			A = j.m_aV[3];
		return Vector(F * cf * Math.DEG2RAD, A * sa * Math.DEG2RAD, 0);
	}

	protected float HingeTarget(ARAG_JdJoint j, int row, float t)
	{
		if (row == 0 || row == 1)
			return j.m_aV[row] * Math.DEG2RAD;
		// sweep: lo .. hi and back
		float s = 0.5 - 0.5 * Math.Cos(t * 1.4);
		return Math.Lerp(j.m_aV[0], j.m_aV[1], s) * Math.DEG2RAD;
	}

	//! every joint in the reference stance, the selected one (both sides? no: the shown side) at the shown limit
	protected void Pose(float dt)
	{
		if (m_iPup != 2 || !m_Rag || !m_Rag.m_Fs)
			return;
		ARAG_FsRagdoll fs = m_Rag.m_Fs;
		ARAG_JdJoint j = FindJ(m_sKey);
		ARAG_JdLine sl = null;
		if (j)
			sl = SideLine(j);
		m_fSweep += dt;
		float e = 1 - Math.Pow(2.718282, -dt * 8);
		ARAG_FsLink root = fs.m_aL[0];
		vector fwd = ARAG_TestCourse.s_vFwd;
		float yaw = Math.Atan2(fwd[0], fwd[2]);
		root.m_Q[0] = Math.Cos(yaw * 0.5);
		root.m_Q[1] = 0;
		root.m_Q[2] = Math.Sin(yaw * 0.5);
		root.m_Q[3] = 0;
		root.m_vPos = m_vRoot;
		for (int i = 1; i < fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = fs.m_aL[i];
			if (l.m_iType == 1)
			{
				l.m_Q[0] = 1;
				l.m_Q[1] = 0;
				l.m_Q[2] = 0;
				l.m_Q[3] = 0;
			}
			else
				l.m_fAng = 0;
		}
		if (sl && sl.m_iLink < fs.m_aL.Count())
		{
			ARAG_FsLink lj = fs.m_aL[sl.m_iLink];
			if (j.m_bBall && lj.m_iType == 1)
			{
				vector tgt = BallTarget(j, m_iShow, m_fSweep);
				if (!m_bShowInit)
					m_vShow = tgt;
				m_vShow = m_vShow + (tgt - m_vShow) * e;
				float q[4];
				BallQ(lj, m_vShow, q);
				for (int k = 0; k < 4; k++)
					lj.m_Q[k] = q[k];
			}
			else if (!j.m_bBall && lj.m_iType == 2)
			{
				float ht = HingeTarget(j, m_iShow, m_fSweep);
				if (!m_bShowInit)
					m_fHinge = ht;
				m_fHinge = m_fHinge + (ht - m_fHinge) * e;
				lj.m_fAng = (m_fHinge - sl.m_fRef) / sl.m_fSgn;
			}
			m_bShowInit = true;
		}
		fs.Kinematics();
		m_Rag.FsPoseBodies();
		if (sl)
			Gizmos(fs, j, sl);
	}

	// -- the gizmos -------------------------------------------------------------------------------------------
	protected static vector Wp(ARAG_FsRagdoll fs, vector p)
	{
		return fs.m_vOrigin + p;
	}

	//! world direction of a vector in the joint's frame (the parent's frame x the rest rotation)
	protected static vector JDir(ARAG_FsRagdoll fs, ARAG_FsLink l, vector v)
	{
		ARAG_FsLink p = fs.m_aL[l.m_iParent];
		return ARAG_FsRagdoll.MV(p.m_R, ARAG_FsRagdoll.MV(l.m_Rr, v));
	}

	//! the segment (joint -> its first child's joint, else twice its centre of mass), child coords
	protected static vector Seg(ARAG_FsRagdoll fs, int li)
	{
		for (int k = li + 1; k < fs.m_aL.Count(); k++)
		{
			if (fs.m_aL[k].m_iParent == li)
				return fs.m_aL[k].m_vTree;
		}
		vector c = fs.m_aL[li].m_vCom * 2;
		if (c.Length() < 0.12)
			c = c.Normalized() * 0.12;
		return c;
	}

	protected static void Ln(vector a, vector b, int col)
	{
		vector pts[2];
		pts[0] = a;
		pts[1] = b;
		Shape.CreateLines(col, ShapeFlags.ONCE | ShapeFlags.NOZBUFFER, pts, 2);
	}

	protected void Gizmos(ARAG_FsRagdoll fs, ARAG_JdJoint j, ARAG_JdLine sl)
	{
		ARAG_FsLink l = fs.m_aL[sl.m_iLink];
		vector jw = Wp(fs, l.m_vP);
		ShapeFlags sf = ShapeFlags.ONCE | ShapeFlags.NOZBUFFER | ShapeFlags.WIREFRAME;
		Shape.CreateSphere(0xFFFFFFFF, sf, jw, 0.035);
		vector seg = Seg(fs, sl.m_iLink);
		float L = Math.Max(seg.Length(), 0.15);
		if (j.m_bBall)
		{
			// neutral direction, the rim of the swing cone, the shown limit
			Ln(jw, jw + JDir(fs, l, l.m_vAn) * L, 0xFF909090);
			vector prev;
			for (int k = 0; k <= 48; k++)
			{
				vector r = Rim(j, k * Math.PI2 / 48);
				vector pt = jw + JDir(fs, l, SwingDir(l, r)) * L;
				if (k > 0)
					Ln(prev, pt, 0xFFFFD040);
				if (k % 6 == 0)
					Ln(jw, pt, 0x50FFD040);
				prev = pt;
			}
			vector cur = jw + ARAG_FsRagdoll.MV(l.m_R, l.m_vAc) * L;
			Ln(jw, cur, 0xFFFF8020);
			Shape.CreateSphere(0xFFFF8020, sf, cur, 0.03);
			// the twist range: an arc round the segment at its middle (its 'front' = the flex direction)
			vector ax = ARAG_FsRagdoll.MV(l.m_R, l.m_vAc);
			float q0[4];
			BallQ(l, Vector(m_vShow[0], m_vShow[1], 0), q0);
			vector Rq0[3];
			ARAG_FsRagdoll.QRot(q0, Rq0);
			vector pc = l.m_vAf - l.m_vAc * vector.Dot(l.m_vAf, l.m_vAc);
			vector ref0 = JDir(fs, l, ARAG_FsRagdoll.MV(Rq0, pc));
			ref0 = ref0 - ax * vector.Dot(ref0, ax);
			if (ref0.Length() > 1e-4)
			{
				ref0.Normalize();
				vector mid = jw + ax * (0.5 * L);
				float rr = 0.12;
				float t0 = j.m_aV[4] * Math.DEG2RAD;
				float t1 = j.m_aV[5] * Math.DEG2RAD;
				vector pp;
				for (int s = 0; s <= 24; s++)
				{
					float th = Math.Lerp(t0, t1, s / 24.0) * l.m_fAts;
					vector R[3];
					ARAG_FsRagdoll.AxisRot(ax, th, R);
					vector p2 = mid + ARAG_FsRagdoll.MV(R, ref0) * rr;
					if (s > 0)
						Ln(pp, p2, 0xFF40E0FF);
					if (s == 0 || s == 24)
						Ln(mid, p2, 0xFF40E0FF);
					pp = p2;
				}
				vector Rt[3];
				ARAG_FsRagdoll.AxisRot(ax, m_vShow[2] * l.m_fAts, Rt);
				Ln(mid, mid + ARAG_FsRagdoll.MV(Rt, ref0) * (rr * 1.3), 0xFFFF8020);
			}
			return;
		}
		// hinge: the arc the segment's end sweeps from lo to hi
		vector ph;
		for (int h = 0; h <= 32; h++)
		{
			float an = Math.Lerp(j.m_aV[0], j.m_aV[1], h / 32.0) * Math.DEG2RAD;
			float ja = (an - sl.m_fRef) / sl.m_fSgn;
			vector Rh[3];
			ARAG_FsRagdoll.AxisRot(l.m_vAxis, ja, Rh);
			vector pe = jw + JDir(fs, l, ARAG_FsRagdoll.MV(Rh, seg));
			if (h > 0)
				Ln(ph, pe, 0xFFFFD040);
			if (h == 0 || h == 32)
				Ln(jw, pe, 0xFFFFD040);
			ph = pe;
		}
		vector ce = jw + ARAG_FsRagdoll.MV(l.m_R, seg);
		Ln(jw, ce, 0xFFFF8020);
		Shape.CreateSphere(0xFFFF8020, sf, ce, 0.03);
		// the axis
		vector aw = ARAG_FsRagdoll.MV(l.m_R, l.m_vAxis);
		Ln(jw - aw * 0.1, jw + aw * 0.1, 0xFF40E0FF);
	}

	//! the segment's direction (joint frame) at swing (flex, abd)
	static vector SwingDir(ARAG_FsLink l, vector fa)
	{
		float ang = Math.Sqrt(fa[0] * fa[0] + fa[1] * fa[1]);
		if (ang < 1e-6)
			return l.m_vAn;
		vector u = (l.m_vAf * fa[0] + l.m_vAa * fa[1]) / ang;
		u.Normalize();
		vector R[3];
		ARAG_FsRagdoll.AxisRot(u, ang, R);
		return ARAG_FsRagdoll.MV(R, l.m_vAn);
	}

	// -- the screen -------------------------------------------------------------------------------------------
	static string BallLabel(string key, int k)
	{
		if (key.StartsWith("spine") || key == "chest" || key == "neck" || key == "head")
		{
			array<string> sp = {"extension (bend back)", "flexion (bend forward)", "lean left", "lean right", "turn left", "turn right"};
			return sp[k];
		}
		if (key == "clavicle")
		{
			array<string> cl = {"retraction (back)", "protraction (forward)", "depression (down)", "elevation (shrug)", "twist in", "twist out"};
			return cl[k];
		}
		if (key == "thigh")
		{
			array<string> th = {"extension (leg back)", "flexion (knee up)", "adduction (across)", "abduction (leg out)", "internal rotation", "external rotation"};
			return th[k];
		}
		array<string> ua = {"extension (arm back)", "flexion (arm forward / up)", "adduction (across)", "abduction (arm out / up)", "internal rotation", "external rotation"};
		return ua[k];
	}

	static string HingeLabel(string key, int k)
	{
		if (key == "foot")
		{
			if (k == 0)
				return "plantarflexion (toes down)";
			return "dorsiflexion (toes up)";
		}
		if (key == "hand")
		{
			if (k == 0)
				return "extension (hand back)";
			return "flexion (hand forward)";
		}
		if (k == 0)
			return "straightest (hyperextension -)";
		return "most bent (flexion)";
	}

	override void Update(float dt)
	{
		ReadKeys(dt);
		Puppet(dt);
		Pose(dt);
		ARAG_JdJoint j = FindJ(m_sKey);
		if (ARAG_RagdollSettings.s_bTestCam)
		{
			vector focus = Spot() + Vector(0, 0.9 + LIFT, 0);
			if (m_iPup == 2 && m_Rag && m_Rag.m_Fs && j)
			{
				ARAG_JdLine sl = SideLine(j);
				if (sl && sl.m_iLink < m_Rag.m_Fs.m_aL.Count())
					focus = m_Rag.m_Fs.m_vOrigin + m_Rag.m_Fs.m_aL[sl.m_iLink].m_vP;
			}
			ARAG_DirectorCam.FocusOn(focus, CAM_DIST);
		}
		m_iItem = 0;
		m_iUid = 0;
		DbgUI.Begin("JOINT DESIGN", 10, 120);
		Box("  ACTIVE RAGDOLL  -  JOINT DESIGN  (limits by eye; left and right together)", W, ROW + 6, C_TITLE);
		string st = "  " + m_sFile;
		int sc = C_SECTION;
		if (m_bDirty)
		{
			st += "     UNSAVED CHANGES";
			sc = C_WARN;
		}
		Box(st, W, ROW - 2, sc);
		if (m_sMsg.Length() > 0)
		{
			int mc = C_OK;
			if (m_bMsgBad)
				mc = C_WARN;
			Box("  " + m_sMsg, W, ROW - 2, mc);
		}
		if (m_iPup < 2)
			Note("taking the soldier over...");
		else if (m_iPup == 3)
			Note("the soldier could not be taken over (the limits can still be edited and saved)");
		DrawJoint(j);
		DbgUI.Spacer(8);
		Box("  Up/Down select   Left/Right change (Shift fine)   Enter do   - the selected limit row is what he shows", W, ROW - 2, C_TITLE);
		DbgUI.End();
		m_iItems = m_iItem;
	}

	protected void DrawJoint(ARAG_JdJoint j)
	{
		array<string> keys = {};
		foreach (ARAG_JdJoint jj : m_aJ)
			keys.Insert(jj.m_sKey);
		Section("JOINT");
		int show = -1;
		bool dirty = m_bDirty;		// picking what is shown is not a change
		string nk = Pick("joint", keys, m_sKey);
		if (nk != m_sKey)
		{
			m_sKey = nk;
			m_bShowInit = false;
			m_fSweep = 0;
			j = FindJ(m_sKey);
		}
		m_sSide = Pick("side shown (both are designed)", SIDES, m_sSide);
		m_bDirty = dirty;
		if (!j)
			return;
		if (m_iSel <= 1)
			Note("sweeping through every limit - select a limit row to hold him at it");
		if (j.m_bBall)
		{
			Section("SWING (the segment from its neutral direction: an elliptical cone)  and  TWIST (about it)");
			for (int k = 0; k < 6; k++)
			{
				if (k == 4)
					Section("TWIST");
				float lo = 0;
				float hi = 180;
				if (k % 2 == 0)
				{
					lo = -180;
					hi = 0;
				}
				if (Sel())
					show = k;
				j.m_aV[k] = Num(string.Format("%1  %2", LimName(k), BallLabel(j.m_sKey, k)), j.m_aV[k], lo, hi, 1, " deg");
			}
			if (Sel())
				show = 6;
			Item("show the swing cone's rim (runs round it)", 360);
		}
		else
		{
			Section("HINGE (anatomical angle: 0 = straight / neutral)");
			ARAG_JdLine hl = SideLine(j);
			if (hl && !hl.m_bAnat)
				Note("this file has no anatomical sign / reference for hinges: these are the joint's own angles (run python fs_joints.py)");
			for (int h = 0; h < 2; h++)
			{
				float lo2 = -180;
				float hi2 = j.m_aV[1];
				if (h == 1)
				{
					lo2 = j.m_aV[0];
					hi2 = 180;
				}
				if (Sel())
					show = h;
				j.m_aV[h] = Num(string.Format("%1  %2", LimName2(h), HingeLabel(j.m_sKey, h)), j.m_aV[h], lo2, hi2, 1, " deg");
			}
		}
		if (show != m_iShow)
		{
			m_iShow = show;
			m_fSweep = 0;
		}
		Section("FILES");
		if (Item("SAVE to the skeleton (game joint file + ARAG_JointLimits.txt for Python)", 560))
			Save();
		if (Item("Reload from the file", 260))
		{
			Load();
			Msg("reloaded " + m_sFile, false);
		}
		DbgUI.SameLine();
		if (Item("This joint: clinical defaults (AAOS)", 300))
		{
			int ci = KEYS.Find(j.m_sKey);
			array<string> cv = {};
			CLINICAL[ci].Split(" ", cv, true);
			for (int c = 0; c < cv.Count() && c < j.m_aV.Count(); c++)
				j.m_aV[c] = cv[c].ToFloat();
			m_bDirty = true;
			Msg(j.m_sKey + " back to the clinical ranges (not saved yet)", false);
		}
		Note("ball limits: fs_joints.ROM order (flex-, flex+, abd-, abd+, twist-, twist+); clinical: " + CLINICAL[KEYS.Find(j.m_sKey)]);
	}

	static string LimName(int k)
	{
		array<string> n = {"flex-", "flex+", "abd-", "abd+", "twist-", "twist+"};
		return n[k];
	}

	static string LimName2(int k)
	{
		if (k == 0)
			return "lo";
		return "hi";
	}

	override void Stop()
	{
		if (m_Rag)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Rag);
		if (m_Soldier)
			SCR_EntityHelper.DeleteEntityAndChildren(m_Soldier);
		m_Rag = null;
		m_Soldier = null;
		ARAG_DirectorCam.s_bKeysOff = false;
	}
}
