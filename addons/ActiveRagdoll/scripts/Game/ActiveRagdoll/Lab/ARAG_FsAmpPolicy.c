//------------------------------------------------------------------------------------------------
//! The AMP policy (ARAG_JitterLab/fs_amp.py, distilled small by fs_distill.py) driving our Featherstone ragdoll.
//! Same inputs, same outputs as the trainer, line for line:
//!   inputs (108): pelvis height; in his heading frame: pelvis up axis, pelvis velocity, pelvis spin; joint angles
//!   (3-axis joints as rotation vectors in link order, then hinges); joint speeds x 0.1 (same order); feet / hands
//!   relative to the pelvis (heading frame); foot loads / his weight; the GOAL velocity (right, forward) / v_max.
//!   outputs (47): joint targets (3-axis: rotation vector x ball_r; hinges: angle x hinge_r, from the take-over pose)
//!   then 6 stiffness groups (legL legR spine head armL armR: tone + (1 - tone) a, 5..100 % of each joint's max).
//! The net decides every ctrl_sub physics steps (30 Hz for ctrl_sub 2); targets are held in between.
//! File: "fsamp 1 obs .. act .. layers .. ctrl_sub .. ball_r .. hinge_r .. tone .. v_max ..", mu, sd, then per layer
//! "layer <in> <out>", <out> weight rows of <in> values, the bias row.
//------------------------------------------------------------------------------------------------
class ARAG_FsAmpPolicy
{
	int m_iObs;
	int m_iAct;
	int m_iSub = 2;
	float m_fBallR = 1.0;
	float m_fHingeR = 1.4;
	float m_fTone = 0.3;
	float m_fVmax = 5.0;
	//! the FACING frame the net was trained in: his forward = this link's rotation x this local direction. Nets
	//! without it in their header use the old one: the pelvis's own z axis (link 0, (0 0 1))
	string m_sFaceLink = "";
	vector m_vFaceLoc = "0 0 1";
	protected ref array<float> m_aMu = {};
	protected ref array<float> m_aSd = {};
	protected ref array<ref array<float>> m_aW = {};	//!< per layer: out x in, row-major
	protected ref array<ref array<float>> m_aB = {};
	protected ref array<int> m_aIn = {};
	protected ref array<int> m_aOut = {};
	protected ref array<int> m_aBalls = {};		//!< link indices, link order
	protected ref array<int> m_aHinges = {};
	protected ref array<int> m_aGroup = {};		//!< per link: stiffness group (0 legL .. 5 armR)
	protected ref array<float> m_aKmax = {};	//!< per link
	protected ref array<string> m_aLinkNames = {};
	protected int m_iFootL = -1;
	protected int m_iFootR = -1;
	protected int m_iHandL = -1;
	protected int m_iHandR = -1;
	protected float m_fMass;
	protected int m_iStep;
	vector m_vGoalW;		//!< the goal velocity in the WORLD (x, -, z), m/s; zero = stand
	vector m_vGoalTake;		//!< the goal set at the take-over (a FATE scales it: inherit / zero / fade)
	bool m_bGoalTake;		//!< m_vGoalTake is set
	protected bool m_bSlope;	//!< the net takes the terrain slope as 2 inputs (after the goal)
	protected bool m_bWeapon;	//!< ...and the weapon: one-hot (nothing, pistol, rifle) + weight / 8 kg (after the slope)
	protected bool m_bStance;	//!< ...and the STANCE goal (0 standing, 1 crouched; after the weapon)
	float m_fStance;		//!< set at the take-over: his stance in the game
	int m_iWeapon;			//!< set at the take-over: 0 nothing, 1 pistol, 2 rifle
	float m_fWeaponKg;
	// FADE (ARAG_FsFate drives these): the net's share of the targets (1 net .. 0 the pose below), a scale on
	// every muscle's strength (0 = limp), and the pose blended in (0 fetal, 1 kick: a spinal jerk)
	float m_fNetW = 1;
	ref ARAG_FsPoseDriver m_Overlay;	//!< a pose blended weakly over the net's targets (ARAG_RagdollEntity.BlendPose)
	float m_fOverlayW;
	// HITS (nets with the 5 hit inputs, fs_amp.py --hits): time since the last hit, upper chest?, the wound
	protected bool m_bHit;
	protected float m_fHitAge = 1e9;
	protected bool m_bHitUpper;
	protected int m_iHitLink = -1;
	protected vector m_vHitLoc;		//!< the wound in its link's coords
	// SHOVE GOAL (as training): pushed into motion, the goal becomes that motion and eases back over SHOVE_T
	static const float SHOVE_T = 1.5;
	static const float SHOVE_TRIG = 0.6;
	static const float SHOVE_HOLD = 0.2;
	protected vector m_vShD;		//!< goal offset (world, horizontal)
	protected float m_fShT = 1e9;
	protected float m_fShPend = -1;
	protected float m_fShHold;
	float m_fStrength = 1;
	int m_iPose;
	bool m_bNetOff;			//!< the net is not evaluated at all (an untrained state, or over the budget)
	bool m_bLimp;			//!< gains zeroed once; Act does nothing more
	protected ref array<vector> m_aPoseB = {};	//!< per ball (m_aBalls order): pose rotation vector
	protected ref array<float> m_aPoseH = {};	//!< per hinge: pose angle
	protected ref array<float> m_aNetH = {};
	protected ref array<vector> m_aNetB = {};
	protected ref array<float> m_aNetS = {};	//!< the net's last stiffness per group
	protected int m_iPoseBuilt = -1;
	// parsed nets shared by every ragdoll (a death must not re-read the file)
	protected static ref map<string, ref ARAG_FsAmpPolicy> s_mCache;
	protected static BaseWorld s_CacheWorld;

	static float Kmax(string n)
	{
		if (n.StartsWith("thigh") || n.StartsWith("shin"))
			return 1500;
		if (n.StartsWith("foot"))
			return 1200;
		if (n.StartsWith("spineLow"))
			return 1500;
		if (n.StartsWith("spineHigh"))
			return 1200;
		if (n.StartsWith("chest"))
			return 1000;
		if (n.StartsWith("neck") || n.StartsWith("clavicle") || n.StartsWith("upperArm"))
			return 150;
		if (n.StartsWith("head"))
			return 80;
		if (n.StartsWith("foreArm"))
			return 60;
		if (n.StartsWith("hand"))
			return 15;
		return 100;
	}

	static float Tmax(string n)
	{
		if (n.StartsWith("thigh") || n.StartsWith("shin"))
			return 300;
		if (n.StartsWith("foot"))
			return 200;
		if (n.StartsWith("spineLow"))
			return 300;
		if (n.StartsWith("spineHigh"))
			return 250;
		if (n.StartsWith("chest"))
			return 200;
		if (n.StartsWith("neck"))
			return 50;
		if (n.StartsWith("head"))
			return 30;
		if (n.StartsWith("clavicle"))
			return 80;
		if (n.StartsWith("upperArm"))
			return 100;
		if (n.StartsWith("foreArm"))
			return 60;
		if (n.StartsWith("hand"))
			return 10;
		return 100;
	}

	static int Group(string n)
	{
		if (n == "thighL" || n == "shinL" || n == "footL")
			return 0;
		if (n == "thighR" || n == "shinR" || n == "footR")
			return 1;
		if (n == "spineLow" || n == "spineHigh" || n == "chest")
			return 2;
		if (n == "neck" || n == "head")
			return 3;
		if (n == "clavicleL" || n == "upperArmL" || n == "foreArmL" || n == "handL")
			return 4;
		return 5;
	}

	protected static void ReadFloats(string line, array<float> outArr)
	{
		array<string> tok = {};
		line.Split(" ", tok, true);
		foreach (string t : tok)
			outArr.Insert(t.ToFloat());
	}

	//! "fsamp" files only (true = the first word of the file)
	static bool IsAmpFile(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		f.ReadLine(line);
		f.Close();
		return line.StartsWith("fsamp") || line.StartsWith("fsstudent");
	}

	//! the right policy for a net file: the command-only STUDENT ("fsstudent", ARAG_FsStudentPolicy) or AMP ("fsamp")
	static ARAG_FsAmpPolicy Create(string path)
	{
		if (ARAG_FsStudentPolicy.IsStudentFile(path))
			return new ARAG_FsStudentPolicy();
		return new ARAG_FsAmpPolicy();
	}

	bool Load(string path, ARAG_FsRagdoll fs)
	{
		BaseWorld cw = GetGame().GetWorld();
		if (!s_mCache || s_CacheWorld != cw)
		{
			s_mCache = new map<string, ref ARAG_FsAmpPolicy>();
			s_CacheWorld = cw;
		}
		ARAG_FsAmpPolicy c = s_mCache.Get(path);
		if (c)
		{
			m_iObs = c.m_iObs;
			m_iAct = c.m_iAct;
			m_iSub = c.m_iSub;
			m_fBallR = c.m_fBallR;
			m_fHingeR = c.m_fHingeR;
			m_fTone = c.m_fTone;
			m_fVmax = c.m_fVmax;
			m_sFaceLink = c.m_sFaceLink;
			m_vFaceLoc = c.m_vFaceLoc;
			m_aMu = c.m_aMu;
			m_aSd = c.m_aSd;
			m_aW = c.m_aW;
			m_aB = c.m_aB;
			m_aIn = c.m_aIn;
			m_aOut = c.m_aOut;
			return Bind(fs);
		}
		if (!LoadFile(path))
			return false;
		ARAG_FsAmpPolicy keep = new ARAG_FsAmpPolicy();
		keep.m_iObs = m_iObs;
		keep.m_iAct = m_iAct;
		keep.m_iSub = m_iSub;
		keep.m_fBallR = m_fBallR;
		keep.m_fHingeR = m_fHingeR;
		keep.m_fTone = m_fTone;
		keep.m_fVmax = m_fVmax;
		keep.m_sFaceLink = m_sFaceLink;
		keep.m_vFaceLoc = m_vFaceLoc;
		keep.m_aMu = m_aMu;
		keep.m_aSd = m_aSd;
		keep.m_aW = m_aW;
		keep.m_aB = m_aB;
		keep.m_aIn = m_aIn;
		keep.m_aOut = m_aOut;
		if (!Bind(fs))
			return false;
		s_mCache.Set(path, keep);
		return true;
	}

	//! drop the shared nets (a new net file was installed)
	static void ClearCache()
	{
		s_mCache = null;
	}

	protected bool LoadFile(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		f.ReadLine(line);
		array<string> hd = {};
		line.Split(" ", hd, true);
		if (hd.Count() < 2 || hd[0] != "fsamp")
		{
			f.Close();
			return false;
		}
		int nLayers = 0;
		for (int i = 1; i + 1 < hd.Count(); i++)
		{
			string k = hd[i];
			string v = hd[i + 1];
			if (k == "obs")
				m_iObs = v.ToInt();
			else if (k == "act")
				m_iAct = v.ToInt();
			else if (k == "layers")
				nLayers = v.ToInt();
			else if (k == "ctrl_sub")
				m_iSub = Math.Max(v.ToInt(), 1);
			else if (k == "ball_r")
				m_fBallR = v.ToFloat();
			else if (k == "hinge_r")
				m_fHingeR = v.ToFloat();
			else if (k == "tone")
				m_fTone = v.ToFloat();
			else if (k == "v_max")
				m_fVmax = v.ToFloat();
			else if (k == "face_link")
				m_sFaceLink = v;
			else if (k == "face_x")
				m_vFaceLoc = Vector(v.ToFloat(), m_vFaceLoc[1], m_vFaceLoc[2]);
			else if (k == "face_y")
				m_vFaceLoc = Vector(m_vFaceLoc[0], v.ToFloat(), m_vFaceLoc[2]);
			else if (k == "face_z")
				m_vFaceLoc = Vector(m_vFaceLoc[0], m_vFaceLoc[1], v.ToFloat());
		}
		f.ReadLine(line);
		ReadFloats(line, m_aMu);
		f.ReadLine(line);
		ReadFloats(line, m_aSd);
		for (int l = 0; l < nLayers; l++)
		{
			f.ReadLine(line);
			array<string> lh = {};
			line.Split(" ", lh, true);
			if (lh.Count() < 3 || lh[0] != "layer")
			{
				f.Close();
				return false;
			}
			int nin = lh[1].ToInt();
			int nout = lh[2].ToInt();
			ref array<float> W = {};
			for (int r = 0; r < nout; r++)
			{
				f.ReadLine(line);
				ReadFloats(line, W);
			}
			ref array<float> B = {};
			f.ReadLine(line);
			ReadFloats(line, B);
			if (W.Count() != nin * nout || B.Count() != nout)
			{
				f.Close();
				return false;
			}
			m_aW.Insert(W);
			m_aB.Insert(B);
			m_aIn.Insert(nin);
			m_aOut.Insert(nout);
		}
		f.Close();
		return true;
	}

	//! this body: joints (balls, then hinges, link order), groups, strengths, end effectors
	protected bool Bind(ARAG_FsRagdoll fs)
	{
		m_fMass = 0;
		for (int li = 0; li < fs.m_aL.Count(); li++)
		{
			ARAG_FsLink lk = fs.m_aL[li];
			m_fMass += lk.m_fMass;
			m_aGroup.Insert(Group(lk.m_sName));
			m_aLinkNames.Insert(lk.m_sName);
			m_aKmax.Insert(Kmax(lk.m_sName));
			if (lk.m_sName == "footL")
				m_iFootL = li;
			else if (lk.m_sName == "footR")
				m_iFootR = li;
			else if (lk.m_sName == "handL")
				m_iHandL = li;
			else if (lk.m_sName == "handR")
				m_iHandR = li;
			if (lk.m_iType == 1)
				m_aBalls.Insert(li);
			else if (lk.m_iType == 2)
				m_aHinges.Insert(li);
			if (lk.m_iType != 0)
			{
				lk.m_bVecGains = true;
				lk.m_fTmax = Tmax(lk.m_sName);
			}
		}
		int ndof = 3 * m_aBalls.Count() + m_aHinges.Count();
		int nObs = 1 + 9 + 2 * ndof + 12 + 2 + 2;
		// nets with the SLOPE inputs (2 more: the terrain gradient along his right / forward) or without
		m_bSlope = m_iObs == nObs + 2 || m_iObs == nObs + 6 || m_iObs == nObs + 7 || m_iObs == nObs + 12;
		m_bWeapon = m_iObs == nObs + 6 || m_iObs == nObs + 7 || m_iObs == nObs + 12;
		m_bStance = m_iObs == nObs + 7 || m_iObs == nObs + 12;
		m_bHit = m_iObs == nObs + 12;
		if ((m_iObs != nObs && !m_bSlope) || m_iAct != ndof + 6 || m_aMu.Count() != m_iObs || m_aSd.Count() != m_iObs || m_aIn.Count() == 0
			|| m_aIn[0] != m_iObs || m_aOut[m_aOut.Count() - 1] != m_iAct || m_iFootL < 0 || m_iFootR < 0 || m_iHandL < 0 || m_iHandR < 0)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][fs] AMP policy does not fit this body: obs %1 (body %2), act %3 (body %4)", m_iObs, nObs, m_iAct, ndof + 6), LogLevel.ERROR);
			return false;
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][fs] AMP policy loaded: %1 inputs, %2 outputs, %3 layers, decides every %4 steps", m_iObs, m_iAct, m_aW.Count(), m_iSub), LogLevel.WARNING);
		return true;
	}

	//! a HIT on him (ARAG_RagdollEntity.ApplyHit): the net's hit inputs, and the shove goal 0.15 s later
	void OnHit(ARAG_FsRagdoll fs, int link, vector pointW, bool upperChest, float age = 0)
	{
		m_fHitAge = age;
		m_bHitUpper = upperChest;
		m_iHitLink = link;
		if (link >= 0 && link < fs.m_aL.Count())
		{
			ARAG_FsLink l = fs.m_aL[link];
			m_vHitLoc = ARAG_FsRagdoll.MtV(l.m_R, pointW - fs.m_vOrigin - l.m_vP);
		}
		m_fShPend = Math.Max(0.15 - age, 0);
	}

	//! the goal NOW: his own, plus a shove's motion easing back out
	vector GoalNow()
	{
		if (m_fShT < SHOVE_T)
			return m_vGoalW + m_vShD * (1 - m_fShT / SHOVE_T);
		return m_vGoalW;
	}

	protected void UpdateShove(ARAG_FsRagdoll fs, float dt)
	{
		ARAG_FsLink root = fs.m_aL[0];
		vector v = ARAG_FsRagdoll.MV(root.m_R, root.m_vQdL);
		v[1] = 0;
		if (m_fShPend >= 0)
		{
			m_fShPend -= dt;
			if (m_fShPend < 0)
			{
				m_vShD = v - m_vGoalW;
				m_vShD[1] = 0;
				m_fShT = 0;
			}
			return;
		}
		vector ge = GoalNow();
		if (vector.Distance(v, ge) > SHOVE_TRIG && v.Length() > ge.Length() + 0.3)
		{
			m_fShHold += dt;
			if (m_fShHold > SHOVE_HOLD)
			{
				m_vShD = v - m_vGoalW;
				m_vShD[1] = 0;
				m_fShT = 0;
				m_fShHold = 0;
			}
		}
		else
			m_fShHold = 0;
	}

	//! a goal given in his CURRENT heading frame (right, forward) in m/s; stored in the world
	void SetGoalHeading(ARAG_FsRagdoll fs, float right, float fwd)
	{
		vector Hd[3];
		Heading(fs, Hd);
		m_vGoalW = Hd[0] * right + Hd[2] * fwd;
	}

	protected void Heading(ARAG_FsRagdoll fs, out vector Hd[3])
	{
		int li = 0;
		if (m_sFaceLink.Length() > 0)
		{
			li = fs.Find(m_sFaceLink);
			if (li < 0)
				li = 0;
		}
		vector f = ARAG_FsRagdoll.MV(fs.m_aL[li].m_R, m_vFaceLoc);
		float fx = f[0];
		float fz = f[2];
		float n = Math.Sqrt(fx * fx + fz * fz);
		if (n < 1e-6)
		{
			fx = 0;
			fz = 1;
			n = 1;
		}
		fx = fx / n;
		fz = fz / n;
		Hd[0] = Vector(fz, 0, -fx);
		Hd[1] = vector.Up;
		Hd[2] = Vector(fx, 0, fz);
	}

	protected static void Push3(array<float> o, vector v)
	{
		o.Insert(v[0]);
		o.Insert(v[1]);
		o.Insert(v[2]);
	}

	//! before every physics step: decide every m_iSub steps, hold the targets in between
	void Act(ARAG_FsRagdoll fs)
	{
		if (m_bLimp)
			return;
		m_fHitAge += fs.m_fH;
		m_fShT += fs.m_fH;
		bool decide = (m_iStep % m_iSub) == 0;
		m_iStep++;
		if (!decide)
			return;
		UpdateShove(fs, fs.m_fH * m_iSub);
		if (m_fStrength <= 0.001)
		{
			GoLimp(fs);
			return;
		}
		if (m_bNetOff || m_fNetW <= 0.001)
		{
			// no net = a pure ragdoll (the fetal / kick poses are parked until they are reworked for our solver)
			m_fStrength = 0;
			GoLimp(fs);
			return;
		}
		ARAG_FsLink root = fs.m_aL[0];
		vector R0[3];
		ARAG_FsRagdoll.Copy3(root.m_R, R0);
		vector RT[3];
		ARAG_FsRagdoll.Transpose(R0, RT);
		vector Hd[3];
		Heading(fs, Hd);
		vector v = ARAG_FsRagdoll.MV(R0, root.m_vQdL);
		vector w = ARAG_FsRagdoll.MV(R0, root.m_vQd);
		array<float> o = {};
		vector rp = root.m_vP;
		// height above the ground RIGHT UNDER the pelvis (terrain), as training (fs_amp: height())
		o.Insert(rp[1] - fs.SupportY(rp));
		Push3(o, ARAG_FsRagdoll.MV(Hd, RT[1]));
		Push3(o, ARAG_FsRagdoll.MV(Hd, v));
		Push3(o, ARAG_FsRagdoll.MV(Hd, w));
		foreach (int bi : m_aBalls)
			Push3(o, ARAG_FsRagdoll.QLog(fs.m_aL[bi].m_Q));
		foreach (int hi : m_aHinges)
			o.Insert(fs.m_aL[hi].m_fAng);
		foreach (int bv : m_aBalls)
			Push3(o, fs.m_aL[bv].m_vQd * 0.1);
		foreach (int hv : m_aHinges)
		{
			vector qh = fs.m_aL[hv].m_vQd;
			o.Insert(qh[0] * 0.1);
		}
		Push3(o, ARAG_FsRagdoll.MV(Hd, fs.ComLocal(m_iFootL) - rp));
		Push3(o, ARAG_FsRagdoll.MV(Hd, fs.ComLocal(m_iFootR) - rp));
		Push3(o, ARAG_FsRagdoll.MV(Hd, fs.ComLocal(m_iHandL) - rp));
		Push3(o, ARAG_FsRagdoll.MV(Hd, fs.ComLocal(m_iHandR) - rp));
		float wgt = m_fMass * 9.81;
		o.Insert(fs.m_aL[m_iFootL].m_fFn / wgt);
		o.Insert(fs.m_aL[m_iFootR].m_fFn / wgt);
		vector gh = ARAG_FsRagdoll.MV(Hd, GoalNow());
		o.Insert(gh[0] / m_fVmax);
		o.Insert(gh[2] / m_fVmax);
		if (m_bSlope)
		{
			// SLOPE: the terrain's gradient under him (rise per m) along his right / forward
			float e = 0.5;
			float gxs = (fs.SupportY(rp + Vector(e, 0, 0)) - fs.SupportY(rp - Vector(e, 0, 0))) / (2 * e);
			float gzs = (fs.SupportY(rp + Vector(0, 0, e)) - fs.SupportY(rp - Vector(0, 0, e))) / (2 * e);
			vector gs = ARAG_FsRagdoll.MV(Hd, Vector(gxs, 0, gzs));
			o.Insert(gs[0]);
			o.Insert(gs[2]);
		}
		if (m_bWeapon)
		{
			for (int wt = 0; wt < 3; wt++)
			{
				float hot = 0;
				if (wt == m_iWeapon)
					hot = 1;
				o.Insert(hot);
			}
			o.Insert(m_fWeaponKg / 8.0);
		}
		if (m_bStance)
			o.Insert(m_fStance);
		if (m_bHit)
		{
			float dec = 0;
			if (m_fHitAge < 3)
				dec = Math.Pow(2.718281828, -m_fHitAge / 0.5);
			o.Insert(dec);
			vector wl = vector.Zero;
			float up = 0;
			if (dec > 0 && m_bHitUpper && m_iHitLink >= 0)
			{
				up = 1;
				ARAG_FsLink hl = fs.m_aL[m_iHitLink];
				wl = ARAG_FsRagdoll.MV(Hd, hl.m_vP + ARAG_FsRagdoll.MV(hl.m_R, m_vHitLoc) - rp);
			}
			o.Insert(up);
			Push3(o, wl);
		}
		// the net: normalised inputs (clipped +-5), tanh hidden layers, linear output
		array<float> x = {};
		for (int i = 0; i < m_iObs; i++)
			x.Insert(Math.Clamp((o[i] - m_aMu[i]) / m_aSd[i], -5, 5));
		int nl = m_aW.Count();
		for (int l = 0; l < nl; l++)
		{
			array<float> W = m_aW[l];
			array<float> B = m_aB[l];
			int nin = m_aIn[l];
			int nout = m_aOut[l];
			array<float> y = {};
			for (int r = 0; r < nout; r++)
			{
				float s = B[r];
				int base = r * nin;
				for (int c = 0; c < nin; c++)
					s += W[base + c] * x[c];
				if (l < nl - 1)
				{
					// tanh
					float e2 = Math.Pow(2.718281828, 2 * Math.Clamp(s, -15, 15));
					s = (e2 - 1) / (e2 + 1);
				}
				y.Insert(s);
			}
			x = y;
		}
		ApplyPose(fs, x);
		if (m_Overlay && m_fOverlayW > 0.001)
			m_Overlay.Blend(fs, m_fOverlayW, fs.m_fH * m_iSub);
	}

	//! FLOPPED: no muscles at all (joint damping only) - nothing to decide from now on
	protected void GoLimp(ARAG_FsRagdoll fs)
	{
		foreach (ARAG_FsLink lz : fs.m_aL)
		{
			if (lz.m_iType == 0)
				continue;
			lz.m_vKpv = vector.Zero;
			lz.m_vKdv = vector.Zero;
		}
		m_bLimp = true;
	}

	//! the targets: the net's (x, null = none) blended toward the pose by (1 - m_fNetW); gains x m_fStrength
	protected void ApplyPose(ARAG_FsRagdoll fs, array<float> x)
	{
		BuildPose();
		int ndof = 3 * m_aBalls.Count() + m_aHinges.Count();
		float wn = m_fNetW;
		if (!x)
			wn = 0;
		float wp = 1 - wn;
		// the pose holds at this stiffness (of each joint's max) before the strength scale
		float poseStiff = 0.6;
		if (m_iPose == 1)
			poseStiff = 1.0;
		if (x)
		{
			m_aNetB.Clear();
			m_aNetH.Clear();
			m_aNetS.Clear();
			int k0 = 0;
			foreach (int jb0 : m_aBalls)
			{
				m_aNetB.Insert(Vector(Math.Clamp(x[k0], -1, 1), Math.Clamp(x[k0 + 1], -1, 1), Math.Clamp(x[k0 + 2], -1, 1)) * m_fBallR);
				k0 += 3;
			}
			foreach (int jh0 : m_aHinges)
			{
				m_aNetH.Insert(Math.Clamp(x[k0], -1, 1) * m_fHingeR);
				k0 += 1;
			}
			for (int g0 = 0; g0 < 6; g0++)
				m_aNetS.Insert(Math.Clamp(m_fTone + (1 - m_fTone) * Math.Clamp(x[ndof + g0], -1, 1), 0.05, 1));
		}
		array<float> stiff = {};
		for (int g = 0; g < 6; g++)
		{
			float sn = poseStiff;
			if (x)
				sn = m_aNetS[g];
			stiff.Insert((sn * wn + poseStiff * wp) * m_fStrength);
		}
		int bi = 0;
		foreach (int jb : m_aBalls)
		{
			ARAG_FsLink lb = fs.m_aL[jb];
			vector rv = m_aPoseB[bi];
			if (x)
				rv = m_aNetB[bi] * wn + m_aPoseB[bi] * wp;
			bi++;
			float th = rv.Length();
			if (th < 1e-9)
			{
				lb.m_Qt[0] = 1;
				lb.m_Qt[1] = 0;
				lb.m_Qt[2] = 0;
				lb.m_Qt[3] = 0;
			}
			else
			{
				vector ax = rv / th;
				float sh = Math.Sin(th * 0.5);
				lb.m_Qt[0] = Math.Cos(th * 0.5);
				lb.m_Qt[1] = sh * ax[0];
				lb.m_Qt[2] = sh * ax[1];
				lb.m_Qt[3] = sh * ax[2];
			}
			float kpb = m_aKmax[jb] * stiff[m_aGroup[jb]];
			lb.m_vKpv = Vector(kpb, kpb, kpb);
			lb.m_vKdv = Vector(0.08 * kpb + 2, 0.08 * kpb + 2, 0.08 * kpb + 2);
		}
		int hi2 = 0;
		foreach (int jh : m_aHinges)
		{
			ARAG_FsLink lh = fs.m_aL[jh];
			float at = m_aPoseH[hi2];
			if (x)
				at = m_aNetH[hi2] * wn + m_aPoseH[hi2] * wp;
			hi2++;
			lh.m_fAngT = at;
			float kph = m_aKmax[jh] * stiff[m_aGroup[jh]];
			lh.m_vKpv = Vector(kph, kph, kph);
			lh.m_vKdv = Vector(0.08 * kph + 2, 0.08 * kph + 2, 0.08 * kph + 2);
		}
	}

	//! FETAL (curled: hips and knees flexed, spine and neck forward, elbows bent, arms in) or KICK (a spinal
	//! jerk: back arched, legs straight). Joint signs measured from the crouch clip: hip flexion -x, knee +,
	//! elbow -, spine flexion +x, arm forward -x
	protected void BuildPose()
	{
		if (m_iPoseBuilt == m_iPose)
			return;
		m_iPoseBuilt = m_iPose;
		m_aPoseB.Clear();
		m_aPoseH.Clear();
		foreach (int pb : m_aBalls)
			m_aPoseB.Insert(PoseBall(m_aLinkNames[pb], m_iPose));
		foreach (int ph : m_aHinges)
			m_aPoseH.Insert(PoseHinge(m_aLinkNames[ph], m_iPose));
	}

	protected static vector PoseBall(string n, int pose)
	{
		if (pose == 1)
		{
			if (n == "spineLow" || n == "spineHigh")
				return Vector(-0.25, 0, 0);
			if (n == "neck")
				return Vector(-0.35, 0, 0);
			if (n.StartsWith("thigh"))
				return Vector(0.25, 0, 0);
			if (n.StartsWith("upperArm"))
				return Vector(-0.4, 0, 0);
			return vector.Zero;
		}
		if (n == "spineLow" || n == "spineHigh")
			return Vector(0.45, 0, 0);
		if (n == "chest")
			return Vector(0.3, 0, 0);
		if (n == "neck")
			return Vector(0.5, 0, 0);
		if (n.StartsWith("thigh"))
			return Vector(-1.5, 0, 0);
		if (n.StartsWith("upperArm"))
			return Vector(-0.9, 0, 0);
		return vector.Zero;
	}

	protected static float PoseHinge(string n, int pose)
	{
		if (pose == 1)
		{
			if (n.StartsWith("foot"))
				return 0.3;
			return 0;
		}
		if (n.StartsWith("shin"))
			return 1.8;
		if (n.StartsWith("foreArm"))
			return -1.7;
		if (n.StartsWith("foot"))
			return -0.3;
		return 0;
	}
}
