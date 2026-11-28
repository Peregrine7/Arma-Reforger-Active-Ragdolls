//------------------------------------------------------------------------------------------------
//! The BALANCE POLICY on our Featherstone ragdoll - the Enforce twin of ARAG_JitterLab/fs_train.py (observe /
//! apply_action), line for line, so a policy trained in Python acts the same here.
//!
//! MUSCLES in joint space: per joint a TARGET (offset from the take-over pose: +-0.5 rad per axis on the 3-axis
//! joints, +-0.7 rad on hinges) and per muscle group a STIFFNESS (5..100 % of the joint's max), tracked by the
//! solver implicitly, capped at the joint's max torque.
//! File (fs_export_policy.py): "fspolicy n_obs n_act", then mu, sd, and n_act rows of M.
//------------------------------------------------------------------------------------------------
class ARAG_FsPolicy
{
	static const float BALL_RANGE = 0.5;
	static const float HINGE_RANGE = 0.7;

	int m_iObs;
	int m_iAct;
	protected ref array<float> m_aMu = {};
	protected ref array<float> m_aSd = {};
	protected ref array<float> m_aM = {};
	protected ref array<int> m_aJoints = {};	//!< link indices of the joints, link order (= fs_train Body.joints)
	protected ref array<int> m_aGroup = {};		//!< per joint: its muscle group
	protected ref array<float> m_aKmax = {};
	protected int m_iNdof;
	protected int m_iFootL = -1;
	protected int m_iFootR = -1;
	protected int m_iChest;
	protected float m_fMass;
	protected vector m_vPrevCom;
	protected bool m_bPrev;
	protected ref array<float> m_aObs = {};

	protected static float Kmax(string n)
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

	protected static float Tmax(string n)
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

	//! the muscle group a joint belongs to (fs_train GROUPS)
	protected static string GroupName(string n)
	{
		if (n == "thighL" || n == "shinL" || n == "footL")
			return "legL";
		if (n == "thighR" || n == "shinR" || n == "footR")
			return "legR";
		if (n == "spineLow" || n == "spineHigh" || n == "chest")
			return "spine";
		if (n == "neck" || n == "head")
			return "head";
		if (n == "clavicleL" || n == "upperArmL" || n == "foreArmL" || n == "handL")
			return "armL";
		return "armR";
	}

	protected static void ReadFloats(string line, array<float> outArr)
	{
		array<string> tok = {};
		line.Split(" ", tok, true);
		foreach (string t : tok)
			outArr.Insert(t.ToFloat());
	}

	bool Load(string path, ARAG_FsRagdoll fs)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		f.ReadLine(line);
		array<string> hd = {};
		line.Split(" ", hd, true);
		if (hd.Count() < 3 || hd[0] != "fspolicy")
		{
			f.Close();
			return false;
		}
		m_iObs = hd[1].ToInt();
		m_iAct = hd[2].ToInt();
		// which joints the policy CONTROLS (link order) and its stiffness groups
		array<string> ctrl = {};
		array<string> groups = {};
		f.ReadLine(line);
		line.Split(" ", ctrl, true);
		if (ctrl.Count() > 0 && ctrl[0] == "joints")
			ctrl.Remove(0);
		f.ReadLine(line);
		line.Split(" ", groups, true);
		if (groups.Count() > 0 && groups[0] == "groups")
			groups.Remove(0);
		f.ReadLine(line);
		ReadFloats(line, m_aMu);
		f.ReadLine(line);
		ReadFloats(line, m_aSd);
		for (int r = 0; r < m_iAct; r++)
		{
			if (f.ReadLine(line) < 0)
				break;
			ReadFloats(line, m_aM);
		}
		f.Close();
		// this body's joints (link order), groups, strengths
		m_iNdof = 0;
		m_fMass = 0;
		for (int i = 0; i < fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = fs.m_aL[i];
			m_fMass += l.m_fMass;
			if (l.m_sName == "footL")
				m_iFootL = i;
			if (l.m_sName == "footR")
				m_iFootR = i;
			if (l.m_sName == "chest")
				m_iChest = i;
			if (l.m_iType == 0)
				continue;
			l.m_fTmax = Tmax(l.m_sName);
			l.m_bVecGains = true;
			if (ctrl.Find(l.m_sName) < 0)
			{
				// not controlled: hold the take-over pose at full stiffness
				float km = Kmax(l.m_sName);
				l.m_vKpv = Vector(km, km, km);
				l.m_vKdv = Vector(0.08 * km + 2, 0.08 * km + 2, 0.08 * km + 2);
				l.m_Qt[0] = 1;
				l.m_Qt[1] = 0;
				l.m_Qt[2] = 0;
				l.m_Qt[3] = 0;
				l.m_fAngT = 0;
				continue;
			}
			m_aJoints.Insert(i);
			m_aGroup.Insert(Math.Max(groups.Find(GroupName(l.m_sName)), 0));
			m_aKmax.Insert(Kmax(l.m_sName));
			if (l.m_iType == 1)
				m_iNdof += 3;
			else
				m_iNdof += 1;
		}
		int nObs = 17 + 2 * m_iNdof;
		if (m_aJoints.Count() != ctrl.Count() || m_iObs != nObs || m_iAct != m_iNdof + groups.Count() || m_aMu.Count() != m_iObs || m_aSd.Count() != m_iObs || m_aM.Count() != m_iObs * m_iAct || m_iFootL < 0 || m_iFootR < 0)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][fs] policy does not fit this body: obs %1 (body %2), act %3 (body %4), M %5", m_iObs, nObs, m_iAct, m_iNdof + groups.Count(), m_aM.Count()), LogLevel.ERROR);
			return false;
		}
		ARAG_Log.V(string.Format("[ActiveRagdoll][fs] balance policy loaded: %1 inputs, %2 outputs (%3 joint DOF on %4 joints, %5 stiffness groups)", m_iObs, m_iAct, m_iNdof, ctrl.Count(), groups.Count()), LogLevel.WARNING);
		return true;
	}

	protected void Push3(vector v)
	{
		m_aObs.Insert(v[0]);
		m_aObs.Insert(v[1]);
		m_aObs.Insert(v[2]);
	}

	//! fs_train.observe + apply_action, before each step
	void Act(ARAG_FsRagdoll fs)
	{
		ARAG_FsLink root = fs.m_aL[0];
		vector R0[3];
		ARAG_FsRagdoll.Copy3(root.m_R, R0);
		vector RT[3];
		ARAG_FsRagdoll.Transpose(R0, RT);		// rows of RT = the root's axes in the world
		vector f = RT[2];
		f[1] = 0;
		if (f.Length() < 1e-6)
			f = vector.Forward;
		f.Normalize();
		vector r = ARAG_FsRagdoll.Cr(vector.Up, f);
		vector Hd[3];
		Hd[0] = r;
		Hd[1] = vector.Up;
		Hd[2] = f;
		// centre of mass, the feet's midpoint
		vector com = vector.Zero;
		for (int i = 0; i < fs.m_aL.Count(); i++)
			com = com + fs.ComLocal(i) * fs.m_aL[i].m_fMass;
		com = com / m_fMass;
		vector mid = (fs.ComLocal(m_iFootL) + fs.ComLocal(m_iFootR)) * 0.5;
		vector comv = vector.Zero;
		if (m_bPrev)
			comv = (com - m_vPrevCom) / fs.m_fH;
		m_vPrevCom = com;
		m_bPrev = true;
		vector up = RT[1];
		vector CT[3];
		ARAG_FsRagdoll.Transpose(fs.m_aL[m_iChest].m_R, CT);
		vector cup = CT[1];
		vector w = ARAG_FsRagdoll.MV(R0, root.m_vQd);
		float wgt = m_fMass * 9.81;
		m_aObs.Clear();
		Push3(ARAG_FsRagdoll.MV(Hd, up));
		Push3(ARAG_FsRagdoll.MV(Hd, w));
		Push3(ARAG_FsRagdoll.MV(Hd, com - mid));
		Push3(ARAG_FsRagdoll.MV(Hd, comv));
		Push3(ARAG_FsRagdoll.MV(Hd, cup));
		m_aObs.Insert(fs.m_aL[m_iFootL].m_fFn / wgt);
		m_aObs.Insert(fs.m_aL[m_iFootR].m_fFn / wgt);
		foreach (int ji : m_aJoints)
		{
			ARAG_FsLink lj = fs.m_aL[ji];
			if (lj.m_iType == 1)
				Push3(ARAG_FsRagdoll.QLog(lj.m_Q));
			else
				m_aObs.Insert(lj.m_fAng);
		}
		foreach (int jv : m_aJoints)
		{
			ARAG_FsLink lv = fs.m_aL[jv];
			if (lv.m_iType == 1)
				Push3(lv.m_vQd);
			else
				m_aObs.Insert(lv.m_vQd[0]);
		}
		// a = clip(M (obs - mu) / sd)
		array<float> z = {};
		for (int o = 0; o < m_iObs; o++)
			z.Insert(Math.Clamp((m_aObs[o] - m_aMu[o]) / m_aSd[o], -5, 5));	// fs_train CLIP
		array<float> a = {};
		for (int k = 0; k < m_iAct; k++)
		{
			float sum = 0;
			int base = k * m_iObs;
			for (int o2 = 0; o2 < m_iObs; o2++)
				sum += m_aM[base + o2] * z[o2];
			a.Insert(Math.Clamp(sum, -1, 1));
		}
		// targets + stiffness
		int ka = 0;
		for (int j = 0; j < m_aJoints.Count(); j++)
		{
			ARAG_FsLink lk = fs.m_aL[m_aJoints[j]];
			// stiffness: 0 output = 30 % tone, +1 = full, down to 5 % (fs_train TONE)
			float frac = Math.Clamp(0.3 + 0.7 * a[m_iNdof + m_aGroup[j]], 0.05, 1);
			float kp = m_aKmax[j] * frac;
			float kd = 0.08 * kp + 2;
			lk.m_vKpv = Vector(kp, kp, kp);
			lk.m_vKdv = Vector(kd, kd, kd);
			if (lk.m_iType == 1)
			{
				vector rv = Vector(a[ka], a[ka + 1], a[ka + 2]) * BALL_RANGE;
				ka += 3;
				float th = rv.Length();
				if (th < 1e-9)
				{
					lk.m_Qt[0] = 1;
					lk.m_Qt[1] = 0;
					lk.m_Qt[2] = 0;
					lk.m_Qt[3] = 0;
				}
				else
				{
					vector ax = rv / th;
					float sh = Math.Sin(th * 0.5);
					lk.m_Qt[0] = Math.Cos(th * 0.5);
					lk.m_Qt[1] = sh * ax[0];
					lk.m_Qt[2] = sh * ax[1];
					lk.m_Qt[3] = sh * ax[2];
				}
			}
			else
			{
				lk.m_fAngT = a[ka] * HINGE_RANGE;
				ka += 1;
			}
		}
	}
}
