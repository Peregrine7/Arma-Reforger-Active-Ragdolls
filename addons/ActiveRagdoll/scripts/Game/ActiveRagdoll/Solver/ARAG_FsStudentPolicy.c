//------------------------------------------------------------------------------------------------
//! The COMMAND-ONLY STUDENT (ARAG_JitterLab/fs_student.py): a net that needs no clip, only what the game has.
//! Same inputs, same outputs as the trainer (fs_student.StudentEnv.obs / step), line for line:
//!   inputs: pelvis height above the ground under it; in the CHARACTER frame G (the game soldier's heading, rows
//!   right / up / forward): pelvis up axis, pelvis forward axis, pelvis velocity, pelvis spin; joint angles (3-axis
//!   joints as log-quaternions in link order, then hinges); joint speeds x 0.1; the COMMAND: the character's
//!   velocity in G (3) and turn rate (+ his stance m_fStance, 1 crouched, in walk+crouch nets); his centre-of-mass velocity in G and his facing's turn rate, both over the last
//!   decision; his facing vs the character's (sin, cos); foot loads / his weight (clamped 0..2); his last action.
//!   outputs: ABSOLUTE joint targets (3-axis: log-quaternion, hinges: angle) then 6 stiffness groups (legL legR spine
//!   head armL armR: kp = Kmax x clamp(tone + (1 - tone) s, 0.05, 1)). Hidden layers ELU, output linear.
//! It decides every `sub` physics steps (30 Hz); targets are held in between.
//! Everything around the net (fates, fading to a pose, limp, overlay, strength) is the AMP policy's: this class
//! replaces only the file, the inputs, the net and how its outputs become targets.
//! File: "fsstudent 1 obs .. act .. layers .. hidden_act elu sub .. tone .. face_link .. face_x/y/z .. ref ..", then
//! "balls ..", "hinges ..", "groups ..", "inputs ..", mean, std, per layer "layer <in> <out>" + <out> weight rows +
//! the bias row, then "check <raw inputs>" / "expect <outputs>": verified on load.
//! The character's command: m_vGoalW (velocity, world, m/s), m_fCharW (turn rate, rad/s) and the character's yaw
//! (SetCharacterYaw; else his own facing at the first decision), integrated by the turn rate.
//------------------------------------------------------------------------------------------------
class ARAG_FsStudentPolicy : ARAG_FsAmpPolicy
{
	float m_fCharW;			//!< the character's turn rate (rad/s, + = from forward toward his right... as atan2(x, z) grows)
	protected float m_fCharYaw;
	protected bool m_bCharYawSet;
	protected int m_iExperts;		//!< > 1: a mixture (fsstudent 2): net 0 = the gate, nets 1..K = the experts
	protected ref array<int> m_aNetStart = {};	//!< per net: its first layer in m_aW / m_aB / m_aIn / m_aOut
	protected ref array<int> m_aNetLen = {};	//!< per net: its layer count
	int m_iExpertA;				//!< the leading expert at the last decision (HUD / logs)
	float m_fExpertW;			//!< ...and its weight in the blend
	protected bool m_bStanceIn;		//!< the net has the stance input after the turn rate (walk+crouch nets on; m_fStance)
	protected string m_sRef = "";
	protected ref array<string> m_aBallNames = {};
	protected ref array<string> m_aHingeNames = {};
	protected ref array<float> m_aCheckX = {};
	protected ref array<float> m_aCheckY = {};
	// state between decisions (as fs_student: vcom / wyaw over the last decision, the last action)
	protected ref array<float> m_aPrev = {};
	protected bool m_bStarted;
	protected vector m_vCmPrev;
	protected float m_fYawPrev;
	protected vector m_vVcom;
	protected float m_fWyaw;
	protected int m_iFace = 0;
	// CORRECTED VELOCITY COMMAND (nets whose header has vcorr_k): the velocity input = the command + a correction
	// toward where the commands put him (his centre of mass at the take-over, moved by the command each decision):
	// k x (that - his centre of mass), horizontal, x d^2 / (d^2 + d0^2), low-passed over tau; the total's horizontal
	// speed capped at v_top. As fs_teacher.TrackEnv.after / vcmd.
	protected float m_fCorrK = 0;
	protected float m_fCorrD0 = 0.1;
	protected float m_fCorrTau = 0.3;
	protected float m_fVTop = 0;
	protected vector m_vPdes;		//!< where the commands put him (world)
	protected vector m_vCorr;		//!< the correction (world, low-passed)
	protected vector m_vGoalPrev;	//!< the command over the last decision
	// EVAL REPLAY (ARAG_FsReplay, game_eval.py): the training's commands fed decision by decision
	bool m_bFeed;				//!< on: the character's yaw is set each decision (not integrated), the path moves by m_vFeedPdesV
	vector m_vFeedPdesV;		//!< the commanded path's velocity this decision (world; the training's cmd_world_v)
	bool m_bFeedStart;			//!< on: the first decision's body velocity / turn rate are the training's (else the game's)
	vector m_vFeedVcom;
	float m_fFeedWyaw;
	bool m_bKeepIo;				//!< keep the last decision's inputs and outputs (m_aLastObs / m_aLastAct)
	ref array<float> m_aLastObs = {};
	ref array<float> m_aLastAct = {};

	protected static ref map<string, ref ARAG_FsStudentPolicy> s_mStuCache;
	protected static BaseWorld s_StuWorld;

	static bool IsStudentFile(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		f.ReadLine(line);
		f.Close();
		return line.StartsWith("fsstudent");
	}

	//! the character's heading (world yaw, atan2(x, z)) at the take-over
	void SetCharacterYaw(float yaw)
	{
		m_fCharYaw = yaw;
		m_bCharYawSet = true;
	}

	//! the character's heading the net works in (rad, atan2(x, z)) - the release tests steer by it
	float CharYaw()
	{
		return m_fCharYaw;
	}

	override bool Load(string path, ARAG_FsRagdoll fs)
	{
		BaseWorld cw = GetGame().GetWorld();
		if (!s_mStuCache || s_StuWorld != cw)
		{
			s_mStuCache = new map<string, ref ARAG_FsStudentPolicy>();
			s_StuWorld = cw;
		}
		ARAG_FsStudentPolicy c = s_mStuCache.Get(path);
		if (!c)
		{
			c = new ARAG_FsStudentPolicy();
			if (!c.ReadStudent(path))
			{
				ARAG_Log.V("[ActiveRagdoll][fs] student net did not load (format or self-check): " + path, LogLevel.ERROR);
				return false;
			}
			s_mStuCache.Set(path, c);
		}
		m_iObs = c.m_iObs;
		m_iAct = c.m_iAct;
		m_iSub = c.m_iSub;
		m_fTone = c.m_fTone;
		m_sFaceLink = c.m_sFaceLink;
		m_vFaceLoc = c.m_vFaceLoc;
		m_sRef = c.m_sRef;
		m_fCorrK = c.m_fCorrK;
		m_fCorrD0 = c.m_fCorrD0;
		m_fCorrTau = c.m_fCorrTau;
		m_fVTop = c.m_fVTop;
		m_aMu = c.m_aMu;
		m_aSd = c.m_aSd;
		m_aW = c.m_aW;
		m_aB = c.m_aB;
		m_aIn = c.m_aIn;
		m_aOut = c.m_aOut;
		m_iExperts = c.m_iExperts;
		m_aNetStart = c.m_aNetStart;
		m_aNetLen = c.m_aNetLen;
		m_aBallNames = c.m_aBallNames;
		m_aHingeNames = c.m_aHingeNames;
		return BindStudent(fs);
	}

	//! the file + its self-check (the net on the file's own input row must give the expected outputs)
	protected bool ReadStudent(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		f.ReadLine(line);
		array<string> hd = {};
		line.Split(" ", hd, true);
		if (hd.Count() < 2 || hd[0] != "fsstudent")
		{
			f.Close();
			return false;
		}
		int nLayers = 0;
		int nGate = 0;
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
			else if (k == "sub")
				m_iSub = Math.Max(v.ToInt(), 1);
			else if (k == "tone")
				m_fTone = v.ToFloat();
			else if (k == "face_link")
				m_sFaceLink = v;
			else if (k == "face_x")
				m_vFaceLoc = Vector(v.ToFloat(), m_vFaceLoc[1], m_vFaceLoc[2]);
			else if (k == "face_y")
				m_vFaceLoc = Vector(m_vFaceLoc[0], v.ToFloat(), m_vFaceLoc[2]);
			else if (k == "face_z")
				m_vFaceLoc = Vector(m_vFaceLoc[0], m_vFaceLoc[1], v.ToFloat());
			else if (k == "ref")
				m_sRef = v;
			else if (k == "experts")
				m_iExperts = v.ToInt();
			else if (k == "gate_layers")
				nGate = v.ToInt();
			else if (k == "vcorr_k")
				m_fCorrK = v.ToFloat();
			else if (k == "vcorr_d0")
				m_fCorrD0 = v.ToFloat();
			else if (k == "vcorr_tau")
				m_fCorrTau = v.ToFloat();
			else if (k == "v_top")
				m_fVTop = v.ToFloat();
		}
		// name lists, the input layout (for people), then the numbers
		while (true)
		{
			if (f.ReadLine(line) < 0)
			{
				f.Close();
				return false;
			}
			array<string> tk = {};
			line.Split(" ", tk, true);
			if (tk.Count() == 0)
				continue;
			if (tk[0] == "balls")
			{
				for (int b = 1; b < tk.Count(); b++)
					m_aBallNames.Insert(tk[b]);
			}
			else if (tk[0] == "hinges")
			{
				for (int h = 1; h < tk.Count(); h++)
					m_aHingeNames.Insert(tk[h]);
			}
			else if (tk[0] == "groups" || tk[0] == "inputs")
			{
			}
			else
				break;
		}
		ReadFloats(line, m_aMu);
		f.ReadLine(line);
		ReadFloats(line, m_aSd);
		bool okL = true;
		if (m_iExperts > 1)
		{
			// MIXTURE OF EXPERTS ("fsstudent 2"): "gate" + its layers, then "expert <k>" + its layers
			f.ReadLine(line);
			okL = line.Trim() == "gate" && ReadNet(f, nGate);
			for (int e = 0; okL && e < m_iExperts; e++)
			{
				f.ReadLine(line);
				okL = line.StartsWith("expert") && ReadNet(f, nLayers);
			}
		}
		else
			okL = ReadNet(f, nLayers);
		if (!okL)
		{
			f.Close();
			return false;
		}
		while (f.ReadLine(line) >= 0)
		{
			if (line.StartsWith("check "))
				ReadFloats(line.Substring(6, line.Length() - 6), m_aCheckX);
			else if (line.StartsWith("expect "))
				ReadFloats(line.Substring(7, line.Length() - 7), m_aCheckY);
		}
		f.Close();
		if (m_aMu.Count() != m_iObs || m_aSd.Count() != m_iObs || m_aIn.Count() == 0 || m_aIn[0] != m_iObs
			|| m_aOut[m_aOut.Count() - 1] != m_iAct)
			return false;
		// SELF-CHECK
		if (m_aCheckX.Count() == m_iObs && m_aCheckY.Count() == m_iAct)
		{
			array<float> y = Forward(m_aCheckX);
			float worst = 0;
			for (int c = 0; c < m_iAct; c++)
				worst = Math.Max(worst, Math.AbsFloat(y[c] - m_aCheckY[c]));
			if (worst > 1e-3)
			{
				ARAG_Log.V(string.Format("[ActiveRagdoll][fs] student net SELF-CHECK FAILED: max diff %1 vs Python", worst), LogLevel.ERROR);
				return false;
			}
			ARAG_Log.V(string.Format("[ActiveRagdoll][fs] student net self-check OK (max diff %1 vs Python)", worst), LogLevel.WARNING);
		}
		return true;
	}

	//! this body: the file's joints must be this model's (names, order); the reference model must be the net's
	protected bool BindStudent(ARAG_FsRagdoll fs)
	{
		if (!m_sRef.Contains("Sym"))
		{
			ARAG_Log.V("[ActiveRagdoll][fs] student net trained on " + m_sRef + " (the removed OLD reference model): retrain it on ARAG_FsRefSym.txt", LogLevel.ERROR);
			return false;
		}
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
		bool ok = m_aBalls.Count() == m_aBallNames.Count() && m_aHinges.Count() == m_aHingeNames.Count() && m_iFootL >= 0 && m_iFootR >= 0;
		for (int b = 0; ok && b < m_aBalls.Count(); b++)
			ok = m_aLinkNames[m_aBalls[b]] == m_aBallNames[b];
		for (int h = 0; ok && h < m_aHinges.Count(); h++)
			ok = m_aLinkNames[m_aHinges[h]] == m_aHingeNames[h];
		int ndof = 3 * m_aBalls.Count() + m_aHinges.Count();
		int nObs = 1 + 12 + 2 * ndof + 3 + 1 + 3 + 1 + 2 + 2 + m_iAct;
		m_bStanceIn = m_iObs == nObs + 1;
		if (m_bStanceIn)
			nObs++;
		if (!ok || m_iObs != nObs || m_iAct != ndof + 6)
		{
			ARAG_Log.V(string.Format("[ActiveRagdoll][fs] student net does not fit this body: obs %1 (body %2), act %3 (body %4)", m_iObs, nObs, m_iAct, ndof + 6), LogLevel.ERROR);
			return false;
		}
		m_iFace = 0;
		if (m_sFaceLink.Length() > 0)
			m_iFace = Math.Max(fs.Find(m_sFaceLink), 0);
		ARAG_Log.V(string.Format("[ActiveRagdoll][fs] student net loaded: %1 inputs, %2 outputs, %3 layers, %4 experts (top 2 blended), decides every %5 steps", m_iObs, m_iAct, m_aW.Count(), Math.Max(m_iExperts, 1), m_iSub), LogLevel.WARNING);
		return true;
	}

	//! one net's layers ("layer <in> <out>", <out> weight rows, the bias row) appended to m_aW..; its start / count
	protected bool ReadNet(FileHandle f, int n)
	{
		m_aNetStart.Insert(m_aW.Count());
		m_aNetLen.Insert(n);
		string line;
		for (int l = 0; l < n; l++)
		{
			f.ReadLine(line);
			array<string> lh = {};
			line.Split(" ", lh, true);
			if (lh.Count() < 3 || lh[0] != "layer")
				return false;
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
				return false;
			m_aW.Insert(W);
			m_aB.Insert(B);
			m_aIn.Insert(nin);
			m_aOut.Insert(nout);
		}
		return n > 0;
	}

	//! net k (its layers from m_aNetStart[k]) on the normalised input: ELU hidden layers, linear output
	protected array<float> RunNet(int k, array<float> xin)
	{
		array<float> x = xin;
		int l0 = m_aNetStart[k];
		int nl = m_aNetLen[k];
		for (int j = 0; j < nl; j++)
		{
			int l = l0 + j;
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
				if (j < nl - 1 && s < 0)
					s = Math.Pow(2.718281828, Math.Max(s, -30)) - 1;	// ELU
				y.Insert(s);
			}
			x = y;
		}
		return x;
	}

	//! normalised (clipped +-5) inputs -> the net; a MIXTURE: the gate's softmax, its top 2 experts only, their
	//! outputs blended by the 2 weights renormalised (fs_student.MoE) - the hand-over between experts is this blend
	protected array<float> Forward(array<float> o)
	{
		array<float> x = {};
		for (int i = 0; i < m_iObs; i++)
			x.Insert(Math.Clamp((o[i] - m_aMu[i]) / m_aSd[i], -5, 5));
		if (m_iExperts <= 1)
			return RunNet(0, x);
		array<float> g = RunNet(0, x);
		int a = 0;
		for (int k = 1; k < g.Count(); k++)
		{
			if (g[k] > g[a])
				a = k;
		}
		int b = -1;
		for (int k2 = 0; k2 < g.Count(); k2++)
		{
			if (k2 != a && (b < 0 || g[k2] > g[b]))
				b = k2;
		}
		// softmax over all, renormalised over the top 2 = softmax over those 2
		float wb = 1.0 / (1.0 + Math.Pow(2.718281828, Math.Max(g[a] - g[b], -30)));
		float wa = 1 - wb;
		m_iExpertA = a;
		m_fExpertW = wa;
		array<float> ya = RunNet(1 + a, x);
		array<float> yb = RunNet(1 + b, x);
		array<float> y = {};
		for (int c = 0; c < ya.Count(); c++)
			y.Insert(wa * ya[c] + wb * yb[c]);
		return y;
	}

	protected float FacingYaw(ARAG_FsRagdoll fs)
	{
		vector f = ARAG_FsRagdoll.MV(fs.m_aL[m_iFace].m_R, m_vFaceLoc);
		return Math.Atan2(f[0], f[2]);
	}

	protected static float Wrap(float a)
	{
		while (a > Math.PI)
			a -= 2 * Math.PI;
		while (a < -Math.PI)
			a += 2 * Math.PI;
		return a;
	}

	protected vector CentreOfMass(ARAG_FsRagdoll fs)
	{
		vector s = vector.Zero;
		for (int i = 0; i < fs.m_aL.Count(); i++)
			s = s + fs.ComLocal(i) * fs.m_aL[i].m_fMass;
		return s / m_fMass;
	}

	override void Act(ARAG_FsRagdoll fs)
	{
		if (m_bLimp)
			return;
		bool decide = (m_iStep % m_iSub) == 0;
		m_iStep++;
		if (!decide)
			return;
		if (m_fStrength <= 0.001 || m_bNetOff || m_fNetW <= 0.001)
		{
			m_fStrength = 0;
			GoLimp(fs);
			return;
		}
		float dt = fs.m_fH * m_iSub;
		// the link frames from his CURRENT state, as the training reads them: a Step leaves them a step old, and
		// before the first Step there are none (game_eval.py: 75 % -> 93 % on the student's own eval without this)
		fs.Kinematics();
		ARAG_FsLink root = fs.m_aL[0];
		vector R0[3];
		ARAG_FsRagdoll.Copy3(root.m_R, R0);
		vector RT[3];
		ARAG_FsRagdoll.Transpose(R0, RT);
		int ndof = 3 * m_aBalls.Count() + m_aHinges.Count();
		// his body velocity / facing turn rate over the last decision (the first: the root's own velocity)
		vector cm = CentreOfMass(fs);
		float yaw = FacingYaw(fs);
		if (!m_bStarted)
		{
			m_bStarted = true;
			if (!m_bCharYawSet)
				m_fCharYaw = yaw;
			m_vVcom = ARAG_FsRagdoll.MV(R0, root.m_vQdL);
			m_fWyaw = 0;
			if (m_bFeedStart)
			{
				m_vVcom = m_vFeedVcom;
				m_fWyaw = m_fFeedWyaw;
			}
			m_aPrev.Clear();
			foreach (int pb : m_aBalls)
			{
				vector lq = ARAG_FsRagdoll.QLog(fs.m_aL[pb].m_Q);
				m_aPrev.Insert(lq[0]);
				m_aPrev.Insert(lq[1]);
				m_aPrev.Insert(lq[2]);
			}
			foreach (int ph : m_aHinges)
				m_aPrev.Insert(fs.m_aL[ph].m_fAng);
			for (int g0 = 0; g0 < 6; g0++)
				m_aPrev.Insert(0);
			m_vPdes = cm;
			m_vCorr = vector.Zero;
		}
		else
		{
			m_vVcom = (cm - m_vCmPrev) / dt;
			m_fWyaw = Wrap(yaw - m_fYawPrev) / dt;
			if (!m_bFeed)
				m_fCharYaw = Wrap(m_fCharYaw + m_fCharW * dt);
			if (m_fCorrK > 0)
			{
				m_vPdes = m_vPdes + m_vGoalPrev * dt;
				vector e = m_vPdes - cm;
				e[1] = 0;
				float d2 = e.LengthSq();
				vector raw = e * (m_fCorrK * d2 / (d2 + m_fCorrD0 * m_fCorrD0));
				float al = dt / (m_fCorrTau + dt);
				m_vCorr = m_vCorr + (raw - m_vCorr) * al;
			}
		}
		m_vGoalPrev = m_vGoalW;
		if (m_bFeed)
			m_vGoalPrev = m_vFeedPdesV;
		vector vcmd = m_vGoalW;
		if (m_fCorrK > 0)
		{
			vcmd = m_vGoalW + m_vCorr;
			float hs = Math.Sqrt(vcmd[0] * vcmd[0] + vcmd[2] * vcmd[2]);
			if (m_fVTop > 0 && hs > m_fVTop)
			{
				float sc = m_fVTop / hs;
				vcmd = Vector(vcmd[0] * sc, vcmd[1], vcmd[2] * sc);
			}
		}
		m_vCmPrev = cm;
		m_fYawPrev = yaw;
		// the CHARACTER frame G (rows right / up / forward)
		float fx = Math.Sin(m_fCharYaw);
		float fz = Math.Cos(m_fCharYaw);
		vector G[3];
		G[0] = Vector(fz, 0, -fx);
		G[1] = vector.Up;
		G[2] = Vector(fx, 0, fz);
		array<float> o = {};
		vector rp = root.m_vP;
		o.Insert(rp[1] - fs.SupportY(rp));
		Push3(o, ARAG_FsRagdoll.MV(G, RT[1]));
		Push3(o, ARAG_FsRagdoll.MV(G, RT[2]));
		Push3(o, ARAG_FsRagdoll.MV(G, ARAG_FsRagdoll.MV(R0, root.m_vQdL)));
		Push3(o, ARAG_FsRagdoll.MV(G, ARAG_FsRagdoll.MV(R0, root.m_vQd)));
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
		Push3(o, ARAG_FsRagdoll.MV(G, vcmd));
		o.Insert(m_fCharW);
		if (m_bStanceIn)
			o.Insert(m_fStance);
		Push3(o, ARAG_FsRagdoll.MV(G, m_vVcom));
		o.Insert(m_fWyaw);
		float dpsi = Wrap(yaw - m_fCharYaw);
		o.Insert(Math.Sin(dpsi));
		o.Insert(Math.Cos(dpsi));
		float wgt = m_fMass * 9.81;
		o.Insert(Math.Clamp(fs.m_aL[m_iFootL].m_fFn / wgt, 0, 2));
		o.Insert(Math.Clamp(fs.m_aL[m_iFootR].m_fFn / wgt, 0, 2));
		foreach (float pa : m_aPrev)
			o.Insert(pa);
		array<float> x = Forward(o);
		for (int s = ndof; s < m_iAct; s++)
			x[s] = Math.Clamp(x[s], -1, 1);
		m_aPrev = x;
		if (m_bKeepIo)
		{
			m_aLastObs.Copy(o);
			m_aLastAct.Copy(x);
		}
		ApplyAbsolute(fs, x);
		if (m_Overlay && m_fOverlayW > 0.001)
			m_Overlay.Blend(fs, m_fOverlayW, dt);
	}

	//! absolute targets (blended toward the fate pose by 1 - m_fNetW), gains x m_fStrength
	protected void ApplyAbsolute(ARAG_FsRagdoll fs, array<float> x)
	{
		BuildPose();
		int ndof = 3 * m_aBalls.Count() + m_aHinges.Count();
		float wn = m_fNetW;
		float wp = 1 - wn;
		float poseStiff = 0.6;
		if (m_iPose == 1)
			poseStiff = 1.0;
		array<float> stiff = {};
		for (int g = 0; g < 6; g++)
		{
			float sn = Math.Clamp(m_fTone + (1 - m_fTone) * x[ndof + g], 0.05, 1);
			stiff.Insert((sn * wn + poseStiff * wp) * m_fStrength);
		}
		int k = 0;
		int bi = 0;
		foreach (int jb : m_aBalls)
		{
			ARAG_FsLink lb = fs.m_aL[jb];
			vector rv = Vector(x[k], x[k + 1], x[k + 2]) * wn + m_aPoseB[bi] * wp;
			k += 3;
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
			lh.m_fAngT = x[k] * wn + m_aPoseH[hi2] * wp;
			k++;
			hi2++;
			float kph = m_aKmax[jh] * stiff[m_aGroup[jh]];
			lh.m_vKpv = Vector(kph, kph, kph);
			lh.m_vKdv = Vector(0.08 * kph + 2, 0.08 * kph + 2, 0.08 * kph + 2);
		}
	}
}
