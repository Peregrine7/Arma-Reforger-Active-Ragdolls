//------------------------------------------------------------------------------------------------
//! BALANCE NET: a small RECURRENT neural net (leaky-integrator neurons, as in the evolved CPG walkers
//! Euphoria grew out of) that drives EVERY MUSCLE, on top of the balance reflex used as a gated GUIDE.
//!
//! Each frame (net at NET_HZ):  h <- h + (dt / tau) * (tanh(W_in x + W_rec h) - h)   y = tanh(W_out [h, 1])
//!   x (OBS = 85): COM vs feet (3), COM velocity (3), pelvis up (3), chest up (3), pelvis spin (3),
//!                 foot contacts (2), 29 joint angles (sensed), head up (3), head spin (3), chest spin (3),
//!                 29 joint SPEEDS (the same joint inputs' change per net step), bias.
//!                 The net only gets the LIVE ones: on 11 bodies the clavicle / wrist / ankle angles and speeds
//!                 (no such joints) are dropped - 69 inputs (s_iObs; 85 on 20 bodies). The head is sensed directly: balance needs it, and later behaviours (look at,
//!                 point to) will be trained on top of this net through it.
//!                 INPUT NORMALISATION (as in ARS v2): each input is centred and scaled by its running mean
//!                 and spread over everything the training soldiers have seen; the stats are saved with the net.
//!   y: ONE OUTPUT PER MUSCLE of this body (20 bodies: 60, 11 bodies: 50) - its activation, 0..1:
//!      a = 0.5 + 0.5 tanh(z). A fresh net's output biases start each muscle at its resting tone; from there the
//!      net sets every muscle anywhere in 0..1. (Strength-level and leg-release outputs are gone.)
//!     levels:   trunk, neck, arm L, arm R, leg L, leg R - how hard the muscles servo toward the pose (+- 0.5)
//!     release:  leg L, leg R - frees that leg from its stance springs (so the net can step by itself)
//!     muscles:  every muscle's direct contraction (30 per side), a = tone + 0.5 y. The resting TONE has the
//!               anti-gravity muscles on, so even a fresh net holds the knees and hips straight.
//!   ONE way to move a joint: through its muscles. (Joint-target outputs were dropped: two overlapping ways to
//!   move the same joint made the search harder.)
//!   Neurons' time constants spread 0.04 .. ~1 s: fast reflexes to slow rhythms (stepping) are in reach.
//!
//! The REFLEX (ARAG_BalanceReflex, gains 0..18) still runs underneath, each strategy scaled by a learned
//! GATE (ankle, hip, spine, arms, step): training can turn a reflex that hurts down to nothing.
//!
//! Parameters (one vector, trained by ARAG_BalanceTrainer): [19 reflex gains][5 gates][W_in][W_rec][W_out]
//------------------------------------------------------------------------------------------------
class ARAG_BalanceNet : ARAG_BalanceReflex
{

	//! Where this body's + layout's net is saved (each pair learns separately; layout 0 keeps the old names)
	static string Path()
	{
		InitLayout();
		string body = "20body";
		if (ARAG_RagdollSettings.s_bSimpleBody)
			body = "11body";
		if (ARAG_RagdollSettings.s_bSimpleBody && ARAG_RagdollSettings.s_bSprungAnkles)
			body = "11bodyAnkleMuscles";	// (11bodyAnkles: the all-spring ankle, no ankle outputs)
		return "$profile:ARAG_BalanceNet8_" + body + "_" + LayoutName() + ".txt";	// 8: + joint speeds, dead inputs dropped
	}

	// LAYOUTS: hidden layers in order, R = recurrent (leaky, memory / rhythm), F = feed-forward (tanh)
	static bool s_bPoseServo;				//!< muscles also servo toward the Standing pose (off = net only)
	static int s_iLayout = 3;				//!< chosen layout (3 = as the test director); 0 = the original single recurrent layer
	protected static int s_iLayoutBuilt = -1;

	static float Gaussian()
	{
		float u1 = Math.Max(Math.RandomFloat01(), 0.000001);
		float u2 = Math.RandomFloat01();
		return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(Math.PI2 * u2);
	}
	protected static ref array<int> s_aLayerSize;
	protected static ref array<bool> s_aLayerRec;
	static const int MAX_UNITS = 64;		//!< all hidden units together
	static const int MAX_LAYER = 24;
	static const float TAU_LAYER = 3;		//!< each further recurrent layer's neurons this much slower

	static string LayoutName()
	{
		InitLayout();
		string s = "";
		for (int i = 0; i < s_aLayerSize.Count(); i++)
		{
			if (i > 0)
				s += "-";
			if (s_aLayerRec[i])
				s += "R";
			else
				s += "F";
			s += s_aLayerSize[i].ToString();
		}
		return s;
	}

	protected static void AddLayer(int size, bool rec)
	{
		s_aLayerSize.Insert(size);
		s_aLayerRec.Insert(rec);
	}

	static void InitLayout()
	{
		if (s_aLayerSize && s_iLayoutBuilt == s_iLayout)
			return;
		s_aLayerSize = {};
		s_aLayerRec = {};
		s_iLayoutBuilt = s_iLayout;
		if (s_iLayout == 1)
		{
			AddLayer(12, true);		// R12-F16: memory, then a layer combining it
			AddLayer(16, false);
		}
		else if (s_iLayout == 2)
		{
			AddLayer(16, true);		// R16-F16: a wider memory, then a combining layer
			AddLayer(16, false);
		}
		else if (s_iLayout == 3)
		{
			AddLayer(8, true);		// R8-R8: fast recurrent layer feeding a slower one
			AddLayer(8, true);
		}
		else if (s_iLayout == 4)
		{
			AddLayer(16, false);	// F16-R12: features first, then memory
			AddLayer(12, true);
		}
		else
			AddLayer(12, true);		// R12: the original
	}

	static int s_iObs;							//!< inputs the net actually gets (this body's live ones, bias last)
	protected static ref array<int> s_aLive;	//!< per net input: its slot in the full OBS vector (ascending)
	protected static int s_iInputsFor = -1;

	//! This body's live inputs: everything except joint angles / speeds of joints the body doesn't have
	static void InitInputs()
	{
		int forBody = 0;
		if (ARAG_RagdollSettings.s_bSimpleBody)
			forBody = 1;
		if (ARAG_RagdollSettings.s_bSimpleBody && ARAG_RagdollSettings.s_bSprungAnkles)
			forBody = 2;
		if (s_aLive && s_iInputsFor == forBody)
			return;
		InitTable();
		s_iInputsFor = forBody;
		s_aLive = {};
		array<string> has11 = {"spineLow", "neck", "shoulderL", "shoulderR", "elbowL", "elbowR", "hipL", "hipR", "kneeL", "kneeR"};
		// sprung ankles: the net SENSES the ankles (angle + speed) though no muscle drives them
		if (forBody == 2)
		{
			has11.Insert("ankleL");
			has11.Insert("ankleR");
		}
		array<bool> cmdLive = {};
		for (int c = 0; c < SENSED; c++)
			cmdLive.Insert(forBody == 0);
		for (int e = 0; e < s_aEntJoint.Count(); e++)
		{
			if (has11.Find(s_aEntJoint[e]) >= 0)
				cmdLive[s_aEntCmd[e]] = true;
		}
		for (int i = 0; i < OBS; i++)
		{
			bool live = true;
			if (i >= 17 && i < 17 + SENSED)
				live = cmdLive[i - 17];
			else if (i >= OBS_RATE && i < OBS_RATE + SENSED)
				live = cmdLive[i - OBS_RATE];
			if (live)
				s_aLive.Insert(i);
		}
		s_iObs = s_aLive.Count();
	}

	//! Inputs to layer l (layer 0: the observations, bias included; later layers: the previous layer + a bias)
	protected static int LayerIn(int l)
	{
		if (l == 0)
		{
			InitInputs();
			return s_iObs;
		}
		return s_aLayerSize[l - 1] + 1;
	}

	protected static int LayerParams(int l)
	{
		int nl = s_aLayerSize[l];
		int c = nl * LayerIn(l);
		if (s_aLayerRec[l])
			c += nl * nl;
		return c;
	}

	protected static int LastSize()
	{
		return s_aLayerSize[s_aLayerSize.Count() - 1];
	}

	//! First output weight (after the reflex gains, gates and every hidden layer)
	protected static int OutStart()
	{
		InitLayout();
		int w = PARAMS + GATES;
		for (int l = 0; l < s_aLayerSize.Count(); l++)
			w += LayerParams(l);
		return w;
	}
	static const int GATES = 5;			//!< ankle, hip, spine, arms, step
	static const int OBS = 85;
	static const int OBS_HEAD = 46;		//!< first of the head / chest-spin inputs
	static const int OBS_RATE = 55;		//!< first of the 29 joint-speed inputs (one per joint-angle input)
	static const float RATE_SCALE = 4;	//!< joint speed input 1 = 4 x 45 deg/s = 180 deg/s
	static const int SENSED = 29;		//!< joint-angle inputs (from 17)
	static const int MUSCLES = 30;		//!< per side
	static const int MAX_OUT = 60;		//!< 2 x MUSCLES (the 20-body set; the 11-body set uses 50)
	static int s_iOut;					//!< outputs of the current body (2 per muscle name in its set)
	protected static int s_iMusclesFor = -1;	//!< which body the muscle table was built for (0 / 1)
	static ref array<int> s_aRegion;	//!< per output: 0 trunk / neck / shoulder girdle, 1 arms, 2 legs
	static const int NORM_WARMUP = 120;	//!< samples before the inputs are normalised (~2 s of one soldier)
	static const float NORM_SD_MIN = 0.05;	//!< floor on an input's spread (in its pre-scaled units)
	static const float STEP_GATE0 = -1.6;
	static const float NET_HZ = 60;
	static const float LEVEL_RANGE = 1.0;	//!< full say over each group's pose servo (0.5 kept the legs at least half-servoed to straight)
	static const float TAU0 = 0.04;		//!< s, fastest neuron
	static const float TAU_GROW = 1.4;	//!< each next neuron this much slower
	static const float W_NET_EFFORT = 0.005;	//!< tiny: staying up is the score

	// sensed-angle table: per input - axis (0 flex, 1 abd, 2 twist); entries = the joints summed into it
	static ref array<int> s_aCmdAxis;
	static ref array<float> s_aCmdMax;
	static ref array<string> s_aEntJoint;
	static ref array<int> s_aEntCmd;
	static ref array<float> s_aEntShare;
	static ref map<string, int> s_mMuscleOut;	//!< muscle name (side tagged) -> output index
	static ref array<float> s_aTone;			//!< per output index: starting activation (START_ACT for all)
	static const float START_ACT = 0.05;		//!< a fresh net's activation for every muscle: near relaxed, all equal

	// activity meters (all net episodes; the trainer prints and clears them each generation)
	static float s_fActTrunk;
	static float s_fActArms;
	static float s_fActLegs;
	static float s_fActLevels;
	static float s_fRelease;
	static float s_fActN;
	static float s_fActMuscle;
	static float s_fKneeSum;			//!< knee flex (deg, both knees) summed over net frames
	static float s_fKneeBent;			//!< ... frames with a knee bent past KNEE_BENT
	static float s_fKneeN;
	static const float KNEE_BENT = 15;

	protected float m_aAct[MAX_UNITS];	//!< every hidden unit's activation (recurrent ones carry over)
	protected float m_aY[MAX_OUT];
	protected float m_aX[OBS];
	protected float m_aPrevAng[SENSED];	//!< last net step's joint-angle inputs (for the speeds)
	protected bool m_bHavePrevAng;
	protected float m_fNetAcc = 1;		//!< s since the net last ran (1: run on the first frame)
	protected float m_fH0 = -1;			//!< COM height over the feet at the start

	void ARAG_BalanceNet(ARAG_BalancePolicy policy = null, array<float> delta = null, float noise = 0)
	{
		m_Policy = policy;
		m_aDelta = delta;
		m_fNoise = noise;
		InitTable();
		InitLayout();
		InitMuscles();
	}

	static int ParamTotal()
	{
		InitLayout();
		InitMuscles();
		return OutStart() + s_iOut * (LastSize() + 1);
	}

	//! A fresh net: the trained reflex gains (if saved), gates open, random input / recurrent weights (so the
	//! neurons carry features from the start), output weights 0 (so generation 1 = the reflex alone)
	static void InitParams(ARAG_BalancePolicy p)
	{
		ARAG_BalancePolicy rp = new ARAG_BalancePolicy();
		rp.m_sPath = ARAG_BalanceReflex.PATH;
		if (rp.Load(PARAMS, 1))
		{
			for (int i = 0; i < PARAMS; i++)
				p.m_aW[i] = rp.m_aW[i];
			Print(string.Format("[ActiveRagdoll][net] new net: starts from the trained reflex (generation %1)", rp.m_iGeneration), LogLevel.WARNING);
		}
		else
			Print("[ActiveRagdoll][net] new net: no trained reflex saved, reflex gains start at 0", LogLevel.WARNING);
		// hidden layers: random weights (scaled by how many inputs each unit has), recurrent ones a bit weaker
		InitLayout();
		int w = PARAMS + GATES;
		for (int ly = 0; ly < s_aLayerSize.Count(); ly++)
		{
			int nl = s_aLayerSize[ly];
			int nin = LayerIn(ly);
			float sIn = 1 / Math.Sqrt(nin);
			for (int k = 0; k < nl * nin; k++)
				p.m_aW[w + k] = Gaussian() * sIn;
			w += nl * nin;
			if (s_aLayerRec[ly])
			{
				float sRec = 0.8 / Math.Sqrt(nl);
				for (int k2 = 0; k2 < nl * nl; k2++)
					p.m_aW[w + k2] = Gaussian() * sRec;
				w += nl * nl;
			}
		}
		Print(string.Format("[ActiveRagdoll][net] new net, layout %1: %2 weights", LayoutName(), p.m_aW.Count()), LogLevel.WARNING);
		// each muscle's output BIAS starts it at its resting tone (a = 0.5 + 0.5 tanh(bias)) - a starting point
		// the net moves like any other weight
		InitMuscles();
		int last = LastSize();
		for (int o = 0; o < s_iOut; o++)
		{
			p.m_aW[OutStart() + o * (last + 1) + last] = 2 * s_aTone[o] - 1;	// a = 0.5 + 0.5 bias = tone
		}
		// the reflex STEP starts just closed (gate 0.45): early steps threw an untrained body over mid-swing;
		// one small move of this gain opens it
		p.m_aW[PARAMS + 4] = STEP_GATE0;
	}

	protected static void Cmd(int axis, float maxDeg, string j1, float s1 = 1, string j2 = "", float s2 = 0, string j3 = "", float s3 = 0)
	{
		int c = s_aCmdAxis.Count();
		s_aCmdAxis.Insert(axis);
		s_aCmdMax.Insert(maxDeg);
		Ent(c, j1, s1);
		if (j2 != "")
			Ent(c, j2, s2);
		if (j3 != "")
			Ent(c, j3, s3);
	}

	protected static void Ent(int c, string j, float share)
	{
		s_aEntCmd.Insert(c);
		s_aEntJoint.Insert(j);
		s_aEntShare.Insert(share);
	}

	static void InitTable()
	{
		if (s_aCmdAxis)
			return;
		s_aCmdAxis = {};
		s_aCmdMax = {};
		s_aEntJoint = {};
		s_aEntCmd = {};
		s_aEntShare = {};
		// trunk (0-2), neck (3-4)
		InitMuscles();
		Cmd(0, 25, "spineLow", 0.4, "spineHigh", 0.35, "chest", 0.25);
		Cmd(1, 15, "spineLow", 0.4, "spineHigh", 0.35, "chest", 0.25);
		Cmd(2, 20, "spineLow", 0.4, "spineHigh", 0.35, "chest", 0.25);
		Cmd(0, 30, "neck", 0.5, "head", 0.5);
		Cmd(2, 35, "neck", 0.5, "head", 0.5);
		// arms: L 5-10, R 11-16
		for (int s = 0; s < 2; s++)
		{
			string t = "L";
			if (s == 1)
				t = "R";
			Cmd(0, 15, "clavicle" + t);
			Cmd(0, 60, "shoulder" + t);
			Cmd(1, 45, "shoulder" + t);
			Cmd(2, 30, "shoulder" + t);
			Cmd(0, 60, "elbow" + t);
			Cmd(0, 30, "wrist" + t);
		}
		// legs: L 17-22, R 23-28
		for (int s2 = 0; s2 < 2; s2++)
		{
			string t2 = "L";
			if (s2 == 1)
				t2 = "R";
			Cmd(0, 40, "hip" + t2);
			Cmd(1, 20, "hip" + t2);
			Cmd(2, 15, "hip" + t2);
			Cmd(0, 50, "knee" + t2);
			Cmd(0, 20, "ankle" + t2);
			Cmd(1, 10, "ankle" + t2);
		}
	}

	//! This body's muscles (ARAG_MuscleSet order; the 11-body set has no serratus / wrist / soleus / tibialis):
	//! one output each side, and the resting tone each output starts at
	static void InitMuscles()
	{
		int forBody = 0;
		if (ARAG_RagdollSettings.s_bSimpleBody)
			forBody = 1;
		if (ARAG_RagdollSettings.s_bSimpleBody && ARAG_RagdollSettings.s_bSprungAnkles)
			forBody = 2;	// 11 + ankles: also soleus / tibialis (the net drives the feet's toes up / down)
		if (s_mMuscleOut && s_iMusclesFor == forBody)
			return;
		s_iMusclesFor = forBody;
		s_mMuscleOut = new map<string, int>();
		s_aTone = {};
		s_aRegion = {};
		array<string> names = {"rectusAbdominis", "erectorSpinae", "externalOblique", "internalOblique", "quadratusLumborum",
			"sternocleidomastoid", "neckExtensor", "longusColli", "trapeziusUpper", "serratus",
			"deltoidAnterior", "deltoidMiddle", "deltoidPosterior", "pectoralis", "latissimus",
			"biceps", "brachialis", "triceps", "wristFlexor", "wristExtensor",
			"iliopsoas", "rectusFemoris", "gluteusMaximus", "gluteusMedius", "adductors",
			"hamstrings", "vasti", "gastrocnemius", "soleus", "tibialisAnterior"};
		// START: EVERY muscle at the same low activation (START_ACT) - no hand-picked tone profile. (The old per-muscle
		// table below, iliopsoas 0.55 vs glutes 0.15, pulled every fresh net's knees to its chest on the first step.)
		// Kept for reference only - not used:
		// resting tone: anti-gravity muscles on, their antagonists a little (co-contraction = stiffness).
		// HIP: tone x lever x force about EVEN (flexors iliopsoas / rectus femoris vs extensors glutes / hamstrings /
		// adductors) - an extension-heavy hip tone thrust the pelvis forward; the knee stays extension-leaning
		// KNEE: also about even (extensors vasti / rectus femoris vs flexors hamstrings / calf; the build-pose lever
		// arms all ~5 cm). An extension-heavy knee tone (~18 N m) snapped every knee onto its straight stop at
		// the start and kept it locked there - straight or bent is now the net's choice
		// trunk and neck co-contract (both sides on: stiff whichever way he tips - the trunk folded at the hips
		// and the head flopped, 8-10 rad/s against the chest)
		array<float> tone = {0.15, 0.25, 0.1, 0.1, 0.1,
			0.15, 0.2, 0.15, 0.05, 0.03,
			0.03, 0.03, 0.03, 0.03, 0.03,
			0.03, 0.03, 0.03, 0.02, 0.02,
			0.55, 0.15, 0.15, 0.15, 0.1,
			0.15, 0.2, 0.3, 0.25, 0.1};
		int oL = 0;
		for (int i = 0; i < MUSCLES; i++)
		{
			string nm = names[i];
			if (forBody == 1 && (nm == "serratus" || nm == "wristFlexor" || nm == "wristExtensor" || nm == "soleus" || nm == "tibialisAnterior"))
				continue;
			if (forBody == 2 && (nm == "serratus" || nm == "wristFlexor" || nm == "wristExtensor"))
				continue;
			int region = 0;
			if (i >= 20)
				region = 2;
			else if (i >= 10)
				region = 1;
			s_mMuscleOut.Set(nm + "L", oL);
			s_mMuscleOut.Set(nm + "R", oL + 1);
			for (int sd = 0; sd < 2; sd++)
			{
				s_aTone.Insert(START_ACT);
				s_aRegion.Insert(region);
			}
			oL += 2;
		}
		s_iOut = oL;
	}

	//! Output o's activation, 0..1
	protected float Act(int o)
	{
		return Math.Clamp(0.5 + 0.5 * m_aY[o], 0, 1);
	}

	override float MuscleDrive(ARAG_Muscle mu, float drive)
	{
		if (!s_mMuscleOut.Contains(mu.m_sName))
			return drive;
		int o = s_mMuscleOut.Get(mu.m_sName);
		return Math.Clamp(drive + Act(o), 0, 1);
	}

	//! Gate i (0 ankle, 1 hip, 2 spine, 3 arms, 4 step): 0..1, ~0.95 to start
	protected float Gate(int i)
	{
		return 0.5 + 0.5 * T(G(PARAMS + i) + 1.5);
	}

	protected float P(int i)
	{
		return G(i);
	}

	override bool StepAllowed()
	{
		return Gate(4) > 0.5;
	}

	override void Update(ARAG_RagdollEntity rag, float dt)
	{
		if (m_bDone || !rag || !rag.IsReady())
			return;
		super.Update(rag, dt);
		if (m_aObs.Count() < 17)
			return;

		// the reflex, gated
		float ga = Gate(0);
		float gh = Gate(1);
		float gs = Gate(2);
		float gr = Gate(3);
		m_fAnkleF *= ga;
		m_fAnkleA *= ga;
		m_fHipF *= gh;
		m_fHipA *= gh;
		m_fSpineF *= gs;
		m_fSpineA *= gs;
		m_fArmOut *= gr;
		m_fArmFwd *= gr;

		m_fNetAcc += dt;
		if (m_fNetAcc >= 1 / NET_HZ)
		{
			RunNet(rag, Math.Min(m_fNetAcc, 0.1));
			m_fNetAcc = 0;
		}

		// tiny metabolic cost: activation squared (not the raw output - that pulled every muscle toward half)
		float e = 0;
		for (int o = 0; o < s_iOut; o++)
			e += Act(o) * Act(o);
		m_fReturn -= W_NET_EFFORT * e / Math.Max(s_iOut, 1) * dt;
	}

	protected void RunNet(ARAG_RagdollEntity rag, float dtNet)
	{
		// inputs
		if (m_fH0 < 0)
			m_fH0 = m_aObs[1];
		m_aX[0] = m_aObs[0] / 0.1;
		m_aX[1] = (m_aObs[1] - m_fH0) / 0.1;
		m_aX[2] = m_aObs[2] / 0.1;
		for (int v = 3; v < 6; v++)
			m_aX[v] = m_aObs[v] / 0.5;
		for (int u = 6; u < 12; u++)
			m_aX[u] = m_aObs[u] * 3;
		for (int w = 12; w < 15; w++)
			m_aX[w] = m_aObs[w] / 2;
		m_aX[15] = m_aObs[15] * 2 - 1;
		m_aX[16] = m_aObs[16] * 2 - 1;
		for (int c = 0; c < SENSED; c++)
			m_aX[17 + c] = 0;
		for (int ei = 0; ei < s_aEntJoint.Count(); ei++)
		{
			ARAG_RagJoint j = rag.FindJointByName(s_aEntJoint[ei]);
			if (!j)
				continue;
			int cmd = s_aEntCmd[ei];
			float ang = j.Flex();
			if (s_aCmdAxis[cmd] == 1)
				ang = j.Abd();
			else if (s_aCmdAxis[cmd] == 2)
				ang = j.Twist();
			m_aX[17 + cmd] = m_aX[17 + cmd] + ang / 45;
		}
		SenseHead(rag);
		// joint SPEEDS: each joint-angle input's change since the last net step (0 on an episode's first step)
		for (int rc = 0; rc < SENSED; rc++)
		{
			float rate = 0;
			if (m_bHavePrevAng && dtNet > 0.0001)
				rate = (m_aX[17 + rc] - m_aPrevAng[rc]) / dtNet / RATE_SCALE;
			m_aPrevAng[rc] = m_aX[17 + rc];
			m_aX[OBS_RATE + rc] = rate;
		}
		m_bHavePrevAng = true;
		m_aX[OBS - 1] = 1;
		for (int q = 0; q < OBS; q++)
			m_aX[q] = Math.Clamp(m_aX[q], -5, 5);
		// keep only this body's live inputs, packed to the front (bias last; slots ascend, so in place is safe)
		InitInputs();
		for (int li = 0; li < s_iObs; li++)
			m_aX[li] = m_aX[s_aLive[li]];
		Normalise();

		// hidden layers in order: recurrent = leaky integrators (memory), feed-forward = tanh
		float prev[OBS];	// the inputs, then each layer's units (OBS > MAX_UNITS)
		int nPrev = s_iObs;
		for (int q2 = 0; q2 < s_iObs; q2++)
			prev[q2] = m_aX[q2];
		float hNew[MAX_LAYER];
		int wp = PARAMS + GATES;
		int hOff = 0;
		int recCount = 0;
		for (int ly = 0; ly < s_aLayerSize.Count(); ly++)
		{
			int nl = s_aLayerSize[ly];
			int nin = LayerIn(ly);
			bool rec = s_aLayerRec[ly];
			int wr = wp + nl * nin;
			for (int i = 0; i < nl; i++)
			{
				float sum = 0;
				int ra = wp + i * nin;
				for (int k = 0; k < nPrev; k++)
					sum += P(ra + k) * prev[k];
				if (ly > 0)
					sum += P(ra + nPrev);	// bias
				if (rec)
				{
					int rb = wr + i * nl;
					for (int k2 = 0; k2 < nl; k2++)
						sum += P(rb + k2) * m_aAct[hOff + k2];
					float tau = TAU0 * Math.Pow(TAU_GROW, i) * Math.Pow(TAU_LAYER, recCount);
					float leak = Math.Min(dtNet / tau, 1);
					hNew[i] = m_aAct[hOff + i] + leak * (T(sum) - m_aAct[hOff + i]);
				}
				else
					hNew[i] = T(sum);
			}
			for (int i2 = 0; i2 < nl; i2++)
			{
				m_aAct[hOff + i2] = hNew[i2];
				prev[i2] = hNew[i2];
			}
			nPrev = nl;
			wp = wr;
			if (rec)
			{
				wp += nl * nl;
				recCount++;
			}
			hOff += nl;
		}

		// outputs, from the last hidden layer
		for (int o = 0; o < s_iOut; o++)
		{
			int ro = wp + o * (nPrev + 1);
			float s2 = P(ro + nPrev);
			for (int h = 0; h < nPrev; h++)
				s2 += P(ro + h) * prev[h];
			// LINEAR (clipped) - a tanh here was nearly flat at low tone (0.1 -> slope 0.18, 0.02 -> 0.04), so the
			// leg muscles barely moved in 200 generations; now every muscle answers its weights equally
			m_aY[o] = Math.Clamp(s2, -1.5, 1.5);
		}

		// activity meters: mean activation by region
		float reg[3];
		int regN[3];
		for (int r0 = 0; r0 < 3; r0++)
		{
			reg[r0] = 0;
			regN[r0] = 0;
		}
		float am = 0;
		for (int mo = 0; mo < s_iOut; mo++)
		{
			float a = Act(mo);
			am += a;
			int rg = s_aRegion[mo];
			reg[rg] = reg[rg] + a;
			regN[rg] = regN[rg] + 1;
		}
		s_fActTrunk += reg[0] / Math.Max(regN[0], 1);
		s_fActArms += reg[1] / Math.Max(regN[1], 1);
		s_fActLegs += reg[2] / Math.Max(regN[2], 1);
		s_fActMuscle += am / Math.Max(s_iOut, 1);
		// knee telemetry: is anything bending?
		ARAG_RagJoint kl = rag.FindJointByName("kneeL");
		ARAG_RagJoint kr = rag.FindJointByName("kneeR");
		if (kl && kr)
		{
			float fl = kl.Flex();
			float fr = kr.Flex();
			s_fKneeSum += (fl + fr) * 0.5;
			if (fl > KNEE_BENT || fr > KNEE_BENT)
				s_fKneeBent += 1;
			s_fKneeN += 1;
		}
		s_fActN += 1;
	}

	//! INPUT NORMALISATION: x <- (x - mean) / spread, per input (not the bias). Training soldiers add every
	//! input they see to the running stats (Welford, shared by all soldiers through the policy, saved with it);
	//! the stats live in the policy's first OBS mean / M2 slots.
	protected void Normalise()
	{
		if (!m_Policy || m_Policy.m_aMean.Count() < s_iObs || m_Policy.m_aM2.Count() < s_iObs)
			return;
		if (m_aDelta)
		{
			m_Policy.m_fCount += 1;
			float cnt = m_Policy.m_fCount;
			for (int k = 0; k < s_iObs - 1; k++)
			{
				float d = m_aX[k] - m_Policy.m_aMean[k];
				m_Policy.m_aMean[k] = m_Policy.m_aMean[k] + d / cnt;
				m_Policy.m_aM2[k] = m_Policy.m_aM2[k] + d * (m_aX[k] - m_Policy.m_aMean[k]);
			}
		}
		if (m_Policy.m_fCount < NORM_WARMUP)
			return;
		for (int k2 = 0; k2 < s_iObs - 1; k2++)
		{
			float sd = Math.Max(Math.Sqrt(m_Policy.m_aM2[k2] / (m_Policy.m_fCount - 1)), NORM_SD_MIN);
			m_aX[k2] = Math.Clamp((m_aX[k2] - m_Policy.m_aMean[k2]) / sd, -5, 5);
		}
	}

	//! Head up axis, head spin, chest spin - in the heading frame (x = pelvis right, flattened; y up; z forward)
	protected void SenseHead(ARAG_RagdollEntity rag)
	{
		for (int z = OBS_HEAD; z < OBS_HEAD + 9; z++)
			m_aX[z] = 0;
		int ip = rag.FindBodyIndex("pelvis");
		int ic = rag.FindBodyIndex("chest");
		int ih = rag.FindBodyIndex("head");
		if (ip < 0 || ic < 0 || ih < 0)
			return;
		array<ref ARAG_RagBody> bodies = rag.GetBodies();
		vector right = bodies[ip].m_vAx0;
		right[1] = 0;
		if (right.LengthSq() < 0.0001)
			return;
		right.Normalize();
		vector up = vector.Up;
		vector fwd = ARAG_RagdollEntity.Cross(right, up);
		vector hu = bodies[ih].m_vAx1;
		vector hw = bodies[ih].m_vOmega;
		vector cw = bodies[ic].m_vOmega;
		m_aX[OBS_HEAD] = vector.Dot(hu, right) * 3;
		m_aX[OBS_HEAD + 1] = vector.Dot(hu, up);
		m_aX[OBS_HEAD + 2] = vector.Dot(hu, fwd) * 3;
		m_aX[OBS_HEAD + 3] = vector.Dot(hw, right) / 4;
		m_aX[OBS_HEAD + 4] = vector.Dot(hw, up) / 4;
		m_aX[OBS_HEAD + 5] = vector.Dot(hw, fwd) / 4;
		m_aX[OBS_HEAD + 6] = vector.Dot(cw, right) / 2;
		m_aX[OBS_HEAD + 7] = vector.Dot(cw, up) / 2;
		m_aX[OBS_HEAD + 8] = vector.Dot(cw, fwd) / 2;
	}

	protected float RmsRange(int from, int to)
	{
		float s = 0;
		for (int i = from; i < to; i++)
			s += m_aY[i] * m_aY[i];
		return Math.Sqrt(s / Math.Max(to - from, 1));
	}

	//! Which strength output drives this joint: 0 trunk, 1 neck, 2 arm L, 3 arm R, 4 leg L, 5 leg R
	protected int LevelGroup(ARAG_RagJoint j)
	{
		if (j.m_sName == "neck" || j.m_sName == "head")
			return 1;
		if (j.m_iGroup >= 1 && j.m_iGroup <= 4)
			return j.m_iGroup + 1;
		return 0;
	}

	override float JointLevel(ARAG_RagJoint j, float level)
	{
		// NET ONLY: no pose servo at all - the muscles pull only by their tone + the net's activations, so every
		// joint angle is the net's (the Standing pose's targets pulled the legs toward a near-straight knee)
		if (!s_bPoseServo)
			return 0;
		return level;	// pose servo on: the pose's own strength
	}

	//! One line per generation: what the gates and the net are doing. Returns the CSV fields
	//! (gate ankle, hip, spine, arms, step, net weights size, output rms trunk, arms, legs, levels, release pct)
	static string ReportGeneration(ARAG_BalancePolicy p)
	{
		string csv = "";
		string gates = "";
		for (int i = 0; i < GATES; i++)
		{
			float gv = 0.5 + 0.5 * ARAG_BalancePolicy.Tanh(p.m_aW[PARAMS + i] + 1.5);
			gates += string.Format(" %1", Math.Round(gv * 100) * 0.01);
			csv += string.Format("%1,", gv);
		}
		float wn = 0;
		for (int k = PARAMS + GATES; k < p.m_aW.Count(); k++)
			wn += p.m_aW[k] * p.m_aW[k];
		float n = Math.Max(s_fActN, 1);
		string servo = " | NET ONLY (no pose servo)";
		if (s_bPoseServo)
			servo = " | pose servo ON (muscles also pull toward the Standing pose)";
		Print(string.Format("[ActiveRagdoll][net] layout " + LayoutName() + servo + " | %2 muscle outputs | input normalisation from %1 samples", p.m_fCount, s_iOut), LogLevel.NORMAL);
		Print(string.Format("[ActiveRagdoll][net] reflex gates (ankle hip spine arms step):%1 | net weights size %2 | mean ACTIVATION: trunk+neck %3, arms %4, legs %5 | (levels %6, releases %7: no longer outputs) | all muscles %8",
			gates, Math.Round(Math.Sqrt(wn) * 100) * 0.01, Math.Round(s_fActTrunk / n * 100) * 0.01, Math.Round(s_fActArms / n * 100) * 0.01,
			Math.Round(s_fActLegs / n * 100) * 0.01, Math.Round(s_fActLevels / n * 100) * 0.01, Math.Round(s_fRelease / n * 100), Math.Round(s_fActMuscle / n * 100) * 0.01), LogLevel.NORMAL);
		csv += string.Format("%1,%2,%3,%4,%5,%6,%7", Math.Sqrt(wn), s_fActTrunk / n, s_fActArms / n, s_fActLegs / n, s_fActLevels / n, 100 * s_fRelease / n, s_fActMuscle / n);
		float kn = Math.Max(s_fKneeN, 1);
		csv += string.Format(",%1,%2", s_fKneeSum / kn, 100 * s_fKneeBent / kn);
		Print(string.Format("[ActiveRagdoll][net] KNEES: mean bend %1 deg | a knee bent past %2 deg %3 pct of the time", Math.Round(s_fKneeSum / kn * 10) * 0.1, KNEE_BENT, Math.Round(100 * s_fKneeBent / kn)), LogLevel.NORMAL);
		s_fKneeSum = 0;
		s_fKneeBent = 0;
		s_fKneeN = 0;
		s_fActTrunk = 0;
		s_fActArms = 0;
		s_fActLegs = 0;
		s_fActLevels = 0;
		s_fRelease = 0;
		s_fActN = 0;
		s_fActMuscle = 0;
		return csv;
	}
}
