//------------------------------------------------------------------------------------------------
//! BALANCE REFLEX: a hand-built balance controller (the classic strategies, as in Euphoria-style
//! behaviours) whose few GAINS are tuned by the trainer instead of learning hundreds of weights.
//!
//! Inputs, in the heading frame (x = his right, z = forward): d = centre of mass minus the midpoint of the
//! two feet (horizontal), v = its velocity, cp = CAPTURE POINT = d + v * sqrt(h / g) (where he would have
//! to put a foot to stop), t = chest tilt, w = pelvis spin. Gains start at 0 and may be negative.
//!   0-3   ankle  flex <- d.z, v.z   |  ankle abd (mirror) <- d.x, v.x        ANKLE STRATEGY
//!   4-8   hip flex <- t.z, w pitch, d.z  |  hip abd (mirror) <- d.x, v.x      HIP STRATEGY
//!   9-10  spine flex <- t.z  |  spine abd <- t.x                              trunk counter-lean
//!   11    step threshold: a STEP starts when |cp| > 10 cm (+-7 cm)
//!   12    swing time: 0.3 s (+-0.15)
//!   13    placement: the foot lands at cp x (1 +-0.5), keeping some stance width
//!   14-15 arms out (abduction) <- |cp|  |  arms forward (shoulder flex) <- cp.z
//!   16-18 SWING SHAPE: knee bend 60 +-30 deg | thigh lift 30 +-20 deg | toes up 20 +-12 deg (learned: high
//!         knees, goose steps, shuffles are all in reach)
//! STEP: the leg on the side he's falling toward (sideways) or the one further behind (forward / back)
//! lifts (knee bend, toes up), swings to the placement and plants; its hip offset then eases back over
//! ~1.5 s while he recovers over the new stance.
//!
//! SCORE: STAYING UP. 1 per second before a fall, plus small hints (COM over the planted feet <= 0.1,
//! still <= 0.05, smooth <= 0.05; the support hint is now the CAPTURE POINT over the planted feet, <= 0.25, 20 cm wide) and a tiny effort cost - so a longer stand always beats a tidier fall.
//------------------------------------------------------------------------------------------------
class ARAG_BalanceReflex : ARAG_RagController
{
	static const int PARAMS = 19;
	static const string PATH = "$profile:ARAG_BalanceReflex.txt";
	static const float EPISODE_TIME = 10.0;
	static const float FALL_FRACTION = 0.6;
	// input scales
	static const float S_D = 0.05;
	static const float S_V = 0.3;
	static const float S_T = 0.1;
	static const float S_W = 1.0;
	static const float S_CP = 0.1;
	// output limits (deg)
	static const float M_ANKLE_F = 20;
	static const float M_ANKLE_A = 10;
	static const float M_HIP_F = 30;
	static const float M_HIP_A = 20;
	static const float M_SPINE = 15;
	static const float M_ARM_OUT = 70;
	static const float M_ARM_FWD = 60;
	// stepping
	static const float LEG_LEN = 0.9;		//!< m, hip to floor (for foot placement -> hip angle)
	static const float STEP_WIDTH = 0.1;	//!< m, the stepping foot keeps this far out from the capture point
	static const float STEP_MIN = 0.12;		//!< m, extra reach along the fall direction (every step a real step)
	static const float STEP_KNEE = 60;		//!< deg of knee bend mid-swing
	static const float STEP_LIFT = 25;		//!< deg of extra hip flex mid-swing (thigh raised for clearance)
	//! PRE-SWING: a loaded leg can't be lifted (flexing its hip just tilted the pelvis and twisted him round
	//! the planted foot). First its knee bends and the hips shift the weight onto the stance leg, then it lifts
	static const float PRE_TIME = 0.15;		//!< s
	static const float PRE_KNEE = 25;		//!< deg knee bend that unloads the swing leg
	static const float SHIFT_DEG = 12;		//!< deg of hip abduction (swing) / adduction (stance) shifting the weight
	static const float STEP_TOES = 15;		//!< deg of ankle dorsiflex mid-swing
	static const float STEP_COOLDOWN = 0.2;	//!< s after a landing before the next step
	static const float STEP_RELAX = 1.5;	//!< s for a planted step's hip offset to ease back

	ARAG_BalancePolicy m_Policy;		//!< its m_aW holds the gains (shared, owned by trainer / director)
	ref array<float> m_aDelta;
	float m_fNoise;

	protected ref array<float> m_aObs = {};
	protected ref array<float> m_aPrev = {};
	protected float m_fAnkleF;
	protected float m_fAnkleA;
	protected float m_fHipF;
	protected float m_fHipA;
	protected float m_fSpineF;
	protected float m_fSpineA;
	protected float m_fArmOut;
	protected float m_fArmFwd;
	// stepping state (leg 0 = left, 1 = right)
	protected int m_iSwing = -1;
	protected float m_fSwingT;
	protected float m_fSwingDur;
	protected float m_fCooldown;
	protected float m_fStepF[2];		//!< planted / target hip flex offset per leg
	protected float m_fStepA[2];		//!< ... hip abduction offset
	protected float m_fSwingKnee;
	protected float m_fSwingLift;
	protected float m_fSwingToes;
	protected float m_fShift;			//!< weight shift onto the stance leg (deg)
	protected float m_fAskKnee;			//!< this step's swing shape (for the log)
	protected float m_fAskLift;
	// swing diagnostics (first few steps of a session)
	static int s_iStepLogs;
	protected float m_fFootY0;
	protected float m_fMaxLift;
	protected float m_fMaxKnee;
	protected float m_fMaxHip;
	protected bool m_bLeftGround;
	protected int m_iSteps;

	// episode
	protected float m_fReturn;
	protected float m_fTime;
	protected float m_fHead0 = -1;
	protected float m_fPelvis0;
	protected bool m_bDone;
	protected float m_fHeadG0 = -1;		//!< head height above the ground under it, at the start
	protected float m_fChestSign = 1;	//!< sign of the chest's up axis at the start (upright = +)
	protected float m_fFallT;			//!< s the body has looked fallen (must persist FALL_HOLD)
	protected float m_fPrevVX;
	protected float m_fPrevVZ;
	protected float m_fAccel;			//!< smoothed horizontal COM acceleration, m/s2
	protected bool m_bHaveV;

	// why episodes ended (all workers; the trainer prints and clears them each generation)
	static int s_iEndHead;
	static int s_iEndTilt;
	static int s_iEndTime;
	static float s_fCpSum;			//!< capture point off the support (m) x s, all workers (the trainer logs and clears it)
	static float s_fCpTime;
	static int s_iFallLogs;			//!< fall reports printed this generation (the trainer clears it)
	static const int FALL_LOGS = 6;

	// SHOVE: one push per episode, set by the trainer (the same for both sides of a direction, so the
	// comparison stays fair). Angle in his heading frame (0 = to his right, 90 = forward), so it means the
	// same push whichever way he faces.
	bool m_bShove;
	float m_fShoveAt;				//!< s into the episode
	float m_fShoveAng;				//!< deg
	float m_fShoveDV;				//!< m/s the push would give his whole mass (impulse = mass x this)
	protected bool m_bShoved;
	static const float SHOVE_TIME = 0.1;	//!< s the push lasts
	static const string SHOVE_BODY = "chest";
	// RIGIDITY METER: how much the legs / trunk bend relative to each other, against how fast the body as a
	// whole turns. A stiff plank toppling turns as one piece (joints still, ratio ~0); an ankle / hip strategy
	// or a step moves the joints at least as fast as the trunk tips (ratio ~1 or more). Arms / head left out
	// (flailing them is not balancing). Summed over all workers; the trainer reads and clears it.
	static float s_fFlexJoint;		//!< sum of relative spin^2 x dt (legs + trunk joints), learning episodes
	static float s_fFlexTrunk;		//!< sum of pelvis / chest spin^2 x dt, learning episodes
	static float s_fFlexJointC;		//!< the same for the CONTROL episode (a limp reference)
	static float s_fFlexTrunkC;
	static float s_fShoveSum;		//!< shoves given this generation (all workers; the trainer logs and clears)
	static int s_iShoves;

	bool m_bPassive;				//!< CONTROL episode: no reflex at all (stance springs + pose only) - the baseline
	protected bool m_bFilt;
	protected float m_fTxF;			//!< chest tilt / pelvis pitch rate, low-passed (the raw ones carry the trunk's shake)
	protected float m_fTzF;
	protected float m_fWF;
	protected float m_fShakeC;		//!< integral of chest spin^2 (trunk shake meter)
	protected float m_fShakeH;		//!< integral of head spin relative to the chest ^2
	protected float m_fPelvisG0 = -1;
	protected float m_fPelvisG;
	protected float m_fHeadG;
	protected float m_fSincePlant = 99;
	protected float m_fStartDX;		//!< centre of mass vs the feet' midpoint at the first frame (x right, z forward)
	protected float m_fStartDZ;
	protected float m_fEarlyDZ;		//!< ... and at 0.3 s, with its forward speed
	protected float m_fEarlyVZ;
	static const float INPUT_TAU = 0.08;	//!< s, low-pass on the trunk inputs

	static const float FALL_HEAD = 0.55;	//!< fallen: head below this fraction of its start height above the ground
	static const float FALL_TILT = 0.35;	//!< fallen: chest up axis' vertical part below this (~70 deg tilt)
	static const float FALL_HOLD = 0.15;	//!< s a fall must last (a stumble / deep step is not a fall)
	static const float W_ALIVE = 1.0;		//!< per second up: the score is mostly this
	static const float W_SUPPORT = 0.25;	//!< hint: CAPTURE POINT over the planted feet (0.1 when it was the COM)
	static const float S_SUPPORT = 0.2;		//!< m, its width (was 0.06: zero signal beyond ~12 cm, i.e. all of a fall)
	static const float W_EFFORT = 0.01;
	static const float W_VEL = 0.05;		//!< hint: a still centre of mass
	static const float S_VEL = 0.25;		//!< m/s
	static const float W_ACC = 0.05;		//!< hint: a smooth centre of mass
	static const float S_ACC = 2.0;			//!< m/s2

	void ARAG_BalanceReflex(ARAG_BalancePolicy policy = null, array<float> delta = null, float noise = 0)
	{
		m_Policy = policy;
		m_aDelta = delta;
		m_fNoise = noise;
	}

	override bool IsDone()
	{
		return m_bDone;
	}

	override float GetReturn()
	{
		return m_fReturn;
	}

	override float GetTime()
	{
		return m_fTime;
	}

	override int GetSteps()
	{
		return m_iSteps;
	}

	//! The swinging leg (hip, knee, ankle): spring off, motor on
	protected bool IsSwingJoint(ARAG_RagJoint j)
	{
		if (m_iSwing < 0)
			return false;
		int leg = 0;
		if (j.m_iSide > 0)
			leg = 1;
		if (leg != m_iSwing)
			return false;
		return j.m_sName.StartsWith("hip") || j.m_sName.StartsWith("knee") || j.m_sName.StartsWith("ankle");
	}

	override bool JointSpringOff(ARAG_RagJoint j)
	{
		return IsSwingJoint(j);
	}

	override bool JointMotor(ARAG_RagJoint j)
	{
		return IsSwingJoint(j);
	}

	protected float G(int i)
	{
		float g = 0;
		if (m_Policy && i < m_Policy.m_aW.Count())
			g = m_Policy.m_aW[i];
		if (m_aDelta && i < m_aDelta.Count())
			g += m_fNoise * m_aDelta[i];
		return g;
	}

	protected static float T(float x)
	{
		return ARAG_BalancePolicy.Tanh(x);
	}

	override void Update(ARAG_RagdollEntity rag, float dt)
	{
		if (m_bDone || !rag || !rag.IsReady())
			return;
		float comOff;
		float headH;
		float pelvisH;
		if (!ARAG_BalanceIO.Observe(rag, m_aObs, m_aPrev, dt, comOff, headH, pelvisH))
			return;
		if (m_bShove && !m_bShoved && m_fTime >= m_fShoveAt)
		{
			m_bShoved = true;
			GiveShove(rag);
		}
		if (m_fHead0 < 0)
		{
			m_fHead0 = Math.Max(headH, 0.5);
			m_fPelvis0 = Math.Max(pelvisH, 0.3);
			m_fStartDX = m_aObs[0];
			m_fStartDZ = m_aObs[2];
		}
		if (m_fTime < 0.3)
		{
			m_fEarlyDZ = m_aObs[2];
			m_fEarlyVZ = m_aObs[5];
		}
		float dx = m_aObs[0];
		float h = Math.Max(m_aObs[1], 0.3);
		float dz = m_aObs[2];
		float vx = m_aObs[3];
		float vz = m_aObs[5];
		// trunk inputs low-passed: fed raw, the trunk's own shake went straight back into the spine / hips
		float fa = Math.Min(dt / INPUT_TAU, 1);
		if (!m_bFilt)
		{
			m_fTxF = m_aObs[9];
			m_fTzF = m_aObs[11];
			m_fWF = m_aObs[12];
			m_bFilt = true;
		}
		m_fTxF += (m_aObs[9] - m_fTxF) * fa;
		m_fTzF += (m_aObs[11] - m_fTzF) * fa;
		m_fWF += (m_aObs[12] - m_fWF) * fa;
		float tx = m_fTxF;
		float tz = m_fTzF;
		float wPitch = m_fWF;
		TrackShake(rag, dt);
		TrackFlex(rag, dt);
		float k = Math.Sqrt(h / 9.81);
		float cpx = dx + vx * k;
		float cpz = dz + vz * k;
		float cpLen = Math.Sqrt(cpx * cpx + cpz * cpz);

		// strategies (both legs / trunk / arms)
		m_fAnkleF = M_ANKLE_F * T(G(0) * dz / S_D + G(1) * vz / S_V);
		m_fAnkleA = M_ANKLE_A * T(G(2) * dx / S_D + G(3) * vx / S_V);
		m_fHipF = M_HIP_F * T(G(4) * tz / S_T + G(5) * wPitch / S_W + G(6) * dz / S_D);
		m_fHipA = M_HIP_A * T(G(7) * dx / S_D + G(8) * vx / S_V);
		m_fSpineF = M_SPINE * T(G(9) * tz / S_T);
		m_fSpineA = M_SPINE * T(G(10) * tx / S_T);
		m_fArmOut = M_ARM_OUT * Math.AbsFloat(T(G(14) * cpLen / S_CP));
		m_fArmFwd = M_ARM_FWD * T(G(15) * cpz / S_CP);

		if (m_bPassive)
		{
			m_fAnkleF = 0;
			m_fAnkleA = 0;
			m_fHipF = 0;
			m_fHipA = 0;
			m_fSpineF = 0;
			m_fSpineA = 0;
			m_fArmOut = 0;
			m_fArmFwd = 0;
		}
		else
		{
			int swingBefore = m_iSwing;
			UpdateStep(rag, dt, cpx, cpz, cpLen);
			if (swingBefore >= 0 && m_iSwing < 0)
				m_fSincePlant = 0;
		}
		m_fSincePlant += dt;

		float effort = Sq(m_fAnkleF / M_ANKLE_F) + Sq(m_fAnkleA / M_ANKLE_A) + Sq(m_fHipF / M_HIP_F) + Sq(m_fHipA / M_HIP_A)
			+ Sq(m_fSpineF / M_SPINE) + Sq(m_fSpineA / M_SPINE);
		effort /= 6;

		// SUPPORT: the CAPTURE POINT (where he'd have to stand to stop: COM + its velocity x sqrt(h / g)) over the
		// feet actually on the ground (one planted: that foot; both or neither: the middle). Physics, not a step
		// reward: a leg reaching toward where he's falling moves the support under the capture point and earns
		// it before the step has paid off in time up. (Was the COM itself, within 6 cm: no signal mid-fall.)
		float support = cpLen;
		vector feet[2];
		int ifl = rag.FindBodyIndex("footL");
		int ifr = rag.FindBodyIndex("footR");
		if (ifl >= 0 && ifr >= 0 && FeetRelative(rag, feet))
		{
			bool gl = rag.OnGround(ifl);
			bool gr = rag.OnGround(ifr);
			vector sp = (feet[0] + feet[1]) * 0.5;
			if (gl && !gr)
				sp = feet[0];
			else if (gr && !gl)
				sp = feet[1];
			// feet are relative to the COM: the capture point relative to the COM is v x k
			float ocx = vx * k - sp[0];
			float ocz = vz * k - sp[2];
			support = Math.Sqrt(ocx * ocx + ocz * ocz);
		}
		if (!m_bPassive)
		{
			s_fCpSum += support * dt;
			s_fCpTime += dt;
		}

		// STILLNESS: horizontal COM speed and (smoothed) acceleration
		float vh = Math.Sqrt(vx * vx + vz * vz);
		if (m_bHaveV && dt > 0)
		{
			float ax = (vx - m_fPrevVX) / dt;
			float az = (vz - m_fPrevVZ) / dt;
			float a = Math.Min(Math.Sqrt(ax * ax + az * az), 50);
			float blend = Math.Min(dt / 0.1, 1);
			m_fAccel = m_fAccel + (a - m_fAccel) * blend;
		}
		m_fPrevVX = vx;
		m_fPrevVZ = vz;
		m_bHaveV = true;

		float r = W_ALIVE + W_SUPPORT * Math.Pow(2.718281828, -(support * support) / (S_SUPPORT * S_SUPPORT))
			+ W_VEL * Math.Pow(2.718281828, -(vh * vh) / (S_VEL * S_VEL))
			+ W_ACC * Math.Pow(2.718281828, -(m_fAccel * m_fAccel) / (S_ACC * S_ACC))
			- W_EFFORT * effort;
		m_fReturn += r * dt;
		m_fTime += dt;

		// FALLEN: head low over the ground beneath it, or the chest tipped past ~70 deg - held FALL_HOLD s.
		// (Not relative to the feet: a lifted foot raised that reference and read a high step as sinking.)
		bool headLow = false;
		int ih = rag.FindBodyIndex("head");
		if (ih >= 0)
		{
			array<ref ARAG_RagBody> bodies = rag.GetBodies();
			vector hp = bodies[ih].m_vPos;
			float hg = hp[1] - GetGame().GetWorld().GetSurfaceY(hp[0], hp[2]);
			if (m_fHeadG0 < 0)
			{
				m_fHeadG0 = Math.Max(hg, 0.5);
				if (m_aObs[10] < 0)
					m_fChestSign = -1;
			}
			headLow = hg < m_fHeadG0 * FALL_HEAD;
			m_fHeadG = hg / m_fHeadG0;
			int ipl = rag.FindBodyIndex("pelvis");
			if (ipl >= 0)
			{
				vector pp = bodies[ipl].m_vPos;
				float pg = pp[1] - GetGame().GetWorld().GetSurfaceY(pp[0], pp[2]);
				if (m_fPelvisG0 < 0)
					m_fPelvisG0 = Math.Max(pg, 0.3);
				m_fPelvisG = pg / m_fPelvisG0;
			}
		}
		bool tilted = m_aObs[10] * m_fChestSign < FALL_TILT;
		if (headLow || tilted)
			m_fFallT += dt;
		else
			m_fFallT = 0;
		if (m_fFallT >= FALL_HOLD)
		{
			m_bDone = true;
			if (headLow)
				s_iEndHead++;
			else
				s_iEndTilt++;
			ReportEnd(vx, vz);
		}
		else if (m_fTime >= EPISODE_TIME)
		{
			m_bDone = true;
			s_iEndTime++;
			ReportEnd(vx, vz);
		}
	}

	static bool s_bFlexWarned;
	static int s_iFlexDiag;				//!< diagnostic prints so far (first few of a session)
	protected ref array<float> m_aFlexPrev = {};

	//! Rigidity meter (see s_fFlexJoint)
	protected void TrackFlex(ARAG_RagdollEntity rag, float dt)
	{
		array<ref ARAG_RagBody> bodies = rag.GetBodies();
		int ip = rag.FindBodyIndex("pelvis");
		int ic = rag.FindBodyIndex("chest");
		if (ip < 0 || ic < 0 || dt <= 0)
			return;
		// (declared with its list: assigning a list to a static array later left it EMPTY - the meter read 0
		// every generation and the shove curriculum stepped up on its timer alone)
		array<string> pairs = {"pelvis", "chest", "pelvis", "thighL", "pelvis", "thighR", "thighL", "shinL", "thighR", "shinR", "shinL", "footL", "shinR", "footR"};
		float jwSpin = 0;
		int used = 0;
		for (int i = 0; i + 1 < pairs.Count(); i += 2)
		{
			int a = rag.FindBodyIndex(pairs[i]);
			int b = rag.FindBodyIndex(pairs[i + 1]);
			if (a < 0 || b < 0 || a == b)
				continue;	// (11 bodies: foot = the shin itself)
			vector wa = bodies[a].m_vOmega;
			vector wb = bodies[b].m_vOmega;
			vector rel = wb - wa;
			jwSpin += rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
			used++;
		}
		// the JOINT ANGLES themselves (flex + sideways), rate of change: independent of the body spins above
		// (which read exactly 0 in game for a reason not found yet). This one drives the meter.
		array<string> joints = {"spineLow", "hipL", "hipR", "kneeL", "kneeR", "ankleL", "ankleR"};
		float jw = 0;
		bool havePrev = m_aFlexPrev.Count() == 2 * joints.Count();
		if (!havePrev)
		{
			m_aFlexPrev.Clear();
			for (int z = 0; z < 2 * joints.Count(); z++)
				m_aFlexPrev.Insert(0);
		}
		int jUsed = 0;
		for (int q = 0; q < joints.Count(); q++)
		{
			ARAG_RagJoint jt = rag.FindJointByName(joints[q]);
			if (!jt)
				continue;
			float fx = jt.Flex() * Math.DEG2RAD;
			float ab = jt.Abd() * Math.DEG2RAD;
			if (havePrev)
			{
				float rf = (fx - m_aFlexPrev[2 * q]) / dt;
				float ra = (ab - m_aFlexPrev[2 * q + 1]) / dt;
				jw += rf * rf + ra * ra;
			}
			m_aFlexPrev[2 * q] = fx;
			m_aFlexPrev[2 * q + 1] = ab;
			jUsed++;
		}
		if (used == 0 && !s_bFlexWarned)
		{
			s_bFlexWarned = true;
			Print("[ActiveRagdoll][train] RIGIDITY METER: no body pairs found - it reads 0 (stiff) every generation", LogLevel.ERROR);
		}
		vector wp = bodies[ip].m_vOmega;
		vector wc = bodies[ic].m_vOmega;
		float tw = 0.5 * (wp[0] * wp[0] + wp[1] * wp[1] + wp[2] * wp[2] + wc[0] * wc[0] + wc[1] * wc[1] + wc[2] * wc[2]);
		if (s_iFlexDiag < 3 && m_fTime > 1.0 && !m_bPassive)
		{
			s_iFlexDiag++;
			Print(string.Format("[ActiveRagdoll][train] RIGIDITY DIAG: %1 body pairs, relative spin^2 %2 | %3 joints, angle rate^2 %4 | trunk spin^2 %5 | pelvis spin %6, chest spin %7",
				used, jwSpin, jUsed, jw, tw, wp, wc), LogLevel.WARNING);
		}
		if (m_bPassive)
		{
			s_fFlexJointC += jw * dt;
			s_fFlexTrunkC += tw * dt;
		}
		else
		{
			s_fFlexJoint += jw * dt;
			s_fFlexTrunk += tw * dt;
		}
	}

	//! The episode's push: impulse = his mass x m_fShoveDV, along m_fShoveAng in his heading frame, on the chest
	protected void GiveShove(ARAG_RagdollEntity rag)
	{
		int ip = rag.FindBodyIndex("pelvis");
		if (ip < 0)
			return;
		array<ref ARAG_RagBody> bodies = rag.GetBodies();
		vector right = bodies[ip].m_vAx0;
		right[1] = 0;
		if (right.LengthSq() < 0.0001)
			return;
		right.Normalize();
		vector fwd = ARAG_RagdollEntity.Cross(right, vector.Up);
		float a = m_fShoveAng * Math.DEG2RAD;
		vector dir = right * Math.Cos(a) + fwd * Math.Sin(a);
		float force = rag.TotalMass() * m_fShoveDV / SHOVE_TIME;
		if (rag.Shove(SHOVE_BODY, dir * force, SHOVE_TIME))
		{
			s_fShoveSum += m_fShoveDV;
			s_iShoves++;
		}
	}

	protected static float Sq(float x)
	{
		return x * x;
	}

	//! May the reflex start a step (the net gates it)
	bool StepAllowed()
	{
		return true;
	}

	//! Trunk shake: chest spin, and the head's spin relative to the chest
	protected void TrackShake(ARAG_RagdollEntity rag, float dt)
	{
		int ic = rag.FindBodyIndex("chest");
		int ih = rag.FindBodyIndex("head");
		if (ic < 0 || ih < 0)
			return;
		array<ref ARAG_RagBody> bodies = rag.GetBodies();
		vector wc = bodies[ic].m_vOmega;
		vector wh = bodies[ih].m_vOmega - wc;
		m_fShakeC += wc.LengthSq() * dt;
		m_fShakeH += wh.LengthSq() * dt;
	}

	//! One line on how the episode ended: when, in what phase, how (crumpled = pelvis low, tipped = chest over)
	protected void ReportEnd(float vx, float vz)
	{
		if (!m_bPassive && s_iFallLogs >= FALL_LOGS)
			return;
		if (!m_bPassive)
			s_iFallLogs++;
		string phase = "standing (no step yet)";
		if (m_iSwing >= 0 && m_fSwingT < 0)
			phase = "PRE-SWING (unloading a leg)";
		else if (m_iSwing >= 0)
			phase = "SWINGING";
		else if (m_iSteps > 0 && m_fSincePlant < 0.4)
			phase = string.Format("just planted (%1 s ago)", Math.Round(m_fSincePlant * 100) * 0.01);
		else if (m_iSteps > 0)
			phase = string.Format("standing after steps (%1 s since the last)", Math.Round(m_fSincePlant * 100) * 0.01);
		float tilt = Math.Acos(Math.Clamp(m_aObs[10] * m_fChestSign, -1, 1)) * Math.RAD2DEG;
		// which way the chest went over (heading frame: z forward, x his right)
		float cfx = m_aObs[9] * m_fChestSign;
		float cfz = m_aObs[11] * m_fChestSign;
		string dir = "forward";
		if (Math.AbsFloat(cfx) > Math.AbsFloat(cfz))
		{
			dir = "to his right";
			if (cfx < 0)
				dir = "to his left";
		}
		else if (cfz < 0)
			dir = "backward";
		float t = Math.Max(m_fTime, 0.01);
		string who = "episode";
		if (m_bPassive)
			who = "CONTROL (no reflex)";
		string how = string.Format("head %1 pct / pelvis %2 pct of start height | chest tilt %3 deg %5 | COM speed %4 m/s",
			Math.Round(m_fHeadG * 100), Math.Round(m_fPelvisG * 100), Math.Round(tilt), Math.Round(Math.Sqrt(vx * vx + vz * vz) * 100) * 0.01, dir);
		string shake = string.Format("shake: chest %1 rad/s rms, head-vs-chest %2 rad/s rms",
			Math.Round(Math.Sqrt(m_fShakeC / t) * 10) * 0.1, Math.Round(Math.Sqrt(m_fShakeH / t) * 10) * 0.1);
		shake += string.Format(" | START: COM %1 cm forward / %2 cm right of the feet; at 0.3 s %3 cm forward moving %4 m/s", Math.Round(m_fStartDZ * 1000) * 0.1, Math.Round(m_fStartDX * 1000) * 0.1, Math.Round(m_fEarlyDZ * 1000) * 0.1, Math.Round(m_fEarlyVZ * 100) * 0.01);
		Print(string.Format("[ActiveRagdoll][fall] %1 ended at %2 s | %3 | steps %4 | %5 | %6",
			who, Math.Round(m_fTime * 100) * 0.01, phase, m_iSteps, how, shake), LogLevel.NORMAL);
	}

	//! STEPPING: trigger on the capture point, swing, plant, ease back
	protected void UpdateStep(ARAG_RagdollEntity rag, float dt, float cpx, float cpz, float cpLen)
	{
		// planted steps ease back
		float decay = Math.Min(dt / STEP_RELAX, 1);
		for (int l = 0; l < 2; l++)
		{
			if (l != m_iSwing)
			{
				m_fStepF[l] = m_fStepF[l] * (1 - decay);
				m_fStepA[l] = m_fStepA[l] * (1 - decay);
			}
		}
		m_fCooldown -= dt;

		if (m_iSwing >= 0)
		{
			m_fSwingT += dt;
			TrackSwing(rag);
			if (m_fSwingT < 0)
			{
				// PRE-SWING: unload the leg (knee bends, weight shifts to the other foot)
				float pre = Math.Clamp((m_fSwingT + PRE_TIME) / PRE_TIME, 0, 1);
				m_fSwingKnee = PRE_KNEE * pre;
				m_fShift = SHIFT_DEG * pre;
				m_fSwingLift = 0;
				m_fSwingToes = 0;
				return;
			}
			float s = Math.Clamp(m_fSwingT / m_fSwingDur, 0, 1);
			// LIFT FIRST: a fuller arc (up fast, held, down at the end) so the foot clears the ground before the
			// reach (which waits for the first 15 % of the swing) carries it forward - no toe drag
			float arc = Math.Sqrt(Math.Max(Math.Sin(Math.PI * s), 0));
			float kneeAmp = 60 + 30 * T(G(16));
			float liftAmp = 30 + 20 * T(G(17));
			float toesAmp = 20 + 12 * T(G(18));
			m_fSwingKnee = Math.Max(kneeAmp * arc, PRE_KNEE * (1 - s));
			m_fSwingLift = liftAmp * arc;
			m_fSwingToes = toesAmp * arc;
			m_fAskKnee = kneeAmp;
			m_fAskLift = liftAmp;
			m_fShift = SHIFT_DEG * (1 - s);
			if (s >= 1)
			{
				LogSwing();
				m_fShift = 0;
				m_iSwing = -1;
				m_fSwingKnee = 0;
				m_fSwingLift = 0;
				m_fSwingToes = 0;
				m_fCooldown = STEP_COOLDOWN;
			}
			return;
		}

		float thr = 0.10 + 0.07 * T(G(11));
		if (m_fCooldown > 0 || cpLen < thr || !StepAllowed())
			return;

		// feet relative to the centre of mass (heading frame)
		vector feet[2];
		if (!FeetRelative(rag, feet))
			return;
		int leg;
		if (Math.AbsFloat(cpx) > 0.5 * Math.AbsFloat(cpz))
		{
			leg = 0;
			if (cpx > 0)
				leg = 1;	// falling to his right: the right leg steps out
		}
		else
		{
			// forward / back: the foot further behind along the fall direction swings
			vector fL = feet[0];
			vector fR = feet[1];
			float pl = (fL[0] * cpx + fL[2] * cpz) / Math.Max(cpLen, 0.001);
			float pr = (fR[0] * cpx + fR[2] * cpz) / Math.Max(cpLen, 0.001);
			leg = 0;
			if (pr < pl)
				leg = 1;
		}
		float side = -1;
		if (leg == 1)
			side = 1;
		float place = 1 + 0.5 * T(G(13));
		// at least STEP_MIN past the capture point's direction (small steps were lost in the body's own sway)
		float ux = cpx / Math.Max(cpLen, 0.001);
		float uz = cpz / Math.Max(cpLen, 0.001);
		float tgtX = cpx * place + ux * STEP_MIN + side * STEP_WIDTH;
		float tgtZ = cpz * place + uz * STEP_MIN;
		vector fs = feet[leg];
		float dispX = tgtX - fs[0];
		float dispZ = tgtZ - fs[2];
		m_fStepF[leg] = Math.Clamp(Math.Atan2(dispZ, LEG_LEN) * Math.RAD2DEG, -30, 45);
		m_fStepA[leg] = Math.Clamp(Math.Atan2(dispX * side, LEG_LEN) * Math.RAD2DEG, -15, 30);
		m_iSwing = leg;
		m_fSwingT = -PRE_TIME;
		m_fMaxLift = 0;
		m_fMaxKnee = -999;
		m_fMaxHip = -999;
		m_bLeftGround = false;
		m_fFootY0 = FootY(rag, leg);
		m_fSwingDur = 0.3 + 0.15 * T(G(12));
		m_iSteps++;
	}

	protected float FootY(ARAG_RagdollEntity rag, int leg)
	{
		int fi = rag.FindBodyIndex("footL");
		if (leg == 1)
			fi = rag.FindBodyIndex("footR");
		if (fi < 0)
			return 0;
		vector p = rag.FootPos(fi);
		return p[1];
	}

	//! What the swing leg really does: knee / hip bend reached, foot height, did it leave the ground
	protected void TrackSwing(ARAG_RagdollEntity rag)
	{
		string t = "L";
		if (m_iSwing == 1)
			t = "R";
		ARAG_RagJoint kj = rag.FindJointByName("knee" + t);
		ARAG_RagJoint hj = rag.FindJointByName("hip" + t);
		if (kj)
			m_fMaxKnee = Math.Max(m_fMaxKnee, kj.Flex());
		if (hj)
			m_fMaxHip = Math.Max(m_fMaxHip, hj.Flex());
		m_fMaxLift = Math.Max(m_fMaxLift, FootY(rag, m_iSwing) - m_fFootY0);
		int fi = rag.FindBodyIndex("foot" + t);
		if (fi >= 0 && !rag.OnGround(fi))
			m_bLeftGround = true;
	}

	protected void LogSwing()
	{
		if (s_iStepLogs >= 12)
			return;
		s_iStepLogs++;
		string t = "L";
		if (m_iSwing == 1)
			t = "R";
		Print(string.Format("[ActiveRagdoll][balance] step %1: knee bent to %2 deg (asked +%3) | hip flexed to %4 deg (asked +%5) | foot rose %6 cm | left the ground: %7",
			t, Math.Round(m_fMaxKnee), Math.Round(m_fAskKnee), Math.Round(m_fMaxHip), Math.Round(m_fStepF[m_iSwing] + m_fAskLift), Math.Round(m_fMaxLift * 1000) * 0.1, m_bLeftGround), LogLevel.NORMAL);
	}

	//! Each foot's centre relative to the centre of mass, in the heading frame (x right, z forward)
	protected bool FeetRelative(ARAG_RagdollEntity rag, vector feet[2])
	{
		array<ref ARAG_RagBody> bodies = rag.GetBodies();
		int ip = rag.FindBodyIndex("pelvis");
		int ifl = rag.FindBodyIndex("footL");
		int ifr = rag.FindBodyIndex("footR");
		if (ip < 0 || ifl < 0 || ifr < 0)
			return false;
		vector right = bodies[ip].m_vAx0;
		right[1] = 0;
		if (right.LengthSq() < 0.0001)
			return false;
		right.Normalize();
		vector fwd = ARAG_RagdollEntity.Cross(right, vector.Up);
		float M = 0;
		vector com = vector.Zero;
		foreach (ARAG_RagBody b : bodies)
		{
			M += b.m_fMass;
			com = com + b.m_vPos * b.m_fMass;
		}
		if (M <= 0)
			return false;
		com = com * (1 / M);
		vector l = rag.FootPos(ifl) - com;
		vector r = rag.FootPos(ifr) - com;
		feet[0] = Vector(vector.Dot(l, right), 0, vector.Dot(l, fwd));
		feet[1] = Vector(vector.Dot(r, right), 0, vector.Dot(r, fwd));
		return true;
	}

	override vector JointOffset(ARAG_RagJoint j)
	{
		float side = j.m_iSide;
		int leg = 0;
		if (j.m_iSide > 0)
			leg = 1;
		bool swing = leg == m_iSwing;
		if (j.m_sName.StartsWith("ankle"))
		{
			if (swing)
				return Vector(m_fSwingToes, 0, 0);
			return Vector(m_fAnkleF, m_fAnkleA * side, 0);
		}
		if (j.m_sName.StartsWith("knee"))
		{
			if (swing)
				return Vector(m_fSwingKnee, 0, 0);
			return vector.Zero;
		}
		if (j.m_sName.StartsWith("hip"))
		{
			if (swing)
			{
				float s = Math.Clamp(m_fSwingT / Math.Max(m_fSwingDur, 0.01), 0, 1);
				float sr = Math.Clamp((s - 0.15) / 0.7, 0, 1);	// the reach waits for the lift
				float sm = sr * sr * (3 - 2 * sr);
				return Vector(m_fStepF[leg] * sm + m_fSwingLift, m_fStepA[leg] * sm + m_fShift, 0);
			}
			float shiftStance = 0;
			if (m_iSwing >= 0)
				shiftStance = -m_fShift;	// stance hip adducts: pelvis over the stance foot
			return Vector(m_fHipF + m_fStepF[leg], m_fHipA * side + m_fStepA[leg] + shiftStance, 0);
		}
		if (j.m_sName == "spineLow")
			return Vector(m_fSpineF, m_fSpineA, 0);
		if (j.m_sName.StartsWith("shoulder"))
			return Vector(m_fArmFwd, m_fArmOut, 0);
		return vector.Zero;
	}
}
