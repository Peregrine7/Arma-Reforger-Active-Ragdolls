//------------------------------------------------------------------------------------------------
//! One MUSCLE: a straight line from an attachment point on body A to one on body B. It sits ON TOP of
//! the skeleton (joints, limits) and acts only through forces at its two ends - so the torque it gives
//! every joint it crosses comes from its real moment arm. With the muscle layer on, muscles are the
//! ONLY actuators: behaviours act through them, the joint motors are off.
//!
//! Muscles only PULL. Tension (N), clamped to 0..max force:
//!   T = P + I + D + contraction * maxForce, a PID servo on the length error e = length - target:
//!     P = Kp * e          tone * cap toward the NEUTRAL POSTURE (always on, gentle) + the behaviour's servo
//!                         toward its TARGET POSE. The servo's Kp is capped at what its D can settle
//!                         WITHOUT OVERSHOOT: Kp <= Kd^2 / (4 zeta^2 m) (m = the load along the line).
//!     I = hold            the servo's slow integral (a limb sagging under gravity / a held weapon). It
//!                         integrates only while the error is NOT already closing (no wind-up on the way in)
//!                         and unwinds fast once the muscle overshoots its target.
//!     D = Kd * de/dt      on the ERROR rate (lengthening minus the target's own rate): resists motion
//!                         relative to the target, so a moving target is tracked instead of dragged behind.
//! cap / dampCap = this muscle's stability limits (explicit forces at the physics step; set when built
//! from the inertia and moment arms of the joints it crosses). Stiffness is a FRACTION of the limit, so
//! every setting stays stable: tone + servo never exceed 1.
//!
//! servo / contraction follow their drives with muscle timing (RISE_TIME up, FALL_TIME down).
//------------------------------------------------------------------------------------------------
class ARAG_Muscle
{
	static const float RISE_TIME = 0.05;	//!< s: activation time constant while contracting
	static const float FALL_TIME = 0.10;	//!< s: ... while letting go
	static const float HOLD_TIME = 0.4;		//!< s: holding force reaches the servo's own pull after this long off target
	static const float HOLD_MAX = 0.8;		//!< holding force at most this fraction of max force (never the full pull against a stop)
	//! holding force builds toward max force in HOLD_TIME while the muscle is HOLD_ERR (or more) too long -
	//! in FORCE terms: the stability-capped stiffness is far too small to carry body weight (vasti ~2000 N/m
	//! = 3 N m/rad at the knee, standing needs hundreds)
	static const float HOLD_ERR = 0.01;
	static const float HOLD_LEAK = 0.3;		//!< s: holding force fades with this time constant once the servo lets go
	static const float SLEW_TIME = 0.03;	//!< s: tension can't change faster than its full range in this time (continuous forces, no spikes)
	//! SERVO DAMPING RATIO the P gain is capped for (1 = critical: no overshoot; the joint viscosity adds
	//! margin for loads heavier than the worst-case estimate)
	static const float SERVO_ZETA = 1.0;
	static const float HOLD_UNWIND = 4.0;	//!< the holding force unwinds this many times faster than it builds
	static const float TARGET_RATE_SMOOTH = 0.05;	//!< s: smoothing of the target's rate (it moves once a frame)

	// definition (set when the ragdoll is built)
	string m_sName;
	int m_iBodyA;
	vector m_vLocalA;		//!< attachment in body A's frame
	int m_iBodyB;
	vector m_vLocalB;		//!< attachment in body B's frame
	float m_fMaxForce;		//!< N at strength 1
	float m_fRestLength;	//!< m, length in the NEUTRAL POSTURE (ARAG_MusclePosture)
	float m_fStiffnessCap;	//!< N/m stability limit
	float m_fDampingCap;	//!< N s/m stability limit
	float m_fEffMass;		//!< kg: the load this muscle moves, as a mass along its line (for the PID gains)
	ref array<int> m_aJoints = {};	//!< skeleton joints this muscle crosses

	// behaviour control (set each frame)
	float m_fTargetLength;	//!< m, length in the behaviour's target pose (= rest length when idle)
	float m_fServoDrive;	//!< 0..1 wanted servo activation toward the target length
	float m_fDrive;			//!< 0..1 wanted direct contraction
	float m_fHold;			//!< N holding force (integral of the servo error), kept between steps
	float m_fTargetRate;	//!< m/s: how fast the target length moves (smoothed)
	bool m_bTargetValid;
	//! TORQUE MODE (test): instead of forces at the two attachment points, the same tension's moment
	//! about m_vPivot (world, set by the caller) as an equal and opposite torque pair - no push / lift
	bool m_bAsTorque;
	vector m_vPivot;
	ref array<bool> m_aDistalB = {};		//!< per crossed joint: end B is on the joint's child side
	bool m_bNoTwist;						//!< torque mode: drop the part about the child bone's own axis
	array<ref ARAG_RagJoint> m_aJointList;	//!< the ragdoll's joints (set when built)
	// actual activations (follow the drives with RISE / FALL_TIME)
	float m_fServo;
	float m_fActivation;

	// runtime (last step)
	float m_fLength;
	float m_fTension;
	vector m_vWorldA;
	vector m_vWorldB;

	//! Computes the tension from the sampled bodies and applies it. stepScale: see the ragdoll's Step.
	//! tone: neutral posture stiffness, activeGain: servo stiffness at full activation, damping: passive
	//! damping - all as fractions of this muscle's stability limits.
	void Apply(array<ref ARAG_RagBody> bodies, float strength, float tone, float activeGain, float damping, float hold, float dt, float stepScale)
	{
		ARAG_RagBody a = bodies[m_iBodyA];
		ARAG_RagBody b = bodies[m_iBodyB];
		if (!a.m_Ent || !b.m_Ent)
			return;
		vector ra = ARAG_RagdollEntity.FromFrame(m_vLocalA, a.m_vAx0, a.m_vAx1, a.m_vAx2);
		vector rb = ARAG_RagdollEntity.FromFrame(m_vLocalB, b.m_vAx0, b.m_vAx1, b.m_vAx2);
		m_vWorldA = a.m_vPos + ra;
		m_vWorldB = b.m_vPos + rb;
		vector d = m_vWorldB - m_vWorldA;
		m_fLength = d.Length();
		if (m_fLength < 0.001)
			return;
		vector u = d * (1 / m_fLength);	// A -> B

		// point velocities (v + w x r) -> lengthening speed
		vector va = a.m_vVel + ARAG_RagdollEntity.Cross(a.m_vOmega, ra);
		vector vb = b.m_vVel + ARAG_RagdollEntity.Cross(b.m_vOmega, rb);
		float lengthening = vector.Dot(vb - va, u);

		float maxF = m_fMaxForce * strength;
		float err = m_fLength - m_fTargetLength;
		if (m_bImplicit)
		{
			// STABLE PD (Tan, Liu & Turk 2011): the pull is computed for the length at the END of this step,
			// solved against the load this muscle moves - stable at any stiffness, so no stiffness cap, no
			// holding integral and no slew limit are needed. m_fPre: resting tension (co-contraction, so a pull-only
			// pair never goes slack and acts as one two-sided spring)
			float me = Math.Max(m_fEffMass, 0.001);
			float erate = lengthening - m_fTargetRate;
			float den = 1 + dt * m_fImpD / me + dt * dt * m_fImpK / me;
			m_fTension = Math.Clamp(m_fPre + (m_fImpK * (err + dt * erate) + m_fImpD * erate) / den, 0, maxF);
		}
		else
			ExplicitTension(lengthening, err, maxF, tone, activeGain, damping, hold, dt);
		if (m_fTension <= 0)
		{
			m_fTension = 0;
			return;
		}
		ApplyTension(bodies, a, b, ra, rb, u, stepScale);
	}

	//! STABLE-PD mode (lab): stiffness / damping along the muscle line (N/m, N s/m) and resting tension (N)
	bool m_bImplicit;
	float m_fImpK;
	float m_fImpD;
	float m_fPre;

	protected void ExplicitTension(float lengthening, float err, float maxF, float tone, float activeGain, float damping, float hold, float dt)
	{
		float kTone = Math.Clamp(tone, 0, 1);
		float kServo = Math.Clamp(m_fServo * activeGain, 0, 1 - kTone);
		float kDamp = Math.Clamp(damping + m_fServo + m_fActivation, 0, 1);

		// D: on the error rate - the servo's share of the target's own motion is followed, not resisted
		float errRate = lengthening - m_fServo * m_fTargetRate;
		float Kd = m_fDampingCap * kDamp;

		// P: the servo's stiffness, capped so its D settles it without overshoot (critically damped at
		// SERVO_ZETA); the always-on posture tone is gentle and settled by the joint viscosity
		float kpServo = m_fStiffnessCap * kServo;
		if (m_fEffMass > 0)
			kpServo = Math.Min(kpServo, Kd * Kd / (4 * SERVO_ZETA * SERVO_ZETA * m_fEffMass));
		float servoPull = kpServo * err;

		// I: holding force, the slow integral of the servo error (rate as if the servo had its full uncapped
		// stiffness, so holding strength is unchanged). CONDITIONAL: no integrating while the error is already
		// closing on its own, nor at max force (anti-windup); unwinds HOLD_UNWIND x faster once past the
		// target; fades once the servo lets go. Muscles only pull: a hold never goes below 0.
		float iRate = maxF * Math.Clamp(err / HOLD_ERR, -1, 1) * Math.Clamp(m_fServo, 0, 1) * hold / HOLD_TIME;
		bool saturated = m_fTension >= maxF * 0.999;
		bool closing = err * errRate < 0;
		if (m_fServo > 0.05 && hold > 0)
		{
			if (err < 0)
				m_fHold += iRate * HOLD_UNWIND * dt;
			else if (!closing && !saturated)
				m_fHold += iRate * dt;
		}
		else
			m_fHold -= m_fHold * Math.Min(dt / HOLD_LEAK, 1);
		m_fHold = Math.Clamp(m_fHold, 0, maxF * HOLD_MAX);

		float t = m_fStiffnessCap * kTone * (m_fLength - m_fRestLength) + servoPull
			+ m_fActivation * maxF
			+ m_fHold
			+ Kd * errRate;
		// SLEW LIMIT: like a real muscle, the force itself changes continuously - never by more than maxF in
		// SLEW_TIME, whatever the servo / hold / damping / clamps ask for in a single step
		float wanted = Math.Clamp(t, 0, maxF);
		float maxStep = maxF * Math.Max(dt, 0.0001) / SLEW_TIME;
		m_fTension = Math.Clamp(wanted, m_fTension - maxStep, m_fTension + maxStep);
	}

	protected void ApplyTension(array<ref ARAG_RagBody> bodies, ARAG_RagBody a, ARAG_RagBody b, vector ra, vector rb, vector u, float stepScale)
	{
		vector f = u * (m_fTension * stepScale);
		Physics pa = a.m_Ent.GetPhysics();
		Physics pb = b.m_Ent.GetPhysics();
		if (m_bAsTorque && m_aJointList && m_aJoints.Count() > 0 && m_aDistalB.Count() == m_aJoints.Count())
		{
			// at every crossed joint: the moment of the muscle line about it (taken at the end on the joint's
			// child side), as a torque pair on the joint's two bodies - the same joint torques the point forces
			// give (Jacobian transpose), without the linear push the joints / contacts had to absorb
			for (int k = 0; k < m_aJoints.Count(); k++)
			{
				ARAG_RagJoint jt = m_aJointList[m_aJoints[k]];
				ARAG_RagBody jp = bodies[jt.m_iParent];
				ARAG_RagBody jc = bodies[jt.m_iChild];
				if (!jp.m_Ent || !jc.m_Ent)
					continue;
				vector piv = jp.m_vPos + ARAG_RagdollEntity.FromFrame(jt.m_vPivotLocal, jp.m_vAx0, jp.m_vAx1, jp.m_vAx2);
				vector tqj;
				if (m_aDistalB[k])
					tqj = ARAG_RagdollEntity.Cross(m_vWorldB - piv, -f);
				else
					tqj = ARAG_RagdollEntity.Cross(m_vWorldA - piv, f);
				if (m_bNoTwist)
					tqj = tqj - jc.m_vAx1 * vector.Dot(tqj, jc.m_vAx1);
				// tuning / lab knob: this joint's share of the muscle torque
				tqj = tqj * jt.m_fLabMuscle;
				if (ARAG_LabTuning.s_bRecording)
				{
					vector lx = ARAG_RagdollEntity.FromFrame(jt.m_vJx, jp.m_vAx0, jp.m_vAx1, jp.m_vAx2);
					vector ly = ARAG_RagdollEntity.FromFrame(jt.m_vJy, jp.m_vAx0, jp.m_vAx1, jp.m_vAx2);
					vector lz = ARAG_RagdollEntity.FromFrame(jt.m_vJz, jp.m_vAx0, jp.m_vAx1, jp.m_vAx2);
					jt.m_vLabMuscle = jt.m_vLabMuscle + Vector(vector.Dot(tqj, lx), vector.Dot(tqj, ly), vector.Dot(tqj, lz));
				}
				Physics cph = jc.m_Ent.GetPhysics();
				Physics pph = jp.m_Ent.GetPhysics();
				if (cph)
					cph.ApplyTorque(tqj);
				if (pph)
					pph.ApplyTorque(-tqj);
				jc.m_vOurTorque = jc.m_vOurTorque + tqj;
				jp.m_vOurTorque = jp.m_vOurTorque - tqj;
			}
			return;
		}
		if (m_bAsTorque)
		{
			vector tq = ARAG_RagdollEntity.Cross(m_vWorldB - m_vPivot, -f);
			if (pb)
				pb.ApplyTorque(tq);
			if (pa)
				pa.ApplyTorque(-tq);
			b.m_vOurTorque = b.m_vOurTorque + tq;
			a.m_vOurTorque = a.m_vOurTorque - tq;
			return;
		}
		if (pa)
			pa.ApplyForceAt(m_vWorldA, f);	// A pulled toward B
		if (pb)
			pb.ApplyForceAt(m_vWorldB, -f);	// B pulled toward A
		// for the ragdoll's spike detector
		a.m_vOurForce = a.m_vOurForce + f;
		a.m_vOurTorque = a.m_vOurTorque + ARAG_RagdollEntity.Cross(ra, f);
		b.m_vOurForce = b.m_vOurForce - f;
		b.m_vOurTorque = b.m_vOurTorque - ARAG_RagdollEntity.Cross(rb, f);
	}

	//! Back to rest (episode reset)
	void ResetState()
	{
		m_fHold = 0;
		m_fTension = 0;
		m_fServo = 0;
		m_fActivation = 0;
		m_fTargetRate = 0;
		m_bTargetValid = false;
	}

	//! New target length (once a frame) and its smoothed rate, for the D term
	void SetTarget(float len, float frameDt)
	{
		if (m_bTargetValid && frameDt > 0.0001)
		{
			float rate = (len - m_fTargetLength) / frameDt;
			m_fTargetRate += (rate - m_fTargetRate) * Math.Min(frameDt / TARGET_RATE_SMOOTH, 1);
		}
		else
			m_fTargetRate = 0;
		m_fTargetLength = len;
		m_bTargetValid = true;
	}

	//! Activations follow their drives (first order, faster up than down)
	void UpdateActivation(float dt)
	{
		m_fServo = Follow(m_fServo, m_fServoDrive, dt);
		m_fActivation = Follow(m_fActivation, m_fDrive, dt);
	}

	protected static float Follow(float value, float drive, float dt)
	{
		float tau = FALL_TIME;
		if (drive > value)
			tau = RISE_TIME;
		return value + (drive - value) * Math.Min(dt / tau, 1);
	}

	//! Fraction of max force in use (0..1)
	float Load(float strength)
	{
		float maxF = m_fMaxForce * strength;
		if (maxF <= 0)
			return 0;
		return m_fTension / maxF;
	}
}
