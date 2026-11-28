//------------------------------------------------------------------------------------------------
//! A ragdoll BEHAVIOUR: tells the ragdoll, over time, what each joint does.
//!
//! The ragdoll itself has no behaviour: with none set every joint is RELAXED (it just flops, held only
//! by its joint limits, spring-back, passive damping and - muscles on - the gentle neutral posture tone).
//! With the MUSCLE layer on, every behaviour acts THROUGH THE MUSCLES: its joint modes and targets form a
//! target pose and the muscles crossing ACTIVE / STIFF joints pull toward it (joint motors are off).
//! Without muscles the same output drives the joint motors. A behaviour returns per joint:
//!   - a MODE: RELAXED (flop), STIFF (hold the angle it had when the phase began) or ACTIVE (drive to a target)
//!   - for ACTIVE joints, TARGET anatomical angles in degrees (flex / abduction / twist)
//!   - a strength multiplier for its motors
//!
//! Behaviours are STATELESS: everything is a function of t, the seconds since the behaviour started on that
//! ragdoll. One configured behaviour can drive any number of ragdolls. GetPhase() changes whenever the joint
//! modes change (e.g. the next step of a sequence); the ragdoll then re-reads the modes and captures the
//! hold angles for STIFF joints.
//!
//! Joint names: spineLow spineHigh chest neck head, clavicleL/R shoulderL/R elbowL/R wristL/R,
//! hipL/R kneeL/R ankleL/R. Groups: 0 torso+head, 1 left arm, 2 right arm, 3 left leg, 4 right leg.
//! Side: -1 left, 0 centre, +1 right. Flex sign: + bends the limb forward / curls (knee, elbow: bend).
//!
//! THREE KINDS (each in its own file):
//!   ARAG_Pose          a fixed target pose (ARAG_Poses.c: Standing, Attention, Fetal, HandsToFace,
//!                      ProtectiveCurl, Brace) - angles live in code, the editor shows Strength / Transition
//!   ARAG_PoseAnim      a pose that moves over time (Kick) - plus Speed
//!   ARAG_PoseSequence  plays poses / anims in order (ARAG_SeqShow: all of them, ready-made)
//! New one: subclass the kind it is, add [BaseContainerProps()]; it appears in the director's picker.
//------------------------------------------------------------------------------------------------
[BaseContainerProps()]
class ARAG_RagBehavior
{
	static const int RELAXED = 0;
	static const int STIFF = 1;
	static const int ACTIVE = 2;

	static const int GROUP_TORSO = 0;
	static const int GROUP_ARM_L = 1;
	static const int GROUP_ARM_R = 2;
	static const int GROUP_LEG_L = 3;
	static const int GROUP_LEG_R = 4;

	[Attribute("1.0", UIWidgets.Slider, "Strength: muscle activation for the joints it drives (1 = full; muscles off: joint motor strength multiplier)", "0 5 0.05")]
	float m_fStrength;

	[Attribute("0.6", UIWidgets.Slider, "Transition (s): the pose blends in from wherever the body is when this behaviour starts (minimum-jerk curve). 0 = instant - use for balance / reflex behaviours", "0 3 0.05")]
	float m_fTransition;

	//! defaults for instances made with new (attribute defaults only apply when loaded from a config)
	void ARAG_RagBehavior()
	{
		m_fStrength = 1.0;
		m_fTransition = 0.6;
	}

	//! Shown in the log
	string GetName(float t)
	{
		return ClassName();
	}

	//! Changes whenever the joint modes change
	int GetPhase(float t)
	{
		return 0;
	}

	//! RELAXED, STIFF or ACTIVE
	int JointMode(ARAG_RagJoint j, float t)
	{
		return RELAXED;
	}

	//! Target anatomical angles (deg) for an ACTIVE joint
	void JointTarget(ARAG_RagJoint j, float t, out float flex, out float abd, out float twist)
	{
		flex = 0;
		abd = 0;
		twist = 0;
	}

	float Strength(float t)
	{
		return m_fStrength;
	}

	//! Seconds to blend into this behaviour's pose when it starts (0 = instant)
	float TransitionTime(float t)
	{
		return m_fTransition;
	}

	//! Activation for one joint's muscles (default: Strength). Override for different levels per body part.
	float JointStrength(ARAG_RagJoint j, float t)
	{
		return Strength(t);
	}

	//! MUSCLE activation 0..1 for a muscle (needs the muscle layer on). 0 = passive tone only.
	//! The ragdoll smooths it (muscle rise / fall times), so it may jump between phases.
	float MuscleActivation(ARAG_Muscle m, float t)
	{
		return 0;
	}

	//! True if any behaviour of this one (or its steps) drives muscles - for a warning when muscles are off
	bool DrivesMuscles()
	{
		return false;
	}

	// helpers ------------------------------------------------------------------------------------
	static bool IsArm(ARAG_RagJoint j)
	{
		return j.m_iGroup == GROUP_ARM_L || j.m_iGroup == GROUP_ARM_R;
	}

	static bool IsLeg(ARAG_RagJoint j)
	{
		return j.m_iGroup == GROUP_LEG_L || j.m_iGroup == GROUP_LEG_R;
	}

	//! "shoulder" matches shoulderL and shoulderR
	static bool Is(ARAG_RagJoint j, string prefix)
	{
		return j.m_sName.StartsWith(prefix);
	}

	//! Muscle name match against a comma separated list: "biceps" = both sides, "bicepsL" = left only,
	//! "*" = every muscle (muscle names: Ragdoll/Muscles/ARAG_MuscleSet.c, plus L / R)
	static bool MuscleMatches(ARAG_Muscle m, string list)
	{
		array<string> parts = {};
		list.Split(",", parts, true);
		foreach (string part : parts)
		{
			string pt = part.Trim();
			if (pt == "*")
				return true;
			if (pt != "" && m.m_sName.StartsWith(pt))
				return true;
		}
		return false;
	}
}
