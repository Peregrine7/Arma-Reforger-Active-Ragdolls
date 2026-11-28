//------------------------------------------------------------------------------------------------
//! POSE ANIM: a pose that moves - targets are a function of (scaled) time. The motion lives in code;
//! the editor exposes only Speed (plus Strength / Transition).
//!
//! Defining one: subclass, add [BaseContainerProps()], override JointMode and AnimTarget (anim time =
//! seconds since start x Speed).
//------------------------------------------------------------------------------------------------
[BaseContainerProps()]
class ARAG_PoseAnim : ARAG_RagBehavior
{
	[Attribute("1.0", UIWidgets.Slider, "Speed: playback rate of the motion (2 = twice as fast)", "0.1 4 0.05")]
	float m_fSpeed;

	void ARAG_PoseAnim()
	{
		m_fSpeed = 1.0;
	}

	//! Target at anim time at (s)
	protected void AnimTarget(ARAG_RagJoint j, float at, out float flex, out float abd, out float twist)
	{
		flex = 0;
		abd = 0;
		twist = 0;
	}

	override void JointTarget(ARAG_RagJoint j, float t, out float flex, out float abd, out float twist)
	{
		AnimTarget(j, t * m_fSpeed, flex, abd, twist);
	}
}

//! KICK: legs "running" while lying down - each hip swings around a centre, the knee leads it by a
//! quarter cycle, left and right half a cycle apart. Torso held stiff, arms relaxed.
[BaseContainerProps()]
class ARAG_AnimKick : ARAG_PoseAnim
{
	static const float FREQ = 1.6;			//!< cycles per second at speed 1
	static const float HIP_CENTRE = 10;
	static const float HIP_AMP = 40;
	static const float KNEE_CENTRE = 60;
	static const float KNEE_AMP = 50;
	static const float ANKLE_CENTRE = -10;
	static const float ANKLE_AMP = 15;

	override string GetName(float t)
	{
		return "KICK";
	}

	override int JointMode(ARAG_RagJoint j, float t)
	{
		if (IsLeg(j))
			return ACTIVE;
		if (j.m_iGroup == GROUP_TORSO)
			return STIFF;
		return RELAXED;
	}

	override protected void AnimTarget(ARAG_RagJoint j, float at, out float flex, out float abd, out float twist)
	{
		flex = 0;
		abd = 0;
		twist = 0;
		float ph = at * FREQ * Math.PI2;
		if (j.m_iSide > 0)
			ph += Math.PI;
		if (Is(j, "hip"))
			flex = HIP_CENTRE + HIP_AMP * Math.Sin(ph);
		else if (Is(j, "knee"))
			flex = KNEE_CENTRE + KNEE_AMP * Math.Sin(ph + Math.PI * 0.5);
		else if (Is(j, "ankle"))
			flex = ANKLE_CENTRE + ANKLE_AMP * Math.Sin(ph + Math.PI);
	}
}
