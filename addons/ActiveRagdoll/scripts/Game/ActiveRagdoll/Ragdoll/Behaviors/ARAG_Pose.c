//------------------------------------------------------------------------------------------------
//! POSE: a fixed target pose - per joint a mode (ACTIVE: drive to angles, STIFF: hold where it is, RELAXED:
//! flop) with target angles and an activation level. The angles live in code (Define), not in the editor:
//! a pose only exposes Strength and Transition (ARAG_RagBehavior).
//!
//! Defining one: subclass, add [BaseContainerProps()], override Define() and list joints with J() / Mode().
//! A joint key matches by name prefix ("shoulder" = both sides, "shoulderL" = left only); a later entry
//! wins over an earlier one, so list general keys first and exceptions after. Unlisted joints get the
//! pose's m_iDefaultMode / m_fDefaultLevel (targets 0 = neutral).
//------------------------------------------------------------------------------------------------
class ARAG_PoseJoint
{
	string m_sKey;
	int m_iMode;
	float m_fFlex;
	float m_fAbd;
	float m_fTwist;
	float m_fLevel;		//!< activation 0..1 (-1 = the pose's default level)
}

[BaseContainerProps()]
class ARAG_Pose : ARAG_RagBehavior
{
	protected ref array<ref ARAG_PoseJoint> m_aDefs;
	protected string m_sName = "POSE";
	protected int m_iDefaultMode = RELAXED;
	protected float m_fDefaultLevel = 1.0;

	//! Subclasses: fill in the pose
	protected void Define()
	{
	}

	//! ACTIVE joint(s) driven to these anatomical angles (deg) at this activation level (-1 = default)
	protected void J(string key, float flex, float abd = 0, float twist = 0, float level = -1)
	{
		ARAG_PoseJoint d = new ARAG_PoseJoint();
		d.m_sKey = key;
		d.m_iMode = ACTIVE;
		d.m_fFlex = flex;
		d.m_fAbd = abd;
		d.m_fTwist = twist;
		d.m_fLevel = level;
		m_aDefs.Insert(d);
	}

	//! Joint(s) in another mode (RELAXED / STIFF) at this activation level (-1 = default)
	protected void Mode(string key, int mode, float level = -1)
	{
		ARAG_PoseJoint d = new ARAG_PoseJoint();
		d.m_sKey = key;
		d.m_iMode = mode;
		d.m_fLevel = level;
		m_aDefs.Insert(d);
	}

	protected ARAG_PoseJoint Def(ARAG_RagJoint j)
	{
		if (!m_aDefs)
		{
			m_aDefs = {};
			Define();
		}
		ARAG_PoseJoint found = null;
		foreach (ARAG_PoseJoint d : m_aDefs)
		{
			if (j.m_sName.StartsWith(d.m_sKey))
				found = d;
		}
		return found;
	}

	override string GetName(float t)
	{
		return m_sName;
	}

	override int JointMode(ARAG_RagJoint j, float t)
	{
		ARAG_PoseJoint d = Def(j);
		if (!d)
			return m_iDefaultMode;
		return d.m_iMode;
	}

	override void JointTarget(ARAG_RagJoint j, float t, out float flex, out float abd, out float twist)
	{
		ARAG_PoseJoint d = Def(j);
		flex = 0;
		abd = 0;
		twist = 0;
		if (!d)
			return;
		flex = d.m_fFlex;
		abd = d.m_fAbd;
		twist = d.m_fTwist;
	}

	override float Strength(float t)
	{
		return m_fStrength * m_fDefaultLevel;
	}

	override float JointStrength(ARAG_RagJoint j, float t)
	{
		ARAG_PoseJoint d = Def(j);
		if (!d || d.m_fLevel < 0)
			return m_fStrength * m_fDefaultLevel;
		return m_fStrength * d.m_fLevel;
	}
}
