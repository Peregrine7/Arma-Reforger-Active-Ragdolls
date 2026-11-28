//------------------------------------------------------------------------------------------------
//! POSE SEQUENCE: plays Poses and PoseAnims (or other sequences) one after another. Each step blends in
//! from wherever the body is (its Transition). The step's own strength multiplies the sequence's.
//------------------------------------------------------------------------------------------------
[BaseContainerProps()]
class ARAG_PoseStep
{
	[Attribute(desc: "Pose, PoseAnim or sequence for this step (empty = relaxed: just flop)")]
	ref ARAG_RagBehavior m_Behavior;

	[Attribute("3", UIWidgets.EditBox, "Seconds")]
	float m_fDuration;

	void ARAG_PoseStep(ARAG_RagBehavior behavior = null, float duration = 3)
	{
		m_Behavior = behavior;
		m_fDuration = duration;
	}
}

//! Base of every sequence: subclasses supply Steps() / Loops(). Needs [BaseContainerProps] itself, or the
//! director's class picker hides everything derived from it.
[BaseContainerProps()]
class ARAG_PoseSequenceBase : ARAG_RagBehavior
{
	protected array<ref ARAG_PoseStep> Steps()
	{
		return null;
	}

	protected bool Loops()
	{
		return true;
	}

	protected float TotalTime()
	{
		array<ref ARAG_PoseStep> steps = Steps();
		float total = 0;
		if (steps)
		{
			foreach (ARAG_PoseStep st : steps)
				total += Math.Max(st.m_fDuration, 0.01);
		}
		return total;
	}

	//! Step index at t and the time inside it (-1 if no steps)
	protected int Locate(float t, out float localT)
	{
		localT = 0;
		array<ref ARAG_PoseStep> steps = Steps();
		if (!steps || steps.IsEmpty())
			return -1;
		float tt = t;
		if (Loops())
			tt = Math.Mod(t, TotalTime());
		for (int i = 0; i < steps.Count(); i++)
		{
			float d = Math.Max(steps[i].m_fDuration, 0.01);
			if (tt < d || i == steps.Count() - 1)
			{
				localT = tt;
				return i;
			}
			tt -= d;
		}
		return steps.Count() - 1;
	}

	protected ARAG_RagBehavior StepBehavior(float t, out float localT)
	{
		int i = Locate(t, localT);
		if (i < 0)
			return null;
		return Steps()[i].m_Behavior;
	}

	override string GetName(float t)
	{
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (!b)
			return "RELAXED";
		return b.GetName(lt);
	}

	override int GetPhase(float t)
	{
		float lt;
		int i = Locate(t, lt);
		int sub = 0;
		if (i >= 0 && Steps()[i].m_Behavior)
			sub = Steps()[i].m_Behavior.GetPhase(lt);
		// a new loop pass is a new phase too, so a step repeated back to back still re-holds
		int pass = 0;
		float total = TotalTime();
		if (Loops() && total > 0)
			pass = Math.Floor(t / total);
		return (pass * 64 + i + 1) * 1000 + sub;
	}

	override int JointMode(ARAG_RagJoint j, float t)
	{
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (!b)
			return RELAXED;
		return b.JointMode(j, lt);
	}

	override void JointTarget(ARAG_RagJoint j, float t, out float flex, out float abd, out float twist)
	{
		flex = 0;
		abd = 0;
		twist = 0;
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (b)
			b.JointTarget(j, lt, flex, abd, twist);
	}

	override float Strength(float t)
	{
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (!b)
			return m_fStrength;
		return m_fStrength * b.Strength(lt);
	}

	override float TransitionTime(float t)
	{
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (!b)
			return m_fTransition;
		return b.TransitionTime(lt);
	}

	override float JointStrength(ARAG_RagJoint j, float t)
	{
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (!b)
			return m_fStrength;
		return m_fStrength * b.JointStrength(j, lt);
	}

	override float MuscleActivation(ARAG_Muscle m, float t)
	{
		float lt;
		ARAG_RagBehavior b = StepBehavior(t, lt);
		if (!b)
			return 0;
		return b.MuscleActivation(m, lt);
	}

	override bool DrivesMuscles()
	{
		array<ref ARAG_PoseStep> steps = Steps();
		if (!steps)
			return false;
		foreach (ARAG_PoseStep st : steps)
		{
			if (st.m_Behavior && st.m_Behavior.DrivesMuscles())
				return true;
		}
		return false;
	}
}

//! SEQUENCE: your own steps, in order (optionally looping)
[BaseContainerProps()]
class ARAG_PoseSequence : ARAG_PoseSequenceBase
{
	[Attribute(desc: "Steps, played in order")]
	ref array<ref ARAG_PoseStep> m_aSteps;

	[Attribute("1", UIWidgets.CheckBox, "Loop (otherwise the last step is held)")]
	bool m_bLoop;

	void ARAG_PoseSequence()
	{
		m_bLoop = true;
	}

	override protected array<ref ARAG_PoseStep> Steps()
	{
		return m_aSteps;
	}

	override protected bool Loops()
	{
		return m_bLoop;
	}
}

//! SHOW: every ready-made pose and anim in turn, looping (neutral posture 3 s, attention 3, fetal 4,
//! neutral 2, kick 5, hands to face 4, brace 3, neutral 2, protective curl 4). Nothing to fill in.
[BaseContainerProps()]
class ARAG_SeqShow : ARAG_PoseSequenceBase
{
	protected ref array<ref ARAG_PoseStep> m_aShow;

	override protected array<ref ARAG_PoseStep> Steps()
	{
		if (!m_aShow)
		{
			m_aShow = {};
			m_aShow.Insert(new ARAG_PoseStep(null, 3));
			m_aShow.Insert(new ARAG_PoseStep(new ARAG_PoseAttention(), 3));
			m_aShow.Insert(new ARAG_PoseStep(new ARAG_PoseFetal(), 4));
			m_aShow.Insert(new ARAG_PoseStep(null, 2));
			m_aShow.Insert(new ARAG_PoseStep(new ARAG_AnimKick(), 5));
			m_aShow.Insert(new ARAG_PoseStep(new ARAG_PoseHandsToFace(), 4));
			m_aShow.Insert(new ARAG_PoseStep(new ARAG_PoseBrace(), 3));
			m_aShow.Insert(new ARAG_PoseStep(null, 2));
			m_aShow.Insert(new ARAG_PoseStep(new ARAG_PoseProtectiveCurl(), 4));
		}
		return m_aShow;
	}
}
