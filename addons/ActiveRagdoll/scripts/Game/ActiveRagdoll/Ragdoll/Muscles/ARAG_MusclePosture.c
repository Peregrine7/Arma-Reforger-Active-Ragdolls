//------------------------------------------------------------------------------------------------
//! The posture the MUSCLES pull toward: every muscle's rest length is its length in this posture.
//!
//! Joint angles in degrees, same anatomical convention as the skeleton joints and behaviours:
//! flex + = bends forward / curls (elbow, knee: bend), abduction + = away from the body's midline.
//! Defaults approximate the NASA neutral body posture (the relaxed pose a body floats into in
//! microgravity) - adjust to taste. Changing the posture changes the rest lengths only; the skeleton
//! (joints, limits, joint motors) is untouched.
//------------------------------------------------------------------------------------------------
[BaseContainerProps()]
class ARAG_MusclePosture
{
	[Attribute("4", UIWidgets.Slider, "Spine: forward bend at each of the two spine joints (deg)", "-15 30 1")]
	float m_fSpine;

	[Attribute("4", UIWidgets.Slider, "Chest: forward bend (deg)", "-10 20 1")]
	float m_fChest;

	[Attribute("12", UIWidgets.Slider, "Neck: forward bend (deg)", "-30 40 1")]
	float m_fNeck;

	[Attribute("12", UIWidgets.Slider, "Head: forward bend (deg)", "-20 25 1")]
	float m_fHead;

	[Attribute("5", UIWidgets.Slider, "Clavicle: elevation (deg)", "-10 30 1")]
	float m_fClavicle;

	[Attribute("35", UIWidgets.Slider, "Shoulder: flexion, arms forward (deg)", "-50 160 1")]
	float m_fShoulderFlex;

	[Attribute("20", UIWidgets.Slider, "Shoulder: abduction, arms out (deg)", "-30 120 1")]
	float m_fShoulderAbd;

	[Attribute("50", UIWidgets.Slider, "Elbow: bend (deg)", "0 145 1")]
	float m_fElbow;

	[Attribute("10", UIWidgets.Slider, "Wrist: flexion (deg)", "-70 80 1")]
	float m_fWrist;

	[Attribute("50", UIWidgets.Slider, "Hip: flexion, thighs forward (deg)", "-20 120 1")]
	float m_fHipFlex;

	[Attribute("10", UIWidgets.Slider, "Hip: abduction, legs apart (deg)", "-30 50 1")]
	float m_fHipAbd;

	[Attribute("50", UIWidgets.Slider, "Knee: bend (deg)", "0 140 1")]
	float m_fKnee;

	[Attribute("-20", UIWidgets.Slider, "Ankle (deg, - = toes pointed)", "-45 25 1")]
	float m_fAnkle;

	//! set by the ragdoll: 11 bodies, where one joint stands for several (spineLow = spineLow + spineHigh + chest,
	//! neck = neck + head) and so takes their posture angles summed
	bool m_bMerged;

	//! defaults for instances made with new (attribute defaults only apply when loaded from a config)
	void ARAG_MusclePosture()
	{
		m_fSpine = 4;
		m_fChest = 4;
		m_fNeck = 12;
		m_fHead = 12;
		m_fClavicle = 5;
		m_fShoulderFlex = 35;
		m_fShoulderAbd = 20;
		m_fElbow = 50;
		m_fWrist = 10;
		m_fHipFlex = 50;
		m_fHipAbd = 10;
		m_fKnee = 50;
		m_fAnkle = -20;
	}

	//! Posture angles (anatomical deg) for a joint
	void Angles(ARAG_RagJoint j, out float flex, out float abd, out float twist)
	{
		flex = 0;
		abd = 0;
		twist = 0;
		string n = j.m_sName;
		if (m_bMerged && n == "spineLow") flex = 2 * m_fSpine + m_fChest;
		else if (m_bMerged && n == "neck") flex = m_fNeck + m_fHead;
		else if (n.StartsWith("spine")) flex = m_fSpine;
		else if (n == "chest") flex = m_fChest;
		else if (n == "neck") flex = m_fNeck;
		else if (n == "head") flex = m_fHead;
		else if (n.StartsWith("clavicle")) flex = m_fClavicle;
		else if (n.StartsWith("shoulder")) { flex = m_fShoulderFlex; abd = m_fShoulderAbd; }
		else if (n.StartsWith("elbow")) flex = m_fElbow;
		else if (n.StartsWith("wrist")) flex = m_fWrist;
		else if (n.StartsWith("hip")) { flex = m_fHipFlex; abd = m_fHipAbd; }
		else if (n.StartsWith("knee")) flex = m_fKnee;
		else if (n.StartsWith("ankle")) flex = m_fAnkle;
	}
}
