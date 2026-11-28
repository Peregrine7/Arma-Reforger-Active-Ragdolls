//------------------------------------------------------------------------------------------------
//! The ready-made POSES. Angles in degrees (anatomical: flex + = bend forward / curl, knee & elbow + =
//! bend; abd + = away from the body; ankle + = toes up). Targets are kept a soft margin inside each
//! joint's range by the ragdoll, so 0 on a knee ends up ~10 deg bent.
//------------------------------------------------------------------------------------------------

//! STANDING: a natural upright stance - knees soft, hips a touch flexed and ankles a touch dorsiflexed so
//! the centre of mass sits over the middle of the feet; feet apart (hips 8 deg out), arms hanging relaxed.
//! Legs and trunk at full activation (they carry the body), arms low. The base pose for balance training.
[BaseContainerProps()]
class ARAG_PoseStanding : ARAG_Pose
{
	void ARAG_PoseStanding()
	{
		m_fTransition = 0.3;
	}

	override protected void Define()
	{
		m_sName = "STANDING";
		m_iDefaultMode = ACTIVE;
		J("spine", 0, 0, 0, 0.9);
		J("chest", 0, 0, 0, 0.9);
		J("neck", 0, 0, 0, 0.6);
		J("head", 0, 0, 0, 0.6);
		J("clavicle", 0, 0, 0, 0.3);
		J("shoulder", 0, 8, 0, 0.3);
		J("elbow", 15, 0, 0, 0.3);
		J("wrist", 0, 0, 0, 0.3);
		J("hip", 5, 8, 0, 1.0);	// feet apart: a base to balance on sideways
		J("knee", 10, 0, 0, 1.0);
		J("ankle", 5, 0, 0, 1.0);
	}
}

//! ATTENTION: every joint driven to neutral - body straight, arms at the sides, legs straight
[BaseContainerProps()]
class ARAG_PoseAttention : ARAG_Pose
{
	override protected void Define()
	{
		m_sName = "ATTENTION";
		m_iDefaultMode = ACTIVE;
	}
}

//! FETAL: curl up - spine and neck forward, arms up (hands toward the face), hips and knees pulled in
[BaseContainerProps()]
class ARAG_PoseFetal : ARAG_Pose
{
	override protected void Define()
	{
		m_sName = "FETAL";
		m_iDefaultMode = ACTIVE;
		J("spine", 15);
		J("chest", 10);
		J("neck", 25);
		J("head", 15);
		J("shoulder", 70, 10);
		J("elbow", 120);
		J("wrist", 30);
		J("hip", 110);
		J("knee", 130);
		J("ankle", -20);
	}
}

//! HANDS TO FACE: arms brought up, elbows bent, hands in front of the face; the rest relaxed
[BaseContainerProps()]
class ARAG_PoseHandsToFace : ARAG_Pose
{
	override protected void Define()
	{
		m_sName = "HANDS TO FACE";
		m_iDefaultMode = RELAXED;
		J("clavicle", 10);
		J("shoulder", 60, 15);
		J("elbow", 140);
		J("wrist", 20);
	}
}

//! PROTECTIVE CURL: protect head and belly - trunk curled, chin tucked, elbows in, hips and knees up;
//! its own activation per body part
[BaseContainerProps()]
class ARAG_PoseProtectiveCurl : ARAG_Pose
{
	override protected void Define()
	{
		m_sName = "PROTECTIVE CURL";
		m_iDefaultMode = ACTIVE;
		J("spine", 20, 0, 0, 0.8);
		J("chest", 15, 0, 0, 0.8);
		J("neck", 30, 0, 0, 0.7);
		J("head", 15, 0, 0, 0.7);
		Mode("clavicle", RELAXED);
		J("shoulder", 60, 5, 0, 0.8);
		J("elbow", 115, 0, 0, 0.8);
		J("wrist", 25, 0, 0, 0.8);
		J("hip", 90, 0, 0, 0.7);
		J("knee", 100, 0, 0, 0.7);
		J("ankle", -15, 0, 0, 0.7);
	}
}

//! BRACE: every joint STIFF - the muscles hold whatever pose the body had when the brace began
[BaseContainerProps()]
class ARAG_PoseBrace : ARAG_Pose
{
	override protected void Define()
	{
		m_sName = "BRACE";
		m_iDefaultMode = STIFF;
		m_fDefaultLevel = 0.6;
	}
}
