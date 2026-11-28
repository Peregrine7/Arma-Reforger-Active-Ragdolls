//------------------------------------------------------------------------------------------------
//! The MUSCLES of the ragdoll: where each attaches and how strong it is.
//!
//! Each line: name, body A, t A, offset A, body B, t B, offset B, max force (N).
//!   body  - ragdoll body; "#" = one muscle per side (L and R; offsets mirrored)
//!   t     - how far along the body: 0 = its proximal end (pelvis: bottom, limbs: the joint nearest the
//!           torso), 1 = its distal end
//!   offset- centimetres from that point in the STANDING build pose: (outward, up, forward).
//!           outward = away from the midline (for centre bodies: toward this muscle's side)
//! A muscle may cross several joints (e.g. hamstrings: hip and knee) - it simply attaches to bodies
//! further apart. Rest lengths come from ARAG_MusclePosture; nothing here depends on the posture.
//!
//! Bodies: pelvis spineLow spineHigh chest neck head, clavicle# upperArm# foreArm# hand#, thigh# shin# foot#
//------------------------------------------------------------------------------------------------
class ARAG_MuscleSet
{
	static void Define(ARAG_RagdollEntity rag)
	{
		// TRUNK --------------------------------------------------------------------------------
		rag.DefineMuscle("rectusAbdominis#",   "pelvis", 0.6, "5 0 10",   "chest", 0.3, "6 0 10",    400);	// trunk flexion
		rag.DefineMuscle("erectorSpinae#",     "pelvis", 0.7, "4 0 -10",  "chest", 0.6, "4 0 -10",   600);	// trunk extension
		rag.DefineMuscle("externalOblique#",   "pelvis", 0.8, "-5 0 9",   "chest", 0.2, "12 0 6",    300);	// twist + side bend
		rag.DefineMuscle("internalOblique#",   "pelvis", 0.8, "12 0 4",   "chest", 0.2, "-4 0 8",    300);	// twist (opposite)
		rag.DefineMuscle("quadratusLumborum#", "pelvis", 0.9, "12 0 -3",  "spineHigh", 0.3, "10 0 -3", 250);	// side bend

		// NECK ---------------------------------------------------------------------------------
		rag.DefineMuscle("sternocleidomastoid#", "chest", 0.9, "4 0 8",   "head", 0.2, "6 0 -2",     120);	// flex, side bend, turn
		rag.DefineMuscle("neckExtensor#",        "chest", 0.8, "5 0 -8",  "head", 0.3, "3 0 -7",     150);	// extension
		rag.DefineMuscle("longusColli#",         "chest", 1.0, "2 0 3",   "head", 0.1, "2 0 3",       60);	// deep flexor

		// SHOULDER GIRDLE + SHOULDER -----------------------------------------------------------
		rag.DefineMuscle("trapeziusUpper#",  "neck", 0.3, "3 0 -3",       "clavicle#", 0.8, "0 3 -2",  200);	// shrug
		rag.DefineMuscle("serratus#",        "chest", 0.2, "12 0 3",      "clavicle#", 0.5, "0 -2 0",  150);	// depress / protract
		rag.DefineMuscle("deltoidAnterior#", "clavicle#", 0.6, "0 2 4",   "upperArm#", 0.4, "5 0 4",   300);	// arm forward
		rag.DefineMuscle("deltoidMiddle#",   "clavicle#", 0.9, "2 4 0",   "upperArm#", 0.4, "5 0 0",   350);	// arm out
		rag.DefineMuscle("deltoidPosterior#","clavicle#", 0.7, "0 2 -5",  "upperArm#", 0.4, "3 0 -4",  250);	// arm back
		rag.DefineMuscle("pectoralis#",      "chest", 0.5, "3 0 10",      "upperArm#", 0.15, "0 0 4",  400);	// arm across / in
		rag.DefineMuscle("latissimus#",      "spineLow", 0.5, "6 0 -9",   "upperArm#", 0.15, "-2 0 -2", 400);	// arm down / back

		// ELBOW + WRIST ------------------------------------------------------------------------
		rag.DefineMuscle("biceps#",          "clavicle#", 0.9, "0 0 3",   "foreArm#", 0.15, "0 0 3",   300);	// elbow (and shoulder) flex
		rag.DefineMuscle("brachialis#",      "upperArm#", 0.5, "0 0 3",   "foreArm#", 0.12, "0 0 2.5", 250);	// elbow flex
		rag.DefineMuscle("triceps#",         "upperArm#", 0.1, "0 0 -4",  "foreArm#", 0.0, "0 0 -4",   400);	// elbow extension
		rag.DefineMuscle("wristFlexor#",     "foreArm#", 0.3, "0 0 3",    "hand#", 0.3, "0 0 2",        80);
		rag.DefineMuscle("wristExtensor#",   "foreArm#", 0.3, "0 0 -3",   "hand#", 0.3, "0 0 -2",       60);

		// HIP ----------------------------------------------------------------------------------
		rag.DefineMuscle("iliopsoas#",       "spineLow", 0.3, "4 0 8",    "thigh#", 0.15, "-2 0 5",    900);	// hip flex (lever ~5 cm: 2.7 cm and 600 N could not lift the thigh)
		rag.DefineMuscle("rectusFemoris#",   "pelvis", 0.4, "8 0 12",     "shin#", 0.05, "0 0 5",      500);	// hip flex + knee ext
		rag.DefineMuscle("gluteusMaximus#",  "pelvis", 0.4, "6 0 -7",     "thigh#", 0.25, "3 0 -5",   1000);	// hip extension (lever ~7 cm, was 9)
		rag.DefineMuscle("gluteusMedius#",   "pelvis", 0.8, "14 0 -2",    "thigh#", 0.05, "7 0 0",     700);	// hip abduction
		rag.DefineMuscle("adductors#",       "pelvis", 0.1, "3 0 5",      "thigh#", 0.6, "-5 0 0",     800);	// hip adduction
		rag.DefineMuscle("hamstrings#",      "pelvis", 0.1, "6 0 -1",     "shin#", 0.1, "0 0 -5",      900);	// hip ext + knee flex (hip lever was 15 cm: every knee bend yanked the hip straight)

		// KNEE + ANKLE -------------------------------------------------------------------------
		rag.DefineMuscle("vasti#",           "thigh#", 0.3, "0 0 6",      "shin#", 0.05, "0 0 5",     1500);	// knee extension
		rag.DefineMuscle("gastrocnemius#",   "thigh#", 0.95, "0 0 -5",    "foot#", 0.0, "0 -4 -6",     800);	// knee flex + toes down
		rag.DefineMuscle("soleus#",          "shin#", 0.3, "0 0 -5",      "foot#", 0.0, "0 -4 -6",     900);	// toes down
		rag.DefineMuscle("tibialisAnterior#","shin#", 0.3, "0 0 5",       "foot#", 0.5, "0 3 0",       300);	// toes up
	}

	//! 11 BODIES (pelvis, chest = whole spine + shoulder blades, head = neck + head, upperArm#, foreArm# = forearm +
	//! hand, thigh#, shin# = shin + foot): the same muscles by NAME (so the balance net's outputs map straight
	//! across), attached along the merged bodies. No ankle / wrist / shoulder blade: soleus, tibialis, wrist
	//! muscles and serratus are left out; the deltoids, biceps and trapezius start on the chest at the shoulder.
	static void DefineSimple(ARAG_RagdollEntity rag)
	{
		// TRUNK (chest runs Spine1 -> Neck1)
		rag.DefineMuscle("rectusAbdominis#",   "pelvis", 0.6, "5 0 10",   "chest", 0.45, "6 0 10",   400);
		rag.DefineMuscle("erectorSpinae#",     "pelvis", 0.7, "4 0 -10",  "chest", 0.75, "4 0 -10",  600);
		rag.DefineMuscle("externalOblique#",   "pelvis", 0.8, "-5 0 9",   "chest", 0.4, "12 0 6",    300);
		rag.DefineMuscle("internalOblique#",   "pelvis", 0.8, "12 0 4",   "chest", 0.4, "-4 0 8",    300);
		rag.DefineMuscle("quadratusLumborum#", "pelvis", 0.9, "12 0 -3",  "chest", 0.25, "10 0 -3",  250);

		// NECK (head runs Neck1 -> top of the head)
		rag.DefineMuscle("sternocleidomastoid#", "chest", 0.95, "4 0 8",  "head", 0.45, "6 0 -2",    120);
		rag.DefineMuscle("neckExtensor#",        "chest", 0.9, "5 0 -8",  "head", 0.5, "3 0 -7",     150);
		rag.DefineMuscle("longusColli#",         "chest", 1.0, "2 0 3",   "head", 0.35, "2 0 3",      60);

		// SHOULDER (from the chest at the shoulder)
		rag.DefineMuscle("trapeziusUpper#",  "head", 0.1, "3 0 -3",       "upperArm#", 0.0, "0 3 -2",  200);
		rag.DefineMuscle("deltoidAnterior#", "chest", 0.95, "14 2 4",     "upperArm#", 0.4, "5 0 4",   300);
		rag.DefineMuscle("deltoidMiddle#",   "chest", 1.0, "17 4 0",      "upperArm#", 0.4, "5 0 0",   350);
		rag.DefineMuscle("deltoidPosterior#","chest", 0.95, "14 2 -5",    "upperArm#", 0.4, "3 0 -4",  250);
		rag.DefineMuscle("pectoralis#",      "chest", 0.8, "3 0 10",      "upperArm#", 0.15, "0 0 4",  400);
		rag.DefineMuscle("latissimus#",      "chest", 0.2, "6 0 -9",      "upperArm#", 0.15, "-2 0 -2", 400);

		// ELBOW (forearm runs elbow -> fingertips)
		rag.DefineMuscle("biceps#",          "chest", 0.95, "14 0 3",     "foreArm#", 0.12, "0 0 3",   300);
		rag.DefineMuscle("brachialis#",      "upperArm#", 0.5, "0 0 3",   "foreArm#", 0.1, "0 0 2.5",  250);
		rag.DefineMuscle("triceps#",         "upperArm#", 0.1, "0 0 -4",  "foreArm#", 0.0, "0 0 -4",   400);

		// HIP (unchanged bodies)
		rag.DefineMuscle("iliopsoas#",       "chest", 0.1, "4 0 8",       "thigh#", 0.15, "-2 0 5",    900);
		rag.DefineMuscle("rectusFemoris#",   "pelvis", 0.4, "8 0 12",     "shin#", 0.05, "0 0 5",      500);
		rag.DefineMuscle("gluteusMaximus#",  "pelvis", 0.4, "6 0 -7",     "thigh#", 0.25, "3 0 -5",   1000);
		rag.DefineMuscle("gluteusMedius#",   "pelvis", 0.8, "14 0 -2",    "thigh#", 0.05, "7 0 0",     700);
		rag.DefineMuscle("adductors#",       "pelvis", 0.1, "3 0 5",      "thigh#", 0.6, "-5 0 0",     800);
		rag.DefineMuscle("hamstrings#",      "pelvis", 0.1, "6 0 -1",     "shin#", 0.1, "0 0 -5",      900);

		// KNEE (no ankle: the calf only bends the knee)
		rag.DefineMuscle("vasti#",           "thigh#", 0.3, "0 0 6",      "shin#", 0.05, "0 0 5",     1500);
		if (rag.m_bSprungAnkles)
		{
			// 11 + ANKLES: separate feet - the 20-body's calf / shin muscles drive the foot's toes up / down
			// (the ankle's sideways roll stays on its spring)
			rag.DefineMuscle("gastrocnemius#",   "thigh#", 0.95, "0 0 -5",    "foot#", 0.0, "0 -4 -6",     800);	// knee flex + toes down
			rag.DefineMuscle("soleus#",          "shin#", 0.3, "0 0 -5",      "foot#", 0.0, "0 -4 -6",     900);	// toes down
			rag.DefineMuscle("tibialisAnterior#","shin#", 0.3, "0 0 5",       "foot#", 0.5, "0 3 0",       300);	// toes up
			return;
		}
		rag.DefineMuscle("gastrocnemius#",   "thigh#", 0.95, "0 0 -5",    "shin#", 0.6, "0 0 -5",      800);
	}
}
