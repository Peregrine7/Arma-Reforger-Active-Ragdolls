//------------------------------------------------------------------------------------------------
//! RELEASE TEST (Ragdoll Test Strategy, Part 1): the "releasetest" lab job runs named CASES side by side on a
//! test course built at run time, records every test ragdoll each frame (ARAG_TestProbe) and writes, per case,
//! <case>.csv (per frame) and <case>.txt (key = value summary) to $profile:ARAG_Tests/release/<run>/<suite>/.
//! release_test.py sends the jobs, evaluates them against release_thresholds.json and writes the report.
//------------------------------------------------------------------------------------------------

//! the course: static boxes beside the director (the ramps are on his right, these on his left)
class ARAG_TestCourse
{
	static const float SLAB_H = 1.0;		//!< m: the raised floor's top above the terrain
	protected static ref array<IEntity> s_aBoxes;
	protected static ref array<vector> s_aBoxC = {};	//!< centre per box (they have no mesh: drawn as outlines)
	protected static ref array<vector> s_aBoxS = {};
	protected static BaseWorld s_World;
	static vector s_vBase;		//!< where the course starts (ground, world)
	static vector s_vFwd;		//!< along the course
	static vector s_vRight;

	static bool Exists()
	{
		return s_aBoxes && !s_aBoxes.IsEmpty() && s_World == GetGame().GetWorld();
	}

	//! station k along the course (8 m apart), side offset, on the terrain
	static vector Station(int k, float side = 0)
	{
		vector p = s_vBase + s_vFwd * (8.0 * k) + s_vRight * side;
		p[1] = GetGame().GetWorld().GetSurfaceY(p[0], p[2]);
		return p;
	}

	static bool Build(ARAG_TestDirectorEntity dir)
	{
		if (Exists())
			return true;
		s_aBoxes = {};
		s_aBoxC.Clear();
		s_aBoxS.Clear();
		s_World = GetGame().GetWorld();
		vector m[4];
		dir.GetWorldTransform(m);
		s_vFwd = m[2];
		s_vFwd[1] = 0;
		s_vFwd.Normalize();
		s_vRight = Vector(s_vFwd[2], 0, -s_vFwd[0]);
		s_vBase = m[3] - s_vRight * 25 + s_vFwd * 10;
		// station 0: flat terrain (nothing built) - 1: SLAB - 2: WALL - 3: TABLE - 4: STAIRS
		vector p1 = Station(1);
		Box(p1 + Vector(0, SLAB_H - 0.15, 0), Vector(4, 0.3, 4));
		vector p2 = Station(2);
		Box(p2 + Vector(0, 1.25, 0) + s_vFwd * 0.15, Vector(4, 2.5, 0.3));
		vector p3 = Station(3);
		Box(p3 + Vector(0, 0.375, 0) + s_vFwd * 0.8, Vector(1.6, 0.75, 0.8));
		vector p4 = Station(4);
		for (int s = 0; s < 6; s++)
		{
			float hs = 0.18 * (s + 1);
			Box(p4 + Vector(0, hs * 0.5, 0) - s_vFwd * (0.3 * s), Vector(2, hs, 0.3));
		}
		Print(string.Format("[ActiveRagdoll][test] course built: %1 boxes at %2", s_aBoxes.Count(), s_vBase), LogLevel.WARNING);
		return true;
	}

	//! the top of the stairs (station 4) and the slab centre (station 1)
	static vector StairsTop()
	{
		return Station(4) - s_vFwd * 1.5 + Vector(0, 0.18 * 6, 0);
	}

	protected static void Box(vector centre, vector size)
	{
		EntitySpawnParams p = new EntitySpawnParams();
		p.TransformMode = ETransformMode.WORLD;
		p.Transform[0] = s_vRight;
		p.Transform[1] = vector.Up;
		p.Transform[2] = s_vFwd;
		p.Transform[3] = centre;
		IEntity e = GetGame().SpawnEntity(ARAG_LabFloor, GetGame().GetWorld(), p);
		if (!e)
			return;
		ref PhysicsGeomDef geoms[1];
		autoptr PhysicsGeomDef gd = new PhysicsGeomDef("", PhysicsGeom.CreateBox(size), ARAG_BenchLane.MAT_GRIP, EPhysicsLayerPresets.Main | EPhysicsLayerDefs.Ragdoll | EPhysicsLayerDefs.Dynamic);
		geoms[0] = gd;
		if (!Physics.CreateStaticEx(e, geoms))
		{
			SCR_EntityHelper.DeleteEntityAndChildren(e);
			return;
		}
		s_aBoxes.Insert(e);
		s_aBoxC.Insert(centre);
		s_aBoxS.Insert(size);
	}

	//! the course's boxes as outlines (physics only, no mesh) - drawn every frame while the release test runs
	static void Draw()
	{
		if (!Exists())
			return;
		for (int i = 0; i < s_aBoxC.Count(); i++)
		{
			vector c = s_aBoxC[i];
			vector h = s_aBoxS[i] * 0.5;
			vector x = s_vRight * h[0];
			vector y = vector.Up * h[1];
			vector z = s_vFwd * h[2];
			vector p[16];
			p[0] = c - x - y - z;
			p[1] = c + x - y - z;
			p[2] = c + x - y + z;
			p[3] = c - x - y + z;
			p[4] = c - x - y - z;
			p[5] = c - x + y - z;
			p[6] = c + x + y - z;
			p[7] = c + x - y - z;
			p[8] = c + x + y - z;
			p[9] = c + x + y + z;
			p[10] = c + x - y + z;
			p[11] = c + x + y + z;
			p[12] = c - x + y + z;
			p[13] = c - x - y + z;
			p[14] = c - x + y + z;
			p[15] = c - x + y - z;
			Shape.CreateLines(0xff40c0ff, ShapeFlags.ONCE, p, 16);
		}
	}

	//! TRACE DIAGNOSTIC: which query / layer mask / flags actually find the course's slab (our world contacts
	//! found nothing in the first release test). One line per combination: return value, entity hit, normal.
	static string ProbeTraces()
	{
		BaseWorld w = GetGame().GetWorld();
		vector c = Station(1);
		float top = c[1] + SLAB_H;
		array<int> masks = {EPhysicsLayerDefs.Ragdoll, EPhysicsLayerPresets.Main, EPhysicsLayerPresets.Projectile, EPhysicsLayerPresets.Character, EPhysicsLayerDefs.Character, EPhysicsLayerDefs.Projectile, 0xffffffff, 0};
		array<string> mn = {"Defs.Ragdoll", "Presets.Main", "Presets.Projectile", "Presets.Character", "Defs.Character", "Defs.Projectile", "all bits", "0"};
		array<int> flags = {TraceFlags.ENTS, TraceFlags.ENTS | TraceFlags.WORLD};
		array<string> fn = {"ENTS", "ENTS|WORLD"};
		string txt = string.Format("slab top %1, boxes %2\n", top, s_aBoxes.Count());
		for (int fi = 0; fi < flags.Count(); fi++)
		{
			for (int mi = 0; mi < masks.Count(); mi++)
			{
				// 1 overlap: a sphere inside the slab
				TraceSphere a = new TraceSphere();
				a.Start = Vector(c[0], top - 0.05, c[2]);
				a.End = a.Start;
				a.Radius = 0.1;
				a.Flags = flags[fi];
				a.LayerMask = masks[mi];
				float ra = w.TracePosition(a, null);
				// 2 swept sphere from 0.5 m above to 0.5 m into it
				TraceSphere b = new TraceSphere();
				b.Start = Vector(c[0], top + 0.5, c[2]);
				b.End = Vector(c[0], top - 0.5, c[2]);
				b.Radius = 0.1;
				b.Flags = flags[fi];
				b.LayerMask = masks[mi];
				float rb = w.TraceMove(b, null);
				// 3 ray, same path
				TraceParam r = new TraceParam();
				r.Start = b.Start;
				r.End = b.End;
				r.Flags = flags[fi];
				r.LayerMask = masks[mi];
				float rr = w.TraceMove(r, null);
				txt += string.Format("%1 %2 | overlap %3 ent %4 | sweep %5 ent %6 n %7 | ray %8 ent %9\n", fn[fi], mn[mi], ra, a.TraceEnt, rb, b.TraceEnt, b.TraceNorm, rr, r.TraceEnt);
			}
		}
		// the same box through TargetLayers instead of LayerMask
		TraceSphere t2 = new TraceSphere();
		t2.Start = Vector(c[0], top + 0.5, c[2]);
		t2.End = Vector(c[0], top - 0.5, c[2]);
		t2.Radius = 0.1;
		t2.Flags = TraceFlags.ENTS;
		t2.TargetLayers = EPhysicsLayerPresets.Main;
		float rt = w.TraceMove(t2, null);
		txt += string.Format("ENTS TargetLayers=Presets.Main | sweep %1 ent %2\n", rt, t2.TraceEnt);
		return txt;
	}
}

//------------------------------------------------------------------------------------------------
//! records one test ragdoll every frame: motion, clearance against ground and objects, state, joint errors
class ARAG_TestProbe
{
	ARAG_RagdollEntity m_Rag;
	protected ref FileHandle m_F;
	float m_fT;
	int m_iRows;
	// summary
	float m_fMinClear = 1e9;		//!< m, lowest sphere clearance (negative = inside)
	float m_fMaxSpeed;
	int m_iFailed;
	// joint error window (poses)
	float m_fErrFrom = 1e9;
	float m_fErrSum;
	float m_fErrMax;
	int m_iErrN;
	ref array<float> m_aLinkErr = {};	//!< per link, summed
	int m_iWoundLink = -1;		//!< hit reaction cases: the wound (link + its coords) and the hand that should grab it
	vector m_vWoundLoc;
	int m_iGrabHand = -1;
	ref array<int> m_aLinkErrN = {};
	// the commands this frame (C cases; zero otherwise): velocity (world), turn rate, stance, ground friction
	vector m_vCmdW;
	float m_fCmdW;
	float m_fCmdSt;
	float m_fCmdMu = 1;

	bool Open(string path, ARAG_RagdollEntity rag)
	{
		m_Rag = rag;
		m_F = FileIO.OpenFile(path, FileMode.WRITE);
		if (!m_F)
			return false;
		m_F.WriteLine("t,px,py,pz,vx,vy,vz,maxlink,ke,clear,touch,strength,asleep,failed,clamps,jerr_mean,jerr_max,gforce,hgt,grab,hands_head,fdt,mode,cvx,cvz,cw,cst,mu");
		return true;
	}

	//! the mean / max joint error (deg) of ACTIVE joints (kp > 1): target vs actual
	protected void JointError(ARAG_FsRagdoll fs, out float mean, out float mx, bool accumulate)
	{
		mean = 0;
		mx = 0;
		int n = 0;
		if (m_aLinkErr.Count() != fs.m_aL.Count())
		{
			m_aLinkErr.Clear();
			m_aLinkErrN.Clear();
			for (int z = 0; z < fs.m_aL.Count(); z++)
			{
				m_aLinkErr.Insert(0);
				m_aLinkErrN.Insert(0);
			}
		}
		for (int i = 0; i < fs.m_aL.Count(); i++)
		{
			ARAG_FsLink l = fs.m_aL[i];
			if (l.m_iType == 0 || l.m_vKpv[0] <= 1)
				continue;
			float e = 0;
			if (l.m_iType == 1)
			{
				float d = Math.AbsFloat(l.m_Q[0] * l.m_Qt[0] + l.m_Q[1] * l.m_Qt[1] + l.m_Q[2] * l.m_Qt[2] + l.m_Q[3] * l.m_Qt[3]);
				e = 2 * Math.Acos(Math.Clamp(d, 0, 1)) * Math.RAD2DEG;
			}
			else
				e = Math.AbsFloat(l.m_fAngT - l.m_fAng) * Math.RAD2DEG;
			mean += e;
			mx = Math.Max(mx, e);
			n++;
			if (accumulate)
			{
				m_aLinkErr[i] = m_aLinkErr[i] + e;
				m_aLinkErrN[i] = m_aLinkErrN[i] + 1;
			}
		}
		if (n > 0)
			mean /= n;
	}

	void Frame(float dt)
	{
		m_fT += dt;
		if (!m_F || !m_Rag)
			return;
		ARAG_FsRagdoll fs = m_Rag.m_Fs;
		if (!fs)
			return;
		if (m_Rag.m_bFsFailed)
			m_iFailed = 1;
		vector org = fs.m_vOrigin;
		vector pc = fs.ComWorld(0);
		ARAG_FsLink root = fs.m_aL[0];
		vector v = ARAG_FsRagdoll.MV(root.m_R, root.m_vQdL);
		float ke = 0;
		float clear = 1e9;
		int touch = 0;
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			vector vc = ARAG_FsRagdoll.MV(l.m_R, l.m_vVl + ARAG_FsRagdoll.Cr(l.m_vVw, l.m_vCom));
			ke += 0.5 * l.m_fMass * vc.LengthSq();
			for (int c = 0; c < l.m_aCp.Count(); c++)
			{
				vector cl = l.m_vP + ARAG_FsRagdoll.MV(l.m_R, l.m_aCp[c]);
				float r = l.m_aCr[c];
				clear = Math.Min(clear, (cl[1] - r) - fs.GroundY(cl));
				if (l.m_aWOn.Count() > c && l.m_aWOn[c])
				{
					touch++;
					clear = Math.Min(clear, vector.Dot(l.m_aWn[c], cl - l.m_aWq[c]) - r);
				}
			}
		}
		float ms = fs.MaxLinkSpeed();
		m_fMinClear = Math.Min(m_fMinClear, clear);
		m_fMaxSpeed = Math.Max(m_fMaxSpeed, ms);
		float jm;
		float jx;
		bool acc = m_fT >= m_fErrFrom;
		JointError(fs, jm, jx, acc);
		if (acc)
		{
			m_fErrSum += jm;
			m_fErrMax = Math.Max(m_fErrMax, jx);
			m_iErrN++;
		}
		float strength = 1;
		string mode = "limp";
		if (m_Rag.m_FsPose)
		{
			strength = m_Rag.m_FsPose.m_fStrength;
			mode = "pose:" + m_Rag.m_FsPose.Name();
		}
		else if (m_Rag.m_FsAmp)
		{
			strength = m_Rag.m_FsAmp.m_fStrength;
			mode = "net";
			if (m_Rag.m_bFalling)
				mode = "fall";
			if (m_Rag.m_FsAmp.m_bLimp)
				mode = "limp";
		}
		int asleep = 0;
		if (m_Rag.IsAsleep())
			asleep = 1;
		m_F.WriteLine(string.Format("%1,%2,%3,%4,%5,%6,%7,%8,%9,", m_fT, pc[0], pc[1], pc[2], v[0], v[1], v[2], ms, ke)
			+ string.Format("%1,%2,%3,%4,%5,%6,%7,%8,", clear, touch, strength, asleep, m_iFailed, fs.m_iClamped, jm, jx)
			+ string.Format("%1,%2,%3,%4,%5,%6,", fs.m_vForce[1] / (fs.TotalMass() * ARAG_FsRagdoll.G), pc[1] - org[1] - fs.SupportY(pc - org), Grab(fs), HandsHead(fs), dt, mode)
			+ string.Format("%1,%2,%3,%4,%5", m_vCmdW[0], m_vCmdW[2], m_fCmdW, m_fCmdSt, m_fCmdMu));
		m_iRows++;
	}

	//! m from the grabbing hand to the wound (-1: no wound)
	protected float Grab(ARAG_FsRagdoll fs)
	{
		if (m_iWoundLink < 0 || m_iGrabHand < 0)
			return -1;
		ARAG_FsLink wl = fs.m_aL[m_iWoundLink];
		vector wp = wl.m_vP + ARAG_FsRagdoll.MV(wl.m_R, m_vWoundLoc);
		return vector.Distance(wp, fs.ComLocal(m_iGrabHand));
	}

	//! mean distance of both hands to the head (m) - hands-to-face blends
	protected float HandsHead(ARAG_FsRagdoll fs)
	{
		int hd = fs.Find("head");
		int hl = fs.Find("handL");
		int hr = fs.Find("handR");
		if (hd < 0 || hl < 0 || hr < 0)
			return -1;
		vector h = fs.ComLocal(hd);
		return 0.5 * (vector.Distance(h, fs.ComLocal(hl)) + vector.Distance(h, fs.ComLocal(hr)));
	}

	float ErrMean()
	{
		if (m_iErrN == 0)
			return -1;
		return m_fErrSum / m_iErrN;
	}

	//! per-link mean joint error over the window: "name:deg name:deg ..."
	string LinkErrors(ARAG_FsRagdoll fs)
	{
		string s = "";
		if (!fs)
			return s;
		for (int i = 0; i < m_aLinkErr.Count() && i < fs.m_aL.Count(); i++)
		{
			if (m_aLinkErrN[i] == 0)
				continue;
			s += string.Format(" %1:%2", fs.m_aL[i].m_sName, Math.Round(m_aLinkErr[i] / m_aLinkErrN[i] * 10) * 0.1);
		}
		return s;
	}

	void Close()
	{
		if (m_F)
			m_F.Close();
		m_F = null;
	}
}

//------------------------------------------------------------------------------------------------
class ARAG_ReleaseCase
{
	string m_sName;
	vector m_vPos;
	vector m_vFwd;
	bool m_bAbs;			//!< m_vPos height as given (on a box), else on the ground there
	vector m_vPush;			//!< impulse at the chest once our solver runs (N s, world)
	string m_sPose = "";		//!< a pose after m_fPoseAt s (P cases)
	float m_fPoseAt = 2.0;
	float m_fDur = 8.0;
	bool m_bNet;			//!< the walk / crouch net drives him (else limp)
	bool m_bNoFallNet;		//!< ...without the fall handler (comparison)
	bool m_bTraceProbe;		//!< no soldier: the trace diagnostic (w0_trace)
	vector m_vGoal;			//!< net goal (right, 0, forward) m/s in his facing
	float m_fHitEvery;		//!< > 0: a bullet-like hit every this many s (after m_fPushAt), random links
	float m_fHitJ = 8;		//!< N s per hit
	int m_iWoundSide;		//!< -1 / 1: one upper-chest shot on that side at m_fPushAt (the grab test)
	float m_fNextHit;
	string m_sBlend = "";		//!< a pose blended weakly over the net: name, weight, length, from m_fPushAt
	float m_fBlendW;
	float m_fBlendDur;
	bool m_bBlended;
	float m_fPushAt = 0.05;	//!< s on our solver before the push
	// STARTING STATE (S cases): the game moves him before the take-over, the net keeps doing it (goal = his motion)
	string m_sMove = "";		//!< "fwd:1" = the game's walk forward (speed 1 walk, 2 run), "back" / "left" / "right"
	bool m_bCrouch;			//!< crouched (the clips' dynamic stance 0.4) before the take-over
	float m_fWalkUp = 2.5;		//!< s of the game's own motion before the take-over
	bool m_bGoalMotion;		//!< the net's goal = his velocity at the take-over
	// COMMANDS (C cases, as command_tests.py): a program of the character's commands over time on our solver
	string m_sCmd = "";		//!< start_stop, speed_ramp, reversal, turn_spot, circle, crouch, crouch_walk, walk_crouch, walk
	float m_fIceMu = 1;		//!< "walk" with ice: the ground's friction for 4.5-8.5 s
	float m_fYaw;			//!< the character's heading (rad, atan2(x, z)), integrated by the turn-rate command
	// run state
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	ref ARAG_TestProbe m_Probe;
	int m_iState;
	float m_fT;
	bool m_bPushed;
	string m_sNote = "";
	float m_fSurfaceY;		//!< the surface he should end up on (slab top, ground)
}

class ARAG_ReleaseTest
{
	static const string ROOT = "$profile:ARAG_Tests/release/";
	protected ARAG_TestDirectorEntity m_Dir;
	protected ref array<ref ARAG_ReleaseCase> m_aCases = {};
	protected string m_sDir;
	protected string m_sSuite;
	bool m_bDone;

	//! the LIVE positions (pelvis once ours, else the soldier) - the camera follows these; spread = their extent
	bool LiveCentre(out vector centre, out float spread)
	{
		array<vector> ps = {};
		foreach (ARAG_ReleaseCase rc : m_aCases)
		{
			if (rc.m_iState >= 9 || rc.m_bTraceProbe)
				continue;
			if (rc.m_Rag && rc.m_Rag.m_Fs && !rc.m_Rag.m_bFsFailed)
				ps.Insert(rc.m_Rag.m_Fs.ComWorld(0));
			else if (rc.m_Soldier)
				ps.Insert(rc.m_Soldier.GetOrigin() + Vector(0, 0.9, 0));
		}
		if (ps.IsEmpty())
			return false;
		centre = vector.Zero;
		foreach (vector p : ps)
			centre = centre + p;
		centre = centre / ps.Count();
		spread = 0;
		foreach (vector q : ps)
			spread = Math.Max(spread, vector.Distance(q, centre));
		return true;
	}

	//! where this batch's soldiers are (the camera looks there)
	vector Centroid()
	{
		vector c = vector.Zero;
		int n = 0;
		foreach (ARAG_ReleaseCase rc : m_aCases)
		{
			if (rc.m_bTraceProbe)
				continue;
			c = c + rc.m_vPos;
			n++;
		}
		if (n == 0)
			return ARAG_TestCourse.Station(1);
		return c / n;
	}

	//! one HUD line per case: phase and the ragdoll's state
	void HudLines(array<string> lines)
	{
		foreach (ARAG_ReleaseCase c : m_aCases)
		{
			string ph = "spawning";
			if (c.m_bTraceProbe)
				ph = "trace diagnostic";
			else if (c.m_iState == 1)
				ph = "standing (the game)";
			else if (c.m_iState == 2)
				ph = "our solver starting";
			else if (c.m_iState == 3)
			{
				ph = string.Format("%1 s", Math.Round(c.m_fT * 10) * 0.1);
				if (c.m_vPush.LengthSq() > 0 && !c.m_bPushed)
					ph += string.Format(" (push at %1 s)", c.m_fPushAt);
				if (c.m_Rag)
					ph += " | " + c.m_Rag.StateLine();
			}
			else if (c.m_iState == 9)
			{
				ph = "done";
				if (c.m_sNote.Length() > 0)
					ph += ": " + c.m_sNote;
			}
			lines.Insert(c.m_sName + ": " + ph);
		}
	}
	string m_sResult = "";

	void Start(ARAG_TestDirectorEntity dir, string run, string suite, string cases, float dur)
	{
		m_Dir = dir;
		m_sSuite = suite;
		if (!ARAG_SlopePatch.Exists())
			ARAG_SlopePatchBuild.Build(dir);
		ARAG_TestCourse.Build(dir);
		FileIO.MakeDirectory("$profile:ARAG_Tests");
		FileIO.MakeDirectory("$profile:ARAG_Tests/release");
		FileIO.MakeDirectory(ROOT + run);
		m_sDir = ROOT + run + "/" + suite + "/";
		FileIO.MakeDirectory(ROOT + run + "/" + suite);
		array<string> names = {};
		cases.Split(";", names, true);
		int slot = 0;
		foreach (string n : names)
		{
			string nm = n.Trim();
			ARAG_ReleaseCase c = Make(nm, slot);
			if (!c)
			{
				m_sResult += " unknown case " + nm;
				continue;
			}
			ARAG_TestMenu.Apply(c);
			if (dur > 0)
				c.m_fDur = dur;
			m_aCases.Insert(c);
			slot++;
		}
	}

	//! a case out of the box (the menu shows the defaults)
	ARAG_ReleaseCase MakeDefault(string n, int slot)
	{
		return Make(n, slot);
	}

	//! a case as it would run (the menu shows its settings)
	ARAG_ReleaseCase MakeCase(string n, int slot)
	{
		ARAG_ReleaseCase c = Make(n, slot);
		if (c)
			ARAG_TestMenu.Apply(c);
		return c;
	}

	//! the cases by name; slot = place in the batch (side by side on flat cases)
	protected ARAG_ReleaseCase Make(string n, int slot)
	{
		ARAG_ReleaseCase c = new ARAG_ReleaseCase();
		c.m_sName = n;
		c.m_vFwd = ARAG_TestCourse.s_vFwd;
		vector side = ARAG_TestCourse.s_vRight * (slot * 3.0 - 3.0);
		if (n == "w0_trace")
		{
			c.m_bTraceProbe = true;
			c.m_fDur = 1.0;
			return c;
		}
		if (n == "w2_flat")
			c.m_vPos = ARAG_TestCourse.Station(0) + side;
		else if (n == "w2_r4" || n == "w2_r8")
		{
			float tn = Math.Tan(4 * Math.DEG2RAD);
			if (n == "w2_r8")
				tn = Math.Tan(8 * Math.DEG2RAD);
			vector rp;
			vector up;
			float tu;
			if (!ARAG_SlopePatch.Spot(tn, slot * 3.0 - 3.0, 12, rp, up, tu))
				return null;
			c.m_vPos = rp;
			c.m_vFwd = up;
		}
		else if (n == "w3_slab")
		{
			c.m_vPos = ARAG_TestCourse.Station(1) + Vector(0, ARAG_TestCourse.SLAB_H + 0.02, 0);
			c.m_bAbs = true;
			c.m_fDur = 12;
		}
		else if (n == "w4_wall")
		{
			// 0.4 m in front of the wall, facing away, pushed back into it
			c.m_vPos = ARAG_TestCourse.Station(2) - ARAG_TestCourse.s_vFwd * 0.45;
			c.m_vFwd = -ARAG_TestCourse.s_vFwd;
			c.m_vPush = ARAG_TestCourse.s_vFwd * 45;
		}
		else if (n == "w4_table")
		{
			c.m_vPos = ARAG_TestCourse.Station(3) + ARAG_TestCourse.s_vFwd * 0.05;
			c.m_vPush = ARAG_TestCourse.s_vFwd * 40;
		}
		else if (n == "w4_stairs")
		{
			c.m_vPos = ARAG_TestCourse.StairsTop() + Vector(0, 0.02, 0);
			c.m_vFwd = ARAG_TestCourse.s_vFwd;
			c.m_bAbs = true;
			c.m_vPush = ARAG_TestCourse.s_vFwd * 40;
		}
		else if (n == "n3_shove20" || n == "n3_shove40")
		{
			// a standing soldier on the NET, shoved at the chest from behind: stays up, steps, settles
			c.m_vPos = ARAG_TestCourse.Station(0) + ARAG_TestCourse.s_vRight * (24 + slot * 3.0);
			c.m_bNet = true;
			float j = 20;
			if (n == "n3_shove40")
				j = 40;
			c.m_vPush = ARAG_TestCourse.s_vFwd * j;
			c.m_fPushAt = 1.0;
			c.m_fDur = 6;
		}
		else if (n == "f9_fall_net" || n == "f9_fall_nofallnet")
		{
			// the same knock-over (100 N s at the chest from the side): the FALL handler + net vs the walk net only
			c.m_vPos = ARAG_TestCourse.Station(0) + ARAG_TestCourse.s_vRight * (36 + slot * 3.0);
			c.m_bNet = true;
			c.m_bNoFallNet = n == "f9_fall_nofallnet";
			c.m_vPush = ARAG_TestCourse.s_vRight * 100;
			c.m_fPushAt = 1.0;
			c.m_fDur = 5;
		}
		else if (n.StartsWith("n1_"))
		{
			// WALKING DIRECTIONS on the net from standing: goal 1.4 m/s (1.0 sideways) fwd / back / left / right
			c.m_vPos = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vRight * (12 + slot * 4.0);
			c.m_bNet = true;
			c.m_fDur = 8;
			if (n == "n1_fwd")
				c.m_vGoal = Vector(0, 0, 1.4);
			else if (n == "n1_back")
				c.m_vGoal = Vector(0, 0, -1.0);
			else if (n == "n1_left")
				c.m_vGoal = Vector(-1.0, 0, 0);
			else if (n == "n1_right")
				c.m_vGoal = Vector(1.0, 0, 0);
			else
				return null;
		}
		else if (n.StartsWith("n4_back") || n.StartsWith("n4_side"))
		{
			// SHOVE LADDER: n4_back<J> from behind, n4_side<J> from his right, J in N s
			c.m_vPos = ARAG_TestCourse.Station(0) + ARAG_TestCourse.s_vRight * (24 + slot * 3.0) + ARAG_TestCourse.s_vFwd * 6;
			c.m_bNet = true;
			float jj = n.Substring(7, n.Length() - 7).ToFloat();
			if (n.StartsWith("n4_back"))
				c.m_vPush = ARAG_TestCourse.s_vFwd * jj;
			else
				c.m_vPush = -ARAG_TestCourse.s_vRight * jj;
			c.m_fPushAt = 1.0;
			c.m_fDur = 6;
		}
		else if (n == "n5_chest_l" || n == "n5_chest_r")
		{
			// HIT REACTION: one 8 N s shot to the upper chest on that side (our real hit path): stays up, grabs it
			c.m_vPos = ARAG_TestCourse.Station(0) + ARAG_TestCourse.s_vRight * (36 + slot * 3.0) + ARAG_TestCourse.s_vFwd * 6;
			c.m_bNet = true;
			c.m_iWoundSide = 1;
			if (n == "n5_chest_l")
				c.m_iWoundSide = -1;
			c.m_fPushAt = 1.0;
			c.m_fDur = 5;
		}
		else if (n == "n6_walk_hits")
		{
			// HITS WHILE WALKING: 8 N s every second at random links, walking forward
			c.m_vPos = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vRight * 28;
			c.m_bNet = true;
			c.m_vGoal = Vector(0, 0, 1.4);
			c.m_fHitEvery = 1.0;
			c.m_fPushAt = 1.0;
			c.m_fDur = 10;
		}
		else if (n == "n7_hands_weak" || n == "n7_attention_blip")
		{
			// WEAK POSE over the net: hands to face at 30 % for 3 s, or attention at 40 % for 0.5 s - he stays up
			c.m_vPos = ARAG_TestCourse.Station(0) + ARAG_TestCourse.s_vRight * 20 - ARAG_TestCourse.s_vFwd * 6;
			c.m_bNet = true;
			c.m_fPushAt = 1.5;
			c.m_fDur = 6;
			if (n == "n7_hands_weak")
			{
				c.m_sBlend = "HANDS TO FACE";
				c.m_fBlendW = 0.9;
				c.m_fBlendDur = 1.5;
			}
			else
			{
				c.m_sBlend = "ATTENTION";
				c.m_fBlendW = 0.9;
				c.m_fBlendDur = 0.5;
			}
		}
		else if (n.StartsWith("l1_"))
		{
			// LOAD: 8 standing soldiers on the net at once, a 20 N s shove each (frame time, budget, no failures)
			c.m_vPos = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vFwd * 8 + ARAG_TestCourse.s_vRight * (slot * 2.5 - 9);
			c.m_bNet = true;
			c.m_vPush = ARAG_TestCourse.s_vFwd * 20;
			c.m_fPushAt = 1.0;
			c.m_fDur = 6;
		}
		else if (n.StartsWith("s1_") || n.StartsWith("s2_") || n.StartsWith("s3_"))
		{
			// STARTING STATES: the game walks / runs / crouches him for m_fWalkUp s, then ours; the net keeps his motion
			// s1_walk_<dir> walking, s2_run_fwd running (faster than the net's trained range: what happens), s3_crouch_* crouched
			c.m_vPos = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vRight * (12 + slot * 4.0);
			c.m_bNet = true;
			c.m_bGoalMotion = true;
			c.m_fDur = 6;
			if (n == "s1_walk_fwd")
				c.m_sMove = "fwd:1";
			else if (n == "s1_walk_back")
				c.m_sMove = "back:1";
			else if (n == "s1_walk_left")
				c.m_sMove = "left:1";
			else if (n == "s1_walk_right")
				c.m_sMove = "right:1";
			else if (n == "s2_run_fwd")
				c.m_sMove = "fwd:2";
			else if (n == "s3_crouch_idle")
				c.m_bCrouch = true;
			else if (n == "s3_crouch_fwd")
			{
				c.m_bCrouch = true;
				c.m_sMove = "fwd:1";
			}
			else
				return null;
		}
		else if (n.StartsWith("c") && n.IndexOf("_") >= 2 && n.Substring(1, 1).ToInt() > 0)
		{
			// COMMANDS (command_tests.py in game): from standing, the character's commands change over time
			c.m_vPos = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vRight * 28;
			c.m_bNet = true;
			c.m_fDur = 12;
			if (n == "c1_start_stop")
			{
				c.m_sCmd = "start_stop";
				c.m_fDur = 15;
			}
			else if (n == "c2_speed_ramp")
			{
				c.m_sCmd = "speed_ramp";
				c.m_fDur = 16;
			}
			else if (n == "c3_reversal")
			{
				c.m_sCmd = "reversal";
				c.m_fDur = 20;
			}
			else if (n == "c4_turn_spot")
				c.m_sCmd = "turn_spot";
			else if (n == "c5_circle")
			{
				c.m_sCmd = "circle";
				c.m_fDur = 16;
			}
			else if (n == "c6_crouch")
				c.m_sCmd = "crouch";
			else if (n == "c7_crouch_walk")
			{
				c.m_sCmd = "crouch_walk";
				c.m_fDur = 16;
			}
			else if (n == "c8_walk_crouch")
			{
				c.m_sCmd = "walk_crouch";
				c.m_fDur = 18;
			}
			else if (n == "c9_ice20" || n == "c9_ice10")
			{
				c.m_sCmd = "walk";
				c.m_fIceMu = 0.2;
				if (n == "c9_ice10")
					c.m_fIceMu = 0.1;
			}
			else if (n.StartsWith("c10_"))
			{
				// walking up / down the 4 or 8 degree ramp of the slope patch
				c.m_sCmd = "walk";
				c.m_fDur = 9;
				float st = Math.Tan(4 * Math.DEG2RAD);
				if (n.EndsWith("8"))
					st = Math.Tan(8 * Math.DEG2RAD);
				bool down = n.StartsWith("c10_down");
				float along = 3;
				if (down)
					along = ARAG_SlopePatch.LEN - 3;
				vector sp;
				vector uph;
				float tu2;
				if (!ARAG_SlopePatch.Spot(st, slot * 3.0 - 3.0, along, sp, uph, tu2))
					return null;
				c.m_vPos = sp;
				c.m_vFwd = uph;
				if (down)
					c.m_vFwd = -uph;
			}
			else
				return null;
		}
		else if (n.StartsWith("p1_"))
		{
			string pose = n.Substring(3, n.Length() - 3);
			pose.Replace("_", " ");
			pose.ToUpper();
			c.m_vPos = ARAG_TestCourse.Station(0) + ARAG_TestCourse.s_vRight * (12 + slot * 3.0);
			c.m_sPose = pose;
			c.m_fPoseAt = 2.0;
			c.m_fDur = 5.0;
		}
		else
			return null;
		return c;
	}

	void Update(float dt)
	{
		ARAG_TestCourse.Draw();
		if (m_bDone)
			return;
		bool all = true;
		foreach (ARAG_ReleaseCase c : m_aCases)
		{
			UpdateCase(c, dt);
			if (c.m_iState < 9)
				all = false;
		}
		if (all)
		{
			m_bDone = true;
			Clear();
		}
	}

	protected void UpdateCase(ARAG_ReleaseCase c, float dt)
	{
		c.m_fT += dt;
		if (c.m_bTraceProbe)
		{
			if (c.m_fT < c.m_fDur)
				return;
			string res = ARAG_TestCourse.ProbeTraces();
			Print("[ActiveRagdoll][test] TRACE DIAGNOSTIC\n" + res, LogLevel.WARNING);
			FileHandle tf = FileIO.OpenFile(m_sDir + c.m_sName + ".probe", FileMode.WRITE);
			if (tf)
			{
				tf.WriteLine(res);
				tf.Close();
			}
			End(c, "");
			return;
		}
		if (c.m_iState == 0)
		{
			if (c.m_bAbs)
				c.m_Soldier = m_Dir.TestSpawnAbs(c.m_vPos, c.m_vFwd);
			else
				c.m_Soldier = m_Dir.TestSpawnAt(c.m_vPos, c.m_vFwd);
			if (!c.m_Soldier)
			{
				End(c, "soldier did not spawn");
				return;
			}
			c.m_iState = 1;
			c.m_fT = 0;
			return;
		}
		if (c.m_iState == 1)
		{
			// a second on his feet (the game settles him), then ours; S cases: first the game moves / crouches him
			float wait = 1.0;
			if (c.m_sMove.Length() > 0 || c.m_bCrouch)
				wait = 1.0 + c.m_fWalkUp;
			if (c.m_fT < wait)
			{
				DriveGame(c);
				return;
			}
			vector so = c.m_Soldier.GetOrigin();
			c.m_fSurfaceY = so[1];
			c.m_Rag = ARAG_RagdollEntity.ReplaceCharacter(c.m_Soldier, false, false);
			if (!c.m_Rag)
			{
				End(c, "take-over failed");
				return;
			}
			c.m_Rag.m_bQuiet = true;
			c.m_Rag.m_bFsAuto = true;
			c.m_Rag.m_bFsBalance = c.m_bNet;
			c.m_Rag.m_bFate = false;
			c.m_Rag.m_bNoFallNet = c.m_bNoFallNet;
			if (c.m_bNet)
			{
				c.m_Rag.m_sFsPolicy = ARAG_RagdollSettings.s_sFsPolicy;
				c.m_Rag.m_bFsGoalFromMotion = c.m_bGoalMotion;
				c.m_Rag.m_vFsGoal = c.m_vGoal;
			}
			c.m_fYaw = Math.Atan2(c.m_vFwd[0], c.m_vFwd[2]);
			c.m_Rag.m_sTag = c.m_sName;
			c.m_iState = 2;
			c.m_fT = 0;
			return;
		}
		if (c.m_iState == 2)
		{
			// wait for our solver
			if (!c.m_Rag)
			{
				End(c, "ragdoll gone");
				return;
			}
			if (!c.m_Rag.m_Fs)
			{
				if (c.m_fT > 5)
					End(c, "our solver never started");
				return;
			}
			c.m_Probe = new ARAG_TestProbe();
			c.m_Probe.Open(m_sDir + c.m_sName + ".csv", c.m_Rag);
			if (c.m_sPose.Length() > 0)
				c.m_Probe.m_fErrFrom = c.m_fPoseAt + 1.5;
			c.m_iState = 3;
			c.m_fT = 0;
			return;
		}
		if (c.m_iState == 3)
		{
			if (!c.m_Rag || !c.m_Rag.m_Fs)
			{
				End(c, "ragdoll gone");
				return;
			}
			if (!c.m_bPushed && c.m_vPush.LengthSq() > 0 && c.m_fT > c.m_fPushAt)
			{
				c.m_bPushed = true;
				int ci = c.m_Rag.m_Fs.Find("chest");
				if (ci >= 0)
					c.m_Rag.m_Fs.AddImpulse(ci, c.m_Rag.m_Fs.ComWorld(ci), c.m_vPush);
			}
			if (c.m_iWoundSide != 0 && !c.m_bPushed && c.m_fT > c.m_fPushAt)
			{
				c.m_bPushed = true;
				Shoot(c, "chest", Vector(0.12 * c.m_iWoundSide, 0.02, 0.1), true);
			}
			if (c.m_fHitEvery > 0 && c.m_fT > c.m_fPushAt && c.m_fT >= c.m_fNextHit)
			{
				c.m_fNextHit = c.m_fT + c.m_fHitEvery;
				array<string> hl = {"chest", "spineLow", "pelvis", "thighL", "thighR", "upperArmL", "upperArmR", "head"};
				Shoot(c, hl[Math.RandomInt(0, hl.Count())], Vector(Math.RandomFloat(-0.08, 0.08), 0, Math.RandomFloat(-0.1, 0.1)), false);
			}
			if (c.m_sBlend.Length() > 0 && !c.m_bBlended && c.m_fT >= c.m_fPushAt)
			{
				c.m_bBlended = true;
				c.m_Rag.BlendPose(c.m_sBlend, c.m_fBlendW, c.m_fBlendDur);
			}
			if (c.m_sPose.Length() > 0 && !c.m_Rag.m_FsPose && c.m_fT >= c.m_fPoseAt)
			{
				ARAG_FsPoseDriver d = new ARAG_FsPoseDriver();
				d.Add(ARAG_FsPose.ByName(c.m_sPose));
				c.m_Rag.m_FsPose = d;
			}
			if (c.m_sCmd.Length() > 0)
				Command(c, dt);
			c.m_Probe.Frame(dt);
			if (c.m_fT >= c.m_fDur)
				End(c, "");
		}
	}

	//! S cases before the take-over: the game's own walk / run (his controller, every frame) and crouch
	protected void DriveGame(ARAG_ReleaseCase c)
	{
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(c.m_Soldier);
		if (!ch || !ch.GetCharacterController())
			return;
		CharacterControllerComponent cc = ch.GetCharacterController();
		if (c.m_bCrouch)
		{
			// the crouch the clips were recorded in: dynamic stance 0.4 (ForceStance alone keeps him standing)
			cc.ForceStance(ECharacterStance.CROUCH);
			cc.SetDynamicStance(0.4);
		}
		if (c.m_sMove.Length() == 0 || c.m_fT < 0.5)
			return;
		array<string> parts = {};
		c.m_sMove.Split(":", parts, true);
		float speed = 1;
		if (parts.Count() > 1)
			speed = parts[1].ToFloat();
		vector dir = vector.Forward;
		if (parts[0] == "back")
			dir = vector.Forward * -1;
		else if (parts[0] == "left")
			dir = vector.Right * -1;
		else if (parts[0] == "right")
			dir = vector.Right;
		cc.SetMovement(speed, dir);
	}

	//! 0 before t0, 1 after t0 + dur, sin^2 between (command_tests.ramp)
	protected static float Ease(float t, float t0, float dur)
	{
		float u = Math.Clamp((t - t0) / dur, 0, 1);
		float s = Math.Sin(0.5 * Math.PI * u);
		return s * s;
	}

	//! C cases, every frame: the character's commands at this moment -> the net (velocity in the character frame
	//! turned to world by his heading, turn rate, stance) and the ground's friction. Every velocity / turn change
	//! eases over 2 s as in command_tests.py; the stance switches at once, as the game's does.
	protected void Command(ARAG_ReleaseCase c, float dt)
	{
		float t = c.m_fT;
		float E = 2.0;
		float VW = 1.47;		// the walk clips' speed (m/s)
		float VC = 1.22;		// crouch_fwd's
		float vr = 0;
		float vf = 0;
		float w = 0;
		float st = 0;
		float mu = 1;
		switch (c.m_sCmd)
		{
			case "start_stop":		// standing 1.5 s, forward, cross-fade to right at 6.5 s, stop at 11.5 s
				vf = VW * (Ease(t, 1.5, E) - Ease(t, 6.5, E));
				vr = 0.98 * (Ease(t, 6.5, E) - Ease(t, 11.5, E));
				break;
			case "speed_ramp":		// 0 -> 1.3 x walking over 1-7 s, held, back to 0 over 9-15 s
				vf = 1.3 * VW * (Ease(t, 1, 6) - Ease(t, 9, 6));
				break;
			case "reversal":		// forward / back every 4 s (2 s change, 2 s held), stop at 17 s
				vf = VW * (Ease(t, 1, E) - 2 * Ease(t, 5, E) + 2 * Ease(t, 9, E) - 2 * Ease(t, 13, E) + Ease(t, 17, E));
				break;
			case "turn_spot":		// standing, 1 rad/s turn from 1 s to 9 s
				w = Ease(t, 1, E) - Ease(t, 9, E);
				break;
			case "circle":			// walking from 1 s, into a 4 m circle to the left from 4 s
				vf = VW * Ease(t, 1, E);
				w = VW / 4.0 * Ease(t, 4, E);
				break;
			case "crouch":			// crouch at 1.5 s, stand at 8 s, in place
				if (t >= 1.5 && t < 8)
					st = 1;
				break;
			case "crouch_walk":		// crouch at 1 s, crouch-walk forward 4-10 s, stand at 13 s
				if (t >= 1 && t < 13)
					st = 1;
				vf = VC * (Ease(t, 4, E) - Ease(t, 10, E));
				break;
			case "walk_crouch":		// walking from 1 s, crouch at 5 s, stand at 10 s, stop at 14 s
				vf = VW * (Ease(t, 1, E) - Ease(t, 14, E));
				if (t >= 5 && t < 10)
					st = 1;
				break;
			case "walk":			// walking from 1 s (ice: the friction drops 4.5-8.5 s)
				vf = VW * Ease(t, 1, E);
				if (t >= 4.5 && t < 8.5)
					mu = c.m_fIceMu;
				break;
		}
		ARAG_FsAmpPolicy amp = c.m_Rag.m_FsAmp;
		ARAG_FsStudentPolicy stu = ARAG_FsStudentPolicy.Cast(amp);
		// the character's heading: the student's own (it integrates the same turn rate), else ours
		c.m_fYaw = c.m_fYaw + w * dt;
		if (stu)
		{
			stu.m_fCharW = w;
			c.m_fYaw = stu.CharYaw();
		}
		vector fw = Vector(Math.Sin(c.m_fYaw), 0, Math.Cos(c.m_fYaw));
		vector rt = Vector(Math.Cos(c.m_fYaw), 0, -Math.Sin(c.m_fYaw));
		vector vw = rt * vr + fw * vf;
		if (amp && !c.m_Rag.m_bFalling)
		{
			amp.m_vGoalW = vw;
			amp.m_fStance = st;
		}
		c.m_Rag.m_Fs.m_fMu = mu;
		c.m_Probe.m_vCmdW = vw;
		c.m_Probe.m_fCmdW = w;
		c.m_Probe.m_fCmdSt = st;
		c.m_Probe.m_fCmdMu = mu;
	}

	//! a bullet-like hit through the ragdoll's REAL hit path (impulse + the net's hit inputs), at a point in
	//! that link's coords, along the shot (from in front for the wound, random otherwise)
	protected void Shoot(ARAG_ReleaseCase c, string link, vector loc, bool wound)
	{
		ARAG_FsRagdoll fs = c.m_Rag.m_Fs;
		int li = fs.Find(link);
		if (li < 0)
			return;
		ARAG_FsLink l = fs.m_aL[li];
		vector pw = fs.m_vOrigin + l.m_vP + ARAG_FsRagdoll.MV(l.m_R, loc);
		vector dir = -ARAG_TestCourse.s_vFwd;
		if (!wound)
		{
			float a = Math.RandomFloat(0, Math.PI2);
			dir = Vector(Math.Cos(a), 0, Math.Sin(a));
		}
		ARAG_Hit h = new ARAG_Hit();
		h.m_Char = c.m_Soldier;
		h.m_vPos = pw;
		h.m_vJ = dir * c.m_fHitJ;
		h.m_iKind = ARAG_Hits.KIND_BULLET;
		h.m_fTime = ARAG_Hits.Now();
		if (link == "chest" || link == "spineHigh")
			h.m_iZone = ECharacterHitZoneGroup.UPPERTORSO;
		c.m_Rag.OnHit(h);
		if (wound && c.m_Probe)
		{
			c.m_Probe.m_iWoundLink = li;
			c.m_Probe.m_vWoundLoc = loc;
			if (c.m_iWoundSide < 0)
				c.m_Probe.m_iGrabHand = fs.Find("handL");
			else
				c.m_Probe.m_iGrabHand = fs.Find("handR");
		}
	}

	protected void End(ARAG_ReleaseCase c, string note)
	{
		c.m_sNote = note;
		c.m_iState = 9;
		FileHandle f = FileIO.OpenFile(m_sDir + c.m_sName + ".txt", FileMode.WRITE);
		if (f)
		{
			f.WriteLine("case = " + c.m_sName);
			f.WriteLine("suite = " + m_sSuite);
			string status = "ok";
			if (note.Length() > 0)
				status = "error";
			f.WriteLine("status = " + status);
			f.WriteLine("note = " + note);
			f.WriteLine("surface_y = " + c.m_fSurfaceY.ToString());
			if (c.m_Probe)
			{
				f.WriteLine("rows = " + c.m_Probe.m_iRows.ToString());
				f.WriteLine("min_clear = " + c.m_Probe.m_fMinClear.ToString());
				f.WriteLine("max_speed = " + c.m_Probe.m_fMaxSpeed.ToString());
				f.WriteLine("failed = " + c.m_Probe.m_iFailed.ToString());
				f.WriteLine("pose = " + c.m_sPose);
				f.WriteLine("jerr_mean = " + c.m_Probe.ErrMean().ToString());
				f.WriteLine("jerr_max = " + c.m_Probe.m_fErrMax.ToString());
				ARAG_FsRagdoll fs = null;
				if (c.m_Rag)
					fs = c.m_Rag.m_Fs;
				f.WriteLine("link_err =" + c.m_Probe.LinkErrors(fs));
				if (c.m_Rag && c.m_Rag.m_Fs)
					f.WriteLine("clamps = " + c.m_Rag.m_Fs.m_iClamped.ToString());
			}
			f.Close();
		}
		if (c.m_Probe)
			c.m_Probe.Close();
		m_sResult += string.Format(" %1:%2", c.m_sName, status_of(note));
	}

	protected static string status_of(string note)
	{
		if (note.Length() > 0)
			return "error";
		return "ok";
	}

	void Clear()
	{
		foreach (ARAG_ReleaseCase c : m_aCases)
		{
			if (c.m_Probe)
				c.m_Probe.Close();
			if (c.m_Rag)
				SCR_EntityHelper.DeleteEntityAndChildren(c.m_Rag);
			if (c.m_Soldier)
				SCR_EntityHelper.DeleteEntityAndChildren(c.m_Soldier);
		}
	}
}

//------------------------------------------------------------------------------------------------
//! RELEASE TEST director mode: runs EVERY suite's batches by itself (no Python needed), one batch at a time.
//! The run lands in $profile:ARAG_Tests/release/<run>/ and its name in release/latest.txt; then
//!   python release_test.py --eval latest
//! scores it. Keep BATCHES in step with SUITES in release_test.py.
class ARAG_ReleaseRun
{
	protected static ref array<string> BATCHES = {
		"world|w0_trace", "world|w2_flat", "world|w2_r4", "world|w2_r8", "world|w3_slab", "world|w4_wall", "world|w4_table", "world|w4_stairs",
		"poses|p1_fetal", "poses|p1_hands_to_face", "poses|p1_protective_curl", "poses|p1_brace", "poses|p1_standing", "poses|p1_attention",
		"poses|p1_face_cover", "poses|p1_neck_grab_l", "poses|p1_side_grab_l", "poses|p1_side_grab_r", "poses|p1_kick", "poses|p1_leg_pump",
		"starts|s1_walk_fwd", "starts|s1_walk_back", "starts|s1_walk_left", "starts|s1_walk_right", "starts|s2_run_fwd",
		"starts|s3_crouch_idle", "starts|s3_crouch_fwd",
		"commands|c1_start_stop", "commands|c2_speed_ramp", "commands|c3_reversal", "commands|c4_turn_spot", "commands|c5_circle",
		"commands|c6_crouch", "commands|c7_crouch_walk", "commands|c8_walk_crouch", "commands|c9_ice20", "commands|c9_ice10",
		"commands|c10_up4", "commands|c10_down4", "commands|c10_up8", "commands|c10_down8",
		"net|n3_shove20", "net|n3_shove40", "net|f9_fall_net", "net|f9_fall_nofallnet",
		"net|n1_fwd", "net|n1_back", "net|n1_left", "net|n1_right",
		"net|n4_back10", "net|n4_back20", "net|n4_back40", "net|n4_back60", "net|n4_back80", "net|n4_side40",
		"net|n5_chest_l", "net|n5_chest_r", "net|n6_walk_hits", "net|n7_hands_weak", "net|n7_attention_blip",
		"load|l1_a; l1_b; l1_c; l1_d; l1_e; l1_f; l1_g; l1_h"};
	protected ARAG_TestDirectorEntity m_Dir;
	protected ref ARAG_ReleaseTest m_Cur;
	protected ref array<string> m_aBatches = {};
	protected string m_sSummary = "";
	protected int m_iNext;
	protected string m_sRun;
	protected float m_fGap;
	bool m_bDone;

	static array<string> AllBatches()
	{
		return BATCHES;
	}

	static array<string> SuiteBatches(string suite)
	{
		array<string> out_ = {};
		foreach (string b : BATCHES)
		{
			if (b.StartsWith(suite + "|"))
				out_.Insert(b);
		}
		return out_;
	}

	//! the batch a test belongs to (the load test's batch runs all 8)
	static string BatchOf(string test)
	{
		foreach (string b : BATCHES)
		{
			array<string> parts = {};
			b.Split("|", parts, false);
			array<string> names = {};
			parts[1].Split(";", names, true);
			foreach (string n : names)
			{
				if (n.Trim() == test)
					return b;
			}
		}
		return "misc|" + test;
	}

	//! run these batches (the menu: one test, a suite, everything)
	void StartWith(ARAG_TestDirectorEntity dir, array<string> batches)
	{
		m_aBatches.Copy(batches);
		Begin(dir);
	}

	void Start(ARAG_TestDirectorEntity dir)
	{
		m_aBatches.Copy(BATCHES);
		Begin(dir);
	}

	string Status()
	{
		return m_sBatch;
	}

	string Summary()
	{
		return m_sRun + ":" + m_sSummary;
	}

	//! stop now (the soldiers go; what ran so far is on disk)
	void Abort()
	{
		if (m_Cur)
			m_Cur.Clear();
		m_Cur = null;
		m_bDone = true;
		WriteLatest();
	}

	protected void WriteLatest()
	{
		FileHandle f = FileIO.OpenFile(ARAG_ReleaseTest.ROOT + "latest.txt", FileMode.WRITE);
		if (f)
		{
			f.WriteLine(m_sRun);
			f.Close();
		}
	}

	protected void Begin(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		int y;
		int mo;
		int d;
		int h;
		int mi;
		int s;
		System.GetYearMonthDay(y, mo, d);
		System.GetHourMinuteSecond(h, mi, s);
		m_sRun = string.Format("wb_%1%2%3_%4%5%6", y, Pad(mo), Pad(d), Pad(h), Pad(mi), Pad(s));
		Print(string.Format("[ActiveRagdoll][test] RELEASE TEST %1: %2 batches", m_sRun, m_aBatches.Count()), LogLevel.WARNING);
	}

	protected static string Pad(int v)
	{
		if (v < 10)
			return "0" + v.ToString();
		return v.ToString();
	}

	void Update(float dt)
	{
		Hud();
		if (m_bDone)
			return;
		if (m_Cur)
		{
			m_Cur.Update(dt);
			if (!m_Cur.m_bDone)
				return;
			Print(string.Format("[ActiveRagdoll][test] batch %1 done:%2", m_iNext, m_Cur.m_sResult), LogLevel.WARNING);
			m_sSummary += m_Cur.m_sResult;
			m_Cur = null;
			m_fGap = 1.0;
		}
		m_fGap -= dt;
		if (m_fGap > 0)
			return;
		if (m_iNext >= m_aBatches.Count())
		{
			m_bDone = true;
			WriteLatest();
			Print(string.Format("[ActiveRagdoll][test] RELEASE TEST %1 finished - score it: python release_test.py --eval latest", m_sRun), LogLevel.WARNING);
			return;
		}
		array<string> parts = {};
		m_aBatches[m_iNext].Split("|", parts, false);
		m_iNext++;
		m_Cur = new ARAG_ReleaseTest();
		m_Cur.Start(m_Dir, m_sRun, parts[0], parts[1], 0);
		m_sBatch = string.Format("batch %1 / %2: %3 - %4", m_iNext, m_aBatches.Count(), parts[0], parts[1]);
		if (ARAG_RagdollSettings.s_bTestCam)
			ARAG_DirectorCam.FocusOn(m_Cur.Centroid(), 9);
	}

	protected string m_sBatch = "starting";

	//! every frame from the director: the HUD (and the course outlines)
	void Hud()
	{
		ARAG_TestCourse.Draw();
		if (!ARAG_RagdollSettings.s_bTestCam)
			return;
		vector lc;
		float spread;
		if (m_Cur && m_Cur.LiveCentre(lc, spread))
			ARAG_DirectorCam.FocusOn(lc, Math.Max(5, 2.2 * spread + 4));
		array<string> lines = {};
		if (m_Cur)
			m_Cur.HudLines(lines);
		string title = string.Format("RELEASE TEST %1 | %2", m_sRun, m_sBatch);
		if (m_bDone)
			title = string.Format("RELEASE TEST %1 finished - score it: python release_test.py --eval latest", m_sRun);
		ARAG_TestHud.Show(title, lines);
	}
}
