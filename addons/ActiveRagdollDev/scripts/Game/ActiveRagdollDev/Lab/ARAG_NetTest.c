//------------------------------------------------------------------------------------------------
//! NET TEST: the trained net (AMP, fs_distill.py) driving soldiers side by side, one per goal velocity, and
//! every solver step written to a test folder for playback (in game: PLAYBACK mode; in Python: enf_test.py).
//!
//!   $profile:ARAG_Tests/<name>/index.txt      net, duration, one "trial" line per soldier
//!   $profile:ARAG_Tests/<name>/summary.txt    the results table (time up, fell, speed along the goal, drift)
//!   $profile:ARAG_Tests/<name>/<trial>.csv    "#" preamble (links, parents, origin, goal), then per step:
//!                                             t, whole-body COM (local), per link origin (local) + quat w x y z
//!
//! Started by the director (mode NET TEST) or by Python through the JITTER LAB ("amptest" job, enf_test.py).
//------------------------------------------------------------------------------------------------
class ARAG_NetTestRec : ARAG_StepRecorder
{
	protected ref FileHandle m_F;
	int m_iSteps;
	float m_fH = 1.0 / 60.0;
	float m_fY0;			//!< pelvis height above the terrain at the start
	vector m_vSlope;		//!< the terrain gradient under him at the start (rise per m, world x / z)
	float m_fFellT = -1;	//!< first time the pelvis was 0.3 m below its start (-1 = never)
	vector m_vCom0;
	vector m_vComFell;
	vector m_vCom;
	float m_fV0;			//!< horizontal COM speed over the first 0.1 s (what the take-over carried in)

	bool Open(string path, ARAG_FsRagdoll fs, string name, vector goalW, float right, float fwd, vector facing)
	{
		m_F = FileIO.OpenFile(path, FileMode.WRITE);
		if (!m_F)
			return false;
		m_fH = fs.m_fH;
		int n = fs.m_aL.Count();
		vector o = fs.m_vOrigin;
		m_F.Write(string.Format("# fsrec 1 name %1 links %2 h %3\n", name, n, m_fH));
		m_F.Write(string.Format("# origin %1 %2 %3 goal_w %4 %5 goal_heading %6 %7\n", o[0], o[1], o[2], goalW[0], goalW[2], right, fwd));
		m_F.Write(string.Format("# facing %1 %2\n", facing[0], facing[2]));
		string par = "# parents";
		string nam = "# names";
		string hd = "t,comx,comy,comz";
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			par += string.Format(" %1", l.m_iParent);
			nam += " " + l.m_sName;
			hd += string.Format(",%1.px,%1.py,%1.pz,%1.qw,%1.qx,%1.qy,%1.qz", l.m_sName);
		}
		m_F.Write(par + "\n");
		m_F.Write(nam + "\n");
		m_F.Write(hd + "\n");
		m_iSteps = 0;
		m_vCom0 = Com(fs);
		m_vCom = m_vCom0;
		vector pc = fs.ComLocal(0);
		m_fY0 = pc[1] - fs.GroundY(pc);
		float e = 0.5;
		m_vSlope = Vector((fs.GroundY(pc + Vector(e, 0, 0)) - fs.GroundY(pc - Vector(e, 0, 0))) / (2 * e), 0,
			(fs.GroundY(pc + Vector(0, 0, e)) - fs.GroundY(pc - Vector(0, 0, e))) / (2 * e));
		return true;
	}

	static vector Com(ARAG_FsRagdoll fs)
	{
		vector c = vector.Zero;
		float m = 0;
		for (int i = 0; i < fs.m_aL.Count(); i++)
		{
			c = c + fs.ComLocal(i) * fs.m_aL[i].m_fMass;
			m += fs.m_aL[i].m_fMass;
		}
		if (m > 0)
			c = c * (1.0 / m);
		return c;
	}

	float Time()
	{
		return m_iSteps * m_fH;
	}

	//! one solver step (called by the ragdoll right after each Step)
	override void Row(ARAG_FsRagdoll fs)
	{
		if (!m_F)
			return;
		m_iSteps++;
		m_vCom = Com(fs);
		if (m_iSteps == 6)
		{
			vector dv = m_vCom - m_vCom0;
			dv[1] = 0;
			m_fV0 = dv.Length() / (6 * m_fH);
		}
		vector pc = fs.ComLocal(0);
		if (m_fFellT < 0 && pc[1] - fs.GroundY(pc) < m_fY0 - 0.3)
		{
			m_fFellT = Time();
			m_vComFell = m_vCom;
		}
		string row = string.Format("%1,%2,%3,%4", Time(), m_vCom[0], m_vCom[1], m_vCom[2]);
		foreach (ARAG_FsLink l : fs.m_aL)
		{
			float q[4];
			ARAG_FsRagdoll.RowsToQuat(l.m_R, q);
			vector p = l.m_vP;
			row += string.Format(",%1,%2,%3,%4,%5,%6,%7", p[0], p[1], p[2], q[0], q[1], q[2], q[3]);
		}
		m_F.Write(row + "\n");
	}

	void Close()
	{
		if (m_F)
			m_F.Close();
		m_F = null;
	}
}

class ARAG_NetTestTrial
{
	string m_sName;
	float m_fRight;		//!< goal velocity, m/s, his heading frame
	float m_fFwd;
	float m_fOffset;	//!< lane, m to the side of the director's line
	string m_sMove = "-";
	bool m_bGoalMotion;		//!< the goal is his own motion at the take-over
	string m_sHold = "";	//!< "" the director's soldier (his rifle), "unarmed", "pistol" (a pilot, his sidearm drawn)
	bool m_bCrouch;			//!< crouched before the take-over ("^crouch")
	bool m_bDrawn;	//!< start: - standing, fwd / back / left / right = walking that way (the game's animation) when taken over
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	ref ARAG_NetTestRec m_Rec;
	int m_iState;		//!< 0 standing (animated), 1 taken over / waiting for our solver, 2 recording, 3 done, 4 failed, 5 killed: waiting for the hook
	float m_fT;
	vector m_vGoalW;
	string m_sNote = "";
}

class ARAG_NetTest
{
	static const string ROOT = "$profile:ARAG_Tests/";
	//! "name goal_right goal_fwd start": start - = standing, fwd / back / left / right = walking (2 s) into the take-over
	//! goal "m m" = HIS MOTION at the take-over; start = fwd / back / left / right, ":2" run, ":3" sprint (1 = walk)
	static const string DEFAULT_TRIALS = "stand 0 0 -; fwd 0 0 stop; stop 0 0 fwd";
	static const float LANE = 5.0;
	static const ResourceName UNARMED = "{2F912ED6E399FF47}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_Unarmed.et";
	static const ResourceName PISTOL = "{42A502E3BB727CEB}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_HeliPilot.et";

	protected static ResourceName HoldPrefab(string hold)
	{
		if (hold == "unarmed")
			return UNARMED;
		if (hold == "pistol")
			return PISTOL;
		return "";
	}

	//! his sidearm into his hands (the slot whose weapon is WT_HANDGUN)
	static bool DrawPistol(IEntity soldier)
	{
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(soldier);
		if (!ch)
			return false;
		BaseWeaponManagerComponent wm = BaseWeaponManagerComponent.Cast(ch.FindComponent(BaseWeaponManagerComponent));
		if (!wm)
			return false;
		array<WeaponSlotComponent> slots = {};
		wm.GetWeaponsSlots(slots);
		foreach (WeaponSlotComponent sl : slots)
		{
			IEntity w = sl.GetWeaponEntity();
			if (!w)
				continue;
			BaseWeaponComponent wc = BaseWeaponComponent.Cast(w.FindComponent(BaseWeaponComponent));
			if (wc && wc.GetWeaponType() == EWeaponType.WT_HANDGUN)
			{
				SCR_AIWeaponHandling.StartWeaponSwitchCharacter(ch.GetCharacterController(), wc);
				return true;
			}
		}
		return false;
	}
	static const float WALK_UP = 2.0;	//!< s walking (animated) before the take-over

	protected ARAG_TestDirectorEntity m_Dir;
	protected string m_sNet;
	string m_sName;
	string m_sFolder;
	protected float m_fDur = 10;
	protected ref array<ref ARAG_NetTestTrial> m_aT = {};
	bool m_bDone;
	string m_sResult = "";
	float m_fSlopeTarget;		//!< > 0: the test runs on terrain of this gradient (rise per m; 0.14 = 8 deg), found near the director
	protected bool m_bOnSlope;
	protected bool m_bOnPatch;		//!< on the SLOPE PATCH ramps (ARAG_SlopePatch)
	protected vector m_vSlopePos;
	protected vector m_vUphill;		//!< horizontal unit vector up the slope (the soldiers face it)
	protected vector m_vAlong;		//!< along the contour (the lanes)
	string m_sSlopeNote = "flat (in front of the director)";	//!< one line: every trial's time up / speed (for the lab's done file)

	//! "name right fwd; name right fwd; ..." (empty = the default five)
	protected static void ParseTrials(string spec, array<ref ARAG_NetTestTrial> outT)
	{
		if (spec.Trim().Length() == 0)
			spec = DEFAULT_TRIALS;
		array<string> parts = {};
		spec.Split(";", parts, true);
		foreach (string p : parts)
		{
			array<string> tok = {};
			string pt = p.Trim();
			pt.Split(" ", tok, true);
			if (tok.Count() < 3)
				continue;
			ARAG_NetTestTrial t = new ARAG_NetTestTrial();
			t.m_sName = tok[0];
			t.m_fRight = tok[1].ToFloat();
			t.m_fFwd = tok[2].ToFloat();
			t.m_bGoalMotion = tok[1] == "m";
			if (tok.Count() > 3)
				t.m_sMove = tok[3];
			for (int ti = 4; ti < tok.Count(); ti++)
			{
				if (tok[ti].StartsWith("@"))
					t.m_sHold = tok[ti].Substring(1, tok[ti].Length() - 1);
				else if (tok[ti] == "^crouch")
					t.m_bCrouch = true;
			}
			outT.Insert(t);
		}
	}

	//! the folder name from a net path: "$profile:ARAG_Nets/walk_v3.txt" -> "walk_v3"
	static string NetBaseName(string path)
	{
		// after the last '/' or ':'
		int c = -1;
		for (int i = 0; i < path.Length(); i++)
		{
			string ch = path.Substring(i, 1);
			if (ch == "/" || ch == ":")
				c = i;
		}
		string s = path.Substring(c + 1, path.Length() - c - 1);
		if (s.Length() > 4 && s.Substring(s.Length() - 4, 4) == ".txt")
			s = s.Substring(0, s.Length() - 4);
		return s;
	}

	bool Start(ARAG_TestDirectorEntity dir, string net, string name, float duration, string trials)
	{
		m_Dir = dir;
		m_sNet = net;
		m_fDur = Math.Clamp(duration, 1, 60);
		m_sName = name.Trim();
		if (m_sName.Length() == 0)
			m_sName = NetBaseName(net);
		FileIO.MakeDirectory("$profile:ARAG_Tests");
		m_sFolder = ROOT + m_sName + "/";
		FileIO.MakeDirectory(ROOT + m_sName);
		if (!ARAG_FsAmpPolicy.IsAmpFile(net))
		{
			Print("[ActiveRagdoll][test] NET TEST: not an AMP net (fsamp) or missing: " + net, LogLevel.ERROR);
			m_sResult = "net did not load: " + net;
			m_bDone = true;
			return false;
		}
		ParseTrials(trials, m_aT);
		float tanUsed = 0;
		if (m_fSlopeTarget > 0 && ARAG_SlopePatchBuild.Build(dir))
		{
			vector sp;
			vector su;
			ARAG_SlopePatch.Spot(m_fSlopeTarget, 0, 0, sp, su, tanUsed);
			m_bOnPatch = true;
			m_sSlopeNote = string.Format("SLOPE PATCH ramp of %1 deg (rise %2 per m), facing uphill", Math.Round(Math.Atan2(tanUsed, 1) * Math.RAD2DEG * 10) * 0.1, Math.Round(tanUsed * 1000) * 0.001);
		}
		else if (m_fSlopeTarget > 0)
			FindSlope(dir, (m_aT.Count() + 1) * LANE);
		for (int i = 0; i < m_aT.Count(); i++)
		{
			ARAG_NetTestTrial t = m_aT[i];
			t.m_fOffset = (i - (m_aT.Count() - 1) * 0.5) * LANE;
			if (m_bOnPatch)
			{
				// 4 m up the ramp (walking starts walk on up it before the take-over)
				vector pp;
				vector pu;
				float tu;
				ARAG_SlopePatch.Spot(m_fSlopeTarget, t.m_fOffset, 4, pp, pu, tu);
				t.m_Soldier = dir.TestSpawnAt(pp, pu, HoldPrefab(t.m_sHold));
			}
			else if (m_bOnSlope)
				t.m_Soldier = dir.TestSpawnAt(m_vSlopePos + m_vAlong * t.m_fOffset, m_vUphill, HoldPrefab(t.m_sHold));
			else
				t.m_Soldier = dir.TestSpawn(t.m_fOffset, HoldPrefab(t.m_sHold));
			if (!t.m_Soldier)
			{
				t.m_iState = 4;
				t.m_sNote = "did not spawn";
			}
		}
		Print(string.Format("[ActiveRagdoll][test] NET TEST %1: %2 soldiers, %3 s each, net %4 -> %5", m_sName, m_aT.Count(), m_fDur, net, m_sFolder), LogLevel.WARNING);
		return true;
	}

	void Update(float dt)
	{
		ARAG_SlopePatch.Draw();
		if (m_bDone)
			return;
		bool all = true;
		foreach (ARAG_NetTestTrial t : m_aT)
		{
			UpdateTrial(t, dt);
			if (t.m_iState < 3 || t.m_iState == 5)
				all = false;
		}
		if (all)
		{
			WriteResults();
			m_bDone = true;
		}
	}

	protected static vector Gradient(BaseWorld w, vector p, float e)
	{
		float gx = (w.GetSurfaceY(p[0] + e, p[2]) - w.GetSurfaceY(p[0] - e, p[2])) / (2 * e);
		float gz = (w.GetSurfaceY(p[0], p[2] + e) - w.GetSurfaceY(p[0], p[2] - e)) / (2 * e);
		return Vector(gx, 0, gz);
	}

	//! a spot near the director whose ground rises at m_fSlopeTarget, evenly over a row 'width' m long (a plane, not a
	//! bump): grid search, best match wins; none close enough = flat, as usual
	protected void FindSlope(ARAG_TestDirectorEntity dir, float width)
	{
		BaseWorld w = dir.GetWorld();
		vector c = dir.GetOrigin();
		float best = 1e9;
		vector bp;
		vector bg;
		for (int ix = -40; ix <= 40; ix++)
		{
			for (int iz = -40; iz <= 40; iz++)
			{
				vector p = c + Vector(ix * 8, 0, iz * 8);
				vector g = Gradient(w, p, 2);
				float m = g.Length();
				if (m < 0.02 || Math.AbsFloat(m - m_fSlopeTarget) > 0.05)
					continue;
				vector up = g * (1.0 / m);
				vector al = Vector(up[2], 0, -up[0]);
				// even: the same gradient across the row and a few m up / down the slope
				float err = 0;
				for (int k = -2; k <= 2; k++)
				{
					vector q = p + al * (k * width * 0.25);
					err += (Gradient(w, q, 2) - g).Length();
					err += (Gradient(w, q + up * 6, 2) - g).Length();
					err += (Gradient(w, q - up * 6, 2) - g).Length();
				}
				float score = err + 4 * Math.AbsFloat(m - m_fSlopeTarget) + 0.0005 * vector.Distance(p, c);
				if (score < best)
				{
					best = score;
					bp = p;
					bg = g;
				}
			}
		}
		// natural ground is never a plane: up to ~0.2 average gradient change across the 15 samples is accepted
		if (best > 3.0)
		{
			m_sSlopeNote = string.Format("NO %1 slope found within 320 m (best unevenness %2) - ran on flat ground", m_fSlopeTarget, Math.Round(best * 100) * 0.01);
			Print("[ActiveRagdoll][test] " + m_sSlopeNote, LogLevel.WARNING);
			return;
		}
		m_bOnSlope = true;
		m_vSlopePos = bp;
		m_vUphill = bg.Normalized();
		m_vAlong = Vector(m_vUphill[2], 0, -m_vUphill[0]);
		m_sSlopeNote = string.Format("slope %1 (%2 deg) at %3, %4 m from the director, facing uphill (unevenness %5)", Math.Round(bg.Length() * 100) * 0.01, Math.Round(Math.Atan2(bg.Length(), 1) * Math.RAD2DEG * 10) * 0.1, bp, Math.Round(vector.Distance(bp, c)), Math.Round(best * 100) * 0.01);
		Print("[ActiveRagdoll][test] " + m_sSlopeNote, LogLevel.WARNING);
	}

	//! the game's own walk: his controller asked to move (every frame until our solver has him)
	static void DriveWalk(IEntity soldier, string moveSpec)
	{
		SCR_ChimeraCharacter ch = SCR_ChimeraCharacter.Cast(soldier);
		if (!ch || moveSpec == "-")
			return;
		CharacterControllerComponent cc = ch.GetCharacterController();
		if (!cc)
			return;
		// "fwd:2" = forward at movement speed 2 (1 walk 1.5 m/s, 2 run 3.8 m/s, 3 sprint 5.5 m/s)
		string move = moveSpec;
		float speed = 1;
		if (move.EndsWith("!"))
			move = move.Substring(0, move.Length() - 1);
		string ms = move;
		array<string> parts = {};
		ms.Split(":", parts, true);
		if (parts.Count() > 1)
		{
			move = parts[0];
			speed = parts[1].ToFloat();
		}
		cc.SetMovement(speed, MoveDir(move));
	}

	//! fwd / back / left / right / fwd-left / fwd-right / back-left / back-right -> his local direction (x right, z forward)
	static vector MoveDir(string move)
	{
		vector dir = vector.Zero;
		if (move.Contains("fwd"))
			dir = dir + vector.Forward;
		if (move.Contains("back"))
			dir = dir - vector.Forward;
		if (move.Contains("left"))
			dir = dir - vector.Right;
		if (move.Contains("right"))
			dir = dir + vector.Right;
		if (dir.LengthSq() < 0.001)
			return vector.Forward;
		return dir.Normalized();
	}

	//! our ragdoll (just taken over) runs this test's net and goal
	protected void SetupRag(ARAG_NetTestTrial t)
	{
		t.m_Rag.m_bQuiet = true;
		t.m_Rag.m_bFsAuto = true;
		t.m_Rag.m_bFsBalance = true;
		t.m_Rag.m_sFsPolicy = m_sNet;
		t.m_Rag.m_vFsGoal = Vector(t.m_fRight, 0, t.m_fFwd);
		t.m_Rag.m_bFsGoalFromMotion = t.m_bGoalMotion;
		t.m_Rag.m_sTag = t.m_sName;
		t.m_iState = 1;
		t.m_fT = 0;
		if (t.m_sNote.Length() == 0 || t.m_sNote == "killed by the game")
			t.m_sNote = t.m_sNote + " " + string.Format("holds %1 (%2 kg)", ARAG_RagdollEntity.WeaponName(t.m_Rag.m_iWeapon), Math.Round(t.m_Rag.m_fWeaponKg * 10) * 0.1);
	}

	protected void UpdateTrial(ARAG_NetTestTrial t, float dt)
	{
		t.m_fT += dt;
		bool moving = t.m_sMove != "-";
		if (t.m_iState == 0)
		{
			// crouched trials: the clean crouch (as the recorder), held until the take-over
			if (t.m_bCrouch)
			{
				SCR_ChimeraCharacter cch = SCR_ChimeraCharacter.Cast(t.m_Soldier);
				if (cch && cch.GetCharacterController())
				{
					// the crouch the clips were recorded in: the dynamic stance 0.4 (ForceStance alone keeps him standing)
					cch.GetCharacterController().ForceStance(ECharacterStance.CROUCH);
					cch.GetCharacterController().SetDynamicStance(0.4);
				}
			}
			// a pistol soldier draws it first (before walking off)
			if (t.m_sHold == "pistol" && !t.m_bDrawn && t.m_fT > 0.1)
			{
				t.m_bDrawn = true;
				if (!DrawPistol(t.m_Soldier))
					t.m_sNote = "NO pistol on this soldier";
			}
			// 0.5 s still, then (walking starts) WALK_UP s of the game's walk; standing starts wait the same
			if (moving && t.m_fT > 0.5)
				DriveWalk(t.m_Soldier, t.m_sMove);
			if (t.m_fT < 0.5 + WALK_UP)
				return;
			if (t.m_sMove.EndsWith("!"))
			{
				// KILLED by the game (as a player shooting him): the life-state hook hands him to us (state 5)
				SCR_DamageManagerComponent dm = SCR_DamageManagerComponent.GetDamageManager(t.m_Soldier);
				if (!dm)
				{
					t.m_iState = 4;
					t.m_sNote = "no damage manager";
					return;
				}
				dm.Kill(Instigator.CreateInstigator(null));
				t.m_iState = 5;
				t.m_fT = 0;
				return;
			}
			t.m_Rag = ARAG_RagdollEntity.ReplaceCharacter(t.m_Soldier, false, false, moving);
			if (!t.m_Rag)
			{
				t.m_iState = 4;
				t.m_sNote = "take-over failed";
				return;
			}
			SetupRag(t);
			return;
		}
		if (t.m_iState == 5)
		{
			t.m_Rag = ARAG_RagdollEntity.FindFor(t.m_Soldier);
			if (!t.m_Rag)
			{
				if (t.m_fT > 3)
				{
					t.m_iState = 4;
					t.m_sNote = "killed, but no take-over (Replace vanilla ragdolls off?)";
				}
				return;
			}
			t.m_sNote = "killed by the game";
			SetupRag(t);
			return;
		}
		if (t.m_iState == 1)
		{
			if (!t.m_Rag)
			{
				t.m_iState = 4;
				t.m_sNote = "ragdoll deleted";
				return;
			}
			if (!t.m_Rag.m_Fs)
			{
				if (moving)
					DriveWalk(t.m_Soldier, t.m_sMove);	// keeps walking through the few sampled frames
				if (t.m_fT > 10)
				{
					t.m_iState = 4;
					t.m_sNote = "our solver never started (Our solver ticked?)";
				}
				return;
			}
			if (!t.m_Rag.m_FsAmp)
			{
				t.m_iState = 4;
				t.m_sNote = "the net did not load for this body";
				return;
			}
			t.m_vGoalW = t.m_Rag.m_FsAmp.m_vGoalW;
			t.m_Rec = new ARAG_NetTestRec();
			vector face = vector.Forward;
			if (t.m_Soldier)
			{
				vector smat[4];
				t.m_Soldier.GetWorldTransform(smat);
				face = smat[2];
			}
			if (!t.m_Rec.Open(m_sFolder + t.m_sName + ".csv", t.m_Rag.m_Fs, t.m_sName, t.m_vGoalW, t.m_fRight, t.m_fFwd, face))
			{
				t.m_iState = 4;
				t.m_sNote = "could not write " + m_sFolder + t.m_sName + ".csv";
				return;
			}
			t.m_Rag.m_FsRec = t.m_Rec;
			t.m_iState = 2;
			return;
		}
		if (t.m_iState == 2)
		{
			bool stop = !t.m_Rag || t.m_Rag.m_bFsFailed;
			if (stop)
				t.m_sNote = "solver stopped (pose not finite)";
			if (stop || t.m_Rec.Time() >= m_fDur)
			{
				if (t.m_Rag)
					t.m_Rag.m_FsRec = null;
				t.m_Rec.Close();
				t.m_iState = 3;
			}
		}
	}

	//! speed along the goal (m/s) until he fell (or the end); drift = how far the COM went (m)
	protected void Measure(ARAG_NetTestTrial t, out float up, out float along, out float drift)
	{
		up = 0;
		along = 0;
		drift = 0;
		if (!t.m_Rec || t.m_Rec.m_iSteps == 0)
			return;
		ARAG_NetTestRec r = t.m_Rec;
		up = r.Time();
		vector c1 = r.m_vCom;
		if (r.m_fFellT >= 0)
		{
			up = r.m_fFellT;
			c1 = r.m_vComFell;
		}
		vector d = c1 - r.m_vCom0;
		d[1] = 0;
		drift = d.Length();
		vector g = t.m_vGoalW;
		g[1] = 0;
		if (g.Length() > 0.01 && up > 0.05)
		{
			g.Normalize();
			along = vector.Dot(d, g) / up;
		}
	}

	protected void WriteResults()
	{
		FileHandle ix = FileIO.OpenFile(m_sFolder + "index.txt", FileMode.WRITE);
		FileHandle sm = FileIO.OpenFile(m_sFolder + "summary.txt", FileMode.WRITE);
		if (ix)
		{
			ix.WriteLine("net " + m_sNet);
			ix.WriteLine(string.Format("duration %1", m_fDur));
		}
		if (sm)
		{
			sm.WriteLine("NET TEST " + m_sName + " (in game, Enfusion)");
			sm.WriteLine("net " + m_sNet);
			sm.WriteLine(string.Format("%1 s per soldier after the take-over; start '-' = standing still, else walking that way (the game's animation, its motion carried into our solver); '!' = killed by the game", m_fDur));
			sm.WriteLine("ground: " + m_sSlopeNote);
			sm.WriteLine("");
			sm.WriteLine("| trial | start | goal right, fwd m/s | start speed m/s | up for s | fell | speed along goal m/s | COM moved m | note |");
			sm.WriteLine("|---|---|---|---|---|---|---|---|---|");
		}
		m_sResult = "";
		foreach (ARAG_NetTestTrial t : m_aT)
		{
			float up;
			float along;
			float drift;
			Measure(t, up, along, drift);
			string fell = "no";
			if (t.m_Rec && t.m_Rec.m_fFellT >= 0)
				fell = string.Format("at %1 s", Math.Round(t.m_Rec.m_fFellT * 10) * 0.1);
			if (t.m_iState == 4)
				fell = "-";
			string note = t.m_sNote;
			if (t.m_iState == 4)
				note = "FAILED: " + note;
			float v0 = 0;
			if (t.m_Rec)
				v0 = t.m_Rec.m_fV0;
			string goal = string.Format("%1, %2", t.m_fRight, t.m_fFwd);
			if (t.m_bGoalMotion)
				goal = string.Format("his motion: %1 m/s", Math.Round(t.m_vGoalW.Length() * 100) * 0.01);
			if (t.m_Rec)
				goal += string.Format(" (slope %1)", Math.Round(t.m_Rec.m_vSlope.Length() * 100) * 0.01);
			if (sm)
				sm.WriteLine(string.Format("| %1 | %2 | %3 | %4 | %5 | %6 | %7 | %8 | %9 |", t.m_sName, t.m_sMove, goal, Math.Round(v0 * 100) * 0.01, Math.Round(up * 10) * 0.1, fell, Math.Round(along * 100) * 0.01, Math.Round(drift * 100) * 0.01, note));
			if (ix && t.m_iState == 3)
				ix.WriteLine(string.Format("trial %1 %2.csv %3 %4 %5 %6", t.m_sName, t.m_sName, t.m_fRight, t.m_fFwd, t.m_fOffset, t.m_sMove));
			m_sResult += string.Format("%1 up %2 s speed %3; ", t.m_sName, Math.Round(up * 10) * 0.1, Math.Round(along * 100) * 0.01);
			Print(string.Format("[ActiveRagdoll][test] %1: goal (%2, %3) m/s | up %4 s | fell %5 | speed along goal %6 m/s | moved %7 m %8", t.m_sName, t.m_fRight, t.m_fFwd, Math.Round(up * 10) * 0.1, fell, Math.Round(along * 100) * 0.01, Math.Round(drift * 100) * 0.01, note), LogLevel.WARNING);
		}
		if (ix)
			ix.Close();
		if (sm)
			sm.Close();
		Print("[ActiveRagdoll][test] NET TEST done - results in " + m_sFolder + " (summary.txt; replay: mode PLAYBACK, test name " + m_sName + ")", LogLevel.WARNING);
	}

	//! remove the soldiers (the lab does between jobs; the director leaves them where they ended)
	void Clear()
	{
		foreach (ARAG_NetTestTrial t : m_aT)
		{
			if (t.m_Rag)
			{
				t.m_Rag.m_FsRec = null;
				SCR_EntityHelper.DeleteEntityAndChildren(t.m_Rag);
			}
			if (t.m_Soldier)
				SCR_EntityHelper.DeleteEntityAndChildren(t.m_Soldier);
			t.m_Rag = null;
			t.m_Soldier = null;
		}
	}
}

//------------------------------------------------------------------------------------------------
//! PLAYBACK: a test folder replayed on skinned soldiers (our model frozen, each link set from the recording)
//------------------------------------------------------------------------------------------------
class ARAG_PlayTrack
{
	string m_sName;
	int m_iLinks;
	float m_fH = 1.0 / 60.0;
	float m_fOffset;
	ref array<ref array<float>> m_aRows = {};
	IEntity m_Soldier;
	ARAG_RagdollEntity m_Rag;
	int m_iState;		//!< 0 standing, 1 waiting for our model, 2 playing, 3 failed
	float m_fT;

	bool Load(string path)
	{
		FileHandle f = FileIO.OpenFile(path, FileMode.READ);
		if (!f)
			return false;
		string line;
		bool header = false;
		while (f.ReadLine(line) >= 0)
		{
			if (line.StartsWith("#"))
			{
				array<string> tk = {};
				line.Split(" ", tk, true);
				for (int k = 0; k + 1 < tk.Count(); k++)
				{
					if (tk[k] == "links")
						m_iLinks = tk[k + 1].ToInt();
					if (tk[k] == "h")
						m_fH = tk[k + 1].ToFloat();
				}
				continue;
			}
			if (!header)
			{
				header = true;	// the column names
				continue;
			}
			array<string> tok = {};
			line.Split(",", tok, false);
			if (tok.Count() < 4 + 7 * m_iLinks)
				continue;
			array<float> row = {};
			foreach (string s : tok)
				row.Insert(s.ToFloat());
			m_aRows.Insert(row);
		}
		f.Close();
		return m_iLinks > 0 && !m_aRows.IsEmpty();
	}

	float Length()
	{
		return m_aRows.Count() * m_fH;
	}
}

class ARAG_NetPlayback
{
	protected ARAG_TestDirectorEntity m_Dir;
	protected ref array<ref ARAG_PlayTrack> m_aP = {};
	protected float m_fSpeed = 1;
	protected float m_fClock;
	protected float m_fLen;

	bool Start(ARAG_TestDirectorEntity dir, string name, float speed)
	{
		m_Dir = dir;
		m_fSpeed = Math.Clamp(speed, 0.05, 4);
		string folder = ARAG_NetTest.ROOT + name.Trim() + "/";
		FileHandle ix = FileIO.OpenFile(folder + "index.txt", FileMode.READ);
		if (!ix)
		{
			Print("[ActiveRagdoll][play] PLAYBACK: no test at " + folder + "index.txt (run a NET TEST first)", LogLevel.ERROR);
			return false;
		}
		string line;
		while (ix.ReadLine(line) >= 0)
		{
			array<string> tok = {};
			line.Split(" ", tok, true);
			if (tok.Count() < 6 || tok[0] != "trial")
				continue;
			ARAG_PlayTrack p = new ARAG_PlayTrack();
			p.m_sName = tok[1];
			p.m_fOffset = tok[5].ToFloat();
			if (!p.Load(folder + tok[2]))
			{
				Print("[ActiveRagdoll][play] could not read " + folder + tok[2], LogLevel.ERROR);
				continue;
			}
			p.m_Soldier = dir.TestSpawn(p.m_fOffset);
			m_fLen = Math.Max(m_fLen, p.Length());
			m_aP.Insert(p);
		}
		ix.Close();
		Print(string.Format("[ActiveRagdoll][play] PLAYBACK %1: %2 recordings, %3 s, speed x%4 (loops)", folder, m_aP.Count(), m_fLen, m_fSpeed), LogLevel.WARNING);
		return !m_aP.IsEmpty();
	}

	void Update(float dt)
	{
		bool playing = false;
		foreach (ARAG_PlayTrack p : m_aP)
		{
			if (p.m_iState == 2)
				playing = true;
		}
		if (playing)
		{
			m_fClock += dt * m_fSpeed;
			if (m_fClock > m_fLen + 1.0)
				m_fClock = 0;	// all together, 1 s hold on the last frame
		}
		foreach (ARAG_PlayTrack t : m_aP)
			UpdateTrack(t, dt);
	}

	protected void UpdateTrack(ARAG_PlayTrack p, float dt)
	{
		p.m_fT += dt;
		if (p.m_iState == 0)
		{
			if (p.m_fT < 2.0 || !p.m_Soldier)
				return;
			p.m_Rag = ARAG_RagdollEntity.ReplaceCharacter(p.m_Soldier, false, false);
			if (!p.m_Rag)
			{
				p.m_iState = 3;
				return;
			}
			p.m_Rag.m_bQuiet = true;
			p.m_Rag.m_bFsBalance = false;
			p.m_Rag.m_sTag = p.m_sName;
			p.m_iState = 1;
			return;
		}
		if (p.m_iState == 1)
		{
			if (!p.m_Rag || !p.m_Rag.IsReady())
				return;
			if (!p.m_Rag.m_Fs && !p.m_Rag.StartFeatherstone(0))
			{
				p.m_iState = 3;
				return;
			}
			if (p.m_Rag.m_Fs.m_aL.Count() != p.m_iLinks)
			{
				Print(string.Format("[ActiveRagdoll][play] %1: recording has %2 links, this body %3", p.m_sName, p.m_iLinks, p.m_Rag.m_Fs.m_aL.Count()), LogLevel.ERROR);
				p.m_iState = 3;
				return;
			}
			p.m_Rag.m_bFsFrozen = true;
			p.m_iState = 2;
			return;
		}
		if (p.m_iState != 2 || !p.m_Rag || !p.m_Rag.m_Fs)
			return;
		int r = m_fClock / p.m_fH;
		r = Math.Clamp(r, 0, p.m_aRows.Count() - 1);
		array<float> row = p.m_aRows[r];
		ARAG_FsRagdoll fs = p.m_Rag.m_Fs;
		for (int i = 0; i < p.m_iLinks; i++)
		{
			int b = 4 + 7 * i;
			float q[4];
			q[0] = row[b + 3];
			q[1] = row[b + 4];
			q[2] = row[b + 5];
			q[3] = row[b + 6];
			ARAG_FsLink l = fs.m_aL[i];
			vector R[3];
			ARAG_FsRagdoll.QRot(q, R);
			ARAG_FsRagdoll.Copy3(R, l.m_R);
			l.m_vP = Vector(row[b], row[b + 1], row[b + 2]);
		}
		p.m_Rag.FsPoseBodies();
	}

	void Clear()
	{
		foreach (ARAG_PlayTrack p : m_aP)
		{
			if (p.m_Rag)
				SCR_EntityHelper.DeleteEntityAndChildren(p.m_Rag);
			if (p.m_Soldier)
				SCR_EntityHelper.DeleteEntityAndChildren(p.m_Soldier);
		}
		m_aP.Clear();
	}
}
