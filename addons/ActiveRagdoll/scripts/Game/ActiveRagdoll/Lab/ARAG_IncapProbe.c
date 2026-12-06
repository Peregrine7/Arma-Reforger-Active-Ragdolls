//------------------------------------------------------------------------------------------------
//! INCAP PROBE (director mode): how the GAME takes a soldier through incapacitation, next to how OURS does.
//! Two soldiers side by side: VANILLA (left - the ragdoll manager leaves him to the game) and OURS (right).
//! At KNOCK s both are knocked unconscious the game's own way (SCR_CharacterDamageManagerComponent
//! .ForceUnconsciousness: resilience to 0); DOWN s later both are woken the game's way (resilience healed,
//! UpdateConsciousness). Every frame each soldier's state is sampled:
//!   life state | IsUnconscious (true through the wake-up animation) | the game's ragdoll on | his animation
//!   command (ECharacterCommandIDs) + stance | the 'unconscious' data flag | entity up / height | pelvis height
//! Every CHANGE is a PHASE line (the sequence we need: ragdoll -> down, animated -> waking -> up), plus a row
//! every 0.25 s. File: $profile:ARAG_Tests/incap_probe.txt (both soldiers, one timeline).
//------------------------------------------------------------------------------------------------
class ARAG_IncapProbeSubject
{
	string m_sName;
	IEntity m_Ch;
	string m_sLast = "";
	float m_fPhaseT;
	ref array<string> m_aPhases = {};
	float m_fAwakeT = -1;	//!< probe time he was fully awake (IsUnconscious false after the wake)
	string m_sOrder = "";	//!< the order he is under now
	vector m_vLastPos;
	bool m_bHasLast;
	float m_fSpeed;			//!< m/s over the ground (his entity)
	bool m_bGutsLogged;		//!< baseline physics / components logged (1 s after the spawn)
}

class ARAG_IncapProbe
{
	static const float KNOCK = 3.0;		//!< s after the spawn
	static const float DOWN = 20.0;		//!< s unconscious
	static const float AFTER = 16.0;	//!< s watched after the wake
	//! ORDERS once awake (s after IsUnconscious goes false): stand up, then run forward, then stop - do his
	//! animations work again?
	static const float ORDER_STAND = 1.0;
	static const float ORDER_RUN = 3.0;
	static const float ORDER_STOP = 7.0;
	static const string OUT = "$profile:ARAG_Tests/incap_probe.txt";

	protected ARAG_TestDirectorEntity m_Dir;
	protected ref array<ref ARAG_IncapProbeSubject> m_aS = {};
	protected float m_fT;
	protected float m_fRowT;
	protected bool m_bKnocked;
	protected bool m_bWoken;
	protected bool m_bDone;
	protected ref array<string> m_aLines = {};	//!< the whole file, rewritten every second (a stopped run keeps it)
	protected float m_fSaveT;
	protected string m_sNote = "";

	void Start(ARAG_TestDirectorEntity dir)
	{
		m_Dir = dir;
		if (!ARAG_TestCourse.Exists())
			ARAG_TestCourse.Build(dir);
		vector base = ARAG_TestCourse.Station(0) - ARAG_TestCourse.s_vFwd * 6;
		vector side = ARAG_TestCourse.s_vRight;
		AddSubject("VANILLA", base - side * 1.5, true);
		AddSubject("OURS", base + side * 1.5, false);
		FileIO.MakeDirectory("$profile:ARAG_Tests");
		Line(string.Format("# INCAP PROBE: knocked at %1 s, woken at %2 s, watched to %3 s. Columns: t who | life uncon ragdoll | cmd stance dataflags | up_y ent_y pelvis_y | ours", KNOCK, KNOCK + DOWN, KNOCK + DOWN + AFTER));
	}

	protected void AddSubject(string name, vector pos, bool leaveToGame)
	{
		pos[1] = GetGame().GetWorld().GetSurfaceY(pos[0], pos[2]);
		ARAG_IncapProbeSubject s = new ARAG_IncapProbeSubject();
		s.m_sName = name;
		s.m_Ch = m_Dir.TestSpawnAt(pos, ARAG_TestCourse.s_vFwd);
		if (leaveToGame)
			ARAG_RagdollManager.Exclude(s.m_Ch);
		m_aS.Insert(s);
	}

	protected void Line(string s)
	{
		m_aLines.Insert(s);
	}

	protected void Save()
	{
		FileHandle f = FileIO.OpenFile(OUT, FileMode.WRITE);
		if (!f)
			return;
		foreach (string s : m_aLines)
			f.WriteLine(s);
		f.Close();
	}

	protected static string B(bool b)
	{
		if (b)
			return "1";
		return "0";
	}

	//! his pelvis height: ours -> our solver's pelvis; else his Hips bone
	protected static float PelvisY(IEntity ch)
	{
		ARAG_RagdollEntity rag = ARAG_RagdollEntity.FindFor(ch);
		if (rag && rag.m_Fs && !rag.m_Fs.m_aL.IsEmpty())
			return rag.m_Fs.m_vOrigin[1] + rag.m_Fs.m_aL[0].m_vP[1];
		Animation anim = ch.GetAnimation();
		if (!anim)
			return -1;
		vector bm[4];
		if (!anim.GetBoneMatrix(anim.GetBoneIndex("Hips"), bm))
			return -1;
		vector em[4];
		ch.GetWorldTransform(em);
		vector bp = bm[3];
		vector hw = em[3] + em[0] * bp[0] + em[1] * bp[1] + em[2] * bp[2];
		return hw[1];
	}

	//! "life uncon ragdoll | cmd stance flags" - the state whose changes are the phases
	protected static string StateKey(IEntity ch, out string extra)
	{
		extra = "";
		SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(ch);
		if (!sc || !sc.GetCharacterController())
			return "gone";
		CharacterControllerComponent cc = sc.GetCharacterController();
		string life = typename.EnumToString(ECharacterLifeState, cc.GetLifeState());
		CharacterAnimationComponent ca = CharacterAnimationComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
		bool rd = ca && ca.IsRagdollActive();
		string cmd = "?";
		int stance = -1;
		int flags = -1;
		if (ca && ca.GetCommandHandler())
		{
			CharacterMovementState ms = new CharacterMovementState();
			ca.GetCommandHandler().GetMovementState(ms);
			cmd = typename.EnumToString(ECharacterCommandIDs, ms.m_CommandTypeId);
			if (cmd.IsEmpty())
				cmd = ms.m_CommandTypeId.ToString();
			stance = ms.m_iStanceIdx;
			flags = ms.m_DataState;
		}
		vector m[4];
		ch.GetWorldTransform(m);
		vector up = m[1];
		vector org = m[3];
		extra = string.Format("up %1 y %2 pelvis %3 ours %4", Math.Round(up[1] * 100) * 0.01, Math.Round(org[1] * 100) * 0.01, Math.Round(PelvisY(ch) * 100) * 0.01, B(ARAG_RagdollEntity.FindFor(ch) != null));
		return string.Format("%1 uncon %2 ragdoll %3 | cmd %4 stance %5 flags %6", life, B(cc.IsUnconscious()), B(rd), cmd, stance, flags);
	}

	protected void Knock()
	{
		foreach (ARAG_IncapProbeSubject s : m_aS)
		{
			SCR_CharacterDamageManagerComponent dm = SCR_CharacterDamageManagerComponent.Cast(s.m_Ch.FindComponent(SCR_CharacterDamageManagerComponent));
			if (!dm)
				continue;
			dm.ForceUnconsciousness(0);
			Line(string.Format("%1 %2 KNOCKED (ForceUnconsciousness 0; permitted %3)", T(), s.m_sName, B(dm.GetPermitUnconsciousness())));
		}
	}

	protected void Wake()
	{
		foreach (ARAG_IncapProbeSubject s : m_aS)
		{
			if (!s.m_Ch)
				continue;
			SCR_CharacterDamageManagerComponent dm = SCR_CharacterDamageManagerComponent.Cast(s.m_Ch.FindComponent(SCR_CharacterDamageManagerComponent));
			if (!dm || !dm.GetResilienceHitZone())
				continue;
			dm.GetResilienceHitZone().SetHealthScaled(1);
			dm.UpdateConsciousness();
			Line(string.Format("%1 %2 WOKEN (resilience healed, UpdateConsciousness)", T(), s.m_sName));
		}
	}

	protected string T()
	{
		return (Math.Round(m_fT * 100) * 0.01).ToString();
	}

	bool Update(float dt)
	{
		if (m_bDone)
		{
			Hud();
			return true;
		}
		m_fT += dt;
		if (!m_bKnocked && m_fT >= KNOCK)
		{
			m_bKnocked = true;
			Knock();
		}
		if (!m_bWoken && m_fT >= KNOCK + DOWN)
		{
			m_bWoken = true;
			Wake();
		}
		bool row = m_fT - m_fRowT >= 0.25;
		if (row)
			m_fRowT = m_fT;
		vector mid = vector.Zero;
		int n = 0;
		foreach (ARAG_IncapProbeSubject s : m_aS)
		{
			if (!s.m_Ch)
				continue;
			mid = mid + s.m_Ch.GetOrigin();
			n++;
			Order(s, dt);
			if (!s.m_bGutsLogged && m_fT > 1.0)
			{
				s.m_bGutsLogged = true;
				Line(string.Format("%1 %2 baseline: %3", T(), s.m_sName, Guts(s.m_Ch)));
			}
			string extra;
			string key = StateKey(s.m_Ch, extra);
			if (key != s.m_sLast)
			{
				string ph = string.Format("%1 %2 PHASE  %3  (%4; previous held %5 s)", T(), s.m_sName, key, extra, Math.Round((m_fT - s.m_fPhaseT) * 100) * 0.01);
				Line(ph);
				s.m_aPhases.Insert(string.Format("%1 s  %2", T(), key));
				if (s.m_aPhases.Count() > 14)
					s.m_aPhases.Remove(0);
				s.m_sLast = key;
				s.m_fPhaseT = m_fT;
			}
			else if (row)
				Line(string.Format("%1 %2 | %3 | %4 speed %5", T(), s.m_sName, key, extra, Math.Round(s.m_fSpeed * 100) * 0.01));
		}
		if (n > 0 && ARAG_RagdollSettings.s_bTestCam)
			ARAG_DirectorCam.FocusOn(mid / n + Vector(0, 0.6, 0), 6);
		if (m_fT >= KNOCK + DOWN + AFTER)
		{
			m_bDone = true;
			Line("# done");
			Save();
			m_sNote = "done - " + OUT;
		}
		if (m_fT - m_fSaveT >= 1.0)
		{
			m_fSaveT = m_fT;
			Save();
		}
		Hud();
		return m_bDone;
	}

	//! his physics and components: what our take-over / release may leave different from vanilla
	protected static string Guts(IEntity ch)
	{
		string o = "";
		Physics ph = ch.GetPhysics();
		if (ph)
			o += string.Format("physics sim %1 layers %2 kinematic %3 active %4 dynamic %5 | ", typename.EnumToString(SimulationState, ph.GetSimulationState()), ph.GetInteractionLayer(), B(ph.IsKinematic()), B(ph.IsActive()), B(ph.IsDynamic()));
		GenericComponent ac = GenericComponent.Cast(ch.FindComponent(CharacterAnimationComponent));
		if (ac)
			o += string.Format("anim active %1 events %2 | ", B(ac.IsActive()), ac.GetEventMask());
		GenericComponent cc = GenericComponent.Cast(ch.FindComponent(CharacterControllerComponent));
		if (cc)
			o += string.Format("controller active %1 events %2 | ", B(cc.IsActive()), cc.GetEventMask());
		o += string.Format("entity flags %1", ch.GetFlags());
		return o;
	}

	//! his ground speed, and the orders once he is awake
	protected void Order(ARAG_IncapProbeSubject s, float dt)
	{
		vector p = s.m_Ch.GetOrigin();
		if (s.m_bHasLast && dt > 0)
		{
			vector d = p - s.m_vLastPos;
			d[1] = 0;
			s.m_fSpeed = d.Length() / dt;
		}
		s.m_vLastPos = p;
		s.m_bHasLast = true;
		SCR_ChimeraCharacter sc = SCR_ChimeraCharacter.Cast(s.m_Ch);
		if (!m_bWoken || !sc || !sc.GetCharacterController())
			return;
		CharacterControllerComponent cc = sc.GetCharacterController();
		if (s.m_fAwakeT < 0)
		{
			if (cc.IsUnconscious() || cc.GetLifeState() != ECharacterLifeState.ALIVE)
				return;
			s.m_fAwakeT = m_fT;
		}
		float a = m_fT - s.m_fAwakeT;
		string order = "awake";
		if (a >= ORDER_STOP)
			order = "STOP";
		else if (a >= ORDER_RUN)
			order = "RUN forward";
		else if (a >= ORDER_STAND)
			order = "STAND UP";
		bool changed = order != s.m_sOrder;
		if (changed && order == "STAND UP")
		{
			// what blocks him, before we touch anything
			Line(string.Format("%1 %2 controls before: movement disabled %3, can stand %4, stance %5, AI %6", T(), s.m_sName,
				B(cc.GetDisableMovementControls()), B(cc.CanChangeStance(1)), cc.GetStance(), B(cc.GetAIControlComponent() != null)));
			Line(string.Format("%1 %2 %3", T(), s.m_sName, Guts(s.m_Ch)));
			cc.SetDisableMovementControls(false);
			cc.SetStanceChange(1);	// the game's own "stand up" input (STANCECHANGE_TOERECTED)
		}
		if (order == "STAND UP" && cc.GetStance() != ECharacterStance.STAND && a >= ORDER_STAND + 1.0)
			cc.ForceStance(ECharacterStance.STAND);	// still down a second later: forced
		if (order == "RUN forward")
			cc.SetMovement(2, vector.Forward);
		else
			cc.SetMovement(0, vector.Zero);
		if (changed)
		{
			Line(string.Format("%1 %2 ORDER %3 (%4 s after awake; stance %5, movement speed %6)", T(), s.m_sName, order, Math.Round(a * 100) * 0.01, cc.GetStance(), cc.GetMovementSpeed()));
			s.m_aPhases.Insert(string.Format("%1 s  ORDER %2", T(), order));
			if (s.m_aPhases.Count() > 14)
				s.m_aPhases.Remove(0);
			s.m_sOrder = order;
		}
	}

	protected void Hud()
	{
		DbgUI.Begin("INCAP PROBE", 10, 120);
		string st = string.Format("knock at %1 s, wake at %2 s", KNOCK, KNOCK + DOWN);
		DbgUI.Text(string.Format("INCAP PROBE  t %1 s   (%2)   %3", T(), st, m_sNote));
		foreach (ARAG_IncapProbeSubject s : m_aS)
		{
			DbgUI.Text(" ");
			DbgUI.Text(s.m_sName + ":");
			foreach (string p : s.m_aPhases)
				DbgUI.Text("    " + p);
		}
		DbgUI.End();
	}

	void Stop()
	{
		Save();
		foreach (ARAG_IncapProbeSubject s : m_aS)
			ARAG_RagdollManager.Exclude(s.m_Ch, false);
	}
}
