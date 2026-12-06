//------------------------------------------------------------------------------------------------
//! RAGDOLL MANAGER: decides whether OUR ragdoll runs on a character at all - every take-over asks it first
//! (the life-state hook, the knockdown watch). Anything it refuses gets the game's own (vanilla) ragdoll.
//!
//! Refused when:
//!  - replacing is off (ARAG_RagdollSettings.s_bReplaceVanilla), or the character is EXCLUDED (tests, probes)
//!  - he sits in a vehicle
//!  - a VEHICLE is in his BOX: a detection-only box around him (s_fBoxHalf m each side, s_fBoxUp m up, s_fBoxDown
//!    down). A moving vehicle counts while its own bounds, swept along its velocity for s_fLookAhead s, reach the
//!    box (fast cars are caught before they arrive). Vehicle contact is what our solver handles worst (stuck
//!    inside, launched): the game's ragdoll does it.
//!  - FULL: s_iMaxOurs (3) of ours already running and none can make room for him (ARAG_NetBudget.MakeRoom).
//!    PRIORITY (lower = more important): a) killed by US (the local player did the last damage), b) within
//!    s_fNearM of us (the camera), nearer first, c) everyone else, nearer first
//! While a character is OURS, a vehicle reaching his box is reported (VehicleThreat): handing him to the game's
//! ragdoll mid-fall needs the same hand-back as incapacitation (ARAG_IncapProbe investigates it) - not done yet.
//! Debug: s_bDraw draws every watched character's box (green clear, red vehicle) and the vehicles near.
//------------------------------------------------------------------------------------------------
class ARAG_RagdollManager
{
	static bool s_bVehicleCheck = true;	//!< a vehicle in his box -> vanilla
	static float s_fBoxHalf = 4.0;		//!< m, the box's half width (x and z, world axes)
	static float s_fBoxUp = 2.5;		//!< m above his feet
	static float s_fBoxDown = 0.5;		//!< m below them
	static float s_fLookAhead = 1.5;	//!< s: a moving vehicle's bounds swept this far along its velocity
	static float s_fScan = 60.0;		//!< m: vehicles looked at (60 m covers 1.5 s at 140 km/h)
	static bool s_bDraw = false;		//!< debug: draw the boxes
	static bool s_bLog = true;
	static float s_fNearM = 100;		//!< m: "near us" (tier b); farther = tier c
	static const float TIER = 100000;	//!< priority = tier * TIER + distance (m)

	protected static ref array<IEntity> s_aExclude = {};
	protected static ref ARAG_RagdollManager s_Query;

	// the query's results (QueryEntitiesBySphere calls back on an instance)
	protected ref array<IEntity> m_aFound = {};

	//! a character the manager must leave to the game (tests: the vanilla side of a comparison)
	static void Exclude(IEntity character, bool exclude = true)
	{
		if (!character)
			return;
		int i = s_aExclude.Find(character);
		if (exclude && i < 0)
			s_aExclude.Insert(character);
		else if (!exclude && i >= 0)
			s_aExclude.Remove(i);
	}

	static bool IsExcluded(IEntity character)
	{
		for (int i = s_aExclude.Count() - 1; i >= 0; i--)
		{
			if (!s_aExclude[i])
				s_aExclude.Remove(i);
		}
		return s_aExclude.Find(character) >= 0;
	}

	//! may OUR ragdoll take this character over? why = the reason when not (for the log)
	static bool Allow(IEntity character, out string why, bool checkBudget = true)
	{
		why = "";
		if (!character)
		{
			why = "no character";
			return false;
		}
		if (!ARAG_RagdollSettings.s_bReplaceVanilla)
		{
			why = "replacing vanilla ragdolls is off";
			return false;
		}
		if (IsExcluded(character))
		{
			why = "excluded";
			return false;
		}
		if (CompartmentAccessComponent.GetVehicleIn(character))
		{
			why = "in a vehicle";
			return false;
		}
		if (s_bVehicleCheck)
		{
			IEntity veh = VehicleInBox(character);
			if (veh)
			{
				why = "vehicle in his box: " + veh.ToString();
				return false;
			}
		}
		if (checkBudget)
		{
			string pw;
			float prio = Priority(character, pw);
			string full;
			if (!ARAG_NetBudget.MakeRoom(prio, null, full))
			{
				why = string.Format("%1; he is %2", full, pw);
				return false;
			}
		}
		return true;
	}

	//! where WE are: the camera (what the player sees), else his soldier
	static bool Us(out vector p)
	{
		CameraManager cm = GetGame().GetCameraManager();
		if (cm && cm.CurrentCamera())
		{
			p = cm.CurrentCamera().GetOrigin();
			return true;
		}
		PlayerController pc = GetGame().GetPlayerController();
		if (pc && pc.GetControlledEntity())
		{
			p = pc.GetControlledEntity().GetOrigin();
			return true;
		}
		return false;
	}

	static int Tier(float prio)
	{
		int t = prio / TIER;
		return t;
	}

	//! his priority for one of our ragdolls (lower = more important); what = in words (the log)
	static float Priority(IEntity character, out string what)
	{
		float d = 99999;
		vector us;
		if (character && Us(us))
			d = Math.Min(vector.Distance(us, character.GetOrigin()), 99999);
		int tier = 2;
		what = string.Format("%1 m away", Math.Round(d));
		if (ARAG_Hits.LastByUs(character))
		{
			tier = 0;
			what = string.Format("killed by us, %1 m away", Math.Round(d));
		}
		else if (d <= s_fNearM)
		{
			tier = 1;
			what = string.Format("near us, %1 m", Math.Round(d));
		}
		return tier * TIER + d;
	}

	//! a game take-over is ours: managed (counts toward the cap), with his priority
	static void Adopt(ARAG_RagdollEntity rag, IEntity character)
	{
		if (!rag)
			return;
		string what;
		float p = Priority(character, what);
		if (!rag.m_bManaged)
			rag.m_fAdoptT = ARAG_Hits.Now();	// his age (the manager prefers new ones over stale ones)
		if (!rag.m_bManaged || p < rag.m_fPriority)
		{
			rag.m_fPriority = p;
			rag.m_sPriority = what;
		}
		rag.m_bManaged = true;
		ARAG_NetBudget.Register(rag);
		if (s_bLog)
			ARAG_Log.L(string.Format("[ActiveRagdoll][manager] %1: OURS (%2; %3)", character, what, ARAG_NetBudget.Summary()), LogLevel.NORMAL);
	}

	//! log a refusal (once per character per reason)
	static void Refused(IEntity character, string why, string what)
	{
		if (s_bLog)
			ARAG_Log.L(string.Format("[ActiveRagdoll][manager] %1 %2: VANILLA (%3)", character, what, why), LogLevel.WARNING);
	}

	// -- the box ---------------------------------------------------------------------------------------------
	static void Box(IEntity character, out vector mins, out vector maxs)
	{
		vector p = character.GetOrigin();
		mins = p + Vector(-s_fBoxHalf, -s_fBoxDown, -s_fBoxHalf);
		maxs = p + Vector(s_fBoxHalf, s_fBoxUp, s_fBoxHalf);
	}

	protected static bool Overlap(vector amin, vector amax, vector bmin, vector bmax)
	{
		for (int k = 0; k < 3; k++)
		{
			if (amax[k] < bmin[k] || bmax[k] < amin[k])
				return false;
		}
		return true;
	}

	//! the vehicle's world bounds swept along its velocity for s_fLookAhead s
	static void SweptBounds(IEntity veh, out vector mins, out vector maxs)
	{
		veh.GetWorldBounds(mins, maxs);
		Physics ph = veh.GetPhysics();
		if (!ph)
			return;
		vector d = ph.GetVelocity() * s_fLookAhead;
		for (int k = 0; k < 3; k++)
		{
			if (d[k] < 0)
				mins[k] = mins[k] + d[k];
			else
				maxs[k] = maxs[k] + d[k];
		}
	}

	protected bool OnFound(IEntity e)
	{
		m_aFound.Insert(e);
		return true;
	}

	protected bool OnlyVehicles(IEntity e)
	{
		return Vehicle.Cast(e) != null;
	}

	//! vehicles within s_fScan m (the world's own query, dynamic entities only)
	static array<IEntity> VehiclesNear(vector p)
	{
		if (!s_Query)
			s_Query = new ARAG_RagdollManager();
		s_Query.m_aFound.Clear();
		BaseWorld w = GetGame().GetWorld();
		if (w)
			w.QueryEntitiesBySphere(p, s_fScan, s_Query.OnFound, s_Query.OnlyVehicles, EQueryEntitiesFlags.DYNAMIC);
		return s_Query.m_aFound;
	}

	//! the first vehicle in his box (its bounds swept along its velocity), or null
	static IEntity VehicleInBox(IEntity character)
	{
		vector bmin;
		vector bmax;
		Box(character, bmin, bmax);
		IEntity seat = CompartmentAccessComponent.GetVehicleIn(character);
		foreach (IEntity v : VehiclesNear(character.GetOrigin()))
		{
			if (!v || v == seat)
				continue;
			vector vmin;
			vector vmax;
			SweptBounds(v, vmin, vmax);
			if (Overlap(bmin, bmax, vmin, vmax))
				return v;
		}
		return null;
	}

	protected static ref array<IEntity> s_aWarned = {};

	//! while he is OURS: a vehicle reaching his box - reported once per character (the hand-back to the game's
	//! ragdoll mid-fall comes with the incapacitation hand-back)
	static void WatchOurs(IEntity character)
	{
		if (!s_bVehicleCheck || !character)
			return;
		IEntity veh = VehicleInBox(character);
		int i = s_aWarned.Find(character);
		if (!veh)
		{
			if (i >= 0)
				s_aWarned.Remove(i);
			return;
		}
		if (i >= 0)
			return;
		s_aWarned.Insert(character);
		if (s_bLog)
			ARAG_Log.L(string.Format("[ActiveRagdoll][manager] %1 is OURS and a vehicle reached his box (%2) - would go to vanilla (hand-back mid-fall not done yet)", character, veh), LogLevel.WARNING);
	}

	//! debug: his box (green clear / red a vehicle in it) and the vehicles near, swept
	static void Draw(IEntity character)
	{
		if (!character)
			return;
		vector bmin;
		vector bmax;
		Box(character, bmin, bmax);
		IEntity veh = VehicleInBox(character);
		int c = 0xFF30D060;
		if (veh)
			c = 0xFFE03030;
		Shape.Create(ShapeType.BBOX, c, ShapeFlags.ONCE | ShapeFlags.WIREFRAME | ShapeFlags.NOZBUFFER, bmin, bmax);
		foreach (IEntity v : VehiclesNear(character.GetOrigin()))
		{
			if (!v)
				continue;
			vector vmin;
			vector vmax;
			SweptBounds(v, vmin, vmax);
			Shape.Create(ShapeType.BBOX, 0xFFF0A020, ShapeFlags.ONCE | ShapeFlags.WIREFRAME | ShapeFlags.NOZBUFFER, vmin, vmax);
		}
	}
}
