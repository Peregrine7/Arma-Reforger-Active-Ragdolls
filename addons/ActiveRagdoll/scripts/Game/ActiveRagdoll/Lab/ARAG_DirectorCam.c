//------------------------------------------------------------------------------------------------
//! TEST CAMERA: glides to where the next test soldiers spawn and orbits them.
//!   A / D orbit   W / S tilt   Q / E zoom (field of view)   R / F closer / further   P auto-orbit   C on/off
//------------------------------------------------------------------------------------------------
class ARAG_DirectorCamClass : CameraBaseClass
{
}

class ARAG_DirectorCam : CameraBase
{
	protected static ARAG_DirectorCam s_Cam;
	protected vector m_vFocus;
	protected vector m_vGoal;
	protected bool m_bHasFocus;
	protected float m_fYaw = 0.8;
	protected float m_fPitch = 0.42;
	protected float m_fDist = 10;
	protected bool m_bAuto = true;
	protected float m_fFov = 60;		//!< deg: Q / E zoom in / out
	protected bool m_bManualDist;		//!< R / F used: keep the user's distance (no auto-fit)
	protected bool m_bOn = true;
	protected CameraBase m_Prev;
	protected IEntity m_Frozen;		//!< the player's soldier, frozen while this camera is on (WASD is ours)

	void ARAG_DirectorCam(IEntitySource src, IEntity parent)
	{
		SetEventMask(EntityEvent.FRAME);
	}

	//! the test camera (made and switched to on first use)
	static ARAG_DirectorCam Get()
	{
		if (s_Cam && s_Cam.GetWorld() == GetGame().GetWorld())
			return s_Cam;
		EntitySpawnParams p = new EntitySpawnParams();
		p.TransformMode = ETransformMode.WORLD;
		s_Cam = ARAG_DirectorCam.Cast(GetGame().SpawnEntity(ARAG_DirectorCam, GetGame().GetWorld(), p));
		if (s_Cam)
			s_Cam.CamOn();
		return s_Cam;
	}

	//! look at p from dist m (dist <= 0: keep)
	static void FocusOn(vector p, float dist = 0)
	{
		ARAG_DirectorCam c = Get();
		if (!c)
			return;
		c.m_vGoal = p;
		if (!c.m_bHasFocus)
		{
			c.m_vFocus = p;
			c.m_bHasFocus = true;
		}
		if (dist > 0 && !c.m_bManualDist)
			c.m_fDist = dist;
	}

	protected void CamOn()
	{
		CameraManager cm = GetGame().GetCameraManager();
		if (!cm)
			return;
		CameraBase cur = cm.CurrentCamera();
		if (cur != this)
			m_Prev = cur;
		cm.SetCamera(this);
		m_bOn = true;
		FreezePlayer(true);
	}

	//! the player's own soldier stands still while the test camera has the keys (and moves again after)
	protected void FreezePlayer(bool freeze)
	{
		if (freeze)
		{
			PlayerController pc = GetGame().GetPlayerController();
			if (pc)
				m_Frozen = pc.GetControlledEntity();
		}
		if (!m_Frozen)
			return;
		GenericComponent cc = GenericComponent.Cast(m_Frozen.FindComponent(CharacterControllerComponent));
		if (!cc)
			return;
		if (freeze)
			cc.Deactivate(m_Frozen);
		else
		{
			cc.Activate(m_Frozen);
			m_Frozen = null;
		}
	}

	protected void CamOff()
	{
		CameraManager cm = GetGame().GetCameraManager();
		if (cm && m_Prev)
			cm.SetCamera(m_Prev);
		m_bOn = false;
		FreezePlayer(false);
	}

	static string Help()
	{
		return "camera: A/D orbit  W/S tilt  Q/E zoom  R/F closer/further  P auto-orbit  C camera on/off";
	}

	static bool s_bKeysOff;		//!< a screen is typing (FATE DESIGN names): the camera leaves the keys alone

	protected static bool Key(KeyCode k)
	{
		return !s_bKeysOff && Debug.KeyState(k) != 0;
	}

	protected static bool Pressed(KeyCode k)
	{
		if (s_bKeysOff || Debug.KeyState(k) == 0)
			return false;
		Debug.ClearKey(k);
		return true;
	}

	override void EOnFrame(IEntity owner, float timeSlice)
	{
		float dt = Math.Min(timeSlice, 0.1);
		if (Pressed(KeyCode.KC_C))
		{
			if (m_bOn)
				CamOff();
			else
				CamOn();
		}
		if (!m_bOn)
			return;
		if (Pressed(KeyCode.KC_P))
			m_bAuto = !m_bAuto;
		if (Key(KeyCode.KC_A))
			m_fYaw += 1.2 * dt;
		if (Key(KeyCode.KC_D))
			m_fYaw -= 1.2 * dt;
		if (Key(KeyCode.KC_W))
			m_fPitch = Math.Min(m_fPitch + 0.8 * dt, 1.4);
		if (Key(KeyCode.KC_S))
			m_fPitch = Math.Max(m_fPitch - 0.8 * dt, 0.05);
		// ZOOM: the field of view (a real zoom), not the distance
		if (Key(KeyCode.KC_Q))
			m_fFov = Math.Max(m_fFov - 30 * dt, 10);
		if (Key(KeyCode.KC_E))
			m_fFov = Math.Min(m_fFov + 30 * dt, 90);
		if (Key(KeyCode.KC_R))
		{
			m_fDist = Math.Max(m_fDist - 6 * dt, 2);
			m_bManualDist = true;
		}
		if (Key(KeyCode.KC_F))
		{
			m_fDist = Math.Min(m_fDist + 6 * dt, 60);
			m_bManualDist = true;
		}
		SetFOVDegree(m_fFov);
		if (m_bAuto)
			m_fYaw += 0.15 * dt;
		m_vFocus = m_vFocus + (m_vGoal - m_vFocus) * Math.Min(1, 2.5 * dt);
		float cp = Math.Cos(m_fPitch);
		vector dir = Vector(Math.Cos(m_fYaw) * cp, Math.Sin(m_fPitch), Math.Sin(m_fYaw) * cp);
		vector m[4];
		Math3D.DirectionAndUpMatrix(-dir, vector.Up, m);
		m[3] = m_vFocus + Vector(0, 0.8, 0) + dir * m_fDist;
		SetWorldTransform(m);
	}
}

//------------------------------------------------------------------------------------------------
//! TEST HUD (debug UI panel): what the test is doing, and a line per ragdoll
class ARAG_TestHud
{
	static void Show(string title, array<string> lines)
	{
		DbgUI.Begin("Active Ragdoll test", 10, 120);
		DbgUI.Text(title);
		DbgUI.Text(ARAG_DirectorCam.Help());
		DbgUI.Separator();
		foreach (string l : lines)
			DbgUI.Text(l);
		DbgUI.End();
	}
}
