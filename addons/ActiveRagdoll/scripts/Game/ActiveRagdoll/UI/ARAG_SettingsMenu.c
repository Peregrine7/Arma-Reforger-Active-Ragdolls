//------------------------------------------------------------------------------------------------
//! OPTIONS MENU: an "Active Ragdoll" tab in the game's own Settings (UI/layouts/ARAG_Settings.layout).
//! One setting for now: how many of our ragdolls run at once (ARAG_Mod.SetMaxRagdolls; saved to
//! $profile:ActiveRagdoll_settings.txt when the tab is left).
//------------------------------------------------------------------------------------------------
modded class SCR_SettingsSuperMenu
{
	static const ResourceName ARAG_TAB_LAYOUT = "{FE14374D99ED6CEA}UI/layouts/ARAG_Settings.layout";
	static const string ARAG_TAB_ID = "ActiveRagdoll";

	override void OnMenuOpen()
	{
		super.OnMenuOpen();
		if (!m_SuperMenuComponent)
			return;
		SCR_TabViewComponent tabs = m_SuperMenuComponent.GetTabView();
		if (!tabs)
			return;
		foreach (SCR_TabViewContent c : tabs.GetContents())
		{
			if (c && c.m_sTabIdentifier == ARAG_TAB_ID)
				return;
		}
		tabs.AddTab(ARAG_TAB_LAYOUT, "Active Ragdoll", identifier: ARAG_TAB_ID);
	}
}

//------------------------------------------------------------------------------------------------
class ARAG_SettingsSubMenu : SCR_SubMenuBase
{
	protected SCR_SliderComponent m_MaxRagdolls;

	override void OnTabCreate(Widget menuRoot, ResourceName buttonsLayout, int index)
	{
		super.OnTabCreate(menuRoot, buttonsLayout, index);
		m_MaxRagdolls = SCR_SliderComponent.GetSliderComponent("MaxRagdolls", m_wRoot);
		if (!m_MaxRagdolls)
			return;
		m_MaxRagdolls.SetValue(ARAG_Mod.MaxRagdolls(), false);
		m_MaxRagdolls.m_OnChanged.Insert(OnMaxRagdolls);
	}

	protected void OnMaxRagdolls(SCR_SliderComponent slider, float value)
	{
		ARAG_Mod.SetMaxRagdolls(Math.Round(value), false);
	}

	override void OnTabHide()
	{
		super.OnTabHide();
		ARAG_Mod.Save();
	}

	override void OnTabRemove()
	{
		super.OnTabRemove();
		ARAG_Mod.Save();
	}
}
