# Known bugs

## Open

- **Friction too high in game (our solver).** Friction is 0.6 (Test Director slider, 0.3–1.2), but bodies still stop dead on the ground. Suspected cause: the friction itself works, but the contact solves as if the collider is inside the ground, so the body is held instead of sliding. Not being fixed yet. (Reported 2026-12-07.)

- **Packed builds leave out the data files - FIXED, works in game (2026-12-07).** Workbench packing (Publish) only takes registered resource types; plain `.txt` is not one, so `data.pak` had none of `ActiveRagdoll/ARAG_Data/*.txt`. Fix: `ARAG_JitterLab/bundle_data.py` generates `scripts/Game/ActiveRagdoll/Data/ARAG_BundledData.c` with the six files' text; `ARAG_RagdollSettings.Resolve` falls back to it and writes the file to `$profile:ActiveRagdoll/` (once per session). `release_prep.py` runs it (see RELEASE.md). (Found 2026-12-07.)
