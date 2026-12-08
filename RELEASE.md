# Dev → release

Two addons:
- **ActiveRagdollDev** (`777499CE1834503C`): the lab, director and tests. Never shipped.
- **ActiveRagdoll** (`714AA7680AA13FFA`): what players get. It must compile and run alone.

`ARAG_JitterLab/release_prep.py` automates the Python side. `python release_prep.py --help` shows the same steps.

## Steps

| # | Step | How |
|---|---|---|
| 1 | **Choose the net** (only when it changes) | Export a checkpoint: `python fs_student.py --export <ckpt> --out <name>.txt`.<br>Then run `python release_prep.py --net <name>.txt`. This copies it into `ARAG_Data` and points `ARAG_RagdollSettings.s_sFsPolicy` at it. The old net goes to `ARAG_Data/old/`, which isn't shipped. |
| 2 | **Ship FATE DESIGN** (only when it changes) | SAVE in FATE DESIGN writes to the profile. `python release_prep.py --fates` copies `ARAG_Fates.txt` and `ARAG_Poses.txt` into `ARAG_Data` (via `fate_bundle.py`).<br>JOINT DESIGN's SAVE already writes into `ARAG_Data`; then run `fs_joints.py` as usual. |
| 3 | **Check + bundle** | `python release_prep.py`. See *What the check does* below. |
| 4 | **Compile the release alone** | `python release_prep.py --compile`. Close your Workbench first; the script won't kill it. |
| 5 | **Pack** | Workbench (release addon) → **Publish**. Workbench packs into `%LOCALAPPDATA%\Temp\Arma Reforger Workbench\Publishing\714AA7680AA13FFA\` before uploading, so the pack is there even if you cancel the upload or it fails. |
| 6 | **Test in the game** | `python release_prep.py --install` copies the pack to `C:\ArmaLocalMods\`. Steam launch options: `-addonsDir "C:\ArmaLocalMods" -addons 714AA7680AA13FFA`. |
| 7 | **Publish** | Workbench → Publish again, and let the upload finish. Then commit. |

Steps can be combined, e.g. `python release_prep.py --fates --compile`.

## What the check does (step 3)

**Data files**
- Every `$profile:ARAG_*.txt` the release scripts read must be in `ARAG_Data`. It lists files that are there but never read; they still get shipped.
- It warns when a **profile copy differs** from `ARAG_Data`. In Workbench the profile copy wins, so your tests wouldn't be testing what ships.

**Scripts**
- Release scripts and `addon.gproj` must not name the dev addon. The `$ActiveRagdollDev:` fallback path in `Resolve` is allowed.

**Bundle**
- Runs `bundle_data.py`. Workbench never packs `.txt` files, so the data travels inside the generated script `ARAG_BundledData.c`. The game writes it out to `$profile:ActiveRagdoll/` on first use.

**Install (step 6)**
- `--install` refuses a pack whose `ARAG_BundledData.c` doesn't match the addon's. That means you didn't Publish after the last bundle.

## In the game

- **Mod manager:** a mod loaded from launch options isn't listed there; the Mod manager only shows Workshop downloads. Look for **Settings → Active Ragdoll** instead.
- **Game log:** `Documents\My Games\ArmaReforger\logs\`. The `[ActiveRagdoll] started` line appears when the first character spawns.
- **Data files:** `profile\ActiveRagdoll\` gets filled the first time someone goes down.
- **When done:** remove the launch options once the Workshop version is subscribed, or both copies load.
