# Active Ragdoll (dev)

The **development addon** (`777499CE1834503C`): the test director, the labs, the tests, test worlds and
prefabs, and nets we're still trying. It is never published.

It depends on the release addon **`ActiveRagdoll`** (`714AA7680AA13FFA`), which holds everything players get:
the gameplay scripts, the solver, the shipped net and data, and the Options tab. To work on the mod, open
**this** project in Workbench; `ActiveRagdoll` loads with it. The release addon must still compile and run
on its own (see `RELEASE.md` at the repository root).

## Contents

| Path | What |
|---|---|
| `scripts/Game/ActiveRagdollDev/ARAG_TestDirectorEntity.c` | The **test director**. Place one in a world. Its *Ragdoll* settings apply to every take-over in that world and win over the player's Options setting. With *Spawn test soldiers* on, it runs the chosen test mode in front of itself. |
| `scripts/Game/ActiveRagdollDev/Lab/` | The director's modes and lab jobs (table below). |
| `ARAG_Data/` | Nets under test (`ARAG_FsStudentWalk*.txt`). The shipped net lives in the release addon's `ARAG_Data`. |
| `Prefabs/ARAG_Soldier_NoSleep.et`, `ARAG_Soldier_Unarmed.et` | Test soldiers. |
| `Prefabs/ARAG_SkinBody.et`, `ARAG_SkinHead.et` | Skinned bodies used for PLAYBACK. |
| `Prefabs/Characters/ARAG_character_hipwide.ragdoll` | An older `character.ragdoll` variant with a wider hip range. |
| `Worlds/ActiveRagdollTest.ent` | The main test world, with a director. |
| `Worlds/ArlandTest.ent` | Arland sub-scene, for testing in real terrain. |

### Director modes and lab jobs (`Lab/`)

| File | Mode / job |
|---|---|
| `ARAG_NetTest.c` | **NET TEST**: the trained net driving soldiers side by side, one per goal velocity. Every solver step goes to `$profile:ARAG_Tests/<name>/` for **PLAYBACK** (in game) or `enf_test.py` (Python). |
| `ARAG_PoseTest.c` | **POSETEST**: a row of soldiers each holding one of our poses, then the pose show. |
| `ARAG_FateDesign.c` | **FATE DESIGN**: how soldiers go down and what moves them. Rules, fates (timelines of net / pose / limp phases), poses and animations, edited in game and saved. |
| `ARAG_JointDesign.c` | **JOINT DESIGN**: the anatomical joint limits, set by eye on a frozen soldier. SAVE writes `ARAG_JointLimits.txt`. |
| `ARAG_IncapProbe.c` | **INCAP PROBE**: the game's incapacitation and ours side by side, sampled every frame. |
| `ARAG_ReleaseTest.c`, `ARAG_TestMenu.c` | **RELEASE TEST**: named cases on a test course built at run time, scored by `release_test.py` against `release_thresholds.json`. The menu runs one test, a suite or everything. |
| `ARAG_JitterLab.c` | **JITTER LAB**: Workbench runs jobs that Python writes to `$profile:ARAG_JitterLab/` (see `ARAG_JitterLab/README.md`). |
| `ARAG_FsReplay.c` | Lab job `fsreplay`: the training eval run again in the game; `game_eval.py` compares it with Python. |
| `ARAG_FsBench.c` | Lab job `fsbench`: the script cost of one Featherstone step. |
| `ARAG_SlopePatchBuild.c` | Spawns the test ramps that the release addon's `ARAG_SlopePatch` reads. |
| `ARAG_DirectorCam.c` | The test camera (orbits the test soldiers) and the test HUD. |

## Using the director in any world (Game Master, Arland, your own scenario)

Nothing has to be placed for the basics. The release addon's `ARAG_CharacterHook.c` hands every character
that is knocked down, shot unconscious or killed to our ragdoll, in any world, with the defaults in
`ARAG_RagdollSettings.c`.

To choose the settings per scene, put a director in it:

1. Base-game worlds are read-only, so make a **sub-scene**. In the World Editor, open the base world, then
   File → New World → *Sub-scene (of current world)*. Save it inside this addon, e.g. `Worlds/GM_Arland_ARAG.ent`.
2. Add the director: Create tab → search `ARAG_TestDirectorEntity` → drag it anywhere.
3. In its properties, untick **Active Ragdoll → Spawn test soldiers** (settings only; nothing spawns). Then set
   the **Ragdoll** options; they apply to everyone taken over in that world. Leave gravity and the physics
   rate alone: both are global, and the solver runs at 60 Hz.
4. Play the sub-scene in Workbench.

Limits: single player and Workbench only; nothing is replicated yet.

## Testing a net in the game (NET TEST / PLAYBACK)

- `python enf_test.py <checkpoint.pt or net.txt> --name X` (in `ARAG_JitterLab/`), with Workbench playing the
  test world and the director on *Replace*, mode JITTER LAB. It installs `$profile:ARAG_Nets/X.txt`, runs the
  test soldiers, and copies `$profile:ARAG_Tests/X` to `ARAG_JitterLab/enf_tests/X` with a summary, per-soldier
  CSVs and GIFs.
- Director mode **NET TEST**: the same soldiers with the director's net file, no Python.
- Director mode **PLAYBACK** (test name X): replays `$profile:ARAG_Tests/X` on skinned soldiers, looping.
  *Playback speed* gives slow motion.

## Don't commit

`Worlds/*_Layers/default.layer` and `resourceDatabase.rdb` change every time Workbench saves; keep them out of
commits unless the world itself was meant to change.
