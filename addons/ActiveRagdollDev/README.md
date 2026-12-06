# Active Ragdoll (dev)

The DEVELOPMENT addon: test director, labs, tests, test worlds and prefabs, extra nets. It depends on the
release addon `ActiveRagdoll` (gameplay scripts, the shipped net and data, the Options tab) and is never
published. Open THIS project in Workbench to work on the mod; `ActiveRagdoll` loads with it.
Scripts here live under `scripts/Game/ActiveRagdollDev/`; the gameplay ones under the release addon's
`scripts/Game/ActiveRagdoll/` (Ragdoll/, Solver/, UI/). Older notes below may use the pre-split paths.


Makes Reforger's own character ragdoll *active*: script "muscles" push the ragdoll's bodies while the
character is ragdolling. Uniforms, gear and the get-up animation stay as they are.

## Files

| File | What |
|---|---|
| `scripts/Game/ActiveRagdoll/ARAG_ActiveRagdollController.c` | **Core.** Sites, span muscles, pose model, joint modes, leg kick, fatigue, guards, sleep handling, telemetry, labels, flail → fetal. |
| `scripts/Game/ActiveRagdoll/ARAG_TestDirectorEntity.c` | Test scenario entity: spawns dummies and loops them. Settings in categories *Active Ragdoll*, *Active Ragdoll Debug*, *Active Ragdoll Tests*. |
| `scripts/Game/ActiveRagdoll/Tests/ARAG_ActiveRagdollTestController.c` | Diagnostics, extending the core through its hooks: effector calibration, joint-angle control, joint probe, site ID test, axis test, inspect / practice / joint-test programs. |
| `scripts/Game/ActiveRagdoll/Tests/ARAG_PuppetProbe.c` | Standalone ragdoll puppet driven by direct rigid-body torques (works, but it's a bare body). |
| `scripts/Game/ActiveRagdoll/Tests/ARAG_BoneOverrideTest.c` | `Animation.SetBoneMatrix` on a soldier: works, but **visual only** (physics ignores it). |
| `Prefabs/ARAG_Soldier_NoSleep.et` | Test soldier: sleep thresholds 0, ragdoll definition = `ARAG_character_hipwide.ragdoll`. |
| `Prefabs/Characters/ARAG_character_hipwide.ragdoll` | `character.ragdoll` with only the hips' X range widened to −100..10 (forward only). |
| `Prefabs/ARAG_PuppetPlain*.et` | Puppet prefabs for the puppet probe. |
| `Worlds/ActiveRagdollTest.ent` | Test world (MpTest subscene) with the director. |

## How Reforger's ragdoll can (and can't) be driven, found by testing

| Approach | Result |
|---|---|
| `PhysicsRagdoll.GetRagdoll(character)` | **null.** The character ragdoll lives inside the animation component. |
| Extra `Ragdoll` component on a soldier | **Refused:** "cannot be combined with component RagdollCharacter". |
| `PhysicsRagdoll` on a plain entity with a `Ragdoll` component | **Works** (puppet probe): direct `ApplyTorque` per body, clean control. Never keep `Physics` pointers across frames. |
| `Animation.SetBoneMatrix` on a soldier | Works as a persistent local rotation delta, **visual only**. |
| `CharacterAnimationComponent.AddRagdollEffectorDamage(...)` | **Works** - this is what the core uses. Hits every body whose centre is inside the radius; saturates around 80. |
| `CharacterAnimationComponent.GetRagdollBone(i)` | Not bounds-checked: looping it crashed Workbench. Don't. |

## Design (core)

* **Sites** = the 11 rigid bodies of `character.ragdoll`: bone + `Offset` in the bone's frame, with its
  `Mass` (pelvis, chest on Spine3, skull, upper arms, forearms incl. hands, thighs, shins incl. feet).
* **Span muscles**: equal and opposite pushes on two sites along the line between them - no net force,
  no net torque. Force = full while far from the target, fading to zero over the last few cm, plus damping.
  Per-site gain compensation, per-pair budget scaling, a uniform cap.
* **Poses**: span targets come from a model skeleton (`PoseModelPos`) built from joint angles
  (`PoseAngles`) on an upright copy of the spawn pose. The torso is the centre (no skull-anchored limbs).
* **Joint modes** per body group: ACTIVE (track the pose), STIFF (hold its shape), RELAXED (no force -
  the ragdoll's own springs and limits apply). Unspecified = relaxed.
* **Pose show** program: leg kick, hands to face, fetal with arms up, attention between.
* **Fatigue**: strength 1 → 0 and a demand threshold 0 → 1 over time (director sliders).
* **Guards** (whole-body velocity / spin feedback) only with glides on, for zero-g testing.
* **Sleep**: a ragdoll whose bones repeat exactly is asleep and ignores effectors; it's released and
  restarted.

## Ragdoll definition notes

* `character.ragdoll` limits are real: knee 0..60, spine −10..50, hip flexion only ~3 (def +X is
  extension, −X flexion in our tests). The hip-wide copy widens hip X to −100..10.
* Joint springs (`JointStiffness 5`) are kept: relaxed joints should behave like the vanilla ragdoll.

## Using it in any world (Game Master, Arland, your own scenario)

Nothing to place for the basics: `ARAG_CharacterHook.c` (a modded `SCR_CharacterControllerComponent`) hands
EVERY character that is shot unconscious or killed to our ragdoll, in any world, as long as this addon is
loaded. It uses the defaults in `ARAG_RagdollSettings.c`: our solver on, balance on, net
`$profile:ARAG_FsAmp.txt`, goal velocity 0 (stand).

To choose those settings per scene, put a director in it:

1. Make the scenario load this addon: in Workbench open this project (or a project that depends on
   ActiveRagdoll), so its scripts compile into the game.
2. Base-game worlds are read-only, so make a SUB-SCENE: World Editor -> open the base world (e.g. the Arland
   Game Master world) -> File -> New World -> "Sub-scene (of current world)" -> save it inside this addon
   (e.g. `Worlds/GM_Arland_ARAG.ent`). It shows the whole base world; your edits go in its own layer.
3. Add the director: Create tab (entity classes) -> search `ARAG_TestDirectorEntity` -> drag it anywhere.
4. In its properties: untick **Active Ragdoll -> Spawn test soldiers** (SETTINGS ONLY - nothing spawns),
   then set the **Ragdoll** options (Our solver, Balance, Balance net file, AMP goal velocity). They apply to
   everyone shot / killed in that world. Leave Gravity 1 and Physics rate 60 (both are GLOBAL).
5. Play the sub-scene in Workbench. To start it from the game's scenario list instead, copy the base
   scenario's mission header (`Missions/*.conf`) into this addon and point its World at your sub-scene.

Limits: single player / Workbench only (nothing replicated yet). In the game client (not Workbench)
`$profile:` is the GAME's profile folder (`Documents/My Games/ArmaReforger/profile`), so copy the net file there.

## Testing a net in game (NET TEST / PLAYBACK)

- `python enf_test.py <checkpoint.pt or net.txt> --name X` (ARAG_JitterLab folder) with Workbench playing the
  test world, director on Replace + mode JITTER LAB: distils, installs `$profile:ARAG_Nets/X.txt`, runs 5
  soldiers (stand / walk / back / right / left) for 10 s, copies `$profile:ARAG_Tests/X` to
  `ARAG_JitterLab/enf_tests/X` with summary.txt, per-soldier CSV + GIF, all.gif.
- Director mode NET TEST: the same 5 soldiers with the director's Balance net file, no Python.
- Director mode PLAYBACK (Test name X): replays `$profile:ARAG_Tests/X` on skinned soldiers, looping;
  Playback speed for slow motion.
