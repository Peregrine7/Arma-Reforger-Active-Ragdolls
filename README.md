# Active Ragdolls for Arma Reforger

Soldiers who are knocked down, shot unconscious or killed are taken over by a physics ragdoll driven by a
trained neural network. They stumble, try to keep their balance, brace and fall instead of collapsing limp.
Then they're handed back to the game's own ragdoll and incapacitation.

**Pre-alpha.** Single player only; nothing is replicated yet. Known problems are in [`BUGS.md`](BUGS.md).

## How it works

- **Solver.** Our own reduced-coordinate (Featherstone) articulated-body solver runs the ragdoll in script
  at 60 Hz. Joints are exact by construction, with Coulomb friction and anatomical joint limits.
- **World contact.** Engine proxy bodies follow the ragdoll's links. Their engine contacts become contact
  planes for the solver, so the ragdoll collides with terrain, buildings, vehicles and props.
- **Control.** A student net, distilled from a motion-capture tracking teacher and refined with RL, keeps
  balance. **Fates** (data-driven rules) decide what a downed soldier does: net, pose or limp phases.
- **Hand-back.** When the soldier is still or the fate ends, they go back to the game's ragdoll and the game's own
  incapacitation and wake-up.

## Repository layout

| Path | What |
|---|---|
| [`addons/ActiveRagdoll/`](addons/ActiveRagdoll/README.md) | **Release addon.** What players get: gameplay scripts (`Ragdoll/`), the solver (`Solver/`), the Options tab (`UI/`), the shipped net, joint limits, fates and poses (`ARAG_Data/`). It must compile and run alone. |
| [`addons/ActiveRagdollDev/`](addons/ActiveRagdollDev/README.md) | **Dev addon.** Test director, labs, test worlds and prefabs, nets under test. Never published. |
| [`ARAG_JitterLab/`](ARAG_JitterLab/README.md) | **Python side.** GPU training (teacher, student, RL), the reference solver, the lab that drives Workbench, net and release tests, and the release tooling. |
| [`RELEASE.md`](RELEASE.md) | Dev → release steps: choose the net, ship the fate design, check, bundle, compile alone, pack, test, publish. |
| [`BUGS.md`](BUGS.md) | Open and fixed bugs, with what was tried. |

## Working on it

1. Put this repository's contents in the Workbench folder (`Documents/My Games/ArmaReforgerWorkbench`).
   Only the addons and the lab's tools are tracked; `.gitignore` keeps out everything else.
2. Open **`addons/ActiveRagdollDev`** in Arma Reforger Tools (Workbench). The release addon loads with it.
3. Play `Worlds/ActiveRagdollTest.ent`. The test director in it runs the test modes; see the dev addon's
   README.
4. Training and lab tools: Python with PyTorch (CUDA), run from `ARAG_JitterLab/`. Pause training while
   Workbench plays tests; both want the machine.

## Playing it

Load the release addon like any other mod. Nothing needs to be placed: it runs in every mission. In the game,
**Settings → Active Ragdoll** sets how many active ragdolls can run at once (0 turns the mod off).
