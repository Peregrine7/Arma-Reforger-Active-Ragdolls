# Jitter lab

Python drives Workbench trial by trial. Each trial records every physics step and splits every joint's torque by source. The lab looks for sustained jitter (impacts that only ring down are ignored) and digs down to the source by energy flow. It confirms the cause with a knob test, bisects for the gentlest fix, checks the fix doesn't cost standing or posture, and writes it into the body model's tuning file. That file is loaded by every ragdoll of that body, in every mode.

## Start it

1. In Workbench, on the test director: turn on **Rag Replace** and set the replace mode to **JITTER LAB**. Leave the body checkboxes as they are, because each job picks its own body. Press Play. The log says `JITTER LAB ready`.
2. Check Workbench is listening:

   ```
   python jitterlab.py status
   ```

3. Run the search:

   ```
   python jitterlab.py autotune
   ```

   By default this covers 11, 11+ankles and 20 bodies at 60/120/240 Hz, in the hold, stand and net scenarios.

## Other commands

Run one trial and see its report:

```
python jitterlab.py once --body 2 --rate 240 --scenario net
```

Run one trial with a knob changed:

```
python jitterlab.py once --body 1 --set j.kneeL.d=0.5
```

Re-analyse a recording (here, job 17):

```
python jitterlab.py analyse 17
```

Run the detector on synthetic cases with known answers (no Workbench needed):

```
python jitterlab.py selftest
```

Keep the trial setup the same for the whole search: for example `--knee 30` (bent-knee start) or `--duration 8`.

## What comes out

| Where | What |
|---|---|
| `profile/ARAG_Tuning_<body>.txt` | The fixes, each with its evidence as a comment. Delete a line to undo that fix. The first version of the file is kept as `.orig`. |
| `lab_history.md` | Each round: the measurement table, every test, the bisection steps and the verdicts. |
| `plots/` | For each accepted fix: wobble before and after, and the energy sources. |
| `lab_state.json` | Cached measurements, fixes, and bursts marked unfixable. Run with `--fresh` to forget them. |

## Knobs

All knobs multiply the built value.

**Per joint** (`j.<joint>.<knob>`):

| Knob | What it scales |
|---|---|
| `k` | Motor stiffness |
| `d` | Motor damping |
| `ks` | Spring-back |
| `visc` | Joint viscosity |
| `muscle` | Muscle torque at this joint |
| `spring` | Engine spring stiffness |
| `springd` | Engine spring damping |
| `cap` | Per-step torque cap |

**Other:**

| Key | What it scales |
|---|---|
| `b.<body>.mass` | Body mass |
| `m.<muscle>.k` | Muscle stiffness limit |
| `m.<muscle>.d` | Muscle damping limit |
| `g.dv_max`, `g.damp_limit`, … | Stability budgets |
| `s.<setting>` | Ragdoll settings |

See `Lab/ARAG_LabTuning.c` for the full list.

## Leg rig: the foot against the ground, alone

The knee-down leg: shin and foot on the ragdoll's own ankle joint and twin sole. The weight of the rest of him is on the knee, and a harness (an engine joint from the knee to the world) keeps the leg upright over its spot with no vertical support, so the whole weight goes through the foot. Nothing else of the ragdoll is involved. It is drawn as debug wireframe: bodies, the ankle and knee points, and a cyan ground-force bar (50 cm = his whole weight). There is no skin.

Run the ladder (each variant changes one thing from the base, 3 repeats each):

```
python jitterlab.py leg
```

Run some variants only (0 = base), or one trial by hand:

```
python jitterlab.py leg --only 0,1,2 --reps 5
python jitterlab.py once --scenario leg --set foot_mass=3.3 --set ankle=1
```

Job keys: `foot_mass`, `shin_mass`, `load` (kg), `load_body` (0 = force at the knee, 1 = a real body welded on), `foot_shape` (0 twin sole, 1 capsule, 2 box), `ankle` (0 free, 1 engine spring, 2 locked, 3 muscles + holding, 4 muscles without holding), `ankle_k`, `ankle_d`, `visc`, `push` (× weight per second from 3 s: the grip test), `settle` (s).

| Column | What it means |
|---|---|
| ground force × weight | Should be 1.00: the foot carries all of it. |
| force spread | Step-to-step spread of that force. A reliable contact is low. |
| no-contact steps | Share of steps with no ground force at all (flicker). |
| foot spin, bounce | How much the foot moves while it should be still. |
| creep | How fast the planted foot drifts across the ground. |
| force peak Hz | Where the force fluctuation sits. Near half the physics rate = solver buzz. |
| slips at mu | Grip test: push ÷ weight when the foot starts to slide. |
