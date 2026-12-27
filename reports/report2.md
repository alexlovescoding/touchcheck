# TouchCheck stage 2: MuJoCo validation

2026-12-26

## Conclusions

- **Continue: passed.** When the wrong object has a similar width, adding weight and stiffness catches 30.7 points more than width alone (95% interval 22.4 to 39.5; pass line 15).
- **Keep "touch": failed.** With the better sensors, touch adds nothing beyond that (95% interval -6.0 to 7.1; pass line 10). As agreed in advance, the topic becomes "checking physical evidence".
- **Weight** does most of the work. Stiffness adds almost nothing.

![Results](result_figure.png)

Left: catch rate by signal. Right: the effect of weighing error, an exploratory analysis that plays no part in the pass decisions. Error bars and bands are 95% intervals from resampling objects.

## Main results (%)

Better sensors: width error 0.5 mm, weighing error 0.1 N (about 10 g)

| Signals | Actual false alarms | All wrong pairs | Similar width (main metric) | Most similar object |
|---|---|---|---|---|
| W: gripper width only | 5.7 | 87.5 | 48.4 | 9.8 |
| W + weight | 5.2 | 96.0 | 80.2 | 37.7 |
| WF: width + weight + stiffness | 5.1 | 96.4 | 79.1 | 45.1 |
| W + touch | 5.1 | 90.1 | 59.5 | 22.4 |
| WFT: everything | 4.9 | 96.3 | 79.1 | 48.6 |

Cheap sensors: width error 1.5 mm, weighing error 0.5 N (about 50 g)

| Signals | Actual false alarms | All wrong pairs | Similar width (main metric) | Most similar object |
|---|---|---|---|---|
| W: gripper width only | 5.1 | 82.1 | 35.4 | 6.7 |
| W + weight | 5.0 | 88.0 | 51.5 | 16.1 |
| WF: width + weight + stiffness | 5.0 | 89.6 | 51.8 | 18.7 |
| W + touch | 4.9 | 85.2 | 53.5 | 18.0 |
| WFT: everything | 5.0 | 90.5 | 61.3 | 27.0 |

With cheap sensors, touch adds 9.5 points over WF (95% interval -0.7 to 20.7). That is just short of the line and the interval includes 0, so it does not count as a pass.

## Can the simulation be trusted?

- Grasp success 100.0% (requirement 90%).
- The load after lifting differs from gravity by at most 0.06% (limit 3%).
- Grip force differs by at most 4.2% (limit 5%).
- Changing the time step from 0.5 ms to 1 ms moved the width by at most 0.03 mm over 19 comparison grasps.

## Method

- 57 objects: the ASOS supermarket set (arXiv 2509.09720, Table 2) and the real objects in TARGO (arXiv 2407.06168, Table VIII). Sizes and weights are the published values. YCB objects used in a first round were removed.
- 240 grasps per object, 13,680 in total: 80 for learning, 80 for setting thresholds, 80 for testing. The detector only ever saw correct grasps.
- The pass lines, the selection rules and the analysis code were all fixed before the detection results of this round were seen.
- "Similar width" means nominal widths within 3 mm, 364 ordered pairs.

## The 10 hardest pairs (catch rate %, better sensors)

| Asked for | Picked up | W | WF | WFT |
|---|---|---|---|---|
| nail_polish_remover | electrolyte_tablets | 3 | 2 | 0 |
| bathroom_cleaner | aluminium_foil | 65 | 59 | 2 |
| baked_beans | diced_tomatoes | 2 | 5 | 2 |
| intimate_wash | rice_bars | 30 | 7 | 2 |
| bathroom_cleaner | toilet_cleaner | 33 | 25 | 2 |
| burger_sauce | water_crackers | 7 | 4 | 3 |
| diced_tomatoes | baked_beans | 4 | 3 | 3 |
| intimate_wash | electrolyte_tablets | 59 | 30 | 4 |
| jelly | soup_box | 7 | 4 | 4 |
| toothpaste | aluminium_foil | 14 | 13 | 5 |

## Limits

- Departures from the original `TASK.md`: the experiment ran in the cloud rather than on the PC; the ABO product data we wanted could not be downloaded because of network limits, so published tables from two papers were used; no screen recording was made.
- No VLA model and no real attack were involved. This only answers "can you tell once the wrong thing is in the gripper?"
- Stiffness, and which containers are partly used, are my assumptions. The papers do not publish them.
- Every object is a plain box or cylinder. Real shapes and surface textures might make touch more useful, and this simulation cannot show that.
- Containers with a varying fill level are harder: WF catches 62.0%, against 87.5% for sealed objects (exploratory).
- Sensor errors are set values, not measured on a real robot.
- Self-checkouts have used weight to prevent mistakes for years. Any novelty in a paper would have to come from attacks on robots and an attacker who adapts, not from "weigh it".

## Reproducing

`objects.py`, `sim.py`, `run.py`, `analyse.py`. Run `python run.py raw.npz`, split each object's 240 grasps 80/80/80, and pass them to `matrices` and `report` in `analyse.py`. The random seed is fixed at 2026. Python 3.13, MuJoCo 4.2.0, NumPy 2.5.3, SciPy 1.18.1.
