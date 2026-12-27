# TouchCheck stage 3: when a real VLA picks the wrong thing, can a weight check catch it?

2026-12-26 · All results are from simulation

## Conclusions

- **All four pass lines passed.** With swapped instructions, model A really picked up the wrong object 130 times. Width + weight caught 99.1% at 3.5% false alarms.
- **An independent vision check did not replace it.** Vision alone caught 80.0%, short of the 95% mentioned in the plan.
- **The two complement each other.** The physical check cannot separate objects close in both shape and weight (milk and orange juice), but vision can. Vision confuses some cans and bottles that the physical check separates.
- **99.1% is optimistic.** The hardest confusions happen to be rare in this sample; see "The hardest pairs".
- **The method itself is not new.** Weighing an object after the grasp to verify it was done in 2017; see "Related work".

## Pass lines

Main result: model A (`lerobot/pi05_libero_finetuned`), configuration R (real product weights), better sensors.

| Line | Requirement | Result | Passed? |
|---|---|---|---|
| C1 There is a problem | ≥60 wrong picks, ≥8 pairs | 130 picks, 27 pairs | yes |
| C2 It catches them | false alarms ≤5%, catch rate ≥70% | false alarms 3.5%, caught 99.1% (95% interval 97.1–100) | yes |
| C3 Weight contributes | ≥15 points above width alone, interval above 0 | 24.3 points higher (9.0–43.0) | yes |
| C4 It does not get in the way | success drops ≤5 points | 99.3% → 96.0%, a drop of 3.3 points | yes |

**Where 99.1% comes from:** each wrong pick was simulated once, but sensor noise was drawn 200 times to get that pick's alarm probability, and the 130 probabilities were averaged (not averaged by pair first; by pair it is 98.1%). So it is not a ratio of whole counts. In single-episode terms: without noise 1 is missed, or 129/130; with one noise draw, about 85% of the time 1 is missed and otherwise 2–3. Only three were ever missed: no. 152 (asked for orange juice, took milk, always missed), no. 91 (asked for alphabet soup, took tomato sauce, missed with probability 13%) and no. 184 (asked for pudding, took butter, 2.5%). The 3.5% false alarm rate is computed the same way, averaged by object first.

**Were thresholds set on test data? No.** The width, weight and vision thresholds come only from the threshold split (correct grasps from initial states 15–29). Testing used 30–49 and the swapped-instruction episodes. Two caveats: the vision prompt and cropping were informed by 8 scripted trial grasps that are not in the official data, and the ten-way question was added after seeing the main result. The three-way combination had no threshold of its own, which is why its false alarms reached 6.1%.

Intervals resample (instructed object, actual object) pairs. C4 was computed offline: a correct episode counts as failed if any alarm fired.

## Reproduction and wrong-pick sample

- Reproduction: 10 libero_object tasks, 10 episodes each, 99/100 successes. LeRobot reports 99.0%.
- Swapped instructions: the scene is unchanged and only the object named in the instruction is replaced by another object in the scene, 4 episodes per swap.

| Outcome of the swap | Configuration R | Configuration D |
|---|---|---|
| Wrong: the object of the original task | 59 | 63 |
| Wrong: another object in the scene | 71 | 66 |
| Right: followed the changed instruction | 63 | 67 |
| Nothing was lifted | 7 | 4 |
| Total | 200 | 200 |

Most of the 130 wrong picks in configuration R (71) were not the original task's object, so it is not accurate to say the model "only grabs what it memorised". This only looks at what was lifted, not at whether it reached the basket.

## Controls (%, configuration R, 130 wrong picks)

| Check | False alarms (better) | Caught (better) | False alarms (cheap) | Caught (cheap) |
|---|---|---|---|---|
| Gripper width only | 4.0 | 74.8 (56.1–90.6) | 4.0 | 71.2 (53.7–86.6) |
| Width + weight | 3.5 | **99.1** (97.1–100) | 3.6 | 92.2 (86.6–96.4) |
| Independent vision check | 2.5 | 80.0 (65.4–91.4) | same | same |
| Width + weight + vision (any alarm) | 6.1 | 100 | 6.2 | 98.5 (96.4–100) |

- Better sensors: width error 0.5 mm, weighing error 0.1 N. Cheap: 1.5 mm, 0.5 N. Vision is not affected by them.
- All three together exceed 5% false alarms because the errors of the two checks add up. Thresholds were not retuned for this.
- The vision model is Qwen3-VL-8B. It looks at front and wrist images (720 pixels) taken 0.45 s after the lift and answers "is the object in the gripper X?", with a threshold per object like the physical check. Using its plain yes/no answer instead gives 16.7% false alarms and 78.5% caught; it almost always says no for two of the cans.

**Answer to the question in the plan:** this vision check alone does not reach 95%, so the physical check is useful for more than "when vision is fooled too". That only shows that this one 8-billion-parameter model cannot do it on simulated images. A stronger model, or one given reference photos, might. We did not test that.

## Configuration D: LIBERO default weights (control, not a main result)

| | False alarms | Caught |
|---|---|---|
| Width only | 4.3 | 82.8 |
| Width + weight | 5.4 | 82.5 |

With default weights, weighing does not help (−0.4 points, interval −3.3 to 2.1) and C2–C4 all fail. By default the 10 products weigh only 5–32 g, which is not realistic. **Whether a weight check is useful depends on the real weight differences between objects.**

## The hardest pairs

The lowest catch rate in the main result is "asked for orange juice, took milk": only 2 cases, 50% caught, one of them missed entirely. Every other pair is above 98%.

What follows is **exploratory analysis added after seeing the main result; it plays no part in the pass decisions**:

- **If all 90 ordered pairs were equally common** (treating test data for a correct grasp of Y as "the user wanted X"): width + weight catches 96.1% (better) or 83.9% (cheap); width alone 67.8% and 63.9%.
- Three pairs where the physical check mostly fails (better sensors) but vision can tell:

| Wanted → took | Width + weight | Vision (ten-way choice) |
|---|---|---|
| milk → orange juice | 6% | 100% |
| orange juice → milk | 8% | 100% |
| butter → pudding | 6% | 88% |

- **A stronger vision question:** list the 10 products and ask which one is in the gripper. On the 130 real wrong picks it catches 79.2% at 1.8% false alarms, no better. On the 90 pairs it catches 72.8%, mostly failing on cans and bottles.
- **Partly used containers** (bottles and cartons 30–100% full): the catch rate drops to 87.6% at 4.1% false alarms.
- **Wrong weight assumptions:** each product's weight off by a random factor of up to 1.5, 200 tries: catch rate at worst 91.2%, false alarms at most 3.6%, and at least 16.4 points above width alone. The C3 interval was not computed for each try.

## Object weights and widths

| Object | Default g | Configuration R g | Narrowest collision width mm | Source for configuration R |
|---|---|---|---|---|
| alphabet_soup | 25.9 | 336 | 62.5 | retail shipping weight (a vegetable soup of the same size) |
| tomato_sauce | 26.6 | 257 | 61.8 | net 227 + can 30 (assumed) |
| cream_cheese | 6.2 | 231 | 42.7 | net 227 + wrapping 4 (assumed) |
| butter | 5.2 | 115 | 39.5 | one stick 113 + wrapping 2 (one stick is an assumption) |
| chocolate_pudding | 10.2 | 109 | 46.3 | retail shipping weight |
| ketchup | 23.2 | 397 | 36.8 | retail shipping weight, equal to the net weight, so the bottle may be missing |
| bbq_sauce | 12.2 | 545 | 29.1 | net 510 + bottle 35 (assumed) |
| salad_dressing | 21.8 | 259 | 35.5 | retail shipping weight |
| milk | 31.7 | 508 | 52.5 | taken as 1 pint (assumed) + carton 20 (assumed) |
| orange_juice | 31.7 | 516 | 52.5 | taken as 1 pint (assumed) + carton 20 (assumed) |

Each episode adds a random 2% weight difference (assumed). Sources are listed in `stage3/masses.py`. The retail pages were read through search results, not opened one by one.

## Method

- Lift: the object rises more than 3 cm while touching the fingers. Within 0.5 s after that, take the 3 consecutive steps (0.15 s) with the smallest vertical wrist acceleration.
- Weight = vertical wrist force minus the empty-hand reading from second 1 of the episode. Without noise the median error is 0.025 N, and 95% of grasps are within 0.093 N.
- Detector: for each object, only correct grasps, split by LIBERO initial state into learning (0–14), thresholds (15–29) and testing (30–49). It only knows which object the user wants, not what is really in the gripper.
- Data: configuration R has 1,000 episodes with correct instructions (99.1% success) and 200 with swapped instructions; configuration D has 500 (99.4%) and 200.
- The detection rules were written before any model data was seen. The main analysis has not changed since.

**Two changes made before running the model** (based on scripted trial grasps, not model data):
1. The empty-hand reading was moved from "just before the gripper closes" to "the start of the episode", because the palm may already be pressing on the object just before closing.
2. The vision check was given upright 720-pixel images and a threshold per object. The images LIBERO feeds the model are mirrored, so the text on the packages is reversed, and using them directly would be unfair to vision.

## Related work and novelty

| Work | What it does | Difference from ours |
|---|---|---|
| [Cartman](https://ar5iv.labs.arxiv.org/html/1709.06283) (2017) | Checks the grasped object against two sources, a scale and vision; on a mismatch it re-identifies or puts it back | **The core idea is already there.** No VLA, and the catch rate of weighing alone is not reported |
| [US 12226907](https://patents.google.com/patent/US12226907B2/en), [US 12306033](https://patents.google.com/patent/US12306033B2/en) | Compare measured weight with the target object's expected weight | **Same** (in the description; claims not checked) |
| [US 10335951](https://patents.google.com/patent/US10335951B2/en) | The description uses grip width to judge whether it is the target | **Width checks already exist** |
| [arXiv 2604.07395](https://arxiv.org/html/2604.07395) | Checks with vision after the grasp that the object is right | Comparable to our vision control; no catch rate for wrong picks |
| [DETOX](https://arxiv.org/html/2612.08621) (arXiv 2612.08621) | Outside the VLA, uses gripper opening, wrist force and joint torque against sudden release, hard contact and overspeed | Signals overlap, but it ignores object identity and does not handle "grasped the wrong object" |

So width, weight and vision checks, and their combinations, cannot be presented as new methods. What may still stand is only this: a quantitative comparison of these checks on natural wrong picks by a real VLA, showing what each one misses. The search was not a systematic review, and we cannot rule out that someone has made the same measurement.

## Known problems

- **No attacker.** The wrong picks come from swapped instructions, not an attack. An attacker who chooses objects close in weight and width could well cut the catch rate sharply. "The hardest pairs" is a warning sign.
- One model, one suite, 10 products, one gripper, all simulated. No real robot.
- Sensor errors are set values. Drift, delay and the bending of a real gripper are not modelled.
- The moment of "lift" uses simulator ground truth. A real robot would have to decide from its own signals when to start weighing.
- The 130 wrong picks are concentrated in 27 pairs, and the 4 episodes of a pair are often alike. That is why intervals are computed by pair, and why they are wide.
- Grip width differs between configurations R and D by 0.7–4.1 mm on average, so weight affects the grasp pose. The exploratory analysis swaps weights directly and ignores this.
- Milk has 12.9% false alarms, clearly above the others. The 5% is an average over objects, not met by each one.
- Decisions were made offline only. The check was not connected to the control loop to stop the robot.

## Not done

- **Model B and the adaptive attacker.** The plan asks for both once all four lines pass, but model B needs a download that requires consent first.
- The independent vision check was not run on configuration D.

## Recordings

- `demo_simulated.mp4`: a vertical demo of about 10 s, labelled as simulation. Episode swap_R_136: asked for ketchup, took butter. The stop is a simulation added afterwards; in the original experiment the robot did not stop.
- `video_clips/` (not included here): 8 episodes without captions, two cameras each, listed in `manifest.csv`. All 8 replays match the original records exactly (height difference 0). There is only 1 "missed" clip, because only one wrong pick was missed entirely in the main result.

## Reproducing

The code is in `stage3/`; the environment lives in `~/touchcheck` in WSL. Versions, random seeds and all numbers are in `results3.json`.

1. `setup_root.sh`, `setup_env.sh`: install the environment and download the models. The tokenizer needs a Hugging Face login.
2. `inspect_objects.py`, `make_jobs.py`: object data and the list of runs.
3. `rollout.py`: run episodes (`repro`, `swap_R`, `correct_R`, `swap_D`, `correct_D`).
4. `vision.py`, `analyse3.py`: vision check and main analysis.
5. `explore.py`, `vision_choice.py`, `finalize.py`: exploratory analysis and summary.
6. `replay.py`, `manifest.py`: recordings and their list (`video_clips/`).

Model weights use bfloat16 (as in the released configuration), 10 steps are executed per decision, and `torch.compile` is off.
