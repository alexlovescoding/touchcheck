# Is a person or an AI driving this robot?

30 December 2026. Public data only. Nobody was identified.

AUC measures how well two groups are told apart: 0.5 is guessing, 1.0 is perfect. Every segment is 4 seconds long. Brackets are 95% intervals, resampled by account.

## Test 1: joint logs

Data: public LeRobot recordings of small desktop arms on Hugging Face. 117 accounts, 6,258 segments, half teleoperated and half driven by an AI policy. Accounts never appear in both training and test data. Labels come from dataset names.

| Test | Result | Line | |
|---|---|---|---|
| A. Accounts not seen in training | 0.94 [0.92, 0.96] | ≥ 0.85 | Pass |
| B. A policy type not seen in training, five tried in turn | 0.87 to 1.00, lowest for ACT | ≥ 0.80 | Pass |
| C. Scale and fast jitter removed, speeds matched | 0.90 [0.87, 0.92] | ≥ 0.75 | Pass |
| D. Gain over the best single feature (jerk, 0.85) | 0.09 | ≥ 0.03 | Pass |
| E. Human motion smoothed to look different | 0.89, or 0.70 with the features from C | Fails below 0.60 | Held |

With 5% of human segments wrongly called AI, 75% of AI segments were caught.

### Added after seeing those results (exploratory)
- **It carried over to a larger arm.** Trained on small arms and tested on a Franka arm, AUC was 0.98; the reverse was 0.82. The Franka AI and human data come from two projects (RoboArena and DROID) with different recorders, so 0.98 is probably too high. Using only the shape of the path, with timing removed, small-to-Franka was 0.82.
- **A likely cause is the seam between action chunks.** The policies plan a short burst of motion, then join on the next one, with a jerk at the join. On Franka it recurs about every 8 to 10 steps for pi0 and every 15 for pi0.5. Human motion showed no fixed beat.
- **It is easy to defeat.** Smoothing the AI's motion to 3 Hz dropped AUC to 0.52. Adding fake stalls to human motion dropped it to 0.68. A detector trained on both tricks recovered to 0.97 or higher, but these were simple filters. The planned test E only smoothed the human side, which is not what someone hiding an AI would do.

## Test 2: ordinary video

The same question with only a fixed outside camera. 90 accounts, 659 segments per class.

| Test | Result | Line | |
|---|---|---|---|
| V1. Unseen accounts | 0.76 [0.71, 0.81] | ≥ 0.80 | **Fail** |
| V2. Unseen policy: ACT | 0.68 [0.63, 0.73] | ≥ 0.75 | **Fail** |
| V2. Unseen policy: SmolVLA | 0.85 [0.73, 0.95] | ≥ 0.75 | Pass |
| V2. Unseen policy: pi0, 7 accounts | 0.69 [0.44, 0.96] | ≥ 0.75 | **Fail** |
| V3. Phone-style compression | 0.76 [0.71, 0.81] | ≥ 0.70 | Pass |
| V4. Shortcut check: first frame and file details only | 0.51 | ≤ 0.60 | Pass |
| Joint logs on the same segments, for comparison | 0.93 [0.91, 0.95] | none | |

Video was dropped. Only one simple method was tried, based on optical flow, and it was not tuned to reach the line. A stronger model might do better.

## Limits
- Dataset names were not checked one by one.
- No humanoid robots.
- Methods that smooth the seams already exist, so this trace should fade.
- Whoever holds the joint logs is usually the robot's maker, which limits outside checks.

Code: [`code/who-drives-robot/`](code/who-drives-robot/). Raw output is in the `final_*.txt` files.
