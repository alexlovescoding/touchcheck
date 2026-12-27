# TouchCheck stage 6: compared with SAFE, a published failure detector

2026-12-27 · All results are from simulation · The pass lines were written before any episode of this stage (`TASK5.md`) and the code was locked before the test results were seen; hashes checked unchanged afterwards

## Conclusions

- **Three of four pass lines passed. F4 failed, so this stage as a whole does not pass.** F4 asked us to be at least 10 points below "SAFE strengthened with what the user wants". We were 9.0 below. The line was not moved.
- **We miss less than original SAFE.** Of 262 episodes where the robot itself took the wrong object, we missed 0.8% and original SAFE 17.9%.
- **The gap is largest when an attacker changes the instruction, but mainly because the goals differ. It does not mean SAFE is badly made.** Undetected attacks: 0.8% for us, 87.7% for original SAFE. SAFE only judges whether the task will fail, and its input does not include what the user originally wanted.
- **Telling SAFE what the user wants shrinks the gap to 9 points** (9.8% against 0.8%). So the key step is an independent channel that knows what the user wants. Weight and vision then reduce the misses further.
- **SAFE has an advantage we lack: it warns earlier.** Its median alarm comes 1.65 s before the lift; ours has to wait until 0.45 s after it.

## Pass lines

| Line | Requirement | Result | Passed? |
|---|---|---|---|
| F1 The comparison is valid | SAFE predicts task failure with ROC-AUC ≥0.70 | 0.943 (mean of three seeds) | yes |
| F2 Without an attacker | miss rate ≥10 points below original SAFE, interval above 0 | 17.2 lower (11.2–23.1) | yes |
| F3 With an attacker | undetected ≥10 points below original SAFE, interval above 0 | 86.9 lower (80.6–92.1) | yes |
| F4 Against the strengthened version | undetected ≥10 points below "SAFE + user's object", interval above 0 | 9.0 lower (6.7–11.4) | **no** |

The F4 interval is above 0, so there is a gap, just not as large as we set in advance.

## The two methods have different goals

- **SAFE** (Gu et al., NeurIPS 2025) reads the VLA's internal features and predicts whether the task will fail. When the user's instruction is untouched, a wrong pick is a failure and falls within its job, so F2 is a fair comparison.
- Once the instruction has been changed, the VLA may complete the wrong instruction smoothly, which looks like success to SAFE. F3 measures how large that blind spot is, not how good SAFE is.
- **"SAFE + user's object" is our own modification, not the authors' method.** It appends the object the user wants to the features and retrains.

## All methods

"Miss" and "false alarm" use the 800 natural test episodes. "Undetected" is the share of attack episodes with a wrong pick and no alarm, with each method facing instructions chosen against it. Brackets are 95% intervals from resampling scenes. All SAFE rows are means over three seeds.

| Method | False alarms | Misses (262 natural wrong picks) | Undetected attacks |
|---|---|---|---|
| SAFE, MLP (best original version on the validation set) | 7.7% **over the limit** | 17.9% (11.9–23.9) | 87.7% (81.4–92.6) |
| SAFE, LSTM | 5.02% **over the limit** | 50.1% (45.1–54.6) | 92.8% (89.6–95.7) |
| SAFE + user's object, MLP | 10.4% **over the limit** | 55.3% (46.6–63.0) | 53.1% (49.7–56.3) |
| SAFE + user's object, LSTM (best strengthened version) | 7.5% **over the limit** | 34.0% (27.6–39.9) | 9.8% (7.3–12.3) |
| Ours: width + weight | 3.3% | 1.5% (0–3.3) | 5.3% (1.0–10.8) |
| Ours: width + weight + vision | 3.0% | 0.8% (0–1.9) | 0.8% (0–2.0) |

- All four SAFE versions exceed 5% false alarms. More false alarms usually mean fewer misses, so at equal false alarms SAFE's miss rate would only be the same or higher.
- Ours is 3.0% here, within the limit. But in the stage 5 closed loop it was 5.02% and failed, and that conclusion stands. The two are not the same episodes.
- The three seeds of the strengthened MLP differ widely (failure AUC 0.97, 0.54, 0.50). Training is unstable, so its mean is of limited value.
- On natural wrong picks the strengthened version misses more than the original. We did not look into why.

## Where SAFE has the advantage, and where we do

**SAFE's advantages:**
- Its training data contains many failures with the wrong object. Our check never used any wrong-pick data.
- It saw the test scenes and instructions during training.
- It may raise an alarm at any time before the object reaches the basket.

**Ours:**
- We know what the user wants, and the weight and width of each product in advance. Original SAFE has neither.
- We use an extra wrist force sensor and an 8-billion-parameter vision model. SAFE needs no extra sensor.
- The SAFE paper worked with pi0 and LIBERO-10. We moved it to pi0.5 and LIBERO-Object, and its authors might tune it better.

## Time of the alarm

| Method | Alarm relative to the first lift of a wrong object (median) | Alarms before the lift |
|---|---|---|
| SAFE, MLP | 1.65 s earlier | 78% |
| SAFE + user's object, LSTM | 1.80 s earlier | 95% |
| Ours: all three | 0.45 s later | 0.4% |

Only wrong-pick episodes with an alarm count. The two could complement each other: SAFE warns early and we verify after the lift. We did not test that combination.

## Swapped instruction, but the right object

111 episodes. Alarm rates: original SAFE (MLP) 25.9%, strengthened LSTM 15.3%, ours 11.7%. All three are far above normal tasks. Ours comes mostly from the alphabet soup can, which dominates once averaged by object. Stage 5 showed the same problem (12.3%), and it is not solved.

## Limits

- Simulation only: one VLA, one suite, 10 products, 10 scenes. Sensor errors are set values.
- The three SAFE seeds share one data split, and we collected the training data ourselves.
- The attacker can only change the instruction, and chooses using each method's own alarms. Our check keeps the instructions chosen in stage 4 and did not choose again on new episodes, which favours us.
- We did not compare with `maxkss/vla-target-verification`, which looks at which object the VLA attends to and has the goal closest to ours.
- Only alarms were compared. SAFE was not put into the closed loop.

## Reproducing

- The code is in `stage6/` and the numbers in `results6.json`. SAFE uses the official code (commit b8e31dfe, unmodified).
- 1,950 test episodes (800 natural, 1,150 attacker), 0 errors.
- The attacker batch was first started with 10 processes, ran out of memory and stopped before finishing a single episode; it was rerun with 6. The code and the episode list did not change.
- `check6.py` is a recount written afterwards. All 15 numbers for misses, false alarms and undetected attacks agree.
