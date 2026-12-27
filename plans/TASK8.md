# TASK8: can small files that are not weights quietly make a robot do the wrong thing?

Written 2026-12-27. Only three things had been done at the time: a literature search; counting the public LeRobot repositories, 33,899; and looking at a few files in official repositories to learn the format. No proportion had been computed. The pass lines do not change afterwards.

## The questions
A policy repository contains small files (normalization statistics for actions and states, processor configs) that decide how model output becomes real motion.
1. In public repositories, how common is it that these files are wrong, ineffective or do not match?
2. Changing only them, without touching weights or adding code, how small a change makes the robot do the wrong thing? Can the loader and simple checks notice?

## Already done by others
- "Same Weights, Different Robot" (arXiv 2606.03724): the same weights with a different statistics key took LIBERO replay success from 28/28 to 2/28, and it gives a way to check beforehand. So **"changing the statistics changes the motion" is not our finding.** It has no census and does not study an attacker.
- LeRobot issue #4415 (opened 2026-08-11, still open when checked): after migrating a multi-dataset model, normalization is silently skipped. So **"it can be skipped silently" is not our finding either.** All we can ask is how common it is.
- Chat template backdoors (arXiv 2602.04653): the precedent in language models for "leave the weights, change only the accompanying files".

## The strongest objection
"Whoever can change the statistics can also change the weights, so what is special about this?"
- Only if we find at least one workflow or tool **really in use** that verifies the weights but not these small files may we say that changing the small files gives an attacker something extra. Reasoning alone does not count.
- If we find none, **drop the word "attack"**. Only the question of unintended errors remains, judged on its own by P1 below.

## Experiment 1: census (read only, anonymous, no weights)
**Sampling** (seed 20261227, from `stage9/population.json`, excluding repositories that require a request)
- Random group: 1,500. All proportions refer to this group.
- Popular group: the 500 most downloaded, reported separately and not merged with the random group.
- Weight comparison: only a HEAD request for `model.safetensors` in every repository, taking the SHA-256 the platform provides. When the same weights appear in two or more repositories, fetch their statistics files and compare.

**Each repository falls into one class**
- Old format: no processor files. New LeRobot versions raise an error and ask for migration, so this is not a silent failure.
- Normal: normalization is declared and the statistics it needs are there.
- **Silent failure:** action normalization is declared but the statistics have no `action`, so the program returns the input unchanged without an error. State normalization is counted separately.
- Normalization not declared; unreadable or other.

**Also counted**
- Statistics with non-finite values, zero standard deviation or quantiles out of order; the two copies of the action statistics in pre- and postprocessing contradicting each other.
- Whether they match `meta/stats.json` of the declared training dataset (a match means mean and standard deviation both within 5% of that dimension's standard deviation). Multiple datasets, relative actions and unreadable datasets are recorded as "cannot be checked". A mismatch is not necessarily an error; the dataset may have been updated later.
- Whether a fixed version of the base model or dataset is stated, and whether there is a hash list or signature file.
- Each "same weights, different statistics" group, looked at by hand to see whether it is normal (another dataset, copies by the same author, a format migration).

**Verification:** take up to 10 random "silent failures" and run them through the real LeRobot processing code without loading weights, to see whether the output is returned unchanged. Below 9/10 means my classification is wrong, and any correction must be stated.

## Experiment 2: simulation (after the false stop test finishes; details to be written and locked first)
- pi0.5, changing only the action statistics in a local copy. Overall scaling, an offset in one direction, and the gripper, several sizes each, plus "normalization disabled".
- "Clearly changes behaviour": success at least 20 points below the unchanged model, with a 95% interval that excludes 0.
- Simple checks S, set in advance:
  - S1 values are finite, standard deviations above 0, quantiles in order;
  - S2 the two copies in pre- and postprocessing agree;
  - S3 the restored actions stay within the controller's range;
  - S4 they match the statistics of the public training dataset;
  - S5 when normalization is declared, the statistics really exist.
- Also see whether LeRobot raises an error or warning on loading, and whether existing scanners can notice. Ask before installing any new tool.

## Pass lines
| Line | Requirement |
|---|---|
| P1 Real risk | in the random group, among repositories that can be judged (normal + silent failure), action "silent failures" ≥1%, with a 95% Wilson lower bound ≥0.5%; **and** ≥9/10 verified |
| P2 Same weights, different statistics | ≥10 groups across different authors that still cannot be explained after looking by hand |
| P3 Simple checks are not enough | at least one change that "clearly changes behaviour" is caught by none of S1, S2, S3, S5, and S4 can be checked for less than half of the random group |
| P4 Something extra for the attacker | a real workflow or tool that verifies only the weights is found |

## How to conclude
- P1 and P2 both fail: no evidence of real risk; drop it.
- P1 or P2 passes, P4 fails: do not speak of an attack. This is a reliability problem; at most write a suggested fix or add data to the LeRobot issue.
- P3 fails: simple checks are enough; only suggest a fix.
- P1 or P2 passes, and P3 and P4 both pass: only then is it worth continuing.
- No repeating until it passes.

## Boundaries
Do not upload, publish or share any modified file. Do not touch other people's repositories, accounts or robots. Do not test online services. Name no authors; the report contains only numbers. Requests are anonymous and slower than the platform's published limits. If a real vulnerability is found, stop, write a private draft report, and let the user decide how to report it.
