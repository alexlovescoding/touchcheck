# Stage 9, a census of config files: results

2026-12-27 · Only small public files were read, no weights downloaded, no authors named · The criteria are in `TASK8.md`, written before any proportion was seen

## Conclusions
**By the written line, there is no evidence that silent normalization failure is a widespread problem.** P1 failed. P2 (same weights, different statistics) is undecided because the hashes have not all been read.

| | Random group, 1,500 | Popular group (top 500 by downloads, reported separately) |
|---|---|---|
| Has this kind of small file (postprocessor config) | 1,271 (84.7%) | 447 (89.4%) |
| Does not (old format or other) | 229 (15.3%) | 53 (10.6%) |
| Could be judged | 1,212 | 398 |
| **Action statistics missing, silently skipped** | **9 (0.74%, interval 0.39–1.41)** | 19 (4.8%, interval 3.1–7.3) |
| The two copies of the statistics contradict each other | 0 (1,208 comparable) | 0 (379 comparable) |
| Does not match the training dataset's statistics | 72 / 850 (8.5%) | 14 / 250 (5.6%) |
| States a fixed dataset version | 77 (5.1%) | 40 (8.0%) |
| Names a base model | 514 (34.3%) | 218 (43.6%) |
| Has a hash list or manifest file | 16 (1.1%) | 23 (4.6%) |
| Has a signature file | 0 | 0 |

- **P1 required ≥1%, a lower bound ≥0.5%, and ≥9/10 verified.** The random group has 0.74% with a lower bound of 0.39%, so it failed.
- **Verification:** the random group has only 9 silent failures. All were run through the real LeRobot code, and 9/9 returned the input unchanged with no error. Of 10 normal ones for comparison, 10/10 changed it. So the classification is right: the problem is real, just rare.

## How to read this
- **The popular group is higher, but that does not mean popular models are more dangerous.** 12 of the 19 belong to the official LeRobot organisation, and 12 have names that look like base models. Base models are meant to be fine-tuned, which brings new statistics, so missing ones may be normal. Run directly, though, they would skip silently. We did not confirm each case. This group was set aside in advance as a separate report and cannot replace P1.
- "Does not match" is not the same as wrong. The dataset may have been updated later. Of the 1,203 normal repositories in the random group, 850 could be checked.
- Hash lists were identified by file name. We did not look inside, or check whether they cover these small files.

## Recommendations
- Do not make this a research direction, and do not call it an attack.
- LeRobot already has issue #4415 and fix PR #4446 for the silent skip. At most we could add one data point, and only with the user's consent.
- Decide P2 once all hashes are read.

## Notes on the run
`census9.py` crashed on a train_config format we had not expected. `census9b.py` changes only the line that reads it; the classification rules are the same.
