# How many "successes" in real robot training data are false?

29 December 2026. Data: DROID 1.0.1, real robots driven by people, with success or failure marked by the operator on the spot.

## Method
80 episodes marked success and 40 marked failure were drawn at random. Labels were hidden, and one AI session looked at frames from several cameras and compared them with the task description. Lines fixed beforehand:
- Continue if at least 10% of successes are false, drop below 5%.
- The judge only counts as reliable if it calls at least 60% of the clear failure episodes unfinished.

One label was printed by accident before judging, so that episode was excluded.

## Result

| | Marked success (80) | Marked failure (39) |
|---|---|---|
| Finished | 57 | 7 |
| Did something else | 16 | 3 |
| Not finished | 4 | 28 |
| Could not tell | 3 | 1 |

- The judge passed its check: 28 of 38, 74%.
- On a second look, the four "not finished" successes became one real miss, two unclear, and one mistake by the judge.
- **False successes: 1 of 77, 1.3% (95% CI 0.2–7.0%).** Counting the unclear ones, 3 of 77, 3.9% (1.3–10.8%).
- Both estimates are below 5%, so the question was dropped. The intervals pass 5%, so a higher rate is not ruled out.

"Did something else" was added as a category after 16 episodes, before any other labels were revealed.

## Two side findings
- **Task descriptions that do not match the video.** All 16 "did something else" successes came from one lab, out of 31 of its successes in the sample. The practical effect looks limited, because separate language annotations exist for the videos. We found no evidence that anyone trained on this field.
- **Two columns look wrong in `lerobot/droid_1.0.1`.** In all 6 rows checked, spread across the table, `task_category` held the building name and `date` held the collector's ID. The full table was not checked, nor whether this has already been reported.

## Limits
The judge was an AI and saw five moments per episode. The second look was done with labels known. This is one dataset labelled by people, so it says nothing about data labelled automatically by AI.

Code: [`code/false-success/`](code/false-success/). The script for comparing labs and the per-episode verdicts are left out so as not to single a lab out.
