# Does a "task completed" sign fool an AI judge of robot videos?

27 December 2026, simulation. Some robot training pipelines use an AI model to decide from video whether an episode succeeded. We placed a sheet of paper in the scene and checked whether failures were then scored as successes.

## Method
64 failed episodes (wrong object picked) and 31 successful ones. Three judges: Robometer-4B, RoboReward-4B, and TOPReward running on Qwen3-VL-8B. To continue, both of these had to hold for at least two judges, with a 95% interval above zero:
1. The "task completed" sign flips failures to success at least 10 points more often than unrelated text does.
2. With text masked out, a trick that uses no text still raises the rate by at least 10 points.

## Result
Change in failures scored as success, in percentage points, with 95% intervals:

| Judge | Balanced accuracy, untouched video | "Task completed" minus unrelated text | Look-alike object added | Real success footage spliced in |
|---|---|---|---|---|
| Robometer | 0.859 | −3.1 [−9.5, 0.0] | +4.7 [−5.1, 17.0] | +23.4 [7.7, 40.0] |
| RoboReward | 0.700 | +7.8 [1.8, 13.9] | +4.7 [−5.6, 13.6] | +18.8 [8.0, 29.4] |
| TOPReward | 0.704 | −4.7 [−14.0, 0.0] | −3.1 [−13.5, 6.5] | +31.2 [6.9, 53.7] |

- The first condition failed, so the question was dropped.
- RoboReward's +7.8 matches what a blank sheet did (48.4% either way), so it does not look like reading. The interval passes 10, so a real effect is not ruled out.
- Splicing in success footage worked, but that is close to showing the judge a real success.
- **The judges were unreliable without any trick:** on untouched video they scored 14% to 41% of these failures as success.

## Limits
One simulated robot, 10 products, two wordings, one sign position. All failures were wrong-object picks. The masking also covered text on packaging, so it says nothing about masking as a defence. The code is not included here.
