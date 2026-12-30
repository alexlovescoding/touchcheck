# TouchCheck: an experiment log

When a robot mishears an instruction and picks up the wrong product, can measuring its **width and weight** right after the grasp catch the mistake in time to stop?

Two days, one PC (RTX 5090), all in simulation, more than 20,000 recorded episodes. **This is an experiment log, not a paper, and it does not claim a new method.** Cartman, the robot that won the 2017 Amazon Robotics Challenge (arXiv 1709.06283), already used a scale to check what it had picked up.

![Simulated demo: asked for ketchup, picked up butter, stopped because the weight is wrong](media/demo_frame.png)

*Simulation. The user asked for ketchup and the robot picked up butter. The stop shown here was simulated afterwards; in that original run the robot did not stop. Stops inside the control loop were tested from stage 5 on. [Video, 10 s](media/demo_simulated.mp4)*

## What we measured
- **The problem is real.** When the product name in the instruction is swapped and nothing checks the grasp, the wrong product ends up in the basket in 61% (pi0.5) and 70% (GR00T N1.7) of episodes.
- **The check stops it.** With the check on, that falls to 0 / 400 and 1 / 400. Against an attacker who picks the most damaging instructions, it falls from 516 and 520 to 5 and 6 (600 episodes each).
- **Weight does most of the work.** Vision mainly helps with products that are close in both weight and shape (stage 4).
- **False stops fell below 1%**, but only because the width and weight of every product in the store were registered in advance. For an unregistered product, 13%–19% of wrong picks are missed.

Unless noted, these numbers are from stage 8.

## Stage by stage
Pass lines were written down before each stage was run. Failures are reported as failures, and no line was moved.

| Stage | Question | Result | Report |
|---|---|---|---|
| 2 | In a simple simulation, do weight and touch help? | Weight does; touch missed its line and was dropped | [report2](reports/report2.md) |
| 3 | Can we tell when a real robot policy picks the wrong product? | All 4 lines passed | [report3](reports/report3.md) |
| 4 | Does it hold when the attacker knows the rules? | It held, but the gain from adding vision missed its line: 3 / 4 | [report4](reports/report4.md) |
| 5 | Does stopping on an alarm really prevent the mistake? | Yes, but false stops were 5.02%, over the line: 4 / 5 | [report5](reports/report5.md) |
| 6 | How does it compare with SAFE, a published method? | It missed less, but one margin fell short: 3 / 4 | [report6](reports/report6.md) |
| 7 | Does it hold on a different robot policy? | Stopping did; false stops and two other lines did not: 4 / 7 | [report7](reports/report7.md) |
| 8 | Can an improved check cut false stops? | Yes, but we could not show that it misses no more than before: 6 / 7 | [report8](reports/report8.md) |
| 9 | Do config files in public robot models fail silently? | Yes, but in only 0.74% of those we could judge, so it is not common; the main line failed, and the "same weights, different config" question is unfinished | [report9](reports/report9.md) |

The stage 8 check was redesigned after seeing the earlier failures, so discount its good results accordingly.

## What we learned
1. Check whether someone has already done it before starting. We only asked "is this worth publishing?" seriously after several stages.
2. Write the pass lines first. Then you cannot fool yourself afterwards.
3. Asking whether the picture looks right is not enough. A different kind of signal, here weight, works better.
4. Look at false stops and misses together. Either number alone misleads.

## Other experiments
After TouchCheck we ran five smaller tests on other questions, such as telling a human-driven robot from an AI-driven one. Most missed their lines. They are in [other-experiments](other-experiments/README.md).

## What is here
- `plans/`: the plan and pass lines written before each stage. `TASKn` belongs to stage n+1. Stage 2 has no separate plan file; its pass lines are in its report.
- `reports/`, `results/`: reports and numbers. In `results9.json`, `signature` is counted by file name; everything it found is a hash list or manifest, not a real signature.
- `code/`: the code. `FROZEN*.txt` holds the file hashes taken when each stage was locked.
- `media/`: the simulated demo.
- `other-experiments/`: later tests that are not part of TouchCheck.

The reports and plans were translated from Chinese; the originals are not published here. Local paths in a few scripts were replaced with `/path/to/touchcheck`, and the Chinese text in two scripts was translated. The hashes in `FROZEN*.txt` refer to the original files, so they do not match the changed ones.

Model weights, raw episodes and the list of repositories from stage 9 are not included, the last so as not to single anyone out. You can read everything here, but you cannot rerun it with one command.

## Limits
Simulation only, 10 products, 10 scenes. Never tested on a real robot.

The work was done by Claude Code under the author's direction. Most of the code and reports were written by AI; the author chose the direction and made the decisions.
