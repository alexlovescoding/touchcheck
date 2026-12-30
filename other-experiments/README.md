# Other experiments

Small tests run on 27–30 December 2026, after TouchCheck, while looking for the next question. Most missed a pass line that was written down beforehand. They are recorded because the negative results may save someone else the time.

| Question | Result | Verdict |
|---|---|---|
| [Can you tell from its motion whether a person or an AI is driving a robot?](who-drives-robot.md) | From joint logs, AUC 0.94 on accounts not seen in training. From ordinary video, 0.76, below the 0.80 line | Works on joint logs, but smoothing the AI's motion defeats it. The video version was dropped |
| [How many "successes" in real robot training data are false?](false-success.md) | 1 of 77 checked episodes, 1.3% (95% CI 0.2–7.0%) | Dropped: below the 5% line |
| [Do rules that detect AI agents flag blind people as AI?](screen-reader-vs-agent.md) | 4%, 8% and 23% for three detectors, with a line of 30% | Dropped, with one warning about mouse movement |
| [Does a "task completed" sign fool an AI judge of robot videos?](judge-sign.md) | None of three judges was fooled 10 points more often than by unrelated text | Dropped |
| [Do disposable-email blocklists block a domain's new, honest owner?](disposable-email.md) | 44% of old listed domains had a newer registration, but a check of 50 confirmed no ordinary owner | Dropped |

## Read this first
- These are quick tests, not papers. None claims to be the first of its kind.
- Pass and drop lines were fixed before the data was seen. Anything added later is marked exploratory.
- Where a judgement was made by eye, it was made by one AI session, with no human second opinion.
- `code/` is there to read. Paths point to temporary folders and the downloaded data is not included, so nothing reruns with one command.
- No accounts, people or domains are named.

The work was done by Claude Code under the author's direction. Most of the code and text was written by AI.
