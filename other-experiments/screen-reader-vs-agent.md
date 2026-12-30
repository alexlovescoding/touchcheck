# Do rules that detect AI agents flag blind people as AI?

30 December 2026. AI agents are often detected by what is missing: no mouse trail, unusual typing rhythm. People who use screen readers rarely use a mouse either.

## Method
Data: [berkeley-hci/Reduced-A11y-CUA](https://huggingface.co/datasets/berkeley-hci/Reduced-A11y-CUA) (CC BY 4.0, arXiv 2602.09310). Eight blind or low-vision people, eight sighted people and two AI models did the same 60 tasks.

Three kinds of detector were trained on sighted people and AI only, set to flag about 5% of sighted sessions, then tested on blind users they had not seen. Lines fixed beforehand: continue if at least 30% of blind users' sessions are flagged, drop below 15%.

## Result

| Test | Blind users' sessions flagged as AI, three detectors |
|---|---|
| **Main test: web logs, 12 web tasks** | **4%, 8%, 23%** |
| Typing rhythm only, same tasks | 0%, 1%, 3% |
| Mouse movement added, browser, 12 web tasks (exploratory) | 0%, 0%, 100% |
| Mouse movement added, all programs, 60 tasks (exploratory) | 0%, 100%, 100% |
| Same, with other blind users added to training (exploratory) | 1%, 4%, 5% |

The main test did not reach 30%, so the question was dropped.

## The useful part
Recordings with no mouse movement at all: 476 of 477 from blind users, 215 of 215 from AI, 0 of 479 from sighted users. In this data a rule based only on mouse movement cannot separate blind users from AI.

**So a missing mouse trail is not proof of an AI, and people who use screen readers belong in the training data.** Adding them removed most of the false flags.

## Limits
- Only eight blind or low-vision people.
- The main test had only 10 sessions of AI in its default mode; detectors caught 40% to 80% of them.
- Mouse data was sparse and came from desktop recording.
- These detectors were trained for this test. They are not commercial products, and the AI models were not trying to pass as human.
- The model settings were made smaller partway through because training was too slow, before any false-flag results were seen.

Code and full numbers: [`code/screen-reader-vs-agent/`](code/screen-reader-vs-agent/). `analysis.py` is incomplete: the exported file is missing the cell that defines `table` and `run`, so it documents the approach but cannot be rerun.
