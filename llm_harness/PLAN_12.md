# Step 12 plan: step 10 again, on a much bigger model

Written on 20 Dec 2026, before any of these answers exist. **Added after looking.**

**Why:** in step 10, Gemma 3 4B named a rule and then didn't follow it (35% agreement in planted tester). Steps 11b and 11c showed that this can be fixed inside the model. The open question from the blog: does a bigger model follow its own rule without any fixing?

## Setup

- **Model:** `nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA's free API (NIM), thinking off, temperature 0. It has 120B parameters, 12B active per word. Gemma 3 12B was the first choice, but NIM doesn't serve it to this account.
- **Everything else as in step 10:** the same 1,296 days (2017–2019), the same question with the moves and indicators below the table, the same menu, JSON shape, notebook, scorecard and tester. `run_with_indicators.py`'s wording is reused unchanged.
- **Three runs:** planted tester, planted none (its twin), real none.
- **Not the same family as Gemma,** so a difference could come from size, training or both.
- **Memory:** 2017–2019 is before its training data ends, as it was for Gemma. The main question is about following a rule, which memory can't help with. In the planted runs the markets are made up.

## Expected

| Question | Measure | Gemma 4B got | Expected |
|---|---|---|---|
| Does it follow its own rule? | The answer agrees with its named rule, months 25–36 | 35% planted tester, 59–64% none runs | **At least 85% in every run** |
| Does it use the planted rule when told? | Planted tester names "reverse the 1-day move", months 25–36 | 100% | At least 90% |
| Does that pay? | Planted tester minus its twin, all 36 months, McNemar | +0.0 points | **+5 to +10 points, p < 0.05.** The planted rule is right about 60% of the time |
| Any skill on real data? | Real none AUC | 0.501 | 0.48–0.52 |

**It counts as following its rule** if agreement is at least 85% in every run. **The planted rule pays** if planted tester beats its twin with p < 0.05.

## Order

1. The pilot: 3 months of 2016, real tester. It checks that the replies read correctly. Nothing is scored from it.
2. The three runs, once. A run stopped by NIM's quota carries on from its last saved month.

## Files

| File | What it is |
|---|---|
| `run_with_indicators.py` | `nemotron` runs step 10 on this model |
| `with_indicators_nemotron.ipynb` | The scores, against Gemma 4B's |
