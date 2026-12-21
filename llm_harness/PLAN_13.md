# Step 13 plan: three follow-ups to steps 11 and 12

Written on 21 Dec 2026, before any of these answers exist.

## 13a: does the planted rule pay for Nemotron? A fresh sample

**Why:** in step 12, Nemotron's planted tester run beat its twin by 3.1 points, p = 0.055. Too close to call.

**Setup:** step 12 again (Nemotron 3.5 Super on NIM, thinking off), on six new made-up markets of the same kind (`planted2`: seeds 300–305 instead of 200–205; "reverse the 1-day move" is right 58–61% of the time on each). Two runs: planted tester and its twin. The same 36 months and question.

| Measure | Step 12 got | Expected |
|---|---|---|
| **Main test:** planted tester minus its twin, all 36 months, McNemar | +3.1 points, p = 0.055 | +2 to +6 points. Whether p < 0.05 is about even odds |
| Both samples together (2,592 paired days), McNemar | | +3 points, p < 0.05 |
| Answer agrees with its named rule, months 25–36 | 91–97% | At least 85% in both runs |

**The planted rule pays** if the new sample alone gives p < 0.05. The pooled test is second, because the step 12 half was seen before this plan.

## 13b: Gemma 4B with a tool that applies its rule

**Why:** in step 10, Gemma 4B named a rule and then didn't apply it. Does it fail at choosing a rule, or only at carrying it out?

**Setup:** step 10 again (Gemma 3 4B, llama.cpp, the same question and three runs: planted tester, planted none, real none), with a second turn. After its reply, it's told: *A tool applied your rule "…" to the table. It says: "down".* (or *This rule gives no answer.* for "none of these"). Then it gives a final answer and confidence, in forced JSON. The final answer is the one that's scored, and the one the scorecard and notebook see.

- The model file was deleted since step 10, and was downloaded again from the same place (`ggml-org/gemma-3-4b-it-GGUF`). Before the runs, 5 of step 10's questions are asked again, uncached, to check it gives the same replies.
- Step 10's saved first turns are copied in, so wherever the question is identical (the none runs, and the tester run's first month), the first turn is step 10's own reply.

| Measure | Step 10 got | Expected |
|---|---|---|
| Final answer equals what the tool said, months 25–36 | (35–64% agreed with its rule) | **At least 90% in every run** |
| Planted tester minus its twin, all 36 months, McNemar | +0.0 points | +3 to +8 points, p < 0.05 |
| Real none AUC | 0.501 | 0.48–0.52 |

**Carrying out the rule was the problem** if the final answer follows the tool at least 90% of the time in every run.

## 13c: do the step 11 edits change the evidence it cites?

**Why:** every score in step 11 replayed the saved reply up to its answer, so the evidence (the numbers it cites) was never tested. The weight edit and the LoRA act at every position, so they could change it.

**Setup:** 8-bit Gemma in `transformers`, as in step 11. 2019's 1,296 questions. Four versions: unchanged, edit 6, its random control, the LoRA.

1. **Teacher-forced (all 1,296):** one full pass over the question and the saved reply up to `"rule"`. At each token of the evidence, the version's most likely next token. A question's evidence is **unchanged** if every one of these equals the unchanged model's.
2. **Generated (at most 20 per version):** on the first 20 questions, in a fixed random order, where a version's evidence isn't unchanged, it writes the evidence itself from the first different token. The numbers it cites are checked against the table, as step 10 did.

| Measure | Expected |
|---|---|
| Questions with unchanged evidence: random edit | At least 95% |
| … edit 6 | At least 90% |
| … LoRA | Below edit 6 (it changed a third of rule choices in step 11c) |
| Cited numbers that don't match the table, in the generated evidence | No more than in the saved replies to the same questions, plus 1 in 10 |

**The edit leaves the evidence alone** if edit 6 is at least 90%.

## Order

13a runs on NIM while 13b and 13c take turns on the graphics card (both don't fit in 8 GB). Each run once.

## Files

| File | What it is |
|---|---|
| `fake_markets.py` | `planted2`: the new made-up markets |
| `run_feedback.py` | `tool_turn`: 13b's second turn |
| `run_with_indicators.py` | `nemotron planted2` (13a), `tool` (13b) |
| `inside.py` | `evidence` (13c) |
| `step13.ipynb` | The scores |
