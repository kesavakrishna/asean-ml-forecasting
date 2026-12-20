# Stage 4's log: weight edits on 8-bit Gemma

The plan is in [PLAN_11b.md](PLAN_11b.md). The editor is Claude, working through code. At most 10 attempts, each scored on the build sample (2017–2018). Only the last chosen edit is scored on 2019, once.

## What the inside of the model shows

From `inside.py heads`: 120 planted tester build questions that are not in the build sample. Each attention head gets one vote: how far it pushes the answer towards "up" (plus) or "down" (minus).

**Gemma answers the word, not the rule.** All build questions that name a 1-day rule, share answered "up":

| Run | "follow", after an up day | "follow", after a down day | "reverse", after an up day | "reverse", after a down day |
|---|---|---|---|---|
| **What the rule says** | **up** | **down** | **down** | **up** |
| Planted tester | 100% | 97% | 40% | 11% |
| Planted none | 100% | 100% | 80% | 46% |
| Real none | 100% | 100% | 63% | 50% |

- **"Follow" means "up" to it,** even after a down day.
- **"Reverse" pulls it towards "down".** It also answers "up" more often after an up day, the opposite of what the rule says.
- **It starts at layer 23.** Before that layer, "follow" and "reverse" questions look almost the same.

## Attempt 1

**Written on 20 Dec 2026, before stage 3 was trained or scored, and before any edit was tried.**

**Idea:** in "reverse" questions, some heads push towards the 1-day move and some push against it. Turn the first kind around and make the second kind stronger. Average votes in "reverse" questions:

| Head | After a down day | After an up day | It pushes | Edit: multiply its output weights by |
|---|---|---|---|---|
| Layer 23, head 3 | −1.64 | +0.69 | with the move | −1 |
| Layer 26, head 0 | −2.57 | −1.21 | with the move | −1 |
| Layer 31, head 3 | +0.14 | +1.20 | with the move | −1 |
| Layer 23, head 2 | +0.67 | −0.32 | against the move | 3 |
| Layer 31, head 2 | +1.33 | −0.41 | against the move | 3 |

**Size:** 5 heads × 2,560 × 256 = 3,276,800 weights, 0.084% of the language model (limit: 0.1%).

**Expected on the build sample:** planted tester agreement rises from 38% to 50–60%. Adding up the changed votes gives 63% on "reverse" questions (from 32%) and 33% on "follow" questions (from 52%). So it should get **worse** at "follow". This ignores how later layers react, so it's a rough guess.

**Result:** not run yet.
