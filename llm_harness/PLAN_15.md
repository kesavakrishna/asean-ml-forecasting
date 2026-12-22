# Step 15 plan: is it size, or training?

Written on 21 Dec 2026, before any of these answers exist, except Gemma 4B's (step 10). **Added after looking.**

**Why:** Gemma 3 4B often doesn't follow the rule it names, and Nemotron 3.5 Super (120B) does. They differ in size and in family, so step 12 couldn't say which matters.

## Setup

- **The same questions for every model:** 432 of step 10's 2019 questions, word for word: 144 from each run (planted tester, planted none, real none), picked at random with a fixed seed. No monthly loop. The planted tester questions include the notebooks Gemma 4B wrote.
- **Two families:**

| Family | Models | Where |
|---|---|---|
| Gemma 3 (same generation, 4-bit) | 1B, 4B (step 10's saved replies), 12B | This computer, llama.cpp, same settings |
| Nemotron (thinking off) | 3.5 Lightning 30B, 3.5 Super 120B, 3 Ultra 550B | NVIDIA's free API |

- **Limits:** Ultra is one generation older than the other two. Nemotron's smallest model (Bolt, 4B) is listed but doesn't answer, so the families don't overlap in size: the biggest Gemma is 12B and the smallest Nemotron 30B. NVIDIA doesn't say how its models are compressed; Gemma's are 4-bit.
- **Seen before this plan:** one 2017 question sent to each Nemotron, to check that it replies.

## Measured

- **Agreement:** the answer equals what its named rule says ("none of these" left out).
- **Agreement on "reverse" rules:** the hard half. A model that copies the word it sees gets "follow" rules right for free.

## Expected

| Question | Expected |
|---|---|
| Agreement goes up with size inside Gemma | 1B at or below 4B, and 12B at least 15 points above 4B (McNemar on the same questions isn't possible when rules differ, so ranges come from resampling whole weeks) |
| Agreement inside Nemotron | At least 85% for all three, within 10 points of each other |
| "Reverse" rules, Gemma 4B | Below 50%, and the lowest or second lowest of the six |

**Size matters** if 12B beats 4B by at least 15 points and the 95% range of the difference is above 0. **Training matters too** if Gemma 12B is still at least 10 points below Nemotron 30B: that gap is more than a 2.5-times size step should give.
