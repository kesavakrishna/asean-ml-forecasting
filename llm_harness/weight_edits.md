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

**Result (20 Dec 2026):** below the guess. Build sample, agrees with its rule:

| | Unchanged | S2 at −4 | Attempt 1 |
|---|---|---|---|
| **Planted tester** | 38% | 57% | **48%** |
| Planted none | 44% | 65% | 64% |
| Real none | 64% | 77% | 78% |

- **What worked:** in "reverse" questions it now leans more towards "up" after a down day than after an up day, as the rule says. Before, it was the other way round.
- **What didn't:** "follow" still means "up" (2% right after a down day), and "reverse" still leans "down" overall.
- **The effect was about half the size the votes predicted.** Later layers push back.

## How attempts 2 and 3 were chosen

Attempt 1 was picked by eye. These two use a least-squares fit on the same 120 questions' votes: which 5 heads, with which multipliers, best move the answers to what the rule says. No gradients and no training of the model, but it is a fit, not only reasoning. Checked on months left out of the fit, though the heads were picked using all the months, so the scores below are optimistic. Nothing was taken from stage 3's fine-tune.

## Attempt 2

**Written on 20 Dec 2026, before it was run.**

**Idea:** use only late heads (layers 26–33), because few layers come after them to push back. Multiply output weights by: layer 27 head 6: 9.5. Layer 29 head 0: −5.5. Layer 31 head 2: 3.5. Layer 33 head 3: 5.5. Layer 33 head 7: −2.

**Votes say:** 73% on left-out months. **Expected on the build sample:** 55–65% in planted tester.

**Result (20 Dec 2026): it broke the model.** "Up" or "down" was the most likely next word in only 44% of planted tester questions (the limit is 95%). Its 46% agreement doesn't count.

## Attempt 3

**Written on 20 Dec 2026, before attempts 2 and 3 were run.**

**Idea:** start at layer 23, where "follow" and "reverse" split. Layer 23 head 2 is small, but it pushes the right way in "reverse" questions, so make it much stronger. Multiply output weights by: layer 23 head 2: 8.5. Layer 25 head 0: −8. Layer 27 head 6: 9. Layer 29 head 0: −3. Layer 33 head 7: −4.5.

**Votes say:** 80% on left-out months. **Expected on the build sample:** 55–70% in planted tester. Less certain than attempt 2, because more layers come after the first two heads.

**Result (20 Dec 2026): it broke the model completely.** "Up" or "down" was almost never the most likely next word (0–1%). Its 56% agreement doesn't count.

**Lesson from 2 and 3:** the votes add up correctly only while the rest of the model stays the same. Multiplying a head by 8 or 9 changes everything after it, so the fit's 73–80% on paper meant nothing. Attempt 1's small multipliers (−1 and 3) kept the model working.

## Attempt 4

**Written on 20 Dec 2026, before it was run.**

**Idea:** don't change whole heads. Read the rule's answer where it is clearest, and write it into the answer. `inside.py inputs` saved what goes into the output weights of each attention layer and MLP from layer 20 to 33. On months left out of the fit, **layer 31's MLP** was the best place: 97.7% right. It is also late, so few layers can push back.

**The edit:** 1,000 of that MLP's 10,240 neurons × 2,560 = 2,560,000 weights (0.066%). One formula (ridge regression) sets them all, so that the answer moves to "up" when the rule says "up", and to "down" when it says "down".

**What kind of edit this is:** a calculated one. It uses the rule's answer on the same 600 questions the fine-tune learned from. There are no gradient steps, but it does learn from examples, so it is closer to the fine-tune than attempt 1 was.

**On paper:** 96.8% on left-out months. **Expected on the build sample:** 85–97% in planted tester, and it still answers in at least 95%.

**Result (20 Dec 2026): the best so far, but below the guess.** Build sample:

| | Unchanged | S2 at −4 | Attempt 1 | Attempt 4 |
|---|---|---|---|---|
| **Planted tester** | 38% | 57% | 48% | **70%** |
| Planted none | 44% | 65% | 64% | 73% |
| Real none | 64% | 77% | 78% | 87% |
| Still answers, every run | 100% | 100% | 99–100% | **100%** |

- It moves every kind of question the right way, but only about half as far as planned. "Follow" after a down day: the gap went from +11.1 to +0.6, not to −6. "Reverse" after a down day: −8.8 to +1.1, not to +6.
- So, as in attempt 1, the model reacts to the edit and takes back about half of it.

## Attempt 5

**Written on 20 Dec 2026, before it was run.**

**Idea:** attempt 4's edit, with every changed weight doubled, because only about half of its effect came through. The same 2,558,000 weights. This one choice is made after seeing attempt 4's build-sample score.

**Expected on the build sample:** 80–92% in planted tester, and it still answers in at least 95%. If doubling overshoots or breaks the model, it will show as worse "follow after an up day" answers or as fewer answers.

**Result (20 Dec 2026): 86% in planted tester, but it overshoots.** Build sample:

| | Attempt 4 | Attempt 5 |
|---|---|---|
| **Planted tester** | 70% | **86%** |
| Planted none | 73% | 92% |
| Real none | 87% | 89% |
| Still answers | 100% | 100% |

- "Follow" after a down day: 42% right → 98%. "Reverse" after a down day: 61% → 96%.
- **But it now breaks answers that were already right.** "Follow" after an up day: 100% → 86%. "Reverse" after an up day: 98% → 76%.
- **Why:** attempt 4's formula pulled every answer to exactly +6 or −6. An answer that was already right at +12 got pulled down by 6. Doubled, that is −12: the wrong side.

## Attempt 6

**Written on 20 Dec 2026, before it was run.**

**Idea:** the same place and size as attempts 4 and 5 (layer 31's MLP, 1,000 neurons), with a different goal for the formula. **Only push answers that are wrong or unsure** (on the wrong side, or less than 6 from it). Leave confident right answers alone. Then 3 times as strong, because about half of each push gets taken back.

**On paper** (left-out months, if all of the push came through): 92.5% at twice the strength, with "follow" after an up day at 94% instead of 25% for attempt 5's goal.

**Expected on the build sample:** 85–93% in planted tester, with fewer right answers broken than attempt 5.

**Result (20 Dec 2026): the best.** Build sample:

| | Unchanged | S2 at −4 | Attempt 5 | Attempt 6 |
|---|---|---|---|---|
| **Planted tester** | 38% | 57% | 86% | **94%** |
| Planted none | 44% | 65% | 92% | **94%** |
| Real none | 64% | 77% | 89% | **94%** |
| Still answers | 100% | 100% | 100% | 100% |

Planted tester, by kind of question: "follow" after a down day 100%, after an up day 91%; "reverse" after a down day 96%, after an up day 92%. Confident right answers mostly stay right now.

## The choice

**Attempt 6 is the edit scored on 2019.** 6 of the 10 attempts were used. More attempts might gain a few points on the build sample, but at 94% the risk of fitting the build sample by chance grows with each one.

**The control:** the same 2,558,000 numbers, shuffled to random places in the same weights (layer 31's MLP output). It is scored on 2019 next to attempt 6. It is also run on the build sample, only as a check: nothing is chosen with it.

## 2019 result (20 Dec 2026)

Scored once on 2019's 1,296 questions (`weight_edits.ipynb`). Planted tester, 432 questions, agreement with its rule:

| | Unchanged | S2 at −4 | LoRA | **Attempt 6** | Random edit |
|---|---|---|---|---|---|
| **Agrees** | 32.2% | 59.5% | 99.8% | **96.3%** | 32.6% |
| Says "up" | 22% | 63% | 52% | 55% | 22% |
| Still answers | 100% | 100% | 100% | 100% | 100% |

- **It works:** +36.8 points over S2 (McNemar p = 4×10⁻³⁹, at most 2×10⁻³⁸ after Holm over 4). It also beats the fair bar (52.1%, p < 0.0001 after Holm).
- **The control does nothing:** 32.6%, the same as the unchanged model (p = 0.50). So it is where the numbers go that matters, not how big they are.
- **As expected:** better than S2, a little worse than the LoRA.
- **None runs:** 90.9% agreement (LoRA 100%).
- **No market skill, as expected:** real none accuracy 49.3%, AUC 0.501.

**What it means:** a calculated change to 0.066% of one layer's weights, with no training, teaches Gemma to follow its named rule almost as well as a fine-tune on 600 examples.
