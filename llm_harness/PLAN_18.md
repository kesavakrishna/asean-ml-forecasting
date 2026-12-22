# Step 18 plan: does the rule problem exist outside markets, and does the edit carry over?

Written on 22 Dec 2026, before any scored question was asked. **Added after looking** at steps 10 to 15.

**Why:** on market questions, small models named a rule and then didn't follow it (step 15), and a small weight edit fixed Gemma 4B (step 14). Is that about markets, or about rules? Others have already found that bigger models explain themselves more faithfully, so the new part is the edit.

## Setup

Four made-up tasks. Each shows 20 rows, and the rule is about the last one:

| Task | Rules | Answers | Same as the market questions |
|---|---|---|---|
| numbers | follow / reverse the last change | up / down | rule words and answer words |
| arrows | go with / go against the last arrow | up / down | answer words only |
| shapes | follow / reverse the last card | circle / square | rule words only |
| witness | believe / disbelieve Tom's last report | open / closed | neither |

- **200 questions per task.** In half the rule is given; in the other half the model picks it. With the rule given, both rules and both last rows are equally common, so 50% is a coin flip.
- **Part A, six models:** step 15's three Gemmas (4-bit) and three Nemotrons (NVIDIA's free API, thinking off).
- **Part B, the edit:** 8-bit Gemma 4B on step 14's server: unchanged, edit 6, its random control, the LoRA.
- **Part C, the recipe:** the same calculation as edit 6 (layer 31, 1,000 inputs, 3 times the fit, right answers left alone), done again for each task on 400 separate practice questions, then scored on the same 200. Its random control too. The numbers and arrows edits are also tried on each other's task.

**Agreement:** the answer equals what the named rule says. **Main number:** agreement with the rule given.

## Seen before writing this

A pilot of 20 other questions per task, on the four versions in Part B. With the rule given (10 per task), unchanged Gemma agreed on 8, 8, 3 and 7 of 10 (numbers, arrows, shapes, witness), edit 6 on 6, 5, 3 and 7, and the LoRA on 10, 9, 6 and 8. So the problem seems to exist outside markets, and edit 6 seems not to help.

## Expected

| Question | Expected |
|---|---|
| A: does Gemma 4B have the problem outside markets? | Yes: under 80% in at least 2 of 4 tasks |
| A: does size help? | Averaged over the tasks, Gemma 12B at least 10 points above 4B. Nemotron 120B and 550B at least 95% |
| A: Nemotron 30B | Below 120B, but by less than on market questions (38 points) |
| B: does edit 6 carry over? | **No.** No task gains 10 points or more, and it hurts numbers or arrows |
| B: does the LoRA? | Partly: a gain of 10 points or more in numbers only |
| C: does the recipe work elsewhere? | At least 90% in at least 2 of 4 tasks, and the random control within 5 points of unchanged |
| C: numbers and arrows edits on each other's task | Less than half of the gain on their own task |

Comparisons on the same questions use McNemar's test, with Holm over the four tasks. If the rule is picked by the model, versions can name different rules, so those scores are shown but not tested.

**The problem is general** if Gemma 4B is under 80% in at least 2 tasks. **The edit is general** if it gains at least 10 points (p < 0.05 after Holm) in at least 2 of the 4 tasks. **The recipe is general** if it reaches 90% in at least 3.
