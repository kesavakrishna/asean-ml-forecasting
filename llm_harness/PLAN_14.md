# Step 14 plan: step 11's edits on whole replies

Written on 21 Dec 2026, before any 2019 reply below exists. **Added after looking.**

**Why:** step 11 scored edit 6 and the LoRA by replaying a saved reply up to its answer. Step 13c tried to test the evidence, but the models wrote it without llama.cpp's forced format, so half of it couldn't be checked. Here each version writes the whole reply itself, in the forced format.

## Setup

- **Questions:** step 10's saved 2019 questions, word for word (3 runs x 432 = 1,296). In planted tester they include the notebooks unchanged Gemma wrote in step 10. Nothing is fed back, so this isn't the monthly loop.
- **Versions:** unchanged; unchanged **again** (llama.cpp's replies vary a little when four are written at once, so this shows how much changes by itself); edit 6; its random control; the LoRA.
- **llama.cpp runs them all.** Edit 6 and the control are saved as adapters (`inside.py adapter`), and all three are converted with llama.cpp's own `convert_lora_to_gguf.py` (commit `0d69255c5`). Each request turns one on.
- **The 8-bit model** (`gemma-3-4b-it-Q8_0.gguf`), not step 10's 4-bit one. Edit 6 was calculated on 8-bit Gemma.

## Seen before writing this (2017–2018 questions only)

- **Replayed up to the answer, 60 planted tester questions:** in 4-bit, edit 6 agreed with its rule on 72% (98% in step 11), and the LoRA on 98%. In 8-bit, 97% and 100%, with the same answer as step 11 on 95% and 100%. So the adapters are right, and edit 6 doesn't carry over well to the 4-bit model.
- **Whole replies, 30 planted tester questions, 8-bit:** agreement was 11 of 30 unchanged, 10 again, 27 edit, 12 random, 26 LoRA. The evidence was the same as unchanged's on 25 (again), 24 (edit), 26 (random) and 2 (LoRA). Wrong cited numbers, of 90: 2, 1, 1, 1 and 14.

2019 has been scored in steps 11 to 13 too. Nothing about the edits has changed since step 11, so this tests them on more of the reply, not on new days.

## Expected

| Question | Measure | Expected |
|---|---|---|
| Does it still follow its rule? | Answer agrees with the rule it names | Edit 6: at least 85% in every run. LoRA: at least 85%. Unchanged and random: 25–45% in planted tester, 50–70% in the none runs |
| Does it name the same rule? | Same rule as unchanged | Edit 6: at least 90% in every run. LoRA: lower than edit 6 in the none runs |
| Does it cite the same evidence? | Same evidence as unchanged, all runs, edit 6 against "again" (McNemar) | Edit 6 within 5 points of "again". LoRA: under 20% |
| Is the evidence right? | Share of cited numbers that don't match the table | Edit 6 within 2 points of unchanged. LoRA: at least 5 points more |
| Does following the rule pay on planted data? | Planted tester accuracy, edit 6 minus unchanged (McNemar) | At least +10 points, p < 0.05 |
| Any skill on real data? | Real none accuracy | 46–54% for every version |

**Edit 6 works on whole replies** if it agrees with its rule at least 85% of the time in every run. **It is a clean edit** if its evidence is also within 5 points of "again" and its wrong numbers within 2 points of unchanged.

## Running it

```
llama-server -m gemma-3-4b-it-Q8_0.gguf --alias gemma-3-4b-it -ngl 99 -c 8192 -np 4 --cache-ram 0 --port 8080 --lora-init-without-apply --lora adapter_edit.gguf,adapter_random.gguf,lora.gguf
python -m llm_harness.run_whole_replies
```

6,480 replies, about 3 hours, once. A stopped run carries on where it left off. `whole_replies.ipynb` shows the scores.
