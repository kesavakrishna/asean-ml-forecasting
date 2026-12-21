# Step 11c plan: does it still follow its rule when it picks the rule itself?

Written on 20 Dec 2026, after step 11b's 2019 scores and before any of this is built or run. **Added after looking.**

**Why:** every step 11b score replayed llama.cpp's saved reply up to the answer, so the rule it named was fixed. The edit and the LoRA act at every position, so they might also change which rule it names. If they push it to name a rule that suits the answer it already wanted, "agreement" would rise without it following anything.

## Setup

- **Model and questions:** as in [PLAN_11b.md](PLAN_11b.md): 8-bit Gemma, 2019's 1,296 questions (all three runs).
- **What changes:** the saved reply is replayed only up to `"rule": "`. The model then picks the rule itself, one token at a time, among the 7 rules step 10 allowed (the most likely allowed token at each step, as llama.cpp's forced format did). Then the saved text up to `"answer": "` is added and "up" vs "down" is read, as before.
- **Kept fixed:** the evidence it cited. Writing whole replies in 8-bit takes about 100 s each (about 50 hours for this), and transformers here has no forced format, so its free replies come out in a different shape.
- **Versions:** unchanged, edit 6, its random edit, the LoRA. All are already fixed: nothing is chosen here. Steering is left out: it was built for the answer position only.
- **Measures:**
  - **Same rule:** the share of questions where it names the rule the unchanged model names.
  - **Agreement:** its answer equals what the rule it names now says. "None of these" counts as not agreeing.

## Expected

| Version | Same rule as unchanged | Agreement, planted tester |
|---|---|---|
| Unchanged | (the base) | about 32%, as in the replay |
| Edit 6 | at least 90% in each run | at least 90% |
| Random edit | at least 95% | about 32% |
| LoRA | at least 90% in each run | at least 95% |

**Why:** the edit writes only along "up minus down" in the last 3 layers, and the LoRA was trained on the answer word only. Neither should matter much to which rule it names. A sanity check as well: the unchanged model should name the same rule as its saved llama.cpp reply on at least 85% of questions (8-bit matched llama.cpp's answer on 86%).

**It holds** if edit 6 names the same rule as the unchanged model on at least 90% of questions in each run, and still agrees with the rule it names on at least 90% in planted tester. That is tested with McNemar against the unchanged model and against the fair bar (always "up"). Planted tester's fair bar is worked out from the rules it names.

## Order

1. A 10-question check, to see that it runs and the replies read correctly. Nothing is scored from it.
2. 2019, once, for each version.

## Files

| File | What it is |
|---|---|
| `inside.py` | `free_rule()` and `rules <version>` |
| `rule_choice.ipynb` | The scores |
