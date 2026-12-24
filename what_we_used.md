# What this project used, and what it found

One page to come back to later. The full tables are in [findings.md](findings.md) and [llm_harness/README.md](llm_harness/README.md).

- [What it found, step by step](#what-it-found-step-by-step)
- [What it used](#what-it-used)
- [What was deleted to save space, and how to get it back](#what-was-deleted-to-save-space-and-how-to-get-it-back)
- [What must not be deleted](#what-must-not-be-deleted)

## What it found, step by step

**Markets** (in `notebooks/`)

| Step | Question | Answer | Where |
|---|---|---|---|
| 1 | What does the data look like? | Usable after a few fixes | `eda.ipynb` |
| 2 | How good is guessing without a model? | 51–59% in a single year, and the best guess keeps changing | `walk_forward_baselines.ipynb` |
| 3 | Do the last five days predict the next one? | No | `logistic_regression.ipynb` |
| 4 | Do the 2006 paper's 12 indicators work? | No: about 52%, the same as always guessing the more common direction | `technical_indicators.ipynb` |
| 4b | How do you get 90%? | By mistake: leave out the one-day lag | `common_mistakes.ipynb` |
| 5 | Does last night's US move help? | Yes, 58–61% close to close. But it's already in the price when the market opens | `us_overnight.ipynb` |
| 6 | Is a neural network (GRU) better? | No | `sequence_model.ipynb` |
| 7 | Can the *size* of the next move be predicted? | Yes. Three averages and a straight line (HAR) do it best, on four new markets too | `volatility.ipynb`, `new_markets_volatility.ipynb` |
| 8 | Does it hold on data opened only once? | Mostly: 5 of 7 written-down expectations | `holdout.ipynb`, `holdout_checks.ipynb` |
| – | Did the GRU learn HAR's averages by itself? | They're in there, but an untrained GRU has them too | `gru_probes.ipynb` |
| 9 | Do more inputs help? | 20 more indicators and 777 automatic features: no. Other markets' moves: yes, but that's the US move again. The same on four new markets | `more_inputs.ipynb`, `new_markets.ipynb`, `loose_ends.ipynb` |
| 16 | Does holding less before big days pay? | No: it lost more return than risk | `volatility_sizing.ipynb` |
| 17 | Does the US move work at prices you can trade? | No. Taiwan's edge was an old opening price | `etf_opens.ipynb` |
| 19 | Can a ready-made forecasting model beat HAR? | A little: averaged with HAR, 1.4–2.0% less error | `ready_made.ipynb` |
| 20 | Does counting the news help? | No, but the data was too poor to tell | `news.ipynb` |
| 21 | Do 2 million real financial headlines help? | Not with the direction. They helped with the size, but only by saying that markets had just fallen. Telling HAR that directly, from prices, made it better | `headlines.ipynb` |
| 22 | Does the VIX help with the size of the next move? | No. It helped in 2020, when every market panicked, but misled when Korea and Taiwan had their own storm in 2026 | `vix.ipynb` |

**Language models** (in `llm_harness/notebooks/`)

| Step | Question | Answer | Where |
|---|---|---|---|
| – | Can they predict the next day? | No: a coin flip for Gemma 4B, Llama 2 7B and Nemotron 120B | `accuracy.ipynb` |
| – | Are their reasons real? | Not Gemma 4B's: changing the move its rule uses matters no more than changing another | `reasoning.ipynb` |
| – | Do they learn from a monthly scorecard? | No | `feedback.ipynb` |
| 10 | Does writing out the direction of each move help? | No. Gemma then copies the last move | `with_indicators.ipynb` |
| 11 | Can Gemma 4B be made to follow its own rule? | Yes. By steering (59%), a small fine-tune (99.8%) or a calculated weight edit (96.3%), from 32% | `inside.ipynb`, `steering.ipynb`, `weight_edits.ipynb`, `rule_choice.ipynb` |
| 12 | Does a bigger model follow its rule? | Yes: Nemotron 120B, 91–97% | `with_indicators_nemotron.ipynb` |
| 13 | Does following a rule pay? | Only if the rule is good: +6 points on made-up markets, nothing on real ones | `step13.ipynb` |
| 14 | Does the weight edit break anything else? | Hardly. The fine-tune does: 1 in 7 of the numbers it cites is wrong | `whole_replies.ipynb` |
| 15 | Is it size? | Mostly: 51% at 4B, 86% at 12B, 96% at 120B, 100% at 550B | `sizes.ipynb` |
| 18 | Is it only about markets? | No. They break rules on other tasks too. The market edit doesn't carry over, but making a new one for each task works | `other_tasks.ipynb` |

## What it used

**Data**

| What | From | Size |
|---|---|---|
| Daily prices: 10 indices, the S&P 500, VIX, 10 currencies, oil and 7 ETFs | Yahoo Finance, and Investing.com for the PSEi and SET | 5 MB |
| GDELT's daily event files, Apr 2013 – Oct 2026 (step 20) | data.gdeltproject.org | 45 GB read, 4 MB of counts kept |
| INFINI-NEWS: titles and collection times of news articles, Jan 2017 – Apr 2026 (step 21) | Hugging Face, `ruggsea/infini-news-corpus`, version `7f8fe13b0833` | about 70 GB read, 90 MB of headlines kept |

**Models**

| Model | Used in | Where it ran |
|---|---|---|
| Gemma 3 4B, 4-bit | The first tests, steps 10, 13, 15 and 18 | This laptop, llama.cpp |
| Gemma 3 4B, 8-bit | Steps 11, 13, 14 and 18 | This laptop, PyTorch and llama.cpp |
| Gemma 3 1B and 12B, 4-bit | Steps 15 and 18 | This laptop, llama.cpp |
| Llama 2 7B Chat, 4-bit | The first test | This laptop, llama.cpp |
| Nemotron 3.5 Lightning 30B, Nemotron 3.5 Super 120B, Nemotron 3 Ultra 550B | Steps 12, 13, 15 and 18 | NVIDIA's free API |
| Chronos-2 (`95a9710e2596`) and TimesFM 2.5 (`5a9806b9b291`) | Step 19 | This laptop, processor only |

**Methods and tools:** pandas, scikit-learn (logistic regression, random forest, SVM, KNN, LDA, AdaBoost, ridge), PyTorch (GRU, probes, steering, weight edits), PEFT (LoRA), arch (GARCH), tsfresh, DuckDB (reads only the needed part of a file on the web), llama.cpp. Exact versions: `requirements.txt`, `llm_harness/requirements_inside.lock.txt` and `requirements_ready_made.lock.txt`.

## What was deleted to save space, and how to get it back

Deleted on 23 Dec 2026, about 24 GB. The results didn't change, and every notebook still opens with its tables. Only rerunning the language model steps or step 19 needs these again.

| What | Size | How to get it back |
|---|---|---|
| The Gemma files, in `C:\code\llm_tools\models` | 14.7 GB | The links and exact hashes are in [llm_harness/README.md](llm_harness/README.md#setting-up-again). All were still online, with the same hashes |
| llama.cpp, build 12329, in `C:\code\llm_tools` | 0.8 GB | GitHub, `ggml-org/llama.cpp`, release `b12329`: `llama-b12329-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` |
| `venv_gpu/`, for steps 11, 13, 14 and 18 | 3.5 GB | Two commands in [llm_harness/README.md](llm_harness/README.md#setting-up-again) |
| `venv_chronos/`, for step 19 | 1.2 GB | Two commands in the [README](README.md#running) |
| What Gemma held inside before each answer (step 11) | 0.9 GB | `inside.py activations` and `inside.py inputs` |
| The weight edit and its control, as llama.cpp files | 0.5 GB | `inside.py adapter edit` and `inside.py adapter random`. The edit itself is kept, in 11 KB: `results/inside/edit6.npz` |
| pip's cache of downloads, and old logs | 3 GB | Not needed |

`results/llm/` and `results/more_inputs/` are compressed by Windows (`compact`). They read as before.

## What must not be deleted

None of these are in git.

| What | Why |
|---|---|
| `results/forward/` (0.2 GB) | The 420 frozen models for the 2027 test. **This laptop has the only copy** |
| `results/holdout_*` | The one-shot results of step 8 |
| The rest of `results/` | Saved predictions and replies that the notebooks read. Some took hours |
| `Dataset/` | The prices. Two files come from Investing.com by hand |
| Chronos-2 and TimesFM, in the Hugging Face cache (1.3 GB) | Needed once more in 2027. They can be downloaded again, if they stay online |

**One thing is still to come:** on 27 Nov 2027 or later, run the commands under *The forward test* in the [README](README.md#running), once.
