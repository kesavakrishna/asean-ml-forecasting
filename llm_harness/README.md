# llm_harness

Can a language model predict tomorrow's market direction? And when it seems to, is it predicting, remembering, or making things up?

This folder is a separate experiment from the main project. It reuses the main project's data loader and scoring.

## The short answer

- **Can it predict? No.** On real markets Gemma 3 4B, Llama 2 7B and Nemotron 3.5 Super (120B) are all at a coin flip.
- **Does it remember? No clear sign of it** in the two small models. Nemotron's memory test was never finished.
- **Does it follow the rule it names?** Small models often don't, and bigger ones do: Gemma goes from 51% (4B) to 86% (12B), and Nemotron from 58% (30B) to 100% (550B). A small fine-tune or a calculated weight edit makes Gemma 4B do it.
- **Is that only about markets? No.** The same models do the same on four made-up tasks with no markets in them. The market edit doesn't carry over, but calculating a new one for each task does work: from 70% to 90%.
- **Does following a rule help?** Only when the rule is good. It pays on made-up markets with a planted rule. On real markets no rule on the menu works.

## The tests

| Test | Question | Status |
|---|---|---|
| 1. Accuracy | Does it predict, or remember? Asked three ways, before and after its training cutoff | **Gemma 3 4B: done.** No skill and no memory: AUC 0.49–0.51 everywhere, and it says "up" to almost everything. See `accuracy.ipynb`. Nemotron on NIM stopped at 829 answers (rate limits) |
| 2. Reasoning | Are the numbers it cites right, and do its reasons really drive its answers? | **Gemma 3 4B: done.** It copies numbers correctly, but its stated rule doesn't drive its answer: flipping that move changes the answer no more often than flipping another (20.0% vs 19.7%). See `reasoning.ipynb` |
| 3. Feedback | Given a scorecard each month, does its notebook of rules get better? | **Gemma 3 4B: done.** No run beats its twin (all within 1.3 points). Told which rule works on planted data, it names that rule every time but its answers don't follow it. See `feedback.ipynb` |
| 4. Old local model | Test 1 on Llama 2 7B, whose training data ends in 2022–23 | **Done.** Like Gemma: no skill, no clear memory. See `accuracy_llama2.ipynb` |
| 5. With indicators (step 10) | Test 3 again, with the direction of each move and Kim's 12 indicators written below the table. Was reading the numbers the problem? | **Gemma 3 4B: done.** No. It now copies the 1-day move's direction (61–65% of answers), whatever rule it names: in the planted tester run it named "reverse" every time and agreed with it only 35% of the time. No run beats its twin; real-data AUC 0.50, the same as the ML models. See `with_indicators.ipynb` and [PLAN_more_inputs.md](../PLAN_more_inputs.md) |
| 6. Inside the model (step 11) | Does it work out its rule's answer, and can steering, a fine-tune or a weight edit make it follow it? | **8-bit Gemma 3 4B: done.** Its rule's answer is readable inside (layers 20–30), but it answers the word: "follow" pushes it to "up", "reverse" to "down". On 2019's planted tester questions, agreement with its rule: unchanged 32%, best steering 59%, a LoRA fine-tune 99.8%, a calculated edit to 0.066% of its weights 96.3%, a random edit 33%. None adds market skill (real-data accuracy 49–51%). Step 11c: when it picks the rule itself, the edit leaves its choice of rule alone (98–100% the same), while the LoRA changes it on about a third of none-run questions. See `steering.ipynb`, `weight_edits.ipynb`, `rule_choice.ipynb`, [PLAN_11b.md](PLAN_11b.md) and [PLAN_11c.md](PLAN_11c.md) |
| 7. A bigger model (step 12) | Step 10 again on Nemotron 3.5 Super (120B, 12B active), on NVIDIA's free API. Does a bigger model follow its own rule? | **Done.** Yes: its answer agrees with its named rule 91–97% in every run (Gemma 4B: 35–64%). Told which rule works on planted data, it beats its twin by 3.1 points, p = 0.055: just short of the plan's bar, partly because the twin also found the rule about half the time. Real-data AUC 0.494. See `with_indicators_nemotron.ipynb` and [PLAN_12.md](PLAN_12.md) |
| 8. Follow-ups (step 13) | (a) Nemotron's planted tester vs its twin on new made-up markets. (b) Gemma 4B with a tool that applies its rule. (c) Do step 11's edits change the evidence it cites? | **Done.** (a) The planted rule pays: +6.0 points, p = 0.0003. (b) The tool lifts agreement to 82–85% (from 52–64%), but where the tool's word goes against the last move Gemma still copies the move 3 times in 10, and the planted run gains nothing (+0.3 points). (c) Edit 6 seemed to change the evidence on 18% of questions; test 9 shows most of that wasn't the edit. The LoRA changes it on 98%. See `step13.ipynb` and [PLAN_13.md](PLAN_13.md) |
| 9. Whole replies (step 14) | Do step 11's edits still work when the model writes the whole reply, in the forced format? | **8-bit Gemma 3 4B: done.** Yes: edit 6 follows its named rule on 97% of 2019's questions (unchanged 44%, LoRA 97%). It cites the same evidence as before on 89%, and unchanged Gemma asked twice does so on 91%. The LoRA does on 7.5%, and 14.5% of its cited numbers are wrong (unchanged: 2.2%). No market skill (49–51%). See `whole_replies.ipynb` and [PLAN_14.md](PLAN_14.md) |
| 10. Size or training? (step 15) | The same 432 questions to three Gemmas and three Nemotrons. Which of them follow the rule they name? | **Done.** Bigger ones, in both families: Gemma 1B 53%, 4B 51%, 12B 86%; Nemotron 30B 58%, 120B 96%, 550B 100%. Total size isn't the whole story: Gemma 12B beats Nemotron 30B, which uses only about 3B of its weights at a time. See `sizes.ipynb` and [PLAN_15.md](PLAN_15.md) |
| 11. Outside markets (step 18) | Four made-up tasks (numbers, arrows, shapes, a witness). Do small models break rules there too, and does the weight edit carry over? | **Done.** With the rule given, Gemma 1B follows it 48% of the time, 4B 70%, 12B 95%; Nemotron 30B 96%, 120B and 550B 100%. The market edit doesn't carry over (numbers −27 points, arrows −24). A new edit per task, made the same way, takes 8-bit Gemma 4B from 70% to 90%; the same numbers shuffled do nothing. It only fits questions like its practice ones: when Gemma picks the rule itself, witness drops from 80% to 60%. See `other_tasks.ipynb` and [PLAN_18.md](PLAN_18.md) |

## Files

| File | What it is |
|---|---|
| `client.py` | Sends a question to NVIDIA NIM or to a model on this laptop, stays under NIM's rate limit, and saves every question and reply |
| `questions.py` | The three ways of asking. `days_before()` is the wall: day t is never shown |
| `answers.py` | Reads the model's reply: the word, and P(up) |
| `run_accuracy.py` | Test 1: builds the questions and collects the answers |
| `explained.py` | Tests 2 and 3: questions whose reply must give evidence, a rule from the menu, an answer and a confidence |
| `rules.py` | The menu of checkable rules: what each rule says, turning a move upside down, and each rule's past hit rate |
| `checks.py` | Checks around every call: the wall before, reading the reply and checking cited numbers after |
| `fake_markets.py` | Made-up markets: random ones, ones with a planted rule, and a second set of those (step 13) |
| `run_reasoning.py` | Test 2: each question asked four ways (base, rescaled, mirrored, control) |
| `run_feedback.py` | Test 3: the monthly notebook loop, with its state saved after every month |
| `run_with_indicators.py` | Tests 5, 7 and 8 (steps 10, 12 and 13): test 3's loop, with the moves and indicators added below the table. `nemotron`, `planted2` and `tool` pick the later versions |
| `PLAN_2_3.md` | Tests 2 and 3's plan and expected results, written before the runs |
| `llama2_chat_template.jinja` | Llama 2's chat format. Its model file doesn't include one, so the server is given this |
| `PLAN.md` | Test 1's plan and expected results, written before the run |
| `PLAN_11.md` | Step 11's plan: probes inside Gemma, steering vectors, a small fine-tune and direct weight edits, with their controls and expected results |
| `inside.py` | Step 11's code: the replay scorer, probes, steering, the LoRA and the weight edits. Also step 13's evidence check and step 14's adapters. Its run commands are at the top |
| `inside.ipynb` | Step 11, stages 0–1: does `transformers` match llama.cpp (no: 83.5% in 4-bit, 86.0% in 8-bit), and probes. In the none runs Gemma works out its rule's answer and still answers against it on 41% of questions |
| `PLAN_11b.md` | Step 11b's plan: steering, a fine-tune and weight edits on 8-bit Gemma (added after looking) |
| `steering.ipynb` | Step 11b, stages 2–3: the steering vectors and the LoRA fine-tune, scored on 2019 |
| `weight_edits.md` | Stage 4's log: six weight edits, the reasoning behind each, and their build-sample scores |
| `weight_edits.ipynb` | Stage 4's 2019 scores: the chosen edit against steering, the LoRA and a random edit |
| `PLAN_11c.md` | Step 11c's plan: does it still follow its rule when it picks the rule itself? (added after looking) |
| `rule_choice.ipynb` | Step 11c's scores: which rule each version names, and whether it follows it |
| `PLAN_12.md` | Step 12's plan: step 10 again on Nemotron 3.5 Super |
| `with_indicators_nemotron.ipynb` | Step 12's scores, next to Gemma 4B's |
| `PLAN_13.md` | Step 13's plan: a fresh sample for Nemotron, a rule tool for Gemma, and the edits' evidence |
| `step13.ipynb` | Step 13's scores |
| `PLAN_14.md` | Step 14's plan: step 11's edits on whole replies |
| `run_whole_replies.py` | Step 14: five versions of Gemma write whole replies in llama.cpp |
| `whole_replies.ipynb` | Step 14's scores |
| `PLAN_15.md` | Step 15's plan: is it size, or training? |
| `run_sizes.py` | Step 15: the same questions to six models |
| `sizes.ipynb` | Step 15's scores |
| `PLAN_18.md` | Step 18's plan: rules outside markets |
| `other_tasks.py` | Step 18: the four made-up tasks, asked to six models and to step 14's versions |
| `task_edits.py` | Step 18: a new weight edit for each task |
| `other_tasks.ipynb` | Step 18's scores |
| `accuracy.ipynb` | Test 1's scores for Gemma: the three comparisons, the fake-data check, and a year-by-year look |
| `accuracy_llama2.ipynb` | The same scores for Llama 2 |
| `reasoning.ipynb` | Test 2's scores: the checks on each explanation, and the mirrored-against-control result |
| `feedback.ipynb` | Test 3's scores: each run against its twin, month by month, and the notebooks it wrote |
| `with_indicators.ipynb` | Test 5's scores: does it use its rule now, against its twin and test 3, and what it copies |
| `requirements_inside.txt`, `requirements_inside.lock.txt` | The packages `inside.py` and `task_edits.py` need: the main ones, and all 52 with their exact versions |

## Running

**A local model** (Gemma 3 4B) runs with [llama.cpp](https://github.com/ggml-org/llama.cpp). Download a Windows CUDA build and `gemma-3-4b-it-Q4_K_M.gguf` (2.5 GB, from `ggml-org/gemma-3-4b-it-GGUF` on Hugging Face), then start the server and leave it running:

```
llama-server -m gemma-3-4b-it-Q4_K_M.gguf --alias gemma-3-4b-it -ngl 99 -c 8192 -np 4 --cache-ram 0 --port 8080
```

`-ngl 99` puts the whole model on the graphics card. `--cache-ram 0` stops llama.cpp keeping up to 8 GB of past questions in normal memory: every question here is new, so that store is never used.

For **Llama 2 7B** (`llama-2-7b-chat.Q4_K_M.gguf`, 4.1 GB, from `TheBloke/Llama-2-7B-Chat-GGUF`):

```
llama-server -m llama-2-7b-chat.Q4_K_M.gguf --alias llama-2-7b-chat --chat-template-file llm_harness/llama2_chat_template.jinja -ngl 99 -c 2560 -np 2 --cache-ram 0 --port 8080
```

Llama 2 needs four times Gemma's memory per token (a token is a word or part of one), so it gets two slots of 1,280 tokens instead of four of 2,048. The longest question is 1,063 tokens. With Gemma's settings it overflowed the graphics card and ran three times slower.

For **step 14**, make the two edit adapters with `inside.py adapter edit` and `inside.py adapter random`. Convert them and the LoRA with llama.cpp's `convert_lora_to_gguf.py`, then use the server command in [PLAN_14.md](PLAN_14.md).

For **step 15**, Gemma 1B uses the first command with its own file and `--alias gemma-3-1b-it`. Gemma 12B (7.3 GB) doesn't fit on an 8 GB card, so part of it runs on the processor, about 10 seconds a reply:

```
llama-server -m gemma-3-12b-it-Q4_K_M.gguf --alias gemma-3-12b-it -ngl 41 -c 4096 -np 2 --cache-ram 0 --port 8080
```

**A NIM model** (Nemotron) needs your NVIDIA key in `.env` in the project folder as `NVIDIA_API_KEY=...`. That file is ignored by git.

Then, from the project folder:

```
python -m llm_harness.run_accuracy gemma pilot   # 2012-2016 days only, under a minute
python -m llm_harness.run_accuracy gemma         # the real test
python -m llm_harness.run_reasoning               # test 2, about 25 minutes
python -m llm_harness.run_feedback real tester    # test 3: one run (data: real, random, planted; feedback: none, scorecard, tester)
python -m llm_harness.run_with_indicators         # test 5: three runs, about 2 hours
python -m llm_harness.run_with_indicators nemotron            # test 7: the same on Nemotron, about 3 hours
python -m llm_harness.run_with_indicators nemotron planted2   # test 8a: new made-up markets, about 2 hours
python -m llm_harness.run_with_indicators tool                # test 8b: Gemma with the rule tool, about 1.5 hours
python -m llm_harness.run_whole_replies                       # test 9: step 11's edits, about 3 hours
python -m llm_harness.run_sizes gemma-12b                    # test 10: one model (or gemma-1b, nemotron-30b, nemotron-120b, nemotron-550b)
python -m llm_harness.other_tasks gemma-4b                   # test 11: one model, same names as above
python -m llm_harness.other_tasks versions                   # test 11: step 11's edits, on step 14's server
venv_gpu/Scripts/python llm_harness/task_edits.py            # test 11: a new edit for each task
```

Replies are saved in `results/llm/`, which is not in git. A stopped run carries on where it left off.

### Setting up again

Two large things this project needs are not in git: the packages and the model files. Both were deleted from this computer on 23 Dec 2026 to save space, once every step was scored. On that day everything below was still online, and the four Gemma files had the same hashes.

**`venv_gpu/`** (3.5 GB) is only for `inside.py` and `inside.ipynb` (steps 11, 13 and 14) and `task_edits.py` (step 18), which need GPU PyTorch. Everything else uses `venv/`. To rebuild it with the same versions (Python 3.13), from the project folder:

```
python -m venv venv_gpu
venv_gpu\Scripts\python -m pip install --no-deps -r llm_harness/requirements_inside.lock.txt
```

`inside.py` also downloads `google/gemma-3-4b-it` from Hugging Face the first time it runs. You may need to accept Gemma's licence there and log in first.

**The model files** go in `C:\code\llm_tools\models`. Check a new download with `certutil -hashfile <file> SHA256`, because a different file can give different results:

| File | Hugging Face repo | SHA-256 |
|---|---|---|
| `gemma-3-4b-it-Q4_K_M.gguf` | `ggml-org/gemma-3-4b-it-GGUF` | `882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863` |
| `gemma-3-4b-it-Q8_0.gguf` (steps 14 and 18) | `ggml-org/gemma-3-4b-it-GGUF` | `97b06383df48336e7d2f9b56b6ce545e0fa476407a62c0bd081b53447a58e644` |
| `gemma-3-1b-it-Q4_K_M.gguf` (steps 15 and 18) | `ggml-org/gemma-3-1b-it-GGUF` | `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135` |
| `gemma-3-12b-it-Q4_K_M.gguf` (steps 15 and 18) | `ggml-org/gemma-3-12b-it-GGUF` | `7bb69bff3f48a7b642355d64a90e481182a7794707b3133890646b1efa778ff5` |
| `llama-2-7b-chat.Q4_K_M.gguf` | `TheBloke/Llama-2-7B-Chat-GGUF` | `08a5566d61d7cb6b420c3e4387a39e0078e1f2fe5f055f3a03887385304d4bfa` |

**llama.cpp** was build 12329 (commit `0d69255c5`), in `C:\code\llm_tools\llama.cpp`. Get it from the GitHub release `b12329` of `ggml-org/llama.cpp`: unpack `llama-b12329-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` into one folder.

**The weight edit** can be rebuilt with `inside.py inputs` and `inside.py adapter edit`. It's also saved in 11 KB as `results/inside/edit6.npz` (not in git): the change to layer 31's `mlp.down_proj` is `left` times `right`, on the 1,000 columns in `inputs`.

**What leaves your computer:** nothing, for a local model. For a NIM model, each question sends 20 days of index prices to NVIDIA (step 18's send only made-up rows).
