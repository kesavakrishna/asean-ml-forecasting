# asean-ml-forecasting

[![tests](https://github.com/kesavakrishna/asean-ml-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/kesavakrishna/asean-ml-forecasting/actions/workflows/tests.yml)

**Can machine learning predict whether a stock index will go up or down tomorrow?**

Kumar & Thenmozhi (2006) reported 56–68% accuracy on India's Nifty using 12 technical indicators. This project re-tests that setup on the five ASEAN indices (Indonesia, Malaysia, the Philippines, Singapore and Thailand) plus the Nifty, with data from 2012 to 2026. The evaluation is built so that it can't cheat, and the final test used data that was opened only once.

## The short answer

- **From a market's own past prices: no.** Seven models score about 52%, the same as always guessing the more common direction (the "fair bar"). Adding 20 more standard indicators, or 777 automatic features from tsfresh, changes nothing (step 9). Four markets never looked at before (Korea, Taiwan, Hong Kong, Japan) show the same.
- **From the overnight US move: yes, but it can't be traded.** On new data it gets 53–58% of close-to-close days right, against fair bars of 50–54%. By the time the market opens, the price already contains it. With ETF prices, Taiwan's apparent edge after the open disappears: it was a stale index open (step 17).
- **Tomorrow's volatility: yes.** How big the move will be is predictable, and a three-number linear model (HAR) is at least as good as a random forest, GARCH and a GRU. The same holds on four markets it was never tried on (Korea, Taiwan, Hong Kong, Japan), with every planned expectation met.
- **From a language model: no.** Gemma 3 4B, Llama 2 7B and Nemotron 3.5 Super, shown the last 20 days of prices, are all at a coin flip ([llm_harness/](llm_harness/README.md)).
- **Does that make a smoother ride? No.** Holding less before big days lowered the return more than the risk (step 16).
- **From the news: no.** A program that learned which words go with up and down days can tell from a day's headlines how the market moved that day, in 6 of 10 markets (correlations of 0.6 to 0.9). But the night's headlines don't help with the next day's direction. They seemed to help with its size, until it turned out they only repeated that markets had just fallen, which prices already say (step 21).
- **The best volatility model so far** came out of that. Tell HAR which way the US and the market last moved, and average it with Google's ready-made TimesFM. That has 3.4 to 5.1% less error than HAR alone, and it's better in all 10 markets (steps 19 and 21). It was found after looking, so it gets one check on 2027's days. Adding the VIX, the US market's own forecast of its moves, didn't help (step 22).
- **High scores are easy to get by mistake.** Remove one line, the one-day lag on the indicators, and five of those models go from 52% to 90%.

![One missing lag turns a coin flip into 90%: honest 52.0%, tuned on the test year 53.9%, without the lag 89.8%](figures/mistakes.png)

Every step's setup, tables and conclusions are in [findings.md](findings.md). The same story as a short article is in [blog.md](blog.md). One page with every step's answer, everything that was used and how to get it back is [what_we_used.md](what_we_used.md).

## The final test

The last three and a half years of data (17 Mar 2023 – 23 Oct 2026) were set aside from the start. Before they were opened, the tests and the expected results were written down and committed ([`87aa8d5`](https://github.com/kesavakrishna/asean-ml-forecasting/commit/87aa8d5)). Each test then ran once.

| Test | Expected before looking | Result |
|---|---|---|
| The paper's setup: seven models on a market's own past prices | No edge | **No edge.** Every model's range includes zero |
| The US move, close-to-close | Beats the fair bar | **Yes:** +4.3 points over six markets (range 2.2 to 6.3), but weaker than in development |
| The US move, open-to-close (the version you could trade) | Any edge stays below trading costs | **Worse than that:** the Philippines trades lost money before costs, and Malaysia's edge is gone |
| India: "same as yesterday" | Unsure | **Not real:** 52.9% against a fair bar of 53.7% |
| Volatility: HAR against "same as yesterday" and GARCH | HAR wins | **Yes.** Ahead of both in all six markets; the lead over GARCH is clear in four |
| Volatility: HAR against the GRU | HAR wins | **A tie** outside Thailand |
| Volatility: adding the US move to HAR | Adds a little | **No:** it adds nothing |

Two of the seven expectations were wrong. They're reported as they came out.

![Accuracy minus the fair bar on the holdout: the paper's seven models sit at zero, the US move is 4.3 points above](figures/holdout_direction.png)

![HAR's R² by market, development against holdout: lower on the holdout in five of six markets](figures/holdout_volatility.png)

**Still to come: a forward test.** Step 9's 420 models (10 markets) were trained on every day to 23 Oct 2026 and frozen on 14 Nov 2026, with a hash of each in `forward_test_models.csv`. They'll be scored once, on 24 Oct 2026 – 26 Nov 2027, days that didn't exist when they were trained. The plan and expected results are in [PLAN_clean_checks.md](plans/PLAN_clean_checks.md). Steps 16, 17, 19 and 21 get their one check on the same days (`forward_checks.py`).

**A stricter second look, added afterwards.** The holdout has 123 significance tests, and with that many some pass by luck. Adjusting for that leaves 20 of the 36 significant results. The results in the table above already allow for it. The details are in [findings.md](findings.md#step-8-checked-more-strictly-added-after-looking).

## Why the numbers can be trusted

- **Walk-forward testing.** For each test year, a model trains on every year up to two years before, picks its settings on the year before, and is then tested. The features for a day use data only up to the day before.
- **A fair bar.** Every model is compared with always guessing whichever direction was more common before the test year, using a paired test.
- **A leakage test that proves it can fail.** `test_leakage.py` changes the future and checks that nothing computed for the past moves. It also plants leaks on purpose and checks that each one is caught. It runs on every push, on made-up data because the real data can't be shared.
- **A holdout opened once.** The plan was committed before the data was read, and nothing was changed after looking.
- **Mistakes made on purpose.** `common_mistakes.ipynb` shows what the two usual mistakes do to the score: tuning on the test year adds 1.9 points, and a missing lag gives 90%.

## What's in the repo

| Where | What |
|---|---|
| [findings.md](findings.md) | Every step's setup, tables and conclusions |
| [what_we_used.md](what_we_used.md) | One page: every step's answer and its notebook, the data, models and tools used, and how to get back what was deleted |
| [blog.md](blog.md) | The project as a short article |
| `notebooks/` | One or more per step, with their results saved inside. [This list](what_we_used.md#what-it-found-step-by-step) says which is which |
| `plans/` | The plans and expected results from step 9 on, each committed before its results |
| `figures/` | The charts, saved by the notebooks |
| `llm_harness/` | A separate experiment: can a language model predict the next day, does it remember, and does it follow the rule it names? See [its own README](llm_harness/README.md) |
| `forward_test.ipynb`, `forward_test_models.csv` | The 2027 test's scoring, written before the new days exist, and each frozen model's setting, fair bar and hash |
| `results/` | Saved predictions, so a rerun skips finished work. Not in git. Delete the step 4b and step 7 files after changing a model. Keep the `holdout_*` files: they're the one-shot results |
| `requirements.txt` | The package versions the results were produced with. `requirements_ready_made.lock.txt` is the same for step 19's ready-made models, which need their own environment |

**The code**

| File | What it does |
|---|---|
| `data.py` | Loads, cleans and checks the prices, development period only unless asked. Also the S&P 500, VIX, currencies, oil and the ETFs. Every step after the EDA uses this |
| `download_data.py` | Downloads them into `Dataset/`, up to fixed end dates |
| `features.py` | What the models are shown: past returns, the 12 indicators, the US move, step 9's extra inputs, daily ranges, the VIX. Also the two labels (close-to-close, open-to-close) |
| `evaluation.py` | Walk-forward splits, the scores, the fair bar, paired tests (McNemar and Diebold-Mariano), Holm's adjustment for many tests, bootstrap ranges, the money test |
| `models.py` | Logistic regression in sklearn and PyTorch, the walk-forward loop, per-year and pooled reports |
| `classifiers.py` | Step 4's models: the six sklearn classifiers and the PyTorch network |
| `gru.py`, `gru_probes.py` | Step 6's GRU, and what its memory holds |
| `volatility.py`, `volatility_sizing.py` | Step 7: predicts how big a move will be (HAR, GARCH, forest, GRU) and scores it. Step 16: holds less of the index before big days |
| `more_inputs.py` | Step 9: runs and scores the seven models on the four sets of inputs |
| `ready_made.py` | Step 19: the ready-made models, Chronos-2 and TimesFM 2.5 |
| `news_data.py`, `news.py` | Step 20: counts each country's news per day, and tests whether the counts help. `news.py` run alone checks itself on made-up news |
| `headlines_data.py`, `headlines.py` | Step 21: the same for 2 million financial headlines, each with the second it was collected |
| `forward_test.py` | The 2027 test. `freeze` trained and saved step 9's models on every day to 23 Oct 2026. `score` (late 2027) checks their hashes and predicts the new days |
| `forward_checks.py` | The same new days, for the four small checks promised in steps 16, 17, 19 and 21. With `old` it gives those notebooks' own numbers |
| `charts.py` | The shared look of the charts |
| `test_leakage.py` | Checks that nothing computed for day t changes when data after t is removed or scrambled, and that features for day t don't use day t itself |
| `make_fake_data.py` | Writes made-up prices into `fake_data/`, so the leakage test can run without the real data |

## Data

| Market | Index | Source | File in `Dataset/` |
|---|---|---|---|
| Indonesia | IDX Composite | Yahoo `^JKSE` | `Jakarta Composite (Yahoo).csv` |
| Malaysia | FTSE Bursa Malaysia KLCI | Yahoo `^KLSE` | `FTSE Bursa Malaysia KLCI (Yahoo).csv` |
| Philippines | PSEi Composite | Investing.com | `PSEi Composite Historical Data.csv` |
| Singapore | Straits Times Index | Yahoo `^STI` | `Straits Times Index (Yahoo).csv` |
| Thailand | SET Index | Investing.com | `SET Index Historical Data.csv` |
| India | Nifty 50 | Yahoo `^NSEI` | `Nifty 50 (Yahoo).csv` |

- **Coverage:** every market runs from 1 Jan 2012 to 23 Oct 2026. Thailand's last day is 22 Oct, because 23 Oct is a Thai holiday.
- **Development:** 1 Jan 2012 to 16 Mar 2023. Steps 1–7 and the interpretability work use only this, and their last test year is 2022.
- **Holdout:** 17 Mar 2023 to 23 Oct 2026. It was opened once, for step 8. `load_market()` leaves it out unless called with `include_holdout=True`. The two holdout notebooks, step 9 and the `llm_harness/` experiment do that. Since step 8 it counts as development data, and step 9 tests on 2017–2026.
- **US data:** S&P 500 from Yahoo `^GSPC`. 2010–2022 for development, plus a separate 2023–2026 file that only the holdout and step 9 read.
- **Other markets (step 9):** VIX (`^VIX`), each market's currency per US dollar (`IDR=X`, `MYR=X`, `PHP=X`, `SGD=X`, `THB=X`, `INR=X`) and Brent oil (`BZ=F`), closes only, 2010 to 23 Oct 2026, in `Other markets (Yahoo).csv`.
- **New markets (the clean check):** Korea (KOSPI, `^KS11`), Taiwan (TAIEX, `^TWII`), Hong Kong (Hang Seng, `^HSI`) and Japan (Nikkei 225, `^N225`), downloaded only after steps 9 and 10 were written up, in `KOSPI (Yahoo).csv`, `TAIEX (Yahoo).csv`, `Hang Seng (Yahoo).csv` and `Nikkei 225 (Yahoo).csv`. Their currencies (`KRW=X`, `TWD=X`, `HKD=X`, `JPY=X`) are in `New market currencies (Yahoo).csv`. Taiwan's last day is 22 Oct. The bad-print rule blanks 148 Taiwan dollar closes (Yahoo's 2011–2016 series is broken) and 44 Hong Kong dollar closes (it is pegged, so ordinary closes look like jumps).

- **Forward test data (late 2027 only):** the same files to 26 Nov 2027, in `Dataset/forward/`, so the fixed files in `Dataset/` never change.

**Getting the data.** The data files aren't in this repo, for licensing reasons.
1. Run `python download_data.py`. It downloads the four Yahoo markets and the S&P 500 up to a fixed end date, so every run gets the same data. For step 9, also run `python download_data.py others`, for the new markets `python download_data.py new_markets`, and for step 17 `python download_data.py etfs`.
2. From Investing.com (free account), open the historical data pages for **PSEi Composite** and **SET Index**. Choose Daily, set 01/01/2012 to 10/23/2026, click Download, and save the files in `Dataset/` under the names above.

## Running

Tested with Python 3.13.

```
pip install -r requirements.txt
python download_data.py        # then add the two Investing.com files (see Data)
python test_leakage.py
jupyter notebook notebooks/    # open any of them
```

Most notebooks finish in a few minutes. These take longer on a first run, or need something else first:

| Notebook | Time | Needs first |
|---|---|---|
| `technical_indicators` | 25 minutes | |
| `common_mistakes` | 20 minutes | |
| `sequence_model` | 35 minutes | |
| `volatility` | 20 minutes | |
| `gru_probes` | under 10 minutes | `volatility` |
| `holdout` | 50 minutes | |
| `holdout_checks` | 3 minutes | `holdout` and `volatility` |
| `more_inputs` | 15 minutes | `python download_data.py others`, then `python more_inputs.py` (2 hours) |
| `new_markets` | 15 minutes | `python download_data.py new_markets`, then `python more_inputs.py new_markets` (1 hour) |
| `new_markets_volatility` | 40 minutes | `python download_data.py new_markets` |
| `loose_ends` | 1 minute | both runs of `more_inputs.py` |
| `etf_opens` | 1 minute | `python download_data.py etfs` |
| `ready_made` | 1 minute | step 19's forecasts (below) |
| `news` | 1 minute | `python news_data.py` (reads 45 GB from the web, keeps 4 MB) |
| `headlines` | 8 minutes | step 19's forecasts, and `python headlines_data.py 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026` (reads 70 GB from the web in about 75 minutes, keeps 0.1 GB) |
| `vix` | 20 seconds | step 19's forecasts |

**Step 19** needs its own environment, with newer packages than the main one (deleted after the step to save space):

```
python -m venv venv_chronos
venv_chronos\Scripts\python -m pip install --no-deps -r requirements_ready_made.lock.txt
venv_chronos\Scripts\python ready_made.py chronos
venv_chronos\Scripts\python ready_made.py timesfm    # about 35 minutes
jupyter notebook notebooks/ready_made.ipynb           # in the main environment
```

**The forward test, in late 2027** (after 26 Nov 2027; in PowerShell use `$env:DATA_DIR = "Dataset/forward"`):

```
export DATA_DIR=Dataset/forward
python download_data.py forward               # then add the two Investing.com files, to 11/26/2027, to Dataset/forward/
python forward_test.py score                  # checks every model's hash first
jupyter notebook forward_test.ipynb

venv_chronos\Scripts\python ready_made.py chronos   # in step 19's environment (see above)
venv_chronos\Scripts\python ready_made.py timesfm
python forward_checks.py                      # the small checks of steps 16, 17, 19 and 21
```

On 23 Dec 2026 all of this was tried on made-up prices, except the downloads and the two ready-made models themselves. It ran from start to end.

**No data?** `python make_fake_data.py` writes made-up prices to `fake_data/`. Set the `DATA_DIR` environment variable to `fake_data` and the code runs on them. The results mean nothing, but it shows that everything works.

## Licence

The code is under the MIT licence (see `LICENSE`). The data isn't included, and stays under its providers' terms.
