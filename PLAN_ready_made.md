# Step 19 plan: ready-made forecasting models against HAR

Written on 22 Dec 2026, before either model saw any of our data. **Added after looking:** the target and HAR's scores are known from steps 7, 8 and 9.

**The question:** Chronos-2 (Amazon, 120M) and TimesFM 2.5 (Google, 200M) were trained on many kinds of time series. Do they predict tomorrow's range better than HAR's three averages, without training on our data?

## Setup

- **Target:** step 7's, the log of log(High / Low), one day ahead, in all 10 markets, 2017 to 23 Oct 2026.
- **What they see:** the last 512 daily ranges, up to day t−1. Nothing else. Their median forecast is used as it comes.
- **Rivals:** HAR, with step 7's code and yearly retraining.
- **Averages:** each model's forecast averaged half and half with HAR's. Published tests found this more useful than the models alone.
- **The clean days:** both models came out by 30 Oct 2025, so **1 Nov 2025 to 23 Oct 2026** (about 235 days per market) can't be in their training data. Earlier days might be. HAR never sees its test days either way.
- **Exact versions** are fixed in `ready_made.py`.

## Measured

R² and QLIKE as in step 7, per market. **Main test:** the daily squared error averaged over the markets open that day, compared with HAR's (`paired_loss_test`), on the clean days and on all days. Holm over the 4 comparisons in each period.

## Expected

| Question | Expected |
|---|---|
| Alone against HAR, clean days | A tie: neither significantly better |
| Averaged with HAR, all days | Better than HAR for both, but by less than 0.01 in average R² |
| Averaged with HAR, clean days | Better on average, but not significant |
| Is their edge bigger on days they might have seen? | No clear sign: R² minus HAR's within 0.02 between the two periods |

**A ready-made model beats HAR** if it is significantly better on the clean days, alone or averaged. **It's useful** if that also holds in at least 7 of 10 markets.

**The check on new days:** the same code and versions, once, on 24 Oct 2026 – 26 Nov 2027, with the forward test.

**A limit:** Google's files for this version of TimesFM were uploaded again in April 2026 ("updated config and weights"). That looks like a file conversion fix, not new training, but we can't check. Chronos-2's weights haven't changed since 30 Oct 2025, so its clean days are the safer ones.
