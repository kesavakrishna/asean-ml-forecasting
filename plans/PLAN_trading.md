# Plan for steps 16 and 17: two money questions

Written on 21 Dec 2026, before any result below was computed. **Added after looking:** every year used here has been looked at in earlier steps, so good results here need the 2027 data to confirm them.

## Step 16: does predicting volatility make a smoother ride?

**The rule.** Hold less of the index when HAR (step 7) expects a bigger day than usual, and never more than 100%:

share held on day t = the smaller of 1 and (usual range / HAR's predicted range for day t)

"Usual" is the average (log) range over the training years, fixed before each test year. HAR, its walk-forward folds and its settings are step 7's. The rest of the money earns nothing.

- **Data:** all 10 markets, test years 2017–2026, close-to-close index returns without dividends.
- **Cost:** 0.1% of the amount traded each time the share changes. 0.25% is shown too.
- **Timing:** the share for day t is set at day t−1's close. That needs day t−1's range a few minutes early, so a version that acts one day late is shown as a check.
- **Compared with:** always holding 100%; always holding the rule's own average share (holding less always feels calmer, so this is the fair comparison for losses); and the same rule with a plain 22-day average instead of HAR.
- **Main number:** the yearly Sharpe ratio (average return divided by how much it swings). Holding a fixed smaller share doesn't change it, so it can't be won just by holding less.
- **Pooled** means the average of the markets open that day. Ranges come from resampling whole weeks 2,000 times.

| Question | Expected |
|---|---|
| Pooled Sharpe, HAR rule minus always 100%, after 0.1% cost | 0 to +0.2, with a 95% range that includes 0 |
| Worst fall from a peak, against holding the same average share | Smaller in at least 7 of 10 markets |
| HAR rule against the 22-day average rule, pooled Sharpe | No clear difference (range includes 0) |

**It is a smoother ride** if the worst fall is smaller in at least 7 of 10 markets *and* the pooled Sharpe is not lower. **It makes money** only if the Sharpe difference's range is above 0.

**The check on new days:** the same code, unchanged, on 24 Oct 2026 – 26 Nov 2027, once, with the forward test.

## Step 17: is the US move tradeable with prices you can really trade?

**Why:** an index's opening number can be stale, because some of its stocks haven't traded yet. An exchange-traded fund (ETF) opens with a real trade.

- **ETFs traded in the local market** (Yahoo): Singapore `ES3.SI`, Thailand `TDEX.BK`, India `NIFTYBEES.NS`, Korea `069500.KS`, Taiwan `0050.TW`, Hong Kong `2800.HK`, Japan `1321.T`. **None usable for the Philippines, Malaysia or Indonesia:** not on Yahoo, or no trades on 28–43% of days. So step 5b's Philippines question stays open. The US-listed funds of these markets don't help, because they trade while the US does.
- **Seen before this plan:** only how many days each file has, its zero-volume days and how often the open repeats the last close. No returns.
- **Model:** step 5's logistic regression on the US move, walk-forward, test years 2017–2026. Trained and scored on the index, then on its ETF, on the same days.
- **Target:** open to close, buying after the US news is known. Days without ETF trades are left out. Days when the ETF closes exactly at its open are left out of accuracy but kept in the money test.

| Question | Expected |
|---|---|
| ETF open-to-close accuracy against the fair bar (McNemar, Holm over 7) | At most 1 of 7 significantly above it |
| Taiwan, whose index edge looked like a stale open in step 9 | The US move's correlation with open-to-close is at most half as big in the ETF |
| Average ETF return on days called up, before costs | Below 0.1% in every market |

**The US move can't be traded this way** if no ETF earns more than 0.1% per day in, before costs. ETF opens can also be off (wide spreads, few trades in the first minutes), so a positive result would still need intraday prices.

## Added after step 17's result: one clean check of the Korea and Japan bounce

Step 17's models bought the Korean and Japanese ETFs after bad US nights and earned 0.16% and 0.08% per day in. This was found after looking, so it gets one check on new days, 24 Oct 2026 – 26 Nov 2027, with the same code (test year 2027 added) and new Yahoo files.

- **Expected:** 0 to 0.1% per day in for both, not distinguishable from 0. There will only be about 40 to 60 such days per market, so only a big effect could show.
- **It holds** only if Korea's average is above 0.1% and its 95% range is above 0.
