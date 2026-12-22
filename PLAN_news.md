# Step 20 plan: does counting the news help?

Written on 22 Dec 2026, before any news was matched to any market. **Added after looking** at steps 5 to 19.

**The question:** does news published before the market opens say anything about the day, beyond what past prices and the US move already say?

**Why count instead of asking an AI model:** a model may remember what happened on old days, so it can only be tested on recent ones, about 250. An index gives one answer a day, so that would only reliably show an edge of about 9 points. Counting has no memory, so ten years in ten markets can be used.

## Setup

- **News:** GDELT's free daily event files, Apr 2013 to 23 Oct 2026. Each row has a country, a link to the article and a tone score (below 0 = negative), made by a fixed word list. Only our 10 countries are kept, and each article counts once per country and day.
- **Money news:** articles whose link contains one of: stock, stocks, shares, market, markets, economy, economic, bank, inflation, rate, rates, trade, tariff, tariffs, currency, investors, gdp.
- **Timing:** a GDELT day ends at 23:45 UTC, before all 10 markets open (checked against its 15-minute files). Day t gets the files from the previous trading day up to t−1.
- **Six numbers per day,** for all news and for money news: how many articles (log), average tone, and the share that is very negative (below −5). Each is taken minus its own average over the 60 trading days before, because GDELT's coverage drifts.
- **Size of the move:** HAR + US (step 7) with and without the six numbers. Test years 2017–2026.
- **Direction:** logistic regression on the US move, with and without them. Close to close, and open to close.

## Checks on the method

- **A planted leak:** the same test with day t's own news. If news carries any information, this should help with size. If it doesn't, the data is too poor to test the idea.
- **Shuffled news:** the six numbers from a random other day in the same year. This should not help.

## Expected

| Question | Expected |
|---|---|
| Planted leak, size | Helps: average R² up by at least 0.005 |
| News, size | A small gain: average R² up by 0 to 0.01 |
| News, direction, close to close | No gain over the US move: AUC within 0.01 |
| News, direction, open to close | No gain: AUC within 0.01 |

The user expects news to work. Both views are written down here before the test.

**Main tests:** the daily loss averaged over the markets open that day, with news against without (`paired_loss_test`): squared error for size, log loss for the two direction targets. Holm over the three. **News works** for a target if it is significantly better and better in at least 7 of 10 markets.

**Next:** if news works for any target, an AI model reads the headlines on days after its training ends. If not, that is decided with the user.
