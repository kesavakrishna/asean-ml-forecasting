# Step 21 plan: do real financial headlines help?

Written on 23 Dec 2026, before any headline was matched to any market. **Added after looking** at steps 5 to 20.

**The question:** step 20 couldn't settle whether news helps, because its data was too poor. These are real headlines ("Sensex, Nifty fall up to 2 pc in early trade"), and each has the second it was collected. Do the night's headlines say anything about the day, beyond the US move?

## Setup

- **Headlines:** INFINI-NEWS, a free collection of 1.37 billion articles, Jan 2017 to Apr 2026. Only titles about stocks, prices, interest rates or currencies are kept (word lists in `headlines_data.py`), and only if collected within a day of being published.
- **Languages:** English for India, Malaysia, the Philippines and Singapore. The local language for Indonesia, Thailand, Japan, Korea, Taiwan and Hong Kong.
- **Timing:** a headline can't be collected before it's published, so the collection time is safe to use.
  - **Day news:** from 15 minutes before the market opens to 14:00 UTC, when all 10 markets are closed.
  - **Night news:** from 14:00 UTC to 15 minutes before the next open, including weekends and holidays.
- **Reading them, without an AI model:** all of a day's headlines become one text. A straight-line model (ridge regression on word counts, TF-IDF) learns which words go with up days and which with down days, from the *day* news of earlier years. An AI model might remember what happened. This one can't.
- **Two numbers per night:** the mood (what those words say about the night's headlines) and the number of headlines (log), each minus its own average over the 60 trading days before.

## Stage 1: can the headlines be read? (2022 only)

For each market with at least 10 day headlines on a typical day: learn the words on eleven twelfths of 2022, then guess each day's move in the last twelfth from that day's own headlines. Repeat for each twelfth. Many of these headlines report the move itself, so this is no forecast. It only checks that the data and the method work.

- **A market passes** if its guesses and the real moves have a correlation of at least 0.25. GDELT's best was 0.12.
- **Go on** if at least 3 markets pass, with only those markets. Otherwise stop.
- **Check:** with the moves shuffled between days, no market should pass.

## Stage 2: do the night's headlines help?

- The words for each year are learned on all the years before it. The first mood is for 2019, and the test years are 2021 to Apr 2026.
- The three tests and the code are step 20's, with the two numbers and without them: the size of the move (on top of HAR + US), and the direction close to close and open to close (on top of the US move).
- **A planted leak:** the mood of the day's own news instead of the night's. This should help a lot.
- **Shuffled news:** the numbers of a random other night in the same year. This should not help.

## Expected

| Question | Expected |
|---|---|
| Stage 1 | India, Japan, Korea, Taiwan and Hong Kong pass. Indonesia and Thailand: unsure. Malaysia, the Philippines and Singapore have too few headlines |
| Planted leak, close to close | Helps a lot: average AUC up by at least 0.05 |
| Night news, close to close | A small gain: average AUC up by 0 to 0.01 |
| Night news, open to close (the one you could trade) | No gain: average AUC within 0.01, not significant |
| Night news, size | A small gain: average R² up by 0 to 0.01 |

The user expects news to work. Published tests on 14 markets found that news from outside trading hours moves the next *opening* price, which would show up close to close but not open to close.

**Main tests:** the daily loss averaged over the markets open that day, with news against without (`paired_loss_test`), Holm over the three. **News works** for a target if it is significantly better, and better in at least two thirds of the markets. If it works open to close, a money test with 0.1% cost follows.

**This is the last test of the news idea,** whatever comes out.

## Added after the result (23 Dec 2026): one check on 2027's days

The night's headlines helped with the size of the move only by saying which way the US and the market had just moved. **HAR + last moves** knows that from prices alone: the size and direction of the last US move, and the market's own last move. It has less squared error than plain HAR, and averaging it with step 19's TimesFM is better still. This was found after looking, so both get one check on new days, 24 Oct 2026 – 26 Nov 2027, against plain HAR, with the same code (`forward_checks.py`).

| | Seen so far (2017–2022, 2023–2026, only since Nov 2025) | Expected on the new days |
|---|---|---|
| HAR + last moves | 4.1%, 2.2% and 0.4% less error | 0 to 4% less. One year is short, so it may not be significant |
| TimesFM averaged with HAR + last moves | 5.1%, 3.4% and 3.9% less error | 2 to 5% less, and significant |

**Each holds** only if it is significantly better (p < 0.05, Holm over the two) and better in at least 7 of 10 markets.
