# Step 22 plan: does the VIX help with the size of the next move?

Written on 23 Dec 2026, before the VIX was used for this. **Added after looking** at steps 5 to 21.

**The question:** the VIX is the US market's own forecast of how much it will move, taken from option prices. Step 9 used its last *move* to guess direction. Its *level* was never used to predict the size of the next move, and it should have been: US volatility, much of it from the VIX, improved HAR in [all 17 foreign markets of a published test](https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:4:p:1317-1339), by 5 to 14%.

## Setup

- **The new input:** the log of the VIX's last close before day t. The US session dated t ends after Asia has closed, so day t can't use it.
- **Added to:** step 21's HAR + last moves. Also averaged half and half with step 19's TimesFM.
- **The rest is step 21's:** the log range as the target, all 10 markets, 2017 to 23 Oct 2026, and each year's weights learned on all the years before.

## Expected

| Question | Expected |
|---|---|
| With the VIX against without it, all years | 1 to 3% less squared error, significant, and better in at least 7 of 10 markets |
| The same, only since Nov 2025 | Better, but not significant. It's only about 255 days |
| Averaged with TimesFM, all years | Better with the VIX than without it |

The gain should be smaller than the published one. That test measured each day's size from prices every few minutes. We only have the day's high and low.

**Main test:** the daily squared error averaged over the markets open that day, with the VIX against without it (`paired_loss_test`), all years. **The VIX helps** if p < 0.05 and it's better in at least 7 of 10 markets.

**If it helps,** it gets the same single check on 2027's days as step 21's models: against plain HAR, alone and averaged with TimesFM, p < 0.05 after Holm over the two, and better in at least 7 of 10 markets.

**This is the last idea for these ten years.** Whatever comes out, the project then waits for the 2027 test.
