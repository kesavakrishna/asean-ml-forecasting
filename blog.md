# One missing line took my stock model from 52% to 90%

I tested whether machine learning can predict if a stock index will go up or down tomorrow. The honest answer was about 52%, which is a coin flip. Then I removed one line of code, and the same models scored 90%.

This post is about that gap: what is really predictable in these markets, what isn't, and how to tell the difference.

![One missing lag turns a coin flip into 90%](figures/mistakes.png)

## The claim I set out to test

A 2006 paper by Kumar and Thenmozhi reported 56–68% accuracy on India's Nifty index. It used 12 technical indicators, which are numbers like momentum and RSI computed from past prices.

I re-tested that setup on six markets: Indonesia, Malaysia, the Philippines, Singapore, Thailand and India, with data from 2012 to 2026.

## Four rules I set before modelling

1. **Test like real life.** For each test year, the model trains only on earlier years, and its settings are picked on the year before. It never sees the year it's tested on.
2. **Beat a fair bar.** Markets go up a little more often than down, so "always say up" already scores about 52%. A model has to beat that, not 50%.
3. **Test the code for leaks.** A leak is when information from the future slips into the inputs. My test changes the future prices and checks that nothing computed for the past moves. It also plants leaks on purpose, to prove it can catch them.
4. **Lock away the last three and a half years.** I didn't look at 2023–2026 until every decision was made.

## What I found

**Past prices don't predict direction.** Seven models on the 12 indicators scored about 52%, level with the fair bar. A neural network that reads the last 20 days in order (a GRU) did no better.

**The US market does, but too late to trade.** Add yesterday's move in the S&P 500 and accuracy rises to 58–61%. The catch is timing. The US closes after Asia does, so the news arrives overnight, and the Asian market *opens* at a price that already includes it. If you buy at the open and sell at the close, the edge is almost gone. The one market where it survived, the Philippines, earned about 0.1% per trade, which is less than it costs to trade.

**Volatility is predictable, with three numbers.** I switched from "which way?" to "how big will tomorrow's move be?" That one works. The best model was also the simplest: a straight line on the average size of the moves over the last 1, 5 and 22 days. It's called HAR. It beat a random forest and the classic GARCH model, and the neural network couldn't beat it either.

## Then I made two mistakes on purpose

My 52% looked bad next to the paper's 56–68%, so I wanted to know what it takes to get a high score.

**Mistake 1: tune on the test year.** Every model has settings. If you pick the ones that score best on the test year itself, accuracy rises by about 2 points. That's small, but it made 8 of 30 results look like a real, statistically significant edge. The honest version had none. This is the mistake the original paper made.

**Mistake 2: forget the one-day lag.** To predict whether today closes up, the indicators must stop at yesterday. Drop the lag and they include today's close, which is the answer itself. Momentum, for example, becomes today's close minus the close four days ago. Accuracy jumps to between 84% and 93% in every market, depending on the model.

The big mistake is the safe one. Nobody believes 90%, and my leak test catches it at once. The small one is dangerous: 54% looks like a modest, believable edge, and no test of the inputs can catch it. Only keeping the tuning year separate from the test year does.

## The final test

Before opening the locked-away data, I wrote down what I expected from each test and committed it to the repository. Each test ran once.

![Accuracy minus the fair bar on the holdout](figures/holdout_direction.png)

Most of it held:

- **Past prices:** still no edge. Every model's range includes zero.
- **The US move:** still real, at 4.3 points above the fair bar across the six markets, and still not tradeable.
- **The Philippines:** the tradeable version was still more accurate than the fair bar (53.4% against 49.0%), and yet its trades lost money even before costs. Being right more often isn't the same as making money, because a few big losses can outweigh many small wins.

Some of it didn't:

- **Volatility was harder to predict than I'd thought.** HAR still worked, but its score fell in five of the six markets.
- **The neural network caught up.** It had been clearly worse than HAR on the earlier data. On the new data they were about tied.
- **One idea failed.** Adding the size of the US move to HAR had helped a little before. On new data it added nothing.

![HAR's R² by market, development against holdout](figures/holdout_volatility.png)

Afterwards I made one more check. The final test contained 123 significance tests, and with that many, some pass by luck. After adjusting for that, 20 of the 36 "significant" results remained. None of the conclusions above changed, but several got less certain.

## A neural network that didn't need training

HAR and the neural network scored about the same, so I looked inside the network to see whether it had learned HAR's three averages.

At first it seemed so: I could read all three averages out of its memory quite accurately. But I could do the same with a network that had never been trained. The averages come with the network's structure for free.

An untrained network with only its last layer fitted scored higher than the fully trained one in five of six markets. Without that comparison, I would have reported a discovery that wasn't there.

## After the final test: more inputs, and markets I'd never looked at

The final test said the paper's 12 indicators had no edge. The obvious reply is "you didn't give the models enough". So I tried three bigger sets of inputs, writing down what I expected first:

- **20 more standard indicators** (MACD, Bollinger bands, ADX and others): no change.
- **777 automatic features** from a library called tsfresh: slightly worse. Its own filter found nothing worth keeping in 65 of 66 tries.
- **Other markets' moves the night before** (the S&P 500, the VIX "fear index", the currency and oil): 6 to 8 points better, close to close. Almost all of that is the US move again, and once more it's mostly gone by the open.

By then the final test was used up, and I'd chosen what to try after seeing it, so these weren't clean checks. For a clean one, I downloaded four markets I had never touched, Korea, Taiwan, Hong Kong and Japan, and ran everything once, unchanged. The pattern held. More indicators did nothing, and other markets helped even more, by 9 to 13 points. The size of that gain follows one number: how closely a market moves with the previous US session. Japan follows it most and gained most.

Volatility passed the same check. On the four new markets, HAR again beat GARCH, the forest and same as yesterday, and tied with the neural network. All five of my written-down expectations held.

One more test is still to come, and it can't be rushed. I froze all 420 models on the data up to 23 October 2026 and put a fingerprint (a hash) of each in the repository. In late 2027 they'll be scored on a year of days that didn't exist when they were trained, so no choice I made can have seen them.

## Two last checks: money, and prices you can trade

**Does knowing the size of tomorrow's move make money? No.** I held less of the index before days HAR expected to be big, in all ten markets. It was calmer, but it gave up more return than risk. The Sharpe ratio (return for each unit of risk) was 0.39 after costs, against 0.60 for simply holding the index.

**Is the US move useful at prices you can really trade? Mostly no.** An index's opening number is partly built from old prices, so I repeated the test on local ETFs, which are funds you can buy at the open. Taiwan had looked 7 points better than the fair bar after the open. On its ETF, that was gone. Korea's ETF did show a small bounce after bad US nights, about 0.16% per trade before costs. I wasn't looking for it, and it's the best of seven markets, so it gets one check on 2027's days before I believe it.

## Newer ideas: ready-made forecasters, and the news

**Can a ready-made model beat three numbers? By a little.** Amazon and Google have released models trained on huge numbers of time series, which forecast new ones without any training. I gave Chronos-2 and TimesFM the past daily ranges and nothing else. Alone, neither clearly beat HAR. Averaging TimesFM with HAR cut the error by 1.4% over ten years, and by 2.0% on the year after its release (p = 0.003). It's a small gain, and it's only about the size of moves, which didn't make money above.

**Does counting the news help? Not this news.** I counted each country's news stories and their tone every day, from a free database called GDELT. It added nothing. But I had also planted a cheat, giving the model the *same day's* news, and that added nothing either. So the test says more about the data than about news: GDELT is mostly politics and crime. A fair test needs financial headlines with exact times.

**Do real headlines help? Not the way I'd hoped.** I found a free collection of news and took 2 million financial headlines from it, each with the second it was collected. A simple program learned which words go with up days and which with down days, such as "zooms" and "tanks". It reads a day's headlines very well: for India in 2022, its guesses and the real moves had a correlation of 0.90. But the *night's* headlines said nothing about which way the next day would go. They did seem to say how *big* the next move would be, in all six markets I could test. So I asked why. They were only saying "markets fell last night", and big moves follow falls. Prices already say that.

**What the news did show me was a hole in my own model.** HAR knew how big a market's last moves were, but not which way they went, or what the US had just done. Telling it cut the error by 4.1% in 2017–2022 and by 2.2% in 2023–2026. Averaged with TimesFM, it's the best model I have for the size of moves, and it beats HAR in all ten markets. In the latest year the new inputs saved almost nothing on their own, and I found all this after looking. So it waits for 2027's days too.

**One last idea didn't work.** The VIX is the US market's own forecast of how much it will move, and published tests say it helps with other countries too. In 2020, when every market panicked at once, it did. But in 2026 Korea had a storm of its own. Its days were three times their usual size while the VIX sat at its normal level, so the VIX told my model to stay calm. Over ten years it added nothing.

## A side experiment: asking a language model

I also asked language models the same question. Gemma 3 4B, a small one that runs on my laptop, saw the last 20 days of prices with the names and dates hidden. It had to cite its evidence, name a rule from a short menu (such as "reverse the 1-day move"), and answer up or down.

It had no skill on real markets, and no sign of memory either: it did no better on days before its training data ends than after. But something else was odd: it named a rule and then often didn't follow it. On made-up markets where I had planted a rule that works, it named that rule every time and answered against it about two times in three.

So I looked inside. Its rule's answer was there, readable from the middle of the network, even when it answered against it. What it followed was the word: "follow" pushed it towards "up" whatever the last move was, and "reverse" towards "down".

I tried three ways to close the gap. Each was tuned on 2017–2018 and scored on 2019. Unchanged, it agreed with its own rule 32% of the time:

- **Steering** (adding a direction to its activations while it answers): 59%, partly by making it say "up" more.
- **A small fine-tune** on 600 examples: 99.8%.
- **A direct weight edit**, calculated rather than trained, that changes 0.066% of the model's weights, all in one layer: 96.3%. The same numbers shuffled to random places left it at 33%.

None of them added market skill: on real data it stayed at 49–51%. Teaching a model to follow its rule turned out to be easy. It doesn't make the rule any good.

**Does the weight edit break anything else?** Hardly. Those scores only checked the answer, so I let each version write its whole reply on the 2019 questions. The edited model followed its rule 97% of the time, against 44% unchanged. It named the same rule as before 96% of the time and cited the same numbers 89% of the time. The unchanged model, simply asked twice, cited the same numbers 91% of the time. The fine-tune followed its rule just as well, but it cited different numbers almost every time, and about one in seven of them was wrong, against one in 45.

**Does a bigger model need any of this?** Nemotron 3.5 Super, with 120 billion parameters, got the same questions. It followed the rule it named 91–97% of the time with no help. And following the rule paid when the rule was good: told which rule works, it beat its twin, which wasn't told, by 3 points on the first made-up markets (p = 0.055, a near miss) and by 6 points on six fresh ones (p = 0.0003). On real markets it had no skill either.

**Is it size?** Mostly, as far as I can tell. I gave 432 of the same questions to three sizes of each family. Gemma followed its rule 53% of the time at 1 billion parameters, 51% at 4 and 86% at 12. Nemotron went from 58% at 30 billion to 96% at 120 and 100% at 550. I had expected all three Nemotrons to follow it, so that was a surprise. Total size isn't the whole story, because Gemma's 12 billion beat Nemotron's 30. That Nemotron uses only about 3 billion of its parameters at a time, which may be why.

**Is it only about markets?** No. I made up four tasks with no markets in them, such as "disbelieve Tom's last report". Told exactly which rule to use, Gemma followed it 48% of the time at 1 billion parameters, 70% at 4 and 95% at 12. The two biggest Nemotrons never slipped.

**Does the weight edit work there?** The one made for markets doesn't: on two of the tasks it just says "up". The recipe does. The same calculation, on 400 practice questions from each new task, took Gemma 4B from 70% to 90%, and the same numbers shuffled did nothing. But each edit is narrow. I had only practised with the rule given, and when Gemma chose the rule itself, one of the four edits made it worse.

**Can a tool do it for Gemma?** Partly. I gave it a tool that applies its rule and tells it the answer. It then gave the tool's answer 82–85% of the time. When the tool contradicted the last move, it still went with the move about 3 times in 10.

## What I learned

**About markets**

- **A market's own past didn't predict its direction.** Twenty more indicators and 777 automatic features changed nothing. More inputs made from the same prices gave the models more noise to fit, not more signal.
- **Outside information did, but it was already in the price.** The US move added 6 to 13 points, more in the markets that follow the US more closely. By the open it was mostly gone. "Predictable" and "tradeable" turned out to be different questions.
- **The size of a move was predictable when its direction wasn't.** Choosing a question that has an answer mattered more than choosing the model.

**About measuring**

- **Compare with a dumb baseline.** A model at 54% means nothing until you know that "always up" scores 52%. And "always up" is just owning the index, so matching it isn't beating the market; it *is* the market.
- **Being right more often isn't the same as making money.** The Philippines model was right more often than the fair bar and still lost money before costs.
- **Fear the small mistakes, not the big ones.** Nobody believes 90%. A believable 54% from tuning on the test year is the one that gets published.
- **Check the data, not only the model.** Stale opening prices made fake edges in three markets, and one currency series on Yahoo was broken for six years.
- **Compare with something that learned nothing.** An untrained network "knew" HAR's averages too.
- **When something works, ask why.** The headlines passed my test for the size of moves. One more check showed that they only repeated what prices already said.
- **Check what a model does, not what it says.** Gemma named the right rule in every late answer, and then often answered against it.

**About honesty**

- **Write your predictions down before you look.** Two of my seven were wrong. I only know that because they were written down.
- **Test data works once.** After the final test, every new idea was chosen after looking. New markets and new days were the only clean checks left, which is why one result is still a year away.
- **Test the code, not only the model.** A leak test that fails on a planted leak is worth more than another model.
- **A boring result you can trust beats an exciting one you can't.**

## For ML people

- **Honest feature selection keeps almost nothing.** tsfresh made 777 features, and its false-discovery control kept none in 109 of 110 training cutoffs. Run the selection on all the rows instead of the training rows, and they'd have looked useful. That's a leak.
- **Timing leaks hide in joins.** Joining another market's move by date silently uses the future when that market closes after yours. Join on "strictly earlier", and plant that exact mistake in your leak test to check that the test catches it.
- **When the signal is weak, simple models win or tie.** A three-input linear model matched or beat a forest, GARCH and a GRU on volatility. Logistic regression did as well as anything on direction.
- **Probes need a control.** An untrained GRU "contained" the same averages as a trained one, and with only its last layer fitted it scored higher in five of six markets. Random networks already compute useful features.
- **The base rate drifts.** How often days go up changes from year to year, so a model that leans the other way can beat the fair bar by luck. A "last year's direction" baseline showed that was most of two apparent edges.
- **Many tests make false wins.** Adjusting for 123 tests left 20 of 36 "significant" results. Comparing models on the same days with paired tests is far more sensitive than comparing two accuracies.
- **Accuracy, AUC and money disagree.** AUC showed the US move's gain more clearly than accuracy, and money showed that a more accurate model can still lose.
- **Run more than one seed.** The GRU's score moved noticeably between seeds.
- **Freezing is a tool.** A committed plan, plus a hash of each saved model, makes "I changed nothing after looking" something others can check.

## What I'd do better

**Data**

- **Use prices you can trade from the start.** An index's opening number is partly stale, which made fake edges in three markets. ETFs settled Taiwan, but three of my markets have no usable one, and India's had bad opening prices.
- **Score in money, with costs, from the start.** Accuracy was the main score for too long, and a good volatility forecast turned out not to pay.
- **Check every series against a second source.** One of the currency series on Yahoo was broken for six years, and a pegged currency broke my bad-print rule.
- **Keep more than one sealed test set.** One holdout, once opened, left only new markets and new days for clean checks. Sealing a few markets and a final stretch of time at the start would have left more.

**Models and evaluation**

- **Plan the adjustment for many tests from the start.** I added it after the final test, and it took away 16 of 36 results.
- **Add a "recent direction" baseline next to the fair bar,** so drifting base rates can't pass for skill.

**The language models**

- **Ask the bigger model about days after its training data ends.** I did that with Gemma, but not with Nemotron. If Nemotron had scored well on real markets, I couldn't have told skill from memory.
- **Ask more questions from the start.** In the test where the model got a scorecard every month, the differences were within 1.3 points, too small to tell apart. Nemotron's near miss needed a second set of markets to settle it.
- **Compare sizes inside one family from the start.** I first compared a small Gemma with a big Nemotron, which couldn't tell size from training.
- **Practise on every kind of question you'll ask.** My new weight edits only saw questions with the rule given, and one of them backfired on the rest.
- **Measure how much replies vary by themselves.** The same model, asked the same question twice, doesn't always cite the same numbers. I only checked this late.

The code, the tests and every table are at [github.com/kesavakrishna/asean-ml-forecasting](https://github.com/kesavakrishna/asean-ml-forecasting).
