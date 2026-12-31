# Methods

[Español](methods.es.md)

1. [The setting](#1-the-setting)
2. [Fair-value model](#2-fair-value-model)
3. [Quoting model](#3-quoting-model)
4. [Simulation](#4-simulation)
5. [The live maker](#5-the-live-maker)
6. [Training data](#6-training-data)
7. [Limitations](#7-limitations)
8. [References](#8-references)

## 1. The setting

> [!NOTE]
> **In one line:** forecast the next published value, treat inventory limits as the risk system, and follow a
> new valuation fast but never through a circuit breaker.

The contract is a perpetual future whose reference price is a footballer's published market value. A funding
payment pulls the traded price toward that reference, and the reference itself changes in jumps: a large
revaluation of many players a few times a year, smaller individual updates in between. Prices are quoted in
thousands of euros, so a player valued at €80m trades around 80,000.

Three things follow, and they shape everything below.

- **The information that matters is the next valuation.** Order-flow signals that work on liquid order books
  (micro-price, order-flow imbalance) assume many independent participants (Stoikov 2018; Cont, Kukanov and
  Stoikov 2014). When a maker's own quotes are most of the book, the book mostly reflects the maker. What
  carries information is a forecast of the next published value.
- **Inventory cannot be hedged.** There is no cash market to lay off risk, so the classic inventory controls
  (Ho and Stoll 1981; Avellaneda and Stoikov 2008; Guéant, Lehalle and Fernandez-Tapia 2013) are the main risk
  tool, not an optimization detail.
- **Adverse selection is concentrated in time.** In ordinary periods almost nobody knows more than the maker.
  Around a revaluation, anyone who sees the new value first is an informed trader in the sense of Glosten and
  Milgrom (1985), and stale quotes get picked off. The center must follow a new reference quickly but without
  jumping through circuit breakers.

## 2. Fair-value model

> [!NOTE]
> **Result:** 11% less error than "no change" overall and 16% since 2024, with the direction right 75-80% of the
> time. Weakest above €50m and more than four months after a valuation.

### Target and samples

The model predicts y = ln(next published value / current published value) on any day between two valuations.

Samples come from every interval between two consecutive valuations of a player with a starting value of at
least €10m, an interval length of 20 to 430 days and an age of 15 to 42. Inside an interval, "today" is day 7, 21,
35, ... after the first valuation. The inputs use only what was known on that day; the target is the change at the
end of the interval. Each sampled day weighs 1 / (number of days sampled in its interval), so every interval
weighs 1 and long intervals do not dominate.

### Inputs

All inputs are computed by one function (`fvmm.features.features`), used both for training and for live
prediction.

| Group | Inputs |
|---|---|
| value history | ln(value); the log change of the last three updates; days between the last two; number of updates in the last three years; distance below the three-year peak; calendar month of the last update |
| timing | days since the last update; calendar month today |
| player | age; position (goalkeeper, defender, midfielder, forward) |
| attention | daily English Wikipedia pageviews of the player's article: the usual level in the year before the last update, attention relative to value, and since the last update: the ratio to the usual level, the last 30 and 7 days, the trend, the largest 7-day spike, how many days were spikes, how long ago the spike was |

Things a live system cannot know are left out on purpose: the date of the next update, whether the player will
change club at that update, and club-level aggregates that are not available in real time.

Pageviews follow Moat et al. (2013), who found that attention to financial Wikipedia articles moved before stock
prices. Here attention stands in for news: a run of good matches, an injury, transfer rumours.

### Model

Gradient-boosted regression trees (XGBoost; Chen and Guestrin 2016): 350 trees, depth 4, learning rate 0.04,
row subsampling 0.8, column subsampling 0.5, minimum child weight 30, L2 penalty 5. Two models are trained: one
with pageview features and one without (for players with no article or not enough pageview history). At run time
the trees are evaluated by a 60-line pure-Python walker (`fvmm.trees`), which matches xgboost to within 3e-7.

### Evaluation

Walk-forward by calendar year: to test a year, train only on intervals that ended before 1 January of that year.
Scores, weighted as above:

- **less error**: 1 − Σ|y − ŷ| / Σ|y|, the reduction in absolute error against predicting "no change";
- **R²** against the same baseline;
- **direction**: the share of intervals with a change whose sign was predicted correctly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/accuracy-en-dark.svg">
  <img alt="Less absolute error than no change, value history only against value history plus Wikipedia attention, for players at least €10m and €50m, test years 2019-2026 and 2024-2026; the numbers are in the table below" src="figures/accuracy-en-light.svg">
</picture>

The same results with R² and direction (test years 2019 to 2026):

| Players | Test years | Model | Less error | R² | Direction |
|---|---|---|---|---|---|
| ≥ €10m | 2019-2026 | value only | 7.8% | 0.20 | 73.1% |
| ≥ €10m | 2019-2026 | with pageviews | 11.3% | 0.25 | 75.3% |
| ≥ €10m | 2024-2026 | value only | 12.5% | 0.28 | 77.4% |
| ≥ €10m | 2024-2026 | with pageviews | 16.3% | 0.33 | 79.8% |
| ≥ €50m | 2019-2026 | value only | −0.2% | 0.10 | 69.8% |
| ≥ €50m | 2019-2026 | with pageviews | 4.3% | 0.16 | 73.3% |
| ≥ €50m | 2024-2026 | value only | 4.2% | 0.17 | 74.1% |
| ≥ €50m | 2024-2026 | with pageviews | 10.4% | 0.25 | 78.1% |

The Pearson correlation between prediction and realized change, one point per interval, is 0.50 for players
≥ €10m (0.58 since 2024) and 0.44 for players ≥ €50m (0.52 since 2024). It is lowest in 2020 (0.29 and 0.15), when
valuations were cut across the board, and it is positive in 99% of the monthly cross-sections.

What the numbers say:

- **It works better for mid-priced players.** The most valuable players are revalued more slowly and less
  predictably. Since 2024 the model is useful above €50m too, but the gain is smaller.
- **It decays with time since the last valuation.** The gain in error is 10-14% up to four months after an
  update and close to zero after that (1.6% at 120-240 days), because the most informative inputs describe the
  last update. Long gaps are also when a large revaluation is near.
- **The most important inputs** (share of total split gain, model with pageviews) are the last change (35%),
  age (16%), distance below the recent peak (12%) and pageviews over the last 30 days (8%). The last change has
  momentum: valuations that rose tend to keep rising at the next update.
- **Shrinking helps for expensive players.** Using reference × e^(k ŷ) instead of the full prediction, the best k
  is about 0.9 for all players and about 0.7 above €50m. The trust parameter of a style plays this role (§3).
- **Size.** Since 2024, half of the predictions are between −10% and +4%, 90% between −18% and +17%.
- **Seasonality.** In winter the model leans negative more than the outcome: on average about 2 points more
  negative than realized, at most 4.3 points (2021-2026). A maker should not trust the sign of small predictions.

In separate tests, adding match data (minutes played, starts) on top of these inputs reduced error considerably
further. It is not included because the match data we tested with may not be used commercially. Injury
information added little once playing time was known.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/decay-en-dark.svg">
  <img alt="Less error than no change by days since the last valuation: 10.1% under 30 days, 14.2% at 30-60, 12.7% at 60-120, 1.6% at 120-240" src="figures/decay-en-light.svg">
</picture>

### From prediction to quotes

`fvmm.predict` writes one prediction per symbol every hour. The maker reads it through `fvmm.feed.FairFeed`, which:

- caps the prediction at ±8%;
- uses it only if it was made for the valuation currently in force (otherwise a new valuation was just
  published and the next hourly prediction will catch up);
- ramps it in linearly over the first 7 days after a valuation, because the model was only trained on days 7 and
  later, and right after a revaluation the price should sit on the new value;
- fades it linearly to 0 over 12 hours once it is more than 36 hours old.

## 3. Quoting model

> [!NOTE]
> **In one line:** the center walks toward the belief under three hard limits, inventory shifts every quote, and
> each step takes one post-only action.

### Belief and price center

A style has a belief about where the price should be:

    belief = ln(reference) + trust · m + o + momentum · r30 + glide

where m is the (capped, ramped) prediction, o a private opinion (an Ornstein-Uhlenbeck process with zero mean;
switched off in the live maker), r30 the log change of the mark over the last 30 minutes capped at ±3%, and glide
a term that lets the price ease from where it starts to the belief (a gap that decays with a half-life, 12 hours
by default).

The price center moves toward the belief by a fraction 1 − e^(−ln2·dt/react) per step, react being the style's
reaction half-life. Three hard limits apply to every step:

- **speed**: within any window equal to the venue's circuit-breaker look-back window (600 s on our venue), the
  center moves at most half of the smaller of the venue's price-limit band and circuit-breaker threshold (10% for
  a 20% band and 30% threshold). The window total is limited, not each step, so random noise is not clipped
  while drift is;
- **band**: inside ±band of the reference it stays inside; when the reference jumps and leaves it outside, it can
  only move inward;
- **lead**: it never runs more than 3% ahead of the mark. If someone's large resting order holds the mark back,
  the center waits for it to be taken instead of running away.

After a major revaluation the reaction half-life drops to at most 10 minutes until the center is within 0.3% of
the new belief. The speed cap still applies: in the simulator a +20% revaluation is 10 points done after 10
minutes, 15 after 20, and within 0.3% after about 50 (right panel of the figure in §4).

### Inventory

With position notional q (positive when long), a soft limit S and a hard limit H (multiples of the depth unit D):

    quote center = center · exp(−skew · clamp(q / S, −H/S, H/S))

so every soft limit of inventory moves all quotes by `skew` basis points against the position, up to the hard
limit. Beyond 70% of H, the side that would add to the position is quoted `wide_bps` further out; at H it is
pulled.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/skew-en-dark.svg">
  <img alt="Quote-center shift against inventory for the Model style: a straight line from +150 bps at -2.5 D to -150 bps at +2.5 D, flat beyond; dashed lines mark 70% of the hard limit, where the adding side is quoted wider, and the hard limit, where it is pulled" src="figures/skew-en-light.svg">
</picture>

This is the reservation price of Avellaneda and Stoikov (2008), r = s − q γ σ² (T − t), with the time-to-horizon
term replaced by a constant, as in the infinite-horizon approximation of Guéant, Lehalle and Fernandez-Tapia (2013)
and Guéant (2017). The constant is set by the inventory range we are willing to hold rather than by an estimate of
risk aversion: the theoretical skew can be far too strong in practice. An open GLFT backtest on real market data
found it too strong and multiplied it by 0.05 (hftbacktest documentation). The half spread is a fixed parameter per
style. In the decomposition of Glosten and Harris (1988) it has to pay for order processing, inventory and adverse
selection; here the last one matters mostly around revaluations.

### Ladder and order replacement

Each side has a few levels (half spread plus a level gap per level). The number of levels and the total depth of
each side (1.2 to 3 times D) are re-drawn at random every 3 to 15 minutes, the first level holds 35-60% of it, and
each new order is pushed outward by a random fraction of the level gap. A fixed, regular ladder is trivial to
read; a varying one is not, and it still keeps D on both sides.

Each decision (`fvmm.quoting.decide`) returns a single action, in this order of priority:

1. cancel orders on the wrong side of the quote center (refilling the innermost empty level in the same step);
2. cancel surplus orders, including levels that no longer exist in the current shape;
3. cancel orders far outside the ladder (the side left behind after the reference jumped);
4. resize an order much larger than its level;
5. refill the thinnest side's missing levels (more eagerly when a side holds less than 1.1 D);
6. replace the order furthest from its target, or the oldest one.

New orders are placed before the orders they replace are canceled, so depth never dips. Every price passes a
post-only check: an order that would touch our own opposite order is not sent (those orders are canceled first),
and one that would touch anyone else's order is moved behind the best level.

### Styles

`fvmm.quoting.STYLES` defines six styles. The live maker runs one of them, with the opinion term set to zero; all
six together are what the multi-style simulator puts in one book.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/styles-en-dark.svg">
  <img alt="Six styles by reaction half-life and trust: Fast 10 min and 0.9, Trend 15 min and 0.5, Mood 20 min and 0.75, Model 60 min and 0.75, Contrarian 120 min and 0.6, Anchor 240 min and 0.3" src="figures/styles-en-light.svg">
</picture>

| Style | trust | opinion (bps / half-life min) | reaction (min) | momentum | half spread (bps) | levels | share of D | limits S / H (×D) | skew (bps) |
|---|---|---|---|---|---|---|---|---|---|
| Anchor | 0.3 | 20 / 360 | 240 | – | 35 | 3-5 | 1.2 | 1.5 / 3.0 | 80 |
| Model | 0.75 | 30 / 180 | 60 | – | 20 | 3-5 | 1.0 | 1.0 / 2.5 | 60 |
| Fast | 0.9 | 40 / 60 | 10 | – | 10 | 2-4 | 0.8 | 0.6 / 1.5 | 50 |
| Trend | 0.5 | 30 / 60 | 15 | +0.8 | 15 | 2-4 | 0.6 | 0.5 / 1.2 | 60 |
| Contrarian | 0.6 | 20 / 240 | 120 | −0.5 | 30 | 3-5 | 1.0 | 1.5 / 3.0 | 80 |
| Mood | 0.75 | 150 / 90 | 20 | +0.3 | 15 | 2-4 | 0.6 | 0.5 / 1.2 | 60 |

Market-making desks that differ in information, horizon and risk appetite is a standard way to model a market
(heterogeneous-agent models in the tradition of Kyle 1985 and Glosten and Milgrom 1985; the closed-form treatment
of several makers in Cartea, Jaimungal and Penalva 2015). Here the styles also answer a practical question: how do
the inventory rules behave when other makers disagree with us?

## 4. Simulation

> [!NOTE]
> **Result:** every constraint holds in every run. These runs test mechanics, not profit.

### Stress test (`fvmm.sim.stress`)

One price center quotes into a fake book with aggressive outside takers (two per minute, up to 1.2 D at a time)
and outside makers who rest small orders inside our spread. The mark follows the impact-band rule many venues use:
the previous mark clamped into [impact bid, impact ask] for depth D, moving at most 2% per one-second sample.
The run fails if any of these is broken:

- none of our orders would trade on arrival;
- the center stays inside the band and, within any 600 s, moves at most the speed cap;
- the mark moves less than the circuit threshold (30%) within any 600 s;
- both sides hold at least D of our depth at least 90% of the time.

The center can be the fair-value center or a random walk with drift, volatility clustering and fat tails
(`fvmm.sim.walk`), which has no information content and exists to push the quoting machinery hard.

Results (24 simulated hours, D = 100,000, four seeds each, `--seeds 4`):

| Center | Constraints | Largest speed / cap | Largest 600 s mark move | Both sides ≥ D | Hourly straightness | Median daily range |
|---|---|---|---|---|---|---|
| random walk | all hold | 0.41 | 3.9% | 92-93% | 0.13 | 20% |
| fair value, forecast −7% | all hold | 0.11 | 2.1% | 93% | 0.12 | 7% |

Hourly straightness is |net hourly move| / Σ|1-minute moves| of a synthetic tape sampled around the quote center
(1 is a straight line); both centers look like a random walk at the minute scale; the fair-value center moves toward the
forecast (lowest point −6% to −7% depending on the seed) at about a tenth of the speed cap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/paths-en-dark.svg">
  <img alt="Simulated price paths. Left: with a -7% forecast the price center eases to about -5% in three hours. Right: after a +20% revaluation the center climbs 10 points in 10 minutes and reaches the new reference within about an hour; the mark follows" src="figures/paths-en-light.svg">
</picture>

### Multi-style market (`fvmm.sim.multi`)

The six styles quote into one matching book. Outside takers arrive at random (0.5 per minute by default). A
market-wide swing (two Ornstein-Uhlenbeck processes, 2% with a 4-hour half-life and 0.8% with a 10-minute
half-life) stands in for the order flow that moves a real market: all desks see it, but each follows the slow part
at its own speed, so beliefs drift apart, quotes cross, and desks take each other's orders when the difference
exceeds their take edge. An optional netting cross (the most-long desk sells the minimum lot to the most-short one
inside the spread every 20-30 s) is a modelling device to study inventory netting inside one simulated market. It
has no counterpart in the live maker.

Results (`python -m fvmm.sim.multi --hours 30 --seeds 4`: six styles, forecast −7%, 0.5 outside takers per
minute, D = 100,000):

- the book holds D on both sides essentially all the time;
- desks take each other's orders about 80 times an hour, on top of about 140 netting crosses and 60 outside
  trades;
- the mark settles near the share-weighted belief (−4.6% against a belief of −4.2%), with a median daily range of
  9%, a 1-minute standard deviation of 32 bps and a largest 10-minute move of 2.7%;
- inventories stay near their hard limits at worst (largest 3.5 D for Anchor, whose hard limit is 3 D: outside
  takers can fill orders that were resting before the limit was reached);
- P&L is −0.07 D for Anchor, which trusts the forecast least and ends up supplying the others as the price moves
  toward the forecast, and +0.06 to +0.12 D for the other styles.

These numbers describe the mechanics of the simulator, not what a maker would earn in a real market.

## 5. The live maker

> [!IMPORTANT]
> **Post-only · one account · no artificial movement.**

`fvmm.live.maker` runs one style per symbol on one account:

- every 3-5 s: read the open orders and the book, step the center, compute the quote center and take one action;
- every 5 s: read the mark; if it stays more than 15% from the quote center for two minutes, cancel everything on
  that symbol and stop quoting it;
- every 10 s: read the position; every 60 s: read the reference price and its date (a new date is a major update);
- routine replacements are budgeted (20 per minute by default); refilling missing levels is not.

What it does not do: send IOC or market orders, trade with itself or with other accounts it controls, take
liquidity, or add artificial movement (no random walk, no opinion noise, no market-wide swing, no crossing
trades). On exit it cancels all its orders and checks that none is left.

The venue interface has eight methods: `symbol`, `book`, `mark`, `reference`, `open_orders`, `position`,
`place_limit`, `cancel`. `TickTakaVenue` implements them on the public market-maker API of tick-taka.com
(HMAC-SHA256 signed requests, see `fvmm/live/client.py`); `DryRunVenue` reads public data and keeps orders in
memory; the tests use an in-memory venue with random takers to check the post-only and self-trade rules.

## 6. Training data

`fvmm.train DATA_DIR OUT_DIR` reads three CSV files (UTF-8, header row):

| File | Columns | Notes |
|---|---|---|
| `values.csv` | `player_id,date,value_eur` | every published valuation; date as YYYY-MM-DD |
| `players.csv` | `player_id,birthday,position` | position as G/D/M/F or a name such as Goalkeeper, Centre-Back, Defensive Midfield, Left Winger |
| `pageviews.csv` | `player_id,date,views` | optional; daily views of the player's English Wikipedia article (Wikimedia REST API, `per-article/en.wikipedia/all-access/user`) |

It writes `model_base.json`, `model_news.json` (when pageviews are given) and `eval.txt` with the walk-forward
tables. `examples/make_synthetic_data.py` writes an invented data set in this format so the pipeline can be run
end to end; its scores mean nothing.

You need the right to use the valuation history you train on. Open football data sets exist (for example the
`transfermarkt-datasets` project); check the licence and the terms of the original source before using one.

## 7. Limitations

- The forecast is weak for the most valuable players and for long gaps since the last valuation, exactly where a
  large revaluation is most likely.
- The model sees attention, not its sign: a spike in pageviews can be a hat-trick or an injury.
- One model is trained on all positions and leagues; valuation practice differs between markets.
- The simulators are only as good as their outside traders, which are random. They test mechanics and
  constraints, not profitability.
- Post-only pricing is enforced against the book as last read; a fast market can still fill a new order against
  an order that arrived in between (the order then trades as a taker on venues without a post-only flag).

<sub>Figures: `python docs/figures/make_figures.py`.</sub>

## 8. References

Market making and microstructure

- Avellaneda, M., and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*
  8(3), 217-224.
- Cartea, Á., Jaimungal, S., and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge
  University Press.
- Cont, R., Kukanov, A., and Stoikov, S. (2014). The price impact of order book events. *Journal of Financial
  Econometrics* 12(1), 47-88.
- Glosten, L. R., and Harris, L. E. (1988). Estimating the components of the bid/ask spread. *Journal of
  Financial Economics* 21(1), 123-142.
- Glosten, L. R., and Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with
  heterogeneously informed traders. *Journal of Financial Economics* 14(1), 71-100.
- Guéant, O. (2017). Optimal market making. *Applied Mathematical Finance* 24(2), 112-154. arXiv:1605.01862.
- Guéant, O., Lehalle, C.-A., and Fernandez-Tapia, J. (2013). Dealing with the inventory risk: a solution to the
  market making problem. *Mathematics and Financial Economics* 7(4), 477-507. arXiv:1105.3115.
- Ho, T., and Stoll, H. R. (1981). Optimal dealer pricing under transactions and return uncertainty. *Journal of
  Financial Economics* 9(1), 47-73.
- Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica* 53(6), 1315-1335.
- Stoikov, S. (2018). The micro-price: a high-frequency estimator of future prices. *Quantitative Finance* 18(12),
  1959-1966.
- hftbacktest documentation. Tutorial "Guéant-Lehalle-Fernandez-Tapia market making model and grid trading",
  https://hftbacktest.readthedocs.io/en/latest/tutorials/GLFT%20Market%20Making%20Model%20and%20Grid%20Trading.html

Football market values

- Herm, S., Callsen-Bracker, H.-M., and Kreis, H. (2014). When the crowd evaluates soccer players' market values:
  accuracy and evaluation attributes of an online community. *Sport Management Review* 17(4), 484-492.
- Müller, O., Simons, A., and Weinmann, M. (2017). Beyond crowd judgments: data-driven estimation of market value
  in association football. *European Journal of Operational Research* 263(2), 611-624.
- Peeters, T. (2018). Testing the wisdom of crowds in the field: Transfermarkt valuations and international soccer
  results. *International Journal of Forecasting* 34(1), 17-29.

Attention data and models

- Chen, T., and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD
  International Conference on Knowledge Discovery and Data Mining*, 785-794. doi:10.1145/2939672.2939785.
- Moat, H. S., Curme, C., Avakian, A., Kenett, D. Y., Stanley, H. E., and Preis, T. (2013). Quantifying Wikipedia
  usage patterns before stock market moves. *Scientific Reports* 3, 1801.
- Wikimedia Foundation. Analytics API documentation, https://doc.wikimedia.org/analytics-api/. Pageview data are
  available under CC0: https://dumps.wikimedia.org/other/pageviews/readme.html
- Wikimedia Foundation. User-Agent policy,
  https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy
