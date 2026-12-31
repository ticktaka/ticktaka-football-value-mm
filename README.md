# fvmm: market making on football player values

[Español](README.es.md)

Some derivatives do not track a traded asset. Their reference is an *appraisal*: a footballer's published market
value, which changes in jumps a few times a year. Making a market in such a contract is unusual in three ways:
there is nothing to hedge with, the maker's own quotes are often most of the book, and the one piece of information
that matters is what the next published value will be.

This repository contains what we use to quote such contracts:

- **a fair-value model** that forecasts the next published valuation from the value history, age, position and
  English Wikipedia attention (gradient-boosted trees, evaluated walk-forward year by year);
- **a quoting model** that turns the forecast into a price center that moves smoothly, leans against inventory,
  never outruns the mark price and stays clear of circuit breakers, plus the ladder logic that keeps both sides
  of the book deep with one order action at a time;
- **two simulators**: a stress test of the quoting machinery against a fake book, and a multi-style market where
  six makers with different beliefs and speeds share one matching engine;
- **a post-only live maker** for one account, with a REST adapter, a dry-run mode and tests against an in-memory
  venue.

The methods, the evaluation and the references are in [docs/methods.md](docs/methods.md)
([español](docs/methods.es.md)).

## Background

The code grew out of quoting perpetual contracts on footballers' market values on
[Tick-Taka](https://www.tick-taka.com), so the venue adapter in `fvmm/live/venue.py` and the default data source of
the predictor speak its public API. Nothing else is venue-specific: implement the eight methods of the venue
interface for another API and the rest works unchanged.

## What is inside

| Path | What it is |
|---|---|
| `fvmm/features.py` | model inputs, shared by training and live prediction |
| `fvmm/trees.py` | pure-Python evaluator for xgboost JSON models (no dependencies at run time) |
| `fvmm/train.py` | training and walk-forward evaluation on your data (needs numpy, pandas, xgboost) |
| `fvmm/predict.py` | hourly predictions for every listed symbol from public data |
| `fvmm/feed.py` | how a maker consumes predictions: cap, ramp-in, staleness, valuation check |
| `fvmm/quoting.py` | belief, price center, inventory skew, ladder shapes, the decision function, six styles |
| `fvmm/sim/` | stress test (`stress`), multi-style market (`multi`), random-walk center and market swing |
| `fvmm/live/` | post-only maker, venue adapter, signed REST client |
| `examples/` | synthetic training data generator, example config and article titles |
| `tests/` | unit tests and live-maker tests against a fake venue |

No market-value data, Wikipedia data or trained weights are included.

## Quick start

Python 3.9 or newer. The quoting model, the simulators, the predictor and the live maker use only the standard
library.

```bash
pip install -e ".[train,test]"   # or just: pip install -e .
python -m pytest                 # about 10 seconds
```

Simulate:

```bash
python -m fvmm.sim.stress --hours 24                     # random-walk center against a fake book
python -m fvmm.sim.stress --center fair --view -0.07     # a center that follows a -7% forecast
python -m fvmm.sim.multi --hours 30 --seeds 4            # six styles in one book
```

Train on synthetic data (replace it with your own, see "Training data" in the methods):

```bash
python examples/make_synthetic_data.py data/synthetic --players 300
python -m fvmm.train data/synthetic models/
```

Predict and quote:

```bash
cp examples/titles.example.json titles.json        # symbol -> English Wikipedia article
python -m fvmm.predict --models models/ --titles titles.json --out predictions.json \
    --user-agent "your-bot/0.1 (contact: you@example.org)"
cp examples/config.example.json config.json        # set your symbols and depth
python -m fvmm.live.maker --config config.json     # dry run: reads public data, sends nothing
```

`fvmm.predict` should run once an hour (cron, a systemd timer). Trading with `--live` needs `FVMM_API_KEY` and
`FVMM_API_SECRET` in the environment; keys never go in the config file.

## Results in one paragraph

Evaluated walk-forward on players worth at least €10m, the model makes 11% less absolute error than "the value will
not change" overall and 16% less since 2024, and gets the direction of the next change right 75-80% of the time;
the Wikipedia features contribute a quarter to a third of that gain. Above €50m the gain is smaller (4% overall,
10% since 2024). The forecast is weakest more than four months after the last valuation. Details, caveats and the
tables are in the methods.

## Safety notes

- The live maker is **post-only** and **single-account**: it never sends IOC or market orders, never trades with
  itself, and cancels its own opposite orders before quoting through them. Run it on an account used for nothing
  else: every open order of that account on a configured symbol is treated as the maker's.
- It adds no artificial price movement. The random-walk center, the market-wide swing, the opinion noise and the
  crossing trades between desks exist only in the simulators.
- Start with the dry run, then small depth. Check your venue's rules for market makers and API use.
- Nothing here is investment advice, and past accuracy of a forecast says little about future profit.

## Data and licences

The code is under the [Apache License 2.0](LICENSE). Data are not: published market values belong to whoever
publishes them, and you need the right to use any value history you train on. Wikimedia pageview data are
released under CC0; Wikimedia asks automated clients to identify themselves with a descriptive User-Agent.

## Citing

```bibtex
@software{fvmm,
  title  = {fvmm: market making on football player values},
  year   = {2026},
  note   = {Fair-value model, quoting model, simulators and a post-only maker},
  license = {Apache-2.0}
}
```
