<h1 align="center">fvmm</h1>

<p align="center">
  <b>Market making on football player values</b><br>
  Forecast the next valuation · quote around it · never take, never cross yourself
</p>

<p align="center">
  <a href="docs/methods.md">Methods</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="README.es.md">Español</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/kpis-en-dark.svg">
  <img alt="Players worth at least €10m, test years 2024 to 2026: 80% of next valuations called in the right direction, 16% less absolute error than no change, correlation 0.58 between forecast and outcome" src="docs/figures/kpis-en-light.svg">
</picture>

## The problem

The contract follows an **appraisal**, not a traded price: a footballer's published market value, which jumps a few
times a year.

| What is different | What it means |
|---|---|
| **Nothing to hedge with** | inventory limits are the risk system |
| **Your quotes are most of the book** | order-flow signals mostly echo yourself |
| **One fact decides the P&L** | what the next published value will be |

## How it works

```mermaid
flowchart TB
  subgraph F["1 · Forecast, every hour"]
    direction LR
    D["Value history<br/>age · position"] --> T["Gradient-boosted trees"]
    W["Wikipedia pageviews"] --> T
    T --> P["Next-valuation forecast<br/>capped at ±8%"]
  end
  subgraph Q["2 · Quote, every few seconds"]
    direction LR
    C["Price center<br/>speed · band · lead limits"] --> K["Inventory skew"]
    K --> L["Post-only ladder"] --> V[("Venue")]
  end
  F --> Q
```

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-en-dark.svg">
  <img alt="Less absolute error than predicting no change. Players at least €10m: 7.8% with value history only, 11.3% with Wikipedia attention (2019-2026); 12.5% and 16.3% (2024-2026). Players at least €50m: -0.2% and 4.3% (2019-2026); 4.2% and 10.4% (2024-2026)." src="docs/figures/accuracy-en-light.svg">
</picture>

> [!NOTE]
> The edge fades **four months after a valuation**, which is exactly when a big revaluation becomes likely.
> [Why, and the other caveats →](docs/methods.md#evaluation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/paths-en-dark.svg">
  <img alt="Simulated price paths. Left: with a -7% forecast the price center eases to about -5% in three hours and stays there. Right: after a +20% revaluation the center climbs 10 points in 10 minutes, the speed cap, and reaches the new reference within about an hour; the mark price follows." src="docs/figures/paths-en-light.svg">
</picture>

## Quick start

```bash
pip install -e ".[train,test]"
python -m pytest                                    # ~10 s
```

```bash
python -m fvmm.sim.multi --hours 30 --seeds 4       # six quoting styles in one simulated book
```

```bash
python examples/make_synthetic_data.py data/fake    # invented data in the training format
python -m fvmm.train data/fake models/
python -m fvmm.predict --models models/ --titles examples/titles.example.json \
    --user-agent "your-bot/0.1 (you@example.org)"
cp examples/config.example.json config.json         # put in your symbols and depth
python -m fvmm.live.maker --config config.json      # dry run: reads public data, sends nothing
```

> [!IMPORTANT]
> **Post-only · one account · no artificial movement.** The live maker never takes liquidity and never trades
> with itself. Random walks, market swings and crossing trades exist only in the simulators.
> `--live` reads `FVMM_API_KEY` and `FVMM_API_SECRET` from the environment, never from the config.

## Inside

| Part | Modules |
|---|---|
| **Forecast** | `features` · `train` · `trees` · `predict` · `feed` |
| **Quote** | `quoting`: belief, price center, inventory skew, ladder, six styles |
| **Simulate** | `sim.stress` · `sim.multi` |
| **Trade** | `live.maker` · `live.venue` · `live.client` |

<sub>Standard library only at run time. No market-value data, Wikipedia data or trained weights are included.</sub>

## Background

Built while quoting perpetual contracts on footballers' market values at [Tick-Taka](https://www.tick-taka.com).
The venue adapter speaks its public API; any venue that implements the eight methods in `fvmm/live/venue.py` works
the same.

## Licence

Code: [Apache-2.0](LICENSE). Data belongs to whoever publishes it: you need the right to use any value history you
train on. Wikimedia pageviews are CC0.

<details>
<summary>Cite</summary>

```bibtex
@software{fvmm,
  title   = {fvmm: market making on football player values},
  year    = {2026},
  note    = {Fair-value model, quoting model, simulators and a post-only maker},
  license = {Apache-2.0}
}
```

</details>
