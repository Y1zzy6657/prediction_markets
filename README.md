# Are prediction-market prices probabilities?

![One hour before close, the calibration slopes were 1.06 for Kalshi and 1.03 for Polymarket. Both 95% intervals cover one.](docs/research-cover.png)

[Calibration](#1-calibration) · [Cross-platform gaps](#3-cross-platform-gaps) · [Reproduce](#reproducing) · [中文说明](README.zh-CN.md)

When a contract trades at 70¢, how often does it pay out a dollar? I compared prices with outcomes for markets that settled in November 2026, then checked whether a price gap between platforms survived fees.

**1. Close to resolution, yes.** One hour before close the calibration slope is 1.06 on Kalshi and 1.03 on Polymarket (both 95% intervals contain 1; joint test of perfect calibration p = 0.31 and 0.77), with Brier scores of 0.110 and 0.148. On the same markets, the Brier score gets 0.045–0.073 worse when you look 7 days earlier instead of 1 hour.

**2. I found no systematic bias that survives scrutiny.** The only overall slope whose interval excludes 1 is Kalshi at 30 days (1.30, interval 1.06–1.53). Polymarket's apparent overpricing of YES at 7 and 30 days comes from quote midpoints of markets nobody had traded yet (59% of the mid-range quotes I checked had no prior trade). A recalibration model beat the raw market price out of sample in 0 of 16 platform × horizon × model cells.

**3. The two platforms agree to about 1 cent.** Over 42 matched pairs and 23,593 hours, the median absolute gap is 1¢, the 95th percentile 3¢, the maximum 5¢. Priced at real Polymarket trades against Kalshi's quotes, 30% of 136,757 trades left a positive two-leg margin after both platforms' fees, averaging 0.65¢ per $1 contract; only 6% left more than 1¢ (21% and 2% if Polymarket's documented election fee applies).

Data fetched 2026-12-12 (UTC) from the public Kalshi and Polymarket APIs. Research only: no orders, no accounts, no API keys.

---

## What was tested

A binary contract pays $1 if the event happens. If the market is efficient and traders are roughly risk neutral, the price *p* at some time before resolution should equal the probability of YES. Three checks:

1. **Calibration**: among contracts priced near *p*, does a share *p* resolve YES?
2. **Systematic bias**: are longshots overpriced and favourites underpriced, and does buying the cheap side make money after fees?
3. **Law of one price**: when Kalshi and Polymarket list the same event, how far apart are the prices, and is anything left after fees?

## Data

| | Kalshi | Polymarket |
|---|---|---|
| Markets closing in November 2026 (UTC) | 3,138,870 (multi-leg `KXMVE` combos excluded) | 1,006,275 |
| Sampling frame: binary, settled, traded, lived ≥ 1 hour | 863,073 | 341,355 |
| Markets sampled | 8,587 | 10,918 |
| Usable price observations (1h / 1d / 7d / 30d before close) | 2,270 / 1,856 / 1,319 / 940 | 10,633 / 8,771 / 5,377 / 2,243 |
| Price used | last trade before T − τ | quote midpoint at T − τ |

- **Sampling.** Listing every market is cheap, but a price lookup costs one request per market per horizon and Kalshi allows about 4 unauthenticated requests per second. So prices were fetched for a stratified random sample: strata are category × lifetime bucket, at most 300 markets per stratum on Kalshi and 500 on Polymarket, seed 20261211. Every estimate is weighted by (stratum size) / (number sampled), so it describes the whole frame, not the sample.
- **Reference time T.** Kalshi: `close_time`. Polymarket: the earlier of `endDate` and `closedTime`. A price is "usable" if it is no older than max(1 hour, τ/4) at T − τ.
- **Uncertainty.** Markets in the same event are not independent (the brackets of one temperature market resolve together). All intervals are 95% bootstrap intervals that resample whole events, 1,000 draws; regression standard errors are clustered by event.

Details and per-category tables: [`results/p1_overview.md`](results/p1_overview.md).

## 1. Calibration

![Reliability diagrams](figures/p2_reliability.png)

| Platform | Horizon | Markets | Events | Brier [95% interval] | Slope *b* [95% interval] | p-value, a = 0 and b = 1 |
|---|---|---|---|---|---|---|
| Kalshi | 1 hour | 2,270 | 1,510 | 0.110 [0.095, 0.128] | 1.06 [0.83, 1.28] | 0.31 |
| Kalshi | 1 day | 1,856 | 1,168 | 0.139 [0.099, 0.180] | 1.09 [0.70, 1.49] | 0.051 |
| Kalshi | 7 days | 1,319 | 710 | 0.121 [0.103, 0.140] | 1.01 [0.83, 1.18] | 0.088 |
| Kalshi | 30 days | 940 | 501 | 0.106 [0.090, 0.124] | 1.30 [1.06, 1.53] | 0.012 |
| Polymarket | 1 hour | 10,633 | 4,725 | 0.148 [0.141, 0.155] | 1.03 [0.92, 1.15] | 0.77 |
| Polymarket | 1 day | 8,771 | 3,884 | 0.155 [0.147, 0.164] | 1.13 [0.98, 1.27] | 0.044 |
| Polymarket | 7 days | 5,377 | 1,739 | 0.168 [0.156, 0.179] | 1.20 [0.94, 1.45] | < 0.001 |
| Polymarket | 30 days | 2,243 | 771 | 0.107 [0.095, 0.121] | 0.92 [0.78, 1.07] | < 0.001 |

The slope comes from the calibration regression

```math
\Pr(y = 1) = \sigma\bigl(a + b \cdot \operatorname{logit}(p)\bigr)
```

where perfect calibration is a = 0, b = 1, and b > 1 means prices are not extreme enough (longshots overpriced).

Rows of this table are not comparable down the page, because each horizon has a different set of markets (only long-lived markets have a price 30 days out). Holding the markets fixed:

![Brier score of the same markets at three horizons](figures/p2_brier_by_tau.png)

| Platform | Same markets | Brier at 1 hour | at 1 day | at 7 days | 7 days minus 1 hour [95% interval] |
|---|---|---|---|---|---|
| Kalshi | 242 | 0.107 | 0.155 | 0.180 | +0.073 [+0.034, +0.109] |
| Polymarket | 5,280 | 0.123 | 0.128 | 0.168 | +0.045 [+0.034, +0.057] |

Prices do get more accurate as resolution approaches. Full tables, the Murphy decomposition and per-category results: [`results/p2_summary.md`](results/p2_summary.md).

## 2. Systematic bias

![Calibration slope by horizon](figures/p3_slope.png)

**Favourite–longshot bias.** Seven of the eight overall slopes have intervals that contain 1. The exception is Kalshi 30 days before close (1.30). In the tails the direction is the classic one on both platforms: contracts priced under 5¢ won 1–2¢ less often than priced at the 1-day and 7-day horizons (Kalshi 1 day: 2 winners out of 531 at an average price of 2.2¢), and Polymarket contracts priced above 95¢ won about 2–3¢ more often. I do not read this as a trading edge. The whole effect is the size of one price tick, Kalshi's number is a last trade and Polymarket's is a midpoint, so the price you could actually have traded at is not observed, and the effective sample sizes in Kalshi's tail cells are small (between 8 and 82).

**Polymarket's "YES is overpriced" result is a quoting artefact.** At 7 and 30 days the intercept is clearly negative (a = −0.39 and −0.53). It is concentrated in low-volume markets (30 days: a = −0.95 in the low-volume half, −0.21 and not significant in the high-volume half). Polymarket's price history is the bid–ask midpoint, and a market nobody trades yet can sit at bid 1¢ / ask 99¢, a midpoint of 50¢. I drew 400 observations priced between 0.30 and 0.60 and looked up their trade history:

| Trades before the observation | Share | Mean midpoint | YES actually won |
|---|---|---|---|
| None at all | 59% | 0.463 | 26% |
| Some, last one over 24 hours earlier | 18% | 0.423 | 27% |
| A trade within 24 hours | 22% | 0.428 | 47% |

Where the price is backed by recent trading, it is not biased in this sample.

**Returns after fees.** [`results/p3_summary.md`](results/p3_summary.md) lists, for each price bin, the average return of buying YES or NO and holding to resolution, net of the taker fee. Away from the tails the intervals are wide and almost all contain zero.

![Returns by price bin](figures/p3_returns_by_bin.png)

**Can a model beat the price?** I fitted the calibration regression (with and without per-category intercepts) on events resolving before 16 November and scored it on events resolving after. The Brier skill score

```math
\mathrm{BSS} = 1 - \frac{\mathrm{BS}_{\text{model}}}{\mathrm{BS}_{\text{market}}}
```

has an interval containing zero in all 16 platform × horizon × model cells ([`results/p5_summary.md`](results/p5_summary.md)). The largest point estimate is +8.6% (Kalshi, 1 day) with an interval of −15% to +26%.

![Out-of-sample skill of the recalibration model](figures/p5_bss.png)

## 3. Cross-platform gaps

44 pairs of markets on the same event were matched by hand and are listed with both platforms' settlement rules in [`data/matched_events.csv`](data/matched_events.csv): 15 Senate races, 11 governor races, control of the House and Senate, 4 Fed decisions and 12 NFL games. Two Fed pairs were dropped because Kalshi's bid was zero almost throughout. All 44 pairs resolved the same way on both platforms.

![Distribution of the gap](figures/p4_gap_distribution.png)

With the gap defined as Kalshi's bid–ask midpoint minus Polymarket's midpoint, sampled hourly over the last 30 days (7 days for NFL):

| | All | Senate | Governor | Congress | Fed | NFL |
|---|---|---|---|---|---|---|
| Pairs | 42 | 15 | 11 | 2 | 2 | 12 |
| Hours | 23,593 | 10,782 | 7,899 | 1,442 | 1,442 | 2,028 |
| Median absolute gap (¢) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| Mean absolute gap (¢) | 1.09 | 1.15 | 1.24 | 1.14 | 0.73 | 0.40 |
| 95th percentile (¢) | 3.00 | 3.00 | 3.00 | 2.25 | 2.00 | 1.00 |
| Maximum (¢) | 5.0 | 5.0 | 5.0 | 4.0 | 4.0 | 2.5 |

**Is anything left after fees?** An arbitrage buys YES on one platform and NO on the other; one leg pays $1, so it profits if the two legs cost less than $1 in total. Polymarket has no historical order book, so I priced its leg two ways.

*Hourly, at the midpoint plus an assumed half-spread of 0.5¢* (Polymarket's spread measured from trades is about 1¢): the two legs cost less than $1 after fees in 18% of hours, in runs lasting 7.7 hours on average, for an average margin of 0.36¢. NFL games: never.

*At real trade prices.* Every Polymarket taker trade shows a price that was actually available at that moment. For the 28 election pairs I paired each of 136,757 trades with Kalshi's best bid and ask from the minute before and the minute after, and counted a margin only if it was positive against both quotes:

| Margin per $1 contract after both fees | Share of trades | If Polymarket's election fee is 0.05 |
|---|---|---|
| above 0 | 29.9% | 21.1% |
| above 0.5¢ | 15.5% | 9.7% |
| above 1¢ | 6.2% | 2.4% |
| above 2¢ | 0.9% | 0.3% |

The average positive margin is 0.65¢, and the median over all trades is −1.28¢. 92% of the positive cases go the same way: Polymarket's bid for the favourite is above Kalshi's ask.

**Why it is not free money.** The margin is a few tenths of a cent, and the costs left out are the same size:

- **Different settlement rules.** Kalshi's election contracts pay if the party's candidate is *sworn in*; Polymarket's pay on who *wins the election* as called by AP, Fox and NBC. If a winner never takes office, both legs of the trade can lose.
- **Capital on two platforms.** Each pair ties up about $1 for days or weeks, in dollars on one side and USDC on the other, with no netting between them.
- **Depth.** Kalshi's quote size is not in the data, so I do not know how many contracts were available at the quoted price.
- **Fee uncertainty.** Each election market's own `feeSchedule.rate` field says 0.01, while Polymarket's fee documentation lists elections at 0.05. I report both.

Fees also explain the direction. Kalshi's taker fee is 0.07 × p × (1 − p) per contract, up to 1.75¢ at p = 0.5, so a gap smaller than that cannot be closed by a taker. Full results: [`results/p4_summary.md`](results/p4_summary.md), [`results/p4_executable.md`](results/p4_executable.md).

![Example pairs](figures/p4_gap_examples.png)

## Limitations

- **One month.** November 2026 includes the US midterms. Nothing here says the same numbers hold in another month.
- **The two platforms' prices are not the same kind of number.** Kalshi's is the last trade, which can be stale: only 26% of sampled Kalshi markets had a trade recent enough to count one hour before close, so the Kalshi results describe its more actively traded markets. Polymarket's is a midpoint, which exists even when nobody trades.
- **Small effective samples on Kalshi.** Weights vary a lot across strata; the Kalshi 1-day estimate has an effective sample size of 87.
- **Volume is the final total**, known only after the fact. It is used to describe and split the sample, never as a trading signal.
- **Fees.** Kalshi's 0.07 coefficient is taken from the worked example in Kalshi's API documentation, because the fee schedule PDF could not be downloaded automatically. Fee rounding and maker fees are ignored. Series-specific fee multipliers come from the API.
- **Excluded markets.** Voided, non-binary and scalar-settled markets (19,787 on Kalshi), markets with no volume (70% of Kalshi's) and markets that lived under an hour are outside the frame.
- **Reliability term.** The binned REL statistic is biased upward in small samples, more so inside the bootstrap, so its interval can sit above the point estimate. Inference on calibration should use the regression.
- **Pairs.** 44 hand-matched pairs from five templates is a small, liquid, US-centric set.

## Reproducing

For another example of the gap between predictive accuracy and trading profit, see the [BTC order-flow replay](https://github.com/Y1zzy6657/orderflow_ml).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                        # 58 tests
.venv/bin/python experiments/01_fetch_kalshi_markets.py
.venv/bin/python experiments/02_fetch_polymarket_markets.py
.venv/bin/python experiments/03_fetch_kalshi_prices.py   # about 2 hours: rate limited
.venv/bin/python experiments/04_fetch_polymarket_prices.py
.venv/bin/python experiments/05_build_panel.py
.venv/bin/python experiments/06_calibration.py
.venv/bin/python experiments/07_bias.py
.venv/bin/python experiments/08_pair_candidates.py
.venv/bin/python experiments/09_cross_platform.py
.venv/bin/python experiments/10_executable_check.py
.venv/bin/python experiments/11_recalibration.py
.venv/bin/python experiments/12_midpoint_check.py
```

Every HTTP response is cached under `data/raw/` (not in git, about 1 GB), with exponential backoff on 429 and 5xx. An interrupted fetch resumes from the cache, and the analysis scripts make no network requests once the cache is full. Every run that touches the network appends one line to `data/raw/fetch_log.jsonl` with its request count, 429 (rate-limited) count, 5xx and connection errors, in total and per host; `pm.http.summarize_run_log()` adds them up. The log was added on 2026-12-12, so request and rate-limit counts for the earlier fetches were not recorded. Kalshi multi-leg combos (`KXMVE`) are dropped at read time (`kalshi.drop_combo`, `kalshi.read_cached_markets`) and raw pages are kept as returned by default; the November 2026 cache, however, was fetched with `mve_filter=exclude`, so it contains no combos. Results will differ if you fetch on a later date, because Kalshi moves older markets to a separate historical tier and Polymarket drops fine-grained price history after 60 to 90 days.

```
pm/            library: HTTP + cache, the two API clients, sampling, calibration, bias, arbitrage maths
experiments/   numbered scripts, run in order
tests/         pytest suite (no network)
data/          matched_events.csv (in git); raw/ (cache, not in git)
results/       summary tables and write-ups, one per step
figures/       charts
docs/          the original project brief (Chinese)
```

**Sources.** Kalshi Trade API v2 (`api.elections.kalshi.com/trade-api/v2`): markets, series, trades, historical trades, candlesticks. Polymarket Gamma API (`gamma-api.polymarket.com`): markets. Polymarket Data API (`data-api.polymarket.com/v2`): price history and trades. Fee rules: docs.kalshi.com and docs.polymarket.com, read on 2026-12-11.

This is a statistics project, not investment advice.
