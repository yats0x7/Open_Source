# polyagent

An autonomous agent that watches Polymarket, finds mispriced positions, sizes
them itself, and is required to earn more than it costs to run. If it does not,
it shuts itself down.

It runs on a small cloud VM, not your laptop. You talk to it through Telegram.
It has its own headless browser and a sandboxed terminal, so it can read a
resolution source or work through a file without being handed one.

**It ships in paper mode.** Live trading is fully implemented and switched off.
Read [Before you consider live trading](#before-you-consider-live-trading).

---

## The premise

> Pay for yourself or you die.

Implemented literally, in [`polyagent/risk/treasury.py`](polyagent/risk/treasury.py):

- The agent knows what it costs to exist — the VM, amortised daily, plus every
  dollar of Claude API spend, priced from `response.usage` on each call.
- Every 30 days it compares trading P&L against that cost.
- Two consecutive windows in the red, after a 60-day grace period, and it stops
  trading permanently, posts a post-mortem to Telegram, and stays dead across
  restarts. Only you can revive it, and it will argue with you first.

The same rule runs in paper mode, where the P&L is simulated but the bill is
real. That is the point: if a simulated edge cannot cover a real invoice, live
capital would only have lost money faster.

---

## Where the edge actually comes from

Ranked by how much they are worth, which is roughly the inverse of how exciting
they sound.

### 1. Structural arbitrage — provable, needs no model

If a set of tokens partitions the outcome space, exactly one resolves to $1.
Buying `n` shares of every token in the set returns exactly `n` dollars. When
the basket costs less than that net of fees, the difference is locked in
regardless of what happens in the world.

- **Complete set** — YES and NO of one binary market, redeemable together for
  $1 through the CTF contract.
- **Negative-risk basket** — YES across a group of mutually exclusive markets
  sharing an event.

Sizing walks the real order book and stops at the profit-maximising breakpoint,
so it never pays through its own edge. This path uses no LLM, no sentiment and
no forecast, which is why it is the one expected to cover the bills.

The dangerous case is the basket. If the outcomes are not genuinely exhaustive,
buying every listed YES is not arbitrage, it is a large naked bet in a
convincing costume. Every guard in `_validate_basket` exists because of that,
and none should be relaxed for yield.

### 2. Forecasting — a belief, and gated like one

Claude researches a shortlisted market with web search, its browser and its
shell, then produces a probability. It is not shown the market price while
researching, because anchoring on the price produces a number a hair away from
it, which is worth nothing.

That forecast **cannot trade** until its category has beaten the *market's own*
Brier score over at least 30 resolved questions. Being accurate is not the test.
Agreeing with the price scores well and adds nothing; the only question is
whether the model beats the price it would be trading against. Until it does,
forecasts are recorded and scored and never sized.

### 3. Cross-venue divergence — a second opinion, not an arbitrage

Kalshi lists many of the same questions. When the two venues disagree, one of
them is wrong.

The tempting framing is arbitrage. It isn't: capturing a cross-venue spread
means holding both legs, and this agent cannot trade on Kalshi. What's actually
available is a one-sided bet on Polymarket, taken because another market
disagrees with it — which is a forecast. So it's routed through the forecast
path and inherits every gate: calibration, quarter-Kelly, the edge floor
against the ask, the fee check, the portfolio limits.

Matching is the real hazard. Two similar titles can settle on different
criteria, and a false match isn't a slightly worse trade — it's a confident bet
on a question the reference price was never about. The matcher is strict, and a
market with two plausible matches is dropped rather than traded smaller.

### Reaching the calibration gate quickly

The gate above is the reason a forecasting agent normally takes months to
become useful: it needs 30 *graded* forecasts per category, and a forecast is
only graded once its market settles. Forecast a year-out election and you learn
nothing for a year.

So the agent spends its analysis budget on markets that settle **soonest**
(`POLYAGENT_FORECAST_MAX_HOURS`, default 72). Polymarket lists hourly and daily
markets alongside the long-dated ones; forecasting those means 30 graded
answers in days rather than months.

This lowers no statistical bar. The gate is unchanged — the agent just stops
waiting on elections to find out whether it can forecast. Once a category is
calibrated, raise the window or set it to `0`; the restriction is a
bootstrapping tool, not a strategy.

`/calibration` shows how far each category is from the gate.

### On X / Twitter sentiment

Deliberately demoted to one optional feature behind an interface, off by
default. As of February 2026 the official X API is pay-per-use at roughly
**$0.005 per post read** with no free tier. At any useful scan volume that
single line item dwarfs everything else here and would, by itself, trip the
die-switch. Cheaper third-party resellers are scrapers with real continuity
risk.

Sentiment is also the weakest edge in prediction markets — it is the first thing
everyone reaches for, and it is mostly already in the price.

**Alpha Vantage replaces it, and is better for this than X was.** It returns
articles already scored, with a per-ticker relevance weight, and the free tier
covers a daily sweep at no cost. More usefully, a large class of Polymarket
questions resolve on *published numbers* rather than mood — "will the Fed cut in
March", "will CPI print above 3%" — and FRED serves those directly. Those stop
being sentiment guesses and become data lookups.

| Source | Cost | Used for |
|---|---|---|
| Polymarket Gamma + CLOB | free, no key | markets, books, fees |
| Kalshi | free, no key | cross-venue divergence |
| FRED | free key | CPI, fed funds, payrolls, treasury yields |
| Alpha Vantage | free, **25 req/day** | news sentiment, recency-weighted |

That 25/day cap is an architectural constraint, not a tuning knob: it means one
scheduled sweep every six hours, cached in SQLite, never per-market polling. The
budget is persisted, so a crash loop can't burn the day's quota. Alpha Vantage
also signals throttling with HTTP 200 and an `Information` key rather than an
error — a naive client reads that as "no news" and reports neutral sentiment
forever, so it's handled explicitly.

---

## Risk and sizing

Strategies propose. [`polyagent/risk/limits.py`](polyagent/risk/limits.py)
disposes, and it is the only thing that decides how large a trade gets.

| Limit | Default |
|---|---|
| Kelly fraction | ¼ Kelly |
| Per position | 2% of bankroll |
| Per correlated cluster | 6% |
| Total deployed | 20% |
| Share of book depth inside the limit price | 10% |
| Soft drawdown → sizing halved | −10% |
| Hard drawdown → no new positions | −25% |

Multi-leg signals scale **uniformly** across legs. A limit that trimmed one leg
of a basket would silently convert a hedged position into a directional one, so
a signal that cannot be scaled down far enough is rejected rather than reshaped.

On Polymarket the binding constraint is almost always book depth, not Kelly.

---

## Quick start (local, paper)

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                      # 183 tests, fully offline

cp deploy/.env.example .env              # edit: Telegram token is the useful part
.venv/bin/polyagent
```

With no `POLYAGENT_ANTHROPIC_API_KEY` the reasoning layer is simply off and the
agent runs structural arbitrage alone. That is a legitimate way to run it.

---

## Deploy (the part that matters)

The agent is supposed to survive your laptop being shut, your wifi dying, and
the VM rebooting. This is that.

### 1. A VM

**Hetzner CX22** (2 vCPU / 4 GB / 40 GB), Nuremberg or Falkenstein, about
€3.79/month. Ubuntu 24.04. Anything comparable works; this is chosen for being
cheap, reliable and always-on. Avoid free tiers that reclaim instances.

```bash
ssh root@YOUR_VM
adduser --disabled-password --gecos "" agent && usermod -aG sudo agent
curl -fsSL https://get.docker.com | sh && usermod -aG docker agent
# lock down SSH: PasswordAuthentication no, PermitRootLogin no
systemctl restart ssh
```

### 2. Telegram

Message [@BotFather](https://t.me/BotFather) → `/newbot` → copy the token.
Message [@userinfobot](https://t.me/userinfobot) → copy your numeric chat id.
Only that chat id can issue commands; anyone can find a bot by its username, so
without the check `/halt` would be a stranger's button.

### 3. Ship it

```bash
su - agent
git clone https://github.com/yats0x7/option.git && cd option/deploy
cp .env.example .env && chmod 600 .env && nano .env
./deploy.sh
```

`deploy.sh` backs up the SQLite database, pulls the newest image and restarts.
It is safe to re-run and is the entire update procedure.

### 4. Confirm it survives a reboot

```bash
sudo reboot
# wait, then from your phone: /status
```

If the status message comes back without you touching the VM, you are done.

### CI

`.github/workflows/test.yml` runs lint and the suite on every push.
`.github/workflows/build.yml` builds the image and pushes it to GHCR, which is
what `deploy.sh` pulls.

---

## Verify your config before trusting it

Every client here fails soft: a wrong Alpha Vantage key returns no articles, a
bad FRED key returns an empty series, Telegram logs a warning and carries on.
That is right for a process meant to run unattended for months — one dead
dependency must not stop the agent — but it makes a typo look exactly like a
quiet news day.

So check it explicitly:

```bash
polyagent preflight
```

It calls each configured service once and reports what actually answered. It
never places an order and never touches a private key, so it is safe to run
against a live config. Exit codes: `0` all good, `1` running degraded, `2`
blocked.

```
✅ config            mode=paper, bankroll=$500.00
✅ polymarket gamma  3 markets, e.g. 'Will the Fed cut rates in March?'
✅ polymarket clob   book bid 0.41 / ask 0.43, fee 0bps
✅ kalshi            5 markets, e.g. FED-26MAR
❌ fred              HTTPStatusError: 400 Bad Request
⏭️  alpha vantage     no key - news sentiment disabled
────────────────────────────────────────────────────────────
USABLE, DEGRADED: fred failed. The agent will run without them
and will not tell you again.
```

That last line is the point.

## Book streaming

Books stream live from the CLOB WebSocket, built from a snapshot plus
`price_change` deltas. Structural arbitrage is contested — by the time a
45-second poll notices a basket under a dollar, the fill is usually gone.

The dangerous part of that optimisation is not the socket, it is staleness: a
stream that quietly stops delivering leaves a well-formed book in memory that
is minutes out of date, which is *worse* than polling because the agent acts on
it confidently. So the stream only offers books it can prove are fresh
(`POLYAGENT_WS_STALE_AFTER_SECONDS`, default 20), and anything it withholds is
re-fetched over REST. A dropped socket degrades to exactly the old polling
behaviour rather than to bad prices. `/stream` shows connection health.

A delta arriving before any snapshot is dropped rather than used as a starting
point — half a book has a huge spread, and a huge spread looks like arbitrage.

## Talking to it

| Command | |
|---|---|
| `/status` | health tier, equity, drawdown, daily burn, runway |
| `/positions` | open positions marked at the bid |
| `/report` | the full daily report on demand |
| `/costs` | lifetime cost by category and current burn |
| `/calibration` | model Brier vs market Brier, per category |
| `/stream` | book stream health: connected, reconnects, message age |
| `/halt` | stop opening positions |
| `/resume` | undo a halt |
| `/revive` | undo a death (requires `confirm`) |

It sends a daily report at ~06:30 IST, a message on every fill, on every
settlement, and once when it dies.

---

## What it costs

| | Monthly |
|---|---|
| Hetzner CX22 | ~₹360 (€3.79) |
| Claude API (Haiku triage, gated Opus thesis) | ~₹400–900, hard-capped |
| Polymarket, Gamma, RSS data | ₹0 |
| **Total to beat** | **~₹800–1,300** |
| X API, if you ever enable it | ₹4,000+ — the reason it is off |

Set `POLYAGENT_INFRA_MONTHLY_USD` to your real hosting bill. That number is the
denominator of the die-switch, so understating it lets a losing agent live.

---

## Before you consider live trading

Two separate things, and neither is a formality.

**Has it earned it?** Live mode should follow at least 60 days of paper results
where `/report` shows trading P&L consistently exceeding cost, and
`/calibration` shows the model beating the market in the categories you intend
to trade. If it has not cleared its own die-switch on paper, live capital is
not the fix.

**Is it lawful for you?** This matters more, and it is why the live path ships
disabled. If you are in India:

- The **Promotion and Regulation of Online Gaming Act, 2025** (assent 22 August
  2025) bans online money games. Opinion- and prediction-trading platforms were
  explicitly swept in — Probo, TradeX and others shut down their real-money
  businesses. Penalties reach three years' imprisonment and ₹1 crore.
- **FEMA's Liberalised Remittance Scheme** prohibits outward remittance for
  betting or gambling, and for *any purpose that is illegal in India even if it
  is legal in the destination country*.
- Crypto adds 30% plus cess on VDA gains, 1% TDS, no loss set-off, and Schedule
  FA disclosure for holdings on foreign platforms.
- Polymarket's own terms separately exclude US persons and prohibited
  localities, and it geoblocks by IP.

None of that is legal advice, and none of it improves by being ignored. Paper
mode is genuinely useful on its own — a forecasting engine with a measured
calibration record is a real thing to have. Treat live as a separate decision
that needs your own professional advice.

If you do enable it, it takes two settings, not one:

```bash
POLYAGENT_TRADING_MODE=live
POLYAGENT_LIVE_ACK=I ACCEPT LIVE TRADING RISK
```

plus credentials. Use a dedicated wallet holding only what you can lose.

**One thing the arbitrage guarantee does not cover:** it is riskless at
*settlement*, not at *execution*. Polymarket has no atomic multi-order, so a
basket is placed leg by leg. Every leg is fill-or-kill, the thinnest leg goes
first so a failure costs nothing, and if a later leg fails the filled ones are
sold straight back into the bid. That realises a small known loss instead of
leaving an unplanned directional bet. Watch the unwind rate: if it climbs, the
sizing is too aggressive for the depth available.

---

## Layout

```
polyagent/
  clients/      Gamma discovery, CLOB wrapper, book stream, Kalshi, FRED,
                rate limits, request budgets
  data/         domain model with book-walking fill math; SQLite store
  strategies/   structural arbitrage, cross-venue, forecast, fee model
  brain/        triage (Haiku), thesis (Opus), calibration gate, token pricing
  risk/         Kelly sizing, portfolio limits, treasury and the die-switch
  execution/    portfolio ledger, paper fills, live FOK + unwind, router
  sentiment/    source interface and the Alpha Vantage adapter
  tools/        the agent's own browser and terminal, both sandboxed
  control/      Telegram bot and report rendering
  main.py       asyncio supervisor: scan, forecast, cross-venue, reference,
                settle, housekeeping
  preflight.py  config checker (polyagent preflight)
deploy/         Dockerfile, compose, deploy.sh, .env.example
```

State lives in `var/polyagent.db`. It is the agent's memory — positions, cost
history, forecasts, and the death flag. Back it up; `deploy.sh` already does.

---

## Development

```bash
.venv/bin/pytest -q
.venv/bin/ruff check polyagent tests
```

The suite is fully offline. Strategies run against recorded books and the agent
runs against stub clients, so nothing needs Polymarket access or an API key —
which is what lets CI run it and what let it be built in an environment where
`*.polymarket.com` is blocked at the egress proxy.

The tests are weighted toward false positives on purpose. A missed arb costs
nothing; a phantom one costs the position.
