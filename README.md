# Price Predictor Agent

A free, self-improving AI agent that forecasts a **12-hour price range** for a list of ETFs
twice every weekday, scores its own past forecasts, rewrites its research strategy when
accuracy drops, and emails a report after every run.

- **Runs:** about 6 AM and 6 PM US Eastern, Monday to Friday, on GitHub Actions (free).
- **ETFs:** set in [`config.yaml`](config.yaml). Starts with SOXL, SOXS, BOIL, BTC, AGQ.
- **Brain:** Google Gemini (free tier from Google AI Studio) with Google Search grounding.
- **Cost:** $0. No server, and your computer can be off.

> **Not financial advice.** This is a forecasting experiment. Leveraged and inverse ETFs
> (SOXL, SOXS, BOIL, AGQ) move fast and lose value over time; treat the output as a research
> log, not as trading signals.

---

## Contents

1. [What happens in a run](#1-what-happens-in-a-run)
2. [Architecture](#2-architecture)
3. [Setup checklist (do this once)](#3-setup-checklist-do-this-once)
4. [Keys and secrets](#4-keys-and-secrets)
5. [Configuration (`config.yaml`)](#5-configuration-configyaml)
6. [Operating the agent](#6-operating-the-agent)
7. [How accuracy and self-improvement work](#7-how-accuracy-and-self-improvement-work)
8. [Free-tier budget](#8-free-tier-budget)
9. [Troubleshooting](#9-troubleshooting)
10. [Running on your own computer (optional)](#10-running-on-your-own-computer-optional)
11. [Development and tests](#11-development-and-tests)
12. [Known limitations](#12-known-limitations)

---

## 1. What happens in a run

| # | Step | What the agent does |
|---|------|---------------------|
| Gate | Time check | Skips weekends, anything outside the 6 AM / 6 PM windows, ETFs already done this slot, and ETFs whose last trade is stale (market holiday). |
| 1 | **Price** | Latest trade for each ETF *including pre-market (6 AM run) and after-hours (6 PM run)*: Yahoo Finance 1-minute bars, then Finnhub, then a Gemini web search as last resort. |
| 0 | **Validate** | Scores the previous prediction for each ETF against that price: hit/miss, direction right/wrong, error %. Computes rolling accuracy (last 20). |
| ↻ | **Self-improve** | If an ETF's rolling hit rate is below **80%** (after at least 5 scores), Gemini reviews the misses next to the news and sentiment it used and rewrites that research group's strategy for steps 2 and 3. |
| 2 | **News** | Per research group: news from the past 12 h and events scheduled in the next 12 h (Finnhub headlines + Gemini with Google Search). |
| 3 | **Sentiment** | Per research group: market sentiment over the past 12 h and the next-12 h outlook (futures, VIX, Asian markets, positioning, social tone, Alpha Vantage scores). |
| 4 | **Predict** | Builds a statistical 80% band from each ETF's own history, then one Gemini call shifts and scales every band (within caps) using the research and the overnight move of a proxy (futures/crypto). Logs everything. |
| ✉ | **Email** | Sends the report: ETF, previous prediction (and whether it hit), current price, current prediction, reasoning, accuracy. |

> The price is fetched *before* validation because the current price **is** the outcome of the
> previous prediction.

---

## 2. Architecture

```mermaid
flowchart TD
    subgraph Trigger
      C1[GitHub Actions schedule<br/>~6 AM & ~6 PM ET, Mon-Fri]
      C2[Optional: cron-job.org<br/>exact-time trigger]
      C3[Manual 'Run workflow'<br/>test mode]
    end
    C1 --> R
    C2 --> R
    C3 --> R
    R[python -m agent] --> CFG[config.yaml<br/>ETFs, groups, email, models]
    R --> P1[1. Prices<br/>Yahoo → Finnhub → Gemini search]
    P1 --> V[0. Validate previous prediction<br/>+ rolling accuracy per ETF]
    V -->|hit rate below 80%| SI[Self-improve<br/>Gemini rewrites group strategy]
    V --> RS
    SI --> RS[2+3. Research per group<br/>news + sentiment<br/>Gemini + Google Search,<br/>Finnhub, Alpha Vantage]
    RS --> PR[4. Predict all ETFs<br/>statistical band + AI shift within caps]
    PR --> LOG[(data/predictions.csv<br/>data/strategy/*.json<br/>data/reports/latest.html)]
    PR --> EM[Email report<br/>SMTP: Gmail app password]
    LOG --> GIT[Committed back to this repository]
```

### Research groups

ETFs that share an underlying share one research call, which keeps the agent inside the free
quota and keeps paired ETFs consistent (SOXL and SOXS always get opposite directions).

| Group | ETFs | Overnight proxy fed to the AI | Key drivers researched |
|-------|------|------------------------------|------------------------|
| `semiconductors` | SOXL (+3x), SOXS (−3x) | Nasdaq-100 futures `NQ=F` | chip earnings, export controls, AI capex, macro, Asian chip stocks |
| `natural_gas` | BOIL (+2x) | Henry Hub futures `NG=F` | weather models, EIA storage report (Thu 10:30 ET), LNG terminals |
| `bitcoin` | BTC (Grayscale Bitcoin Mini Trust, 1x) | `BTC-USD` (trades 24/7) | ETF flows, regulation, liquidations, funding rates |
| `silver` | AGQ (+2x) | silver futures `SI=F` | US dollar, real yields, Fed, gold, industrial demand |

### Why a statistical band plus AI (and not the AI alone)

A language model guessing price ranges from news is badly calibrated. So step 4 starts from the
10th–90th percentile of the ETF's own past 12-hour moves for the same session type
(6 AM→6 PM or 6 PM→6 AM, from 6 months of hourly data), which covered about 80% of past moves.
The AI may then **shift the centre** (capped at `llm_shift_cap` × half the band) and **scale the
width** between 0.7× and 1.4×. That keeps ranges honest while letting news and sentiment matter.

### Repository layout

```
price-predictor-agent/
├── config.yaml                  ← ETFs, research groups, email, models (edit any time)
├── .env.example                 ← key placeholders (for local runs; GitHub uses Secrets)
├── requirements.txt             ← runtime libraries
├── requirements-dev.txt         ← + pytest
├── agent/
│   ├── main.py                  ← orchestrates one run (gate → 1 → 0 → improve → 2/3 → 4 → email)
│   ├── config.py                ← loads config.yaml, validates it, reads secrets
│   ├── market.py                ← step 1 prices, statistical band, overnight proxy
│   ├── research.py              ← steps 2 + 3 (Finnhub, Alpha Vantage, Gemini + Search)
│   ├── evaluate.py              ← step 0 scoring, accuracy, self-improvement
│   ├── predict.py               ← step 4
│   ├── report.py                ← email (HTML + plain text), failure notice
│   ├── llm.py                   ← Gemini wrapper (+ optional Groq fallback), retries, pacing
│   ├── store.py                 ← CSV log and strategy files
│   └── log.py
├── data/                        ← created by the agent and committed after each run
│   ├── predictions.csv          ← every prediction and its score
│   ├── strategy/<group>.json    ← tuned research strategy + changelog per group
│   └── reports/latest.html      ← copy of the last email
├── scripts/run_local.sh|.bat    ← optional local runs
├── tests/test_offline.py        ← offline tests (no network, no keys)
└── .github/workflows/
    ├── predictor.yml            ← the schedule
    └── tests.yml                ← runs tests when code or config changes
```

---

## 3. Setup checklist (do this once)

Steps 1–4 take about 20 minutes. Until `GEMINI_API_KEY` is set, scheduled runs start, log
"GEMINI_API_KEY is not set yet - skipping this run" and stop without recording anything, so
it is safe to leave the schedule on while you gather the keys.

- [ ] **1. Make the repository private (recommended).** The prediction log and strategy files
      are committed to this repository, so anyone can read them while it is public.
      *Settings → General → Danger Zone → Change repository visibility → Private.*
      (Either way works; GitHub Actions is free for both. If you stay public, keep email
      addresses in the `EMAIL_TO` secret, not in `config.yaml`.)
- [ ] **2. Allow the agent to save its log.** *Settings → Actions → General → Workflow
      permissions →* **Read and write permissions** *→ Save.*
- [ ] **3. Create the keys** (section 4) and add each one under
      *Settings → Secrets and variables → Actions → New repository secret.*
- [ ] **4. Test run.** *Actions → Price predictor → Run workflow →* tick **Test run now** *→
      Run workflow.* After 2–4 minutes open the run: the summary shows the predictions, the
      `data/` folder appears in the repository, and the email arrives. Test rows are marked
      `test` and are never scored.
- [ ] **5. (Optional) On-time trigger.** GitHub's scheduler often starts 10–30 minutes late.
      For exact 6:00 runs, see [section 6.5](#65-optional-exact-time-runs-with-cron-joborg).

That's it — from the next weekday the schedule runs on its own.

---

## 4. Keys and secrets

Keys are **never** stored in files in this repository. On GitHub they live in
*Settings → Secrets and variables → Actions → Repository secrets*. Names must match exactly.

| Secret name | Required? | What it is | Where to get it (free) |
|-------------|-----------|-----------|------------------------|
| `GEMINI_API_KEY` | **Required** | The AI brain (research + prediction) | [aistudio.google.com](https://aistudio.google.com) → **Get API key** → **Create API key**. Do **not** add billing — without billing you can never be charged. |
| `SMTP_USERNAME` | Required for email | The email address that **sends** the report | Use a Gmail account you own. |
| `SMTP_PASSWORD` | Required for email | An **app password** for that account (not its normal password) | Turn on 2-Step Verification, then create one at [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) (name it "Price predictor"). Paste the 16 characters without spaces. |
| `EMAIL_TO` | Required for email while public | Recipients, comma-separated, e.g. `me@gmail.com,partner@yahoo.com` | — |
| `FINNHUB_API_KEY` | Recommended | Backup prices + company headlines | [finnhub.io](https://finnhub.io) → sign up → key on the dashboard |
| `ALPHAVANTAGE_API_KEY` | Optional | News-sentiment scores | [alphavantage.co/support/#api-key](https://www.alphavantage.co/support/#api-key) |
| `GROQ_API_KEY` | Optional | Backup AI for the prediction step if Gemini is rate-limited | [console.groq.com/keys](https://console.groq.com/keys) |

For local runs, the same names go in a `.env` file — copy [`.env.example`](.env.example), which
contains a `PASTE_..._HERE` placeholder for each one. Anything still starting with `PASTE_` is
treated as "not set".

**Yahoo Mail as the sender instead of Gmail:** create an app password under Yahoo *Account
security → Generate app password*, and in `config.yaml` set `smtp_host: smtp.mail.yahoo.com`
(port 465).

---

## 5. Configuration (`config.yaml`)

Edit on GitHub: open [`config.yaml`](config.yaml), click the pencil icon, change, **Commit
changes**. The next run uses it. If the file has a mistake (e.g. an ETF pointing to a group that
does not exist), the run stops with a clear message and you get a failure email.

### Change the ETF list

```yaml
tickers:
  - symbol: SOXL                 # Yahoo Finance ticker
    group: semiconductors        # must exist under 'groups'
    description: Direxion Daily Semiconductor Bull 3X - about +3x ...   # the AI reads this
    overnight_proxy: NQ=F        # optional: something that trades overnight
```

- **Remove an ETF:** delete its block. Its history stays in the log.
- **Add an ETF in an existing theme** (e.g. `SMH` → `semiconductors`): add a block. Done.
- **Add an ETF in a new theme** (e.g. `UCO`, 2x crude oil): add a block with `group: crude_oil`
  **and** a `crude_oil:` entry under `groups` with `news_tickers`, `news_focus`,
  `sentiment_sources`, `news_rules`, `sentiment_rules` (copy an existing group and adapt it).
- Each extra group adds one AI call per run (see section 8).

### Change email recipients

Update the `EMAIL_TO` secret (it wins), or — in a private repository — list addresses under
`email.to`. Turn emails off with `email.enabled: false`.

### Change the schedule

Times are set in two places: the windows in `config.yaml` (`schedule.am_window`,
`schedule.pm_window`, US Eastern) and the cron lines in
[`.github/workflows/predictor.yml`](.github/workflows/predictor.yml) (UTC). Two cron lines per
run cover both daylight-saving and standard time; the agent ignores the one outside the window.

### Tuning knobs

| Setting | Default | Effect |
|---------|---------|--------|
| `accuracy.target` | 0.80 | Hit rate below which the strategy is rewritten |
| `accuracy.rolling_window` | 20 | Recent scored predictions counted |
| `accuracy.min_validated` | 5 | Scores needed before self-improvement starts |
| `accuracy.stale_minutes` | 90 | Older last trade = market closed, ETF skipped |
| `llm.search_models` / `reasoning_models` | gemini-2.5-flash, -flash-lite | Tried in order; put whichever AI Studio shows as free first |
| `llm.seconds_between_calls` | 6 | Pacing to stay under free per-minute limits |

---

## 6. Operating the agent

### 6.1 The email

Subject: `[Price Predictor] Thu Oct 8 6 AM run: SOXL 39.74-45.39; SOXS …`

One row per ETF:

| ETF | Previous prediction | Current price | Current prediction (next 12 h) | Reasoning |
|-----|--------------------|---------------|-------------------------------|-----------|
| SOXL | Made Wed 6 PM at 41.37: 39.74–45.39 (mid 42.47, up). **Result: HIT**, actual 43.00 | 43.00 (source, time) | 41.30–47.18 (mid 44.14), up, confidence 0.60 · rolling accuracy | the news/sentiment that drove it |

Below the table: strategy changes made this run and any problems (e.g. a research call that
failed). If a run crashes you get a short **run FAILED** email with a link to the log.
First emails from a new sender sometimes land in spam — mark them "not spam" once.

### 6.2 The log

`data/predictions.csv` — one row per ETF per run. Open it on GitHub, or **Download raw file**
and open in LibreOffice Calc / Excel.

| Column | Meaning |
|--------|---------|
| `slot_id`, `ticker`, `session` | e.g. `2026-10-08-AM`, `SOXL`, `AM` |
| `price`, `low`, `high`, `mid`, `direction`, `confidence` | the forecast |
| `news_score`, `sentiment_score`, `news_summary`, `sentiment_summary`, `reasoning` | why |
| `strategy_version` | which research strategy produced it |
| `status` | `open` (waiting), `validated`, `expired` (a run was missed), `test` |
| `actual`, `hit`, `direction_ok`, `error_pct`, `validated_at` | the score |

Useful checks: filter `status = validated`, then average `hit` per `ticker` (accuracy), average
`direction_ok` (direction accuracy), and compare by `strategy_version`.

### 6.3 Strategy files

`data/strategy/<group>.json` holds the research plan the agent actually uses, per-ETF
calibration (`width_multiplier`, `llm_shift_cap`) and a `changelog` of every rewrite with the
accuracy that triggered it. To start a group fresh, edit that group in `config.yaml` (the agent
re-seeds from it, keeping calibration and changelog) or delete the JSON file.

### 6.4 Manual runs

*Actions → Price predictor → Run workflow.* Without the test box ticked it behaves like a
scheduled run (so outside the windows it just exits). With the box ticked it runs now on any
day; results are marked `test`, are not scored, and do not affect accuracy.

### 6.5 Optional: exact-time runs with cron-job.org

1. GitHub → your picture → *Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Generate new token.* Repository access: only
   `price-predictor-agent`. Permission: **Actions: Read and write**. Copy the token.
2. At [cron-job.org](https://cron-job.org) (free) create a job:
   ```
   URL:      https://api.github.com/repos/rajitha991/price-predictor-agent/actions/workflows/predictor.yml/dispatches
   Method:   POST
   Headers:  Authorization: Bearer YOUR_TOKEN
             Accept: application/vnd.github+json
   Body:     {"ref":"main"}
   Schedule: 06:00 and 18:00, Mon-Fri, time zone America/Toronto
   ```
3. Use **Test run** there and check that a run appears in the Actions tab. The GitHub schedule
   stays as a backup; whichever starts second sees the slot is done and exits.

### 6.6 Holidays, missed runs, weekends

- US market holidays: no fresh trades → every ETF is skipped, no email.
- A prediction whose check-time passes by more than 4 hours (missed run, holiday) becomes
  `expired` and is never scored against the wrong time.
- Friday 6 PM predictions are scored at Monday 6 AM.

### 6.7 Keep-alive

GitHub pauses schedules in **public** repositories after 60 days without commits. The agent
commits its log every run, so this only matters if runs stop for two months; re-enable under
*Actions → Price predictor → Enable workflow*.

---

## 7. How accuracy and self-improvement work

- **Hit:** the price at the next run (≈12 h later) is inside the predicted `low`–`high`.
- **Rolling accuracy:** hit rate over the last 20 scored predictions, **per ETF**.
- **Also tracked:** direction accuracy and average range width, so you can see whether the
  agent gets *sharper* or merely *wider*. Realistically expect direction accuracy around
  50–60%; the value of the research is in sizing and centring the range around events.

**When an ETF is below 80% (after ≥5 scores)**, before researching, the agent sends Gemini the
missed predictions together with the news and sentiment summaries and reasoning that produced
them, and asks it to diagnose what steps 2 and 3 missed. Gemini returns an updated strategy for
that research group: companies to watch, news focus areas, sentiment sources, weighting rules,
and per-ETF calibration. Guardrails stop it from "cheating" by widening ranges:
`width_multiplier` is clamped to 0.8–2.0 and the prompt forbids widening just to score hits;
`llm_shift_cap` is clamped to 0.2–0.8. Every change is versioned in the changelog and noted in
that run's email.

---

## 8. Free-tier budget

| Service | Per run | Per day (2 runs) | Free allowance (Oct 2026, changes without notice) |
|---------|---------|------------------|-----------------------------------------------|
| Gemini, web-search calls | 4 (one per group) | 8 | Search grounding is free on the Flash models; limits are per Google Cloud project |
| Gemini, reasoning calls | 1 (+1 per group being improved) | 2–10 | Flash / Flash-Lite are free |
| Finnhub | ~20 | ~40 | ~60 calls per minute |
| Alpha Vantage | 4 | 8 | 25 per day |
| GitHub Actions | ~3–5 min | ~10 min | Free for public repos; private repos get a monthly free-minutes allowance far above this |

On the free tier Google may use prompts to improve its products. The agent only sends public
market information — never put personal details into `config.yaml` descriptions or prompts.

---

## 9. Troubleshooting

| What you see | Likely cause | Fix |
|--------------|-------------|-----|
| Run log says "GEMINI_API_KEY is not set yet - skipping this run" | Secret missing or misnamed | Add `GEMINI_API_KEY` exactly (section 4) |
| `429` / `RESOURCE_EXHAUSTED` in the log | Gemini free limit hit | Agent retries and switches model; if it persists, check AI Studio limits, reorder `llm.search_models`, add `GROQ_API_KEY` |
| "email skipped: SMTP_USERNAME / SMTP_PASSWORD secrets or recipients missing" | Email secrets or `EMAIL_TO` missing | Add them (section 4) |
| `SMTPAuthenticationError` | Normal password used, or 2-Step Verification off | Create an **app password** and use that |
| "Outside the 6 AM / 6 PM windows" | The duplicate cron line, or a manual run without test mode | Normal. Tick **Test run now** for tests |
| "already done for all ETFs" | A second trigger for the same slot | Normal |
| "stale - market closed" | US market holiday | Normal |
| `price_source` = `web-search` | Yahoo blocked/empty and no Finnhub key | Add `FINNHUB_API_KEY` |
| Run fails at "Save log" with permission denied | Workflow can't write | Setup step 2 (Read and write permissions) |
| "config.yaml has problems" | Typo in config | Fix the line named in the message |
| No runs at all | Schedule paused or delayed | *Actions → Enable workflow*; add cron-job.org (6.5) |

---

## 10. Running on your own computer (optional)

Needs Python 3.10+ (any low-end PC is fine — the AI runs in Google's cloud).

```bash
git clone https://github.com/rajitha991/price-predictor-agent
cd price-predictor-agent
cp .env.example .env            # then edit .env and replace the PASTE_ values
FORCE_RUN=1 ./scripts/run_local.sh     # test run now
```

Windows: copy `.env.example` to `.env`, edit it in Notepad, then run `scripts\run_local.bat`
(the first run creates `.venv` and installs libraries). Schedule it with Task Scheduler:

```
schtasks /Create /TN "Price predictor AM" /TR "C:\path\to\price-predictor-agent\scripts\run_local.bat" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 06:00
schtasks /Create /TN "Price predictor PM" /TR "C:\path\to\price-predictor-agent\scripts\run_local.bat" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 18:00
```

Then in Task Scheduler → each task → *Conditions*: tick **Wake the computer to run this task**;
*Settings*: tick **Run task as soon as possible after a scheduled start is missed**.
Don't run both the local copy and GitHub Actions — they would keep separate logs.

---

## 11. Development and tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests simulate prices and AI replies (no network, no keys) and cover: config loading, the
`EMAIL_TO` override, placeholder handling, a full 6 AM → 6 PM cycle (predict, score, email),
self-improvement with its caps, holidays, time windows, and test runs. They also run on GitHub
whenever code or `config.yaml` changes (*Actions → Tests*).

---

## 12. Known limitations

- **Venue:** prices are the consolidated last trade across all exchanges, not NYSE Arca only
  (an Arca-only feed is paid data). NYSE Arca's planned 22-hour session (targeted for late
  2026) will flow through automatically once data providers carry it.
- **Data sources are free and unofficial** (Yahoo via `yfinance`); expect occasional gaps. The
  agent falls back to Finnhub, then to web search, and says so in `price_source`.
- **Timing:** GitHub schedules can run late; use cron-job.org (6.5) for exact times.
- **Free AI limits change.** If Google changes which models are free, update `llm.*_models`.
- **BTC** here is the *Grayscale Bitcoin Mini Trust ETF* (NYSE Arca: BTC), which trades only in
  US sessions. To forecast bitcoin itself, use `BTC-USD` (note: it trades 24/7, so the stale-price
  check will never skip it).
