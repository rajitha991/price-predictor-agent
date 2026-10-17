# Price Predictor Agent

A free, self-improving AI agent that forecasts a **12-hour price range** for a list of ETFs
twice every weekday, scores its own past forecasts, rewrites its research strategy when
accuracy drops, and emails a report after every run.

- **Runs:** 6 AM and 6 PM US Eastern **every day, weekends and market holidays included**, on
  GitHub Actions (free), plus manual ad-hoc runs any time.
- **ETFs:** set in [`config.yaml`](config.yaml). Currently SOXL, BOIL, USO, BTC, AGQ.
- **Brain:** Google Gemini (free tier from Google AI Studio), fed with evidence the agent
  gathers from free news and market-data feeds.
- **Cost:** $0. No server, and your computer can be off.

> **Not financial advice.** This is a forecasting experiment. Leveraged and inverse ETFs
> (SOXL, BOIL, AGQ) move fast and lose value over time; treat the output as a research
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
| Gate | Time check | **Scheduled runs** skip anything outside the 6 AM / 6 PM windows and ETFs already done this slot. **Ad-hoc (manual) runs** always predict. Both run on weekends and market holidays — see [6.6](#66-weekends-holidays-and-missed-runs). |
| 1 | **Price** | The most recent trade for each ETF from any session: Yahoo 1-minute bars plus Yahoo's pre-market, after-hours, extended and (if Yahoo provides it) overnight quote fields — the newest wins. Finnhub is the fallback. The email shows which session and time the price came from. |
| 0 | **Validate** | Scores every earlier prediction whose 12-hour target time has passed — scheduled or ad-hoc — against the **price at its target time** (from Yahoo's price history): hit/miss, direction right/wrong, error %. Computes rolling accuracy (last 20). |
| ↻ | **Self-improve** | If fewer than **60%** of an ETF's recent direction calls were right (after at least 5 scores), the AI reviews the wrong calls next to the news and sentiment it used and rewrites that research group's strategy for steps 2 and 3 (at most once a day per group). |
| 2 | **News** | Per research group the agent collects headlines from the past 12 h (Google News searches, Finnhub company and market news, Alpha Vantage) and what is scheduled in the next 12 h (economic calendar, earnings calendar). |
| 3 | **Sentiment** | Per research group it measures market indicators over the past 12 h and 24 h (futures, indices, VIX, Asian chip stocks, FX, yields, crypto), plus Alpha Vantage sentiment scores and the Crypto Fear & Greed index. One Gemini call per group then analyses all of this evidence (steps 2 and 3 together). |
| 4 | **Predict** | Builds a statistical 80% band from each ETF's own history, then one Gemini call shifts and scales every band (within caps) using the research and the overnight move of a proxy (futures/crypto). Logs everything. |
| ✉ | **Email** | Sends the report: ETF, previous prediction (and whether it hit), current price, current prediction, reasoning, accuracy. |

> The price is fetched *before* validation because the current price **is** the outcome of the
> previous prediction.

---

## 2. Architecture

```mermaid
flowchart TD
    subgraph Trigger
      C2[cron-job.org - recommended<br/>exactly 6:00 AM & 6:00 PM ET]
      C1[GitHub schedule - backup<br/>~8 attempts per window]
      C3[Manual 'Run workflow'<br/>ad-hoc run, any time]
    end
    C1 --> R
    C2 --> R
    C3 --> R
    R[python -m agent] --> CFG[config.yaml<br/>ETFs, groups, email, models]
    R --> P1[1. Prices<br/>Yahoo → Finnhub]
    P1 --> V[0. Validate previous prediction<br/>+ rolling accuracy per ETF]
    V -->|direction right below 60%| SI[Self-improve<br/>Gemini rewrites group strategy]
    V --> RS
    SI --> G[Gather evidence per group<br/>Google News, Finnhub, Alpha Vantage,<br/>economic + earnings calendars,<br/>market indicators, Fear & Greed]
    G --> RS[2+3. Gemini analyses news + sentiment]
    RS --> PR[4. Predict all ETFs<br/>statistical band + AI shift within caps]
    PR --> LOG[(data/predictions.csv<br/>data/strategy/*.json<br/>data/reports/latest.html)]
    PR --> EM[Email report<br/>SMTP: Gmail app password]
    LOG --> GIT[Committed back to this repository]
```

### Research groups

ETFs that share an underlying theme share one research call, which keeps the agent inside the
free quota and keeps related ETFs consistent (e.g. a bull and a bear fund on the same index
would always get opposite directions).

| Group | ETFs | Overnight proxy fed to the AI | Key drivers researched |
|-------|------|------------------------------|------------------------|
| `semiconductors` | SOXL (+3x) | Nasdaq-100 futures `NQ=F` | chip earnings, export controls, AI capex, macro, Asian chip stocks |
| `natural_gas` | BOIL (+2x) | Henry Hub futures `NG=F` | weather models, EIA storage report (Thu 10:30 ET), LNG terminals |
| `crude_oil` | USO (1x WTI crude) | WTI futures `CL=F` | OPEC+, API/EIA inventories (Tue 4:30 PM / Wed 10:30 AM ET), geopolitics, Brent, gasoline, dollar |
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
│   ├── gate.py                  ← 1-second pre-check used by the workflow (window + slot done?)
│   ├── sessions.py              ← market calendar: trading days, NYSE holidays, next session, last close
│   ├── config.py                ← loads config.yaml, validates it, reads secrets
│   ├── market.py                ← step 1 prices, statistical band, overnight proxy
│   ├── research.py              ← steps 2 + 3: gathers evidence from free feeds, Gemini analyses it
│   ├── evaluate.py              ← step 0 scoring, accuracy, self-improvement
│   ├── predict.py               ← step 4
│   ├── report.py                ← email (HTML + plain text), failure notice
│   ├── llm.py                   ← Gemini wrapper (+ optional Groq fallback), retries, pacing
│   ├── store.py                 ← CSV log and strategy files
│   └── log.py
├── data/                        ← created by the agent and committed after each run
│   ├── predictions.csv          ← every prediction and its score
│   ├── strategy/<group>.json    ← tuned research strategy + changelog per group
│   ├── reports/latest.html      ← copy of the last email
│   └── logs/latest.log          ← full log of the last run (which AI calls ran, how long they took)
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

- [x] **1. Keep the repository private.** The prediction log, strategy files and email
      recipients are committed here. (Done.)
- [ ] **2. Allow the agent to save its log.** *Settings → Actions → General → Workflow
      permissions →* **Read and write permissions** *→ Save.*
- [ ] **3. Create the keys** (section 4) and add each one under
      *Settings → Secrets and variables → Actions → New repository secret.*
- [x] **4. First run.** *Actions → Price predictor → Run workflow → Run workflow.* After a few
      minutes the run summary shows the predictions, `data/` is updated in the repository and
      the email arrives. Manual runs are real ad-hoc runs (see 6.4). (Done.)
- [ ] **5. On-time trigger (recommended).** GitHub's built-in scheduler is best-effort and
      often starts late or skips runs, especially on new repositories. A free cron-job.org job
      starts the agent at exactly 6:00 AM and 6:00 PM. See [section 6.5](#65-exact-time-runs-with-cron-joborg-recommended).

That's it — from the next weekday the schedule runs on its own.

---

## 4. Keys and secrets

Keys are **never** stored in files in this repository. On GitHub they live in
*Settings → Secrets and variables → Actions → Repository secrets*. Names must match exactly.

| Secret name | Required? | What it is | Where to get it (free) |
|-------------|-----------|-----------|------------------------|
| `GEMINI_API_KEY` | **Required** | The AI brain (research + prediction) | [aistudio.google.com](https://aistudio.google.com) → **Get API key** → **Create API key**. Do **not** add billing — without billing you can never be charged. The agent picks a model your key can use from `llm.models`. |
| `SMTP_USERNAME` | Required for email | The email address that **sends** the report | Use a Gmail account you own. |
| `SMTP_PASSWORD` | Required for email | An **app password** for that account (not its normal password) | Turn on 2-Step Verification, then create one at [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) (name it "Price predictor"). Paste the 16 characters without spaces. |
| `EMAIL_TO` | Optional | Overrides the recipients in `config.yaml`, comma-separated | — |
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
  `news_queries`, `market_indicators`, `news_rules`, `sentiment_rules` (copy an existing group and adapt it).
- Each extra group adds one AI call per run (see section 8).

### Change email recipients

Edit the list under `email.to` in `config.yaml` (one address per line). A secret named
`EMAIL_TO` (comma-separated) overrides the list if set. Turn emails off with
`email.enabled: false`.

### Change the schedule

Three places, all US Eastern unless noted:
1. **cron-job.org** (section 6.5) — the exact times the agent is started.
2. `schedule.am_window` / `schedule.pm_window` in `config.yaml` — the agent only predicts
   inside these windows (default 5:40–8:59 AM and 5:40–7:55 PM).
3. The backup `cron:` lines in [`.github/workflows/predictor.yml`](.github/workflows/predictor.yml)
   (UTC) — several attempts at :22 and :52 across each window, covering both daylight-saving and
   standard time. The first attempt inside the window does the work; the rest stop within
   seconds at the "Check window" step (`agent/gate.py`).

### Tuning knobs

| Setting | Default | Effect |
|---------|---------|--------|
| `accuracy.direction_target` | 0.60 | Share of correct direction calls below which the research strategy is rewritten |
| `accuracy.target` | 0.80 | Range hit-rate reference, shown in the email only |
| `accuracy.rolling_window` | 20 | Recent scored predictions counted |
| `accuracy.min_validated` | 5 | Scores needed before self-improvement starts |
| `schedule.run_on_closed_days` | true | Predict on weekends and market holidays too (forecasting the next session). `false` = skip closed days |
| `market_holidays` | NYSE 2026–2027 | Full-day closures; add new years when NYSE publishes them |
| `llm.models` | gemini-3.8-flash, 3.7-flash, 3.5-flash-lite, 3.1-flash-lite, flash-latest | Tried in order; models your key can't use are skipped automatically |
| `groups.<name>.news_queries` | per group | Google News searches the agent runs (self-improvement edits these) |
| `groups.<name>.market_indicators` | per group | Yahoo symbols measured for sentiment (self-improvement edits these) |
| `llm.seconds_between_calls` | 6 | Pacing to stay under free per-minute limits |
| `llm.thinking_level` | low | How long Gemini "thinks" per answer: `low` is fastest; `medium`/`high` reason more but are much slower |
| `llm.request_timeout_seconds` | 120 | Give up on a single AI call after this long and try the next model |
| `llm.run_time_budget_minutes` | 18 | After this, stop asking the AI and finish with statistical ranges (GitHub kills jobs at 30 min, losing the log and email) |

---

## 6. Operating the agent

### 6.1 The email

Subject: `[Price Predictor] Thu Oct 8 6 AM run: SOXL 39.74-45.39; BOIL …`

One row per ETF:

| ETF | Previous prediction accuracy | Current price | Current prediction (to forecast time) | Expected move | Reasoning |
|-----|-----------------------------|---------------|-------------------------------|---------------|-----------|
| SOXL | **73% Direction right** (bold green; **0% Direction wrong** in bold red) — predicted +2.66%, actual +1.94% · range hit | 43.00 (session, time) | 41.30–47.18 (mid 44.14), up, confidence 0.60 · rolling accuracy | **+2.65%** (bold green; bold red when negative) | the news/sentiment that drove it |

**Previous prediction accuracy** = the 0–100% score of the most recent scored prediction for
that ETF: **Direction wrong** scores 0%; when the direction was right, the score shows how close
the size of the move was (section 7). If its target time hasn't arrived yet it shows *Pending (due …)*.

**Expected move** = predicted mid ÷ current price − 1, shown with its sign.

Below the table: strategy changes made this run and any problems (e.g. a research call that
failed). If a run crashes you get a short **run FAILED** email with a link to the log.
First emails from a new sender sometimes land in spam — mark them "not spam" once.
At the bottom, a **Diagnostics** line shows run time, which AI model answered, how long the
answers took and any failed attempts — the first place to look if a run is slow or the
reasoning says "statistical band only".

### 6.2 The log

`data/predictions.csv` — one row per ETF per run. Open it on GitHub, or **Download raw file**
and open in LibreOffice Calc / Excel.

| Column | Meaning |
|--------|---------|
| `slot_id`, `ticker`, `session` | e.g. `2026-10-08-AM`, `SOXL`, `AM` |
| `price`, `low`, `high`, `mid`, `direction`, `confidence` | the forecast |
| `news_score`, `sentiment_score`, `news_summary`, `sentiment_summary`, `reasoning` | why |
| `strategy_version` | which research strategy produced it |
| `session` | `AM`, `PM` (scheduled) or `ADHOC` (manual) |
| `status` | `open` (waiting for its target time), `validated`, `expired` (no price history at the target time), `test` (old test rows from setup day, never scored) |
| `actual_time` | the time of the trade used to score it (at or just before the target time) |
| `score`, `direction_ok` | 0–100% accuracy score and whether the direction was right (section 7) |
| `predicted_move_pct`, `actual_move_pct` | predicted and actual % move from the price at prediction time |
| `actual`, `hit`, `direction_ok`, `error_pct`, `validated_at` | the score |

Useful checks: filter `status = validated`, then average `hit` per `ticker` (accuracy), average
`direction_ok` (direction accuracy), and compare by `strategy_version`.

### 6.3 Strategy files

`data/strategy/<group>.json` holds the research plan the agent actually uses, per-ETF
calibration (`width_multiplier`, `llm_shift_cap`) and a `changelog` of every rewrite with the
accuracy that triggered it. To start a group fresh, edit that group in `config.yaml` (the agent
re-seeds from it, keeping calibration and changelog) or delete the JSON file.

### 6.4 Manual runs

*Actions → Price predictor → Run workflow → Run workflow.* This is a **real ad-hoc run** at any
time of day (or weekend):

- It uses the latest trade Yahoo has (after-hours in the evening, pre-market in the morning,
  the last close on a weekend) and says which in the email.
- It predicts 12 hours ahead (or, if nothing trades then — weekend, holiday or the 8 PM–4 AM gap —
  the next session at 6:00 AM; see 6.6),
  logs it with a slot like `2026-10-08-2020-ADHOC`, emails it, and it is **scored and
  counted in accuracy** like the scheduled runs. You can run it as often as you like.
- It does not replace the 6 AM / 6 PM runs; those still happen.

Options on the Run workflow form:
- **mode** — `adhoc` (default) as above; `scheduled` behaves exactly like the 6 AM / 6 PM run
  (outside the windows it just stops). The cron-job.org trigger uses `scheduled`.
- **Send the email report** — untick to run without emailing everyone. The report is still
  saved to `data/reports/latest.html` and shown in the run summary.

### 6.5 Exact-time runs with cron-job.org (recommended)

GitHub's scheduler treats schedules as best-effort, so runs can be late or skipped. cron-job.org
(free) can start the workflow at an exact time instead. Setup takes about 10 minutes.

**A. Create a GitHub token that can only start this workflow**
1. GitHub → your profile picture → *Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Generate new token*.
2. Name: `cron-job price predictor`. Expiration: the longest offered (set a reminder to renew).
3. *Repository access → Only select repositories →* `price-predictor-agent`.
4. *Permissions → Repository permissions → Actions →* **Read and write**. (Metadata: Read-only is
   added automatically.) Nothing else.
5. *Generate token* and copy it (starts with `github_pat_`). It is shown only once.

**B. Create the two cron jobs**
1. Sign up at [cron-job.org](https://cron-job.org) (free) and confirm your email.
2. *Settings*: set your time zone to **America/Toronto** (same clock as New York).
3. *Create cronjob*:
   - **Title:** `Price predictor 6 AM`
   - **URL:** `https://api.github.com/repos/rajitha991/price-predictor-agent/actions/workflows/predictor.yml/dispatches`
   - **Execution schedule:** *Custom* → minutes `0`, hours `6`, **every day**
     (or the crontab expression `0 6 * * *`).
   - **Advanced** tab:
     - **Request method:** `POST`
     - **Headers:** add `Authorization` = `Bearer github_pat_...` (your token),
       `Accept` = `application/vnd.github+json`, and `User-Agent` = `cron-job.org`
     - **Request body:** `{"ref":"main","inputs":{"mode":"scheduled"}}`
   - Save.
4. Use the job's **Test run**: a response of **204 No Content** means it worked, and a new run
   appears under *Actions → Price predictor* (outside the windows it will just stop at the gate).
5. Clone the job (*⋮ → Clone*), rename it `Price predictor 6 PM`, set hours to `18`, and save.

The GitHub schedule stays as a backup: whichever trigger starts second sees the slot is done and
stops within seconds. If the token expires, the cron-job.org history shows `401`; create a new
token and paste it into both jobs.

### 6.6 Weekends, holidays and missed runs

The agent predicts **every day**, so world events while the market is closed are reflected
before the next open:

- **Forecast target.** If 12 hours ahead falls on a weekend, an NYSE holiday (`market_holidays`
  in `config.yaml`) or the overnight gap before 4:00 AM, the forecast is for the price at the **next session, 6:00 AM ET on the next
  trading day** (e.g. Friday 6 PM, Saturday and Sunday runs all forecast Monday 6 AM; the
  Thanksgiving-day runs forecast Friday 6 AM). Each weekend run refreshes that forecast with the
  latest news.
- **Prices.** ETFs don't trade while closed, so the price is the last trade before the close
  (shown with its time). The overnight proxies (futures, BTC-USD) and market indicators keep
  moving and are fed to the AI.
- **News look-back** extends from 12 hours to everything since the last close (up to 72 hours),
  so Saturday/Sunday events are included. Upcoming events up to the forecast time are included.
- **The email** shows an orange **Market closed** (or **Market closure ahead** on Friday
  evening) note explaining this.
- **Band.** The statistical range uses the history of moves from the last trade to the next
  session (which includes past weekend gaps).
- To go back to weekdays only, set `schedule.run_on_closed_days: false`.
- Predictions are scored against the price **at their target time** (the last trade at or up to
  90 minutes before it; if the market was closed then, the first trade after it), so a missed
  run never causes a wrong score — the next run of any kind scores everything that is due.
- A prediction with no price history around its target for 4 days is `expired`.

### 6.7 Keep-alive

GitHub pauses scheduled workflows in *public* repositories after 60 days without activity. This
repository is private, and the agent commits its log every run anyway. If runs ever stop,
re-enable under *Actions → Price predictor → Enable workflow*.

---

## 7. How accuracy and self-improvement work

- **Hit:** the price at the prediction's target time (12 h after it was made) is inside the
  predicted `low`–`high`. Scheduled and ad-hoc predictions count the same.
- **Accuracy score (0–100%)** for each scored prediction, in two steps:
  1. **Direction.** The predicted move is the predicted mid minus the price when the prediction
     was made (the *Expected move* in the email). If the price actually moved the other way, or
     didn't move, the score is **0%** — no credit for being close.
  2. **Size of the move** (only when the direction was right): smaller move ÷ larger move.
     **100%** = exactly the predicted move; **50%** = half or double it.
  - Example: price 40, predicted mid 42 (+5%). Actual 42 → 100%; 41.5 (+3.75%) → 75%;
    41 or 44 → 50%; 39 or 40 → 0% (direction wrong).
  Saved in the `score` column (with `direction_ok`, `predicted_move_pct`, `actual_move_pct`);
  every run re-applies the current rule to older rows so the history stays comparable.
- **Direction accuracy:** share of the last 20 scored predictions per ETF whose direction was
  right. **This drives self-improvement** (target 60%; `accuracy.direction_target`). A coin
  flip scores about 50%, so sustained results above 60% would mean the research is adding value.
- **Also tracked:** average accuracy score, range hit rate and average range width.

**When an ETF's direction accuracy is below 60% (after ≥5 scores) and new predictions were just
scored** (at most once a day per research group), before researching, the agent sends the AI the
predictions whose **direction was wrong** — with the news and sentiment summaries and reasoning
that produced them — plus a few recent correct calls for contrast, and asks it to diagnose why
steps 2 and 3 pointed the wrong way. It returns an updated strategy for that research group: the
news searches it runs, companies to watch, market indicators it measures, which signals should
decide direction, and per-ETF calibration. `llm_shift_cap` (0.2–0.8) controls how far the analysis
may move the forecast away from the statistical baseline — the main lever for direction;
`width_multiplier` (0.8–2.0) only sets range width. Every change is versioned in the changelog and noted in
that run's email.

---

## 8. Free-tier budget

| Service | Per run | Per day (2 runs) | Free allowance (Oct 2026, changes without notice) |
|---------|---------|------------------|-----------------------------------------------|
| Gemini calls | 5 (one per group + one prediction) +1 per group being improved | 10–18 | Flash / Flash-Lite models are free; limits are per model and per project (see AI Studio) |
| Google News RSS, economic calendar, Fear & Greed | ~15 requests | ~30 | Free, no key |
| Finnhub | ~20 | ~40 | ~60 calls per minute |
| Alpha Vantage | 4 | 8 | 25 per day |
| GitHub Actions | ~3–15 min, plus ~1 min for each backup attempt that stops at the gate | ~30 min (~600 min/month) | Private repos on GitHub Free include 2,000 minutes/month |

On the free tier Google may use prompts to improve its products. The agent only sends public
market information — never put personal details into `config.yaml` descriptions or prompts.

---

## 9. Troubleshooting

| What you see | Likely cause | Fix |
|--------------|-------------|-----|
| Run log says "GEMINI_API_KEY is not set yet - skipping this run" | Secret missing or misnamed | Add `GEMINI_API_KEY` exactly (section 4) |
| `429` / `RESOURCE_EXHAUSTED` in the log | Gemini free limit hit | Agent retries and switches model; if it persists, check AI Studio limits, reorder `llm.models`, add `GROQ_API_KEY` |
| "email skipped: SMTP_USERNAME / SMTP_PASSWORD secrets or recipients missing" | Email secrets missing, or `email.to` empty | Add the secrets (section 4) / recipients (section 5) |
| `SMTPAuthenticationError` | Normal password used, or 2-Step Verification off | Create an **app password** and use that |
| Many runs that stop after "Check window" | Backup schedule attempts outside the window or after the slot is done | Normal |
| "already done for all ETFs" | A second trigger for the same slot | Normal |
| `price_source` = `finnhub` | Yahoo blocked or empty this run | Normal fallback |
| "model ... is no longer available to new users" (404) | Google retired that model for new keys | The agent skips it automatically; if *all* fail, put the model [Google recommends](https://ai.google.dev/gemini-api/docs/models) first in `llm.models` |
| Run shows **cancelled** / "exceeded the maximum execution time" | AI answering extremely slowly (Google overloaded) | Fixed by the per-call timeout and run budget above; check `data/logs/latest.log` for which calls were slow |
| Reasoning says "statistical band only" / "AI prediction step failed" in Problems | All Gemini models overloaded, or a model returned unreadable JSON three times | The agent now uses JSON mode, repairs small JSON slips, re-asks up to 3 times, and retries an overloaded model after 2 minutes. If it persists, add `GROQ_API_KEY` (backup: `openai/gpt-oss-120b`) |
| "no headlines could be fetched" | A news feed blocked or down | Usually temporary; the AI still uses market indicators |
| Run fails at "Save log" with permission denied | Workflow can't write | Setup step 2 (Read and write permissions) |
| "config.yaml has problems" | Typo in config | Fix the line named in the message |
| No scheduled run happened | GitHub's scheduler skipped or delayed it (common, especially for new repositories) | Set up cron-job.org (6.5); check *Actions → Price predictor* is enabled |

---

## 10. Running on your own computer (optional)

Needs Python 3.10+ (any low-end PC is fine — the AI runs in Google's cloud).

```bash
git clone https://github.com/rajitha991/price-predictor-agent
cd price-predictor-agent
cp .env.example .env            # then edit .env and replace the PASTE_ values
RUN_MODE=adhoc ./scripts/run_local.sh  # ad-hoc run now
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
self-improvement with its caps, weekend and holiday runs, the market calendar, time windows,
ad-hoc runs,
scoring at the target time, the schedule's coverage of EDT/EST, and the workflow gate. They also run on GitHub
whenever code or `config.yaml` changes (*Actions → Tests*).

---

## 12. Known limitations

- **Venue:** prices are the consolidated last trade across all exchanges, not NYSE Arca only
  (an Arca-only feed is paid data). NYSE Arca's planned 22-hour session (targeted for late
  2026) will flow through automatically once data providers carry it.
- **Data sources are free and unofficial** (Yahoo via `yfinance`); expect occasional gaps. The
  agent falls back to Finnhub and says so in `price_source`.
- **No live web search.** Google Search grounding is not free for the current Gemini models, so the
  agent reads specific free feeds instead. News that none of the feeds or Google News searches
  carry will be missed; self-improvement adjusts the searches over time. If your project ever
  has grounding, set `llm.google_search_grounding: true`.
- **Timing:** GitHub's own schedule is best-effort (late or skipped runs are normal); cron-job.org
  (6.5) gives exact times, and the GitHub schedule stays as a backup.
- **Free AI limits change.** If Google changes which models are free, update `llm.*_models`.
- **BTC** here is the *Grayscale Bitcoin Mini Trust ETF* (NYSE Arca: BTC), which trades only in
  US sessions. To forecast bitcoin itself, use `BTC-USD` (it trades 24/7).
