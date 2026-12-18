# Offerpath

[![CI](https://github.com/FarahAuliaKirana/offerpath/actions/workflows/ci.yml/badge.svg)](https://github.com/FarahAuliaKirana/offerpath/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Postgres | SQLite](https://img.shields.io/badge/db-Postgres%20%7C%20SQLite-336791)
![Docker Compose](https://img.shields.io/badge/deploy-Docker%20Compose-2496ED)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Explainable job intelligence for internship hunting.** Offerpath collects openings from
eight channels, ranks them with a transparent scoring model, and tracks every
application through the hiring funnel. Each ranking decision is measured against
blind-labelled ground truth.

I built it to run my own search for AI and backend internships around Jakarta, Bekasi,
Cikarang and Bandung. Everything role-specific lives in a **profile**, so it works just as
well for data analysts, software engineers or designers.

![Offerpath dashboard: ranked openings with a per-component score breakdown](docs/dashboard.jpg)

## Results at a glance

Every number below comes from a held-out test set of 110 blind labels, or from mutation
testing. Labels were collected after the rules were frozen.
[Full write-up →](docs/evaluation.md)

| Question | Result |
|---|---|
| Does the ranker put the right jobs on top? | **NDCG@10 0.985**, AUC 1.00 on the test set. TF-IDF scores 0.38 and newest-first 0.00. |
| What fixed the first version? | Treating location as a **multiplicative gate** instead of a weighted feature. Dev NDCG went from 0.26 to 0.85. ([Finding 1](docs/evaluation.md#finding-1-location-is-a-gate-not-a-feature)) |
| Can the weights be learned instead of hand-tuned? | Monotone pairwise LTR reaches **0.982** vs 0.916 for the current hand-tuned rules (CV profile, pay level included), a gain of +0.076 (95% CI −0.067 to +0.248). Promising, not yet significant. ([Finding 2](docs/evaluation.md#finding-2-learned-weights-beat-hand-tuned-ones-but-only-for-what-the-labels-measure)) |
| Do CV embeddings help? | **No.** Test NDCG went from 0.916 to 0.914, because relevance here hinges on location and seniority. Embeddings are kept for explanation only. ([Finding 3](docs/evaluation.md#finding-3-semantic-cv-matching-doesnt-improve-the-ranking-a-negative-result)) |
| Can it merge reposts without hiding real openings? | Fuzzy dedupe merges **64%** of the duplicate pairs (88% when 6 borderline pairs are left out) with **no false merges** on a held-out set. A title-overlap rule catches them all but is wrong half the time. ([Finding 4](docs/evaluation.md#finding-4-dedupe-has-to-be-precise-before-it-is-complete)) |
| Can generated cover letters invent facts? | The guardrail catches **97–100%** of injected fabrications with **0%** false alarms. ([Cover letters](docs/cover-letters.md)) |

## What it does

- **Collects jobs from 8 channels:**
  - LinkedIn, Indeed and Google Jobs (via [JobSpy](https://github.com/speedyapply/JobSpy)).
  - Kalibrr, Glints and Dealls, the main Indonesian job platforms.
  - Company career pages through the official Greenhouse, Lever, Ashby and SmartRecruiters APIs.
  - Instagram, X, Telegram and WhatsApp posts, pasted in and parsed by Gemini.
  - The same opening seen on two sites becomes one record, including near-identical
    reposts ("Intern" vs "Internship", "South Jakarta" vs "Jakarta Selatan").
- **Ranks them explainably.** Each score is a sum of seven weighted components with a
  one-line reason each, gated by location. Weights, keywords and company tiers all live
  in one YAML file.
- **Builds a search profile from a CV.** Gemini returns a structured profile (target roles,
  skills, search queries). There is a deterministic fallback without an API key, and
  personal data never leaves the gitignored `data/` folder.
- **Tracks applications** from "saved" to "offer" on an append-only event log. It suggests
  next steps, flags applications silent for 14 days, and shows funnel analytics.
- **Drafts grounded cover letters.** Every claim must come from the CV, and an audit
  rejects invented skills, numbers or company names.
- **Sends a daily Telegram digest** of new grade-A openings that are reachable from home.
- **Runs anywhere.** It runs as a Streamlit dashboard, a FastAPI service or a CLI, on
  SQLite or Postgres. Docker Compose adds a daily scheduler, and CI tests both databases.

## How ranking works

```
total = role_fit
      + (internship + location + paid + company) × relevance
      + skill_match + goal_bonus

relevance = 0.5 + 0.5 × role_fit_fraction

final = total × location_gate × penalties
```

| Location gate | Multiplier |
|---|---|
| Target area or remote from Indonesia | ×1.0 |
| Not stated | ×0.85 |
| Elsewhere in Indonesia | ×0.5 |
| Remote, based abroad | ×0.45 |
| Abroad, on-site | ×0.3 |

| Component | Max | Signal |
|---|---|---|
| Role fit | 30 | AI / ML / data keywords in the title (full points) or the description (half points). Sales, ops and other non-tech titles score 0 even if they say "AI". |
| Location | 20 | Bekasi/Cikarang > Jakarta > Remote > Karawang > Greater Jakarta > Bandung |
| Pay | 20 | The stated amount is parsed into rupiah per month (ranges, "5–7 juta", "Rp 2.500.000", per-day and per-year pay) and mapped onto Jakarta internship bands: ~1 jt → 0.5, 3 jt → 0.75, 5 jt → 0.9, 8 jt+ → full. Paid with no amount = 0.7. Not stated = 0.4, because most listings never say. "Unpaid" = 0. |
| Company | 15 | Tier 1 (big tech, global AI labs, unicorns, banks) or tier 2 (promising AI startups). Names match on word boundaries, so "EY" never matches "Money". |
| Internship | 10 | intern / magang / MBKM / graduate program |
| Skill match | 10 | Overlap with my own skill list (4 or more matches = full) |
| Career goal | +10 | Defined per profile. For AI/ML it's the "Silicon Valley runway": LLM/GenAI stack, production/MLOps, global team, research, English-speaking work. |

The **relevance multiplier** is the key design choice: a non-AI internship at a big
company next door must never outrank an ML internship slightly further away. The
**location gate** is the second one: a perfect role abroad is still a job the user can't
take. Penalties multiply senior titles by 0.4 and non-internships by 0.9.

## Evaluation

A ranking you can't measure is just an opinion. `evaluate.py` scores every ranker
against my own relevance labels:

- **Labels.** Graded relevance (0/1/2) per profile, given in a blind queue that hides the
  score. The queue is stratified across score quintiles, so it isn't only the top of the
  current ranking.
- **Dev/test split.** The first 150 labels formed the dev set and were then frozen. Only
  results on the 110 later labels count.
- **Baselines.** Role-match only, TF-IDF, Gemini embeddings, local CV embeddings,
  newest-first and random.
- **Metrics.** NDCG@10 with a bootstrap 95% CI, precision@10 and ROC AUC. Two rankers
  are compared with a paired bootstrap.
- **Ablation.** Each component is switched off in turn. Every run is stored, so a config
  change that hurts ranking quality shows up as a regression.

Held-out test set (110 jobs, 11 relevant), scored with the rules as committed in `a469121`:

| Ranker | NDCG@10 (95% CI) | Precision@10 | ROC AUC |
|---|---|---|---|
| **Rules v2 (location-gated)** | **0.985** (0.85–1.00) | **1.00** | **1.00** |
| Role match only | 0.903 (0.67–0.99) | 0.90 | 0.98 |
| Rules v1 (additive) | 0.584 (0.17–0.84) | 0.50 | 0.92 |
| TF-IDF | 0.384 (0.13–0.69) | 0.60 | 0.95 |
| Random | 0.090 | 0.11 | 0.50 |
| Newest first | 0.000 | 0.00 | 0.44 |

Three findings came out of the labels:

1. **Location is a gate, not a feature.** In v1, role, company and career-goal points
   out-added a poor location score, and 9 of the top 12 jobs were abroad. Making location a
   multiplier fixed it. Before the fix, ablation made the other components look harmful,
   because they were lifting jobs the user can't take.
2. **Learned weights help, but only for what the labels measure.** The first
   unconstrained fit learned *negative* weights for pay and company tier, an artefact of
   a small sample. Monotone sign constraints fixed that and also cross-validated better.
   The learned model gives zero weight to pay and company because relevance labels carry
   no evidence about them. So the hand-tuned rules stay live, and the learned model is
   evaluated beside them.
3. **Semantic CV matching is a negative result.** A local multilingual embedding model
   ranks Databricks, Palantir and OpenAI roles abroad as the most CV-similar jobs. All of
   them were labelled 0. Relevant and irrelevant jobs average 0.377 vs 0.364 cosine
   similarity.

**Limitations:**
- These are one person's labels with 11 test positives, so the intervals are wide.
- Many negatives are easy, foreign roles. The hard problem is ordering *local* AI jobs.
- Details, tables and reproduction commands are in [docs/evaluation.md](docs/evaluation.md).

```bash
uv run offerpath label export labels.csv -n 150   # fill the label column in Excel
uv run offerpath label import labels.csv
uv run offerpath label freeze                      # close the dev set; new labels = test set
uv run offerpath eval --split test                 # markdown table, ready for this README
```

## Cover letters that can't make things up

The CV is split into citable evidence items. The items closest to the job post are
retrieved, and the draft must cite one after every claim. Every draft is then audited,
whether Gemini or the template wrote it:
- every technology must be in the CV;
- every number must be in the CV or the job post;
- no other company may be named;
- the target company must be named.

Mutation testing injects one failure of each kind into letters for 60 jobs:

| Injected failure | Caught |
|---|---|
| Skill not in the CV | 100% |
| Changed or invented number | 97% |
| Another company's name | 100% |
| Target company missing | 100% |
| **False alarms on the clean letters** | **0%** |

The check is lexical. It catches fabricated facts, not exaggerated framing, so a human
still reads each letter before it is sent. [Design and failure analysis →](docs/cover-letters.md)

## Duplicate listings

Job boards repost the same opening under slightly different titles and city spellings:
"Data Scientist Intern – KYC" next to "GoTo Financial – Data Scientist Intern – KYC", or
one Bangkok-based Agoda req listed under both Jakarta and Bandung. `dedupe.py` merges
those, and a wrong merge is treated as the worse error: it hides a real opening.

Two records count as the same opening when they share a company, a work city and a
normalised title. Normalisation unifies intern/internship/magang, drops "#2", work modes,
city names and business-unit prefixes, and allows one typo. Seniority, team and stack words
always keep two records apart.

On 140 labeled pairs of Indonesian jobs (every same-company pair with similar titles, plus
a random sample of less similar ones), with the rules tuned on dev only:

| Test set (70 pairs, 11 duplicates) | Precision | Recall | F1 |
|---|---|---|---|
| **Fuzzy dedupe** | **1.00** | **0.64** | **0.78** |
| Title overlap ≥ 0.6 | 0.48 | 1.00 | 0.65 |
| Title overlap ≥ 0.6 + same city | 0.42 | 0.45 | 0.43 |
| Exact fingerprint (before) | – | 0.00 | – |

The misses are synonyms the rules don't know ("Go/Golang", "SDET"). How the labels were made
and corrected is in [docs/evaluation.md](docs/evaluation.md#finding-4-dedupe-has-to-be-precise-before-it-is-complete).

```bash
uv run offerpath dedupe scan            # list duplicates already stored; --apply merges them
uv run offerpath dedupe export pairs.csv
uv run offerpath dedupe eval pairs.csv --split test --errors
```

## Architecture

```
 LinkedIn · Indeed · Google ──┐
 Kalibrr · Glints · Dealls ───┤   sources/*        one module per platform,
 Greenhouse · Lever · Ashby ──┤
 SmartRecruiters ────────────┤   (curl_cffi)      a failing source is skipped
 Social posts ─▶ Gemini ──────┘
                                     │
                                     ▼
                         Job model + fingerprint          dedupe across sources
                                     │
                                     ▼
                         Scoring engine (YAML rules)      score + reason per component
                                     │
                                     ▼
     SQLite or Postgres: jobs · applications · events · labels · eval runs
                                     │
                     pipeline.py (service layer)
                ┌────────────────────┼──────────────────────┐
                ▼                    ▼                      ▼
        FastAPI REST API      Streamlit dashboard      CLI (cron / Task Scheduler)
```

```
src/offerpath/
  models.py         Job dataclass, dedupe fingerprint, application stages
  config.py         base.yaml + active profile (deep merge), .env loading
  cv_profile.py     CV → text → CVProfile (Gemini schema / heuristic) → profile YAML
  evaluate.py       labeling queue, rankers, NDCG / precision / AUC, bootstrap CI, ablation
  scoring.py        explainable scoring engine
  db.py             schema and queries; SQLite by default, Postgres via DATABASE_URL
  cover_letter.py   evidence retrieval, letter drafting, faithfulness checker, mutation eval
  matching.py       local CV ↔ job embeddings (fastembed), cached per job
  ltr.py            learning to rank: pairwise logistic, monotone weights, CV for L2
  notify.py         Telegram digest with a send-then-advance watermark
  pipeline.py       service layer: fetch → score → store, reminders, next-step rules
  api.py            FastAPI app
  cli.py            `offerpath` command
  sources/
    base.py         HTTP session (browser TLS fingerprint), retries, HTML cleanup
    jobboards.py    LinkedIn / Indeed / Google Jobs (JobSpy)
    indonesia.py    Kalibrr, Glints, Dealls
    careers.py      Greenhouse, Lever, Ashby, SmartRecruiters
    social.py       LLM + heuristic extraction from social-media posts
app.py              Streamlit dashboard (UI copy in Indonesian)
config/base.yaml          rules shared by every profile (location, pay, companies)
config/profiles/*.yaml    presets: ai-ml, data-analyst, software-engineer, ui-ux
data/profiles/*.yaml      profiles generated from CVs (gitignored)
tests/
```

## Run it

```bash
uv sync
cp .env.example .env                         # optional: GEMINI_API_KEY, TELEGRAM_BOT_TOKEN/CHAT_ID
uv run streamlit run app.py                  # dashboard → http://localhost:8501
uv run uvicorn offerpath.api:app --reload    # REST API  → http://localhost:8000/docs
uv run pytest
```

### Docker + Postgres

```bash
cp .env.example .env              # keys and Telegram settings, read at runtime only
docker compose up -d --build      # db, dashboard (:8501), api (:8000/docs), scheduler
uv run offerpath db migrate --to postgresql://offerpath:offerpath@localhost:5432/offerpath
```

Four services share one image:
- `db`: Postgres 17 with a named volume.
- `dashboard`: Streamlit.
- `api`: FastAPI.
- `scheduler`: fetches and sends the Telegram digest every day at `DAILY_AT` (07:30
  Asia/Jakarta by default).

Ports are bound to `127.0.0.1` only. Personal files (CV text, CV-based profiles) stay in
the mounted `./data` folder and never go into the image. The migrate command copies an
existing SQLite database into Postgres. It is idempotent, so running it twice adds nothing.

The storage layer keeps one code path for both databases: callers write portable SQL with
`?` placeholders, and a small adapter maps it onto psycopg. CI runs the full test suite
twice, once on SQLite and once on a Postgres service container, then builds the image and
smoke-tests it against Postgres.

CLI:

```bash
uv run offerpath fetch                                   # every enabled source
uv run offerpath fetch --source glints --source careers  # just these sources
uv run offerpath list --min 60
uv run offerpath show <job_id>                           # score breakdown + history
uv run offerpath status <job_id> sudah_daftar --note "applied via referral"
uv run offerpath reminders
uv run offerpath add --source instagram < post.txt
uv run offerpath rescore                                 # after editing the config
uv run offerpath profile list
uv run offerpath profile use data-analyst                # switch + re-score
uv run offerpath profile from-cv cv.pdf --goal "..." --save
uv run offerpath label set <job_id> 2                    # relevance label for evaluation
uv run offerpath eval -k 10 --no-embeddings
uv run offerpath ltr train                               # learn weights from dev labels
uv run offerpath cv set cv.pdf                           # stored locally in data/cv.txt
uv run offerpath letter <job_id> [--lang id]             # draft + guardrail report
uv run offerpath letter-eval                             # mutation test of the guardrail
uv run offerpath notify chat-id                          # after messaging your bot once
uv run offerpath daily [--dry-run]                       # fetch + Telegram digest
```

Schedule the daily run on Windows (07:30 by default):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule-windows.ps1 -Time 07:30
```

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/jobs?min_score=&tier=` | Ranked jobs |
| GET | `/jobs/{id}` | Job with score breakdown |
| POST | `/posts` | Ingest a social-media post (LLM extraction) |
| POST | `/jobs/{id}/status` | Move an application to a new stage |
| GET | `/applications`, `/applications/{id}/events` | Tracker and history |
| GET | `/reminders` | Follow-ups due |
| POST | `/fetch` | Start a scrape in the background |
| GET | `/profiles` | Presets, CV profiles and the active one |
| PUT | `/profiles/active` | Switch profile and re-score |
| POST | `/profiles/from-cv` | Build a profile from an uploaded CV (multipart) |
| PUT | `/jobs/{id}/label` | Relevance label (0/1/2) for the active profile |
| GET | `/eval/queue` | Next jobs to label, stratified, without scores |
| POST | `/ltr/train` | Learn component weights from dev labels |
| POST | `/eval?k=10&embeddings=false` | Run the evaluation: NDCG, precision, AUC, ablation |

## Data sources and ethics

| Source | How | Notes |
|---|---|---|
| LinkedIn, Indeed, Google Jobs | JobSpy, public search pages | No login. Run it at most 1–2 times a day; LinkedIn rate-limits (HTTP 429). |
| Kalibrr, Dealls | The public JSON the sites themselves load | No auth |
| Glints | `__NEXT_DATA__` on the server-rendered search page | Their GraphQL API ignores search terms from outside the site |
| Greenhouse, Lever, Ashby, SmartRecruiters | Official public job-board APIs | Documented, unauthenticated. SmartRecruiters is filtered by country and title before detail calls. |
| Instagram, X, WhatsApp, Telegram | Copy-paste plus an LLM | Scraping these needs a login and breaks their terms, so they're left out |
| Jobstreet, Prosple | — | Blocked by Cloudflare bot protection. Not bypassed on purpose; Google Jobs already indexes many Jobstreet listings. |

Every source adapter is defensive: one platform changing its layout skips that source and
logs the error instead of failing the run.

## Roadmap

- [x] Search profiles + CV → profile with an LLM
- [x] Offline ranking evaluation: stratified blind labeling, baselines, bootstrap CI, ablation
- [x] Learn component weights from relevance labels (monotone pairwise LTR, evaluated on the test set)
- [ ] Learn from application outcomes (response, interview) once there are enough
- [x] Evidence-grounded cover letters with a faithfulness checker and mutation-tested guardrail
- [x] CV ↔ job matching with local embeddings (evaluated; kept for explanation, not scoring)
- [ ] Evaluation set for the LLM extractor (precision per field, LLM vs heuristic)
- [x] Fuzzy dedupe for near-identical titles at the same company (evaluated on labeled pairs)
- [x] Telegram digest for new grade-A openings + scheduled daily fetch
- [x] Docker Compose deployment on Postgres, with CI on both databases
