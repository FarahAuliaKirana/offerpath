# Offerpath

**Explainable job intelligence for internship hunting.** Offerpath pulls openings from
seven job platforms and a watchlist of company career pages, builds a personal search
profile from your CV with an LLM, ranks every opening with a transparent scoring model,
and tracks each application through the hiring funnel.

I built it to run my own search for AI Engineer and Data Scientist internships around
Jakarta, Bekasi, Cikarang–Karawang and Bandung, and to keep an eye on the
Silicon Valley companies I'm aiming for. Everything that is specific to a role lives in a
**profile**, so it works just as well for data analysts, software engineers or designers.

<!-- Add a screenshot: docs/screenshot.png -->

## What it does

- **Profiles.** A profile is the set of role keywords, search queries, skills and a
  career-goal bonus. Four presets ship with it (AI/ML, Data Analyst, Software Engineer,
  UI/UX). Switching profiles re-scores every stored job.
- **CV → profile.** Upload a CV (PDF, DOCX or TXT) and Gemini returns a structured
  `CVProfile` with target roles and title keywords, demonstrated skills, search queries
  and career-goal signals. You can edit it before saving. The LLM only ever returns plain
  keywords; Offerpath escapes and joins them into patterns, so a bad answer can't break
  scoring. Personal data is excluded and generated profiles stay in the gitignored
  `data/profiles/`. Without an API key, a deterministic fallback matches a skills
  vocabulary and picks the nearest preset.
- **Multi-source ingestion.** Eight channels in total:
  - LinkedIn, Indeed and Google Jobs through [JobSpy](https://github.com/speedyapply/JobSpy).
  - Kalibrr, Glints and Dealls, the main Indonesian job platforms.
  - Company career pages through the official Greenhouse, Lever and Ashby APIs. This is
    where OpenAI, Anthropic, Cohere, Databricks and others post their roles.
  - Copy-pasted posts from Instagram, X, Telegram and WhatsApp groups.
- **LLM extraction.** Gemini, with a Pydantic response schema, turns a messy job caption
  into title, company, location, pay, deadline and requirements. A regex parser takes
  over when there is no API key or the quota is exhausted.
- **Explainable ranking.** Every score is the sum of seven weighted components, and each
  component carries a human-readable reason. Weights, keywords and company tiers all
  live in one YAML file.
- **Cross-source dedupe.** The same opening seen on LinkedIn and Indeed becomes one record
  that keeps both sources and the longest description.
- **Application tracker.** Stages run from saved to offer, backed by an append-only event
  log. The tracker suggests the next step automatically and flags applications with no
  news after 14 days.
- **Funnel analytics.** Response rate, stage conversion, applications per week, and
  coverage per source.
- **Two interfaces, one service layer.** A REST API (FastAPI, OpenAPI docs at `/docs`) and
  a Streamlit dashboard. Both are thin layers over the same Python functions.

## Architecture

```
 LinkedIn · Indeed · Google ──┐
 Kalibrr · Glints · Dealls ───┤   sources/*        one module per platform,
 Greenhouse · Lever · Ashby ──┤   (curl_cffi)      a failing source is skipped
 Social posts ─▶ Gemini ──────┘
                                     │
                                     ▼
                         Job model + fingerprint          dedupe across sources
                                     │
                                     ▼
                         Scoring engine (YAML rules)      score + reason per component
                                     │
                                     ▼
            SQLite: jobs · applications · events · labels · eval runs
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
  db.py             SQLite schema and queries
  pipeline.py       service layer: fetch → score → store, reminders, next-step rules
  api.py            FastAPI app
  cli.py            `offerpath` command
  sources/
    base.py         HTTP session (browser TLS fingerprint), retries, HTML cleanup
    jobboards.py    LinkedIn / Indeed / Google Jobs (JobSpy)
    indonesia.py    Kalibrr, Glints, Dealls
    careers.py      Greenhouse, Lever, Ashby
    social.py       LLM + heuristic extraction from social-media posts
app.py              Streamlit dashboard (UI copy in Indonesian)
config/base.yaml          rules shared by every profile (location, pay, companies)
config/profiles/*.yaml    presets: ai-ml, data-analyst, software-engineer, ui-ux
data/profiles/*.yaml      profiles generated from CVs (gitignored)
tests/
```

## Scoring model

```
total = role_fit
      + (internship + location + paid + company) × relevance
      + skill_match + goal_bonus

relevance = 0.5 + 0.5 × role_fit_fraction
```

| Component | Max | Signal |
|---|---|---|
| Role fit | 30 | AI / ML / data keywords in the title (full points) or the description (half points). Sales, ops and other non-tech titles score 0 even if they say "AI". |
| Location | 20 | Bekasi/Cikarang > Jakarta > Remote > Karawang > Greater Jakarta > Bandung |
| Paid | 15 | Explicit pay or allowance = full. Explicit "unpaid" = 0. Not stated = 0.4, because most listings never say. |
| Company | 15 | Tier 1 (big tech, global AI labs, unicorns, banks) or tier 2 (promising AI startups). Names match on word boundaries, so "EY" never matches "Money". |
| Internship | 10 | intern / magang / MBKM / graduate program |
| Skill match | 10 | Overlap with my own skill list (4 or more matches = full) |
| Career goal | +10 | Defined per profile. For AI/ML it's the "Silicon Valley runway": LLM/GenAI stack, production/MLOps, global team, research, English-speaking work. |

The **relevance multiplier** is the key design choice: a non-AI internship at a big
company next door must never outrank an ML internship slightly further away. Senior
titles are multiplied by 0.4.

## Evaluation

A ranking you can't measure is just an opinion, so Offerpath ships an offline evaluation
harness (`evaluate.py`) that scores every ranker against my own relevance labels.

- **Graded labels per profile.** 2 = very relevant, 1 = okay, 0 = not relevant. Labels can
  be added in the dashboard, through the API or the CLI, or in bulk from a CSV filled in Excel.
- **Unbiased sample.** The labeling queue draws jobs in turn from each score quintile, in a
  stable pseudo-random order. Labeling only the top of the current ranking would make every
  ranker look good.
- **Blind labeling.** The queue hides the score so the system can't anchor my judgment.
- **Baselines.** The rules model is compared against role-match only, TF-IDF similarity,
  Gemini embeddings (cached in SQLite), newest-first and random order.
- **Metrics.** NDCG@10 with graded gains and a bootstrap 95% confidence interval,
  precision@10 and ROC AUC.
- **Ablation.** Each scoring component is switched off in turn to measure how much it
  contributes. The total factorises as (sum of components) × (multipliers), so ablations
  are re-totalled from one scoring pass instead of re-scoring. That made a run 6× faster.
- **Run history.** Every run is stored, so a config change that hurts ranking quality
  shows up as a regression.

```bash
uv run offerpath label export labels.csv -n 150   # fill the label column in Excel
uv run offerpath label import labels.csv
uv run offerpath label freeze                      # close the dev set; new labels = test set
uv run offerpath eval --split test                 # markdown table, ready for this README
```

### Finding 1: location is a gate, not a feature

The first evaluation used 150 blind-labeled jobs, which became the **dev set**. It showed
that the additive model could not express a hard constraint:

- **Where the relevant jobs were:** all 8 relevant jobs were in the target area, and none
  of the 113 abroad or out-of-area jobs were relevant.
- **What the ranker did anyway:** 9 of its top 12 were foreign roles at AI labs.
  Role, company and career-goal points out-added a low location score.
- **What ablation showed:** removing role fit, company or the career-goal bonus
  *improved* NDCG. They looked harmful only because they were lifting jobs the user
  can't take.

The fix (v2) makes location a multiplier on the whole score:

| Location | Multiplier |
|---|---|
| Abroad, on-site | ×0.3 |
| Remote, based abroad | ×0.45 |
| Elsewhere in Indonesia | ×0.5 |
| Not stated | ×0.85 |

"Abroad" now means *any place that isn't recognisably Indonesian*, because a list of
foreign cities is never complete: "São Paulo (remote)" slipped through the first version.
v1 is frozen in `config/baselines/v1.yaml`, so every run compares against it.

| Dev set (150, used for the fix, so optimistic) | NDCG@10 | AUC (95% CI) |
|---|---|---|
| Rules v1 | 0.26 | 0.80 (0.60–0.94) |
| Rules v2 | 0.85 | 0.96 (0.89–1.00) |

The dev set was then frozen. New labels go to a held-out **test set**, and only test-set
numbers are reported as results.

_Test set: labeling in progress._

## Running it

```bash
uv sync
cp .env.example .env                         # optional: GEMINI_API_KEY
uv run streamlit run app.py                  # dashboard → http://localhost:8501
uv run uvicorn offerpath.api:app --reload    # REST API  → http://localhost:8000/docs
uv run pytest
```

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
| POST | `/eval?k=10&embeddings=false` | Run the evaluation: NDCG, precision, AUC, ablation |

## Data sources and ethics

| Source | How | Notes |
|---|---|---|
| LinkedIn, Indeed, Google Jobs | JobSpy, public search pages | No login. Run it at most 1–2 times a day; LinkedIn rate-limits (HTTP 429). |
| Kalibrr, Dealls | The public JSON the sites themselves load | No auth |
| Glints | `__NEXT_DATA__` on the server-rendered search page | Their GraphQL API ignores search terms from outside the site |
| Greenhouse, Lever, Ashby | Official public job-board APIs | Documented, unauthenticated |
| Instagram, X, WhatsApp, Telegram | Copy-paste plus an LLM | Scraping these needs a login and breaks their terms, so they're left out |
| Jobstreet, Prosple | — | Blocked by Cloudflare bot protection. Not bypassed on purpose; Google Jobs already indexes many Jobstreet listings. |

Every source adapter is defensive: one platform changing its layout skips that source and
logs the error instead of failing the run.

## Roadmap

- [x] Search profiles + CV → profile with an LLM
- [x] Offline ranking evaluation: stratified blind labeling, baselines, bootstrap CI, ablation
- [ ] Learn component weights from labels and application outcomes (learning to rank)
- [ ] CV ↔ job matching with embeddings, plus an LLM-drafted cover letter per application
- [ ] Evaluation set for the LLM extractor (precision per field, LLM vs heuristic)
- [ ] Fuzzy dedupe for near-identical titles at the same company
- [ ] Telegram notifications for new grade-A openings
- [ ] Deploy: Docker, Postgres, scheduled fetch
