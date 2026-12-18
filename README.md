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
  - Company career pages through the official Greenhouse, Lever, Ashby and
    SmartRecruiters APIs. Global AI labs (OpenAI, Anthropic, Cohere, Databricks) sit next
    to Indonesian employers (GoTo, Grab, Xendit, Flip, Alodokter, Stockbit), filtered by
    country and title before any detail page is fetched.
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
- **Grounded cover letters with a guardrail.** See
  [Cover letters](#cover-letters-that-cant-make-things-up) below.
- **Daily digest on Telegram.** `offerpath daily` fetches every source, then sends new
  grade-A openings that are reachable from home, plus follow-ups that are due. A watermark
  only moves after Telegram accepts the message, so a failed send is retried the next day.
  `scripts/schedule-windows.ps1` registers it in Task Scheduler.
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
| Pay | 20 | The stated amount is parsed into rupiah per month (ranges, "5–7 juta", "Rp 2.500.000", per-day and per-year pay) and mapped onto Jakarta internship bands: ~1 jt → 0.5, 3 jt → 0.75, 5 jt → 0.9, 8 jt+ → full. Paid with no amount = 0.7. Not stated = 0.4, because most listings never say. "Unpaid" = 0. |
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

**Held-out test set.** 110 new blind labels, collected after the dev set was frozen
and scored with the rules as committed in `a469121`. No rule was changed after seeing them.

| Ranker | NDCG@10 (95% CI) | Precision@10 | ROC AUC (95% CI) |
|---|---|---|---|
| **Rules v2** | **0.985** (0.85–1.00) | **1.00** | **1.00** (0.99–1.00) |
| Role match only | 0.903 (0.67–0.99) | 0.90 | 0.98 (0.95–1.00) |
| Rules v1 | 0.584 (0.17–0.84) | 0.50 | 0.92 (0.86–0.97) |
| TF-IDF | 0.384 (0.13–0.69) | 0.60 | 0.95 (0.91–0.99) |
| Random | 0.090 | 0.11 | 0.50 |
| Newest first | 0.000 | 0.00 | 0.44 |

The test set held 11 relevant jobs out of 110 (0: 99, 1: 5, 2: 6). With the location gate,
role fit became the component that carries the ranking (−0.13 NDCG when removed),
which is what an AI/ML job ranker should look like.

### Finding 2: learned weights beat hand-tuned ones, but only for what the labels measure

`offerpath ltr train` learns the component weights from the dev labels instead of
hand-tuning them. The model is deliberately small and explainable:

- **Features.** Each score component as a fraction of its maximum, the log of the gate
  multiplier, and the penalty flags.
- **Training.** Pairwise logistic regression (RankNet with a linear scorer) on every pair
  of dev jobs with different labels.
- **Regularisation.** The L2 strength is picked by stratified 5-fold cross-validation on
  the dev labels. The test set is never touched while fitting.

The result is a new weight table, not a black box.

The first unconstrained fit learned **negative** weights for company tier, pay and the
career-goal bonus. That is a correlation artefact of a small sample: in these labels,
most top-tier companies and "global team" signals belong to foreign roles labelled 0. A
ranker that penalises a better-paying, better-known employer contradicts what the user
asked for. Monotonic sign constraints were added: a component may not lower the score
and a penalty flag may not raise it. The constrained model also cross-validated better
(0.885 vs 0.867).

On the held-out test set (CV profile, with the pay-level component included):

| Ranker | NDCG@10 (95% CI) | Precision@10 | ROC AUC |
|---|---|---|---|
| **Learned weights (monotone LTR)** | **0.982** (0.84–1.00) | 1.00 | 1.00 |
| Hand-tuned rules | 0.916 (0.68–1.00) | 1.00 | 1.00 |
| Role match only | 0.824 (0.64–0.97) | 0.90 | 0.99 |

A paired bootstrap puts the gain at **+0.076 NDCG** (95% CI −0.067 to +0.248). The
learned model wins in 80% of resamples. That is promising, but not yet significant with 11
test positives.

The learned weights also say what the labels contain:
- **Strong:** gate multiplier, location, role fit, the foreign and senior penalties, skill
  match.
- **Zero:** pay, company tier, career bonus, internship.

The zeros don't mean those components are unimportant. They mean the labels were given
for *relevance* and carry no evidence about them. So the hand-tuned rules stay the live
ranking, because they encode the stated preference for higher pay and trusted employers.
The learned model is evaluated beside them. The next step is to train on outcomes
(responses, interviews) instead of relevance labels.

**Limitations.**
- **Small sample.** These are one person's labels with 11 positives, so the intervals
  are wide at the low end.
- **Easy negatives.** Many irrelevant jobs are foreign roles that the location gate now
  makes trivially separable. The harder part of the problem is ordering *local* AI jobs,
  and that needs more positives to measure well.
- **Stratification uses the current scores.** The test queue was drawn across quintiles
  of the v2 score. Labels were blind, but a sample stratified by an independent ranker
  would be stricter.

## Cover letters that can't make things up

A cover-letter generator's worst failure is a confident claim that isn't true: a skill
you don't have, an inflated number, or the previous company's name left in. Offerpath
treats that as the thing to engineer against.

1. **Evidence, not the whole CV.** The CV is split into citable items (`B1`, `B2`, …), one
   per project bullet. Each item keeps its project's tech-stack line for retrieval.
2. **Retrieval.** The items closest to the job post are picked with rarity-weighted token
   overlap. Tools expand to their field, so a YOLOv8 bullet matches a "computer vision"
   role. A cap of two items per project stops one project from filling the letter.
3. **Drafting.** With a Gemini key, the model writes from those items only and must cite
   `[B#]` after every claim. Without a key, a template stitches the evidence sentences
   together verbatim.
4. **Checking.** Every draft is audited, whoever wrote it, and an LLM draft that fails
   gets one repair round with the issues fed back. The checks are:
   - every technology named must appear in the CV (with aliases such as Go↔golang);
   - every number must appear in the CV or the job post;
   - no other company from the database may be named;
   - the target company must be named;
   - every citation must exist.

**Measuring the guardrail.** A checker is only useful if it catches real mistakes without
crying wolf. `offerpath letter-eval` measures this with mutation testing. It drafts
letters for the 60 top local jobs, injects one failure of each type into each letter, and
counts how many the checker catches:

| Injected failure | Caught |
|---|---|
| Skill not in the CV | 100% |
| Changed or invented number | 97% |
| Another company's name | 100% |
| Target company missing | 100% |
| **False alarms on the clean letters** | **0%** |

The first run found two problems, and both were fixed:
- A false alarm: "Rails" in the job title *Software Engineer, Payment Rails* was read as a
  skill claim. Job titles and company names are now treated as quoted text, not claims.
- A test-harness bug: the mutation edited digits inside an ID instead of a figure.

The remaining 3% miss is a real limitation. A made-up figure that happens to appear in the
job post ("cut costs by 37%" when the post mentions 37) passes, because numbers are
checked against the post as well as the CV. The check is lexical, so it catches fabricated
facts. It does not catch exaggerated framing of true facts; that still needs a human read
before sending.

## Running it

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
- [ ] CV ↔ job matching with embeddings
- [ ] Evaluation set for the LLM extractor (precision per field, LLM vs heuristic)
- [ ] Fuzzy dedupe for near-identical titles at the same company
- [x] Telegram digest for new grade-A openings + scheduled daily fetch
- [x] Docker Compose deployment on Postgres, with CI on both databases
