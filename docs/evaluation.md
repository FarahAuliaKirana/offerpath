# Evaluation details

The full write-up behind the results table in the [README](../README.md).

## Method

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

## Finding 1: location is a gate, not a feature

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

## Finding 2: learned weights beat hand-tuned ones, but only for what the labels measure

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

## Finding 3: semantic CV matching doesn't improve the ranking (a negative result)

The obvious next idea is to match the CV to each job by meaning instead of keywords.
`matching.py` does this locally, so the CV never leaves the machine and no API key is
needed:
- **Model.** A multilingual MiniLM through fastembed (ONNX, CPU).
- **CV side.** Each CV project bullet is embedded separately.
- **Score.** The mean of the two best cosine similarities between the job and the bullets.

It was evaluated like every other ranker, with any mixing weight chosen on dev:

| Job text embedded | Local jobs AUC, dev | Local jobs AUC, test |
|---|---|---|
| Title only | **0.75** | **0.96** |
| Title + description head | 0.69 | 0.78 |
| Title + requirements section | 0.67 | 0.88 |
| Max over description chunks | 0.60 | 0.81 |
| *Hand-tuned rules, for reference* | *0.85* | *1.00* |

Adding the best variant to the rules, with its weight picked on dev, changes test NDCG@10
from 0.916 to 0.914. So it is **not** part of the score.

The reason shows up in the data:
- **The most CV-similar jobs are ones the user rejected.** The top 8 dev jobs by
  similarity are applied-AI roles at Databricks, Palantir and OpenAI. They genuinely
  match the projects, but they are abroad or senior, so they were labelled 0.
- **Similarity barely separates relevant from irrelevant.** Similarities sit in a narrow
  0.21–0.50 band, because a broad backend + AI + mobile CV is "somewhat similar" to every
  tech job. Relevant jobs average 0.377 and irrelevant ones 0.364.
- **Relevance here depends on things embeddings can't see:** location, seniority and
  internship status. The rules already encode those.

Embeddings are kept where they add something: the job panel shows the CV projects
closest to each job ("why does my CV fit?"). `offerpath eval --cv-semantic` reproduces
the comparison.

**Limitations.**
- **Small sample.** These are one person's labels with 11 positives, so the intervals
  are wide at the low end.
- **Easy negatives.** Many irrelevant jobs are foreign roles that the location gate now
  makes trivially separable. The harder part of the problem is ordering *local* AI jobs,
  and that needs more positives to measure well.
- **Stratification uses the current scores.** The test queue was drawn across quintiles
  of the v2 score. Labels were blind, but a sample stratified by an independent ranker
  would be stricter.

