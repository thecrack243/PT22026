# FRAUDINTEL: A Fraud Detection and Risk-Decision Platform for Mobile-Money Transactions

**Course:** Professional Training (Intermediate Level)

**Student:** NGOYI ILUNGA HERVE EMMANUEL

**Student ID:** 20243120090

**Submission date:** 17 November 2026

---

## Abstract

Mobile-money fraud is rare, heterogeneous and expensive to fight: a model that approves every transaction is over 98% accurate and completely useless, and a fraud team that flags everything is absorbed by its own review queue within hours. This report presents FRAUDINTEL, an end-to-end fraud detection and risk-decision platform for mobile-money transactions, built on the PaySim dataset of 6.36 million simulated transactions. The system deliberately separates two questions that are usually conflated: *detection* (how suspicious is a transaction?) and *decision* (what should a risk manager do about it, given limited review capacity and asymmetric costs?). Detection is performed by three detectors — a cost-weighted logistic regression, a gradient-boosted tree ensemble (XGBoost) and an isolation forest — whose scores are blended by a learned stacker into a single raw score, converted to a 0–100 risk percentile against normal traffic. Decision is performed by a deterministic policy that turns the score into approve, review or block under an explicit daily review capacity and a cost model. A leakage audit removed two features (sender balance and an amount-to-balance ratio) that are unavailable before a transaction completes; the audited feature set of five inputs still reaches a PR-AUC of 0.636 on the 124,630-row test window at a 2.13% fraud base rate, against 0.309 for logistic regression alone and 0.021 for the approve-everything baseline. On a 39,102-row replay window, the shipped policy blocks 42.6% of fraud, sends 31.9% to review and approves 25.4%; 62% of the approved frauds are lost to review-capacity starvation rather than to scoring errors, which identifies analyst capacity, not model quality, as the dominant lever. The platform is delivered as an interactive application with a historical replay, a live simulator, per-transaction testing, policy scenario comparison, persistent investigation cases and a rule-grounded investigation assistant, and is verified by an automated test suite of more than 570 tests.

**Keywords:** fraud detection, mobile money, class imbalance, cost-sensitive decision making, ensemble learning, risk scoring, PaySim

---

## 1. Introduction

### 1.1 Background

Mobile money has become the primary financial rail for hundreds of millions of people, and with it has come an industrialised fraud economy: account takeover, social-engineering transfers and cash-out mules. Financial institutions respond with automated screening systems, but the operational realities of fraud make this a fundamentally different machine-learning problem from the usual supervised benchmark. Fraud prevalence is extremely low — in the PaySim corpus analysed here, 8,213 frauds among 6,362,620 transactions, or 0.129% — so accuracy is a meaningless metric. The costs of the two possible errors are wildly asymmetric: a missed fraud can cost the full transaction amount, while a false alarm costs analyst time and customer friction. And the decision is not free-form: a fraud team can only review a bounded number of alerts per day.

### 1.2 Problem statement

Most student and industrial demonstrations of fraud detection stop at a classification score, implicitly assuming that the score is the decision. In practice the gap between the two is where the money is lost. A system may rank fraud perfectly and still approve most of it if the review queue is oversubscribed; conversely, a modest model paired with a well-tuned policy can outperform a stronger model that ignores costs and capacity. The problem this project addresses is therefore twofold: build an honest, leakage-safe detector on realistic data, and expose the decision layer — thresholds, capacity, costs — as a first-class, adjustable component whose consequences can be measured rather than asserted.

### 1.3 Objectives and contributions

The project pursues four objectives. First, construct a leakage-safe detection pipeline on PaySim with a strict time-based split, including a deliberate audit that removed features which encode post-transaction information. Second, combine three heterogeneous detectors into a single calibrated-in-rank risk score and measure exactly what the ensemble adds over its best member. Third, implement a deterministic decision layer with explicit thresholds, review capacity and cost arithmetic, and measure where approved frauds actually come from. Fourth, deliver all of this as an interactive application in which every claim on screen is computed from artifacts the system ships, and verify it with an automated regression suite. The report's contributions are the quantified decomposition of approved fraud (Section 6.3), the measured equivalence between the stacker and its dominant member (Section 6.2), and the demonstration that verdict language ("fraud / suspicious / not fraud") can be derived from measured score-band statistics rather than from an over-confident binary classifier.

### 1.4 Report structure

Section 2 reviews related work. Section 3 describes the system design and methodology, including the data pipeline, the leakage audit and the decision model. Section 4 covers implementation. Section 5 is omitted as a separate section and folded into Section 6, which presents results and discussion. Section 7 concludes and outlines future work.

---

## 2. Related Work and Literature Review

### 2.1 The PaySim simulation environment

PaySim (López-Rojas, Elmir & Axelsson, 2016) is an agent-based financial simulator calibrated on real mobile-money logs, released with a public corpus of 6,362,620 transactions over 743 hourly steps. It is the de-facto public benchmark for mobile-money fraud because real transaction logs cannot be shared. PaySim generates six transaction types (payment, transfer, cash-in, cash-out, debit) and injects fraud only into transfers and cash-outs, executed by emptying the victim's account into a mule account. Its labels are exact by construction, which makes it ideal for methodological work but also introduces artefacts — most notably, roughly half of its legitimate transfers originate from accounts with a zero balance, a pattern that has no real-world equivalent. This project treats PaySim's artefacts as first-class findings rather than noise (Section 6.4).

### 2.2 Learning under extreme imbalance

Fraud detection is the canonical example of extreme class imbalance. Surveys of imbalanced learning (He & Garcia, 2009) document the failure of plain accuracy and the rise of precision-recall analysis as the appropriate lens; Saito & Rehmsmeier (2015) showed that PR curves are more informative than ROC curves on imbalanced problems, a finding this project applies by making PR-AUC the headline metric. Standard countermeasures include class weighting, resampling and threshold moving. This project uses aggressive class weighting inside the supervised members (a positive weight of 89.3, matching the training prevalence) and deliberately avoids resampling, because the decision layer already implements the threshold-moving step explicitly.

### 2.3 Ensemble and anomaly detectors

Gradient-boosted trees (Chen & Guestrin, 2016) remain the strongest general-purpose tabular learner and dominate fraud benchmarks. Isolation forest (Liu, Ting & Zhou, 2008) provides an unsupervised anomaly score that does not require labels, which is attractive when fraud patterns drift; in practice, on PaySim's well-separated fraud pattern, its ranking power is far below the supervised members (PR-AUC 0.246 against 0.636 here). Stacking (Wolpert, 1992) combines heterogeneous models by learning a meta-model over their outputs; on datasets where one member dominates, stacked ensembles add robustness and explanation coverage rather than accuracy — an expectation this project measures and confirms rather than assumes (Section 6.2).

### 2.4 From scores to decisions under capacity constraints

The literature on cost-sensitive learning (Elkan, 2001) argues that classification thresholds should be derived from cost matrices, and the operational fraud literature emphasises that alerts compete for scarce analyst time. Data-stream fraud detection studies (Dal Pozzolo et al., 2015) further show that delays in label feedback — fraud is confirmed days later, if at all — make real-time probability calibration treacherous and justify rank-based scores with decision thresholds as the operating interface. This project takes the operational view to its logical conclusion: the policy, with its block threshold, review threshold and daily capacity, is a deterministic, auditable program whose behaviour can be replayed, compared and tuned, rather than a threshold hidden inside a classifier.

---

## 3. System Design and Methodology

### 3.1 Design philosophy: three nouns, never blurred

The architecture is built on a vocabulary discipline that keeps three concepts apart everywhere in the system, on screen and in code:

- **Verdict** — what the model believes: fraud, suspicious, or not fraud, derived from the measured fraud rate of the score band, never a binary output.
- **Decision** — what the policy does: approve, send to review, or block, chosen by thresholds, capacity and cost.
- **Outcome** — what actually happened: known only because the data carries labels, used to grade the other two.

This discipline exists because the three routinely disagree — a "not fraud" verdict can still be reviewed because the cost of a minute of analyst time is lower than a 4% chance of losing a large transfer, and a blocked transaction can turn out to be legitimate. Keeping the three apart is what makes false positives visible and the system gradable.

### 3.2 Data and temporal protocol

The dataset is the public PaySim corpus (about 470 MB, 6,362,620 rows, 743 hourly steps). Preprocessing keeps only TRANSFER and CASH_OUT transactions, since fraud in PaySim occurs exclusively in these two types. The split is strictly temporal, never random: steps 1–500 for training (2,529,536 rows), with the last 100 training steps (401–500, 116,243 rows) held out as a validation window on which the stacker is fitted and against which the risk percentile is calibrated; steps 501–743 form the test window (124,630 rows, fraud rate 2.13%). A replay pool of 39,102 test-window rows — containing all 2,652 frauds of the window plus a sample of normal traffic (6.78% prevalence) — ships with the application so that every page can compute honest metrics locally.

### 3.3 The leakage audit

Two obvious features were removed by an audit rather than by convention. The sender's balance before the transaction (`oldbalanceOrg`) is unstable in PaySim: 50.7% of legitimate transfers in the replay window originate from accounts that cannot cover the amount (zero balance, 0% fraud among them), while the "full drain" signature — sender balance exactly equal to the amount, about 0.7% of rows — is 100% fraud. A model that sees the sender balance therefore learns a near-perfect but unusable rule, and a real deployment would never have that field populated reliably before authorisation. The ratio `amount_to_balance` encodes the same post-transaction information more directly and is dropped for the same reason. The audited feature set is five inputs: `amount`, `oldbalanceDest` (receiver balance before), `is_transfer`, `hour_of_day`, and `dest_balance_zero` (receiver account empty). The result is a model that could, in principle, be served before a transaction completes.

### 3.4 Detection: three detectors and a stacker

Three heterogeneous detectors are trained on the audited features. A logistic regression with class weighting 89.3 provides a linear, readable baseline. An XGBoost gradient-boosted tree ensemble captures non-linear fraud shapes. An isolation forest provides an unsupervised anomaly score that has never seen a label and can react to patterns nobody has named. Their raw scores feed a stacker — a logistic regression over six features built from the three member scores (raw values, ranks and their interactions) — whose weights on the shipped run are 1.764 (XGBoost), 0.174 (logistic regression) and 0.149 (isolation forest), with an intercept of −2.335. The stacker's output is a single raw score, converted to a **0–100 risk score** by percentile ranking against the validation window's normal-traffic score distribution. The percentile form is deliberate: it makes the score interpretable ("this transaction is riskier than 97% of honest traffic") and robust to calibration drift, sidestepping the probability-calibration problems that delayed fraud labels create (Dal Pozzolo et al., 2015).

### 3.5 Verdicts from measured bands

The risk score is continuous, and the system refuses to collapse it into 0/1. Instead, the labelled replay window is divided into score bands and the *measured* fraud rate of each band becomes the verdict: bands with a fraud rate of at least 10% but below 50% read "suspicious", those above 50% read "fraud", and the rest read "not fraud". The two cut points (0.10 and 0.50) are a display convention chosen by the designer; the rates themselves are counts on labelled data and are recomputed from the shipped artifacts, so the verdict is auditable rather than asserted.

### 3.6 The decision layer

The decision layer is a deterministic function of the risk score, the policy and the clock. The shipped default policy ("Balanced") auto-blocks at risk ≥ 99.5, sends risk ≥ 90 to review, and enforces a rolling review capacity of 150 cases per day. Each decision carries a cost model (fraud loss saved, review cost, customer-friction cost of blocks), and a net-benefit tile computed from the outcome labels grades every policy on the same window. Policies are pure configuration: stricter or looser thresholds, higher or lower capacity, and scenario comparison runs two of them side by side on the identical transaction stream, so any difference in outcome is attributable to the policy alone.

### 3.7 Application architecture

The user-facing system is a Streamlit application with nine pages organised in three groups: modes (live simulation, historical replay, transaction testing), workspace (cases, approvals, audit) and reference (model insights, scenario comparison). Persistence uses local SQLite databases for investigation cases, the decision audit log, a human-approval queue for assistant proposals, and assistant transcripts. A rule-grounded assistant ("RiskPilot") explains scores and recommends next actions; it recommends and never decides. Decisions are final by design — moving a threshold only affects transactions that arrive afterwards — and the live stream survives page navigation, mirroring a service that keeps running while the analyst works.

---

## 4. Implementation

### 4.1 Technology stack

The pipeline is implemented in Python 3.10 using pandas and NumPy for data handling, scikit-learn for logistic regression and isolation forest, XGBoost for gradient-boosted trees, and Joblib for artifact serialisation. The application is Streamlit; persistence is SQLite; the test suite is pytest. No GPU is required, and the full training run completes in under a minute (5.0 seconds for the full stack including the three members, on the 2.5-million-row training set).

### 4.2 Code organisation

The repository separates concerns into three layers. `train/train.py` performs the full training run — temporal split, feature audit, member training, stacker fitting, evaluation against baselines, replay-pool construction — and writes every artifact under `results/<run-tag>/` together with a `meta.json` recording every choice (features, dropped features, weights, split points, capacity). `src/` holds the deterministic core: `engine.py` (members and stacker), `decision.py` (policies, capacity, costs), `verdict.py` (band statistics), `processing.py`/`predict.py`/`explain.py` (validation, scoring, per-transaction reasons), `live.py`/`generator.py` (the live stream and its PaySim-format generator), `scenario.py` (paired comparison), and the persistence modules for cases, audit, proposals and chat. `app/` is a thin presentation layer over this core, one module per page, with a shared `ui.py` enforcing a single visual vocabulary — every table in the application presents Risk, Verdict, Decision and Outcome in the same order, guarded by static tests.

### 4.3 Testing and verification

The project is verified by an automated suite of 576 tests, including unit tests for the engine and policy, integration tests that drive the Streamlit application through its testing framework, terminology guard tests that statically ban vocabulary drift (for example, no page may relabel the outcome column), and verdict-band tests that recompute the measured rates from the shipped artifacts. Browser-level verification of interactive behaviour (pagination, filtering, state persistence across page switches) was performed with a scripted headless Chromium driving the real application.

### 4.4 Reproducibility

The shipped run was produced by a single command (`train/train.py --drop-features amount_to_balance oldbalanceOrg`) and its exact configuration is recorded in `meta.json`; the application reads whichever run tag is present and every number it displays is computed from those artifacts or from the labelled replay sample scored live by the loaded engine. No metric on screen is hard-coded.

---

## 5. Results and Discussion

### 5.1 Headline detection results

On the 124,630-row test window (steps 501–743, 2.13% fraud), the audited pipeline achieves the following, where @k flags the top k = 300-per-day capacity of the window (3,030 transactions):

| Scorer | PR-AUC | ROC-AUC | Precision @k | Recall @k |
|---|---|---|---|---|
| **Risk engine (the blend)** | **0.636** | 0.933 | 0.546 | 0.674 |
| XGBoost alone | 0.636 | 0.933 | 0.545 | 0.673 |
| Logistic regression alone | 0.308 | 0.839 | 0.372 | 0.459 |
| Isolation forest alone | 0.246 | 0.873 | 0.381 | 0.470 |
| Baseline: approve everything | 0.021 | — | 0 | 0 |
| Baseline: rule "large transfer" | 0.029 | — | 0.044 | 0.337 |

Two observations matter. First, the blend and XGBoost are statistically indistinguishable — PR-AUC 0.6363 against 0.6361 on the test window, and 0.7669 against 0.7665 on the replay pool, where scoring the same 39,102 rows with each member alone catches one fewer fraud (2,262 against 2,263) at the identical flag count, with 89.5% of the two flag sets identical. The stacker is honest ballast — its value is a single number that combines a supervised model, a readable linear baseline and an unsupervised outlier detector, not an accuracy gain, and the report claims it as such. Second, the naive rule "block every full balance drain" would score a PR-AUC of 0.973 on this test window — better than any model — precisely because it reads a post-transaction field the audit removed. This is the clearest possible demonstration of why the leakage audit exists: a feature that is available after the transaction completes makes every model look perfect and none of them deployable.

### 5.2 What the score bands actually mean

Mapping the 39,102-row labelled replay window through the shipped engine gives the measured fraud rate per band, from which the verdicts derive:

| Risk band | Transactions | Frauds | Fraud rate | Verdict |
|---|---|---|---|---|
| 99.5–100 | 1,191 | 1,131 | 95.0% | Fraud |
| 99.0–99.5 | 509 | 314 | 61.7% | Fraud |
| 97.0–99.0 | 1,350 | 531 | 39.3% | Suspicious |
| 95.0–97.0 | 1,030 | 176 | 17.1% | Suspicious |
| 90.0–95.0 | 2,508 | 111 | 4.4% | Not fraud (reviewed) |
| below 90 | 32,514 | 389 | 1.2% | Not fraud |

The two "suspicious" bands hold 2,380 transactions — 6% of traffic but 707 frauds, 27% of all fraud in the window. Calling them "not fraud" would be false 30% of the time; calling them "fraud" would be false 61% of the time; a third word backed by a measured rate is the only honest label. This is the mechanism that lets the application show a plain-language verdict without pretending the model outputs a binary answer.

### 5.3 Where approved fraud actually comes from

Under the default Balanced policy on the replay window, the fate of the 2,652 frauds is:

| Decision | Frauds | Share |
|---|---|---|
| Blocked automatically (risk ≥ 99.5) | 1,131 | 42.6% |
| Sent to review (risk ≥ 90, capacity allowing) | 847 | 31.9% |
| Approved | 674 | 25.4% |

The 674 approved frauds decompose exactly into two causes: 389 scored below the review line (the model's genuine ranking limit) and 285 were flagged at risk ≥ 90 but the day's review capacity was already spent. The review queue is oversubscribed 4.2× — 6,394 candidates compete for roughly 1,519 daily slots over the ten-day window — so more than two-fifths of all approved fraud is a *capacity* failure, not a scoring failure. The design implication is quantified elsewhere in the application: raising capacity or lowering the review line moves frauds from "approved" to "reviewed" at a measurable analyst cost, and the scenario comparison page lets the user price that trade-off exactly rather than argue about it.

### 5.4 The two operating points

At the auto-block line (risk 99.5), 95% of blocked transactions are really fraud and the engine finds 43% of all fraud — the highest-precision, lowest-recall point, where customer friction is priced in deliberately. At the review line (risk 90), precision drops to 35% while recall rises to 85% — 7 of every 10 reviews are legitimate, which is the visible cost of the queue. The precision-recall curve between the two points, computed live from the replay sample, is presented in the application with a plain-language reading so that a non-technical stakeholder can see why the two cut-offs sit where they do.

### 5.5 Prevalence: four different worlds

One metric cannot be compared across contexts without stating prevalence. Real PaySim traffic runs at 0.129% fraud; the test window is 2.13%; the shipped replay pool is 6.78% (all frauds retained, normal traffic sampled); the live simulator defaults to 3%. Precision numbers are only comparable *within* one context, which is why the application never mixes them and the report states the base rate beside every figure. This is also the honest boundary of the demo: the live page shows the system thinking, and the replay backtest carries the evidential weight.

### 5.6 Limitations

Four limitations bound the claims. First, the data is synthetic: PaySim's fraud signature (drain the account into an empty mule account) is learnable to a degree real fraud is not, and its legitimate traffic contains artefacts (such as the 50.7% zero-balance transfers) that no real bank would show. Second, there are no persistent accounts in the live simulator, so velocity features — the strongest real-world signal — cannot exist; 99.7% of senders appear once in the dataset, so history features are impossible even in principle here. Third, the outcome column is an answer key available only because the data is labelled; in production, outcomes arrive late and noisy, and every accuracy number would need reframing as a delayed, partial audit. Fourth, the ensemble's unsupervised member contributes nothing measurable on this dataset (PR-AUC 0.246 alone); its presence is a bet on drift that PaySim cannot test.

---

## 6. Conclusion and Future Work

### 6.1 Conclusion

FRAUDINTEL demonstrates that a fraud system should be designed, from the first commit, as a *decision* system with a detector inside it, not the reverse. The measured results support three conclusions. The leakage audit is worth more than any modelling choice: the two removed features would have produced a perfect, undeployable model, and the audited five-feature pipeline still reaches PR-AUC 0.636 at a 2.13% base rate. The ensemble is honest ballast: the stacker matches its dominant member (0.6363 vs 0.6361) while adding explanation coverage across three model families. And the decision layer is where most of the loss lives: 62% of approved fraud (285 of 674) is attributable to review-capacity starvation, a policy lever, not a model lever. Separating Verdict, Decision and Outcome — in the data model, in the UI and in the tests — is what makes each of these claims visible and auditable on screen.

### 6.2 Future work

Three directions follow directly from the measured limitations. First, a ledger-based live generator with persistent account balances would make velocity features possible and eliminate the independence artefacts of the current simulator; this is the highest-value change for realism. Second, ranking the review queue by money at risk rather than arrival order would reduce the expected loss of the 285 capacity-starved frauds without any additional analyst time. Third, threshold optimisation against the explicit cost model — currently two cut-offs chosen as a display and policy convention — could be solved numerically per deployment profile, and the scenario comparison framework is already the harness in which to validate it. Longer term, the unsupervised member's drift bet deserves a testbed: a generator that gradually shifts fraud patterns would show whether the isolation forest earns its place, or whether a second supervised member retrained on recent windows replaces it.

---

## References

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). ACM.

Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing Surveys*, *41*(3), Article 15.

Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. In *2015 IEEE Symposium Series on Computational Intelligence* (pp. 159–166). IEEE.

Elkan, C. (2001). The foundations of cost-sensitive learning. In *Proceedings of the 17th International Joint Conference on Artificial Intelligence* (pp. 973–978). Morgan Kaufmann.

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*, *21*(9), 1263–1284.

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *Proceedings of the 8th IEEE International Conference on Data Mining* (pp. 413–422). IEEE.

López-Rojas, D. A., Elmir, A., & Axelsson, S. (2016). PaySim: A financial mobile money simulator for fraud detection. In *Proceedings of the 28th European Modeling and Simulation Symposium* (pp. 249–256). EUROSIS.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, *10*(3), e0118432.

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, *5*(2), 241–259.
