# Experiments and benchmark evidence

[Project overview](../../README.md) · [Full research report](../../reports/adversarial_robustness_report.pdf)

This guide distinguishes completed experiments, measurements, and the claims each can support. Results below are from saved artifacts; editing this documentation did not retrain models.

## Experiment inventory

| ID | Experiment | Dataset and models | Scale and budget | Evidence |
| --- | --- | --- | --- | --- |
| E1 | DeepPoly certification and bound-aware training | MNIST; earlier 784–64–32–10 ReLU MLP | 12,000 training images; separately selected 100 clean-correct test images per model | [Notebook](../../deeppoly_mnist.ipynb), [saved-run explanation](../../research-notes/01-deeppoly.md) |
| E2 | Initial frozen-policy feasibility pilot | CIFAR-10; two CNN source families, patch-transformer target | One direction; 99 eligible target images; 25 total score calls | [Summary](cifar10_m4_pilot_summary.md), [JSON](cifar10_m4_pilot_results.json) |
| E3 | Three-seed frozen cross-family study | CIFAR-10; classical CNN, modern CNN, patch transformer | 3 folds × 3 seeds; 1,859 eligible image/run cases per method; 25 calls | [Summary and intervals](cifar10_m4_study_summary.md), [JSON](cifar10_m4_study_results.json) |
| E4 | RTX Phase 1 source learning and ablations | Stronger CIFAR-10 victim bank; exact sources and new instances of seen families | 30 fold/seed runs; 120 conditions per method across two source slices; 50 calls | [Evidence index](cifar10_rtx_phase1/README.md), [summary](cifar10_rtx_phase1/summary.json) |
| E5 | RTX Stage B source-only development screen | Same authenticated source victim bank | 3 folds, seed 17, 12 conditions; 50 calls | [Evidence index](cifar10_rtx_phase2_stage_b/README.md), [summary](cifar10_rtx_phase2_stage_b/summary.json) |
| E6 | Frozen Stage B sampling-temperature diagnostic | Visible source victims only | 5 temperatures, 3 folds; 9,000 dependent result rows; 376,142 calls | [Evidence index](cifar10_rtx_phase2_calibration/README.md), [summary](cifar10_rtx_phase2_calibration/summary.json) |
| E7 | D1/D2 residual ranking with greedy fallback | Source-only experiments described in the supplied report | D1: one seed; D2: seeds 223/227/229 | [Report, Section V-B and Table IV](../../reports/adversarial_robustness_report.pdf); standalone code/raw bundles absent from main |

E2 and E3 used held-out targets. E4–E6 made zero hidden-target attack calls; E7 is reported as source-only. A fold's omitted family is not evidence that target evaluation actually ran.

## What the metrics mean

- **Clean accuracy:** correct unperturbed predictions divided by the stated test cohort.
- **Certified fraction in E1:** the number certified divided by the selected clean-correct cohort. This is conditional robustness, not full-test-set certified accuracy. Baseline and robust models selected their cohorts separately.
- **Attack success rate, ASR(q):** successful untargeted attacks by total query q divided by eligible clean-correct cases. A smaller learned-attacker ASR can reflect a weaker attacker; it does not prove a safer victim.
- **ASR/query AUC:** normalized area under the success-rate curve over the query budget. Earlier success gives greater area. It is not ROC AUC.
- **Mean versus pooled ASR:** E3 tables average over seeds. RTX source tables use macro averages over conditions. Pooled successes/eligible cases can differ because cohort sizes differ.
- **Gain in percentage points:** 7.05% − 5.61% is a gain of 1.44 points using rounded entries; the unrounded Phase 1 values give about 1.45 points. It is not a gain of 1.45 percent relative to baseline.

The recurrent protocol counts the clean initialization query. A 25-call budget leaves at most 24 subsequent proposals. Rejected proposals still count. The older standalone patch environment has its own interface; see the audited study runner for these results.

## E1: a saved educational result

At ε = 0.05, the selected-cohort certified fraction increased from 6% to 62%, while clean test accuracy changed from 93.64% to 94.12%. Mean certified margin changed from −5.8963 to +0.7822.

The saved run used 8 baseline epochs and 12 robust fine-tuning epochs, robust-loss weight 0.12, and a linear radius curriculum. The current notebook has a wider network and different training settings. Its edited cells were not re-executed for this table. There is no independent reference-verifier or floating-point soundness audit.

## E2/E3: frozen cross-family transfer

All attacks operate in raw pixel space inside L∞ = 8/255. The main policy has 96 patch/channel/sign actions and uses a recurrent actor–critic. E3 adds dense margin rewards, family-level GroupDRO, two rotating source instances per family, and repeated seeds.

Controls include uniform random action and an episode-local score bandit. Score greedy proposes changes and keeps improvements to the true-class margin. In the M4 study, its 8/255 proposal with rollback differs from PPO's 2/255 proposal without rollback. Treat it as a strong reference, not an operator-matched causal ablation.

The initial E2 stochastic policy succeeded on 5/99 images versus random's 7/99. E3's three-seed mean PPO ASRs were 1.45%, 1.01%, and 1.65%, versus greedy's 13.55%, 15.49%, and 27.20% for the classical CNN, modern CNN, and transformer. The source phase recorded 91,800 model calls and 3,640 trainable sequences from 5,400 scheduled episodes. Not every scheduled episode is eligible for training.

All victim-quality gates passed in E3. The promotion rule still failed, and the result remains exploratory. The summary includes per-seed counts and Student-t intervals.

## E4: behavior cloning, PPO, and matched operators

Phase 1 fixes the proposal/rollback confound using one shared 2/255 operator with rollback, strengthens victim fitting, and adds behavior cloning from a privileged gradient teacher on owned source victims. Target gradients remain unavailable.

| Source method | Macro ASR | Macro query AUC |
| --- | ---: | ---: |
| BC + GroupDRO + PPO | 7.05% | 3.25% |
| BC only | 6.86% | 3.10% |
| PPO only | 5.69% | 2.55% |
| Score greedy | 5.61% | 2.47% |
| Random action | 5.60% | 2.46% |

The source gate required ASR and AUC gains of 5 and 2 percentage points in every condition, alongside other checks. Mean gains were smaller. BC validation accuracy was about 2.84%, below the 2.95% majority baseline. The workflow stopped before target attacks.

[Exact method rows](cifar10_rtx_phase1/method_summary.csv) · [Per-condition rows](cifar10_rtx_phase1/condition_metrics.csv).

## E5/E6: representation and sampling diagnostics

Stage B changes the observation to 536 dimensions, uses soft-gradient teacher targets and an action-conditioned actor, and runs 600 BC plus 600 scheduled PPO episodes per cell. It reached 6.01% macro ASR versus greedy's 6.44%. Only 1/12 conditions improved both ASR and AUC.

This exploratory screen required mean ASR and AUC gains of 1 and 0.5 points, improvements on the BC diagnostics, and a sufficiently large fraction of positive conditions. It failed. A screen pass would authorize only a larger source-only run, not hidden-target access. These are different criteria from Phase 1's strict source gate.

The calibration diagnostic then changes only sampling temperature on frozen checkpoints. Temperature 1.0 reproduces Stage B exactly. None of the five values matches greedy on both metrics in all folds. The 9,000 rows share images/victims and are not 9,000 independent observations; this one-seed diagnostic reports descriptive results.

## E7: report-derived findings

The report describes learning a residual correction to greedy and retaining a fallback. D1 improved a visible transformer result but regressed on classical-CNN query AUC. In D2 the selector chose always-fallback in every cell; exact equality with greedy therefore represents zero added gain, not an independently successful learned ranker.

These findings are included for completeness with their evidence status explicit. This repository snapshot cannot independently rerun D1/D2.

## Reproduction and integrity

[The reproduction walkthrough](../../research-notes/04-running-the-experiments.md) distinguishes fresh-clone feasibility runs from artifact-dependent RTX replay. Small configurations are pipeline checks, not reproductions of the full result tables.

Each RTX evidence directory contains SHA256SUMS. For example, from that directory:

~~~bash
sha256sum -c SHA256SUMS
~~~

The committed bundles include numerical evidence, configuration/provenance records, and artifact identities. They do not distribute all local policy and victim checkpoints. Matching checksums establish byte identity, not scientific validity. No new training, certification audit, or hardware benchmark is implied by this documentation update.
