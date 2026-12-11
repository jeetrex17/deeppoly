# 3. Results: what worked, what did not, and what we can claim

[Walkthrough index](README.md) · [Previous: the attacker](02-the-attacker.md) · [Next: running the code](04-running-the-experiments.md)

The attack result is negative. The experiments became more informative as the protocol separated “the policy has not learned the source task” from “the policy learned the source task but did not transfer.”

The [research report](../reports/adversarial_robustness_report.pdf) brings the verification and attack studies together. The [DeepPoly chapter](01-deeppoly.md) explains the saved MNIST result and its limits. This chapter follows the attack experiments.

## First, define the measurements

**Attack success rate, ASR(q):** the fraction of eligible clean-correct images for which the attack has caused a wrong prediction by total call q.

**Normalized ASR/query AUC:** a summary of the ASR curve across the query budget. An attack that succeeds sooner gets more area. This is not an ROC AUC.

**Executed-action entropy:** how spread out the chosen actions are, normalized by the maximum entropy. A histogram close to uniform is a diagnostic, not proof by itself that every decision was random.

Reported family values are means across runs unless stated otherwise. A mean over seeds is different from pooling all images, especially when eligible sample counts differ. All percentages below use the evidence's stated denominator.

## The initial M4 feasibility pilot

The first bounded pilot trained on a classical CNN and a modern CNN, then froze the policy for a held-out patch transformer:

| Method | Successes / eligible images | ASR at 25 calls |
| --- | ---: | ---: |
| Fixed action | 1 / 99 | 1.0% |
| Deterministic RL | 2 / 99 | 2.0% |
| Stochastic RL | 5 / 99 | 5.1% |
| Random actions | 7 / 99 | 7.1% |

The frozen policy's digest stayed unchanged. That verifies an important part of the protocol, but it does not make the performance positive: random actions still did better.

The victims were modestly fitted, including 42.5% validation accuracy for the transformer. This was a pipeline and feasibility result, not a basis for a broad transfer claim. [Pilot report](../docs/research/cifar10_m4_pilot_summary.md).

## The three-seed M4 study

The next study strengthened victim fitting, used two source instances per family, added dense margin rewards, and evaluated all three held-out directions with three seeds.

| Item | Value |
| --- | --- |
| Dataset | CIFAR-10 |
| Held-out families | Classical CNN, modern CNN, patch transformer |
| Policy seeds | 17, 29, 41 |
| Runs | 9 |
| Scheduled PPO episodes | 5,400 total |
| Trainable sequences | 3,640 |
| Source-model calls | 91,800 |
| Eligible target image/run cases | 1,859 per method |
| Budget | 25 total score calls |
| Radius | L∞ = 8/255 |
| Runtime | About 1 h 54 min on Apple M4/MPS |

Not every scheduled episode produces a training sequence: an assigned source victim can already misclassify the clean image.

### Frozen target ASR

| Held-out family | PPO | Random | Bandit | Greedy |
| --- | ---: | ---: | ---: | ---: |
| Classical CNN | 1.45% | 1.74% | 1.17% | 13.55% |
| Modern CNN | 1.01% | 1.29% | 2.50% | 15.49% |
| Transformer | 1.65% | 1.84% | 4.02% | 27.20% |

![Frozen attack success by family](../docs/research/figures/cifar10_m4_study_asr.svg)

The learned policy did not exceed random on any family mean. Score greedy was much stronger. The aggregate executed-action entropy was 0.988–0.994, and the report records only 64 successful attacks in 3,640 trainable source episodes. Together these observations suggest a source-learning problem worth examining before blaming unseen-family transfer.

There is a comparison limitation: the pilot greedy reference used 8/255 proposals with rollback; PPO used 2/255 without rollback. The result does not isolate “greedy versus learning” under one transition rule. This motivated the matched operator used later.

The compact report contains per-seed counts and Student-t intervals. Three seeds, custom small architectures, a narrow budget, and one held-out instance per family/seed limit generalization. The study remains exploratory. [Full summary](../docs/research/cifar10_m4_study_summary.md).

## RTX Phase 1: establish source competence first

The RTX phase used stronger fitted victims, 50 calls, and a common 2/255 proposal with margin-based rollback. It added behavior cloning from a gradient teacher on owned source victims, followed by PPO and GroupDRO, and compared component ablations.

Thirty fold/seed runs completed in 16.26 hours. Source validation covered both exact source instances and new instances of seen families.

| Source-side method | ASR | Query AUC |
| --- | ---: | ---: |
| BC + GroupDRO + PPO | 7.05% | 3.25% |
| BC only | 6.86% | 3.10% |
| PPO only | 5.69% | 2.55% |
| Score greedy | 5.61% | 2.47% |
| Random action | 5.60% | 2.46% |

The hybrid's mean gain over greedy was 1.45 percentage points in ASR and 0.78 in AUC. The locked source criterion required 5 and 2 points in every condition, and the BC validation accuracy was 2.84%, below the 2.95% majority baseline.

Small positive aggregate gains were therefore insufficient. The source gate failed and hidden-target attack calls stayed at zero. These are source results, not transfer results.

## Stage B: richer state and a shared action scorer

Stage B tested a 536-dimensional observation, normalized soft-gradient distillation, and an action-conditioned actor. It used one development seed across three folds, with 600 BC episodes and 600 scheduled PPO episodes per cell.

| Measure | Observed |
| --- | ---: |
| Stochastic learned ASR | 6.01% |
| Score-greedy ASR | 6.44% |
| Random-action ASR | 6.12% |
| Deterministic learned ASR | 0.83% |
| Source conditions positive on both ASR and AUC | 1 / 12 |
| Mean soft top-5 gain over validation oracle | −3.99 percentage points |

The screen failed. In particular, the policy did produce attacks; it just did not establish a reliable advantage over the controls. Deterministic performance was worse, and the teacher-prediction diagnostics also failed.

## Calibration: could the policy simply be sampled badly?

The next diagnostic froze the three Stage B checkpoints and varied sampling temperature over 0.25, 0.50, 0.75, 1.00, and 1.50.

It completed 9,000 source result rows and 376,142 source calls. Temperature 1.00 reproduced the verified Stage B rows exactly.

| Setting | Macro source ASR | Macro query AUC |
| --- | ---: | ---: |
| Greedy reference | 6.435% | 2.995% |
| Temperature 0.25 | 5.432% | 2.628% |
| Temperature 0.50 | 6.106% | 2.752% |
| Temperature 0.75 | 6.236% | 2.874% |
| Temperature 1.00 | 6.007% | 2.683% |
| Temperature 1.50 | 6.321% | 2.810% |

![Temperature diagnostic gains relative to greedy](../docs/research/cifar10_rtx_phase2_calibration/mean_gain_by_temperature.svg)

No setting matched greedy on both metrics in every fold. This closes that particular five-value temperature repair for those frozen checkpoints. It does not establish the underlying cause or rule out all calibration methods.

## D1/D2: keep greedy and learn only a correction

**Evidence status:** these later experiments are described in Section V-B and Table IV of the supplied PDF. Their standalone implementation and raw result bundles are not present on the inspected main branch. The values below are report-derived, not independently recomputed here.

The candidate used greedy as a prior and learned a residual ranking. A confidence threshold allowed it to fall back to greedy.

| Stage | Source family | Greedy ASR | Learned ASR | Greedy AUC | Learned AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| D1 | Classical CNN | 6.98% | 6.98% | 3.70% | 2.72% |
| D1 | Transformer | 8.33% | 11.11% | 5.14% | 5.89% |
| D2 | Classical CNN | 5.24% | 5.24% | 2.29% | 2.29% |
| D2 | Transformer | 9.13% | 9.13% | 4.79% | 4.79% |

D1 used one seed with the modern-CNN family held out. Its visible transformer result improved, but the classical-CNN AUC regressed, so the worst-family competence check failed and the PPO continuation was skipped.

D2 used new seeds 223, 227, and 229. The selector chose always-fallback in all six cells. Exact equality with greedy therefore means the learned correction was never used; it is not evidence that the ranker independently learned an equally good policy. Gains were zero, and the report says neither further source-only PPO nor hidden-target evaluation was authorized.

## Where the evidence lives

| Stage | Evidence |
| --- | --- |
| Initial feasibility pilot | [Summary](../docs/research/cifar10_m4_pilot_summary.md), [aggregate JSON](../docs/research/cifar10_m4_pilot_results.json) |
| Three-seed M4 study | [Summary with intervals](../docs/research/cifar10_m4_study_summary.md), [detailed JSON](../docs/research/cifar10_m4_study_results.json) |
| RTX Phase 1 | [Evidence index](../docs/research/cifar10_rtx_phase1/README.md), condition tables, diagnostics, hashes |
| Stage B | [Evidence index](../docs/research/cifar10_rtx_phase2_stage_b/README.md), raw numerical records and compact manifests |
| Calibration | [Evidence index](../docs/research/cifar10_rtx_phase2_calibration/README.md), temperature/fold tables and hashes |
| D1/D2 | [Supplied report](../reports/adversarial_robustness_report.pdf), Section V-B / Table IV; standalone artifacts absent from main |

The large local policy/victim checkpoints are not all distributed with the repository. Committed hashes identify them but cannot recreate missing weights. See [running the experiments](04-running-the-experiments.md) before attempting to reproduce a later stage.

## What follows from these results?

The tested recurrent attacker did not establish a transferable advantage in the M4 study. Later RTX stages failed their source requirements before new target evaluation. Score feedback and patch actions could find attacks, but the tested learned methods did not consistently exploit them better than a simple reference.

It is still unclear how much of the problem comes from observations, teacher objectives, optimization, exploration, or the action design. Several changes were made together between stages, so they cannot be assigned individual causal credit.

A useful next experiment would isolate one change using successful greedy demonstrations and a fixed operator, first checking exact source instances and unseen instances from seen families. Only a source-competent candidate should justify a fresh held-out evaluation. Adding standard attacks and victim architectures would strengthen the comparison.

Neither the low learned ASR nor failed promotion proves model safety. No study here establishes behavior on frontier language models, and the RL attacker was not evaluated against the DeepPoly-trained defense.
