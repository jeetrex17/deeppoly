# Neural Network Robustness: DeepPoly & Cross-Model RL Attacks

**A research internship on proving robustness, learning adversarial attacks, and testing whether an attack policy transfers to an unseen model architecture.**

This work began at DA-IICT by reading the original DeepPoly paper and several related papers, then implementing the methods to understand them. **Prashit Vora proposed the project's RL direction:** train an agent to choose adversarial perturbations, then freeze its learned policy and test it on a model family it had never trained against.

[Research report](reports/adversarial_robustness_report.pdf) · [Experiment and benchmark guide](docs/research/BENCHMARKS.md) · [Methods walkthrough](research-notes/README.md)

**Research team:** Prashit Vora and Jeetraj, mentored by Prof. Manik Lal Das. The RL proposal is Prashit's contribution to the research direction; the implementation and experiments are presented as collaborative work. Existing RL attack literature is discussed in the report; no field-wide priority claim is made.

## What we investigated

| Question | What we built | What we measured |
| --- | --- | --- |
| Can a verifier rule out every allowed perturbation? | Educational DeepPoly for MNIST ReLU networks and a differentiable bound-based training loss | Clean accuracy, fraction certified in selected clean-correct cohorts, certified margins |
| Can an RL attacker reuse its strategy on an unseen architecture? | Recurrent PPO with patch actions and GroupDRO source-family weighting | Attack success, query efficiency, and frozen cross-family transfer |
| Can we improve source learning enough to justify further transfer tests? | Behavior cloning, component ablations, richer observations, an action-conditioned actor, and temperature diagnostics | Gains over controls and prespecified continuation criteria |

The verification and attack studies are separate. The RL agent was not evaluated against the DeepPoly-trained defense, and no frontier language models were evaluated.

## Our RL research idea

We wanted to learn the **search strategy**, rather than generate just one adversarial image. The agent observes the classifier's scores, chooses its next perturbation, and learns from the outcome. The research question is whether that experience survives an architecture change without further training.

~~~text
Classical CNN + Modern CNN  -> freeze policy -> Patch transformer
Classical CNN + Transformer -> freeze policy -> Modern CNN
Modern CNN + Transformer   -> freeze policy -> Classical CNN
~~~

For the main 4×4 grid, 16 patches × 3 RGB channels × 2 signs give **96 actions**. Proposals are projected into an L∞ ball of radius 8/255 around the original image. The GRU uses score feedback and episode history; later variants add action history and image-patch statistics.

The dense reward in the three-seed study is:

~~~text
margin = probability(correct class) - largest rival probability
reward = 5 × (previous margin - proposal margin)
         + 2 × misclassification - 0.01
~~~

This rewards progress toward a wrong prediction, adds a success bonus, and charges for each query. [Implementation](rl_transfer/rewards.py) · [Worked examples and training details](research-notes/02-the-attacker.md).

During frozen target evaluation, the attacker sees scores, not target gradients or weights. Episode memory can change, but persistent policy parameters stay fixed. Every call, including initialization and rejected proposals, counts against the budget.

## Benchmarks and main results

### DeepPoly: saved MNIST experiment

| Measure | Cross-entropy baseline | Bound-aware training |
| --- | ---: | ---: |
| Clean test accuracy | 93.64% | 94.12% |
| Certified fraction at ε = 0.01 | 93% | 97% |
| Certified fraction at ε = 0.03 | 40% | 84% |
| Certified fraction at ε = 0.05 | 6% | 62% |
| Mean certified margin at ε = 0.05 | −5.8963 | +0.7822 |

**Denominator:** each model's own first 100 correctly classified test images. These percentages are conditional on different selected cohorts, not certified accuracy over the full test set. This is an educational implementation without an independent floating-point soundness audit.

The stored results came from an earlier 784 → 64 → 32 → 10 network. The current wider notebook configuration was edited afterward and did not produce these numbers. [Exact setup and limitations](research-notes/01-deeppoly.md) · [Notebook](deeppoly_mnist.ipynb).

### RL transfer: three seeds and three held-out families

**CIFAR-10 · seeds 17, 29, 41 · 9 runs · 25 total score calls per image · L∞ = 8/255.** Evaluation covered 1,859 eligible clean-correct image/run cases per method. Values are mean attack success rates across seeds.

| Held-out family | Frozen PPO | Random actions | Score bandit | Score greedy |
| --- | ---: | ---: | ---: | ---: |
| Classical CNN | 1.45% | 1.74% | 1.17% | 13.55% |
| Modern CNN | 1.01% | 1.29% | 2.50% | 15.49% |
| Patch transformer | 1.65% | 1.84% | 4.02% | 27.20% |

![Attack success by held-out model family](docs/research/figures/cifar10_m4_study_asr.svg)

**Finding:** the tested RL policy did not establish a transfer advantage. Its mean ASR was below random in every family, while score greedy was much stronger. The promotion criteria were not met.

**Comparison limit:** greedy used larger 8/255 proposals with rollback; PPO used 2/255 without rollback. Equal query budgets did not make the operators identical. Later RTX experiments matched them. The victims are custom small models, not a standard pretrained-model or state-of-the-art attack benchmark.

[Per-seed counts and confidence intervals](docs/research/cifar10_m4_study_summary.md) · [Detailed results](docs/research/cifar10_m4_study_results.json) · [Configuration](configs/rl_transfer/cifar10_m4_study.json).

### Later RTX studies: establish learning before reopening hidden targets

These stages used stronger fitted victims, 50 calls, and a shared 2/255 proposal with rollback. Their metrics are **source-side results**, not held-out-family transfer results.

| Experiment | Scope | Result | Decision |
| --- | --- | --- | --- |
| Phase 1: behavior cloning + GroupDRO + PPO, with ablations | 30 fold/seed runs; exact-source and new-instance slices | Hybrid ASR 7.05% vs. greedy 5.61%; AUC 3.25% vs. 2.47% | Mean gains did not meet source and BC criteria |
| Stage B: richer observations, soft teacher targets, shared action scorer | 3 folds, 1 development seed, 12 conditions | Learned ASR 6.01% vs. greedy 6.44%; 1/12 conditions improved both ASR and AUC | Screen failed |
| Calibration: five temperatures for frozen Stage B policies | 9,000 result rows; 376,142 source calls | No temperature matched greedy on both metrics in every fold | Tested repair failed |
| D1/D2: residual correction to greedy with fallback | Source-only results described in the report | D1 mixed; D2 always fell back to greedy and added zero gain | No further target test; standalone code/raw bundles absent from this snapshot |

**Zero hidden-target attack calls were made in the later RTX workflow.** Earlier M4 target evaluations did take place. The later stages stopped because source-learning requirements were not met.

[Benchmark guide and exact evidence](docs/research/BENCHMARKS.md) · [Full experiment narrative](research-notes/03-results.md).

## What this work contributes to AI safety

- **Implementation:** understanding certification through symbolic bounds, ReLU relaxations, and bound-aware training.
- **Research direction:** testing frozen reuse of a learned attack strategy across architecture families.
- **Evaluation infrastructure:** shared eligible cohorts, query traces, policy digests, source/target separation, matched RTX operators, and checksummed evidence.
- **A documented negative result:** the tested learned attackers did not establish the required advantage. Source-task competence and policy design need work before stronger transfer claims or larger runs.

An unsuccessful attacker does not establish safety. These findings concern the tested datasets, models, operators, and budgets; they do not rule out RL attacks or transferable attacks in general.

## Read or run the project

| Start here | Purpose |
| --- | --- |
| [Research report](reports/adversarial_robustness_report.pdf) | Collaborative write-up; no peer-reviewed publication status is claimed |
| [Benchmark guide](docs/research/BENCHMARKS.md) | Settings, metric definitions, baselines, and evidence locations |
| [DeepPoly walkthrough](research-notes/01-deeppoly.md) | Bounds, robust loss, and saved MNIST experiment |
| [RL walkthrough](research-notes/02-the-attacker.md) | State, actions, rewards, PPO, and GroupDRO |
| [Results walkthrough](research-notes/03-results.md) | Experiment progression and interpretation |
| [Reproduction guide](research-notes/04-running-the-experiments.md) | Fresh-clone runs, artifact prerequisites, and limits |

Use Python 3.10+ and [uv](https://docs.astral.sh/uv/) from the repository root:

~~~bash
uv sync --extra vision --extra analysis --extra notebook --extra test
uv run pytest -q

# Pipeline check; does not reproduce the tables.
uv run python -m rl_transfer.cifar_cli \
  --config configs/rl_transfer/cifar10_m4_quick.json \
  --device auto

# Full three-seed M4 study configuration.
uv run python -m rl_transfer.cifar_study_cli \
  --config configs/rl_transfer/cifar10_m4_study.json \
  --device auto
~~~

The CIFAR configurations download data. Recorded hardware was M4/MPS and RTX 2080 Ti/CUDA. Some later stages require local checkpoints not distributed here; the committed evidence can be inspected without retraining.

Core code: [rewards](rl_transfer/rewards.py), [actions/projection](rl_transfer/actions.py), [GRU/PPO](rl_transfer/recurrent.py), [frozen protocol](rl_transfer/research_protocol.py), [operator matching](rl_transfer/operator.py), [family weighting](rl_transfer/population.py), [tests](tests).

## Background and scope

DeepPoly is the method of Singh et al., *An Abstract Domain for Certifying Neural Networks*, POPL 2019. [Reference implementation](https://github.com/eth-sri/eran) · [Paper studied](resarch-paper/DeepPoly.pdf). The report contains the related verification, PGD, SimBA, PPO, GroupDRO, and RL-attack bibliography.

The DQN, rotation, and speech notebooks are exploratory prototypes. The zero-knowledge direction in [research_idea.md](research_idea.md) is a proposal. These are not additional completed PPO results. [The previous detailed experiment reference](research-notes/experiment-reference.md) remains available.

Attack code is intended for authorized robustness research on public benchmarks or models researchers own or have permission to test.
