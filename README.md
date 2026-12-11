# DeepPoly & learned adversarial attacks

**Can we prove that a classifier is robust—and can an attacker learn a strategy that works on a model it has never seen?**

This repository follows those two questions through a summer research internship at DA-IICT. We began by reading the original DeepPoly paper and several related papers, then implemented the methods to understand the details. From that work, I proposed a second direction: training a reinforcement-learning agent to attack neural networks and testing whether its strategy transfers across model families.

[Read the research report](reports/adversarial_robustness_report.pdf) · [Follow the walkthrough](research-notes/README.md) · [Inspect the results](research-notes/03-results.md) · [Run the code](research-notes/04-running-the-experiments.md)

## What we built

| Part | Question | Implementation |
| --- | --- | --- |
| DeepPoly on MNIST | Can bounds prove that every allowed perturbation preserves the correct prediction? | Symbolic affine bounds, ReLU relaxations, a certification check, and certification-aware training in [the notebook](deeppoly_mnist.ipynb) |
| Learned attacks on CIFAR-10 | Can a policy trained on two architecture families attack a third without further learning? | A recurrent PPO attacker, family-level GroupDRO weighting, patch actions, and [a frozen evaluation protocol](rl_transfer/research_protocol.py) |
| Experiment infrastructure | Are the comparisons fair and traceable? | Query accounting, shared eligible cohorts, checkpoint digests, matched controls in the RTX stages, source validation, and [committed evidence bundles](docs/research) |

The DeepPoly method comes from Singh et al.; implementing it was part of learning the subject. The RL direction was an idea I proposed during the internship. RL-based attacks already exist in the literature, so I do not claim to have invented them. The question here is specifically about frozen cross-family reuse under a limited score-query budget.

The report credits **Prashit Vora, Jeetraj, and Prof. Manik Lal Das**. This is collaborative research; the personal account above identifies the origin of the RL direction rather than claiming sole authorship of every component.

## Results at a glance

### 1. DeepPoly training improved the saved MNIST result

At an L∞ radius of 0.05:

| Measure | Cross-entropy baseline | DeepPoly-trained |
| --- | ---: | ---: |
| Clean test accuracy | 93.64% | 94.12% |
| Certified fraction of the selected clean-correct cohort | 6% | 62% |
| Mean certified margin | −5.8963 | +0.7822 |

These are **saved educational results**, using each model's own first 100 correctly classified test images. The cohorts differ, and the verifier has not had an independent floating-point soundness audit. The notebook's current wider configuration was edited after that run and was not re-executed for these numbers. See [the exact setup and limitations](research-notes/01-deeppoly.md).

### 2. The learned attacker did not establish a transfer advantage

Three seeds × three held-out families; CIFAR-10; 25 total score calls per image, including initialization; L∞ radius 8/255.

| Held-out family | Frozen PPO | Random actions | Score bandit | Score greedy |
| --- | ---: | ---: | ---: | ---: |
| Classical CNN | 1.45% | 1.74% | 1.17% | **13.55%** |
| Modern CNN | 1.01% | 1.29% | 2.50% | **15.49%** |
| Patch transformer | 1.65% | 1.84% | 4.02% | **27.20%** |

Values are mean attack success rates across seeds 17, 29, and 41. The policy remained frozen during deployment. In this pilot, score greedy also used a larger proposal and rollback, so this table is a comparison with a strong reference, not a clean isolation of the learning algorithm. [Per-seed results and intervals](docs/research/cifar10_m4_study_summary.md).

![Attack success across the three held-out model families](docs/research/figures/cifar10_m4_study_asr.svg)

### 3. Later studies tested learning before reopening hidden targets

The RTX experiments used stronger victims, a 50-call budget, and a shared 2/255 proposal with rollback for learned and control methods.

| Stage | What changed | Outcome |
| --- | --- | --- |
| Phase 1 | Gradient-teacher behavior cloning, PPO, component ablations; 30 fold/seed runs | Hybrid ASR 7.05% vs. greedy 5.61%, but the required source gains and BC criteria were not met |
| Phase 2 Stage B | Richer observations, soft distillation, action-conditioned actor | Learned ASR 6.01% vs. greedy 6.44%; screen failed |
| Calibration | Five sampling temperatures for frozen Stage B policies | No temperature repaired performance across all folds |
| D1 / D2 residual ranking | Learn a correction to greedy, with a fallback | D1 had mixed source results; D2 always fell back to greedy and added zero gain |

Phase 1, Stage B, and calibration have [code and compact evidence in this repository](research-notes/03-results.md#where-the-evidence-lives). **D1/D2 are reported in the supplied PDF; their standalone implementation and raw evidence are not present in this main-branch snapshot.** Their numbers should be read with that distinction in mind.

The later RTX workflow made **zero hidden-target attack calls**. Earlier M4 target evaluations did take place; “zero” refers to the later workflow, not to the entire project.

## What the work taught us

The useful outcome was learning where the approach stopped working. In the M4 study, the learned policy stayed near random while score greedy found many more attacks. Later source-side checks showed that richer observations, teacher supervision, and temperature changes did not establish the required advantage. The report's final fallback experiment preserved the baseline but added nothing.

This points toward establishing source-task competence and testing individual design changes before scaling the experiment. It does not show that RL attacks or cross-model transfer fail in general.

DeepPoly and the attacker were studied separately. We have **not** demonstrated an RL attack against a DeepPoly-certified model, nor evaluated frontier language models.

## A guided route through the project

1. [How DeepPoly works here](research-notes/01-deeppoly.md): bounds, ReLU cases, the training loss, and the saved MNIST run.
2. [How the attacker works](research-notes/02-the-attacker.md): observations, actions, reward functions with examples, PPO, and GroupDRO.
3. [What happened in the experiments](research-notes/03-results.md): the progression from pilot to source-only diagnostics, with evidence and caveats.
4. [Running and inspecting the experiments](research-notes/04-running-the-experiments.md): installation, entry points, output files, and reproducibility limits.

For the original detailed command and experiment reference, see [the preserved previous README](research-notes/experiment-reference.md).

## Quick start

Use Python 3.10+ and [uv](https://docs.astral.sh/uv/). From a checkout:

~~~bash
git clone https://github.com/jeetrex17/deeppoly.git
cd deeppoly
uv sync --extra vision --extra analysis --extra notebook --extra test
uv run pytest -q
~~~

To check that the CIFAR pipeline runs:

~~~bash
uv run python -m rl_transfer.cifar_cli \
  --config configs/rl_transfer/cifar10_m4_quick.json \
  --device auto
~~~

This downloads CIFAR-10 and trains small models. It is a feasibility run, not a reproduction of the result tables. CPU execution is supported but slower; automatic selection can use available accelerator backends. The recorded studies used Apple M4/MPS and RTX 2080 Ti/CUDA.

## Code map

| Start here | What to look for |
| --- | --- |
| [deeppoly_mnist.ipynb](deeppoly_mnist.ipynb) | Bound propagation, certified margins, and robust training |
| [adversarial_game.py](adversarial_game.py) | Separate PGD/adversarial-training experiment |
| [rl_transfer/rewards.py](rl_transfer/rewards.py) | Dense margin reward and legacy alternatives |
| [rl_transfer/actions.py](rl_transfer/actions.py) | Patch catalog and L∞ projection |
| [rl_transfer/recurrent.py](rl_transfer/recurrent.py) | GRU actor–critic and PPO update |
| [rl_transfer/research_protocol.py](rl_transfer/research_protocol.py) | Observation construction, source training, frozen attacks |
| [rl_transfer/operator.py](rl_transfer/operator.py) | Shared acceptance/rollback contract |
| [rl_transfer/population.py](rl_transfer/population.py) | Balanced family scheduling and GroupDRO weights |
| [configs/rl_transfer](configs/rl_transfer) | Stage-specific budgets and hyperparameters |
| [tests](tests) | Reward, protocol, source isolation, artifact, and evaluation checks |

The older DQN, rotation, and speech notebooks are exploratory prototypes. They are not evidence for the completed PPO transfer study. The zero-knowledge direction in [research_idea.md](research_idea.md) is a proposal, not a completed system.

## Report and reading

- **[Adversarial Robustness Across Verification and Transfer in Deep Neural Classifiers](reports/adversarial_robustness_report.pdf)** — the supplied research report, preserved as a PDF. [Original Drive copy](https://drive.google.com/file/d/1GwQyHNtJDsBsAScJ2gA_QL0i3A6nT3Ak/view). This repository does not claim peer-reviewed publication.
- **DeepPoly:** Singh et al., *An Abstract Domain for Certifying Neural Networks*, POPL 2019. [Reference implementation](https://github.com/eth-sri/eran); [paper copy](resarch-paper/DeepPoly.pdf).
- The report contains the attack and verification bibliography, including PGD, SimBA, PPO, GroupDRO, and related RL attacks. [Other papers studied](resarch-paper).

The attack code is for robustness experiments on public benchmarks and models researchers own or have permission to test.
