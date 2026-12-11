# 4. Running and inspecting the experiments

[Walkthrough index](README.md) · [Previous: results](03-results.md)

You can read the committed evidence without training anything. A fresh run is useful for understanding the pipeline, but it is important to choose the configuration corresponding to the result you want to inspect.

## Install from the repository root

Python 3.10+ is required by [pyproject.toml](../pyproject.toml). With [uv](https://docs.astral.sh/uv/):

~~~bash
git clone https://github.com/jeetrex17/deeppoly.git
cd deeppoly
uv sync --extra vision --extra analysis --extra notebook --extra test
~~~

The extras include vision dependencies, analysis/plotting libraries, Jupyter support, and tests. PyTorch accelerator support still depends on the platform and installed build. The recorded hardware was Apple M4/MPS and NVIDIA RTX 2080 Ti/CUDA; the CLI also accepts CPU.

## Inspect before computing

For a quick reading path, open:

1. [The MNIST notebook](../deeppoly_mnist.ipynb), including its saved outputs.
2. [The three-seed study summary](../docs/research/cifar10_m4_study_summary.md), which includes per-seed counts and intervals.
3. [Stage B's evidence index](../docs/research/cifar10_rtx_phase2_stage_b/README.md), which explains the raw numerical bundles and input checksums.
4. [The supplied report](../reports/adversarial_robustness_report.pdf), which also covers D1/D2.

Each RTX evidence directory has a SHA256SUMS file. On a system with sha256sum, verify a bundle from inside its directory:

~~~bash
cd docs/research/cifar10_rtx_phase2_stage_b
sha256sum -c SHA256SUMS
~~~

Return to the repository root before running the commands below. A matching checksum proves that the bundle's bytes match its recorded hashes; it does not prove the scientific interpretation.

## Run the existing checks

~~~bash
uv run pytest -q
~~~

The test suite covers rewards, action projection, source isolation, query/evaluation accounting, checkpoint and manifest handling, and reporting. Passing tests is distinct from reproducing the empirical performance.

## First execution: a small feasibility run

~~~bash
uv run python -m rl_transfer.cifar_cli \
  --config configs/rl_transfer/cifar10_m4_quick.json \
  --device auto
~~~

This configuration enables CIFAR-10 download and trains small victims. It uses a 2×2 action grid, seed 7, and a short training budget. It is intentionally not the 4×4, three-seed dense-reward study behind the main result table.

You can explicitly select a backend with --device cpu, --device mps, or --device cuda when that backend is available.

## Re-run the three-seed M4 study

~~~bash
uv run python -m rl_transfer.cifar_study_cli \
  --config configs/rl_transfer/cifar10_m4_study.json \
  --device auto
~~~

The study config points to [cifar10_m4_iteration.json](../configs/rl_transfer/cifar10_m4_iteration.json). Together they specify three held-out families, seeds 17/29/41, 600 scheduled policy episodes per run, the dense reward, and 25 total calls. The recorded run took about 114 minutes on its M4 setup; that is historical runtime, not a runtime promise.

For a smaller three-fold diagnostic:

~~~bash
uv run python -m rl_transfer.cifar_study_cli \
  --config configs/rl_transfer/cifar10_m4_study_quick.json \
  --device auto
~~~

Results from the short diagnostic should not replace the full study results.

## Re-run the DeepPoly notebook

~~~bash
uv run jupyter lab deeppoly_mnist.ipynb
~~~

Read the configuration cell before executing it. It sets RESET_MODELS to true and uses the newer, wider network. Executing the current notebook trains that revised setup; it does not reproduce the earlier saved 6% → 62% result configuration.

To reproduce the earlier setup, make a separate copy and use the settings recorded in [the DeepPoly chapter](01-deeppoly.md), including the earlier curriculum schedule. Save fresh outputs separately and state the evaluation denominator. Do not label old stored outputs as results of the revised code.

The notebook writes MNIST data and model checkpoints relative to the directory in which it runs.

## Why later RTX replay is not a one-command fresh-clone task

The locked Stage B configuration expects an authenticated Phase 1 victim cache and a specific study manifest hash under output/rl_transfer. Those large checkpoints are not included in the repository.

The source-only entry point is:

~~~bash
uv run python -m rl_transfer.phase2_screen_cli \
  --config configs/rl_transfer/cifar10_rtx_phase2_screen.json \
  --dry-run
~~~

Even the plan validates configuration and artifact prerequisites; without the required manifest/cache it can stop. Remove --dry-run only when the expected source artifacts are available and verified. This CLI has no target-evaluation mode.

A newly trained victim bank would be a new experiment with new artifact identities, not a byte-for-byte replay of the recorded screen. Do not change locked hashes just to make validation pass.

The [preserved experiment reference](experiment-reference.md) contains the longer Stage A, Stage B, calibration, and evidence-export command sequences. Those commands likewise assume the relevant local artifacts exist.

D1/D2 are currently documented through the supplied report. Their standalone code and raw artifacts are absent from main, so this checkout cannot independently rerun those stages.

## What gets written, and what allows a run to resume?

The CIFAR configurations place data under data/cifar10 and generated runs under output/rl_transfer. Depending on the runner and stage, artifacts include:

| Artifact | Purpose |
| --- | --- |
| Policy/victim checkpoints | Weights and saved training state |
| Run or study manifests | Configuration, splits, method identities, progress, and outcomes |
| Result JSONL | Per-image attack outcomes and query counts |
| Query traces | Selected trajectories for inspection |
| SHA-256 sidecars | Bind saved records to their expected contents |
| Reports and figures | Human-readable summaries generated from recorded evidence |

Resume checks validate configuration and code fingerprints, split identities, and checkpoint bindings. A changed setup can correctly invalidate a cache. The runner should not silently mix old results with new code.

For a completed full M4 study, the existing report entry point is:

~~~bash
uv run python -m rl_transfer.study_report \
  --input output/rl_transfer/cifar10_m4_studies/cifar10-m4-study/study_manifest.json \
  --output-dir docs/research
~~~

That output directory contains committed evidence. Use a separate destination when generating a new experiment's report so that historical results remain identifiable.

## Reading failures correctly

- A victim-quality failure means the model did not meet the run's minimum clean-accuracy requirement.
- A source-competence failure means the learned attacker did not meet the prespecified source criteria.
- An integrity failure means an artifact, cohort, budget, or identity check disagreed; it should be resolved before interpreting performance.
- A failed promotion gate is a decision about the tested candidate and protocol. It is not a claim that no attack exists.

Some MPS operations can remain nondeterministic even when deterministic execution is requested in warning mode. Seeds help describe a run; checkpoint digests identify the exact artifacts. Use the original evidence and environment records when comparing results.
