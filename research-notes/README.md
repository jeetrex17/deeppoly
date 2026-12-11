# From reading DeepPoly to testing a learned attacker

This is a walkthrough of the research behind the repository. It explains the choices that are hard to reconstruct by opening a notebook or reading a result table on its own.

We started the internship by reading DeepPoly and several related papers. Implementing the bounds was a way to check our understanding. The question then widened: if a verifier tries to rule out every attack in a small input region, could a learned attacker discover useful ways to search that region?

The RL direction grew from an idea proposed during the internship. The work is collaborative, as credited in [the report](../reports/adversarial_robustness_report.pdf). That origin is different from a claim that RL attacks are new: the report discusses existing work, and the narrower question here concerns frozen transfer to an unseen architecture family.

## Read in order, or start with your question

| Question | Notes |
| --- | --- |
| What does DeepPoly actually compute? | [1. Bounds, training, and the MNIST experiment](01-deeppoly.md) |
| What does the RL agent see, do, and get rewarded for? | [2. The attacker, step by step](02-the-attacker.md) |
| Did it work, and what changed after it failed? | [3. Results and interpretation](03-results.md) |
| How can I run or inspect it? | [4. Running the experiments](04-running-the-experiments.md) |

The short answer to “did it work?” is different for the two studies. The saved MNIST run showed a larger certified fraction after bound-aware training, with important cohort and numerical caveats. The attack experiments did not establish a learned transfer advantage. That negative result is part of the account, rather than something to hide behind the method description.

## Three distinctions to keep in mind

**An attack failure is not a proof of safety.** It may mean the attacker searched badly. A sound certificate instead covers every input inside its stated region.

**A changing hidden state is not a changing policy.** During frozen evaluation, the recurrent attacker can remember responses inside an episode. Its persistent parameters and configuration cannot change.

**A report and a rerunnable artifact are different kinds of evidence.** The current main branch includes the M4, Phase 1, Stage B, and calibration implementations and evidence. The newly supplied report also describes D1/D2 residual experiments; their standalone code and raw bundles are not in this snapshot. We identify those as report-only findings throughout these notes.

The [previous README](experiment-reference.md) is preserved for readers who need the longer command reference and historical experiment detail.
