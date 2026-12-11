# 2. The attacker, step by step

[Walkthrough index](README.md) · [Previous: DeepPoly](01-deeppoly.md) · [Next: results](03-results.md)

The RL direction began with a question: could an attacker learn something reusable from several models, then use it on a model from a different architecture family?

That is different from training and testing an agent against the same classifier. An agent might exploit one model's peculiarities without learning a strategy that survives a change of architecture. We therefore separate source training from frozen target evaluation.

## What “transfer” means here

For each fold, two of the three families are sources and the third is held out:

~~~text
Classical CNN + Modern CNN  -> frozen policy -> Patch transformer
Classical CNN + Transformer -> frozen policy -> Modern CNN
Modern CNN + Transformer   -> frozen policy -> Classical CNN
~~~

The M4 study repeats these folds with seeds 17, 29, and 41. The model families are custom CIFAR-scale architectures; the “transformer” is a small patch transformer, not a frontier language model.

The target returns class scores. The attacker does not get target gradients, weights, activations, or architecture metadata. Source-side teacher training in the later RTX stages can use gradients of owned source victims. Those privileges do not extend to the hidden target.

## An episode is one image

An episode starts by querying the clean image. If the model already gets it wrong, it is not an eligible attack example. Otherwise the attacker proposes changes until it causes a wrong prediction or exhausts its query budget.

In the M4 study, 25 means **25 total calls**, including the clean initialization. At most 24 subsequent proposals fit in that budget. Rejected proposals still cost calls. The recurrent study uses the audited protocol in [research_protocol.py](../rl_transfer/research_protocol.py); the older [PatchAttackEnv](../rl_transfer/environment.py) is a separate interface with its own step accounting and observation vector.

The classifier is fixed during an episode. During policy training, the agent learns from rewards. During target evaluation, its persistent parameters stay frozen. Its GRU hidden state can change as it sees responses, just as an ordinary recurrent model carries inference-time memory.

## What can the agent do?

For the 4×4 grid used in the main study:

- Choose one of 16 spatial patches.
- Choose one RGB channel.
- Choose a positive or negative update.

That gives 16 × 3 × 2 = **96 discrete actions**. On a 32×32 image, each spatial patch is 8×8 pixels. The standard policy proposal changes its selected channel-patch by ±2/255.

After the update, [apply_action](../rl_transfer/actions.py) projects the candidate back into the allowed region:

~~~text
candidate = current_image + selected_update
candidate = min(candidate, clean_image + epsilon)
candidate = max(candidate, clean_image - epsilon)
candidate = clamp(candidate, 0, 1)
~~~

The bound is relative to the original image, not to the previous step. Repeated actions therefore cannot accumulate unlimited change. The study uses ε = 8/255.

The earlier M4 score-greedy reference used a full 8/255 proposal plus rollback, while the policy used 2/255 without rollback. Later RTX stages matched the 2/255 operator and rollback contract across methods. Equal query budgets alone do not remove this earlier difference.

## What information does it receive?

The original recurrent observation has eight scalars:

| Feature | Meaning |
| --- | --- |
| True-class rank | How many classes outrank the correct class, normalized |
| Predictive entropy | How spread out the probabilities are, divided by log(number of classes) |
| Relative true-score change | Change from the clean true-class score, scaled by its initial magnitude |
| Confidence margin | True-class probability minus the strongest rival probability |
| Remaining budget | Fraction of calls still available |
| Previous action | Normalized action index, or a sentinel at the start |
| Previous reward | Compressed with tanh |
| Episode progress | How far through the episode we are |

See [calibration_resistant_observation](../rl_transfer/research_protocol.py). The name reflects the use of ranks and normalized changes; it is not a proof of invariance to model calibration.

These eight numbers do not tell the agent what the image looks like. The GRU can remember responses, but memory cannot recover image features that were never supplied.

Stage B expands the observation to **536 dimensions**:

~~~text
8 base scalars
+ 192 action-history values (96 visit counts + 96 reward estimates)
+ 336 patch statistics (7 blocks × 16 patches × 3 channels)
= 536
~~~

The patch statistics include original pixel means, signed perturbation means, original standard deviations, edge magnitudes, normalized absolute perturbations, and positive/negative remaining headroom. [features.py](../rl_transfer/features.py) defines the ordering and normalization.

The action-conditioned actor also gives a shared scorer the patch coordinates, channel, and sign, instead of treating every action as an unrelated output. A richer input and actor did not by themselves solve the learning problem.

## The reward function

The main dense reward is implemented in [rewards.py](../rl_transfer/rewards.py). Let:

~~~text
m_t = p(correct class at step t) - max p(any other class at step t)
~~~

A smaller margin is better for an untargeted attacker. The generic implementation is:

~~~text
reward =
    margin_reward_scale * (previous_margin - current_margin)
    + terminal_success_bonus * success
    - query_penalty
~~~

Both [the M4 iteration config](../configs/rl_transfer/cifar10_m4_iteration.json) used by the three-seed study and [the Stage B base config](../configs/rl_transfer/cifar10_rtx_phase2_base.json) use:

~~~text
reward = 5 * (previous_margin - current_margin)
         + 2 * success
         - 0.01
~~~

These are experiment settings, not the defaults of every interface. AttackConfig defaults to legacy reward mode, and the older feasibility configuration does not select the dense reward.

### Example: progress before success

Suppose the true-class probability is 0.70 and the strongest rival is 0.20. The margin is 0.50.

After a proposal, suppose these become 0.60 and 0.25. The margin is now 0.35. The prediction is still correct, but the attack made progress:

~~~text
reward = 5 * (0.50 - 0.35) + 0 - 0.01
       = 0.74
~~~

If a later step reduces the margin from 0.10 to −0.05 and produces a wrong prediction:

~~~text
reward = 5 * (0.10 - (-0.05)) + 2 - 0.01
       = 2.74
~~~

A proposal that changes nothing earns −0.01. One that increases the margin from 0.35 to 0.40 earns −0.26. These are worked arithmetic examples, not measured trajectories.

### Why use the margin?

Lowering the true-class score does not necessarily move the model toward a wrong prediction: the rival scores may also fall. The margin measures the competition more directly.

The one-step difference also avoids repeatedly rewarding an agent just for staying below its initial score. Without rollback and without discounting, the shaping differences telescope:

~~~text
(m_0 - m_1) + (m_1 - m_2) + ... + (m_(T-1) - m_T)
= m_0 - m_T
~~~

Actual training discounts returns. In rollback runs, reward is evaluated on the queried proposal before the acceptance decision; rejected candidates can earn negative reward while the retained image stays unchanged. The simple telescoping identity is therefore an intuition for the shaping term, not an exact description of every retained-state training return.

Success is determined by the predicted label, rather than just by checking whether the margin is negative; ties depend on the classifier's argmax behavior.

### What about the older rewards?

The code preserves legacy behavior for older experiments:

| Interface | Legacy rule |
| --- | --- |
| Recurrent attacker | On success: success bonus. Otherwise: previous true-class score − current true-class score − query penalty |
| Classic patch environment | On success: success bonus − 0.2 × step. Otherwise: −query penalty − current true-class probability |

The dense mode uses the common margin-difference function. Keeping the legacy branches lets old configurations retain their meaning. It also means that citing “the reward” without naming the run can be misleading.

## PPO: how rewards change the policy

The policy is a GRU actor–critic in [recurrent.py](../rl_transfer/recurrent.py). The actor produces action logits; the critic estimates return. Training collects sequences, computes returns and advantages, then updates the policy using PPO.

Conceptually, the actor loss uses:

~~~text
ratio = exp(new_log_probability - old_log_probability)
surrogate = min(ratio * advantage,
                clip(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantage)

loss = -weighted_mean(surrogate)
       + value_weight * value_error
       - entropy_weight * policy_entropy
~~~

Clipping limits how far one update can move the policy relative to the rollout policy. The value term trains the critic. The entropy term encourages exploration.

For the M4 study, the actor had hidden width 96. PPO used learning rate 0.0003, clipping 0.2, value weight 0.5, entropy weight 0.01, four optimization epochs, and gradient-norm clipping at 0.5. Source returns used discount 0.98. Later stages change some settings; the configuration and manifest identify the particular run.

## GroupDRO: avoid learning only the easier family

Source episodes cycle through families in a balanced order and rotate victim instances within each family. On top of that scheduling, GroupDRO increases the training weight of poorly performing families.

In [population.py](../rl_transfer/population.py):

~~~text
new_weight[family] ∝ old_weight[family] * exp(0.1 * family_loss)
~~~

The source training code defines family loss using negative mean return, so lower attacker return means a larger loss. Weights are normalized, and sequences are weighted by family weight divided by the number of sequences from that family.

This discourages an easy source family from dominating the update. It does not guarantee learning or generalization.

## Why add behavior cloning?

In the pilot, successful source episodes were rare. Later RTX stages first trained the policy on teacher actions before PPO. The gradient teacher is privileged on the owned source models; deployment remains score-only.

Hard behavior cloning predicts a teacher-selected action. Stage B instead uses soft teacher targets and a shared action-conditioned actor. Validation compares the learned predictions with simple reference predictors before treating the representation as useful.

The experiments matter here: teacher supervision, richer observations, and a different actor are plausible changes, but plausibility is not evidence that they worked. [The next chapter](03-results.md) shows the measured outcomes.
