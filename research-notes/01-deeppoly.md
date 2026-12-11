# 1. Understanding DeepPoly by implementing it

[Walkthrough index](README.md) · [Next: the attacker](02-the-attacker.md)

The first part of the internship was about understanding a verifier well enough to implement it. The starting point was the original DeepPoly paper, followed by several related papers. The implementation here is an educational version for fully connected ReLU networks, rather than the full set of operators supported by the original work.

## The question a certificate answers

Suppose a classifier gets an MNIST digit right. Now allow every pixel to change by at most ε, while keeping pixels in [0, 1]. This gives a box:

~~~text
input_lower = max(0, image - epsilon)
input_upper = min(1, image + epsilon)
~~~

An attack searches for one point in this box that changes the label. DeepPoly tries to bound the outputs for the whole box. If the correct class remains ahead even in those bounds, the image can be certified at that radius.

The guarantee depends on the perturbation set. A pixel-box certificate does not automatically cover rotations, arbitrary corruptions, or a different radius. It also depends on a sound implementation. Ours has not had an independent floating-point soundness audit.

## Why keep symbolic expressions?

Intervals alone lose dependencies. If two neurons both depend on the same input, treating their ranges independently can admit combinations that cannot occur together.

The notebook carries a lower affine expression and an upper affine expression for each neuron, written over the original input pixels. It also keeps concrete bounds to decide how nonlinearities should be relaxed. This preserves some of the shared-input structure while still letting the computation proceed layer by layer.

Look at these functions in [deeppoly_mnist.ipynb](../deeppoly_mnist.ipynb):

| Function | Job |
| --- | --- |
| eval_symbolic | Evaluate affine expressions over the input box |
| dp_first_linear | Initialize the first layer's symbolic expressions |
| dp_linear | Compose later affine layers with earlier bounds |
| dp_relu | Apply the three ReLU cases |
| deeppoly_bounds | Run the bound pass and return logit bounds |
| certified_margin | Compare the true-class lower bound with rival upper bounds |

## Affine layers: the sign decides which bound to use

For z = Wh + b, split W into its positive part W+ and negative part W−. Then:

~~~text
lower(z) = W+ lower(h) + W− upper(h) + b
upper(z) = W+ upper(h) + W− lower(h) + b
~~~

A negative weight reverses the direction of an inequality, which is why the lower expression must use an upper input bound for that term. The notebook applies this sign split while composing symbolic coefficients and biases.

## ReLU: the awkward case is the one crossing zero

For ReLU(z) = max(0, z), with z in [l, u]:

- If l ≥ 0, the function is the identity.
- If u ≤ 0, the output is zero.
- If l < 0 < u, a single exact affine expression is impossible. Use a relaxation.

In the mixed case, the upper line is:

~~~text
ReLU(z) <= u / (u - l) * (z - l)
~~~

The lower line is either zero or z. This implementation chooses the identity lower line when u > −l, and zero otherwise.

For example, let z lie in [−0.6, 0.4]. The upper line becomes 0.4z + 0.24 and the lower line is zero. These lines contain every true ReLU output in the interval, but also admit values the exact function cannot take. At z = 0, the upper line permits 0.24 although ReLU(0) is zero. That slack can accumulate in later layers.

## Turning bounds into a check

Let l_y be the lower bound for the correct-class logit and u_j the upper bound for competitor j. The check is:

~~~text
certified_margin = l_y - max(u_j for j != y)
certified = certified_margin > 0
~~~

For l_y = 2.1 and the largest rival upper bound 1.4, the margin is 0.7. A positive margin proves that the rivals cannot overtake the correct class within the region, assuming the bounds are sound.

A negative margin means the check is inconclusive. It does not by itself prove that an adversarial example exists.

## Training the network to make the check easier

Clean cross-entropy does not directly reward a positive certified margin. The notebook adds a differentiable term computed from the bounds:

~~~text
loss = cross_entropy + lambda * bound_loss

bound_loss =
    mean(softplus(logsumexp(rival_upper_bounds) - true_lower_bound))
~~~

The rival class mask excludes the correct class. Log-sum-exp smoothly approximates the maximum over rival bounds; softplus penalizes the resulting gap. Gradients flow through the bound computation to the network weights.

The training radius grows gradually. Starting immediately with the largest box can give loose bounds and a difficult optimization problem, so the curriculum first trains at smaller radii.

This is a defender training loss. It is separate from the attacker's reward described in [the next chapter](02-the-attacker.md).

## What the saved experiment actually says

The report and saved notebook outputs describe an earlier run:

| Setting | Saved run |
| --- | --- |
| MLP | 784 → 64 → 32 → 10 |
| Training images | 12,000 |
| Baseline | 8 epochs, Adam, learning rate 0.001, batch 128 |
| Bound-aware fine-tuning | 12 epochs, learning rate 0.0005, batch 32 |
| Bound-loss weight | 0.12 |
| Curriculum | Linear rise to ε = 0.05 over 12 epochs |
| Certification cohort | First 100 clean-correct images, selected separately per model |

| Measure | Baseline | Bound-aware |
| --- | ---: | ---: |
| Clean test accuracy | 93.64% | 94.12% |
| Certified fraction at ε = 0.01 | 93% | 97% |
| Certified fraction at ε = 0.03 | 40% | 84% |
| Certified fraction at ε = 0.05 | 6% | 62% |
| Mean margin at ε = 0.05 | −5.8963 | +0.7822 |

“Certified fraction” here uses the selected clean-correct cohort as its denominator. It is not standard certified accuracy over the entire test set, and it should not be read as “62% of all MNIST images were certified.”

The current notebook was subsequently changed to a 784 → 256 → 128 → 10 network, 60,000 training images, 30 robust epochs, loss weight 1.0, and a faster radius curriculum. [CHANGELOG.md](../CHANGELOG.md) records those edits. The stored result above does not come from that revised configuration.

A stronger follow-up would rerun the current code, evaluate both models on a shared predetermined cohort and the full test denominator, compare against a reference verifier, and examine numerical soundness. Until then, the run is useful for learning and demonstrating the workflow, with limited evidence for a broader performance claim.
