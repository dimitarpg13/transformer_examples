# The PyTorch Autograd Engine — A Deep Dive

*Compiled by D. Gueorguiev with Claude Opus 4.7 — July 6, 2026*

---

## Table of Contents

- [1. Scope and prerequisites](#1-scope-and-prerequisites)
- [2. What automatic differentiation is](#2-what-automatic-differentiation-is)
  - [2.1 Symbolic, numeric, and automatic differentiation](#21-symbolic-numeric-and-automatic-differentiation)
  - [2.2 Forward-mode vs. reverse-mode AD](#22-forward-mode-vs-reverse-mode-ad)
  - [2.3 Why reverse-mode dominates deep learning](#23-why-reverse-mode-dominates-deep-learning)
- [3. The Tensor and its autograd metadata](#3-the-tensor-and-its-autograd-metadata)
  - [3.1 The requires_grad flag](#31-the-requires_grad-flag)
  - [3.2 The grad_fn back-pointer](#32-the-grad_fn-back-pointer)
  - [3.3 The .grad accumulator](#33-the-grad-accumulator)
  - [3.4 Leaf tensors vs. non-leaf tensors](#34-leaf-tensors-vs-non-leaf-tensors)
  - [3.5 The version counter](#35-the-version-counter)
- [4. Building the graph during the forward pass](#4-building-the-graph-during-the-forward-pass)
  - [4.1 Every op is a Function](#41-every-op-is-a-function)
  - [4.2 Saved-for-backward context](#42-saved-for-backward-context)
  - [4.3 A concrete graph walkthrough](#43-a-concrete-graph-walkthrough)
  - [4.4 Multiple consumers and gradient accumulation](#44-multiple-consumers-and-gradient-accumulation)
- [5. The backward pass — reverse-mode AD in action](#5-the-backward-pass--reverse-mode-ad-in-action)
  - [5.1 Topological order and the engine's walk](#51-topological-order-and-the-engines-walk)
  - [5.2 The vector-Jacobian product (VJP)](#52-the-vector-jacobian-product-vjp)
  - [5.3 Broadcast semantics in backward](#53-broadcast-semantics-in-backward)
  - [5.4 Multiple output tensors and grad_outputs](#54-multiple-output-tensors-and-grad_outputs)
- [6. Worked example — gradient through a linear layer](#6-worked-example--gradient-through-a-linear-layer)
- [7. Worked example — softmax and cross-entropy](#7-worked-example--softmax-and-cross-entropy)
- [8. Case study I — gradient flow through Multi-Head Attention](#8-case-study-i--gradient-flow-through-multi-head-attention)
  - [8.1 The four matrices' gradients](#81-the-four-matrices-gradients)
  - [8.2 The softmax Jacobian and position coupling](#82-the-softmax-jacobian-and-position-coupling)
  - [8.3 Causal mask and gradient blocking](#83-causal-mask-and-gradient-blocking)
  - [8.4 A reference backward-by-hand implementation](#84-a-reference-backward-by-hand-implementation)
- [9. Case study II — gradient flow through the bi-encoder InfoNCE loss](#9-case-study-ii--gradient-flow-through-the-bi-encoder-infonce-loss)
  - [9.1 The cosine similarity Jacobian](#91-the-cosine-similarity-jacobian)
  - [9.2 InfoNCE as softmax cross-entropy](#92-infonce-as-softmax-cross-entropy)
  - [9.3 In-batch negatives and gradient distribution](#93-in-batch-negatives-and-gradient-distribution)
  - [9.4 Temperature as a gradient rescaler](#94-temperature-as-a-gradient-rescaler)
- [10. Optimizer integration](#10-optimizer-integration)
  - [10.1 The .grad buffer is a shared contract](#101-the-grad-buffer-is-a-shared-contract)
  - [10.2 zero_grad and set_to_none=True](#102-zero_grad-and-set_to_nonetrue)
  - [10.3 optimizer.step() and torch.no_grad()](#103-optimizerstep-and-torchno_grad)
- [11. Memory, checkpointing, and mixed precision](#11-memory-checkpointing-and-mixed-precision)
  - [11.1 What actually gets saved for backward](#111-what-actually-gets-saved-for-backward)
  - [11.2 Activation checkpointing](#112-activation-checkpointing)
  - [11.3 Mixed precision and GradScaler](#113-mixed-precision-and-gradscaler)
  - [11.4 Gradient accumulation](#114-gradient-accumulation)
- [12. Non-differentiable operations](#12-non-differentiable-operations)
  - [12.1 argmax, sort, boolean indexing](#121-argmax-sort-boolean-indexing)
  - [12.2 Straight-through estimator](#122-straight-through-estimator)
  - [12.3 Gumbel-softmax and REINFORCE](#123-gumbel-softmax-and-reinforce)
- [13. Custom autograd functions](#13-custom-autograd-functions)
- [14. Higher-order derivatives and the functional API](#14-higher-order-derivatives-and-the-functional-api)
  - [14.1 create_graph=True and second-order gradients](#141-create_graphtrue-and-second-order-gradients)
  - [14.2 torch.func.grad, jacrev, and vmap](#142-torchfuncgrad-jacrev-and-vmap)
- [15. Debugging and inspection](#15-debugging-and-inspection)
  - [15.1 torch.autograd.gradcheck](#151-torchautogradgradcheck)
  - [15.2 Anomaly detection](#152-anomaly-detection)
  - [15.3 Visualizing the graph](#153-visualizing-the-graph)
- [16. Common pitfalls](#16-common-pitfalls)
  - [16.1 Accidentally detaching](#161-accidentally-detaching)
  - [16.2 In-place ops and version counters](#162-in-place-ops-and-version-counters)
  - [16.3 Retaining tensors longer than needed](#163-retaining-tensors-longer-than-needed)
- [17. Distributed autograd (brief)](#17-distributed-autograd-brief)
- [18. torch.compile and the future of autograd](#18-torchcompile-and-the-future-of-autograd)
- [19. Summary](#19-summary)
- [Appendix A — Anatomy of `self.W_Q(H)` execution](#appendix-a--anatomy-of-selfw_qh-execution)
  - [A.1 What `self.W_Q` actually is — three tensors, two of them Parameters](#a1-what-selfw_q-actually-is--three-tensors-two-of-them-parameters)
  - [A.2 The forward dispatch chain](#a2-the-forward-dispatch-chain)
  - [A.3 What autograd metadata gets attached to `Q`](#a3-what-autograd-metadata-gets-attached-to-q)
  - [A.4 The backward pass — VJP math for the linear layer](#a4-the-backward-pass--vjp-math-for-the-linear-layer)
  - [A.5 Pseudocode of `MmBackward0` and `AccumulateGrad`](#a5-pseudocode-of-mmbackward0-and-accumulategrad)
  - [A.6 The full backward walk — end-to-end sequence](#a6-the-full-backward-walk--end-to-end-sequence)
  - [A.7 End-to-end verification](#a7-end-to-end-verification)
  - [A.8 Interaction with `optimizer.step()`](#a8-interaction-with-optimizerstep)
  - [A.9 What this line contributes to memory, compute, and the graph](#a9-what-this-line-contributes-to-memory-compute-and-the-graph)
  - [A.10 Cross-reference summary](#a10-cross-reference-summary)
- [Appendix B — Tangent and cotangent vectors](#appendix-b--tangent-and-cotangent-vectors)
  - [B.1 Tangent vectors are velocities of curves through the input](#b1-tangent-vectors-are-velocities-of-curves-through-the-input)
  - [B.2 Cotangent vectors are linear measurements of tangent vectors](#b2-cotangent-vectors-are-linear-measurements-of-tangent-vectors)
  - [B.3 Why reverse mode uses the transpose: pushforward and pullback](#b3-why-reverse-mode-uses-the-transpose-pushforward-and-pullback)
  - [B.4 The pairing invariant and the dot-product test](#b4-the-pairing-invariant-and-the-dot-product-test)
  - [B.5 Why the distinction matters: change of coordinates](#b5-why-the-distinction-matters-change-of-coordinates)
  - [B.6 Summary](#b6-summary)
- [Appendix C — `backward()` and `autograd.grad()`: two ways to request a VJP](#appendix-c--backward-and-autogradgrad-two-ways-to-request-a-vjp)
  - [C.1 What both calls compute](#c1-what-both-calls-compute)
  - [C.2 How far the sweep goes](#c2-how-far-the-sweep-goes)
  - [C.3 When to use `backward(gradient=v)`](#c3-when-to-use-backwardgradientv)
  - [C.4 When to use `autograd.grad(..., grad_outputs=v)`](#c4-when-to-use-autogradgrad-grad_outputsv)
  - [C.5 Pitfalls](#c5-pitfalls)
  - [C.6 Summary](#c6-summary)
- [20. References](#20-references)

---

## 1. Scope and prerequisites

This document is a deep dive into **PyTorch's autograd engine** — the machinery that makes `loss.backward()` compute gradients through arbitrarily complex neural networks with a single call. It is written as a companion to two sister documents in the same folder:

- [`Multi-Head_Attention_in_Transformer_Block.md`](./Multi-Head_Attention_in_Transformer_Block.md) — the static structure of a transformer block, its residual stream, and the unembedding readout. That document's §10 ("Training dynamics: the autograd view") introduces the training loop; this document zooms into the engine that makes the loop possible.
- [`../notebooks/sentence_transformers/bi_encoder_cross_encoder_architectures.md`](../notebooks/sentence_transformers/bi_encoder_cross_encoder_architectures.md) — bi-encoders, cross-encoders, and the InfoNCE contrastive loss. The InfoNCE gradient flow is one of the two extended case studies below.

Prerequisites: familiarity with basic linear algebra (matrix multiplication, Jacobians), calculus (chain rule), and enough PyTorch to have written a training loop. The document does not assume prior knowledge of automatic differentiation as a field.

Notation:

| Symbol | Meaning |
|---|---|
| $\theta$ | a scalar or tensor parameter |
| $\mathcal{L}$ | scalar loss |
| $\nabla\_\theta \mathcal{L} = \partial \mathcal{L} / \partial \theta$ | gradient of the loss with respect to $\theta$ |
| $J\_f(x) = \partial f / \partial x$ | Jacobian of a vector-valued function $f$ at input $x$ |
| $\bar{v} = \partial \mathcal{L} / \partial v$ | "cotangent" — the gradient flowing into $v$ during the backward pass |

---

## 2. What automatic differentiation is

### 2.1 Symbolic, numeric, and automatic differentiation

Three families of techniques compute derivatives, and it is easy to conflate them.

**Symbolic differentiation** manipulates mathematical expressions algebraically (e.g., Mathematica, SymPy). Given $f(x) = \sin(x^2)$, it returns the expression $2x \cos(x^2)$. It scales badly to compositions of thousands of operations because expression size can explode combinatorially.

**Numerical differentiation** approximates derivatives via finite differences:

$$
\frac{\partial f}{\partial x} \approx \frac{f(x + h) - f(x)}{h}
$$

Simple, but requires one forward pass per input coordinate (impractical when $x \in \mathbb{R}^{10^9}$) and suffers from truncation vs. round-off trade-offs.

**Automatic differentiation (AD)** — the technique underlying PyTorch autograd, JAX, and TensorFlow — computes exact derivatives by decomposing the program into a graph of elementary operations, each of which has a known derivative rule, and applying the chain rule mechanically. AD is neither an approximation (unlike numerical) nor a manipulation of symbolic expressions; it evaluates numerical derivatives step by step, at machine precision, in time proportional to the program itself.

### 2.2 Forward-mode vs. reverse-mode AD

Any composite function $f = f\_n \circ f\_{n-1} \circ \cdots \circ f\_1$ has a Jacobian that factors by chain rule:

$$
J_f(x) = J_{f_n}(y_{n-1}) \cdot J_{f_{n-1}}(y_{n-2}) \cdots J_{f_1}(x)
$$

where $y\_k = f\_k(y\_{k-1})$ are the intermediate activations. The two AD modes differ in the *order* they multiply this product.

**Forward mode** propagates a tangent vector $\dot{x}$ left-to-right:

$$
\dot{y}_1 = J_{f_1} \dot{x}, \quad \dot{y}_2 = J_{f_2} \dot{y}_1, \quad \ldots, \quad \dot{y}_n = J_{f_n} \dot{y}_{n-1}
$$

Each step is a Jacobian-vector product (JVP). Runs in one forward sweep, interleaved with the primal computation. Cost is $O(\text{one forward pass})$ per input coordinate.

In matrix form, let $y\_k \in \mathbb{R}^{d\_k}$ with $y\_0 = x$, and write $f\_{k,i}$ for output component $i$ of $f\_k$. The Jacobian of stage $k$ is the $d\_k \times d\_{k-1}$ matrix of partial derivatives, evaluated at $y\_{k-1}$. Row $i$ belongs to output $f\_{k,i}$ and column $j$ to input $y\_{k-1,j}$:

$$
J_{f_k}(y_{k-1}) = \begin{pmatrix}
\frac{\partial f_{k,1}}{\partial y_{k-1,1}} & \frac{\partial f_{k,1}}{\partial y_{k-1,2}} & \cdots & \frac{\partial f_{k,1}}{\partial y_{k-1,d_{k-1}}} \\
\frac{\partial f_{k,2}}{\partial y_{k-1,1}} & \frac{\partial f_{k,2}}{\partial y_{k-1,2}} & \cdots & \frac{\partial f_{k,2}}{\partial y_{k-1,d_{k-1}}} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_{k,d_k}}{\partial y_{k-1,1}} & \frac{\partial f_{k,d_k}}{\partial y_{k-1,2}} & \cdots & \frac{\partial f_{k,d_k}}{\partial y_{k-1,d_{k-1}}}
\end{pmatrix}
$$

The JVP multiplies this matrix by the column vector $\dot{y}\_{k-1} \in \mathbb{R}^{d\_{k-1}}$, so each output component of $\dot{y}\_k \in \mathbb{R}^{d\_k}$ is a row of the Jacobian dotted with the incoming tangent:

$$
\dot{y}_{k,i} = \sum_{j=1}^{d_{k-1}} \frac{\partial f_{k,i}}{\partial y_{k-1,j}} \dot{y}_{k-1,j}, \quad i = 1, \ldots, d_k
$$

**Reverse mode** propagates a cotangent vector $\bar{y}$ right-to-left:

$$
\bar{y}_{n-1} = J_{f_n}^\top \bar{y}_n, \quad \bar{y}_{n-2} = J_{f_{n-1}}^\top \bar{y}_{n-1}, \quad \ldots, \quad \bar{x} = J_{f_1}^\top \bar{y}_1
$$

Each step is a **vector-Jacobian product (VJP)**. Requires a forward pass to compute and cache the intermediate $y\_k$ values (needed by the transposed Jacobians), followed by a reverse traversal. Cost is $O(\text{one forward pass})$ per output coordinate.

Here $\bar{y}\_k$ is the cotangent at $y\_k$. In the usual backward pass, the last stage outputs the scalar loss $\mathcal{L}$ and the sweep is seeded with $\bar{\mathcal{L}} = 1$, so each cotangent is the gradient of the loss with respect to that activation:

$$
\bar{y}_k = (\partial \mathcal{L} / \partial y_k)^\top = \nabla_{y_k} \mathcal{L}
$$

The transpose is there because $\partial \mathcal{L} / \partial y\_k$ is strictly the $1 \times d\_k$ Jacobian of a scalar function, which is a row, while $\bar{y}\_k$ stores the same numbers as a column with the shape of $y\_k$. That is why the reverse step is written $J^\top \bar{y}$, and why `.grad` always has the shape of its tensor. In PyTorch, $\bar{y}\_k$ is what `y_k.grad` holds after `loss.backward()`, provided `y_k.retain_grad()` was called on that intermediate tensor ([§3.3](#33-the-grad-accumulator)).

The reverse sweep itself does not need a loss. It pulls back whatever seed $\bar{y}\_n$ it starts from:

$$
\bar{y}_k = J_{f_{k+1}}^\top J_{f_{k+2}}^\top \cdots J_{f_n}^\top \bar{y}_n
$$

With the seed $\bar{y}\_n = (\partial \mathcal{L} / \partial y\_n)^\top$, or $\bar{y}\_n = 1$ when $y\_n$ is the loss itself, the chain rule makes this the loss gradient above. With an arbitrary seed $v$, as in `y.backward(gradient=v)` or `torch.autograd.grad(y, y_k, grad_outputs=v)` for a non-scalar output ([§5.4](#54-multiple-output-tensors-and-grad_outputs), [Appendix C](#appendix-c--backward-and-autogradgrad-two-ways-to-request-a-vjp)), it is the gradient of the scalar $v^\top y\_n$:

$$
\bar{y}_k = \nabla_{y_k} (v^\top y_n)
$$

So the loss gradient is the special case in which the seed comes from a loss. In general, $\bar{y}\_k$ answers the question "how does the seeded combination of the outputs change when $y\_k$ changes?"

In matrix form, the transposed Jacobian of stage $k$ is the $d\_{k-1} \times d\_k$ matrix whose row $j$ belongs to input $y\_{k-1,j}$ and column $i$ to output $f\_{k,i}$, again evaluated at the cached $y\_{k-1}$:

$$
J_{f_k}^\top(y_{k-1}) = \begin{pmatrix}
\frac{\partial f_{k,1}}{\partial y_{k-1,1}} & \frac{\partial f_{k,2}}{\partial y_{k-1,1}} & \cdots & \frac{\partial f_{k,d_k}}{\partial y_{k-1,1}} \\
\frac{\partial f_{k,1}}{\partial y_{k-1,2}} & \frac{\partial f_{k,2}}{\partial y_{k-1,2}} & \cdots & \frac{\partial f_{k,d_k}}{\partial y_{k-1,2}} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_{k,1}}{\partial y_{k-1,d_{k-1}}} & \frac{\partial f_{k,2}}{\partial y_{k-1,d_{k-1}}} & \cdots & \frac{\partial f_{k,d_k}}{\partial y_{k-1,d_{k-1}}}
\end{pmatrix}
$$

Column $i$ is the gradient of the single output $f\_{k,i}$ with respect to all inputs. The VJP multiplies this matrix by the cotangent $\bar{y}\_k \in \mathbb{R}^{d\_k}$, so $\bar{y}\_{k-1} \in \mathbb{R}^{d\_{k-1}}$ is a weighted sum of those per-output gradients:

$$
\bar{y}_{k-1,j} = \sum_{i=1}^{d_k} \frac{\partial f_{k,i}}{\partial y_{k-1,j}} \bar{y}_{k,i}, \quad j = 1, \ldots, d_{k-1}
$$

When $\bar{y}\_k = \partial \mathcal{L} / \partial y\_k$, this is the scalar chain rule for $\partial \mathcal{L} / \partial y\_{k-1,j}$, summed over every output that $y\_{k-1,j}$ influences.

Neither mode builds these matrices in practice. Each op's JVP or VJP rule computes the product directly. Take an elementwise tanh: $y\_{k-1}$ and $y\_k$ are vectors of the same length $d$, and tanh is applied to each component on its own:

$$
y_{k,i} = \tanh(y_{k-1,i}), \quad i = 1, \ldots, d
$$

Output $i$ depends only on input $i$, so every off-diagonal entry of the Jacobian is zero:

$$
\frac{\partial y_{k,i}}{\partial y_{k-1,j}} = \left\lbrace \begin{array}{ll} 1 - \tanh^2(y_{k-1,i}) & i = j \\
0 & i \ne j \end{array} \right.
$$

Writing $s\_i = 1 - \tanh^2(y\_{k-1,i})$, the Jacobian for $d = 3$ is

$$
J_{f_k}(y_{k-1}) = \begin{pmatrix}
s_1 & 0 & 0 \\
0 & s_2 & 0 \\
0 & 0 & s_3
\end{pmatrix}
$$

A diagonal matrix is its own transpose, so the JVP and the VJP have the same form, a multiplication component by component:

$$
\dot{y}_{k,i} = s_i \dot{y}_{k-1,i}, \quad \bar{y}_{k-1,i} = s_i \bar{y}_{k,i}
$$

Autograd therefore stores only the output $\tanh(y\_{k-1})$, computes $s$ from it, and multiplies elementwise instead of forming a $d \times d$ matrix that is almost all zeros. The same holds for every elementwise op, such as ReLU, sigmoid and exp. Ops that mix components have full Jacobians: for a linear layer $y = W x$ the Jacobian is $W$ itself, and softmax couples every output to every input ([§8.2](#82-the-softmax-jacobian-and-position-coupling)).

[Appendix B](#appendix-b--tangent-and-cotangent-vectors) explains why $\dot{x}$ is called a tangent vector and $\bar{y}$ a cotangent vector, and why the reverse sweep uses transposed Jacobians.

```mermaid
flowchart LR
    subgraph fwd ["Forward mode: JVP propagation"]
        X1["x with tangent x_dot"] --> F1a["f_1"] --> Y1a["y_1, y_1_dot"] --> F2a["f_2"] --> Y2a["y_2, y_2_dot"] --> DOTS_A["..."] --> FN_A["f_n"] --> YN_A["y, y_dot"]
    end
    subgraph rev ["Reverse mode: VJP propagation"]
        FN_B["f_n"] --> Y_B["y"]
        Y_B --> LOSS["scalar loss L"]
        LOSS -.->|"backward from y_bar = 1"| GN_B["y_n-1_bar"]
        GN_B -.-> GN_M["y_n-2_bar"]
        GN_M -.-> DOTS_B["..."]
        DOTS_B -.-> G1_B["y_1_bar"]
        G1_B -.-> GX_B["x_bar"]
    end
```

### 2.3 Why reverse-mode dominates deep learning

Consider a neural network with $P \approx 10^8$ parameters producing a scalar loss $\mathcal{L}$. The Jacobian $\partial \mathcal{L} / \partial \theta$ has shape $(1, P)$: **one output** and $P$ inputs.

- **Forward mode** would need $P$ separate forward passes (one per input coordinate) to fill in all $P$ derivatives — computationally prohibitive.
- **Reverse mode** needs *one* forward pass to cache activations and *one* backward pass seeded with $\bar{\mathcal{L}} = 1$, producing all $P$ gradients in a single reverse traversal.

The general rule is: **reverse mode is cheap when outputs are few and inputs are many; forward mode is cheap when inputs are few and outputs are many.** Deep learning has the former shape (millions of parameters, one loss), so reverse mode wins by a factor of $P$.

PyTorch autograd is therefore a *reverse-mode AD* system with dynamic graph construction (the graph is rebuilt on every forward pass, unlike static-graph systems).

---

## 3. The Tensor and its autograd metadata

Every `torch.Tensor` carries autograd bookkeeping alongside its raw numeric data. Understanding the four fields below unlocks the mental model for the rest of this document.

### 3.1 The requires_grad flag

Every tensor has a boolean `requires_grad` attribute. If `True`, autograd tracks operations that consume this tensor and constructs graph nodes for them. If `False`, the tensor is a "constant" from autograd's perspective — no bookkeeping, no memory overhead for saved activations.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0])                    # requires_grad=False by default
w = torch.tensor([0.5, 0.5, 0.5], requires_grad=True)  # this one is tracked

y = (x * w).sum()   # y.requires_grad == True (propagated from w)

print(x.requires_grad, w.requires_grad, y.requires_grad)
# False True True
```

`requires_grad` propagates through operations: any op that consumes at least one tracked tensor produces a tracked output. This is why parameters need `requires_grad=True` only at the parameter (leaf) level — the flag flows to every downstream activation automatically.

`nn.Parameter` is a thin `Tensor` subclass that sets `requires_grad=True` by default and registers itself with the parent `nn.Module`.

### 3.2 The grad_fn back-pointer

Every *non-leaf* tensor has a `.grad_fn` attribute that points to the C++ `Node` object representing the operation that produced it. This is autograd's back-pointer into the graph:

```python
y = (x * w).sum()
print(y.grad_fn)                # <SumBackward0 object at 0x...>
print(y.grad_fn.next_functions)  # ((<MulBackward0 object>, 0),)
```

The `.next_functions` field is a tuple of `(parent_grad_fn, output_slot)` pairs describing which nodes fed into this one. Walking `.next_functions` recursively is how the backward engine traverses the graph.

Leaf tensors with `requires_grad=True` do not have a `grad_fn` (their `grad_fn` is `None`); they are terminals of the graph where gradients accumulate into `.grad`.

### 3.3 The .grad accumulator

Every leaf tensor with `requires_grad=True` has a `.grad` attribute — a tensor of the same shape as the parameter. After `loss.backward()`, `.grad` holds $\partial \mathcal{L} / \partial \theta$ for that leaf.

Two critical properties:

1. **Gradients accumulate.** Successive backward passes *add* to `.grad` rather than overwriting it. This is why training loops call `optimizer.zero_grad()` (or `.grad.zero_()`) at the top of every step — otherwise gradients from the previous step contaminate the current one.
2. **Only leaves have .grad by default.** Non-leaf tensors have `.grad = None` after `.backward()` unless you set `.retain_grad()` before backward. This is a memory optimization: PyTorch assumes you only care about parameters, not intermediate activations.

```python
w = torch.tensor([0.5], requires_grad=True)
y = w * 3
y.backward()
print(w.grad)   # tensor([3.])
y.backward()    # doesn't work — graph was freed. Redo forward + retain_graph.
```

### 3.4 Leaf tensors vs. non-leaf tensors

A **leaf tensor** is one that was created directly by the user rather than by an operation on other tensors. Its `grad_fn` is `None`. Leaves with `requires_grad=True` are the parameters against which gradients are computed and stored.

A **non-leaf tensor** is the output of an op. Its `grad_fn` is not `None`. Non-leaves do not accumulate gradients into `.grad` — the gradient flows *through* them to reach the leaves.

The distinction matters because:

- Optimizers iterate over leaves (via `model.parameters()`) and read their `.grad` fields.
- Detaching a non-leaf (`.detach()`) turns it back into a leaf, breaking the graph.
- Trying to backprop through a leaf that is not a graph output raises "cannot compute gradient of leaf" errors.

```mermaid
flowchart LR
    W["w (leaf, requires_grad=True)"] --> MUL["w * x"]
    X["x (leaf, requires_grad=False)"] --> MUL
    MUL --> Y["y = w*x (non-leaf, grad_fn=MulBackward)"]
    Y --> SUM["sum()"]
    SUM --> L["loss (non-leaf)"]
    L -.->|"loss.backward()"| GY["dL/dy"]
    GY -.-> GW["w.grad accumulates"]
```

### 3.5 The version counter

Each tensor has a hidden `_version` counter that increments on every in-place mutation. Autograd captures this counter when a tensor is saved for backward. If the counter changes between save and backward, autograd raises:

```
RuntimeError: one of the variables needed for gradient computation
has been modified by an inplace operation
```

This is autograd's safety net against silent correctness bugs from in-place ops. The rule of thumb: if a tensor is on the autograd graph, do not modify it in place — instead reassign (`x = x + 1` rather than `x += 1`) or use `torch.no_grad()` for updates that autograd should ignore.

---

## 4. Building the graph during the forward pass

### 4.1 Every op is a Function

Every differentiable operation in PyTorch subclasses `torch.autograd.Function`. The class defines two static methods:

```python
class MyOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        # Compute the output; save anything backward will need
        ctx.save_for_backward(...)
        return output

    @staticmethod
    def backward(ctx, *grad_outputs):
        # Given cotangents flowing into the output(s), compute
        # cotangents to propagate to the input(s)
        saved = ctx.saved_tensors
        return grad_input_1, grad_input_2, ...
```

`ctx` is a context object that persists between forward and backward — it stores whatever tensors, shapes, or metadata `backward` will need. The number of returned gradients in `backward` must equal the number of inputs to `forward`; return `None` for inputs that don't require gradient.

Every op you call — `torch.add`, `torch.matmul`, `F.softmax`, `nn.Linear.__call__` — dispatches through a corresponding `autograd.Function` under the hood.

### 4.2 Saved-for-backward context

The critical decision every `Function` makes: **what to save for backward.** Saved tensors sit in GPU memory until `backward()` runs (or the graph is freed). This is the largest memory user during training, because for a $T$-token, $L$-layer, $d$-dim transformer you may save $O(L \cdot T \cdot d)$ activations *per forward pass*.

For example, `matmul(A, B)` saves both `A` and `B` — because computing the gradient of the output with respect to `A` requires `B^T`, and vice versa. `ReLU` saves only the boolean mask `(x > 0)`, not `x` itself — because the gradient is either 1 (where the mask is true) or 0 (where it's false).

Choosing what to save is where AD frameworks earn their keep. A poorly written custom function that saves more than necessary can dominate memory.

### 4.3 A concrete graph walkthrough

Consider the tiny program:

```python
x = torch.tensor([2.0], requires_grad=True)
a = x * x       # a = x^2
b = a + 3       # b = x^2 + 3
c = b.log()     # c = log(x^2 + 3)
```

The graph autograd builds looks like:

```mermaid
flowchart TD
    X["x (leaf, requires_grad=True)"] --> MUL["MulBackward0<br>saved: x, x"]
    MUL --> A["a"]
    A --> ADD["AddBackward0<br>saved: (nothing; addition needs no state)"]
    C3["constant 3<br>(requires_grad=False)"] --> ADD
    ADD --> B["b"]
    B --> LOG["LogBackward0<br>saved: b"]
    LOG --> C["c"]
```

At each node, `saved_tensors` lists what the backward pass needs. `AddBackward` saves nothing because $\partial (a + 3) / \partial a = 1$ requires no context. `LogBackward` saves `b` because $\partial \log(b) / \partial b = 1/b$ needs the value of $b$ at forward time.

### 4.4 Multiple consumers and gradient accumulation

If a tensor is consumed by multiple downstream operations, its cotangent is the **sum** of contributions from each consumer:

$$
\bar{x} = \sum_{k} J_{f_k}^\top \bar{y}_k
$$

Autograd implements this by accumulating gradients into a shared buffer as the reverse walk visits each consumer. No manual bookkeeping is required.

```python
x = torch.tensor([1.0], requires_grad=True)
y = x * 2       # consumer 1
z = x * 3       # consumer 2
loss = y + z    # loss = 5x, so dloss/dx = 5
loss.backward()
print(x.grad)   # tensor([5.])   (= 2 + 3)
```

This is exactly the situation in a transformer residual stream: the hidden state $H^{(\ell)}$ feeds *both* MHA and (via the residual connection) the next block. Its gradient is the sum of the contribution from MHA and the contribution from the residual path — which is what makes residual connections a *superhighway* for gradient flow.

---

## 5. The backward pass — reverse-mode AD in action

Calling `loss.backward()` triggers the following, all inside PyTorch's C++ engine.

### 5.1 Topological order and the engine's walk

1. Starting from `loss.grad_fn`, the engine performs a reverse topological traversal of the DAG.
2. Each visited node computes its VJP: given cotangents flowing in from consumers, produce cotangents to pass to parents.
3. When a leaf tensor with `requires_grad=True` is reached, the accumulated cotangent is added to `leaf.grad`.
4. Once all nodes are processed, activations saved for backward are freed (unless `retain_graph=True`).

```mermaid
flowchart TD
    L["loss (scalar)"] -->|"backward called<br>seed grad_output = 1.0"| ENG["Autograd engine"]
    ENG --> TOPO["Reverse topological sort<br>from loss.grad_fn"]
    TOPO --> V1["Visit node n: compute VJP"]
    V1 -->|"gradient into parents"| V2["Visit node n-1"]
    V2 --> DOTS["... walk continues ..."]
    DOTS --> LEAF["Accumulate into leaf.grad"]
    LEAF --> FREE["Free saved activations<br>unless retain_graph=True"]
```

The engine parallelizes independent branches via a thread pool (visible in `torch.autograd.set_num_threads`), but for most workloads the backward pass is dominated by matmul kernels on the GPU and CPU-side scheduling is not the bottleneck.

### 5.2 The vector-Jacobian product (VJP)

The VJP is the atomic operation of reverse-mode AD. For an operation $y = f(x\_1, \ldots, x\_k)$ with Jacobian $J\_f$, the VJP is:

$$
(\bar{x}_1, \ldots, \bar{x}_k) = J_f^\top \bar{y}
$$

Explicitly, for each input $i$:

$$
\bar{x}_i = \left(\frac{\partial y}{\partial x_i}\right)^\top \bar{y}
$$

Every backward rule in PyTorch is a VJP. Some examples:

| Operation $y$ | VJP for $\bar{y} \to \bar{x}$ |
|---|---|
| $y = x + c$ | $\bar{x} = \bar{y}$ |
| $y = c \cdot x$ | $\bar{x} = c \cdot \bar{y}$ |
| $y = x\_1 + x\_2$ | $\bar{x}\_1 = \bar{y}$ and $\bar{x}\_2 = \bar{y}$ |
| $y = x\_1 \cdot x\_2$ | $\bar{x}\_1 = x\_2 \cdot \bar{y}$ and $\bar{x}\_2 = x\_1 \cdot \bar{y}$ |
| $y = x^2$ | $\bar{x} = 2x \cdot \bar{y}$ |
| $y = \log x$ | $\bar{x} = \bar{y} / x$ |
| $y = e^x$ | $\bar{x} = e^x \cdot \bar{y} = y \cdot \bar{y}$ |
| $y = A B$ | $\bar{A} = \bar{y} B^\top$ and $\bar{B} = A^\top \bar{y}$ |
| $y = \mathrm{ReLU}(x)$ | $\bar{x} = \bar{y} \cdot [x > 0]$ |

The matmul rule ($y = AB$) is worth pausing on because it appears everywhere in transformers. If $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$, then $y \in \mathbb{R}^{m \times n}$ and $\bar{y}$ has the same shape as $y$. The VJP produces $\bar{A} \in \mathbb{R}^{m \times k}$ (same shape as $A$) via $\bar{y} B^\top$, and $\bar{B} \in \mathbb{R}^{k \times n}$ via $A^\top \bar{y}$. Shape-checking the VJP is a good sanity test when deriving new backward rules.

### 5.3 Broadcast semantics in backward

Broadcasting in the forward direction becomes a **sum-reduction** in the backward direction. Consider:

```python
a = torch.randn(3, 1, requires_grad=True)  # shape (3, 1)
b = torch.randn(1, 4, requires_grad=True)  # shape (1, 4)
c = a + b                                  # shape (3, 4), broadcast to (3, 4)
loss = c.sum()
loss.backward()
print(a.grad.shape)  # (3, 1) — same as a
print(b.grad.shape)  # (1, 4) — same as b
```

The gradient $\bar{c}$ has shape $(3, 4)$, but $a$ has shape $(3, 1)$. Autograd sums $\bar{c}$ along the broadcast dimension (dim=1) to produce a $(3, 1)$ result. This is a general rule: **when a tensor was broadcast in the forward pass, the incoming gradient is reduced over the broadcast dimensions in the backward pass**. It is the mathematical consequence of Jacobian transposition — the forward broadcast is a `repeat`, whose transpose is a `sum`.

### 5.4 Multiple output tensors and grad_outputs

`.backward()` on a scalar seeds the reverse walk with $\bar{\mathcal{L}} = 1$. For non-scalar outputs, you must supply a "seed" cotangent vector via the `gradient` argument:

```python
y = f(x)                  # y is a tensor, not a scalar
v = torch.ones_like(y)    # or any weighting vector
y.backward(gradient=v)    # equivalent to (y * v).sum().backward()
```

This computes the VJP $\bar{x} = J\_f^\top v$, which is why the mathematically canonical form of autograd is `torch.autograd.grad(outputs, inputs, grad_outputs=v)`: given a $v$, compute the VJP. [Appendix C](#appendix-c--backward-and-autogradgrad-two-ways-to-request-a-vjp) compares the two calls and shows when to use each.

---

## 6. Worked example — gradient through a linear layer

The linear layer $y = xW^\top + b$ appears in every attention head, FFN, embedding, and unembedding. Its backward is fundamental.

**Forward.** Given $x \in \mathbb{R}^{B \times d\_{in}}$, $W \in \mathbb{R}^{d\_{out} \times d\_{in}}$, $b \in \mathbb{R}^{d\_{out}}$:

$$
y = x W^\top + b, \quad y \in \mathbb{R}^{B \times d_{out}}
$$

**Backward.** Suppose the incoming cotangent is $\bar{y} \in \mathbb{R}^{B \times d\_{out}}$. Then:

$$
\bar{x} = \bar{y} W, \quad \bar{W} = \bar{y}^\top x, \quad \bar{b} = \sum_{i=1}^{B} \bar{y}_{i, :}
$$

Two things worth noting:

1. **Batch sum for the weight.** The gradient into $W$ is a sum over the batch. Each sample in the batch contributes an outer product $\bar{y}\_i x\_i^\top$; autograd sums them via the matmul.
2. **Batch sum for the bias.** The gradient into $b$ is a sum over the batch too, since $b$ was broadcast across the batch dimension in the forward pass (§5.3).

Verified explicitly in PyTorch:

```python
import torch

B, d_in, d_out = 4, 3, 2
x = torch.randn(B, d_in, requires_grad=True)
W = torch.randn(d_out, d_in, requires_grad=True)
b = torch.randn(d_out, requires_grad=True)

y = x @ W.T + b
loss = y.sum()   # arbitrary scalar
loss.backward()

# The .sum() means y_bar = ones(B, d_out)
y_bar = torch.ones(B, d_out)

# Manually compute the VJPs
x_bar_manual = y_bar @ W
W_bar_manual = y_bar.T @ x
b_bar_manual = y_bar.sum(dim=0)

assert torch.allclose(x.grad, x_bar_manual)
assert torch.allclose(W.grad, W_bar_manual)
assert torch.allclose(b.grad, b_bar_manual)
```

This is exactly the computation the MHA sub-layer performs four times per head per layer (§8).

---

## 7. Worked example — softmax and cross-entropy

Softmax and its combination with cross-entropy loss form the second fundamental backward rule for transformers — attention uses softmax internally, and the final loss is typically softmax cross-entropy over the vocabulary.

**Softmax forward.** Given logits $z \in \mathbb{R}^V$:

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

**Softmax Jacobian.** The Jacobian $J = \partial p / \partial z \in \mathbb{R}^{V \times V}$ has entries:

$$
J_{ij} = \frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j)
$$

In matrix form:

$$
J = \mathrm{diag}(p) - p p^\top
$$

The Jacobian is **not diagonal**: perturbing any single logit $z\_j$ changes every probability $p\_i$ (by softmax's normalization). This is the source of the "position coupling" during backward that appears repeatedly in transformer attention analysis.

**Softmax VJP.** Given $\bar{p}$, the gradient with respect to $z$ is:

$$
\bar{z} = J^\top \bar{p} = (\mathrm{diag}(p) - p p^\top) \bar{p} = p \odot \bar{p} - p \cdot (p^\top \bar{p})
$$

where $\odot$ is elementwise product. This form is efficient — no explicit $V \times V$ Jacobian is ever materialized.

**Cross-entropy loss.** For a one-hot target $y = e\_{y^\star}$ (where $y^\star$ is the correct class index):

$$
\mathcal{L} = -\log p_{y^\star} = -z_{y^\star} + \log \sum_{j} e^{z_j}
$$

**Cross-entropy + softmax VJP — the magic simplification.** When cross-entropy is composed with softmax, the derivative simplifies dramatically:

$$
\frac{\partial \mathcal{L}}{\partial z_i} = p_i - \mathbb{1}[i = y^\star]
$$

That is: the gradient of the loss with respect to the logits is just **(predicted probability) − (one-hot target)**. Every logit gets pushed down by its predicted probability, except the correct-class logit, which is also pushed up by 1. This clean form is why `F.cross_entropy(logits, target)` is used instead of `-F.log_softmax(logits).gather(...)` — it avoids ever materializing the full softmax Jacobian and combines the two ops into a single fused kernel.

```python
import torch.nn.functional as F

logits = torch.randn(3, 5, requires_grad=True)   # batch=3, classes=5
target = torch.tensor([1, 0, 4])

loss = F.cross_entropy(logits, target)
loss.backward()

# Manual: gradient should be (softmax(logits) - one_hot(target)) / batch
manual = F.softmax(logits, dim=-1).detach().clone()
for i, t in enumerate(target):
    manual[i, t] -= 1
manual /= 3   # cross_entropy defaults to mean reduction

# Verify
assert torch.allclose(logits.grad, manual)
```

This clean rule is what backpropagates from the loss into the residual stream in every next-token-prediction transformer.

---

## 8. Case study I — gradient flow through Multi-Head Attention

With the machinery of §5–7 in hand, we can now trace exactly how a loss at the output of a transformer becomes gradients on $W\_Q, W\_K, W\_V, W\_O$. This section is the promised deep dive into the backward pass that [§10.4 of `Multi-Head_Attention_in_Transformer_Block.md`](./Multi-Head_Attention_in_Transformer_Block.md#104-the-backward-pass-through-mha) alludes to.

### 8.1 The four matrices' gradients

Recall the MHA forward pass (per head $i$):

$$
Q^{(i)} = H W_Q^{(i)}, \quad K^{(i)} = H W_K^{(i)}, \quad V^{(i)} = H W_V^{(i)}
$$

$$
S^{(i)} = Q^{(i)} (K^{(i)})^\top / \sqrt{d_k}
$$

$$
A^{(i)} = \mathrm{softmax}_{\text{row}}(S^{(i)}), \quad O^{(i)} = A^{(i)} V^{(i)}
$$

$$
\mathrm{MHA}(H) = \mathrm{Concat}(O^{(1)}, \ldots, O^{(h)}) W_O
$$

Assuming autograd has propagated the loss backward through the residual and LayerNorm above MHA, we receive the cotangent $\overline{\mathrm{MHA}(H)} \in \mathbb{R}^{T \times d}$ at the output projection. We now walk backward.

**Step 1 — Output projection.** Let $C = \mathrm{Concat}(O^{(1)}, \ldots, O^{(h)}) \in \mathbb{R}^{T \times d}$. Then $\mathrm{MHA}(H) = C W\_O$, so:

$$
\bar{W}_O = C^\top \overline{\mathrm{MHA}(H)}, \quad \bar{C} = \overline{\mathrm{MHA}(H)} W_O^\top
$$

Split $\bar{C}$ back into per-head slices $\bar{O}^{(i)} \in \mathbb{R}^{T \times d\_k}$.

**Step 2 — Value weighting.** Since $O^{(i)} = A^{(i)} V^{(i)}$:

$$
\bar{A}^{(i)} = \bar{O}^{(i)} (V^{(i)})^\top, \quad \bar{V}^{(i)} = (A^{(i)})^\top \bar{O}^{(i)}
$$

**Step 3 — Softmax backward.** Applying the softmax VJP row-wise (§7) with cotangent $\bar{A}^{(i)}\_{t, :}$:

$$
\bar{S}^{(i)}_{t, :} = A^{(i)}_{t, :} \odot \bar{A}^{(i)}_{t, :} - A^{(i)}_{t, :} \cdot (A^{(i)}_{t, :} \cdot \bar{A}^{(i)}_{t, :})
$$

This is where the **row-wise coupling** enters: $\bar{S}^{(i)}\_{t, t'}$ depends on the *entire row* $A^{(i)}\_{t, :}$, not just entry $t'$.

**Step 4 — Scaled dot product.** Since $S^{(i)} = Q^{(i)} (K^{(i)})^\top / \sqrt{d\_k}$:

$$
\bar{Q}^{(i)} = \bar{S}^{(i)} K^{(i)} / \sqrt{d_k}, \quad \bar{K}^{(i)} = (\bar{S}^{(i)})^\top Q^{(i)} / \sqrt{d_k}
$$

**Step 5 — Input projections.** Finally:

$$
\bar{W}_Q^{(i)} = H^\top \bar{Q}^{(i)}, \quad \bar{W}_K^{(i)} = H^\top \bar{K}^{(i)}, \quad \bar{W}_V^{(i)} = H^\top \bar{V}^{(i)}
$$

$$
\bar{H} = \bar{Q}^{(i)} (W_Q^{(i)})^\top + \bar{K}^{(i)} (W_K^{(i)})^\top + \bar{V}^{(i)} (W_V^{(i)})^\top + (\text{residual contribution})
$$

The three contributions to $\bar{H}$ from a single head are summed (§4.4) — this is the "multiple consumers" pattern. Then the contributions across heads are also summed. Finally the residual pathway adds its own $\bar{H}$ from the upstream side.

### 8.2 The softmax Jacobian and position coupling

Look at Step 3 again. The softmax VJP for row $t$ mixes every key position $t' \in \lbrace 1, \ldots, T \rbrace$ within that row:

$$
\bar{S}^{(i)}_{t, t'} = A^{(i)}_{t, t'} \left( {\bar{A}^{(i)}_{t, t'}} - \sum_{u=1}^{T} {A^{(i)}_{t, u}} {\bar{A}^{(i)}_{t, u}} \right)
$$

Two important consequences:

1. **Every position within a row participates in every other position's gradient.** The mask-out term $\sum\_u A\_{t,u} \bar{A}\_{t,u}$ is a row-wide inner product.
2. **Attention couples query position and key positions during backward.** A loss error at query position $t$ produces $\bar{Q}^{(i)}\_t$, which then produces $\bar{K}^{(i)}\_{t'}$ for every $t'$ that $t$ attended to. This is the mechanism by which the model learns long-range dependencies — the gradient of the loss at position $t$ flows to *every* key/value position that contributed to token $t$'s representation.

### 8.3 Causal mask and gradient blocking

Recall (from Multi-Head_Attention_in_Transformer_Block.md §3.3) that the causal mask sets $S^{(i)}\_{t, t'} = -\infty$ for $t' > t$ before the softmax. Consequently:

$$
A^{(i)}_{t, t'} = 0 \quad \text{for all } t' > t
$$

Because $A^{(i)}\_{t, t'}$ is zero, the softmax VJP formula (§8.2) gives $\bar{S}^{(i)}\_{t, t'} = 0$ for those positions. **No gradient flows to later positions.** Nothing flows from query position $t$ to key/value position $t' > t$. The causal constraint is bidirectional: it prevents future tokens from being seen forward *and* prevents past losses from updating future-position weights backward.

This is essential for autoregressive training: if the mask leaked in either direction, the model would learn from information that would not be available at inference time.

### 8.4 A reference backward-by-hand implementation

To ground the derivations, here is a numerical verification. We implement the forward and hand-computed backward, then compare against PyTorch autograd:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, d, h = 2, 4, 8, 2
d_k = d // h

x = torch.randn(B, T, d, requires_grad=True)
W_q = torch.randn(d, d, requires_grad=True)
W_k = torch.randn(d, d, requires_grad=True)
W_v = torch.randn(d, d, requires_grad=True)
W_o = torch.randn(d, d, requires_grad=True)

def mha(x, W_q, W_k, W_v, W_o):
    B, T, d = x.shape
    q = (x @ W_q).view(B, T, h, d_k).transpose(1, 2)   # (B, h, T, d_k)
    k = (x @ W_k).view(B, T, h, d_k).transpose(1, 2)
    v = (x @ W_v).view(B, T, h, d_k).transpose(1, 2)
    s = (q @ k.transpose(-2, -1)) / (d_k ** 0.5)       # (B, h, T, T)
    a = F.softmax(s, dim=-1)                            # (B, h, T, T)
    o = a @ v                                           # (B, h, T, d_k)
    o = o.transpose(1, 2).contiguous().view(B, T, d)    # (B, T, d)
    return o @ W_o

y = mha(x, W_q, W_k, W_v, W_o)
loss = y.sum()
loss.backward()

# Now every W_*.grad and x.grad contains the reverse-mode gradient computed
# through the chain of matmuls, softmax, and concatenation described in
# steps 1-5 above. Verifying by hand is tedious but instructive.
print("dL/dW_q shape:", W_q.grad.shape)   # (d, d)
print("dL/dW_o shape:", W_o.grad.shape)   # (d, d)
```

Running `gradcheck` (§15.1) against a finite-difference reference would confirm that each of these tensors matches the hand-derived VJP to floating-point precision.

---

## 9. Case study II — gradient flow through the bi-encoder InfoNCE loss

The second case study traces gradients through the training objective for a bi-encoder retriever. This complements the [InfoNCE discussion in the bi-encoder document](../notebooks/sentence_transformers/bi_encoder_cross_encoder_architectures.md#14-training-contrastive-objectives) by tracing what autograd actually computes when `loss.backward()` is called on that loss.

### 9.1 The cosine similarity Jacobian

The bi-encoder computes $s\_{\mathrm{bi}}(q, d) = \cos(\phi\_q(q), \phi\_d(d))$. Let $u = \phi\_q(q)$ and $v = \phi\_d(d)$, both in $\mathbb{R}^{d}$. Then:

$$
s = \cos(u, v) = \frac{u \cdot v}{\|u\| \|v\|}
$$

Applying quotient rule, the gradient with respect to $u$ is:

$$
\frac{\partial s}{\partial u} = \frac{v}{\|u\| \|v\|} - \frac{u \cdot v}{\|u\|^3 \|v\|} u = \frac{1}{\|u\| \|v\|} \left( v - \frac{u \cdot v}{\|u\|^2} u \right)
$$

Geometrically: the gradient points in the direction of $v$ minus the component of $v$ along $u$ — i.e., the component of $v$ *perpendicular* to $u$, normalized. Moving $u$ in this direction increases $\cos(u, v)$ most rapidly.

When the embeddings are pre-normalized ($\|u\| = \|v\| = 1$), this simplifies to:

$$
\frac{\partial s}{\partial u} = v - (u \cdot v) u = v - s u
$$

Which is why sentence-transformer training pipelines usually L2-normalize embeddings — it turns cosine into a plain dot product and simplifies the gradient.

### 9.2 InfoNCE as softmax cross-entropy

The InfoNCE loss for query $q\_i$ with positive $d\_i^{+}$ is:

$$
\mathcal{L}_i = -\log \frac{\exp(s_i^{+} / \tau)}{\sum_{j \in \mathcal{B}} \exp(s_{ij} / \tau)}
$$

where $s\_{ij} = s\_{\mathrm{bi}}(q\_i, d\_j)$ and $\tau$ is the temperature. This is *literally* softmax cross-entropy on the scaled-similarity logits, with the positive index treated as the "class label".

Autograd sees:

```python
sims = q_emb @ d_emb.T / tau            # (B, B) matrix of similarities
labels = torch.arange(B)                 # positive for query i is doc i
loss = F.cross_entropy(sims, labels)
loss.backward()
```

Applying the softmax cross-entropy VJP from §7:

$$
\frac{\partial \mathcal{L}_i}{\partial s_{ij}} = \frac{1}{\tau} \left( p_{ij} - \mathbb{1}[j = i] \right)
$$

where $p\_{ij} = \exp(s\_{ij} / \tau) / \sum\_k \exp(s\_{ik} / \tau)$ is the softmax over row $i$.

### 9.3 In-batch negatives and gradient distribution

The gradient into the similarity $s\_{ij}$ decomposes into two cases:

- $j = i$ (the positive): $\partial \mathcal{L}\_i / \partial s\_{ii} = (p\_{ii} - 1) / \tau < 0$. The gradient is **negative**, meaning gradient descent *increases* $s\_{ii}$. This is the "pull together" force.
- $j \neq i$ (a negative): $\partial \mathcal{L}\_i / \partial s\_{ij} = p\_{ij} / \tau > 0$. The gradient is **positive**, meaning gradient descent *decreases* $s\_{ij}$. This is the "push apart" force.

Notice the elegant division of labor:

$$
\frac{\partial \mathcal{L}_i}{\partial s_{ij}} = \frac{p_{ij} - \mathbb{1}[j=i]}{\tau}
$$

$\sum\_j p\_{ij} - \sum\_j \mathbb{1}[j=i] = 1 - 1 = 0$, so within any single query row, the *pull* force on the positive exactly balances the total *push* force on all negatives. This is why InfoNCE is a stable objective: it neither collapses embeddings to a point nor pushes them to infinity.

The gradient then flows further back into $q\_i$ and each $d\_j$ via the cosine Jacobian (§9.1), and then into the transformer weights of $\phi\_q$ and $\phi\_d$ via the standard backward-through-network path. Every parameter of the bi-encoder receives gradient contribution from *every* query-document pair in the batch — a $B^2$-way coupling from a $B$-sized batch.

```mermaid
flowchart TD
    QW["query weights (W_Q_enc, ...)"] --> QENC["phi_q"]
    DW["doc weights (W_D_enc, ...)"] --> DENC["phi_d"]
    QENC --> QEMB["q_1, ..., q_B"]
    DENC --> DEMB["d_1, ..., d_B"]
    QEMB --> SIM["cosine sim / tau<br>shape (B, B)"]
    DEMB --> SIM
    SIM --> XENT["softmax cross-entropy<br>positive = diagonal"]
    XENT --> LOSS["scalar loss"]
    LOSS -.->|"backward"| SIMB["ds_ij: p_ij minus delta_ij divided by tau"]
    SIMB -.->|"pull on positive"| POS["gradient into s_ii is negative"]
    SIMB -.->|"push on negatives"| NEG["gradient into s_ij j not i is positive"]
    POS -.-> QEMB
    POS -.-> DEMB
    NEG -.-> QEMB
    NEG -.-> DEMB
    QEMB -.-> QW
    DEMB -.-> DW
```

### 9.4 Temperature as a gradient rescaler

The temperature $\tau$ appears in the denominator of every gradient formula in §9.3. Small $\tau$ (e.g., 0.05) inflates gradient magnitudes; large $\tau$ (e.g., 1.0) deflates them. Additionally, small $\tau$ sharpens the softmax, so the softmax weights $p\_{ij}$ concentrate on the highest-scoring negatives — meaning gradient signal is disproportionately allocated to hard negatives.

The bi-encoder document's remark that *"embeddings are still random and all similarities cluster near zero"* at initialization means:

- All $s\_{ij} \approx 0$, so $s\_{ij} / \tau \approx 0$ for any $\tau$.
- Softmax of near-zero logits is uniform: $p\_{ij} \approx 1/B$.
- Therefore $\partial \mathcal{L}\_i / \partial s\_{ij} \approx (1/B - \mathbb{1}[j = i]) / \tau$ — tiny gradients, dominated by noise.

As training progresses, gradients through the softmax cross-entropy VJP shape every weight in $\phi\_q$ and $\phi\_d$, driving the similarity structure from near-uniform to peaked on the diagonal. This is autograd's mechanistic role in the "still random → semantically meaningful" trajectory described in §10.7 of the MHA document.

---

## 10. Optimizer integration

### 10.1 The .grad buffer is a shared contract

Once `.backward()` completes, every leaf tensor with `requires_grad=True` has a populated `.grad`. The optimizer's contract is simple: iterate over `model.parameters()`, read each `.grad`, apply the update rule, and write back to the parameter data.

There is no explicit coupling between autograd and optimizer — they communicate only via the `.grad` buffer. This is what makes it easy to combine any optimizer (SGD, Adam, AdamW, Lion, Muon, ...) with any model.

```python
# What every training loop looks like under the hood
for param in model.parameters():
    if param.grad is None:
        continue                          # skip frozen params
    with torch.no_grad():
        param.data.add_(param.grad, alpha=-learning_rate)   # SGD update
```

### 10.2 zero_grad and set_to_none=True

Because gradients accumulate (§3.3), `optimizer.zero_grad()` must be called between training steps. Two idioms:

```python
optimizer.zero_grad()                  # sets .grad to a zero tensor (in-place)
optimizer.zero_grad(set_to_none=True)  # sets .grad to None
```

The `set_to_none=True` variant has become the default in modern PyTorch (2.0+). It is faster and uses less memory because:

- It skips the in-place `.zero_()` op, saving one memory write per parameter.
- It allows autograd to allocate a fresh gradient buffer on the next backward pass, which can be lazy or cheaper on the accelerator.

The behavior differs in one edge case: `set_to_none=True` produces `None`-valued gradients for parameters that saw no forward-pass usage (e.g., freezing a portion of the graph), whereas `set_to_none=False` gives them a zero tensor. Optimizers must handle `None` gracefully — PyTorch's built-in ones do.

### 10.3 optimizer.step() and torch.no_grad()

Every parameter update is wrapped internally in a `torch.no_grad()` context:

```python
with torch.no_grad():
    param.data -= learning_rate * param.grad
```

Without `no_grad()`, the update itself would be recorded as an autograd operation on the parameter tensor — creating an ever-growing graph across training steps. `no_grad()` disables the graph builder for the duration of the block; ops inside execute forward-only. This is why `optimizer.step()` never appears in the autograd graph — it is invisible to the engine.

The complementary idiom `param.data` (rather than `param`) is another way to bypass autograd: `.data` returns the underlying storage as a raw tensor without any autograd metadata. Modern PyTorch discourages `.data` in favor of `.detach()` (which is safer around version-counter checks), but the pattern is still common in older codebases.

---

## 11. Memory, checkpointing, and mixed precision

### 11.1 What actually gets saved for backward

The largest single memory consumer during training is *not* parameters, gradients, or optimizer state — it is **saved activations**. For a transformer with $L$ layers, sequence length $T$, and hidden dimension $d$, roughly $O(L \cdot T \cdot d)$ tensors are saved for backward *per forward pass*.

Concretely, per attention head, the backward pass needs (at minimum):

- $H^{(\ell)}$ (input to the block) — for gradients into $W\_Q, W\_K, W\_V$
- $Q, K, V$ or a scheme to recompute them
- $A$ (attention weights) — for the softmax VJP and the gradient into $V$
- $\mathrm{Concat}(O)$ — for the gradient into $W\_O$

For a GPT-2-small model (12 layers, 768 hidden, 1024 sequence, batch 8), this can easily consume tens of GB of GPU memory, dwarfing the ~500 MB of parameters.

### 11.2 Activation checkpointing

Introduced by Chen et al. (2016), gradient/activation checkpointing trades compute for memory: only every $k$-th layer's activations are saved. During backward, the missing activations are recomputed on the fly from the nearest saved checkpoint.

Cost: one extra forward pass per checkpoint interval — roughly 30% extra training time. Benefit: activation memory reduced from $O(L)$ to $O(\sqrt{L})$ if checkpoints are placed evenly.

```python
from torch.utils.checkpoint import checkpoint

def forward(self, x):
    for block in self.blocks:
        x = checkpoint(block, x, use_reentrant=False)   # recompute-on-backward
    return x
```

Under the hood, `checkpoint` creates a custom `autograd.Function` whose `forward` runs the block *without* saving intermediate activations (only inputs and outputs), and whose `backward` re-runs the forward pass with a fresh autograd graph to compute the missing gradients.

### 11.3 Mixed precision and GradScaler

Modern accelerators (H100, MI300, TPU v5) have specialized `bfloat16` and `float16` tensor cores that are 2–8× faster than `float32`. Mixed-precision training keeps weights and optimizer state in `float32` but runs forward and backward in reduced precision.

For `float16` (but not `bfloat16`), the dynamic range is small enough that gradients frequently underflow to zero. `torch.cuda.amp.GradScaler` handles this by:

1. Scaling the loss by a large factor $S$ (typically $2^{16}$) before backward — this shifts gradient magnitudes into a range that `float16` can represent.
2. Unscaling the gradients before the optimizer step.
3. Skipping the step if any gradient overflowed to `inf` or `nan`, and halving $S$ for next time.

```python
scaler = torch.cuda.amp.GradScaler()

for x, y in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(x)
        loss = criterion(logits, y)

    scaler.scale(loss).backward()      # scaled backward
    scaler.step(optimizer)              # unscaled step (or skip if inf/nan)
    scaler.update()                     # adjust scale for next step
```

`bfloat16` skips the scaler because its exponent range matches `float32`; only the mantissa is truncated.

### 11.4 Gradient accumulation

If a batch of size $B$ does not fit in memory, run $N$ mini-batches of size $B/N$ and accumulate gradients across them before stepping the optimizer:

```python
accum_steps = 4
optimizer.zero_grad(set_to_none=True)

for i, (x, y) in enumerate(loader):
    loss = criterion(model(x), y) / accum_steps
    loss.backward()                        # gradients accumulate into .grad
    if (i + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

This works precisely because `.grad` is an accumulator (§3.3). The division by `accum_steps` inside the loss keeps the effective gradient scale identical to a full batch of size $B$.

Gradient accumulation is orthogonal to activation checkpointing and mixed precision — all three are frequently combined in large-model training to fit multi-billion-parameter models on commodity GPUs.

---

## 12. Non-differentiable operations

Autograd computes gradients only through operations that have registered backward rules. Some operations are fundamentally non-differentiable and require workarounds.

### 12.1 argmax, sort, boolean indexing

`torch.argmax`, `torch.sort` (indices), `torch.round`, `torch.floor`, and boolean masking based on data-dependent thresholds are all non-differentiable. Their outputs are integer indices or discrete masks; the mapping from continuous inputs to discrete outputs has zero gradient almost everywhere and undefined gradient at the discontinuities.

PyTorch does *not* raise an error when you call `.backward()` through these — it simply produces zero gradients (or `None`) for the branches that pass through them. This can be a silent bug: you might think the model is training when the loss surface is actually flat with respect to the non-differentiable branch.

### 12.2 Straight-through estimator

The **straight-through estimator (STE)** is a hack that pretends a non-differentiable op is the identity during backward:

```python
class StraightThroughRound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)     # discrete forward
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output         # identity backward: y_bar goes to x_bar
```

Used in vector quantization (VQ-VAE), quantized-aware training, and any setting where forward wants discrete outputs but backward needs a working gradient path.

### 12.3 Gumbel-softmax and REINFORCE

Two principled alternatives to STE for sampling discrete choices:

**Gumbel-softmax** approximates a categorical sample as a continuous relaxation:

$$
y = \mathrm{softmax}\left((\log \pi + g) / \tau\right), \quad g_i \sim \mathrm{Gumbel}(0, 1)
$$

As $\tau \to 0$ this converges to a one-hot sample from the categorical distribution with logits $\log \pi$, but remains differentiable throughout. Used in discrete latent-variable models.

**REINFORCE** (score-function estimator) sidesteps differentiability by taking gradients of the *expectation*:

$$
\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[R(y)] = \mathbb{E}_{y \sim \pi_\theta}[R(y) \nabla_\theta \log \pi_\theta(y)]
$$

The gradient is estimated by sampling and computing $R(y) \nabla \log \pi(y)$. High variance but works for any reward, including non-differentiable ones. Underpins policy-gradient reinforcement learning (PPO, GRPO) and RLHF fine-tuning.

---

## 13. Custom autograd functions

When existing PyTorch ops don't cover your use case — a novel operator, a hand-tuned kernel, a fused compound op, or an STE-style hack — you write a `torch.autograd.Function` subclass. The template:

```python
class ScaledExp(torch.autograd.Function):
    """
    Forward: y = alpha * exp(x)
    Backward: dL/dx = dL/dy * alpha * exp(x) = dL/dy * y
    """
    @staticmethod
    def forward(ctx, x, alpha):
        y = alpha * torch.exp(x)
        ctx.save_for_backward(y)          # save the output for the VJP
        ctx.alpha = alpha                  # non-tensor state on ctx
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        grad_x = grad_output * y          # dL/dx
        return grad_x, None                # None because alpha isn't a tensor

# Usage
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = ScaledExp.apply(x, 2.0)
y.sum().backward()
print(x.grad)   # 2 * exp(x)
```

Rules of thumb:

- Return one gradient per `forward` input, in order. `None` for non-tensor inputs or inputs that don't require gradient.
- Save what backward needs via `ctx.save_for_backward(...)` — this is version-counter-aware and correctly detached.
- Non-tensor state (Python ints, floats, strings) can be attached directly to `ctx`.
- Run `torch.autograd.gradcheck(ScaledExp.apply, (x, 2.0))` to numerically verify against finite differences — mandatory when hand-writing a backward.

---

## 14. Higher-order derivatives and the functional API

### 14.1 create_graph=True and second-order gradients

By default, `.backward()` computes gradients but *does not build a graph over the gradient computation itself*. To take gradients of gradients (e.g., for Hessian-vector products, meta-learning inner-loop optimization, or physics-informed neural networks), pass `create_graph=True`:

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3                          # y = x^3, dy/dx = 3x^2, d2y/dx2 = 6x

grad = torch.autograd.grad(y, x, create_graph=True)[0]   # 3x^2 = 12
hess = torch.autograd.grad(grad, x)[0]                   # 6x = 12
print(grad, hess)                    # tensor(12.), tensor(12.)
```

Building the graph over the gradient computation costs memory and time proportional to the backward pass itself, so higher-order autograd is only practical for small models or restricted contexts.

### 14.2 torch.func.grad, jacrev, and vmap

The functional API (originally `functorch`, now `torch.func`) offers a JAX-like alternative to the stateful `.backward()` pattern. Key primitives:

- `torch.func.grad(f)` — returns a function computing the gradient of `f`.
- `torch.func.jacrev(f)` — reverse-mode Jacobian.
- `torch.func.jacfwd(f)` — forward-mode Jacobian, useful when outputs $\gg$ inputs.
- `torch.func.vmap(f)` — vectorizes `f` over an extra batch dimension without a Python loop.

```python
from torch.func import grad, vmap, jacrev

def loss_fn(w, x, y):
    return ((x @ w - y) ** 2).mean()

grad_fn = grad(loss_fn)                          # gradient with respect to w
per_sample_grad = vmap(grad_fn, in_dims=(None, 0, 0))(w, X, Y)   # per-example grads
hessian = jacrev(grad_fn)(w, x, y)               # d2L/dw2
```

`torch.func` is the canonical way to compute **per-sample gradients** (essential for differential privacy, influence functions, and gradient-based data selection) — the stateful `.grad` accumulator does not support them natively because it sums across the batch.

---

## 15. Debugging and inspection

### 15.1 torch.autograd.gradcheck

The gold standard for verifying a hand-written backward: compare against finite differences.

```python
from torch.autograd import gradcheck

x = torch.randn(3, requires_grad=True, dtype=torch.float64)   # doubles!
result = gradcheck(ScaledExp.apply, (x, 2.0), eps=1e-6, atol=1e-4)
print(result)   # True if all VJPs match finite-difference to tolerance
```

Two non-obvious requirements:

- Use `dtype=torch.float64` — `float32` is too imprecise for finite-difference comparison.
- Set `eps` (perturbation size) small enough for accuracy but large enough to avoid float round-off. Default `eps=1e-6` works for most functions.

`gradcheck` is the safety net that keeps custom autograd functions correct.

### 15.2 Anomaly detection

When `.backward()` produces `NaN` or `Inf` gradients, the culprit is often deep in the graph and hard to locate. Anomaly detection wraps every backward call with checks:

```python
with torch.autograd.detect_anomaly():
    loss = model(x, y)
    loss.backward()
```

If a `NaN` appears, PyTorch prints the *forward* op that produced the offending tensor, letting you pinpoint the source (usually `log(0)`, `sqrt(negative)`, or `0/0`). Turn off in production — it slows training by 10–20×.

### 15.3 Visualizing the graph

For pedagogical purposes and small networks, `torchviz` renders the autograd DAG:

```python
from torchviz import make_dot

y = model(x)
dot = make_dot(y, params=dict(model.named_parameters()))
dot.render("graph", format="svg")
```

The output is a Graphviz-drawn DAG showing every `grad_fn` node and its saved tensors. Useful for teaching, for debugging weird detached-tensor bugs, and for confirming that a complex model has the graph structure you expect.

---

## 16. Common pitfalls

### 16.1 Accidentally detaching

Several PyTorch operations silently break the autograd graph. The classic offenders:

| Pattern | Effect |
|---|---|
| `tensor.item()` | Returns a Python scalar; graph broken at that point |
| `tensor.numpy()` | Requires `.detach()` first; converts to NumPy array |
| `tensor.data` | Returns underlying storage without autograd metadata |
| `tensor.detach()` | Explicitly detaches — a leaf with no gradient path |
| `torch.no_grad()` context | Disables graph building for its duration |
| Assignment via `[...]` indexing | Sometimes detaches; use `index_add_` or `scatter_` instead |

If your loss is finite but no `.grad` populates, one of these usually crept into the forward path. Print `loss.grad_fn` and walk `.next_functions` to check the graph structure.

### 16.2 In-place ops and version counters

Every in-place operation (`+=`, `-=`, `.zero_()`, `.copy_()`, `.mul_()`, ...) increments the version counter. If autograd had saved that tensor for a downstream backward, the mismatch raises:

```
RuntimeError: one of the variables needed for gradient computation
has been modified by an inplace operation
```

The fix is almost always to reassign rather than modify in place:

```python
x = x + 1        # safe: creates a new tensor, no version bump on original
x = x.relu()     # safe
x += 1           # DANGER if x is on the graph
x.relu_()        # DANGER
```

In-place ops are legitimate when the tensor is not on the graph (e.g., the parameter's `.data`, or a fresh tensor unrelated to any loss).

### 16.3 Retaining tensors longer than needed

A subtle memory leak: keeping references to autograd-tracked tensors across training steps. For example, appending `loss` to a list for logging:

```python
losses = []
for x, y in loader:
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    losses.append(loss)              # KEEPS THE ENTIRE GRAPH ALIVE
```

Fix by detaching before storing:

```python
    losses.append(loss.item())        # Python scalar — safe
    # or
    losses.append(loss.detach().cpu())
```

Similarly, tensors stored in class attributes (`self.previous_hidden = h`) across forward passes will retain their whole graph unless detached.

---

## 17. Distributed autograd (brief)

For multi-GPU training, autograd interacts with communication primitives (all-reduce, all-gather, reduce-scatter) that live below the autograd graph.

**DistributedDataParallel (DDP).** Each GPU holds a full copy of the model. Forward and backward run independently per GPU on a shard of the batch. Immediately after backward, DDP inserts an all-reduce on gradients — every GPU's `.grad` ends up holding the batch-averaged gradient across all GPUs. Autograd itself is unchanged; DDP hooks into `.backward()` via a *communication hook* that gets a callback after each parameter's gradient is ready.

**Fully Sharded Data Parallel (FSDP).** Weights themselves are sharded across GPUs. Each layer's parameters are gathered just before forward, freed after forward, gathered again for backward, and finally reduced-scatter'd into local shards. The autograd graph is unchanged; FSDP uses `autograd.Function` under the hood to insert the all-gather / reduce-scatter ops as differentiable graph nodes.

**Distributed autograd (RPC).** For model-parallel training (a single model spans multiple machines), PyTorch has a distinct `torch.distributed.autograd` module that builds a graph *across* nodes and coordinates a distributed backward pass via RPC. Rarely used compared to DDP/FSDP but essential for very-large-model pipelines.

---

## 18. torch.compile and the future of autograd

`torch.compile` (2.0+) is PyTorch's ahead-of-time graph capture and code generator. It traces the forward pass through `torch.fx`, applies the *AOTAutograd* pass to produce a joint forward/backward graph, and passes the result to a backend compiler (Inductor, Triton) for kernel fusion and code generation.

Key implications for autograd:

- **The eager autograd engine is bypassed for compiled regions.** Instead of building a dynamic graph and interpreting it in C++, the compiler emits fused CUDA kernels that execute both forward and backward directly.
- **Custom `autograd.Function` classes still work** — they are captured as opaque nodes in the FX graph.
- **Non-standard tensor manipulations (Python-side control flow, mutation) can cause graph breaks**, falling back to eager mode for the broken region. Debugging these is done via `torch._dynamo.config.verbose = True` or `torch._dynamo.explain(fn)`.

For most transformer training pipelines, `torch.compile(model)` yields 20–60% speedups with no code changes; the underlying autograd semantics are preserved.

---

## 19. Summary

The PyTorch autograd engine turns an imperative Python program into an efficient, differentiable computation by:

1. Recording every operation on `requires_grad=True` tensors into a dynamic DAG whose nodes are `autograd.Function` instances and whose edges are `grad_fn` back-pointers (§3–4).
2. Traversing that DAG in reverse-topological order on `.backward()`, applying a VJP at each node to propagate cotangents from output to leaves (§5).
3. Accumulating cotangents into `.grad` attributes on leaf tensors, which optimizers then consume (§10).
4. Handling broadcast, in-place mutations, and multiple consumers via well-defined summation and version-tracking rules (§5.3, §3.5, §4.4).

For a transformer, this machinery is what makes it possible to route gradient information from a next-token-prediction error at position $T$ all the way back to the input embedding of position 1, updating $\approx 10^8$ parameters simultaneously (§8). For a bi-encoder, it distributes the InfoNCE loss's contrastive signal across every query-document pair in a batch and every weight matrix in both encoder towers (§9). Both examples are instances of the same underlying algorithm — reverse-mode automatic differentiation, dynamically built on the fly, executed by a shared C++ engine.

The details in §11–18 exist to make this fundamental picture tractable at scale: activation checkpointing, mixed precision, gradient accumulation, distributed backward, and ahead-of-time compilation all preserve the reverse-mode semantics while relaxing the memory and throughput constraints that would otherwise limit model size and training speed.

Understanding autograd well means being able to answer, for any line of PyTorch code: *what does this line contribute to the graph, what will be saved for backward, and what VJP will run when the loss propagates through here?* The rest is bookkeeping.

---

## Appendix A — Anatomy of `self.W_Q(H)` execution

Sections 3–5 developed the general mechanics of the autograd graph (tensor metadata, forward-time graph construction, backward-time VJP traversal); §6 worked out the VJP for a linear layer in the abstract. This appendix drills into a single, concrete line of PyTorch — the one you have already seen throughout §5 and §8 of [Multi-Head Attention in a Transformer Block](./Multi-Head_Attention_in_Transformer_Block.md):

```python
Q = self.W_Q(H)
```

where `self.W_Q = nn.Linear(d, d, bias=False)` and `H` has shape $(B, T, d)$. The goal is to show exactly what runs on the CPU/GPU on that line, what metadata autograd attaches to the returned tensor, what happens in the C++ engine when `loss.backward()` fires later, and how `self.W_Q.weight.grad` ends up populated in time for `optimizer.step()`. Every claim in the earlier sections shows up somewhere in this walkthrough.

### A.1 What `self.W_Q` actually is — three tensors, two of them Parameters

The `nn.Linear` module you instantiated is an object with a small amount of state. That state consists of exactly two learnable tensors (one, in the `bias=False` case) plus a handful of Python metadata:

```python
self.W_Q.in_features   # int, 32 (or whatever d is)
self.W_Q.out_features  # int, 32
self.W_Q.weight        # torch.nn.Parameter, shape (out_features, in_features) = (d, d)
self.W_Q.bias          # None (because bias=False); otherwise torch.nn.Parameter shape (d,)
```

**`nn.Parameter` is a `Tensor` subclass** whose constructor sets `requires_grad=True` and whose sole purpose is to signal "this tensor is a learnable parameter that must be registered with the parent `nn.Module`." Concretely, when `nn.Linear.__init__` executes:

```python
class Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()   # Kaiming-uniform init
```

three things happen when the `self.weight = nn.Parameter(...)` assignment runs:

1. The `Parameter` is a leaf tensor with `requires_grad=True` — from §3.1's perspective it is exactly the leaf whose `.grad` will accumulate on backward.
2. `nn.Module`'s custom `__setattr__` intercepts the assignment and registers the parameter in `self._parameters` under the name `'weight'`. This is what makes `model.parameters()` iterate over it and what makes `state_dict()` know its canonical name.
3. Any downstream operation that consumes this tensor will produce a tracked (non-leaf) output whose `grad_fn` back-pointer references the operation node — the mechanism from §3.2.

The **shape convention** is one PyTorch idiom worth calling out because it changes every VJP derivation you write against the source: PyTorch stores the linear layer's weight as $\mathbb{R}^{d\_{\mathrm{out}} \times d\_{\mathrm{in}}}$, which is the *transpose* of the matrix $W\_Q \in \mathbb{R}^{d\_{\mathrm{in}} \times d\_{\mathrm{out}}}$ in the standard paper notation. Under this convention `F.linear(input, weight)` computes `input @ weight.T`, and the result equals `input @ W_Q` in paper notation. The transpose is baked into the storage.

### A.2 The forward dispatch chain

Calling an `nn.Module` instance is the Python `__call__` protocol. The full chain from Python down to the GEMM kernel is:

```mermaid
flowchart LR
    A["self.W_Q(H)"] --> B["nn.Module.__call__(self, H)"]
    B --> C["_call_impl runs<br>_forward_pre_hooks"]
    C --> D["nn.Linear.forward(self, H)"]
    D --> E["F.linear(H, self.weight, self.bias)"]
    E --> F["ATen op aten::linear"]
    F --> G["cuBLAS GEMM<br>or MKL / OneDNN / MPS"]
    G --> H["Output tensor Q<br>with grad_fn = MmBackward0"]
    C -.-> I["_forward_hooks and<br>_backward_hooks<br>register around forward"]
```

Step by step:

1. **`nn.Module.__call__`** — This is where forward and backward *hooks* fire. It is why library authors monkey-patch `nn.Linear` (e.g., `peft` for LoRA injection, `torch.profiler` for tracing) at this level rather than at `forward`. `_call_impl` runs `_forward_pre_hooks` → `forward` → `_forward_hooks` → `_backward_hooks` in that order.
2. **`nn.Linear.forward`** — a one-liner in current PyTorch:
   ```python
   def forward(self, input):
       return F.linear(input, self.weight, self.bias)
   ```
3. **`F.linear`** — the actual math primitive; dispatches to the C++ `aten::linear` operator. Schematically:
   ```python
   def linear(input, weight, bias=None):
       return torch._C._nn.linear(input, weight, bias)
   ```
4. **`aten::linear`** — the C++ dispatch layer. In pseudocode:
   ```cpp
   Tensor linear(const Tensor& input,
                 const Tensor& weight,
                 const c10::optional<Tensor>& bias) {
       if (bias.has_value()) {
           return at::addmm(*bias, input, weight.transpose(-2, -1));
       } else {
           return at::matmul(input, weight.transpose(-2, -1));
       }
   }
   ```
5. **`at::matmul` / `at::addmm`** — these dispatch to the backend of the tensors' `Device`: `cublasSgemm` / `cublasBgemm` on CUDA, MKL `sgemm` on Intel CPU, `oneDNN` on newer CPUs, `MPSMatrixMultiplication` on Apple Silicon. All of them are highly optimized general matrix multiplication kernels.

The key point: from the Python caller's perspective, `self.W_Q(H)` looks like a single method invocation, but under the hood it is a five-layer stack that terminates in a hardware-specific BLAS call.

### A.3 What autograd metadata gets attached to `Q`

The step from `at::matmul` to the returned tensor is where autograd inserts its bookkeeping. Because `self.W_Q.weight.requires_grad == True`, the dispatcher routes through an **autograd-wrapped** kernel that:

1. Runs the primal `matmul` to compute `Q`'s data.
2. Constructs a `MmBackward0` node (a C++ `torch::autograd::Node` subclass) with `saved_tensors = (input, weight)`.
3. Attaches that node as `Q.grad_fn`.
4. Populates the node's `next_functions` tuple with references to (a) `H.grad_fn` if `H` is non-leaf, or an `AccumulateGrad` node if `H` is a leaf with `requires_grad=True`, and (b) the `AccumulateGrad` node associated with `self.W_Q.weight`.

Inspecting the result confirms this:

```python
Q = self.W_Q(H)
print(Q.grad_fn)                          # <MmBackward0 object at 0x...>
print(Q.grad_fn.next_functions)
# ((<AccumulateGrad object>, 0), (<...upstream H's grad_fn or AccumulateGrad...>, 0))
```

Diagrammatically, the graph fragment for one call looks like this:

```mermaid
flowchart TD
    W["self.W_Q.weight<br>Parameter, leaf<br>requires_grad=True"]
    WACC["AccumulateGrad<br>writes into weight.grad"]
    H["H<br>activation from upstream<br>grad_fn possibly set"]
    MM["MmBackward0 node<br>saved: input H, weight"]
    Q["Q = self.W_Q(H)<br>grad_fn = MmBackward0"]
    W --> WACC
    WACC -.->|"next_functions[1]"| MM
    H -.->|"next_functions[0]"| MM
    MM --> Q
```

Two properties worth internalizing:

- The `AccumulateGrad` node is the **only** place `.grad` on a leaf tensor is ever written. It reads incoming cotangent from one edge and does `param.grad = (param.grad or 0) + incoming`. This is how §3.3's "gradients accumulate across backward passes" is actually implemented — accumulation happens at this single node type, not inside the ops.
- `MmBackward0.saved_tensors` holds *both* `H` and `weight`. From §4.2: this is what "saved for backward" means concretely. If `H` has shape $(B, T, d)$ and `weight` has shape $(d, d)$, this contributes $B T d + d^2$ floats to the activation memory footprint — the number that shows up in GPU memory profilers.

### A.4 The backward pass — VJP math for the linear layer

When `loss.backward()` eventually fires, the engine walks in reverse topological order until it reaches the `MmBackward0` node created above. What the node computes is the linear-layer VJP from §6, specialized to PyTorch's storage convention.

Let `weight` $= W \in \mathbb{R}^{d\_{\mathrm{out}} \times d\_{\mathrm{in}}}$ be the stored parameter and `input` $= H \in \mathbb{R}^{B \times T \times d\_{\mathrm{in}}}$ the saved input. The forward relation is:

$$
Q_{b, t, :} = H_{b, t, :} \cdot W^\top, \qquad Q \in \mathbb{R}^{B \times T \times d_{\mathrm{out}}}.
$$

Suppose the incoming cotangent from downstream is $\bar Q \in \mathbb{R}^{B \times T \times d\_{\mathrm{out}}}$. The two outgoing cotangents produced by the node are:

$$
\bar H_{b, t, :} = \bar Q_{b, t, :} \cdot W \in \mathbb{R}^{d_{\mathrm{in}}}
$$

$$
\bar W = \sum_{b=1}^{B} \sum_{t=1}^{T} \bar Q_{b, t, :}^{\top} \cdot H_{b, t, :} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}
$$

Two things to notice, both direct consequences of §5.3 (broadcast semantics) and §5.4 (multi-consumer summation):

1. `weight` is used at *every* $(b, t)$ position in the batch (same parameters, different data). Its VJP sums over $b$ and $t$ — exactly the "broadcast becomes sum" rule from §5.3.
2. `input` is used at exactly one $(b, t)$ position, so its VJP has no summation.

For the `bias=True` variant, `F.linear` calls `addmm` and the node type is `AddmmBackward0`. It additionally computes:

$$
\bar b = \sum_{b, t} \bar Q_{b, t, :} \in \mathbb{R}^{d_{\mathrm{out}}}
$$

by the same broadcast-to-sum rule (the bias was broadcast across every $(b, t)$ position in forward).

### A.5 Pseudocode of `MmBackward0` and `AccumulateGrad`

The C++ implementation is a few hundred lines of `torch/csrc/autograd/generated/`, but the essence is what you would write from the math in A.4. Here is a faithful Python reproduction:

```python
class MmBackward0Node:
    """Pseudocode for the node autograd installs when F.linear runs."""

    def __init__(self, input_tensor, weight_tensor,
                 input_next_fn, weight_next_fn):
        # Save what backward will need
        self.saved_input  = input_tensor
        self.saved_weight = weight_tensor

        # Edges to upstream nodes in the graph
        # Each edge is (Node, output_slot). Slot is 0 because both
        # H and weight are single-tensor outputs of their producers.
        self.next_functions = [
            (input_next_fn,  0),   # -> H.grad_fn OR AccumulateGrad for H
            (weight_next_fn, 0),   # -> AccumulateGrad for self.W_Q.weight
        ]

    def apply(self, grad_output):
        """
        grad_output has shape (B, T, d_out)   -- the cotangent Q_bar
        saved_input  has shape (B, T, d_in)   -- the H used in forward
        saved_weight has shape (d_out, d_in)  -- the weight used in forward

        Returns (grad_input, grad_weight), one per next_function.
        """
        # Cotangent into H : (B, T, d_out) @ (d_out, d_in) -> (B, T, d_in)
        grad_input  = grad_output @ self.saved_weight

        # Cotangent into weight: flatten batch and time, then outer product
        gout_flat   = grad_output.reshape(-1, grad_output.shape[-1])
        input_flat  = self.saved_input.reshape(-1, self.saved_input.shape[-1])
        grad_weight = gout_flat.transpose(0, 1) @ input_flat   # (d_out, d_in)

        return grad_input, grad_weight


class AccumulateGradNode:
    """Pseudocode for the terminal node that writes into .grad."""

    def __init__(self, leaf_param):
        self.leaf = leaf_param            # e.g. self.W_Q.weight
        self.next_functions = []          # terminal: no upstream edges

    def apply(self, grad_incoming):
        # Detach so the grad itself is not part of any live graph
        contribution = grad_incoming.detach()
        if self.leaf.grad is None:
            self.leaf.grad = contribution.clone()
        else:
            # Multiple usages of the same parameter add up here.
            self.leaf.grad = self.leaf.grad + contribution
```

Two implementation notes:

- `AccumulateGrad`'s `+=` is where the "gradients accumulate across `.backward()` calls" behavior comes from. Calling `optimizer.zero_grad()` (§10.2) sets `self.leaf.grad` back to `None`, so the next backward starts a fresh accumulation.
- `MmBackward0.apply` returns *two* tensors because `MmBackward0` has *two* `next_functions` edges. The engine feeds each returned tensor into the corresponding edge. If either edge is `None` (e.g., `H.requires_grad == False`), the engine simply discards that contribution — this is the "return `None` for inputs that don't require gradient" convention from §13.

### A.6 The full backward walk — end-to-end sequence

Combining the pseudocode with the engine's topological walk from §5.1, the timeline when `loss.backward()` fires looks like this:

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant Eng as Autograd engine
    participant Down as Downstream nodes
    participant MM as MmBackward0
    participant AccW as AccumulateGrad (weight)
    participant AccH as AccumulateGrad or upstream for H
    participant Weight as self.W_Q.weight
    User->>Eng: loss.backward()
    Eng->>Eng: seed grad_output for loss = 1.0
    Eng->>Down: reverse-topological walk<br>through downstream nodes
    Down->>MM: apply(grad_output = Q_bar)
    MM->>MM: read saved_input H<br>and saved_weight
    MM->>MM: compute grad_input = Q_bar @ W<br>and grad_weight = Q_bar^T @ H
    MM->>AccH: push grad_input via next_functions[0]
    MM->>AccW: push grad_weight via next_functions[1]
    AccW->>Weight: weight.grad plus equals grad_weight
    Eng->>Eng: continue walk to remaining leaves
    Eng-->>User: backward returns
```

After this returns, `self.W_Q.weight.grad` holds $\partial \mathcal{L} / \partial W$ — a tensor of the same shape as `self.W_Q.weight` — ready to be consumed by the optimizer.

### A.7 End-to-end verification

The claims above are verifiable in a five-line script:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
B, T, d = 2, 5, 32

W_Q = nn.Linear(d, d, bias=False)
H   = torch.randn(B, T, d, requires_grad=True)

Q    = W_Q(H)
loss = Q.sum()          # scalar; seeds grad_output = ones_like(Q)
loss.backward()

print("Q.grad_fn:", Q.grad_fn)            # <MmBackward0 object at 0x...>

Q_bar = torch.ones_like(Q)                # what backward saw internally

manual_grad_H = Q_bar @ W_Q.weight        # (B, T, d)
manual_grad_W = (
    Q_bar.reshape(-1, d).transpose(0, 1)
    @ H.detach().reshape(-1, d)
)                                          # (d, d)

assert torch.allclose(H.grad,          manual_grad_H)
assert torch.allclose(W_Q.weight.grad, manual_grad_W)
print("VJP matches hand-computed values.")
```

Running this confirms three things at once: (1) the autograd-attached `grad_fn` is indeed `MmBackward0`; (2) the VJP applied by the engine matches the formula in A.4 to floating-point precision; (3) `.grad` on the leaf ends up holding exactly what `AccumulateGrad` deposited.

### A.8 Interaction with `optimizer.step()`

Once `.backward()` returns, `optimizer.step()` from §10 reads `self.W_Q.weight.grad` and updates `self.W_Q.weight.data` in place. Under AdamW this is:

$$
m \leftarrow \beta_1 m + (1 - \beta_1) g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2) g^2
$$

$$
\hat m = \frac{m}{1 - \beta_1^t}, \qquad \hat v = \frac{v}{1 - \beta_2^t}
$$

$$
W \leftarrow W - \eta \left( \frac{\hat m}{\sqrt{\hat v} + \varepsilon} + \lambda W \right)
$$

where $g = $ `self.W_Q.weight.grad`. Two things worth noting about the interaction:

- The update is wrapped in a `torch.no_grad()` context (§10.3), so `W`'s version counter (§3.5) is bumped but no new autograd node is created. `self.W_Q.weight` remains a leaf.
- The `AccumulateGrad` node created for `self.W_Q.weight` is *persistent* across training steps — the graph edges into it are recreated on each forward pass, but the node itself and the parameter's identity persist. This is why `optimizer` can be constructed once with `W_Q.parameters()` and continue to work every step.

### A.9 What this line contributes to memory, compute, and the graph

Consolidating the anatomy of the single call `Q = self.W_Q(H)`:

| Resource | Amount for one `nn.Linear(d, d)` call on input $(B, T, d)$ |
|---|---|
| Forward FLOPs | $O(B T d^2)$ — one GEMM |
| Backward FLOPs | $O(B T d^2)$ for $\bar H$ plus $O(B T d^2)$ for $\bar W$; total $O(2 B T d^2)$ |
| Activation memory saved for backward | `input` $B T d$ floats + `weight` $d^2$ floats |
| New autograd graph nodes | one `MmBackward0` (or `AddmmBackward0` if bias) |
| Parameter tensors on the autograd graph | `weight` (leaf, always) + `bias` (leaf, if `bias=True`) |
| Persistent state that lives across training steps | `weight` data, `weight.grad` (once first populated), `weight`'s `AccumulateGrad` node, and any optimizer state (Adam's $m$, $v$) |

Everything else in the earlier sections — activation checkpointing, mixed precision, gradient accumulation, LoRA blast-radius arguments, DPO/PPO variants — is a *modification* of the exact machinery documented in this appendix. If you understand what `self.W_Q(H)` does end-to-end, you can construct the analogous story for any other `nn.Module` call in a modern transformer.

### A.10 Cross-reference summary

| Topic in this appendix | Earlier section of this document |
|---|---|
| Parameter tensor, `requires_grad`, leaf status | [§3.1](#31-the-requires_grad-flag), [§3.3](#33-the-grad-accumulator), [§3.4](#34-leaf-tensors-vs-non-leaf-tensors) |
| `grad_fn` back-pointer set on the output | [§3.2](#32-the-grad_fn-back-pointer) |
| Saved-for-backward tensors on `MmBackward0` | [§4.2](#42-saved-for-backward-context) |
| Broadcast becomes sum in the weight gradient | [§5.3](#53-broadcast-semantics-in-backward) |
| VJP formula for the linear layer | [§6](#6-worked-example--gradient-through-a-linear-layer) |
| Reverse-topological engine walk | [§5.1](#51-topological-order-and-the-engines-walk) |
| `AccumulateGrad` and `.grad` accumulation | [§10.1](#101-the-grad-buffer-is-a-shared-contract), [§10.2](#102-zero_grad-and-set_to_nonetrue) |
| Optimizer update wrapped in `no_grad` | [§10.3](#103-optimizerstep-and-torchno_grad) |
| Activation memory saved on every `nn.Linear` call | [§11.1](#111-what-actually-gets-saved-for-backward) |

The same pattern — Parameter tensors registered with a `nn.Module`, autograd-attached `grad_fn` on the output, `MmBackward0`-style VJP, `AccumulateGrad` writing into `.grad`, optimizer update wrapped in `no_grad` — recurs throughout modern PyTorch. The `self.W_Q(H)` walkthrough above is the smallest complete example that touches every one of them.

---

## Appendix B — Tangent and cotangent vectors

[§2.2](#22-forward-mode-vs-reverse-mode-ad) calls the forward-mode seed $\dot{x}$ a tangent vector and the reverse-mode seed $\bar{y}$ a cotangent vector. The names come from differential geometry, and they are more than labels: they say what kind of object each vector is, which space it lives in, and which way it moves through the chain of Jacobians. This appendix makes that precise using only multivariable calculus and linear algebra.

Throughout, $f: \mathbb{R}^n \to \mathbb{R}^m$ is differentiable, $y = f(x)$, and $J = J\_f(x)$ is the $m \times n$ Jacobian at $x$. The dot notation for tangents and the bar notation for cotangents (adjoints) follow Griewank & Walther (reference 3).

### B.1 Tangent vectors are velocities of curves through the input

Take any smooth curve $\gamma(t)$ in input space that passes through $x$ at $t = 0$, and call its velocity there $\dot{x}$:

$$
\gamma(0) = x, \quad \dot{x} = \frac{d\gamma}{dt}(0)
$$

The set of all such velocities at $x$ is the tangent space $T\_x \mathbb{R}^n$. For flat $\mathbb{R}^n$ it is another copy of $\mathbb{R}^n$, but it holds directions and rates of change at the point $x$, not positions. The dot is Newton's notation for a time derivative, which is where the forward-mode notation comes from.

Now push the curve through $f$. The image $f(\gamma(t))$ is a curve in output space that passes through $y$, and by the chain rule its velocity is

$$
\dot{y} = \left. \frac{d}{dt} f(\gamma(t)) \right|_{t=0} = J \dot{x}
$$

So $J$ maps tangent vectors at $x$ to tangent vectors at $y$. This linear map is the differential, or pushforward, of $f$ at $x$:

$$
df_x : T_x \mathbb{R}^n \to T_y \mathbb{R}^m, \quad \dot{x} \mapsto J \dot{x}
$$

Forward mode applies the pushforward one stage at a time: $\dot{y}\_k = J\_{f\_k} \dot{y}\_{k-1}$ is the velocity of the curve after stage $k$. The rest of this section shows how a program can compute these velocities without ever forming a Jacobian.

**The velocity is a Taylor coefficient.** The argument above works for any curve with velocity $\dot{x}$, so choose the simplest one, the straight line $\gamma(t) = x + t \dot{x}$. Expanding $f(\gamma(t))$ in powers of $t$ around $t = 0$ gives an ordinary one-variable Taylor series, whose first-order coefficient is the derivative computed above:

$$
f(x + t \dot{x}) = f(x) + t \left. \frac{d}{dt} f(\gamma(t)) \right|_{t=0} + O(t^2) = f(x) + t J \dot{x} + O(t^2)
$$

So the Jacobian-vector product $J \dot{x}$ is the linear part of how $f$ responds when $x$ is nudged along $\dot{x}$. Finite differences estimate it by picking a small real $t$ and computing $(f(x + t \dot{x}) - f(x)) / t$. That estimate carries the $O(t)$ remainder as an error, and subtracting two nearly equal numbers loses floating-point precision.

**Keeping only the first-order term: dual numbers.** Forward mode extracts the coefficient exactly instead. It replaces the real number $t$ by a formal symbol $\epsilon$ defined by the rule $\epsilon^2 = 0$, in the same way that the imaginary unit $i$ is defined by $i^2 = -1$. Numbers of the form $a + \epsilon b$ are called dual numbers. The rule deletes every term of order two or higher as soon as it appears, so each value carries exactly two components: its primal value $a$ and its tangent $b$. Nothing is approximated. The deleted terms never contribute to the coefficient of $\epsilon$, so that coefficient is the exact derivative. Three small cases show the mechanics:

$$
(x + \epsilon \dot{x})^2 = x^2 + 2 x \dot{x} \epsilon + \dot{x}^2 \epsilon^2 = x^2 + 2 x \dot{x} \epsilon
$$

$$
(a + \epsilon \dot{a})(b + \epsilon \dot{b}) = ab + (a \dot{b} + \dot{a} b) \epsilon
$$

$$
\sin(x + \epsilon \dot{x}) = \sin x + \epsilon \dot{x} \cos x
$$

The first coefficient is $f'(x) \dot{x}$ for $f(x) = x^2$. The second is the product rule, produced by the algebra alone. The third holds because every term of the Taylor series of sine beyond the linear one contains $\epsilon^2$. In general, for any differentiable $f$, the rule turns the Taylor expansion above into an exact identity:

$$
f(x + \epsilon \dot{x}) = f(x) + \epsilon J \dot{x}
$$

**Why evaluating on dual numbers is forward mode.** Composition needs no extra machinery. If stage $k-1$ outputs the dual number $y\_{k-1} + \epsilon \dot{y}\_{k-1}$, stage $k$ returns

$$
f_k(y_{k-1} + \epsilon \dot{y}_{k-1}) = f_k(y_{k-1}) + \epsilon J_{f_k} \dot{y}_{k-1} = y_k + \epsilon \dot{y}_k
$$

which is the forward-mode step $\dot{y}\_k = J\_{f\_k} \dot{y}\_{k-1}$, computed alongside the primal value $y\_k$. Running the whole program on the input $x + \epsilon \dot{x}$ therefore performs the left-to-right recursion of [§2.2](#22-forward-mode-vs-reverse-mode-ad) stage by stage, with the chain rule supplied by the arithmetic. The coefficient of $\epsilon$ in the final output is $J \dot{x}$: one JVP per forward pass.

**Where this lives in PyTorch.** Dual numbers describe PyTorch's forward-mode API, not the `backward()` engine that the rest of this document covers. `torch.autograd.forward_ad.make_dual(x, x_dot)` builds a dual tensor holding the primal $x$ and the tangent $\dot{x}$. Every op called on dual tensors computes the primal output and, through its forward-derivative (JVP) formula, the output tangent, which is the coefficient of $\epsilon$. `unpack_dual` reads the tangent back out:

```python
import torch
import torch.autograd.forward_ad as fwAD

x = torch.tensor([0.5, -1.0, 2.0])
x_dot = torch.tensor([1.0, 0.0, 0.0])     # tangent: nudge the first input only

with fwAD.dual_level():
    dual_x = fwAD.make_dual(x, x_dot)      # x + eps * x_dot
    dual_y = torch.sin(dual_x) * dual_x    # each op propagates (primal, tangent)
    y, y_dot = fwAD.unpack_dual(dual_y)    # y_dot = J x_dot

expected = (torch.cos(x) * x + torch.sin(x)) * x_dot   # product rule by hand
torch.testing.assert_close(y_dot, expected)
```

`torch.func.jvp(f, primals, tangents)` wraps the same mechanism in a functional interface. `loss.backward()` uses neither dual numbers nor this expansion: it propagates cotangents with transposed Jacobians, as described in [B.3](#b3-why-reverse-mode-uses-the-transpose-pushforward-and-pullback). [B.4](#b4-the-pairing-invariant-and-the-dot-product-test) shows that the two modes compute the same derivative information, read in opposite directions.

### B.2 Cotangent vectors are linear measurements of tangent vectors

A cotangent vector, or covector, at $y$ is a linear function that takes a tangent vector at $y$ and returns a number. The set of them is the cotangent space $T^\ast\_y \mathbb{R}^m$, the dual space of $T\_y \mathbb{R}^m$.

The most important covector is the differential of a scalar function. For a loss $\mathcal{L}: \mathbb{R}^m \to \mathbb{R}$, the differential at $y$ takes a direction $v$ and returns how fast the loss changes along it:

$$
d\mathcal{L}_y(v) = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial y_i} v_i = \bar{y}^\top v
$$

The partial derivatives $\bar{y}\_i = \partial \mathcal{L} / \partial y\_i$ are the components of this covector. That is the sense in which $\bar{y}$ is a cotangent: it is not a direction in output space but a measuring device for directions. It answers the question "if $y$ moves with velocity $v$, how fast does the loss change?"

In $\mathbb{R}^m$ with the standard dot product, every covector can be written as $v \mapsto w^\top v$ for a unique column vector $w$, so it is natural to store $\bar{y}$ as an ordinary array with the same shape as $y$. PyTorch does exactly that: `y.grad` and the `grad_outputs` argument of `torch.autograd.grad` have the shape of `y`. This identification is why the distinction between tangents and cotangents is easy to miss in deep learning code. [B.5](#b5-why-the-distinction-matters-change-of-coordinates) shows where it stops being harmless.

### B.3 Why reverse mode uses the transpose: pushforward and pullback

Tangent vectors move forward through $f$: a velocity at $x$ becomes a velocity at $y$. Covectors move the other way. Given a covector $w$ at $y$, we get a covector at $x$ by first pushing a tangent vector forward and then measuring it there:

$$
(f^\ast w)(v) = w(J v) \quad \text{for every } v \in T_x \mathbb{R}^n
$$

This is the pullback of $w$ by $f$. Writing $w$ as the column vector $\bar{y}$ and regrouping,

$$
\bar{y}^\top (J v) = (J^\top \bar{y})^\top v
$$

so the pulled-back covector has components $\bar{x} = J^\top \bar{y}$. The transpose in the VJP is therefore not a computational trick; it is what "push forward, then measure" looks like in components. When $\bar{y} = \partial \mathcal{L} / \partial y$, the result is the gradient of $\mathcal{L} \circ f$ with respect to $x$, which is the chain rule for gradients.

For the composite $f = f\_n \circ \cdots \circ f\_1$, write $J\_k = J\_{f\_k}(y\_{k-1})$ with $y\_0 = x$. Pushforwards compose in the same order as the functions, and pullbacks compose in the opposite order:

$$
\dot{y}_n = J_n J_{n-1} \cdots J_1 \dot{x}
$$

$$
\bar{x} = J_1^\top J_2^\top \cdots J_n^\top \bar{y}_n
$$

This is why forward mode runs left to right and reverse mode right to left in [§2.2](#22-forward-mode-vs-reverse-mode-ad). The reverse sweep needs every $J\_k$, and each $J\_k$ depends on $y\_{k-1}$, so the forward pass has to finish first and its activations have to be saved ([§4.2](#42-saved-for-backward-context), [§11.1](#111-what-actually-gets-saved-for-backward)). When $f\_n$ produces the scalar loss, the seed is $\bar{y}\_n = 1$, and one reverse sweep returns the full gradient $\nabla\_x \mathcal{L}$; this is the argument of [§2.3](#23-why-reverse-mode-dominates-deep-learning).

### B.4 The pairing invariant and the dot-product test

A covector applied to a tangent vector gives a number, written $\langle \bar{y}, \dot{y} \rangle = \bar{y}^\top \dot{y}$. If both modes run through the same chain, this number is the same at every stage:

$$
\langle \bar{y}_{k-1}, \dot{y}_{k-1} \rangle = (J_k^\top \bar{y}_k)^\top \dot{y}_{k-1} = \bar{y}_k^\top J_k \dot{y}_{k-1} = \langle \bar{y}_k, \dot{y}_k \rangle
$$

so it also holds end to end:

$$
\langle \bar{x}, \dot{x} \rangle = \langle \bar{y}_n, \dot{y}_n \rangle
$$

With $\bar{y}\_n = \partial \mathcal{L} / \partial y\_n$, both sides equal the directional derivative of the loss along $\dot{x}$. Geometrically, it makes no difference whether the velocity is pushed all the way forward and measured at the output, or the measurement is pulled all the way back and applied at the input.

This gives a cheap correctness check for any hand-written JVP and VJP pair, for example a custom `autograd.Function` that defines both `backward` and `jvp` ([§13](#13-custom-autograd-functions)). Pick a random tangent and a random cotangent and compare the two inner products. The check is usually called the dot-product test or adjoint test:

```python
import torch
from torch.func import jvp, vjp

W = torch.randn(3, 4)
f = lambda x: torch.tanh(x @ W)

x = torch.randn(3)
x_dot = torch.randn(3)   # tangent at x: same shape as x
y_bar = torch.randn(4)   # cotangent at y = f(x): same shape as y

_, y_dot = jvp(f, (x,), (x_dot,))   # pushforward
_, vjp_fn = vjp(f, x)
(x_bar,) = vjp_fn(y_bar)            # pullback

torch.testing.assert_close(torch.dot(y_bar, y_dot), torch.dot(x_bar, x_dot))
```

### B.5 Why the distinction matters: change of coordinates

In fixed Euclidean coordinates both kinds of vector are stored as arrays, and the distinction can look pedantic. It shows up as soon as the coordinates change. Suppose the input is reparametrized as $x = A u$ with $A$ invertible. A curve $u(t)$ maps to the curve $A u(t)$, so velocities transform as

$$
\dot{x} = A \dot{u}, \quad \dot{u} = A^{-1} \dot{x}
$$

The gradient follows the pullback rule from [B.3](#b3-why-reverse-mode-uses-the-transpose-pushforward-and-pullback) with $J = A$:

$$
\bar{u} = A^\top \bar{x}
$$

Unless $A$ is orthogonal, $A^{-1}$ and $A^\top$ differ, so the two kinds of vector transform differently. This is why physicists call tangent vectors contravariant and covectors covariant. The pairing from [B.4](#b4-the-pairing-invariant-and-the-dot-product-test) is unaffected, because $\bar{u}^\top \dot{u} = \bar{x}^\top A A^{-1} \dot{x} = \bar{x}^\top \dot{x}$.

The practical consequence is in optimization. A gradient-descent step $\theta \leftarrow \theta - \eta \bar{\theta}$ adds a cotangent to a point as if it were a direction, and that identification relies on the standard dot product of the current coordinates. Take one step of size $\eta$ in $u$ coordinates and map it back to $x$:

$$
\Delta x = A \Delta u = -\eta A A^\top \bar{x}
$$

This equals $-\eta \bar{x}$ only when $A A^\top = I$. Plain gradient descent in $u$ coordinates is preconditioned gradient descent in $x$ coordinates. In general, turning a covector into a step direction requires a metric, a symmetric positive-definite matrix $G$:

$$
\Delta x = -\eta G^{-1} \bar{x}
$$

SGD uses $G = I$, natural gradient uses the Fisher information matrix, and Adam's per-coordinate scaling acts roughly like a diagonal $G$. The choice of $G$ is a modelling decision; the gradient itself, as a covector, does not depend on it.

### B.6 Summary

| | Tangent vector $\dot{x}$ | Cotangent vector $\bar{y}$ |
|---|---|---|
| What it is | Velocity of a curve through the point | Linear function from velocities to numbers |
| Where it lives | $T\_x \mathbb{R}^n$, at the input | $T^\ast\_y \mathbb{R}^m$, the dual of the tangent space at the output |
| How it moves through $f$ | Pushed forward: $\dot{y} = J \dot{x}$ | Pulled back: $\bar{x} = J^\top \bar{y}$ |
| AD mode | Forward mode (JVP), left to right | Reverse mode (VJP), right to left |
| PyTorch | `torch.func.jvp` tangents, `forward_ad.make_dual` | `torch.func.vjp`, `grad_outputs`, `.grad` |
| Under the reparametrization $x = A u$ | $\dot{u} = A^{-1} \dot{x}$ (contravariant) | $\bar{u} = A^\top \bar{x}$ (covariant) |

---

## Appendix C — `backward()` and `autograd.grad()`: two ways to request a VJP

[§2.2](#22-forward-mode-vs-reverse-mode-ad) and [§5.4](#54-multiple-output-tensors-and-grad_outputs) use two calls with a seed vector $v$, where $y$ is a non-scalar output and $y\_k$ is an intermediate tensor on the way to it:

```python
y.backward(gradient=v)
torch.autograd.grad(y, y_k, grad_outputs=v)
```

Both run the same reverse sweep from the same seed, and for any given tensor they produce the same numbers. They differ in two ways: which tensors get a gradient, and where that gradient goes.

- **`y.backward(gradient=v)`** sweeps back to every leaf that $y$ depends on and *adds* the results to the leaves' `.grad` buffers. It returns `None`.
- **`torch.autograd.grad(y, y_k, grad_outputs=v)`** sweeps back only as far as $y\_k$ and *returns* the result. It writes to no `.grad` buffer.

### C.1 What both calls compute

Take $y = f(x)$ with $x \in \mathbb{R}^n$, $y \in \mathbb{R}^m$ and Jacobian $J = J\_f(x)$. Given a seed $v$ with the shape of $y$, both calls compute the vector-Jacobian product

$$
\bar{x} = J^\top v = \sum_{i=1}^{m} v_i \nabla_x y_i = \nabla_x \left( \sum_{i=1}^{m} v_i y_i \right)
$$

This can be read in two equivalent ways:

- It is a weighted sum of the gradients of the individual outputs, and $v\_i$ is the weight of output $y\_i$.
- It is the ordinary gradient of the scalar $v^\top y$, with $v$ held constant.

Neither call returns the Jacobian. A non-scalar $y$ has one gradient per component, and a single reverse sweep can only deliver one combination of them. The seed says which combination you want. For a scalar $y$ the only sensible default is 1, so PyTorch lets you omit it; for any other shape, omitting it raises `grad can be implicitly created only for scalar outputs`.

| Seed $v$ | What you get |
|---|---|
| omitted ($y$ is a scalar) | the gradient of $y$ |
| `torch.ones_like(y)` | the gradient of `y.sum()` |
| the unit vector $e\_i$ | the gradient of the single output $y\_i$, which is row $i$ of $J$ |
| $\partial \mathcal{L} / \partial y$ | the gradient of the loss $\mathcal{L}$ with respect to $x$, by the chain rule |

**A worked example.** Let $x = (x\_1, x\_2)$ and $y = (x\_1 x\_2, x\_1^2, 3 x\_2)$. At $x = (2, 3)$ the Jacobian is

$$
J = \begin{pmatrix} x_2 & x_1 \cr 2 x_1 & 0 \cr 0 & 3 \end{pmatrix} = \begin{pmatrix} 3 & 2 \cr 4 & 0 \cr 0 & 3 \end{pmatrix}
$$

With the seed $v = (1, 10, 100)$, each component of $\bar{x}$ is a column of $J$ dotted with $v$:

$$
\bar{x}_1 = 1 \cdot 3 + 10 \cdot 4 + 100 \cdot 0 = 43, \quad \bar{x}_2 = 1 \cdot 2 + 10 \cdot 0 + 100 \cdot 3 = 302
$$

Both calls return these numbers, in different places:

```python
import torch

def f(x):
    return torch.stack([x[0] * x[1], x[0] ** 2, 3 * x[1]])

x = torch.tensor([2.0, 3.0], requires_grad=True)
v = torch.tensor([1.0, 10.0, 100.0])

result = f(x).backward(gradient=v)
print(result)      # None
print(x.grad)      # tensor([ 43., 302.])

x.grad = None
x_bar, = torch.autograd.grad(f(x), x, grad_outputs=v)
print(x_bar)       # tensor([ 43., 302.])
print(x.grad)      # None -- nothing was accumulated
```

`autograd.grad` returns a tuple with one entry per requested input, even when there is only one. Hence the comma in `x_bar, =`, or the `[0]` used in [§14.1](#141-create_graphtrue-and-second-order-gradients).

### C.2 How far the sweep goes

For the chain $x \to y\_1 \to \cdots \to y\_k \to \cdots \to y\_n = y$ of [§2.2](#22-forward-mode-vs-reverse-mode-ad), naming $y\_k$ as the input stops the sweep there:

$$
\bar{y}_k = J_{f_{k+1}}^\top \cdots J_{f_n}^\top v
$$

`y.backward(gradient=v)` passes through the same $\bar{y}\_k$, discards it once it has been used, and continues down to the leaves:

$$
\bar{x} = J_{f_1}^\top \cdots J_{f_k}^\top \bar{y}_k
$$

```mermaid
flowchart LR
    subgraph bw ["y.backward(gradient=v)"]
        Y_A["y, seeded with v"] -.-> D_A["..."] -.-> YK_A["y_k: gradient passes through"] -.-> E_A["..."] -.-> X_A["leaves: result added to .grad"]
    end
    subgraph gr ["torch.autograd.grad(y, y_k, grad_outputs=v)"]
        Y_B["y, seeded with v"] -.-> D_B["..."] -.-> YK_B["y_k: result returned, sweep ends"]
    end
```

In a real network each stage also has parameters. They are leaves, so `backward()` fills the `.grad` of every one of them, while `autograd.grad` with `y_k` as its only input leaves them all alone:

```python
import torch

torch.manual_seed(0)
W1 = torch.randn(2, 4, requires_grad=True)
W2 = torch.randn(4, 3, requires_grad=True)
x = torch.tensor([2.0, 3.0], requires_grad=True)
v = torch.tensor([1.0, 10.0, 100.0])

# autograd.grad: the gradient at y_k, and no side effects
y_k = torch.tanh(x @ W1)
y = y_k @ W2
y_k_bar, = torch.autograd.grad(y, y_k, grad_outputs=v)
torch.testing.assert_close(y_k_bar, W2 @ v)            # J^T v for the last stage, by hand
assert x.grad is None and W1.grad is None and W2.grad is None

# backward: every leaf gets a gradient; y_k keeps one only because we ask for it
y_k = torch.tanh(x @ W1)
y = y_k @ W2
y_k.retain_grad()
y.backward(gradient=v)
torch.testing.assert_close(y_k.grad, y_k_bar)          # the same numbers
assert all(t.grad is not None for t in (x, W1, W2))
```

The full comparison:

| | `y.backward(gradient=v)` | `torch.autograd.grad(y, y_k, grad_outputs=v)` |
|---|---|---|
| Tensors that get a gradient | every leaf with `requires_grad=True` that $y$ depends on | only the tensors you name, leaf or not |
| Where the result goes | added to `.grad`; the call returns `None` | returned as a tuple; no `.grad` changes |
| Gradient at an intermediate $y\_k$ | only with `y_k.retain_grad()` beforehand | returned directly |
| Part of the graph that runs | all of it, down to the leaves | only the nodes between $y$ and $y\_k$ |
| Running it for a second graph | adds to the first result | gives an independent result |
| A tensor that $y$ does not depend on | its `.grad` is left as it was | raises an error, unless `allow_unused=True` (returns `None`) or `materialize_grads=True` (returns zeros) |
| Name of the seed argument | `gradient` | `grad_outputs` |
| DistributedDataParallel | gradients are averaged across processes | returns the local gradient only |

Three rules are the same for both. The seed must have the shape of $y$. The graph is freed afterwards unless you pass `retain_graph=True`. And `create_graph=True` makes the result itself differentiable.

`backward()` also accepts a list of target tensors. `y.backward(gradient=v, inputs=[y_k])` writes to `y_k.grad` and to nothing else, which leaves only one difference between the two calls: one accumulates, the other returns.

### C.3 When to use `backward(gradient=v)`

Use `backward()` when the gradients are meant for an optimizer. The optimizer reads `.grad` ([§10.1](#101-the-grad-buffer-is-a-shared-contract)), and adding up contributions from several sweeps is exactly what you want ([§11.4](#114-gradient-accumulation)). Most training code calls it on a scalar loss and never needs a seed.

The seed matters when **the loss lives in a different graph from the model**. Somebody has already computed $v = \partial \mathcal{L} / \partial y$, and what remains is to carry it through the model. Pipeline parallelism works this way: each device receives the gradient of its output from the next device and seeds its own backward with it. So does gradient caching for contrastive training (Gao et al., reference 14), shown here.

InfoNCE couples every pair in the batch ([§9.3](#93-in-batch-negatives-and-gradient-distribution)), so you cannot split the batch into micro-batches and add up their losses. But the coupling goes only through the embeddings. Compute $\partial \mathcal{L} / \partial z$ for the whole batch of embeddings $z$ first, then push it through the encoder one chunk at a time:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
encoder = torch.nn.Linear(16, 8)
x = torch.randn(32, 16)                        # 16 queries followed by their 16 documents

def info_nce(z):
    z = F.normalize(z, dim=1)
    return F.cross_entropy(z[:16] @ z[16:].T / 0.05, torch.arange(16))

# Reference: one graph that holds the encoder activations of the whole batch
info_nce(encoder(x)).backward()
reference = encoder.weight.grad.clone()
encoder.zero_grad()

# 1. Encode everything without building a graph
with torch.no_grad():
    z = encoder(x)
z.requires_grad_(True)

# 2. Differentiate the loss with respect to the embeddings only
v, = torch.autograd.grad(info_nce(z), z)       # v = dL/dz, shape (32, 8)

# 3. Re-encode chunk by chunk, seeding each backward with its slice of v
for x_chunk, v_chunk in zip(x.split(8), v.split(8)):
    encoder(x_chunk).backward(gradient=v_chunk)

torch.testing.assert_close(encoder.weight.grad, reference)
```

The example uses both calls for what each does best. Step 2 wants one particular gradient as a value, so it uses `autograd.grad`. Step 3 wants the parameter gradients of all chunks added together, so it uses `backward`. Encoder activations are only ever held for one chunk. An encoder with dropout would need the same random state in steps 1 and 3.

### C.4 When to use `autograd.grad(..., grad_outputs=v)`

Use `autograd.grad` when the gradient is a value you want to work with, not an update for an optimizer.

**A gradient at one activation.** Saliency maps, Grad-CAM and similar probes need $\partial y / \partial y\_k$ for one hidden layer. `autograd.grad` returns it without touching the parameters' `.grad`, so the probe can run in the middle of training without corrupting the next optimizer step. The example in C.2 is this case.

**A gradient inside the forward pass.** Some models use a gradient as part of their computation: a force $-\nabla\_h V\_\theta(h)$ derived from a learned potential, or a gradient penalty in the loss. Training must then differentiate *through* that gradient, which requires `create_graph=True`:

```python
import torch

torch.manual_seed(0)
V = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
h = torch.randn(8, 4, requires_grad=True)
target = torch.randn(8, 4)

energy = V(h)                                  # shape (8, 1): one energy per row
grad_V, = torch.autograd.grad(energy, h, grad_outputs=torch.ones_like(energy),
                              create_graph=True)
h_next = h - 0.1 * grad_V                      # one step along the force -grad_V

loss = ((h_next - target) ** 2).mean()
loss.backward()                                # fills .grad of V's parameters, through the force
assert V[0].weight.grad is not None
```

Here the seed of ones is not a shortcut that loses information. Row $b$ of `energy` depends only on row $b$ of `h`, so the gradient of the sum, read row by row, is each row's own gradient. `torch.autograd.grad(energy.sum(), h, ...)` is the same call in a different spelling. Without `create_graph=True` the code still runs, but `grad_V` becomes a constant: the parameters of `V` get no gradient, and nothing warns you.

**A Hessian-vector product.** The output of the first call is a vector, so the second call needs a seed, and the seed is the vector you want to multiply by:

```python
import torch

w = torch.tensor([1.0, 2.0], requires_grad=True)
u = torch.tensor([1.0, -1.0])

loss = w[0] ** 2 * w[1]                                        # Hessian [[2 w2, 2 w1], [2 w1, 0]]
g, = torch.autograd.grad(loss, w, create_graph=True)
Hu, = torch.autograd.grad(g, w, grad_outputs=u)
print(Hu)                                                      # tensor([2., 2.])
```

**A partial derivative instead of a total one.** The tensor you name decides which paths count. Suppose each position $t$ of a sequence reads a running sum of all positions up to $t$, and $V$ depends on both the sum and the position itself:

```python
import torch

h = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
context = h.cumsum(0)                          # [1, 3, 6]: position t reads positions 0..t
h_in = h.clone()                               # same values, separate node in the graph
V = (context * h_in).sum()

total, = torch.autograd.grad(V, h, retain_graph=True)
partial, = torch.autograd.grad(V, h_in)
print(total)       # tensor([7., 8., 9.])
print(partial)     # tensor([1., 3., 6.])
```

Differentiating with respect to `h` follows both paths and gives the total derivative. Position 0 receives 7, of which only 1 comes from its own term. The other 6 arrive through `context` from every position that reads it, including the later ones. In a causal model, a force computed this way would leak information from the future. Differentiating with respect to the copy `h_in` follows only the direct path and gives the partial derivative at fixed context. `context` is still connected to `h`, so a loss computed further on can train through it, which would not be the case had we written `h.detach().cumsum(0)`.

### C.5 Pitfalls

- **Using `backward()` for a diagnostic.** It adds to the `.grad` of every parameter it reaches, and the next `optimizer.step()` uses the sum. Nothing raises an error. Use `autograd.grad`, or pass `inputs=`.
- **Calling `autograd.grad` twice on one graph.** The first call frees the buffers it used, even if it stopped at $y\_k$. A later `torch.autograd.grad(y, x, grad_outputs=v)` then fails with `Trying to backward through the graph a second time`. Pass `retain_graph=True` to the first call, or request both at once with `torch.autograd.grad(y, [y_k, x], grad_outputs=v)`.
- **Naming a tensor that is not in the graph of $y$.** `y_k[:2]` or `y_k.clone()`, created after $y$ was computed, is a new node that $y$ never used. The call raises `One of the differentiated Tensors appears to not have been used in the graph`. Name the same tensor object that the forward pass used.
- **Using `backward(create_graph=True)` for second derivatives.** It stores a differentiable gradient in `.grad`, which creates a reference cycle between the parameter and its gradient. PyTorch warns that this can leak memory and recommends `autograd.grad` instead.
- **Using `autograd.grad` for training under DistributedDataParallel.** DDP averages gradients when they are accumulated into `.grad` ([§17](#17-distributed-autograd-brief)). `autograd.grad` never accumulates, so each process gets the gradient of its own shard.
- **Combining `autograd.grad` with reentrant checkpointing.** `torch.utils.checkpoint` with `use_reentrant=True` ([§11.2](#112-activation-checkpointing)) raises an error under `autograd.grad` and under `backward(inputs=...)`. Use `use_reentrant=False`.

### C.6 Summary

| You want | Call |
|---|---|
| gradients for `optimizer.step()` | `loss.backward()` |
| to continue a backward pass whose gradient $v = \partial \mathcal{L} / \partial y$ was computed elsewhere | `y.backward(gradient=v)` |
| the gradient at one activation, with no side effects | `torch.autograd.grad(y, y_k, grad_outputs=v)` |
| a gradient that is part of the model or of the loss | `torch.autograd.grad(..., create_graph=True)` |
| a Hessian-vector product | two nested `autograd.grad` calls, the second seeded with the vector |
| one row of the Jacobian | either call, with $v = e\_i$; for the whole matrix, `torch.func.jacrev` ([§14.2](#142-torchfuncgrad-jacrev-and-vmap)) |

---

## 20. References

1. Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019.
2. Baydin et al., *Automatic Differentiation in Machine Learning: a Survey*, JMLR 2018.
3. Griewank & Walther, *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd ed., SIAM 2008 (the canonical AD reference).
4. Chen et al., *Training Deep Nets with Sublinear Memory Cost*, arXiv:1604.06174, 2016 (gradient checkpointing).
5. Micikevicius et al., *Mixed Precision Training*, ICLR 2018.
6. Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 (AdamW).
7. Bengio, Léonard & Courville, *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*, arXiv:1308.3432, 2013 (straight-through estimator).
8. Jang, Gu & Poole, *Categorical Reparameterization with Gumbel-Softmax*, ICLR 2017.
9. Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 1992 (REINFORCE).
10. Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*, VLDB 2023.
11. van der Merwe et al., *AOTAutograd*, PyTorch 2.0 blog, 2023.
12. Bradbury et al., *JAX: Autograd and XLA*, 2018–present — canonical reference implementation of a functional AD system, referenced by `torch.func`.
13. *PyTorch Autograd mechanics documentation*: <https://pytorch.org/docs/stable/notes/autograd.html>.
14. Gao, Zhang, Han & Callan, *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup*, RepL4NLP 2021, arXiv:2101.06983 (gradient caching).
