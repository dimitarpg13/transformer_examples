# Perplexity and Cross-Entropy in Language Modeling — A Deep Dive

*Compiled by D. Gueorguiev with Claude Opus 5.5 — December 4, 2026*

---

## Table of Contents

- [1. Scope and prerequisites](#1-scope-and-prerequisites)
  - [1.1 Notation](#11-notation)
- [2. Information theory in five equations](#2-information-theory-in-five-equations)
  - [2.1 Surprisal](#21-surprisal)
  - [2.2 Entropy](#22-entropy)
  - [2.3 Cross-entropy](#23-cross-entropy)
  - [2.4 KL divergence and the cross-entropy decomposition](#24-kl-divergence-and-the-cross-entropy-decomposition)
  - [2.5 Nats, bits, and a worked example](#25-nats-bits-and-a-worked-example)
- [3. Language modeling as next-token prediction](#3-language-modeling-as-next-token-prediction)
  - [3.1 The chain-rule factorization](#31-the-chain-rule-factorization)
  - [3.2 Teacher forcing and the shift by one](#32-teacher-forcing-and-the-shift-by-one)
  - [3.3 From hidden states to a distribution over the vocabulary](#33-from-hidden-states-to-a-distribution-over-the-vocabulary)
- [4. Cross-entropy as the transformer loss](#4-cross-entropy-as-the-transformer-loss)
  - [4.1 Per-token loss with one-hot targets](#41-per-token-loss-with-one-hot-targets)
  - [4.2 Maximum likelihood is cross-entropy minimization](#42-maximum-likelihood-is-cross-entropy-minimization)
  - [4.3 Batching, padding, and ignore_index](#43-batching-padding-and-ignore_index)
  - [4.4 The gradient of the loss with respect to the logits](#44-the-gradient-of-the-loss-with-respect-to-the-logits)
  - [4.5 Cross-entropy in PyTorch](#45-cross-entropy-in-pytorch)
- [5. Perplexity](#5-perplexity)
  - [5.1 Definition](#51-definition)
  - [5.2 Three equivalent forms](#52-three-equivalent-forms)
  - [5.3 The branching-factor interpretation](#53-the-branching-factor-interpretation)
  - [5.4 Bounds and the loss at initialization](#54-bounds-and-the-loss-at-initialization)
  - [5.5 The irreducible floor](#55-the-irreducible-floor)
  - [5.6 Reading loss differences as perplexity ratios](#56-reading-loss-differences-as-perplexity-ratios)
  - [5.7 Tokenizer dependence, bits per byte, and word-level perplexity](#57-tokenizer-dependence-bits-per-byte-and-word-level-perplexity)
  - [5.8 What the floor says about the corpus](#58-what-the-floor-says-about-the-corpus)
- [6. Computing perplexity correctly](#6-computing-perplexity-correctly)
  - [6.1 Token-weighted averaging](#61-token-weighted-averaging)
  - [6.2 Evaluation mode and no_grad](#62-evaluation-mode-and-no_grad)
  - [6.3 Sliding-window evaluation for long texts](#63-sliding-window-evaluation-for-long-texts)
  - [6.4 What perplexity does not measure](#64-what-perplexity-does-not-measure)
- [7. The training loop — how perplexity gets minimized](#7-the-training-loop--how-perplexity-gets-minimized)
  - [7.1 The loop at a glance](#71-the-loop-at-a-glance)
  - [7.2 One optimizer step in detail](#72-one-optimizer-step-in-detail)
  - [7.3 Forward pass: from token ids to loss](#73-forward-pass-from-token-ids-to-loss)
  - [7.4 Backward pass: how the gradient lowers perplexity](#74-backward-pass-how-the-gradient-lowers-perplexity)
  - [7.5 AdamW, the learning-rate schedule, and gradient clipping](#75-adamw-the-learning-rate-schedule-and-gradient-clipping)
  - [7.6 Gradient accumulation and mixed precision](#76-gradient-accumulation-and-mixed-precision)
  - [7.7 Reference implementation](#77-reference-implementation)
- [8. Notebook walkthrough — training a model down to the floor](#8-notebook-walkthrough--training-a-model-down-to-the-floor)
- [9. Reading loss and perplexity curves for a 30M-parameter model](#9-reading-loss-and-perplexity-curves-for-a-30m-parameter-model)
  - [9.1 The phases of a typical run](#91-the-phases-of-a-typical-run)
  - [9.2 Baselines to beat](#92-baselines-to-beat)
  - [9.3 Diagnostics](#93-diagnostics)
  - [9.4 How many tokens a 30M model needs](#94-how-many-tokens-a-30m-model-needs)
- [10. Scaling laws — predicting final perplexity from model size and token count](#10-scaling-laws--predicting-final-perplexity-from-model-size-and-token-count)
  - [10.1 The Kaplan fit](#101-the-kaplan-fit)
  - [10.2 The Chinchilla fit](#102-the-chinchilla-fit)
  - [10.3 What the fits predict for a 30M model](#103-what-the-fits-predict-for-a-30m-model)
  - [10.4 What transfers and what does not](#104-what-transfers-and-what-does-not)
  - [10.5 Empirical reference points](#105-empirical-reference-points)
  - [10.6 Fitting your own scaling law](#106-fitting-your-own-scaling-law)
- [11. Pitfalls checklist](#11-pitfalls-checklist)
- [12. Summary](#12-summary)
- [13. References](#13-references)

---

## 1. Scope and prerequisites

This tutorial is for someone who is already training small decoder-only transformers (on the order of 30M parameters) and sees two numbers in the training log: a **loss** around 3 or 4 and a **perplexity** in the tens. It answers three questions:

1. What is cross-entropy, and why is it the loss that every autoregressive transformer minimizes?
2. What is perplexity, and why is it simply the exponential of that loss?
3. What exactly happens in the training loop that makes perplexity go down, and how do you measure it without fooling yourself?

You should be comfortable with PyTorch, `nn.Module`, `loss.backward()`, and the general shape of a GPT-style model (token embedding, a stack of attention and MLP blocks, a final projection to the vocabulary). For the attention internals see [Multi-Head Attention in a Transformer Block](Multi-Head_Attention_in_Transformer_Block.md); for how `backward()` works see [The PyTorch Autograd Engine](PyTorch_Autograd_Engine_Deep_Dive.md); for loss spikes and divergence see [Training Instabilities in Transformers](Training_Instabilities_in_Transformers.md).

Every code excerpt in this document was run with PyTorch 2.x on CPU, and the printed outputs are the actual outputs.

The concepts build on each other in this order:

```mermaid
flowchart LR
    S["Surprisal<br/>minus log p of one outcome"] --> H["Entropy<br/>average surprisal under p"]
    H --> CE["Cross-entropy<br/>surprisal under model q,<br/>averaged over data from p"]
    CE --> KL["KL divergence<br/>cross-entropy minus entropy"]
    CE --> LM["LM training loss<br/>mean NLL of the next token"]
    LM --> PPL["Perplexity<br/>exp of the LM loss"]
    KL --> GAP["Gap to the floor<br/>how far PPL is from the best possible"]
```

### 1.1 Notation

The symbols below are defined where they first appear; this list collects them in one place. Each letter has one meaning throughout the document. Logarithms are natural (nats) unless a section says otherwise. The **Code** column gives the matching variable in the code excerpts, mostly the reference implementation of §7.7; a dash means the quantity has no variable of its own.

**Data and probability**

| Symbol | Meaning | Where | Code |
|---|---|---|---|
| $p$ | The true data distribution; $p(\cdot \mid x\_{\lt t})$ is the true next-token distribution | §2, §5.5 | `p` (§2.5), `P` (§8) |
| $q$, $q\_\theta$ | The model's distribution, with parameters $\theta$ | §2, §3 | `q` (§2.5), `F.softmax(logits, dim=-1)` |
| $\theta$ | All trainable parameters of the model | §3 onward | `model.parameters()` |
| $I(x)$ | Surprisal of outcome $x$: $-\log p(x)$ | §2.1 | — |
| $H(p)$ | Entropy of $p$ | §2.2 | `H_p` |
| $H(p, q)$ | Cross-entropy of model $q$ on data from $p$ | §2.3 | `H_pq` |
| $D\_{\mathrm{KL}}(p \parallel q)$ | KL divergence from $p$ to $q$ | §2.4 | `KL` |
| $H\_{\mathrm{rate}}$ | Entropy rate of the data source: the irreducible loss per token | §5.5, §5.8, §8 | `H_rate` |
| $H\_T$ | Floor for a model that sees only the last $T$ tokens; at least $H\_{\mathrm{rate}}$ | §5.8 | — |
| $V$ | Vocabulary size | §2.2 onward | `vocab_size`, `V` |
| $x\_t$ | Token id at position $t$; $x\_{\lt t}$ and $x\_{\le t}$ are the prefixes before and up to $t$ | §3 | `x[:, t]`, `idx` |
| $y\_t$ | Target at position $t$, the next token: $y\_t = x\_{t+1}$ | §3.2, §4 | `y[:, t]`, `targets` |
| $v$, $u$ | Token ids used as indices over the vocabulary | §3.3, §4 | — |
| $\mathrm{onehot}(v)$ | Vector of length $V$ with a 1 at position $v$ | §3.3, §4.1 | `F.one_hot(target, V)` (§4.5) |
| $\delta\_{v, y\_t}$ | Kronecker delta: 1 if $v = y\_t$, else 0 | §3.3, §4.4 | — |

**Model and tensor shapes**

| Symbol | Meaning | Where | Code |
|---|---|---|---|
| — | Batch size: sequences per micro-batch | §4.3, §7 | `batch_size`; `B` in shapes such as `(B, T, V)` |
| $T$ | Sequence length; in training, the context window length | §3.1, §4.3 | `context_len`; `T` in shapes |
| $b$, $t$, $s$ | Indices: batch row, position, and input position | §3.3, §4.3 | — |
| $d$ | Model width: the size of the embedding space and of each hidden state | §3.3 | `d_model`; `C` inside `CausalSelfAttention.forward` |
| — | Number of decoder blocks | §7.3, §7.7 | `n_layers` |
| — | Number of attention heads; each head has width $d$ / `n_heads` | §7.7 | `n_heads`; head width `C // self.n_heads` |
| $W\_E$ | Token-embedding matrix, $V \times d$; $(W\_E)\_v$ is row $v$ | §3.3 | `tok_emb.weight` |
| $\mathbf{e}$, $\mathbf{e}\_s$ | An embedding vector; the one fed in at position $s$: $\mathbf{e}\_s = (W\_E)\_{x\_s}$ | §3.3 | `tok_emb(idx)` |
| $h\_t$ | Final hidden state at position $t$, a vector of $d$ numbers | §3.3 | `self.ln_f(x)[:, t]` |
| $\mathbf{h}$ | All final hidden states $(h\_1, \dots, h\_T)$; $\mathbf{h}(W\_E)$ as a function of $W\_E$ | §3.3 | `self.ln_f(x)` |
| $W\_U$ | Unembedding (LM head), $V \times d$; $(W\_U)\_v$ is row $v$ | §3.3 | `lm_head.weight` |
| $z\_t$ | Logits at position $t$, one score per token; $z\_{t,v}$ is the score of token $v$ | §3.3, §4 | `logits[:, t]` |
| $\mathcal{J}(W, \mathbf{h})$ | Cross-entropy of the logits $W h\_t$, as a function of two separate arguments | §3.3 | — |

**Loss and perplexity**

| Symbol | Meaning | Where | Code |
|---|---|---|---|
| $\ell\_t$, $\ell\_{b,t}$ | Loss at one position: $-\log q\_\theta(y\_t \mid x\_{\le t})$ | §3.3, §4 | `nll` (§4.5) |
| $\mathcal{L}$, $\mathcal{L}(\theta)$ | Mean per-token loss in nats | §4.2 onward | `loss`, `val_loss` |
| $\mathcal{L}\_{\mathrm{batch}}$ | Masked mean loss over one batch | §4.3 | `lm_loss(logits, targets)` |
| $\mathcal{L}\_{\mathrm{bits}}$ | Mean loss in bits: $\mathcal{L} / \ln 2$ | §5.2 | `loss * to_bits` (§2.5) |
| $m\_{b,t}$ | Loss mask: 1 for positions that count, 0 for padding | §4.3 | `mask`; `ignore_index=-100` |
| $N\_{\mathrm{tokens}}$ | Number of predicted tokens in the text being scored | §4.2, §5 | `total_tokens`, `n_scored` |
| $n$ | Number of equally likely candidate tokens | §5.3 | — |
| $\mathrm{PPL}$ | Perplexity: $\exp(\mathcal{L})$ | §5 | `val_ppl`, `ppl` |
| $\mathrm{PPL}\_{\min}$ | Lowest achievable perplexity: $\exp(H\_{\mathrm{rate}})$ | §5.5 | `math.exp(H_rate)` (§8) |
| $\mathrm{PPL}\_{\mathrm{word}}$ | Word-level perplexity | §5.7 | — |
| $\mathrm{BPB}$ | Bits per byte, a tokenizer-independent loss | §5.7, §5.8 | — |
| $N\_{\mathrm{bytes}}$, $N\_{\mathrm{words}}$ | Counts of UTF-8 bytes and of words in the same text | §5.7 | — |

**Training and optimization**

| Symbol | Meaning | Where | Code |
|---|---|---|---|
| $k$ | Optimizer step index | §7.5 | `step` |
| $K$, $K\_w$ | Total steps and warmup steps | §7.5 | `total_steps`, `warmup_steps` |
| $g$, $g\_k$ | Gradient of the loss with respect to $\theta$, at step $k$ | §7.4, §7.5 | `p.grad` for each parameter `p`; its norm is `grad_norm` |
| $\eta$, $\eta\_k$ | Learning rate, at step $k$; $\eta\_{\max}$ and $\eta\_{\min}$ are the peak and final values | §7.4, §7.5 | `lr`, `max_lr`, `min_lr` |
| $m\_k$, $v\_k$ | Adam's moving averages of the gradient and of its square; $\hat{m}\_k$, $\hat{v}\_k$ after bias correction | §7.5 | AdamW state `exp_avg`, `exp_avg_sq` |
| $\beta\_1$, $\beta\_2$ | Adam's decay rates for $m\_k$ and $v\_k$ | §7.5 | `betas=(0.9, 0.95)` |
| $\epsilon$ | Adam's small constant for numerical stability | §7.5 | AdamW's `eps`, left at its default |
| $\lambda$ | Weight decay | §7.5 | `weight_decay` |
| $c$ | Gradient-clipping threshold on the global norm | §7.5 | `grad_clip` |
| $n\_{\mathrm{acc}}$ | Micro-batches accumulated per optimizer step | §7.6 | `grad_accum_steps` |

**Scaling laws**

| Symbol | Meaning | Where | Code |
|---|---|---|---|
| $N$ | Model size in parameters; non-embedding only in the Kaplan fit | §9.4, §10 | `N` |
| $D$ | Training tokens seen | §9.4, §10 | `D` |
| $C$ | Training compute in FLOPs: $C \approx 6 N D$ | §9.4, §10.2 | `C` (in `compute_optimal`) |
| $L(N, D)$ | Predicted final validation loss for size $N$ and $D$ tokens | §10 | `chinchilla_loss(N, D, ...)`; observed values `L` |
| $N\_c$, $D\_c$, $\alpha\_N$, $\alpha\_D$ | Constants of the Kaplan fit | §10.1 | — |
| $E$, $A$, $B$, $\alpha$, $\beta$ | Constants of the Chinchilla fit: irreducible loss, size and data coefficients, and their exponents | §5.8, §10.2, §10.6 | `E`, `A`, `B`, `alpha`, `beta` |
| $N\_{\mathrm{opt}}$, $D\_{\mathrm{opt}}$ | Compute-optimal size and token count for a budget $C$ | §10.2 | `N_opt`; `n_opt`, `d_opt` |
| $G$ | Constant in the compute-optimal split | §10.2 | `G` |

**Look-alikes.** A few symbols are easy to confuse, although their meanings do not overlap:

- $\mathcal{L}$ is a measured loss and $L(N, D)$ is a predicted one; both are mean per-token losses in nats.
- $N$ counts parameters, while $N\_{\mathrm{tokens}}$, $N\_{\mathrm{bytes}}$, and $N\_{\mathrm{words}}$ count pieces of text.
- Subscripted letters are separate symbols: Adam's $v\_k$ is not a token id $v$, Adam's $\beta\_1$ and $\beta\_2$ are not the Chinchilla exponent $\beta$, and the Kaplan exponents $\alpha\_N$ and $\alpha\_D$ are not the Chinchilla $\alpha$.
- The bold $\mathbf{e}$ is an embedding vector; a plain $e$ is Euler's number.
- In the code, shapes follow the PyTorch convention `(B, T, C)`, where `B` is the batch size and `C` is the width. These letters are code only: the math writes the width as $d$ and has no symbol for the batch size, so they do not collide with the Chinchilla $B$ or the compute $C$ of §10.

---

## 2. Information theory in five equations

### 2.1 Surprisal

The **surprisal** (or self-information) of an outcome $x$ with probability $p(x)$ is

$$
I(x) = -\log p(x)
$$

A certain event ($p = 1$) carries zero surprise; an event with probability $1/8$ carries $\log\_2 8 = 3$ bits of surprise. Surprisal is additive for independent events because logarithms turn products into sums, which is exactly why it is convenient for long sequences of tokens.

### 2.2 Entropy

The **entropy** of a distribution $p$ over a finite set is its expected surprisal:

$$
H(p) = -\sum_{x} p(x) \log p(x)
$$

Entropy measures how unpredictable samples from $p$ are. It is zero for a one-hot distribution and maximal, equal to $\log V$, for the uniform distribution over $V$ outcomes. Shannon's source coding theorem gives it an operational meaning: $H(p)$ in bits is the minimum average number of bits per symbol that any lossless code for samples of $p$ can achieve.

### 2.3 Cross-entropy

Now suppose the data comes from $p$ but we *encode* (or predict) it with a different distribution $q$, our model. The **cross-entropy** of $q$ relative to $p$ is the average surprisal that $q$ assigns to samples drawn from $p$:

$$
H(p, q) = -\sum_{x} p(x) \log q(x) = \mathbb{E}_{x \sim p}\left[-\log q(x)\right]
$$

Two properties matter for training:

- The expectation is over the *data* distribution $p$, so it can be estimated by averaging $-\log q(x)$ over samples from a dataset. We never need to know $p$ itself.
- It is minimized, over all choices of $q$, exactly when $q = p$ (shown next).

### 2.4 KL divergence and the cross-entropy decomposition

The **Kullback–Leibler divergence** measures how far $q$ is from $p$:

$$
D_{\mathrm{KL}}(p \parallel q) = \sum_{x} p(x) \log \frac{p(x)}{q(x)} \ge 0
$$

It is non-negative (Gibbs' inequality) and zero only when $q = p$. Expanding the logarithm of the ratio gives the single most useful identity in this document:

$$
H(p, q) = H(p) + D_{\mathrm{KL}}(p \parallel q)
$$

Read it as **cross-entropy = irreducible uncertainty of the data + the model's excess**. The first term does not depend on the model. So when we minimize cross-entropy with respect to the model parameters, we are minimizing the KL divergence from the data distribution to the model, and the best achievable cross-entropy is the entropy of the data. Section 5.5 turns this into a concrete floor on perplexity.

### 2.5 Nats, bits, and a worked example

The base of the logarithm only sets the unit:

- natural log gives **nats** (PyTorch's `F.cross_entropy`, `log_softmax`, and every training log you will see),
- base-2 log gives **bits**,
- converting: bits = nats divided by $\ln 2 \approx 0.693$.

A four-outcome example, with $p = (1/2, 1/4, 1/8, 1/8)$ as the "true" distribution and a uniform model $q$:

```python
import math
import torch

p = torch.tensor([0.5, 0.25, 0.125, 0.125])   # "true" distribution
q = torch.full((4,), 0.25)                     # model: uniform

H_p  = -(p * p.log()).sum()                    # entropy
H_pq = -(p * q.log()).sum()                    # cross-entropy
KL   = (p * (p / q).log()).sum()               # KL divergence

to_bits = 1 / math.log(2)
print(f"H(p)      = {H_p:.4f} nats = {H_p * to_bits:.4f} bits")
print(f"H(p, q)   = {H_pq:.4f} nats = {H_pq * to_bits:.4f} bits")
print(f"KL(p||q)  = {KL:.4f} nats = {KL * to_bits:.4f} bits")
print(f"H(p) + KL = {H_p + KL:.4f} nats")
print(f"exp(H(p)) = {H_p.exp():.3f}   exp(H(p, q)) = {H_pq.exp():.3f}")
```

```text
H(p)      = 1.2130 nats = 1.7500 bits
H(p, q)   = 1.3863 nats = 2.0000 bits
KL(p||q)  = 0.1733 nats = 0.2500 bits
H(p) + KL = 1.3863 nats
exp(H(p)) = 3.364   exp(H(p, q)) = 4.000
```

The uniform model pays 0.25 bits per symbol more than necessary. The last line already previews perplexity: the uniform model is "as confused as a fair 4-sided die" (perplexity 4), while the best possible model is only as confused as a 3.36-sided die.

---

## 3. Language modeling as next-token prediction

### 3.1 The chain-rule factorization

A tokenizer turns text into a sequence of integer ids $x\_1, \dots, x\_T$ from a vocabulary of size $V$. Any joint distribution over sequences can be factorized exactly, with no approximation, by the chain rule of probability:

$$
p_\theta(x_1, \dots, x_T) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{\lt t})
$$

where $x\_{\lt t}$ denotes the prefix $x\_1, \dots, x\_{t-1}$. An autoregressive language model is a parametric model of each conditional. Taking the negative logarithm turns the product into a sum of per-token surprisals:

$$
-\log p_\theta(x_1, \dots, x_T) = \sum_{t=1}^{T} -\log p_\theta(x_t \mid x_{\lt t})
$$

Each term is the surprisal of the token that actually came next, under the model's prediction from the prefix. This sum is the quantity every section below is about.

### 3.2 Teacher forcing and the shift by one

During training the model is never asked to generate. It is shown the true prefix at every position (**teacher forcing**) and asked for a distribution over the next token. A causal attention mask guarantees that the prediction at position $t$ can only see tokens up to $t$, so a single forward pass produces $T$ predictions in parallel.

In code that means the targets are the inputs shifted left by one:

| Position | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Input `x[t]` | The | cat | sat | on | the |
| Target `y[t] = x[t+1]` | cat | sat | on | the | mat |

You sample a window of `context_len + 1` tokens, use the first `context_len` as `x` and the last `context_len` as `y`. Forgetting the shift (or shifting the wrong way) is the classic bug that produces a loss near zero within a few hundred steps: the model learns to copy its input.

### 3.3 From hidden states to a distribution over the vocabulary

At each position the stack of transformer blocks produces a hidden state $h\_t \in \mathbb{R}^{d}$ that summarizes the prefix. The **LM head** is a linear map to one score per vocabulary entry, the **logits**:

$$
z_t = W_U h_t \in \mathbb{R}^{V}
$$

The matrix $W\_U \in \mathbb{R}^{V \times d}$ is often called the **unembedding**; how it relates to the token-embedding matrix is discussed at the end of this section. The softmax turns logits into a probability distribution:

$$
q_\theta(v \mid x_{\le t}) = \mathrm{softmax}(z_t)_v = \frac{\exp(z_{t,v})}{\sum_{u=1}^{V} \exp(z_{t,u})}
$$

```mermaid
flowchart LR
    X["Prefix tokens<br/>up to position t"] --> TR["Transformer blocks<br/>causal attention + MLP"]
    TR --> HS["Hidden state h_t<br/>d numbers"]
    HS --> HEAD["LM head W_U<br/>d to V"]
    HEAD --> Z["Logits z_t<br/>V unnormalized scores"]
    Z --> SM["Softmax<br/>V probabilities summing to 1"]
    SM --> NLL["Minus log probability<br/>of the true next token"]
```

**The unembedding versus the token-embedding matrix.** The model touches the vocabulary twice: once at the input, to turn token ids into vectors, and once at the output, to turn the final hidden state into a score for every token. Each end has a $V \times d$ matrix. Write $W\_E$ for the token-embedding matrix at the input and $W\_U$ for the unembedding at the output. Some texts call the embedding matrix $E$; this document reserves $E$ for the irreducible loss of §10.

| | Token embedding $W\_E$ | Unembedding $W\_U$ (the LM head) |
|---|---|---|
| Where it sits | Input, before the first block | Output, after the final norm |
| Operation | Row lookup: token id to a vector | Matrix-vector product: hidden state to scores |
| Shape | $V \times d$ | $V \times d$ |
| Question it answers | What does token $v$ mean, as a vector? | How well does each token fit as the next one? |

Here $v$ is a **token id**: an integer index into the vocabulary, from 1 to $V$ in the math (0 to $V-1$ in code). $\mathrm{onehot}(v)$ is a vector of length $V$ with a 1 at position $v$ and zeros everywhere else. The input lookup multiplies it by $W\_E^{\top}$, which simply selects row $v$, written $(W\_E)\_v$:

$$
\mathbf{e} = W_E^{\top} \mathrm{onehot}(v) = (W_E)_v
$$

In code no multiplication happens; `nn.Embedding` just indexes `tok_emb.weight[v]`. At the input, $v$ is one specific token, the one actually at that position ($x\_t$ in §3.2's notation). For example, " cat" has id 3797 in the GPT-2 tokenizer, so reading it fetches row 3797 of $W\_E$.

At the output, the logit for token $v$ is the dot product of the hidden state with row $v$ of $W\_U$:

$$
z_{t,v} = (W_U)_v^{\top} h_t
$$

Here $v$ plays a different role: it is a **candidate** next token and runs over the whole vocabulary. The model computes one score for every $v$, and the loss then looks only at the score of the true next token $x\_{t+1}$. So the same symbol names a token id at both ends: at the input it is the token you have, at the output it is each token you might predict.

Each row of $W\_U$ is therefore an output vector for one token, and a token scores high when the final hidden state points in the same direction as that row.

**Untied** means $W\_E$ and $W\_U$ are two independent parameter matrices. **Tied** means they are the same tensor, so each token has one vector that is used both to read it in and to score it as the next token:

$$
W_U = W_E \quad \Rightarrow \quad z_{t,v} = (W_E)_v^{\top} h_t
$$

With tying, the logit is the similarity between the hidden state and the token's own input embedding. In PyTorch it is one assignment, because `nn.Embedding(V, d).weight` and `nn.Linear(d, V).weight` both have shape `(V, d)`; the `TinyGPT` class in §7.7 does exactly this:

```python
self.lm_head.weight = self.tok_emb.weight  # one tensor, used at both ends
```

```mermaid
flowchart LR
    ID["Token id v"] --> LOOK["Lookup: row v of W_E"]
    LOOK --> BLK["Transformer blocks"]
    BLK --> H["Final hidden state h_t"]
    H --> DOT["Dot product with every row of W_E<br/>gives V logits"]
    LOOK -.-|"same tensor W_E when tied"| DOT
```

**How a tied matrix gets its gradient.** With tying, the loss depends on $W\_E$ along two paths. On the input path, $W\_E$ supplies the embeddings that flow through the blocks and become the hidden states $\mathbf{h}(W\_E) = (h\_1, \dots, h\_T)$. On the output path, $W\_E$ multiplies those hidden states directly to produce the logits. Write $\mathcal{J}(W, \mathbf{h})$ for the cross-entropy of the logits $W h\_t$, viewed as a function of two separate arguments. The training loss is that function with $W\_E$ plugged into both slots:

$$
\mathcal{L}(W_E) = \mathcal{J}(W_E, \mathbf{h}(W_E))
$$

Because $W\_E$ appears twice, the total derivative is the ordinary multivariable chain rule, with one term per path:

$$
\frac{d\mathcal{L}}{dW_E} = \underbrace{\frac{\partial \mathcal{J}}{\partial W}}_{\text{output path}} + \underbrace{\frac{\partial \mathcal{J}}{\partial \mathbf{h}} \frac{\partial \mathbf{h}}{\partial W_E}}_{\text{input path}}
$$

Both partial derivatives of $\mathcal{J}$ are evaluated at $W = W\_E$ and $\mathbf{h} = \mathbf{h}(W\_E)$. This is the same rule as for any function in which a variable appears twice: if $f(x) = \varphi(x, x)$, then $f'(x)$ is the partial derivative of $\varphi$ in its first slot plus the partial derivative in its second slot. For example, $f(x) = x \sin x$ gives $\sin x + x \cos x$; the product rule is a special case.

Row by row, the two terms look quite different. On the output path, position $t$ contributes to row $v$ using the logit gradient from §4.4:

$$
\frac{\partial \ell_t}{\partial (W_U)_v} = \left( q_\theta(v \mid x_{\le t}) - \delta_{v, y_t} \right) h_t
$$

This is nonzero for every row at every position: each wrong token is pushed down in proportion to its probability and the correct one is pulled up. On the input path, write $\mathbf{e}\_s = (W\_E)\_{x\_s}$ for the embedding vector fed in at position $s$. Row $v$ collects the gradient backpropagated to $\mathbf{e}\_s$ only from the positions where token $v$ actually appears, and gets nothing otherwise:

$$
\sum_{s : x_s = v} \frac{\partial \mathcal{L}}{\partial \mathbf{e}_s}
$$

The full gradient for row $v$ is the output-path term summed over positions plus this input-path term. PyTorch needs no special code for this. After the tying assignment both modules hold the same `Parameter`, each use deposits its contribution into that tensor's `.grad` during `backward()`, and gradients accumulate by addition.

Why small models usually tie:

- **Parameter savings.** Tying removes $V \times d$ parameters. For the 8K-vocabulary configuration in §7.7 that is about 4.2M of 29.7M. With GPT-2's 50,257-token vocabulary at width 384 it is 19.3M: an otherwise identical untied model would have about 49.2M parameters instead of 29.9M.
- **Better vectors for rare tokens.** At the input, a token's row is updated only when the token appears. At the output, every row receives a gradient on every step, because each wrong candidate is pushed down in proportion to its probability (§4.4). Tying lets rare tokens benefit from that constant output-side signal.
- **Mild regularization.** Forcing one vector to serve both roles constrains the model, which tends to help at small scale.

Why large models often untie: the two roles are related but not identical. The input vector has to say what a token means; the output vector has to say when the token is likely to come next. With billions of parameters, the saving no longer matters and the extra flexibility does, so many large models keep the matrices separate (Llama 2 7B, for example), while GPT-2 and the small Llama 3.2 models (1B and 3B) keep them tied. Both names, $W\_E$ and $W\_U$, come from the interpretability literature.

---

## 4. Cross-entropy as the transformer loss

### 4.1 Per-token loss with one-hot targets

At position $t$ the "true distribution" for the next token is a one-hot vector on the token that actually occurred, $y\_t = x\_{t+1}$. Plugging a one-hot $p$ into the cross-entropy of §2.3 collapses the sum to a single term:

$$
\ell_t = H(\mathrm{onehot}(y_t), q_t) = -\log q_\theta(y_t \mid x_{\le t})
$$

Written in terms of the logits, the per-token loss is the log-sum-exp of all logits minus the target logit:

$$
\ell_t = -z_{t, y_t} + \log \sum_{u=1}^{V} \exp(z_{t,u})
$$

This form is how the loss is actually computed. Implementations subtract the maximum logit before exponentiating (the log-sum-exp trick) so that nothing overflows, which is one reason you should always pass raw logits to `F.cross_entropy` instead of computing `softmax` and then `log` yourself.

### 4.2 Maximum likelihood is cross-entropy minimization

The training loss is the mean per-token loss over the $N\_{\mathrm{tokens}}$ predicted tokens in the training data:

$$
\mathcal{L}(\theta) = -\frac{1}{N_{\mathrm{tokens}}} \sum_{t=1}^{N_{\mathrm{tokens}}} \log q_\theta(x_t \mid x_{\lt t})
$$

This single expression has three equivalent readings:

- **Maximum likelihood.** Minimizing it maximizes the log-likelihood of the training corpus under the model.
- **Empirical cross-entropy.** It is a Monte Carlo estimate of the cross-entropy between the data distribution and the model, averaged over contexts, so by §2.4 minimizing it minimizes the KL divergence from data to model.
- **Compression.** Divided by $\ln 2$, it is the number of bits per token an arithmetic coder driven by the model would need to compress the corpus.

### 4.3 Batching, padding, and ignore_index

A batch is a tensor of shape `(B, T)`. Some positions should not count: padding at the end of short documents, or (in fine-tuning) the prompt tokens whose prediction you do not want to train. PyTorch handles this with a target value of `-100` (the default `ignore_index`): those positions contribute nothing to the sum and are excluded from the count. With a 0/1 mask $m\_{b,t}$ the batch loss is

$$
\mathcal{L}_{\mathrm{batch}} = \frac{\sum_{b,t} m_{b,t} \ell_{b,t}}{\sum_{b,t} m_{b,t}}
$$

The denominator is the number of *real* tokens, not `B * T`. For pretraining on packed sequences (documents concatenated with an end-of-text separator and cut into fixed windows) every position is real and the mask is all ones.

### 4.4 The gradient of the loss with respect to the logits

Differentiating the log-sum-exp form of §4.1 with respect to one logit gives a remarkably simple result:

$$
\frac{\partial \ell_t}{\partial z_{t,v}} = \frac{\exp(z_{t,v})}{\sum_{u} \exp(z_{t,u})} - \delta_{v, y_t} = q_\theta(v \mid x_{\le t}) - \delta_{v, y_t}
$$

where $\delta$ is the Kronecker delta. As a vector, the gradient is **predicted distribution minus one-hot target**. Three consequences:

- The target logit's gradient is $q\_{y} - 1 \le 0$, so gradient descent pushes it *up*, in proportion to how much probability is still missing.
- Every other logit's gradient is its own probability $q\_v \ge 0$, so it is pushed *down*, the most confident wrong answers the hardest.
- The components sum to zero: the loss only moves probability mass around; it cannot create it.

When the model is already confident and right ($q\_y \to 1$) the gradient vanishes. When it is confident and wrong, the gradient is close to its maximum magnitude, which is why a single extremely surprising token can dominate a batch's gradient. [The PyTorch Autograd Engine](PyTorch_Autograd_Engine_Deep_Dive.md#7-worked-example--softmax-and-cross-entropy) derives the same result through the softmax Jacobian.

### 4.5 Cross-entropy in PyTorch

`F.cross_entropy` expects logits of shape `(B*T, V)` and integer targets of shape `(B*T,)`, so the `(B, T, V)` output of a language model is flattened first. The excerpt below checks the built-in against the definition from §4.1 and §4.3, including a padded row:

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, T, V = 2, 6, 10
tokens = torch.randint(0, V, (B, T + 1))       # one extra token so we can shift
x, y = tokens[:, :-1], tokens[:, 1:].clone()   # inputs and next-token targets
y[1, -2:] = -100                               # pretend the last 2 positions of row 1 are padding

logits = torch.randn(B, T, V)                  # stand-in for model(x)

# 1) The built-in: flatten (B, T, V) -> (B*T, V) and (B, T) -> (B*T,)
loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-100)

# 2) By hand: log-softmax, pick the target log-probability, mask, average
log_q = F.log_softmax(logits, dim=-1)                              # (B, T, V)
mask = y != -100
nll = -log_q.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # (B, T)
loss_manual = (nll * mask).sum() / mask.sum()

print(f"F.cross_entropy = {loss:.6f}")
print(f"manual          = {loss_manual:.6f}")
print(f"scored tokens   = {mask.sum().item()} of {mask.numel()}")
print(f"perplexity      = {loss.exp():.3f}")
```

```text
F.cross_entropy = 2.781522
manual          = 2.781522
scored tokens   = 10 of 12
perplexity      = 16.144
```

And the gradient identity of §4.4, checked with autograd:

```python
z = torch.randn(V, requires_grad=True)
target = torch.tensor(3)
loss = F.cross_entropy(z.unsqueeze(0), target.unsqueeze(0))
loss.backward()

expected = F.softmax(z.detach(), dim=-1) - F.one_hot(target, V).float()
print(torch.allclose(z.grad, expected, atol=1e-6))
print(f"sum of logit gradients = {z.grad.sum():.1e}")
```

```text
True
sum of logit gradients = -6.0e-08
```

Two arguments of `F.cross_entropy` change what the number means:

- `reduction="sum"` returns the total NLL instead of the mean. Use it in evaluation so you can divide by the total token count yourself (§6.1).
- `label_smoothing=0.1` mixes the one-hot target with a uniform distribution. The resulting loss is no longer the NLL of the data, so its exponential is **not** perplexity. If you train with smoothing, compute validation perplexity with a separate, unsmoothed call. The same applies to auxiliary terms such as the z-loss (a small penalty on the squared log-normalizer): exclude them from the number you exponentiate.

---

## 5. Perplexity

### 5.1 Definition

The **perplexity** of a model on a token sequence of length $N\_{\mathrm{tokens}}$ is the exponential of the mean per-token negative log-likelihood, that is, the exponential of the cross-entropy loss in nats:

$$
\mathrm{PPL} = \exp\left(-\frac{1}{N_{\mathrm{tokens}}} \sum_{t=1}^{N_{\mathrm{tokens}}} \log q_\theta(x_t \mid x_{\lt t})\right) = \exp(\mathcal{L})
$$

That is the whole definition. Everything that makes perplexity tricky is about *which* tokens go into the average and *how* the average is formed, not about the formula.

Because the exponential is monotonic, minimizing the loss and minimizing perplexity are the same optimization problem. We train on the loss rather than on perplexity because the loss is an average over tokens: a mini-batch mean is an unbiased estimate of it, and its gradient is a plain sum of per-token gradients. The exponential of a mini-batch mean is a biased estimate of perplexity (§6.1), and its gradient is the loss gradient scaled by the current perplexity, which would make the effective learning rate swing by orders of magnitude during training.

### 5.2 Three equivalent forms

Rewriting the exponential of a mean of logarithms gives the **geometric mean of the inverse probabilities** of the observed tokens:

$$
\mathrm{PPL} = \left(\prod_{t=1}^{N_{\mathrm{tokens}}} \frac{1}{q_\theta(x_t \mid x_{\lt t})}\right)^{1/N_{\mathrm{tokens}}}
$$

In bits, with $\mathcal{L}\_{\mathrm{bits}} = \mathcal{L} / \ln 2$:

$$
\mathrm{PPL} = 2^{\mathcal{L}_{\mathrm{bits}}}
$$

All three forms (exponential of the nat loss, geometric mean of inverse probabilities, two to the power of the bit loss) are the same number. The geometric-mean form explains why perplexity is so sensitive to rare disasters: a single token assigned probability $10^{-6}$ multiplies the product by a million before the $N\_{\mathrm{tokens}}$-th root is taken.

### 5.3 The branching-factor interpretation

If a model spreads its probability uniformly over $n$ candidates and the true token is always among them, then every observed token has probability $1/n$:

$$
q_\theta(x_t \mid x_{\lt t}) = \frac{1}{n} \quad \Rightarrow \quad \mathcal{L} = \ln n \quad \Rightarrow \quad \mathrm{PPL} = n
$$

So perplexity is the **effective number of equally likely choices** the model is hesitating between at each step, its *effective branching factor*. A validation perplexity of 20 means the model is, on average, as uncertain as if it had to pick uniformly among 20 tokens. This is the reason perplexity is reported instead of the loss: "20 choices" is easier to reason about than "3.0 nats".

### 5.4 Bounds and the loss at initialization

Perplexity is bounded below by 1 (the model assigns probability 1 to every observed token) and is unbounded above (assigning probability near zero to an observed token sends it to infinity). The uniform model over the vocabulary gives the reference point

$$
q_\theta(v \mid x_{\le t}) = \frac{1}{V} \quad \Rightarrow \quad \mathcal{L} = \ln V \quad \Rightarrow \quad \mathrm{PPL} = V
$$

This gives you the most useful sanity check in language-model training. With the standard GPT initialization (weights drawn with standard deviation 0.02) the logits at step 0 are all close to zero, the softmax is close to uniform, and **the initial loss should be close to** $\ln V$:

| Vocabulary size | Initial loss | Initial perplexity |
|---|---|---|
| 64 (toy model in §8) | 4.159 nats | 64 |
| 8,192 | 9.011 nats | 8,192 |
| 32,000 (Llama 2 tokenizer) | 10.373 nats | 32,000 |
| 50,257 (GPT-2 tokenizer) | 10.825 nats | 50,257 |

If your step-0 loss is far above $\ln V$, the initial logits are too large and the model starts out confidently wrong (a missing final LayerNorm, an initialization with standard deviation 1, or an un-scaled LM head). If it is far *below*, information about the targets is leaking into the inputs (§3.2 and §9.3). The toy model in §8 starts at 4.146 against $\ln 64 = 4.159$, as expected.

### 5.5 The irreducible floor

Apply the decomposition of §2.4 to every position. If the text were generated by a true process with conditional distributions $p(\cdot \mid x\_{\lt t})$, the expected loss of any model splits into the **entropy rate** of the source plus an average KL term:

$$
\mathbb{E}\left[\mathcal{L}\right] = H_{\mathrm{rate}} + \mathbb{E}_{x_{\lt t}}\left[D_{\mathrm{KL}}\left(p(\cdot \mid x_{\lt t}) \parallel q_\theta(\cdot \mid x_{\lt t})\right)\right]
$$

Since KL divergence is non-negative, the best achievable perplexity is

$$
\mathrm{PPL}_{\min} = \exp(H_{\mathrm{rate}})
$$

Natural language has a positive entropy rate (the same prefix can be continued in many valid ways), so perplexity never reaches 1 on real text, and the curve flattens as the model approaches the floor. On real data you do not know the floor; in §8 we construct a corpus whose floor is known exactly (7.01) and watch a tiny model approach it (7.10). Section 5.8 explains what the floor says about the corpus itself.

### 5.6 Reading loss differences as perplexity ratios

Because perplexity is an exponential, an additive change in loss is a *multiplicative* change in perplexity:

$$
\frac{\mathrm{PPL}_{\mathrm{new}}}{\mathrm{PPL}_{\mathrm{old}}} = \exp\left(\mathcal{L}_{\mathrm{new}} - \mathcal{L}_{\mathrm{old}}\right)
$$

A drop of 0.1 nats always means perplexity falls by a factor of $e^{-0.1} \approx 0.905$, about 9.5 percent, whether it happens at loss 6 or at loss 2. A conversion table for reading logs:

| Loss in nats | Perplexity |
|---|---|
| 1.0 | 2.72 |
| 2.0 | 7.39 |
| 3.0 | 20.09 |
| 4.0 | 54.60 |
| 5.0 | 148.41 |
| 6.0 | 403.43 |

Late in training, improvements of a few hundredths of a nat are real and matter: 0.05 nats is a 4.9 percent reduction in perplexity.

### 5.7 Tokenizer dependence, bits per byte, and word-level perplexity

Perplexity is **per token**, and a token means different things under different tokenizers. A tokenizer with a larger vocabulary packs more text into each token, so each prediction is harder (higher per-token perplexity) but there are fewer predictions. Two models with different tokenizers can have identical quality and very different perplexities. **Never compare per-token perplexities across tokenizers**, and that includes comparing your 8K-vocabulary model with published GPT-2 numbers.

The fix is to normalize the *total* negative log-likelihood of a text by a tokenizer-independent unit. The total NLL of the text is the same no matter what unit you divide by; only the denominator changes. **Bits per byte** divides by the number of UTF-8 bytes:

$$
\mathrm{BPB} = \frac{N_{\mathrm{tokens}}}{N_{\mathrm{bytes}}} \cdot \frac{\mathcal{L}}{\ln 2}
$$

**Word-level perplexity** divides by the number of words (the convention in older n-gram literature):

$$
\mathrm{PPL}_{\mathrm{word}} = \exp\left(\frac{N_{\mathrm{tokens}}}{N_{\mathrm{words}}} \mathcal{L}\right)
$$

Bits per byte is the standard for comparing models trained with different tokenizers. Within one project, with one fixed tokenizer and one fixed validation set, per-token perplexity is perfectly fine and is what you should log.

### 5.8 What the floor says about the corpus

The floor of §5.5 belongs to the data, not to any model. Once the source of the text and the tokenizer are fixed, it is fixed too, and it differs from one corpus to the next. The single number $H\_{\mathrm{rate}}$ summarizes how predictable an entire corpus is. This subsection explains what that number means, what moves it, and how to compare it across corpora.

**From one distribution to a whole corpus.** The entropy $H(p)$ of §2.2 belongs to a single distribution. A text source has a different next-token distribution $p(\cdot \mid x\_{\lt t})$ at every position, each with its own entropy. After "Once upon a" the next token is almost certainly "time", so that entropy is close to zero. At the start of a new sentence it is large. The entropy rate is the average of these entropies over the contexts the source produces:

$$
H_{\mathrm{rate}} = \mathbb{E}_{x_{\lt t}}\left[H\left(p(\cdot \mid x_{\lt t})\right)\right]
$$

For a stationary source the average is taken far enough into the text that the beginning no longer matters. It then equals the entropy of the joint distribution of a long text divided by its length (Cover and Thomas, chapter 4). The Markov chain of §8 is the simplest case. Its context shrinks to the current token, so the average runs over the rows of the transition matrix, weighted by how often each token occurs.

**Three readings of the same number.**

- **Genuine choice.** $H\_{\mathrm{rate}}$ is how much choice remains about the next token for someone who knows exactly how the text was produced and has read everything before it. That reader knows the true conditional distributions but not the author's intentions, so what remains is the author's freedom to continue in more than one valid way. Its exponential, $\mathrm{PPL}\_{\min}$, counts that choice as a number of equally likely options (§5.3).
- **Average surprise.** It is the expected surprisal (§2.1) of the next token under the true process: how surprising the corpus is, on average, to an ideal reader.
- **Incompressible content.** By the source coding theorem (§2.2), $H\_{\mathrm{rate}}$ in bits is the fewest bits per token that any lossless compressor can achieve on text from this source. The link to language modeling is direct. A model with loss $\mathcal{L}$, combined with arithmetic coding, compresses text to about $\mathcal{L} / \ln 2$ bits per token (Delétang et al., 2024). Lowering the loss is learning to compress the corpus, and the floor is the part no compressor can remove.

**What raises and lowers it.**

- **Narrow sources are predictable.** TinyStories was generated by GPT-3.5 and GPT-4 using only words a young child would understand (Eldan and Li, 2023), with a small set of plot shapes and stock phrases. Most next tokens are nearly forced.
- **Diverse sources are not.** Web text mixes topics, registers, names, numbers, URLs, code, and several languages. Names, numbers, and identifiers are expensive: no amount of context makes a phone number predictable.
- **Repetition lowers it.** Boilerplate, templates, and near-duplicates are cheap to predict once seen. Spam is often templated, so low-quality text does not necessarily raise the floor. Unpredictable text does.
- **Mixing sources averages it.** The floor of a mixture of corpora is close to the token-weighted average of their floors. The extra cost of working out which source a document came from is paid once per document and spread over all its tokens. Changing the mixture weights therefore moves the floor of both the training and the validation data.

**It depends on the tokenizer and the context length.** The rate is measured per token, so it changes with the tokenizer just as perplexity does (§5.7). To compare corpora, replace $\mathcal{L}$ with $H\_{\mathrm{rate}}$ in the bits-per-byte formula of §5.7, using each corpus's own bytes per token.

The rate also assumes the reader sees the whole past. A model with a context of $T$ tokens can at best match the true distribution given only the last $T$ tokens. Write $H\_T$ for the average entropy of that distribution. On average, conditioning on more text never increases entropy, so

$$
H_{\mathrm{rate}} \le H_T
$$

and $H\_T$ falls toward $H\_{\mathrm{rate}}$ as $T$ grows. For a model with a short context the relevant floor is $H\_T$. Text with long-range structure, such as a story that names its characters in the first paragraph, pays the most for a short context.

**It can only be bounded from above.** Nobody knows the true $p$, so the floor of a real corpus is never measured directly. There are three kinds of estimate:

- **Any trained model.** By §5.5, every model's expected loss on held-out text from the source is at least $H\_{\mathrm{rate}}$. Every validation loss is therefore an upper bound, and better models give tighter bounds. The bound needs held-out text: a model that memorizes its training set can push its *training* loss below the floor.
- **Scaling-law extrapolation.** The constant $E$ of the Chinchilla fit (§10.2) estimates the floor of MassiveText under its tokenizer by extrapolating to unlimited model size and data. It inherits the uncertainty of the fit: the Hoffmann and Epoch AI fits put it at 1.69 and 1.82 nats per token.
- **Human prediction.** Shannon (1951) had people guess English text one letter at a time. Given about 100 letters of context, he estimated the entropy of printed English at between 0.6 and 1.3 bits per letter.

**Worked comparison: TinyStories and OpenWebText.** Published models give upper bounds for both corpora. Converting to bits per byte removes the tokenizer difference. The bytes per token below were measured on 100 documents of each corpus with each model's tokenizer.

| Corpus | Model | Parameters | Loss, nats per token | Tokenizer | Bytes per token | Bits per byte |
|---|---|---|---|---|---|---|
| OpenWebText | GPT-2 XL, evaluated as released | 1.5B | 2.54 | GPT-2, 50,257 tokens | 4.46 | 0.82 |
| OpenWebText | nanoGPT reproduction of GPT-2 small | 124M | 2.85 | GPT-2, 50,257 tokens | 4.46 | 0.92 |
| TinyStories | llama2.c `stories110M` | 110M | 0.760 | Llama 2, 32,000 tokens | 3.73 | 0.29 |
| TinyStories | llama2.c `stories15M` | 15M | 1.072 | Llama 2, 32,000 tokens | 3.73 | 0.41 |

The OpenWebText losses are from the nanoGPT README and the TinyStories losses from the llama2.c README. Three readings:

- GPT-2 XL bounds the OpenWebText floor at 2.54 nats per token, a perplexity of at most 12.7. GPT-2 was trained on OpenAI's WebText, not on OpenWebText, so this bound is loose.
- The TinyStories floor is at most 0.29 bits per byte. Counted in GPT-2 tokens, that is at most about 2.3 equally likely choices per token, against at most 12.7 for OpenWebText.
- Two upper bounds alone cannot order the true floors. Models of the same size are the fairer comparison: at 110M to 124M parameters, TinyStories costs about a third as many bits per byte as OpenWebText (0.29 against 0.92). Even the 15M TinyStories model encodes its corpus more cheaply per byte than GPT-2 XL encodes OpenWebText.

**Why this matters when training.**

- **Data choices move the floor; model choices do not.** Deduplication, filtering, mixture weights, and the tokenizer change $H\_{\mathrm{rate}}$. Model size, training tokens, and the optimizer change only the KL term above it (§5.5). The context length decides which floor, $H\_T$, applies.
- **A loss on one corpus says nothing about a model trained on another.** A lower loss on corpus A than on corpus B, even in bits per byte, may only mean that A is more predictable.
- **A narrow corpus leaves less to learn.** This is why the TinyStories models of §10.5 write fluent English with only a few million parameters.

---

## 6. Computing perplexity correctly

### 6.1 Token-weighted averaging

Corpus perplexity is the exponential of the **total NLL divided by the total number of scored tokens**. Two common shortcuts are wrong:

- **Averaging per-batch perplexities.** The exponential is convex, so by Jensen's inequality the mean of the exponentials is at least the exponential of the mean, and it overstates perplexity, badly when batch losses vary.
- **Averaging per-batch mean losses when batches have different numbers of real tokens.** A batch with 10 real tokens would count as much as one with 10,000.

```python
batch_losses = torch.tensor([2.0, 2.2, 3.5])     # mean NLL of three equal-sized batches
print(f"mean of per-batch PPLs  = {batch_losses.exp().mean():.2f}")   # wrong
print(f"exp of mean batch loss  = {batch_losses.mean().exp():.2f}")   # right (equal token counts)
```

```text
mean of per-batch PPLs  = 16.51
exp of mean batch loss  = 13.02
```

The robust pattern is to call `F.cross_entropy(..., reduction="sum")`, accumulate the sum and the count of non-ignored targets across the whole evaluation set, and divide once at the end. The `evaluate_ppl` function in §7.7 does exactly that.

The same logic says the per-step training loss in your log is a noisy single-batch estimate. Smooth it (for example with an exponential moving average) before reading anything into a difference of a few hundredths, and rely on the validation number for decisions.

### 6.2 Evaluation mode and no_grad

Evaluate with `model.eval()` and under `torch.no_grad()`:

- `model.eval()` turns off dropout. Dropout during evaluation adds noise to the predictions and inflates perplexity.
- `torch.no_grad()` stops autograd from storing activations, which roughly halves memory and lets you use a larger evaluation batch. It does not change the number.

Switch back with `model.train()` afterwards; forgetting this silently disables dropout for the rest of training.

Always evaluate on the **same fixed validation tokens** at every evaluation step. Random validation windows add sampling noise to the curve and make small improvements invisible.

### 6.3 Sliding-window evaluation for long texts

A model with context length `context_len` cannot condition on more than that many tokens. The naive evaluation cuts the validation text into non-overlapping windows. The first token of every window is then predicted with no context at all, the second with one token of context, and so on, so the average prediction sees only about half a window of context. That penalizes the model artificially.

A **sliding window** moves the window by `stride` tokens and only scores the tokens that are new in each window; the overlap serves purely as context:

```text
token stream:  0 ............................................................ N
window 1:      [=========== context_len, all targets scored ===========]
window 2:                 [------- context only -------|== stride scored ==]
window 3:                              [------- context only -------|== stride scored ==]
```

Every token is scored exactly once, but each one (except those in the first window) now has at least `context_len - stride` tokens of context. Smaller strides give lower, more faithful perplexity at proportionally higher cost; `stride = context_len` recovers the non-overlapping evaluation.

```python
@torch.no_grad()
def sliding_window_ppl(model, tokens, context_len, stride, device):
    """Score every token once, giving each scored token up to context_len - stride tokens of context."""
    model.eval()
    tokens = torch.from_numpy(tokens.astype(np.int64))
    n = len(tokens) - 1                     # number of next-token predictions
    nll_sum, n_scored, prev_end = 0.0, 0, 0
    for begin in range(0, n, stride):
        end = min(begin + context_len, n)
        x = tokens[begin:end].unsqueeze(0).to(device)
        y = tokens[begin + 1 : end + 1].unsqueeze(0).clone().to(device)
        n_new = end - prev_end              # targets not scored by an earlier window
        y[:, : y.size(1) - n_new] = -100    # mask the overlap; it only provides context
        logits = model(x).float()
        nll_sum += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum"
        ).item()
        n_scored += n_new
        prev_end = end
        if end == n:
            break
    assert n_scored == n
    return math.exp(nll_sum / n_scored)
```

Report the stride together with the number. For the toy corpus in §8 the stride barely matters (7.098 at stride 64 against 7.092 at stride 8) because that corpus only has one token of real dependency. On natural text with long-range structure the gap is much larger.

### 6.4 What perplexity does not measure

Perplexity is the right objective and a good progress metric, but it has limits:

- It measures how well the model predicts **this** distribution of text. Lower perplexity on web text says little about instruction following, factuality, or reasoning.
- It is dominated by the many easy tokens. Two models with the same perplexity can differ a lot on the rare, content-bearing tokens that decide whether an answer is correct.
- It is evaluated with the model's raw distribution (temperature 1). Sampling temperature, top-k, and top-p change the text you generate but not the perplexity you measured. Rescaling the logits by a temperature *before* scoring does change perplexity, and is a way of checking calibration.
- Validation perplexity is only meaningful if the validation set is disjoint from the training set. Duplicated documents across the split make perplexity look better than it is.

---

## 7. The training loop — how perplexity gets minimized

### 7.1 The loop at a glance

Training is a repetition of one idea: estimate the gradient of the mean next-token cross-entropy on a batch, take a small step against it, and periodically measure validation perplexity on held-out tokens.

```mermaid
flowchart TD
    START(["Start"]) --> INIT["Initialize model, weights with std 0.02<br/>expect step-0 loss near ln V"]
    INIT --> OPT["Build AdamW<br/>decay and no-decay parameter groups"]
    OPT --> STEP{"step less than total_steps?"}
    STEP -->|"yes"| LR["Set learning rate<br/>linear warmup then cosine decay"]
    LR --> ZG["Zero gradients"]
    ZG --> MB["Sample a micro-batch<br/>x and y shifted by one"]
    MB --> FWD["Forward pass under bf16 autocast<br/>logits B x T x V"]
    FWD --> CE["Cross-entropy in fp32<br/>divided by accumulation steps A"]
    CE --> BWD["Backward pass<br/>gradients add into .grad"]
    BWD --> MORE{"more micro-batches?"}
    MORE -->|"yes"| MB
    MORE -->|"no"| CLIP["Clip the global gradient norm"]
    CLIP --> UPD["Optimizer step"]
    UPD --> EVQ{"evaluation step?"}
    EVQ -->|"no"| STEP
    EVQ -->|"yes"| EVAL["Validation loss and perplexity<br/>eval mode, no_grad, token-weighted"]
    EVAL --> BEST{"best validation PPL so far?"}
    BEST -->|"yes"| SAVE["Save checkpoint"]
    BEST -->|"no"| STEP
    SAVE --> STEP
    STEP -->|"no"| DONE(["Done: report best validation PPL"])
```

### 7.2 One optimizer step in detail

The sequence below shows who talks to whom during a single optimizer step with `A` micro-batches of gradient accumulation, and during the periodic evaluation.

```mermaid
sequenceDiagram
    participant S as LR schedule
    participant O as AdamW
    participant L as Data loader
    participant M as Model
    participant C as Cross-entropy
    participant G as Autograd
    S->>O: learning rate for step k
    O->>M: zero_grad with set_to_none
    loop A micro-batches
        L->>M: x and y, shape B x T
        M->>C: logits B x T x V, cast to fp32
        C->>G: mean NLL divided by A
        G->>M: backward adds gradients into .grad
    end
    M->>M: clip global gradient norm
    O->>M: update parameters in place
    opt every eval_every steps
        L->>M: fixed validation windows
        M->>C: logits for every window
        C-->>O: summed NLL over token count gives val loss and PPL
    end
```

### 7.3 Forward pass: from token ids to loss

Everything between the token ids and the scalar loss, for a pre-LayerNorm GPT block like the one in §7.7:

```mermaid
flowchart TD
    IDS["Token ids x<br/>shape B x T"] --> TOK["Token embedding<br/>B x T x d"]
    IDS --> POS["Position embedding<br/>T x d"]
    TOK --> ADD(("+"))
    POS --> ADD
    ADD --> LN1
    subgraph BLOCK["Decoder block, repeated n_layers times"]
        direction TB
        LN1["LayerNorm"] --> ATT["Causal multi-head self-attention"]
        ATT --> R1["Residual add"]
        R1 --> LN2["LayerNorm"]
        LN2 --> MLP["MLP, d to 4d to d, GELU"]
        MLP --> R2["Residual add"]
        LN1 -.-|"skip"| R1
        R1 -.-|"skip"| R2
    end
    R2 --> LNF["Final LayerNorm"]
    LNF --> HEAD["LM head, tied to token embedding<br/>logits B x T x V"]
    HEAD --> LSM["log_softmax over the vocabulary"]
    TGT["Targets y = x shifted left by one<br/>ignored positions set to -100"] --> PICK
    LSM --> PICK["Pick the log-probability<br/>of each target token"]
    PICK --> MEAN["Negate and average over<br/>non-ignored positions"]
    MEAN --> LOSS["Loss in nats"]
    LOSS --> PPL["Perplexity = exp of the loss"]
```

`F.cross_entropy` fuses the last four boxes (log-softmax, gather, mask, mean) into one numerically stable kernel.

### 7.4 Backward pass: how the gradient lowers perplexity

`loss.backward()` starts from the logit gradient of §4.4, predicted distribution minus one-hot target, averaged over the batch. It propagates that signal back through the LM head, every block, and the embeddings, so every parameter learns how a small change to it would change the probability of the observed next tokens.

```mermaid
flowchart LR
    LOSS["Per-token loss<br/>minus log q of the target"] --> GZ["Logit gradient<br/>q minus one-hot"]
    GZ --> UP["Target logit pushed up<br/>by 1 minus q_target"]
    GZ --> DOWN["Every other logit pushed down<br/>by its own probability"]
    UP --> QT["q_target rises"]
    DOWN --> QT
    QT --> LL["Loss falls"]
    LL --> PF["Perplexity falls by a factor<br/>of exp of the loss drop"]
    GZ -.->|"backprop through LM head and blocks"| GW["Weight gradients"]
    GW -.->|"optimizer step"| LOSS
```

To first order, a small step of size $\eta$ against the gradient $g$ lowers the loss by $\eta$ times the squared gradient norm:

$$
\mathcal{L}(\theta - \eta g) \approx \mathcal{L}(\theta) - \eta \lVert g \rVert_2^2
$$

and so, by §5.6, multiplies perplexity by

$$
\frac{\mathrm{PPL}(\theta - \eta g)}{\mathrm{PPL}(\theta)} \approx \exp\left(-\eta \lVert g \rVert_2^2\right)
$$

This is for plain gradient descent on the full-data loss. In practice the gradient is a noisy mini-batch estimate and AdamW rescales it per parameter, so individual steps can increase the loss; the decrease holds on average over many steps, provided the learning rate is small enough for the first-order approximation to hold.

### 7.5 AdamW, the learning-rate schedule, and gradient clipping

**AdamW.** For a gradient $g\_k$ at step $k$, Adam keeps exponential moving averages of the gradient and of its elementwise square:

$$
m_k = \beta_1 m_{k-1} + (1 - \beta_1) g_k
$$

$$
v_k = \beta_2 v_{k-1} + (1 - \beta_2) g_k^2
$$

After bias correction ($\hat{m}\_k = m\_k / (1 - \beta\_1^k)$ and likewise for $\hat{v}\_k$), the AdamW update with decoupled weight decay $\lambda$ is

$$
\theta_{k+1} = \theta_k - \eta_k \left(\frac{\hat{m}_k}{\sqrt{\hat{v}_k} + \epsilon} + \lambda \theta_k\right)
$$

Typical settings for small GPTs are $\beta\_1 = 0.9$, $\beta\_2 = 0.95$, and weight decay 0.1 applied only to matrices (linear and embedding weights), not to biases or LayerNorm gains.

**Learning-rate schedule.** A short linear warmup avoids large, badly-directed early updates while Adam's second-moment estimates are still unreliable, and a cosine decay lowers the step size so the model can settle into a lower-loss region. With warmup length $K\_w$ and total steps $K$:

$$
\eta_k = \eta_{\max} \frac{k + 1}{K_w} \quad \text{for } k \lt K_w
$$

$$
\eta_k = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\left(\pi \frac{k - K_w}{K - K_w}\right)\right) \quad \text{for } k \ge K_w
$$

The schedule for the 30M configuration in §7.7 (peak 6e-4, floor 6e-5, 1,000 warmup steps, 20,000 total steps), with the learning rate in units of 1e-4:

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f77b4"}}}}%%
xychart-beta
    title "Warmup plus cosine schedule, learning rate in units of 1e-4"
    x-axis "optimizer step" 0 --> 20000
    y-axis "learning rate" 0 --> 6.5
    line [0.006, 6.0, 5.963, 5.854, 5.675, 5.431, 5.129, 4.777, 4.385, 3.963, 3.523, 3.077, 2.638, 2.216, 1.824, 1.472, 1.17, 0.926, 0.746, 0.637, 0.6]
```

The validation loss usually keeps improving all the way to the end of the cosine decay, often with a visible extra drop in the last stretch where the learning rate is small.

**Gradient clipping.** If the global gradient norm exceeds a threshold $c$ (1.0 is the usual choice), the whole gradient is rescaled to norm $c$:

$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g \rVert_2}\right)
$$

Clipping caps the damage of a rare batch with a huge gradient (for example one containing confidently mispredicted tokens, §4.4). Log the pre-clip norm that `clip_grad_norm_` returns: a norm that is clipped on most steps means the learning rate is too high; sudden spikes in the norm usually precede loss spikes (see [Training Instabilities in Transformers](Training_Instabilities_in_Transformers.md)).

### 7.6 Gradient accumulation and mixed precision

**Gradient accumulation.** The gradient you want is the one for the large batch, but the large batch does not fit in memory. Because gradients add, you run $n\_{\mathrm{acc}}$ micro-batches, divide each micro-batch loss by $n\_{\mathrm{acc}}$, and call `backward()` on each before a single optimizer step:

$$
g = \nabla_\theta \frac{1}{n_{\mathrm{acc}}} \sum_{a=1}^{n_{\mathrm{acc}}} \mathcal{L}_a
$$

This equals the large-batch gradient exactly when every micro-batch has the same number of scored tokens, which is true for packed pretraining. With padding and variable token counts, weight each micro-batch by its token count instead, or the effective loss is no longer the token-weighted mean.

The tokens per optimizer step are `batch_size * grad_accum_steps * context_len`. For the configuration in §7.7 that is 32 times 4 times 512, which is 65,536 tokens.

**Mixed precision.** On recent GPUs, running the forward pass under `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` roughly doubles throughput. Keep the loss in fp32: bf16 has only 8 bits of mantissa, and the log-sum-exp over thousands of logits loses precision. Casting with `logits.float()` before the loss makes this explicit. bf16 has the same exponent range as fp32, so unlike fp16 it does not need a `GradScaler`.

**The logits are big.** For one micro-batch of 32 by 512 positions over an 8,192-token vocabulary, the fp32 logits alone take 537 MB, and their gradient as much again. In small models with large vocabularies the LM head and its logits are often the largest single consumer of activation memory. If you run out of memory, reduce the micro-batch size and raise `grad_accum_steps`, which keeps the optimizer step unchanged.

### 7.7 Reference implementation

A compact, self-contained GPT plus training loop in the spirit of nanoGPT. Save it as `tiny_lm.py`; §8 imports from it. With `vocab_size=8192, context_len=512, d_model=512, n_layers=8, n_heads=8` it has 29.7M parameters, a typical "30M" model.

```python
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_heads, T, head_dim)
        q, k, v = (t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, context_len, d_model, n_layers, n_heads, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)
        # GPT-2: scale the residual-branch output projections by 1 / sqrt(2 * n_layers)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))  # (B, T, V) logits


def lm_loss(logits, targets, ignore_index=-100):
    """Mean next-token cross-entropy in nats over the non-ignored positions."""
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index
    )


def get_batch(data, batch_size, context_len, device):
    """Sample random windows from a 1-D array of token ids; y is x shifted left by one."""
    ix = torch.randint(len(data) - context_len - 1, (batch_size,)).tolist()
    x = torch.stack([torch.from_numpy(data[i : i + context_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + context_len].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_ppl(model, data, context_len, batch_size, device, max_tokens=None):
    """Token-weighted validation loss and perplexity over fixed, non-overlapping windows."""
    was_training = model.training
    model.eval()
    n_windows = (len(data) - 1) // context_len
    if max_tokens is not None:
        n_windows = min(n_windows, max_tokens // context_len)
    total_nll, total_tokens = 0.0, 0
    for start in range(0, n_windows, batch_size):
        idx = range(start, min(start + batch_size, n_windows))
        x = torch.stack([torch.from_numpy(data[i * context_len : (i + 1) * context_len].astype(np.int64)) for i in idx])
        y = torch.stack([torch.from_numpy(data[i * context_len + 1 : (i + 1) * context_len + 1].astype(np.int64)) for i in idx])
        logits = model(x.to(device)).float()
        total_nll += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1), reduction="sum"
        ).item()
        total_tokens += y.numel()
    model.train(was_training)
    mean_nll = total_nll / total_tokens
    return mean_nll, math.exp(mean_nll)


def lr_at(step, max_lr, min_lr, warmup_steps, total_steps):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model, max_lr, weight_decay, device):
    decay = [p for p in model.parameters() if p.dim() >= 2]      # linear and embedding weights
    no_decay = [p for p in model.parameters() if p.dim() < 2]    # biases and LayerNorm gains
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=max_lr, betas=(0.9, 0.95), fused=(device == "cuda"))


def train(model, train_data, val_data, cfg, device):
    opt = make_optimizer(model, cfg["max_lr"], cfg["weight_decay"], device)
    history = []
    best_val_ppl = float("inf")
    for step in range(cfg["total_steps"]):
        lr = lr_at(step, cfg["max_lr"], cfg["min_lr"], cfg["warmup_steps"], cfg["total_steps"])
        for group in opt.param_groups:
            group["lr"] = lr

        opt.zero_grad(set_to_none=True)
        train_loss = 0.0
        for _ in range(cfg["grad_accum_steps"]):
            x, y = get_batch(train_data, cfg["batch_size"], cfg["context_len"], device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits = model(x)
            loss = lm_loss(logits.float(), y) / cfg["grad_accum_steps"]
            loss.backward()
            train_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()

        if step % cfg["eval_every"] == 0 or step == cfg["total_steps"] - 1:
            val_loss, val_ppl = evaluate_ppl(
                model, val_data, cfg["context_len"], cfg["batch_size"], device, cfg["eval_tokens"]
            )
            history.append((step, train_loss, val_loss))
            print(
                f"step {step:>6} | lr {lr:.2e} | train loss {train_loss:.3f} "
                f"ppl {math.exp(train_loss):8.2f} | val loss {val_loss:.3f} "
                f"ppl {val_ppl:8.2f} | grad norm {grad_norm:.2f}"
            )
            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                torch.save(model.state_dict(), cfg["ckpt_path"])
    return history
```

A configuration for the 30M model on a tokenized corpus stored as `uint16` binary files (the nanoGPT convention, valid for vocabularies up to 65,536):

```python
train_data = np.memmap("train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap("val.bin", dtype=np.uint16, mode="r")

cfg = dict(
    context_len=512, batch_size=32, grad_accum_steps=4,      # 65,536 tokens per step
    max_lr=6e-4, min_lr=6e-5, warmup_steps=1_000, total_steps=20_000,  # about 1.3B tokens
    weight_decay=0.1, grad_clip=1.0, eval_every=500, eval_tokens=2_000_000,
    ckpt_path="best.pt",
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyGPT(vocab_size=8192, context_len=512, d_model=512, n_layers=8, n_heads=8).to(device)
history = train(model, train_data, val_data, cfg, device)
```

The `loss.item()` call inside the accumulation loop forces a GPU synchronization on every micro-batch. That is fine for a model this size; for maximum throughput accumulate the loss as a tensor and call `.item()` only when logging.

---

## 8. Notebook walkthrough — training a model down to the floor

On real text the floor of §5.5 is unknown, so you cannot tell how much of the remaining loss is the model's fault. This walkthrough builds a corpus whose floor is known exactly: a first-order Markov chain over 64 tokens, where each next token depends only on the current one through a fixed random transition matrix. Its entropy rate can be computed in closed form, so we can watch the loss decompose into floor plus KL as in §2.4. It runs in about three minutes on a laptop CPU.

**Cell 1** — imports from §7.7 and the 30M parameter count.

```python
import math
import numpy as np
import torch
import torch.nn.functional as F

from tiny_lm import TinyGPT, evaluate_ppl, train

big = TinyGPT(vocab_size=8192, context_len=512, d_model=512, n_layers=8, n_heads=8)
print(f"{sum(p.numel() for p in big.parameters()) / 1e6:.1f}M parameters")
```

```text
29.7M parameters
```

**Cell 2** — a corpus with a known entropy rate. For a Markov chain with transition matrix `P` and stationary distribution `pi`, the entropy rate is the average entropy of the rows of `P`, weighted by `pi`.

```python
torch.manual_seed(0)
V = 64
g = torch.Generator().manual_seed(1)
P = F.softmax(3.0 * torch.randn(V, V, generator=g), dim=-1)  # P[i, j] = p(next = j given current = i)

tokens = [0]
for _ in range(200_000):
    tokens.append(torch.multinomial(P[tokens[-1]], 1, generator=g).item())
tokens = np.array(tokens, dtype=np.uint16)
train_data, val_data = tokens[:180_000], tokens[180_000:]

pi = np.bincount(tokens, minlength=V) / len(tokens)
P_np = P.numpy().astype(np.float64)
H_rate = -(pi[:, None] * P_np * np.log(P_np)).sum()
H_unigram = -(pi * np.log(pi)).sum()
print(f"ln V                     = {math.log(V):.3f} nats -> PPL {V}")
print(f"unigram entropy          = {H_unigram:.3f} nats -> PPL {math.exp(H_unigram):.2f}")
print(f"entropy rate (the floor) = {H_rate:.3f} nats -> PPL {math.exp(H_rate):.2f}")
```

```text
ln V                     = 4.159 nats -> PPL 64
unigram entropy          = 3.951 nats -> PPL 52.00
entropy rate (the floor) = 1.948 nats -> PPL 7.01
```

The three lines are the three landmarks of every language-model loss curve: the uniform start, the context-free baseline that only knows token frequencies, and the irreducible floor.

**Cell 3** — train a 108K-parameter model with exactly the loop from §7.7.

```python
cfg = dict(
    context_len=64, batch_size=32, grad_accum_steps=2,
    max_lr=3e-3, min_lr=3e-4, warmup_steps=50, total_steps=800,
    weight_decay=0.1, grad_clip=1.0, eval_every=100, eval_tokens=20_000,
    ckpt_path="best.pt",
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyGPT(V, cfg["context_len"], d_model=64, n_layers=2, n_heads=4).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e3:.1f}K parameters")
history = train(model, train_data, val_data, cfg, device)
```

```text
108.3K parameters
step      0 | lr 6.00e-05 | train loss 4.146 ppl    63.15 | val loss 4.137 ppl    62.63 | grad norm 1.20
step    100 | lr 2.97e-03 | train loss 2.067 ppl     7.90 | val loss 2.082 ppl     8.02 | grad norm 0.46
step    200 | lr 2.74e-03 | train loss 2.027 ppl     7.59 | val loss 2.017 ppl     7.52 | grad norm 0.41
step    300 | lr 2.32e-03 | train loss 2.002 ppl     7.40 | val loss 1.997 ppl     7.37 | grad norm 0.36
step    400 | lr 1.79e-03 | train loss 1.978 ppl     7.23 | val loss 1.985 ppl     7.28 | grad norm 0.29
step    500 | lr 1.23e-03 | train loss 1.965 ppl     7.14 | val loss 1.976 ppl     7.21 | grad norm 0.29
step    600 | lr 7.47e-04 | train loss 1.935 ppl     6.93 | val loss 1.968 ppl     7.15 | grad norm 0.29
step    700 | lr 4.17e-04 | train loss 1.908 ppl     6.74 | val loss 1.963 ppl     7.12 | grad norm 0.28
step    799 | lr 3.00e-04 | train loss 1.984 ppl     7.27 | val loss 1.960 ppl     7.10 | grad norm 0.26
```

What to read from this log:

- **Step 0.** The loss of 4.146 is the uniform-model value of §5.4 for a 64-token vocabulary, as expected. The model is correctly initialized and nothing leaks.
- **Steps 0 to 100.** The loss falls straight past the unigram baseline (3.95) to near the floor. Learning that the current token predicts the next one is easy for attention, so this phase is short.
- **Steps 100 to 799.** Slow progress toward the floor while the cosine schedule lowers the learning rate. Each 0.01 nats is about one percent of perplexity (§5.6).
- **Train loss below the floor.** At step 700 the train loss is 1.908, under the 1.948 floor. That is not a contradiction: it is the loss of one random 4,096-token batch, a noisy estimate (§6.1). The fixed validation set never goes below the floor.

**Cell 4** — decompose the final validation loss as in §2.4.

```python
val_loss, val_ppl = evaluate_ppl(model, val_data, cfg["context_len"], cfg["batch_size"], device)
print(f"final val loss {val_loss:.3f} = floor {H_rate:.3f} + KL {val_loss - H_rate:.3f}")
print(f"final val ppl  {val_ppl:.2f} vs best possible {math.exp(H_rate):.2f}")
```

```text
final val loss 1.960 = floor 1.948 + KL 0.012
final val ppl  7.10 vs best possible 7.01
```

The model's remaining excess is 0.012 nats per token, about 1.2 percent of perplexity. Everything else in the 7.10 is the inherent unpredictability of the data, and no model, however large, could remove it.

**Cell 5** — the evaluation protocol of §6.3, using `sliding_window_ppl` from that section.

```python
for stride in (64, 32, 8):
    print(f"stride {stride:>2}: ppl {sliding_window_ppl(model, val_data, 64, stride, device):.3f}")
```

```text
stride 64: ppl 7.098
stride 32: ppl 7.096
stride  8: ppl 7.092
```

The validation loss from Cell 3 on the same axes as the floor. The blue line is the validation loss; the red line is the entropy-rate floor of 1.948 nats.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f77b4, #d62728"}}}}%%
xychart-beta
    title "Validation loss approaching the entropy-rate floor"
    x-axis "optimizer step" 0 --> 800
    y-axis "loss in nats" 1.5 --> 4.5
    line [4.137, 2.082, 2.017, 1.997, 1.985, 1.976, 1.968, 1.963, 1.960]
    line [1.948, 1.948, 1.948, 1.948, 1.948, 1.948, 1.948, 1.948, 1.948]
```

---

## 9. Reading loss and perplexity curves for a 30M-parameter model

### 9.1 The phases of a typical run

On natural-language data a healthy run passes through the same landmarks as §8, just more slowly and with no visible floor:

1. **Uniform start.** Loss near $\ln V$, for example 9.0 nats with an 8K vocabulary.
2. **Unigram phase.** Within the first few hundred steps the loss drops to roughly the unigram entropy of the tokenized corpus. The model has learned token frequencies and nothing else. Generations at this point are frequent tokens in random order.
3. **Local structure.** Bigram-like and short-range patterns (spelling, common phrases, punctuation) give the next big drop. Attention heads that look at the previous token form here.
4. **Slow, roughly power-law improvement.** Longer-range syntax, topic consistency, and facts. Each additional halving of the remaining gap costs far more tokens. Most of the training budget is spent in this phase.
5. **End of the cosine decay.** A small extra drop as the learning rate approaches its minimum.

### 9.2 Baselines to beat

Compute these once for your validation set. A model that does not beat the unigram baseline after the first few hundred steps has a bug, not a tuning problem.

```python
def unigram_baseline(train_data, val_data, vocab_size):
    """Cross-entropy of a context-free model that only knows token frequencies (add-one smoothed)."""
    counts = np.bincount(train_data, minlength=vocab_size).astype(np.float64) + 1.0
    log_q = np.log(counts / counts.sum())
    nll = -log_q[val_data[1:]].mean()
    return nll, math.exp(nll)


nll, ppl = unigram_baseline(train_data, val_data, V)
print(f"unigram baseline: val loss {nll:.3f}, val ppl {ppl:.2f}")
```

```text
unigram baseline: val loss 3.949, val ppl 51.87
```

For a large memmapped corpus, compute the counts over a sample of a few hundred million tokens; the estimate converges quickly.

### 9.3 Diagnostics

| Symptom | Likely cause | What to check |
|---|---|---|
| Step-0 loss far above ln V | Initial logits too large | Weight init std, final LayerNorm present, LM head not scaled up |
| Step-0 loss far below ln V, or loss near 0 quickly | Targets leaking into inputs | The shift by one, the causal mask, `is_causal=True` |
| Loss stalls at the unigram value | The model is not using context | Causal mask direction, position embeddings, learning rate too low |
| Loss spikes or becomes NaN | Optimization instability | Learning rate, warmup, gradient clipping, bf16 loss in fp32 |
| Train loss keeps falling, val loss rises | Overfitting or repeated data | Number of epochs over the data, train/val duplicates, dropout |
| Val PPL changes with eval batch size | Wrong averaging or padding counted | Token-weighted sum, `ignore_index`, `model.eval()` |
| Your PPL is lower than a published model | Not comparable | Tokenizer and validation set differ; compare bits per byte |

The fourth row is covered in depth in [Training Instabilities in Transformers](Training_Instabilities_in_Transformers.md).

### 9.4 How many tokens a 30M model needs

The Chinchilla scaling study (Hoffmann et al., 2022) found that, for a fixed compute budget, loss is minimized with roughly 20 training tokens per parameter. For a 30M model that is about 600M tokens. The training compute in floating-point operations is approximately

$$
C \approx 6 N D
$$

for $N$ parameters and $D$ training tokens, which for 30M parameters and 600M tokens is about $1.1 \times 10^{17}$. Two practical notes for small models:

- **Training past the Chinchilla point is normal.** Chinchilla-optimal minimizes loss per unit of training compute. If you care about the best small model you can deploy, training on more tokens keeps lowering validation perplexity, with diminishing returns. The configuration in §7.7 trains for about 1.3B tokens, roughly 44 per parameter.
- **Repeating data is where overfitting appears.** With a corpus of, say, 100M tokens, 1.3B training tokens means 13 epochs. Validation perplexity will eventually rise while training perplexity keeps falling. Prefer more unique data; failing that, add dropout, stop at the best validation checkpoint (the loop in §7.7 already saves it), or shrink the model.

For a 30M model the embedding matrix is a large share of the parameters (8,192 times 512, about 4.2M of the 29.7M in the reference configuration). Scaling-law papers differ on whether they count embedding parameters; keep that in mind when comparing with published curves. §10 turns the 20-tokens-per-parameter rule into a formula that predicts the final loss itself.

---

## 10. Scaling laws — predicting final perplexity from model size and token count

There is no universal table that maps model size and training tokens to a final perplexity, because the loss depends on the data and the tokenizer (§5.7). What does exist is a family of **scaling laws**: fitted formulas that predict the final validation loss $L$ from the parameter count $N$ and the number of training tokens $D$. Perplexity then follows as $e^{L}$. The *form* of these laws has held up across many studies; the *constants* belong to the dataset and tokenizer they were fitted on.

### 10.1 The Kaplan fit

Kaplan et al. (2020, OpenAI) trained models from 768 to 1.5B non-embedding parameters on WebText2 with the GPT-2 tokenizer and fitted, for loss in nats,

$$
L(N, D) = \left(\left(\frac{N_c}{N}\right)^{\alpha_N / \alpha_D} + \frac{D_c}{D}\right)^{\alpha_D}
$$

with $\alpha\_N \approx 0.076$, $\alpha\_D \approx 0.095$, $N\_c \approx 8.8 \times 10^{13}$, and $D\_c \approx 5.4 \times 10^{13}$. Here $N$ counts **non-embedding** parameters only. The paper's main qualitative findings survive: loss is a smooth power law in $N$ and $D$ over many orders of magnitude, and architecture details such as depth versus width matter far less than $N$ itself. Its recommendation to grow parameters much faster than data did not survive; see the next subsection.

### 10.2 The Chinchilla fit

Hoffmann et al. (2022, DeepMind) trained over 400 models from 70M to 16B parameters on MassiveText with a 32K-token SentencePiece tokenizer, and fitted a form that makes the floor of §5.5 explicit:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

The three terms read directly in the language of §2.4:

- $E$ is the **irreducible loss**, an estimate of the entropy rate of the data as seen through this tokenizer.
- $A / N^{\alpha}$ is the excess loss from a **finite model**: what a model of this size could not represent even with unlimited data.
- $B / D^{\beta}$ is the excess loss from **finite data**: what a model of unlimited size would still get wrong after seeing only $D$ tokens.

Their published constants are $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, and $\beta = 0.28$, with $N$ counting all parameters. Besiroglu et al. (2024, Epoch AI) reconstructed the data from the paper's figures and refit it, obtaining $E = 1.82$, $A = 482.0$, $B = 2085.4$, $\alpha = 0.348$, and $\beta = 0.366$. They argue that the original constants are inconsistent with the paper's other two estimation methods, and that the refit resolves the inconsistency.

Minimizing $L$ subject to a compute budget $C = 6 N D$ gives the compute-optimal split in closed form:

$$
N_{\mathrm{opt}} = G \left(\frac{C}{6}\right)^{\beta / (\alpha + \beta)}
$$

$$
D_{\mathrm{opt}} = G^{-1} \left(\frac{C}{6}\right)^{\alpha / (\alpha + \beta)}
$$

$$
G = \left(\frac{\alpha A}{\beta B}\right)^{1 / (\alpha + \beta)}
$$

For the budget of §9.4 (about $1.1 \times 10^{17}$ FLOPs) the Hoffmann constants give 29.5M parameters on 610M tokens (21 tokens per parameter), and the Epoch AI constants give 25.7M on 700M tokens (27 tokens per parameter).

Why Kaplan and Chinchilla disagreed is itself instructive. Kaplan et al. used one learning-rate schedule for all runs, so the losses they recorded at smaller token budgets came from runs whose schedule had not finished decaying, which overstates the loss of short runs. They also counted non-embedding parameters, which distorts the picture most at small scale, exactly where Devin is working (Pearce and Song, 2024).

### 10.3 What the fits predict for a 30M model

Plugging the 30M model of §7.7 into each fit (for Kaplan, using its 25.5M non-embedding parameters):

| Fit | 600M tokens | 1.3B tokens |
|---|---|---|
| Hoffmann et al. | loss 4.29, PPL 73 | loss 4.01, PPL 55 |
| Epoch AI refit | loss 4.31, PPL 75 | loss 4.00, PPL 54 |
| Kaplan et al. | loss 3.27, PPL 26 | loss 3.21, PPL 25 |

The nearly threefold gap between the rows is not a contradiction. The fits were made on different datasets with different tokenizers, so their per-token perplexities are not comparable (§5.7). Both are also extrapolations here: the smallest Chinchilla model was about 70M parameters.

The shape of the Hoffmann fit as a function of training tokens, for three model sizes. The blue, red, and green lines are 10M, 30M, and 100M parameters; the values are MassiveText losses, not predictions for your data. The token budgets are evenly spaced categories, roughly logarithmic, not a linear axis.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f77b4, #d62728, #2ca02c"}}}}%%
xychart-beta
    title "Chinchilla fit, predicted loss in nats"
    x-axis "training tokens" [100M, 300M, 600M, 1.3B, 3B, 10B]
    y-axis "loss in nats" 3 --> 6
    line [5.75, 5.12, 4.82, 4.54, 4.30, 4.04]
    line [5.22, 4.59, 4.29, 4.01, 3.77, 3.51]
    line [4.83, 4.20, 3.90, 3.62, 3.38, 3.12]
```

Two features of this chart transfer to any dataset. The curves for different sizes are roughly parallel and do not cross, so a bigger model is better at every token budget. And each curve flattens toward its own asymptote, $E + A / N^{\alpha}$, which for the 10M model is far above the floor: past some point, more data cannot fix a model that is too small.

### 10.4 What transfers and what does not

**What transfers.**

- **The functional form.** Final loss falls as a power law in both $N$ and $D$ toward a floor, with the two excess terms adding.
- **The compute-optimal ratio** of roughly 20 tokens per parameter, which has held up across replications. It is the right default when compute is the binding constraint.
- **The data-repetition rule** of Muennighoff et al. (2023): up to about 4 epochs over the same data are nearly as good as fresh tokens, and returns fall off quickly beyond that. For a small corpus this decides how large a model it can usefully train.

**What does not transfer.**

- **The constants** $E$, $A$, $B$, and, to a lesser extent, $\alpha$ and $\beta$. They depend on the data distribution, the tokenizer, the parameter-counting convention, and the training recipe.
- **Absolute perplexities.** A published curve tells you nothing about the perplexity your 30M model will reach on your validation set, except through a tokenizer-independent unit such as bits per byte, and even that only for similar data.

### 10.5 Empirical reference points

Fits summarize many runs; sometimes you want the runs themselves.

- **Pythia** (Biderman et al., 2023, EleutherAI) is a suite of models trained on the same 300B tokens of the Pile, in the same order, with the same GPT-NeoX tokenizer. The Hugging Face collection includes 14M, 31M, and 70M models alongside the larger ones, each with 154 intermediate checkpoints. It is the closest thing to a lookup table of loss against size and tokens at Devin's scale. Keep in mind that the intermediate checkpoints come from one long learning-rate schedule, so they overstate the loss a run planned for that shorter budget would reach (§10.2).
- **TinyStories** (Eldan and Li, 2023) shows what models from about 1M to 33M parameters can learn on a deliberately simple corpus of short stories. Fluent, grammatical text appears well below 30M parameters when the data distribution is narrow.

### 10.6 Fitting your own scaling law

The reliable way to get a mapping for your data is to fit the Chinchilla form to a handful of your own small runs. The workflow:

```mermaid
flowchart TD
    GRID["Choose a grid of runs<br/>4 or 5 model sizes x 3 or 4 token budgets"] --> TRAIN["Train every run to completion<br/>LR schedule decays over its own token budget"]
    TRAIN --> RECORD["Record final validation loss<br/>same tokenizer, same fixed validation set"]
    RECORD --> FIT["Fit E, A, B, alpha, beta<br/>Huber loss on log-loss, many starting points"]
    FIT --> CHECK{"Residuals small<br/>and stable under bootstrap?"}
    CHECK -->|"no"| GRID
    CHECK -->|"yes"| USE["Predict the loss of a larger run<br/>tokens needed for a target loss<br/>compute-optimal N and D"]
```

Four rules make the fit trustworthy:

- **Train every run to completion with its own schedule.** Do not read the loss at 200M tokens off the middle of a 3B-token run (§10.2).
- **Hold everything else fixed.** Same data mixture, tokenizer, validation set, architecture family, and parameter-counting convention; tune the learning rate once per size if you can, not per run.
- **Spread the grid.** Cover at least one order of magnitude in $N$ and in $D$. The constants are strongly correlated with one another, so a narrow grid identifies the surface near the runs but not the individual terms.
- **Extrapolate modestly.** Predict a few times beyond your largest run, not a hundred times, and attach an uncertainty interval.

The fit below follows Hoffmann et al.: it parameterizes the prediction as a log-sum-exp so that $E$, $A$, and $B$ stay positive, minimizes a Huber loss between predicted and observed log-loss, and keeps the best of many starting points. It uses `torch.optim.LBFGS`, so it needs nothing beyond PyTorch.

```python
import itertools
import math

import torch


def chinchilla_loss(N, D, E, A, B, alpha, beta):
    return E + A / N**alpha + B / D**beta


def fit_scaling_law(N, D, L, inits=None, delta=1e-3):
    """Fit L = E + A / N^alpha + B / D^beta to final validation losses, Hoffmann et al. style.

    Minimizes a Huber loss between log L and logsumexp(a - alpha log N, b - beta log D, e),
    where A = exp(a), B = exp(b), E = exp(e), from several starting points.
    """
    logN, logD, logL = (torch.log(torch.as_tensor(v, dtype=torch.float64)) for v in (N, D, L))
    huber = torch.nn.HuberLoss(delta=delta, reduction="sum")
    if inits is None:
        inits = itertools.product([0.0, 5.0, 10.0], [0.0, 5.0, 10.0, 15.0], [-1.0, 0.5],
                                  [0.2, 0.5], [0.2, 0.5])
    best_obj, best_p = float("inf"), None
    for init in inits:
        p = torch.tensor(init, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([p], max_iter=500, tolerance_grad=1e-12,
                                tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            a, b, e, alpha, beta = p
            pred = torch.logsumexp(torch.stack([a - alpha * logN, b - beta * logD, e.expand_as(logN)]), 0)
            obj = huber(pred, logL) / delta  # rescaled so the stopping tolerances are meaningful
            obj.backward()
            return obj

        obj = opt.step(closure).item()
        if math.isfinite(obj) and obj < best_obj:
            best_obj, best_p = obj, p.detach().clone()
    a, b, e, alpha, beta = best_p.tolist()
    return dict(E=math.exp(e), A=math.exp(a), B=math.exp(b), alpha=alpha, beta=beta)


def bootstrap_predictions(N, D, L, fit, N_new, D_new, n_boot=200, seed=0):
    """Refit on resampled runs (warm-started from the full fit) and predict the loss at (N_new, D_new)."""
    g = torch.Generator().manual_seed(seed)
    start = [math.log(fit["A"]), math.log(fit["B"]), math.log(fit["E"]), fit["alpha"], fit["beta"]]
    preds = []
    for _ in range(n_boot):
        idx = torch.randint(len(L), (len(L),), generator=g)
        f = fit_scaling_law(N[idx], D[idx], L[idx], inits=[start])
        preds.append(chinchilla_loss(N_new, D_new, **f))
    preds = torch.tensor(preds, dtype=torch.float64)
    return preds.quantile(torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()


def tokens_for_target_loss(target_loss, N, E, A, B, alpha, beta):
    """Training tokens a model with N parameters needs to reach target_loss (inf if unreachable)."""
    gap = target_loss - E - A / N**alpha
    return float("inf") if gap <= 0 else (B / gap) ** (1 / beta)


def compute_optimal(C, E, A, B, alpha, beta):
    """Parameters N and tokens D that minimize the fitted loss for a budget of C = 6 N D FLOPs."""
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N_opt = G * (C / 6) ** (beta / (alpha + beta))
    return N_opt, C / (6 * N_opt)
```

To check that the procedure recovers a known answer, the example below generates 20 "runs" from a known law, adds 0.5 percent noise to each final loss (roughly the seed-to-seed variation of a small run), and fits. With real runs you would replace `L` with your measured final validation losses.

```python
true = dict(E=2.0, A=250.0, B=1500.0, alpha=0.32, beta=0.36)
runs = [(n, d) for n in (2e6, 5e6, 10e6, 20e6, 40e6) for d in (5e7, 2e8, 8e8, 3e9)]
N = torch.tensor([n for n, _ in runs], dtype=torch.float64)
D = torch.tensor([d for _, d in runs], dtype=torch.float64)
torch.manual_seed(0)
L = chinchilla_loss(N, D, **true) * (1 + 0.005 * torch.randn(len(runs), dtype=torch.float64))

fit = fit_scaling_law(N, D, L)
print("fitted:", {k: round(v, 3) for k, v in fit.items()})
print("true:  ", true)

for n, d, label in [(30e6, 1.3e9, "inside the runs"), (100e6, 10e9, "extrapolated")]:
    lo, mid, hi = bootstrap_predictions(N, D, L, fit, n, d)
    t = chinchilla_loss(n, d, **true)
    print(f"{label:>15}: N = {n / 1e6:.0f}M, D = {d / 1e9:.1f}B -> loss {mid:.3f} "
          f"(90% interval {lo:.3f} to {hi:.3f}), PPL {math.exp(mid):.1f}; true loss {t:.3f}")

D_need = tokens_for_target_loss(3.6, 30e6, **fit)
print(f"tokens for a 30M model to reach loss 3.6: {D_need / 1e9:.1f}B "
      f"(true {tokens_for_target_loss(3.6, 30e6, **true) / 1e9:.1f}B)")
n_opt, d_opt = compute_optimal(1.08e17, **fit)
print(f"compute-optimal for 1.08e17 FLOPs: N = {n_opt / 1e6:.1f}M, D = {d_opt / 1e9:.2f}B, "
      f"{d_opt / n_opt:.0f} tokens per parameter")
```

```text
fitted: {'E': 1.834, 'A': 191.512, 'B': 1060.362, 'alpha': 0.3, 'beta': 0.338}
true:   {'E': 2.0, 'A': 250.0, 'B': 1500.0, 'alpha': 0.32, 'beta': 0.36}
inside the runs: N = 30M, D = 1.3B -> loss 3.797 (90% interval 3.789 to 3.826), PPL 44.6; true loss 3.798
   extrapolated: N = 100M, D = 10.0B -> loss 3.036 (90% interval 3.001 to 3.105), PPL 20.8; true loss 3.065
tokens for a 30M model to reach loss 3.6: 2.8B (true 2.9B)
compute-optimal for 1.08e17 FLOPs: N = 23.2M, D = 0.77B, 33 tokens per parameter
```

The whole example takes about 20 seconds on a laptop CPU. The output carries the main lesson about scaling-law fits:

- **The individual constants are poorly identified.** The fitted floor is 1.83 against a true 2.0, and $A$ and $B$ are off by 23 to 29 percent, because a lower floor can be traded against larger power-law terms with almost no change in the fitted losses. Do not read the fitted $E$ as a precise entropy-rate estimate.
- **The predicted surface is well identified.** Inside the grid the prediction is within 0.001 nats of the truth. At 2.5 times the largest model and 3.3 times the largest token budget, it is off by 0.03 nats (3 percent of perplexity), and the bootstrap interval covers the true value.
- **Derived planning quantities are usable.** The token budget to reach a target loss (2.8B against a true 2.9B) and the compute-optimal split (23.2M parameters at 33 tokens per parameter, against a true 24.3M at 30) are close enough to plan the next run with.

In the same experiment, a narrower grid of 12 runs (3M to 30M parameters, 100M to 1B tokens) fitted the runs just as well but missed the 100M-parameter, 10B-token point by 0.06 nats at 0.5 percent noise and by 0.16 nats at 1 percent noise. That is the practical argument for spreading the grid.

---

## 11. Pitfalls checklist

- **No shift, or the wrong shift.** Targets must be the inputs shifted left by one. Symptom: loss collapses toward 0.
- **Non-causal attention.** If position $t$ can attend to position $t+1$, the model reads the answer. Same symptom.
- **Padding counted as tokens.** Set padded targets to `-100` and divide by the number of real tokens.
- **Averaging perplexities.** Average the NLL with token weights, then exponentiate once.
- **Dropout during evaluation.** Use `model.eval()` and restore `model.train()` afterwards.
- **Random validation windows.** Use a fixed validation set so curves are comparable across steps and runs.
- **Exponentiating a smoothed or regularized loss.** Label smoothing and z-loss change the loss; compute perplexity from plain NLL.
- **Comparing across tokenizers or validation sets.** Per-token perplexity is only comparable with the same tokenizer and the same data; otherwise use bits per byte.
- **Mixing units.** PyTorch losses are in nats. A loss in bits must be exponentiated with base 2.
- **Computing the loss in bf16.** Cast logits to fp32 before `F.cross_entropy`.
- **Reading single-batch train loss as signal.** Smooth it, and make decisions on validation perplexity.
- **Context mismatch.** Report the context length and stride used for evaluation; perplexity depends on how much context each prediction gets.
- **Train/validation leakage.** Deduplicate documents across the split before trusting validation perplexity.

---

## 12. Summary

- **Cross-entropy** is the average surprisal a model $q$ assigns to data from $p$. It equals the entropy of the data plus the KL divergence from $p$ to $q$, so minimizing it pulls the model toward the data distribution and its minimum is the data's entropy.
- **The transformer LM loss** is cross-entropy with one-hot next-token targets: the mean of minus the log-probability of each actual next token, computed from logits by `F.cross_entropy` over the shifted targets. Its gradient with respect to the logits is predicted distribution minus one-hot target.
- **Perplexity** is the exponential of that mean loss in nats. It is the effective number of equally likely next tokens the model is choosing between. It starts near the vocabulary size at initialization, can never go below the exponential of the data's entropy rate, and changes multiplicatively: a drop of $\Delta$ nats divides perplexity by $e^{\Delta}$.
- **The training loop** lowers perplexity by repeatedly estimating the gradient of the mean cross-entropy on a batch and stepping against it with AdamW, under a warmup and cosine learning-rate schedule, with gradient clipping, accumulation, and bf16 autocast. Validation perplexity on fixed held-out tokens, computed with token-weighted averaging in eval mode, is the number to track and to select checkpoints by.
- **Perplexity is tokenizer-specific.** Compare models with different tokenizers in bits per byte.
- **The floor belongs to the corpus.** The entropy rate measures how predictable the data source is. Data and tokenizer choices move it; model choices do not. Models can only bound it from above, and it differs widely between corpora: at the same model size, TinyStories needs about a third of the bits per byte that OpenWebText does.
- **Scaling laws** predict final loss from parameters and tokens as a floor plus two power-law terms. The form and the roughly 20 tokens per parameter transfer between setups; the constants do not. Fit them to a spread of your own small runs, trust the predicted surface rather than the individual constants, and extrapolate only a few times beyond your largest run.

---

## 13. References

1. C. E. Shannon, "A Mathematical Theory of Communication," *Bell System Technical Journal*, 1948. Entropy, cross-entropy, and the source coding theorem.
2. F. Jelinek, R. L. Mercer, L. R. Bahl, and J. K. Baker, "Perplexity — a measure of the difficulty of speech recognition tasks," *Journal of the Acoustical Society of America*, 1977. The origin of perplexity as a language-model metric.
3. T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006. Chapters 2 and 4 cover the KL decomposition and entropy rates.
4. Y. Bengio, R. Ducharme, P. Vincent, and C. Jauvin, "A Neural Probabilistic Language Model," *Journal of Machine Learning Research*, 2003.
5. A. Radford et al., "Language Models are Unsupervised Multitask Learners," OpenAI, 2019. GPT-2 architecture and initialization.
6. J. Kaplan et al., "Scaling Laws for Neural Language Models," 2020. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361).
7. J. Hoffmann et al., "Training Compute-Optimal Large Language Models," 2022. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).
8. L. Gao et al., "The Pile: An 800GB Dataset of Diverse Text for Language Modeling," 2020. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027). Bits per byte as a tokenizer-independent metric.
9. I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). AdamW.
10. Hugging Face, "Perplexity of fixed-length models." [huggingface.co/docs/transformers/perplexity](https://huggingface.co/docs/transformers/perplexity). Sliding-window evaluation.
11. A. Karpathy, nanoGPT. [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT). The reference implementation style followed in §7.7.
12. T. Besiroglu, E. Erdil, M. Barnett, and J. You, "Chinchilla Scaling: A replication attempt," 2024. [arXiv:2404.10102](https://arxiv.org/abs/2404.10102). The Epoch AI refit in §10.2.
13. T. Pearce and J. Song, "Reconciling Kaplan and Chinchilla Scaling Laws," 2024. Parameter counting and small-scale effects behind the two papers' different conclusions.
14. N. Muennighoff et al., "Scaling Data-Constrained Language Models," NeurIPS 2023. [arXiv:2305.16264](https://arxiv.org/abs/2305.16264). The value of repeated epochs.
15. S. Biderman et al., "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling," ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
16. R. Eldan and Y. Li, "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?" 2023. [arXiv:2305.07759](https://arxiv.org/abs/2305.07759).
17. C. E. Shannon, "Prediction and Entropy of Printed English," *Bell System Technical Journal*, 1951. The human-prediction estimate of English entropy in §5.8.
18. G. Delétang et al., "Language Modeling Is Compression," ICLR 2024. [arXiv:2309.10668](https://arxiv.org/abs/2309.10668). Language models as lossless compressors via arithmetic coding.
19. A. Karpathy, llama2.c. [github.com/karpathy/llama2.c](https://github.com/karpathy/llama2.c). The TinyStories models and validation losses in §5.8.
