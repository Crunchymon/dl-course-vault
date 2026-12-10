# Section B practice: derivations

Thirteen derivations of the kind Section B can ask ("derivation" and "loss derivation" are listed formats in the syllabus sheet). The portal has never asked one, so these were written from the topic tree. Each has a step-by-step solution; write your own first, then compare.

Ordered by priority: post-Mid-Sem units first.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

Notation: `⊙` is element-wise product, `ᵀ` is transpose, `σ` is the sigmoid unless stated otherwise.

| # | Derivation | Unit |
|---|---|---|
| D1 | Why gradients vanish or explode through time in an RNN | 5 |
| D2 | Why the LSTM cell state keeps the gradient alive | 5 |
| D3 | Why attention scores are divided by √d_k | 6 |
| D4 | Autoencoder reconstruction loss and the sparse penalty | 8 |
| D5 | The VAE loss (outline) | 8 |
| D6 | Backpropagation through a two-layer network | 1 |
| D7 | Derivatives of sigmoid and tanh | 1 |
| D8 | Softmax with cross-entropy gives ŷ − y | 1 |
| D9 | MSE and cross-entropy from maximum likelihood | 1 |
| D10 | Momentum as a weighted average, and Adam's bias correction | 2 |
| D11 | L2 regularisation is weight decay; why L1 gives zeros | 3 |
| D12 | Xavier and He initialisation | 3 |
| D13 | Convolution output size and receptive field | 4 |

---

## D1: Why gradients vanish or explode through time in an RNN

An RNN has `h_t = tanh(W x_t + U h_(t−1) + b)` and a loss `L` computed from the last state `h_T`. Derive `∂L/∂h_k` for an earlier step `k`, and show when it vanishes or explodes.

<details><summary>Solution</summary>

**One step.** Let `a_t = W x_t + U h_(t−1) + b`, so `h_t = tanh(a_t)`. By the chain rule

```
∂h_t/∂h_(t−1) = diag(1 − h_t²) · U
```

because `tanh'(a) = 1 − tanh²(a)` and `∂a_t/∂h_(t−1) = U`.

**Many steps.** Going from step `T` back to step `k` multiplies one such factor per step:

```
∂h_T/∂h_k = ∏ (t = k+1 … T)  diag(1 − h_t²) · U
∂L/∂h_k   = (∂h_T/∂h_k)ᵀ · ∂L/∂h_T
```

**Scalar case.** With one hidden unit, each factor is the number `u·(1 − h_t²)`, and `0 < 1 − h_t² ≤ 1`.

- If `|u·(1 − h_t²)| < 1` at every step, the product shrinks geometrically with `T − k`: the gradient **vanishes**. Example: factor 0.5 over 20 steps gives 0.5²⁰ ≈ 10⁻⁶.
- If `|u|` is large enough that the factor exceeds 1, the product grows geometrically: the gradient **explodes**. Example: factor 1.5 over 20 steps gives about 3,300.

**In general** the same holds with the largest singular value of `U` in place of `|u|`.

**Consequences.** A vanishing gradient means the weights get almost no signal about words far back, so long-term dependencies are not learned. An exploding gradient makes training unstable and is fixed by gradient clipping. Vanishing is fixed by gating (D2).

**The weight gradient** sums a contribution from every step, since the same `U` is used at each one: `∂L/∂U = Σ_t (∂L/∂a_t) · h_(t−1)ᵀ`. This is backpropagation through time.

</details>

---

## D2: Why the LSTM cell state keeps the gradient alive

The LSTM cell state is `c_t = f_t ⊙ c_(t−1) + i_t ⊙ g_t`. Derive `∂c_T/∂c_k` along the cell-state path and compare it with D1.

<details><summary>Solution</summary>

**One step.** Treat the gates as given (this is the direct path; the gates also depend on `h_(t−1)`, which adds smaller indirect terms). Then

```
∂c_t/∂c_(t−1) = diag(f_t)
```

The update is an addition, so there is no weight matrix and no squashing function on this path.

**Many steps.**

```
∂c_T/∂c_k = ∏ (t = k+1 … T) diag(f_t)
```

**Comparison with the RNN.**

| | Factor per step | Controlled by |
|---|---|---|
| RNN | `diag(1 − h_t²) · U` | A fixed weight matrix and a tanh derivative that is at most 1 |
| LSTM | `diag(f_t)` | The forget gate, a value in (0, 1) chosen per step and per unit |

When the network needs to remember, it learns `f_t ≈ 1`, and the product stays near 1 over many steps: the gradient passes through almost unchanged. With `f_t = 0.99` over 50 steps the product is about 0.61; an RNN factor of 0.5 over 50 steps is about 10⁻¹⁵.

**Limits.** The product can still shrink when `f_t` is small (the network chose to forget). And the LSTM does not prevent exploding gradients through the other paths, so clipping is still used.

</details>

---

## D3: Why attention scores are divided by √d_k

Scaled dot-product attention is `softmax(QKᵀ / √d_k) V`. Assume the components of a query `q` and a key `k` are independent with mean 0 and variance 1. Derive the variance of `q·k` and explain the scaling.

<details><summary>Solution</summary>

**Mean.** `q·k = Σ (i = 1 … d_k) q_i k_i`. Each term has mean `E[q_i]·E[k_i] = 0`, so the sum has mean 0.

**Variance of one term.** Since `q_i` and `k_i` are independent with mean 0:

```
Var(q_i k_i) = E[q_i² k_i²] − 0 = E[q_i²]·E[k_i²] = 1 · 1 = 1
```

**Variance of the sum.** The `d_k` terms are independent, so variances add:

```
Var(q·k) = d_k        standard deviation = √d_k
```

**Why this is a problem.** With `d_k = 64` typical scores are about ±8; with `d_k = 512`, about ±23. Scores that far apart put the softmax in its saturated region: one weight is nearly 1, the rest nearly 0. The softmax gradient involves `p_i(1 − p_i)` and `p_i p_j`, which are nearly 0 there, so learning stalls.

**The fix.** Dividing by `√d_k` gives

```
Var(q·k / √d_k) = d_k / d_k = 1
```

so the scores have unit variance whatever the dimension, and the softmax stays in a range with useful gradients.

</details>

---

## D4: Autoencoder reconstruction loss and the sparse penalty

An autoencoder has encoder `z = f(x)` and decoder `x̂ = g(z)`. (a) Derive the mean-squared-error reconstruction loss from a probabilistic assumption. (b) State the loss for binary inputs. (c) Write the sparse autoencoder loss and explain each term.

<details><summary>Solution</summary>

**(a) Real-valued inputs.** Assume each input equals its reconstruction plus Gaussian noise: `x = x̂ + ε`, `ε ~ N(0, σ²I)`. Then

```
p(x | z) ∝ exp( −‖x − x̂‖² / (2σ²) )
−log p(x | z) = ‖x − x̂‖² / (2σ²) + constant
```

Maximising the likelihood over the dataset is minimising the squared error. Dropping constants and averaging over `N` samples:

```
L_rec = (1/N) Σ_n ‖x⁽ⁿ⁾ − g(f(x⁽ⁿ⁾))‖²
```

The target is the input itself, so no labels are needed. Its gradient at the output is `∂L/∂x̂ = (2/N)(x̂ − x)`, which is then backpropagated through the decoder and the encoder as in D6.

**(b) Binary inputs** (pixels in [0, 1] with a sigmoid output). Assume each pixel is Bernoulli with probability `x̂_j`. The negative log-likelihood is binary cross-entropy:

```
L_rec = −Σ_j [ x_j log x̂_j + (1 − x_j) log(1 − x̂_j) ]
```

**(c) Sparse autoencoder.** Add a penalty on the code so that only a few units are active for any input:

```
L = L_rec + λ Σ_j |z_j|                        (L1 form)
L = L_rec + β Σ_j KL(ρ ‖ ρ̂_j)                  (KL form)
KL(ρ ‖ ρ̂_j) = ρ log(ρ/ρ̂_j) + (1 − ρ) log((1 − ρ)/(1 − ρ̂_j))
```

- `L_rec` makes the code keep the information needed to rebuild the input.
- The penalty makes most code units stay near zero. `ρ` is the target average activation (for example 0.05) and `ρ̂_j` is unit `j`'s actual average over the batch; the KL term is zero when they match.
- `λ` or `β` sets the trade-off.

**Why it matters.** An undercomplete autoencoder avoids copying its input by having a narrow bottleneck. A sparse autoencoder can have a code as wide as the input, or wider, because the penalty, not the width, stops it learning the identity.

</details>

---

## D5: The VAE loss (outline)

The revised syllabus keeps the VAE at a basic level, so know the result and the three steps.

(a) Show that `log p(x) ≥ E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))`. (b) Derive the KL term for one latent dimension with `q = N(μ, σ²)` and `p = N(0, 1)`. (c) Explain the reparameterisation trick.

<details><summary>Solution</summary>

**(a) The bound.** Introduce the encoder's distribution `q(z|x)` and use Jensen's inequality (log of an average ≥ average of the log):

```
log p(x) = log ∫ p(x|z) p(z) dz
         = log E_q[ p(x|z) p(z) / q(z|x) ]
         ≥ E_q[ log p(x|z) ] + E_q[ log p(z) − log q(z|x) ]
         = E_q[ log p(x|z) ] − KL( q(z|x) ‖ p(z) )
```

The loss is the negative of this bound:

```
L = reconstruction loss + KL( q(z|x) ‖ p(z) )
```

The first term is the autoencoder loss of D4. The second pulls every input's latent distribution towards the prior, which makes the latent space continuous so that sampling `z ~ N(0, I)` and decoding gives new data.

**(b) The KL term.** With `z ~ N(μ, σ²)`:

```
log q(z) = −½ log(2πσ²) − (z − μ)² / (2σ²)
log p(z) = −½ log(2π)   − z² / 2

KL = E_q[ log q(z) − log p(z) ]
   = −½ log σ² − E[(z − μ)²]/(2σ²) + E[z²]/2
   = −½ log σ² − ½ + ½(μ² + σ²)
   = ½ ( μ² + σ² − log σ² − 1 )
```

using `E[(z − μ)²] = σ²` and `E[z²] = μ² + σ²`. For several dimensions, sum over them. It is zero exactly when `μ = 0` and `σ = 1`.

**(c) Reparameterisation.** Sampling `z ~ N(μ, σ²)` directly is a random operation, and gradients cannot pass through it to `μ` and `σ`. Write the same sample as

```
z = μ + σ · ε,     ε ~ N(0, 1)
```

The randomness now sits in `ε`, which has no parameters. `z` is an ordinary differentiable function of `μ` and `σ`: `∂z/∂μ = 1`, `∂z/∂σ = ε`. Backpropagation reaches the encoder.

</details>

---

## D6: Backpropagation through a two-layer network

A network has `z₁ = W₁x + b₁`, `a₁ = σ(z₁)`, `ŷ = z₂ = W₂a₁ + b₂` (linear output) and loss `L = ½‖ŷ − y‖²`. Derive the gradients for all four parameters.

<details><summary>Solution</summary>

Work backwards, naming the gradient at each pre-activation `δ`.

**Output layer.**

```
δ₂ = ∂L/∂z₂ = ŷ − y
∂L/∂W₂ = δ₂ a₁ᵀ
∂L/∂b₂ = δ₂
```

`z₂ = W₂a₁ + b₂`, so each weight's gradient is the error at its output times the activation at its input.

**Back to the hidden layer.** `z₂` depends on `a₁` through `W₂`, and `a₁` depends on `z₁` through the sigmoid:

```
∂L/∂a₁ = W₂ᵀ δ₂
δ₁ = ∂L/∂z₁ = (W₂ᵀ δ₂) ⊙ σ'(z₁) = (W₂ᵀ δ₂) ⊙ a₁ ⊙ (1 − a₁)
```

**Hidden layer.**

```
∂L/∂W₁ = δ₁ xᵀ
∂L/∂b₁ = δ₁
```

**Pattern to remember.** For any layer `l`:

```
δ_l = (W_(l+1)ᵀ δ_(l+1)) ⊙ activation'(z_l)
∂L/∂W_l = δ_l · (input to layer l)ᵀ
∂L/∂b_l = δ_l
```

**Shape check.** If `x` has 3 values, the hidden layer 4 and the output 2: `δ₂` is 2, `∂L/∂W₂` is 2×4, `W₂ᵀδ₂` is 4, `δ₁` is 4, `∂L/∂W₁` is 4×3. Every gradient has the shape of its parameter.

The update is then `W ← W − η · ∂L/∂W` for each parameter.

</details>

---

## D7: Derivatives of sigmoid and tanh

Derive `σ'(z)` and `tanh'(z)`, and state the maximum of each.

<details><summary>Solution</summary>

**Sigmoid.** `σ(z) = 1/(1 + e⁻ᶻ) = (1 + e⁻ᶻ)⁻¹`.

```
σ'(z) = −(1 + e⁻ᶻ)⁻² · (−e⁻ᶻ) = e⁻ᶻ / (1 + e⁻ᶻ)²
      = [1/(1 + e⁻ᶻ)] · [e⁻ᶻ/(1 + e⁻ᶻ)]
      = σ(z) · (1 − σ(z))
```

since `e⁻ᶻ/(1 + e⁻ᶻ) = 1 − 1/(1 + e⁻ᶻ)`. The product `s(1 − s)` is largest at `s = ½`, which is `z = 0`: **maximum 0.25**.

**Tanh.** `tanh(z) = sinh(z)/cosh(z)`. By the quotient rule:

```
tanh'(z) = (cosh² z − sinh² z) / cosh² z = 1 − tanh²(z)
```

Largest at `z = 0`: **maximum 1**.

**Why it matters.** Backpropagation multiplies by one of these per layer. Sigmoid contributes at most 0.25 each time, so ten sigmoid layers scale the gradient by at most 0.25¹⁰ ≈ 10⁻⁶: the vanishing gradient. Tanh is better (up to 1) but still saturates for large `|z|`. ReLU's derivative is exactly 1 for positive inputs.

</details>

---

## D8: Softmax with cross-entropy gives ŷ − y

For logits `z`, `p_k = e^(z_k) / Σ_j e^(z_j)` and `L = −Σ_k y_k log p_k` with a one-hot `y`. Show that `∂L/∂z_i = p_i − y_i`.

<details><summary>Solution</summary>

**Derivative of the softmax.** Take logs first: `log p_k = z_k − log Σ_j e^(z_j)`. Then

```
∂(log p_k)/∂z_i = [k = i] − e^(z_i)/Σ_j e^(z_j) = [k = i] − p_i
```

where `[k = i]` is 1 if `k = i` and 0 otherwise.

**Derivative of the loss.**

```
∂L/∂z_i = −Σ_k y_k · ([k = i] − p_i)
        = −y_i + p_i Σ_k y_k
        = p_i − y_i
```

because the one-hot `y` sums to 1.

**Reading the result.** The gradient at the logits is prediction minus target. For the correct class it is `p − 1` (negative, so the logit is pushed up); for every other class it is `p` (pushed down). There is no extra sigmoid-like factor, so the gradient does not vanish when the prediction is confidently wrong, which is why cross-entropy is used with softmax in place of MSE.

The same result holds for sigmoid with binary cross-entropy: `∂L/∂z = ŷ − y`.

</details>

---

## D9: MSE and cross-entropy from maximum likelihood

Show that (a) minimising MSE is maximum likelihood under Gaussian noise, and (b) minimising binary cross-entropy is maximum likelihood for a Bernoulli output.

<details><summary>Solution</summary>

Maximum likelihood chooses the parameters `θ` that make the observed data most probable. For independent samples the likelihood is a product, so maximise its log, or minimise the negative log-likelihood (NLL).

**(a) Regression.** Assume `y = f(x; θ) + ε` with `ε ~ N(0, σ²)`:

```
p(y | x) = (1/√(2πσ²)) · exp( −(y − f(x))² / (2σ²) )
NLL = Σ_n (y_n − f(x_n))² / (2σ²) + N·½ log(2πσ²)
```

`σ` does not depend on `θ`, so minimising the NLL is minimising `Σ_n (y_n − f(x_n))²`, which is MSE up to a constant factor.

**(b) Binary classification.** The network outputs `ŷ = P(y = 1 | x)`. A Bernoulli variable has

```
p(y | x) = ŷ^y · (1 − ŷ)^(1 − y)
NLL = −Σ_n [ y_n log ŷ_n + (1 − y_n) log(1 − ŷ_n) ]
```

which is binary cross-entropy. With `K` classes and a softmax output the same steps give `−Σ_k y_k log p_k`.

**Related.** Assuming Laplace noise in place of Gaussian gives `Σ |y − f(x)|`, which is MAE. Its heavier tails are why MAE is more robust to outliers.

</details>

---

## D10: Momentum as a weighted average, and Adam's bias correction

(a) Unroll `v_t = β v_(t−1) + (1 − β) g_t` with `v_0 = 0` and show it is a weighted average of past gradients. (b) Show why Adam divides by `1 − βᵗ`.

<details><summary>Solution</summary>

**(a) Unrolling.**

```
v_1 = (1 − β) g_1
v_2 = β(1 − β) g_1 + (1 − β) g_2
v_t = (1 − β) Σ (i = 1 … t) β^(t−i) g_i
```

The gradient from `j` steps ago has weight `(1 − β)βʲ`, which decays geometrically. The average effectively covers about `1/(1 − β)` steps: 10 steps for `β = 0.9`, 1,000 for `β = 0.999`.

**(b) The bias.** The weights sum to

```
(1 − β) Σ (i = 1 … t) β^(t−i) = (1 − β) · (1 − βᵗ)/(1 − β) = 1 − βᵗ
```

which is less than 1. If the gradient has a steady expected value `E[g]`, then `E[v_t] = (1 − βᵗ) · E[g]`: the average is biased towards zero, because it started from `v_0 = 0`. Dividing removes the bias:

```
v̂_t = v_t / (1 − βᵗ)        E[v̂_t] = E[g]
```

**Size of the effect.** At `t = 1` with `β₁ = 0.9`: `m_1 = 0.1·g_1`, corrected `m̂_1 = g_1`. With `β₂ = 0.999`: `v_1 = 0.001·g_1²`, corrected `v̂_1 = g_1²`. So Adam's first step is `η · g_1/(|g_1| + ε) ≈ η` in size, whatever the gradient's scale. As `t` grows, `βᵗ → 0` and the correction disappears.

**Adam in full.**

```
m_t = β₁ m_(t−1) + (1 − β₁) g_t           m̂_t = m_t / (1 − β₁ᵗ)
v_t = β₂ v_(t−1) + (1 − β₂) g_t²          v̂_t = v_t / (1 − β₂ᵗ)
w ← w − η · m̂_t / (√v̂_t + ε)
```

</details>

---

## D11: L2 regularisation is weight decay; why L1 gives zeros

(a) Starting from `L' = L + (λ/2)‖w‖²`, derive the gradient-descent update and show it shrinks the weights. (b) Do the same for L1 and explain why it produces weights that are exactly zero.

<details><summary>Solution</summary>

**(a) L2.**

```
∇L' = ∇L + λw
w ← w − η(∇L + λw) = (1 − ηλ)·w − η∇L
```

Before the usual gradient step, every weight is multiplied by `(1 − ηλ)`, a number just below 1. That is weight decay. The pull is proportional to the weight, so large weights shrink fast and small ones slowly: weights become small but rarely exactly zero.

**(b) L1.** `L' = L + λ Σ|w_i|`, and `d|w|/dw = sign(w)`:

```
w ← w − η∇L − ηλ·sign(w)
```

The pull towards zero has constant size `ηλ` whatever the weight's size. A weight whose loss gradient is weaker than `λ` is pushed all the way to zero and held there, which gives a sparse model and acts as feature selection.

**Note on Adam.** With plain SGD, adding `(λ/2)‖w‖²` to the loss and decaying the weights directly are the same thing. With Adam they are not, because the `λw` term would be divided by `√v̂` like the rest of the gradient. AdamW applies the decay outside the adaptive step: `w ← w − η·m̂/(√v̂ + ε) − ηλw`.

</details>

---

## D12: Xavier and He initialisation

A neuron computes `z = Σ (i = 1 … n) w_i x_i`, with weights and inputs independent and the weights zero-mean. Derive the weight variance that keeps the signal's variance constant from layer to layer, for (a) tanh or linear units and (b) ReLU.

<details><summary>Solution</summary>

**General step.** Each term has mean 0 (because `E[w_i] = 0`) and variance `Var(w)·E[x²]`. The `n` terms are independent, so

```
Var(z) = n · Var(w) · E[x²]
```

**(a) Tanh or linear (Xavier).** Near zero, tanh is approximately the identity, and its inputs are zero-mean, so `E[x²] = Var(x)`:

```
Var(z) = n_in · Var(w) · Var(x)
```

Keeping `Var(z) = Var(x)` needs `Var(w) = 1/n_in`. The same argument on the backward pass, for the gradients, needs `Var(w) = 1/n_out`. Xavier takes the compromise:

```
Var(w) = 2 / (n_in + n_out)
```

**(b) ReLU (He).** Now `x = max(0, z_prev)`. If `z_prev` is symmetric about zero, half of its values are set to zero, so

```
E[x²] = ½ · Var(z_prev)
Var(z) = n_in · Var(w) · ½ · Var(z_prev)
```

Keeping the variance constant needs

```
Var(w) = 2 / n_in
```

which is twice the Xavier forward value, making up for the half ReLU removes.

**Why it matters.** Over `L` layers the variance is multiplied by `n·Var(w)·(factor)` each time. If that product is below 1 the activations and gradients vanish; above 1 they explode. Zero or constant initialisation fails for a different reason: every neuron in a layer computes the same output and gets the same gradient, so they never become different (the symmetry problem).

</details>

---

## D13: Convolution output size and receptive field

(a) Derive the output size of a convolution with input `N`, kernel `K`, padding `P` and stride `S`. (b) Derive the receptive field of stacked layers.

<details><summary>Solution</summary>

**(a) Output size.** After padding, the input has length `N + 2P`. The kernel's left edge starts at position 0 and moves `S` at a time. At step `j` it covers positions `jS` to `jS + K − 1`, which must stay inside the padded input:

```
jS + K − 1 ≤ N + 2P − 1    ⟹    j ≤ (N + 2P − K)/S
```

`j` runs from 0 up to the largest whole number allowed, so the number of positions is

```
O = ⌊(N + 2P − K)/S⌋ + 1
```

Examples: `N = 32, K = 5, P = 0, S = 1` gives 28. `N = 32, K = 3, P = 1, S = 1` gives 32 ("same" padding is `P = (K − 1)/2`). Pooling uses the same formula.

**(b) Receptive field.** Let `r_l` be how many input pixels one unit of layer `l` sees, and `j_l` the distance in input pixels between neighbouring units of layer `l`. Start with `r_0 = 1`, `j_0 = 1`. A layer with kernel `K_l` and stride `S_l` spans `K_l` units of the layer below, which are `j_(l−1)` pixels apart, so it adds `(K_l − 1)·j_(l−1)` pixels:

```
r_l = r_(l−1) + (K_l − 1) · j_(l−1)
j_l = j_(l−1) · S_l
```

Examples: three 3×3 convolutions with stride 1 give `1 → 3 → 5 → 7`, the same receptive field as one 7×7 layer with fewer parameters (27C² against 49C²) and three non-linearities. A 3×3 convolution, a 2×2 pool with stride 2, then another 3×3 convolution give `3 → 4 → 8`.

</details>
