# Coding practice: new questions for the End Sem coding paper

Ten questions written in the portal's Newton Box style (a short scenario, the formulas, a task list, a syntax toolbox with decoys, examples). They cover the topics the syllabus sheet lists for coding that have few or no portal questions: attention calculations, transformer fine-tuning and autoencoder losses, plus one each for LSTMs and transfer learning. P4 (ViT) and P6 (VAE) go beyond what the revised syllabus lists for coding; do them last.

These are not portal questions. They were written to match the course's style, and every solution below was run in PyTorch and checked against the examples.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

| # | Question | Topic | Coding-paper rank |
|---|---|---|---|
| P1 | Scaled dot-product self-attention | Self-attention | 2 |
| P2 | Multi-head attention with a causal mask | Transformer layers | 2 |
| P3 | Sinusoidal positional encoding | Positional encoding | 2 |
| P10 | Fine-tune a pretrained transformer encoder | Transformer fine-tuning | 3 |
| P5 | Denoising autoencoder | Autoencoder losses | 4 |
| P7 | One LSTM step and a bidirectional classifier | LSTM | 1 |
| P9 | Freeze, swap the head, two learning rates | Transfer learning | 5 |
| P8 | Luong and Bahdanau attention with padding | Attention | 2 |
| P6 | VAE reparameterisation and loss | VAE (theory only in the revised syllabus) | low |
| P4 | ViT patch embedding | ViT (theory only in the revised syllabus) | low |

All questions assume:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

## P1: Review Summariser: Scaled Dot-Product Self-Attention

**Difficulty:** Medium · **Topic:** Self-attention

A team in Pune is building a summariser for product reviews. Before any Transformer layer can be used, they need the core operation: every word looks at every other word and takes a weighted mix of them.

```
scores  = Q · Kᵀ / sqrt(d_k)            shape [batch, T, T]
weights = softmax(scores, last dim)      each row sums to 1
output  = weights · V                    shape [batch, T, d]
```

Reviews in a batch are padded to the same length, and no word may attend to a `[PAD]` position.

**Task**

- Complete `scaled_dot_product_attention(q, k, v, mask=None)`. It returns `(output, weights)`. Where `mask == 0`, the score must be replaced so that the weight becomes exactly 0.
- Complete the class `SelfAttention(d_model)` with three bias-free linear layers named `W_q`, `W_k`, `W_v`. Its `forward(x, pad_mask=None)` takes `x` of shape `[batch, T, d_model]` and `pad_mask` of shape `[batch, T]` (1 for real tokens, 0 for pads) and returns `(output, weights)`.

**Syntax toolbox** (not in order; some are decoys)

- `k.transpose(-2, -1)`, `k.transpose(0, 1)`
- `math.sqrt(d_k)`, `d_k ** 2`
- `scores.masked_fill(mask == 0, float("-inf"))`, `scores.masked_fill(mask == 0, 0.0)`
- `torch.softmax(scores, dim=-1)`, `torch.softmax(scores, dim=0)`
- `pad_mask.unsqueeze(1)`, `pad_mask.unsqueeze(-1)`
- `nn.Linear(d_model, d_model, bias=False)`

**Example 1**

```
Input:  q = k = v = [[1, 0, 1, 0], [0, 2, 0, 2]]   (one sentence, two tokens, d_k = 4)
Output: weights = [[0.7311, 0.2689], [0.0180, 0.9820]]
        output  = [[0.7311, 0.5379, 0.7311, 0.5379], [0.0180, 1.9640, 0.0180, 1.9640]]
Explanation: QKᵀ = [[2, 0], [0, 8]]; divided by sqrt(4) = 2 gives [[1, 0], [0, 4]]; softmax of each row.
```

**Example 2**

```
Input:  x of shape [2, 5, 8], pad_mask = [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
Output: output shape [2, 5, 8], weights shape [2, 5, 5]; weights[0, :, 3:] are all exactly 0; every row sums to 1
```

<details><summary>Solution</summary>

```python
def scaled_dot_product_attention(q, k, v, mask=None):
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, pad_mask=None):
        mask = None if pad_mask is None else pad_mask.unsqueeze(1)   # [batch, 1, T]
        return scaled_dot_product_attention(self.W_q(x), self.W_k(x), self.W_v(x), mask)
```

**Why the decoys are wrong**

- Filling with `0.0` leaves the pad a positive weight, because `exp(0) = 1`. Only `-inf` gives a weight of exactly 0.
- `pad_mask.unsqueeze(-1)` has shape `[batch, T, 1]`, which would blank out whole rows (queries) instead of columns (keys) and produce NaN rows.
- The softmax runs over the last dimension, which is the keys, so each query's weights sum to 1.

</details>

---

## P2: Autocomplete: Multi-Head Attention with a Causal Mask

**Difficulty:** Hard · **Topic:** Multi-head attention, masked self-attention

A keyboard app in Hyderabad predicts the next word as the user types. Word `t` must not see words after it, so the attention needs a **causal mask**. The team also wants several heads, so different heads can track different relations.

```
split:   [batch, T, d_model]  ->  [batch, n_heads, T, d_head]      d_head = d_model / n_heads
scores:  Q · Kᵀ / sqrt(d_head)                                      [batch, n_heads, T, T]
merge:   [batch, n_heads, T, d_head]  ->  [batch, T, d_model]  ->  output Linear
```

**Task**

- Complete `causal_mask(T)`: a `[T, T]` tensor with 1 where attention is allowed (the position itself and everything before it) and 0 elsewhere.
- Complete `mha_param_count(d_model)`: the number of parameters in the block (four `Linear(d_model, d_model)` layers with bias).
- Complete the class `MultiHeadSelfAttention(d_model, n_heads)` with layers named `q`, `k`, `v`, `out`. Its `forward(x, causal=False)` returns `(output, weights)` with `weights` of shape `[batch, n_heads, T, T]`.

**Syntax toolbox** (not in order; some are decoys)

- `torch.tril(torch.ones(T, T))`, `torch.triu(torch.ones(T, T))`
- `t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)`
- `t.view(B, self.n_heads, T, self.d_head)`
- `math.sqrt(self.d_head)`, `math.sqrt(d_model)`
- `y.transpose(1, 2).reshape(B, T, D)`
- `scores.masked_fill(causal_mask(T) == 0, float("-inf"))`

**Example 1**

```
Input:  causal_mask(3)
Output: [[1, 0, 0],
         [1, 1, 0],
         [1, 1, 1]]
```

**Example 2**

```
Input:  mha_param_count(16), mha_param_count(512)
Output: 1088, 1050624
Explanation: 4 x (16 x 16 + 16) = 1088. The count does not depend on the number of heads.
```

**Example 3**

```
Input:  x of shape [2, 6, 16], n_heads = 4, causal = True
Output: output shape [2, 6, 16], weights shape [2, 4, 6, 6]; row 0 of every head is [1, 0, 0, 0, 0, 0]
Explanation: the first word can only attend to itself.
```

<details><summary>Solution</summary>

```python
def causal_mask(T):
    return torch.tril(torch.ones(T, T))


def mha_param_count(d_model):
    return 4 * (d_model * d_model + d_model)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def split(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x, causal=False):
        B, T, D = x.shape
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        if causal:
            scores = scores.masked_fill(causal_mask(T) == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        y = (weights @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y), weights
```

**Why the decoys are wrong**

- `torch.triu` keeps the future and hides the past.
- `t.view(B, self.n_heads, T, self.d_head)` has the right shape but scrambles the data: the tensor is laid out as `[B, T, heads, d_head]`, so it must be viewed that way and then transposed.
- Each head works in `d_head` dimensions, so the scale is `sqrt(d_head)`.

**A test worth knowing:** change only the last token of the input. With the causal mask, the outputs at all earlier positions must stay the same.

</details>

---

## P3: Word Order: Sinusoidal Positional Encoding

**Difficulty:** Easy · **Topic:** Positional encoding

Self-attention gives the same result for "dog bites man" and "man bites dog" unless position is added to the embeddings. The original Transformer adds a fixed pattern:

```
PE[pos, 2i]     = sin(pos / 10000^(2i / d_model))
PE[pos, 2i + 1] = cos(pos / 10000^(2i / d_model))
```

**Task**

- Complete `positional_encoding(max_len, d_model)`, returning a `[max_len, d_model]` tensor. `d_model` is even.

**Syntax toolbox** (not in order; some are decoys)

- `torch.arange(max_len).unsqueeze(1).float()`
- `torch.arange(0, d_model, 2).float()`
- `torch.exp(... * (-math.log(10000.0) / d_model))`
- `pe[:, 0::2] = torch.sin(pos * div)`, `pe[:, 1::2] = torch.cos(pos * div)`
- `pe[0::2, :] = torch.sin(pos * div)`

**Example**

```
Input:  positional_encoding(3, 4)
Output: [[0.0000,  1.0000, 0.0000, 1.0000],
         [0.8415,  0.5403, 0.0100, 1.0000],
         [0.9093, -0.4161, 0.0200, 0.9998]]
Explanation: row 1 is [sin(1), cos(1), sin(1/100), cos(1/100)]. Position 0 is always [0, 1, 0, 1, ...].
```

<details><summary>Solution</summary>

```python
def positional_encoding(max_len, d_model):
    pos = torch.arange(max_len).unsqueeze(1).float()                 # [max_len, 1]
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
```

`div` is `1 / 10000^(2i / d_model)` written with `exp` and `log`. The even columns get sine and the odd columns cosine; slicing rows (`pe[0::2, :]`) would be wrong.

The encoding is **added** to the token embeddings (`x = emb + pe[:T]`), it has no learnable parameters, and it works for any length up to `max_len`. BERT and ViT use a learned `nn.Embedding` / `nn.Parameter` for positions instead.

</details>

---

## P4: Leaf Scanner: ViT Patch Embedding

**Difficulty:** Medium · **Topic:** Vision Transformers

An agri-tech startup in Nashik classifies leaf photos with a Vision Transformer. A ViT cuts the image into square patches, turns each patch into a vector, puts a learnable `[CLS]` vector in front, adds a learnable position embedding, and then runs an ordinary Transformer encoder. The class is read from the `[CLS]` position.

```
patches = (img_size / patch_size)²
tokens  = patches + 1                      (the [CLS] token)
x       = [CLS ; patch vectors] + pos_embed        shape [batch, tokens, dim]
logits  = Linear(encoder(x)[:, 0])
```

**Task**

- Complete `num_tokens(img_size, patch_size)`.
- Complete `patch_embed_params(patch_size, in_ch, dim)`: parameters of the patch projection.
- Complete the class `PatchEmbedding(img_size, patch_size, in_ch, dim)` with `proj`, `cls_token` (shape `[1, 1, dim]`) and `pos_embed` (shape `[1, tokens, dim]`). Its `forward(x)` takes `[batch, in_ch, H, W]` and returns `[batch, tokens, dim]`.
- Complete the class `MiniViT(img_size, patch_size, in_ch, dim, n_heads, n_layers, n_classes)` with `embed`, `encoder` (feed-forward size `4 * dim`, `gelu`, `dropout=0.0`, `batch_first=True`) and `head`.

**Syntax toolbox** (not in order; some are decoys)

- `nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)`
- `nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=1)`
- `nn.Parameter(torch.zeros(1, 1, dim))`
- `self.proj(x).flatten(2).transpose(1, 2)`, `self.proj(x).flatten(1)`
- `self.cls_token.expand(x.shape[0], -1, -1)`
- `torch.cat([cls, x], dim=1)`, `torch.cat([cls, x], dim=2)`
- `x[:, 0]`, `x.mean(dim=0)`
- `nn.TransformerEncoderLayer(...)`, `nn.TransformerEncoder(layer, num_layers=n_layers)`

**Example 1**

```
Input:  num_tokens(224, 16), num_tokens(32, 8)
Output: 197, 17
Explanation: (224 / 16)² = 196 patches plus [CLS]; (32 / 8)² = 16 plus [CLS].
```

**Example 2**

```
Input:  patch_embed_params(16, 3, 768), patch_embed_params(8, 3, 64)
Output: 590592, 12352
Explanation: 16 x 16 x 3 x 768 weights + 768 biases.
```

**Example 3**

```
Input:  images of shape [2, 3, 32, 32], patch 8, dim 64, 10 classes
Output: PatchEmbedding output [2, 17, 64]; MiniViT output [2, 10]
```

<details><summary>Solution</summary>

```python
def num_tokens(img_size, patch_size):
    return (img_size // patch_size) ** 2 + 1


def patch_embed_params(patch_size, in_ch, dim):
    return patch_size * patch_size * in_ch * dim + dim


class PatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_ch, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens(img_size, patch_size), dim))

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)          # [B, dim, h, w] -> [B, h*w, dim]
        cls = self.cls_token.expand(x.shape[0], -1, -1)      # [B, 1, dim]
        return torch.cat([cls, x], dim=1) + self.pos_embed


class MiniViT(nn.Module):
    def __init__(self, img_size, patch_size, in_ch, dim, n_heads, n_layers, n_classes):
        super().__init__()
        self.embed = PatchEmbedding(img_size, patch_size, in_ch, dim)
        layer = nn.TransformerEncoderLayer(dim, n_heads, dim_feedforward=4 * dim, dropout=0.0,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.encoder(self.embed(x))
        return self.head(x[:, 0])
```

A convolution whose kernel size equals its stride looks at each patch exactly once, with no overlap. That is the same as flattening every patch and passing it through one shared `Linear` layer. With `stride=1` the windows would overlap and there would be far too many tokens.

</details>

---

## P5: Old Photo Restorer: A Denoising Autoencoder

**Difficulty:** Medium · **Topic:** Autoencoders

A studio in Kolkata scans old photographs that have grain on them. A **denoising autoencoder** is trained to remove it: the network is shown a noisy image and must rebuild the clean one. The encoder squeezes the image through a small bottleneck, so it cannot simply copy its input.

```
z      = encoder(x)                 in_dim -> hidden -> latent
x_hat  = decoder(z)                 latent -> hidden -> in_dim, values in [0, 1]
loss   = MSE(x_hat, clean x)        the input to the network is the NOISY x
```

**Task**

- Complete the class `AutoEncoder(in_dim, hidden, latent)`. `encoder` is `Linear → ReLU → Linear`; `decoder` is `Linear → ReLU → Linear → Sigmoid`. Its `forward(x)` returns `(reconstruction, z)`.
- Complete `ae_param_count(in_dim, hidden, latent)`.
- Complete `denoising_step(model, optimizer, x, noise_std)`: add Gaussian noise, keep pixels in `[0, 1]`, run one training step and return the loss as a float.

**Syntax toolbox** (not in order; some are decoys)

- `nn.Sequential(...)`, `nn.Linear(...)`, `nn.ReLU()`, `nn.Sigmoid()`, `nn.Softmax(dim=1)`
- `x + noise_std * torch.randn_like(x)`, `.clamp(0.0, 1.0)`
- `F.mse_loss(recon, x)`, `F.mse_loss(recon, noisy)`, `F.cross_entropy(recon, x)`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, `loss.item()`

**Example 1**

```
Input:  ae_param_count(784, 128, 32), ae_param_count(64, 16, 4)
Output: 209968, 2276
Explanation: (784 x 128 + 128) + (128 x 32 + 32) + (32 x 128 + 128) + (128 x 784 + 784).
```

**Example 2**

```
Input:  x of shape [16, 784]
Output: reconstruction shape [16, 784], z shape [16, 32]; the loss falls over repeated steps on the same batch
```

<details><summary>Solution</summary>

```python
class AutoEncoder(nn.Module):
    def __init__(self, in_dim, hidden, latent):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                     nn.Linear(hidden, in_dim), nn.Sigmoid())

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def ae_param_count(in_dim, hidden, latent):
    return ((in_dim * hidden + hidden) + (hidden * latent + latent)
            + (latent * hidden + hidden) + (hidden * in_dim + in_dim))


def denoising_step(model, optimizer, x, noise_std):
    noisy = (x + noise_std * torch.randn_like(x)).clamp(0.0, 1.0)
    optimizer.zero_grad()
    recon, _ = model(noisy)
    loss = F.mse_loss(recon, x)          # target is the CLEAN image
    loss.backward()
    optimizer.step()
    return loss.item()
```

**The one line that decides the marks:** the loss compares the reconstruction with the **clean** `x`. Comparing it with `noisy` trains the network to reproduce the noise. A plain (non-denoising) autoencoder is the same code with `noise_std = 0`.

</details>

---

## P6: Handwriting Generator: VAE Reparameterisation and Loss

**Difficulty:** Hard · **Topic:** Variational autoencoders

A team in Jaipur wants to generate new handwritten digits. A plain autoencoder's latent space has gaps, so sampling from it gives garbage. A **VAE** makes the encoder output a distribution (a mean and a log-variance per latent dimension) and pulls every distribution towards the standard normal.

```
mu, logvar = encoder(x)
z          = mu + exp(0.5 * logvar) * eps          eps ~ N(0, 1)        (reparameterisation trick)
KL         = -0.5 * sum(1 + logvar - mu² - exp(logvar))                per sample, summed over latent dims
loss       = (reconstruction error summed over pixels + KL summed over the batch) / batch size
```

**Task**

- Complete `reparameterize(mu, logvar, eps=None)`. When `eps` is `None`, sample it.
- Complete `kl_divergence(mu, logvar)`, returning one value per sample.
- Complete `vae_loss(recon, x, mu, logvar)` using squared error summed over pixels.
- Complete the class `VAE(in_dim, hidden, latent)` with `enc` (`Linear → ReLU`), `fc_mu`, `fc_logvar` and `dec` (`Linear → ReLU → Linear → Sigmoid`). Its `forward(x)` returns `(reconstruction, mu, logvar)`.

**Syntax toolbox** (not in order; some are decoys)

- `torch.exp(0.5 * logvar)`, `torch.exp(logvar)`, `torch.sqrt(logvar)`
- `torch.randn_like(std)`, `torch.rand_like(std)`
- `mu + std * eps`, `torch.normal(mu, std)`
- `-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)`
- `F.mse_loss(recon, x, reduction="sum")`, `F.mse_loss(recon, x)`

**Example 1**

```
Input:  mu = [[0.5, -1.0]], logvar = [[0.0, -0.5]], eps = [[1.0, -2.0]]
Output: reparameterize -> [[1.5, -2.5576]]
        kl_divergence  -> [0.6783]
Explanation: std = [1, 0.7788]; z = [0.5 + 1, -1 - 2 x 0.7788].
             KL = 0.5 x (0.25) + 0.5 x (1.1065) = 0.125 + 0.5533.
```

**Example 2**

```
Input:  mu = [[0, 0]], logvar = [[0, 0]]
Output: kl_divergence -> [0]
Explanation: the encoder's distribution already is N(0, 1).
```

<details><summary>Solution</summary>

```python
def reparameterize(mu, logvar, eps=None):
    std = torch.exp(0.5 * logvar)
    if eps is None:
        eps = torch.randn_like(std)
    return mu + std * eps


def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def vae_loss(recon, x, mu, logvar):
    rec = F.mse_loss(recon, x, reduction="sum")
    return (rec + kl_divergence(mu, logvar).sum()) / x.shape[0]


class VAE(nn.Module):
    def __init__(self, in_dim, hidden, latent):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.fc_mu = nn.Linear(hidden, latent)
        self.fc_logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                 nn.Linear(hidden, in_dim), nn.Sigmoid())

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = reparameterize(mu, logvar)
        return self.dec(z), mu, logvar
```

**Why the decoys are wrong**

- `logvar` is log σ², so σ = `exp(0.5 * logvar)`. `exp(logvar)` is the variance.
- `eps` must be standard normal (`randn_like`); `rand_like` is uniform on [0, 1).
- `torch.normal(mu, std)` samples the right distribution but no gradient flows back to `mu` and `std` through it. Writing `mu + std * eps` moves the randomness into `eps`, so the path to the encoder is differentiable. That is the whole point of the trick.
- The reconstruction term is summed over pixels so it is on the same scale as the KL term. With the default mean reduction the KL term would dominate.

To generate a new image after training: `model.dec(torch.randn(1, latent))`.

</details>

---

## P7: Ticket Router: One LSTM Step and a Bidirectional Classifier

**Difficulty:** Medium · **Topic:** LSTM

A telecom company in Chennai routes support tickets to one of several teams. You will first compute one LSTM step from the gate equations, then build the classifier.

```
gates       = x · Wᵀ + h · Uᵀ + b            the 4·H values are stacked in PyTorch's order: i, f, g, o
i, f, o     = sigmoid(...)      g = tanh(...)
c_new       = f * c + i * g
h_new       = o * tanh(c_new)
```

**Task**

- Complete `lstm_step(x, h, c, W, U, b)` returning `(h_new, c_new)`. `W` is `[4H, input]`, `U` is `[4H, H]`, `b` is `[4H]`.
- Complete `lstm_param_count(input_size, hidden_size)` for one unidirectional PyTorch `nn.LSTM` layer (PyTorch keeps two bias vectors).
- Complete the class `TicketClassifier(vocab_size, emb_dim, hidden, n_classes)` with `emb` (id 0 is padding), a bidirectional `lstm` with `batch_first=True`, and `fc`. Its `forward(ids)` takes `[batch, T]` and returns `[batch, n_classes]`, using the final hidden state of **both** directions.

**Syntax toolbox** (not in order; some are decoys)

- `gates.chunk(4, dim=-1)`
- `torch.sigmoid(...)`, `torch.tanh(...)`, `torch.relu(...)`
- `nn.Embedding(vocab_size, emb_dim, padding_idx=0)`
- `nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)`
- `nn.Linear(2 * hidden, n_classes)`, `nn.Linear(hidden, n_classes)`
- `torch.cat([h_n[-2], h_n[-1]], dim=1)`, `output[:, 0]`, `h_n[0]`

**Example 1**

```
Input:  scalar cell (H = 1), x = 1, h = 0, c = 1, W = [0, 2, 0.5, 1]ᵀ (rows i, f, g, o), U = 0, b = 0
Output: h_new = 0.5883, c_new = 1.1119
Explanation: i = sigmoid(0) = 0.5, f = sigmoid(2) = 0.8808, g = tanh(0.5) = 0.4621, o = sigmoid(1) = 0.7311.
             c_new = 0.8808 x 1 + 0.5 x 0.4621 = 1.1119;  h_new = 0.7311 x tanh(1.1119) = 0.5883.
```

**Example 2**

```
Input:  lstm_param_count(10, 20)
Output: 2560
Explanation: 4 x (20 x (10 + 20) + 2 x 20).
```

**Example 3**

```
Input:  ids of shape [4, 7], hidden = 16, 3 classes
Output: logits of shape [4, 3]
```

<details><summary>Solution</summary>

```python
def lstm_step(x, h, c, W, U, b):
    gates = x @ W.T + h @ U.T + b
    i, f, g, o = gates.chunk(4, dim=-1)
    i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
    g = torch.tanh(g)
    c_new = f * c + i * g
    h_new = o * torch.tanh(c_new)
    return h_new, c_new


def lstm_param_count(input_size, hidden_size):
    return 4 * (hidden_size * (input_size + hidden_size) + 2 * hidden_size)


class TicketClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids):
        _, (h_n, _) = self.lstm(self.emb(ids))
        return self.fc(torch.cat([h_n[-2], h_n[-1]], dim=1))
```

`lstm_step` gives the same result as `nn.LSTMCell` when called with `cell.weight_ih`, `cell.weight_hh` and `cell.bias_ih + cell.bias_hh`.

For a bidirectional layer, `h_n` has shape `[2, batch, hidden]`: `h_n[-2]` is the forward direction after the last word and `h_n[-1]` is the backward direction after the first word. `output[:, -1]` is not the same thing, because its backward half has only read one word.

</details>

---

## P8: Translator: Luong and Bahdanau Attention with Padding

**Difficulty:** Medium · **Topic:** Encoder-decoder attention

A Hindi-to-English translator in Delhi drops in quality on long sentences, so the decoder is given attention over all encoder outputs. Source sentences in a batch are padded, and padding must get zero weight.

```
Luong (dot):        score_t = query · enc_out_t
Bahdanau (additive): score_t = v · tanh(W_q · query + W_k · enc_out_t)
weights = softmax(scores over the T source positions)
context = sum_t weights_t * enc_out_t
```

**Task**

- Complete `luong_attention(query, enc_out, mask)`. `query` is `[B, 1, H]`, `enc_out` is `[B, T, H]`, `mask` is `[B, T]`. Return `(context [B, H], weights [B, T])`.
- Complete the class `AdditiveAttention(hidden)` with `W_q`, `W_k` and a bias-free `v`. Its `forward(query, enc_out, mask)` returns the same two shapes.

**Syntax toolbox** (not in order; some are decoys)

- `torch.bmm(query, enc_out.transpose(1, 2))`, `torch.bmm(query, enc_out)`
- `mask.unsqueeze(1)`
- `.masked_fill(... == 0, float("-inf"))`
- `torch.softmax(scores, dim=-1)`, `torch.softmax(scores, dim=1)`
- `torch.bmm(weights, enc_out)`, `.squeeze(1)`, `.squeeze(-1)`
- `self.v(torch.tanh(self.W_q(query) + self.W_k(enc_out)))`

**Example 1**

```
Input:  query = [[[2, 1]]], enc_out = [[[1, 0], [0, 1], [1, 1]]], mask = [[1, 1, 1]]
Output: weights = [[0.2447, 0.0900, 0.6652]], context = [[0.9100, 0.7553]]
Explanation: scores = [2, 1, 3]; softmax; context = 0.2447 x [1, 0] + 0.0900 x [0, 1] + 0.6652 x [1, 1].
```

**Example 2**

```
Input:  the same, with mask = [[1, 1, 0]]
Output: weights = [[0.7311, 0.2689, 0.0000]], context = [[0.7311, 0.2689]]
Explanation: the third position is padding, so softmax runs over scores [2, 1] only.
```

<details><summary>Solution</summary>

```python
def luong_attention(query, enc_out, mask):
    scores = torch.bmm(query, enc_out.transpose(1, 2))                 # [B, 1, T]
    scores = scores.masked_fill(mask.unsqueeze(1) == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    context = torch.bmm(weights, enc_out)                              # [B, 1, H]
    return context.squeeze(1), weights.squeeze(1)


class AdditiveAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.W_q = nn.Linear(hidden, hidden)
        self.W_k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, query, enc_out, mask):
        scores = self.v(torch.tanh(self.W_q(query) + self.W_k(enc_out))).squeeze(-1)   # [B, T]
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)
        return context, weights
```

In the additive version the scores come out as `[B, T, 1]`. Squeeze the last dimension **before** the softmax; a softmax over a size-1 dimension returns 1.0 everywhere, which is the bug in bank question 7.1-Q4.

</details>

---

## P9: Crop Disease App: Freeze, Swap the Head, Two Learning Rates

**Difficulty:** Easy · **Topic:** Transfer learning

A farm-advice app in Ludhiana has only 600 labelled leaf photos, so it reuses a network pretrained on a large dataset. The model has blocks `layer1`, `layer2`, a pooling layer and a final `fc` head with 1000 outputs.

**Given**

```python
class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 1000)

    def forward(self, x):
        return self.fc(self.pool(self.layer2(self.layer1(x))).flatten(1))
```

**Task**

- Complete `prepare_for_finetune(model, num_classes, unfreeze_last_block=False)`: freeze everything, replace `fc` with a new head for `num_classes`, and if asked, make `layer2` trainable again.
- Complete `trainable_params(model)`.
- Complete `make_optimizer(model, head_lr, backbone_lr)`: Adam with the head at `head_lr` and `layer2` at `backbone_lr`.

**Syntax toolbox** (not in order; some are decoys)

- `p.requires_grad = False`, `p.grad = None`, `model.eval()`
- `model.fc.in_features`, `model.fc.out_features`
- `nn.Linear(model.fc.in_features, num_classes)`
- `sum(p.numel() for p in model.parameters() if p.requires_grad)`
- `torch.optim.Adam([{"params": ..., "lr": ...}, {"params": ..., "lr": ...}])`

**Example 1**

```
Input:  prepare_for_finetune(TinyBackbone(), 5), then trainable_params
Output: 85
Explanation: only the new head trains: 16 x 5 + 5.
```

**Example 2**

```
Input:  prepare_for_finetune(TinyBackbone(), 5, unfreeze_last_block=True), then trainable_params
Output: 1253
Explanation: layer2 has 8 x 16 x 3 x 3 + 16 = 1168 parameters, plus the 85 in the head.
```

<details><summary>Solution</summary>

```python
def prepare_for_finetune(model, num_classes, unfreeze_last_block=False):
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)     # new layers train by default
    if unfreeze_last_block:
        for p in model.layer2.parameters():
            p.requires_grad = True
    return model


def trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_optimizer(model, head_lr, backbone_lr):
    return torch.optim.Adam([
        {"params": model.fc.parameters(), "lr": head_lr},
        {"params": model.layer2.parameters(), "lr": backbone_lr},
    ])
```

Order matters: freeze first, then replace the head. Replacing first and freezing after would freeze the new head too. `model.eval()` does not freeze anything; it only changes how Dropout and BatchNorm behave. The pretrained block gets the smaller learning rate so its useful features are adjusted gently, while the randomly initialised head needs the larger one.

</details>

---

## P10: Complaint Sorter: Fine-Tune a Pretrained Transformer Encoder

**Difficulty:** Medium · **Topic:** Transformer fine-tuning

A bank in Mumbai wants to sort customer complaints into categories. It already has a transformer encoder pretrained on a large text corpus, so only a small classification head needs to be learned. Complaints are padded to the same length, and padding must not affect the sentence vector.

```
hidden   = encoder(ids, attention_mask)                       [batch, T, dim]
sentence = sum(hidden * mask) / sum(mask)                     masked mean over real tokens, [batch, dim]
logits   = Linear(sentence)                                   [batch, n_classes]
```

**Given**

```python
class PretrainedEncoder(nn.Module):
    def __init__(self, vocab_size=1000, dim=32, n_heads=4, n_layers=2, max_len=64):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, n_heads, 4 * dim, dropout=0.0, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, ids, attention_mask):
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))
        return self.layers(x, src_key_padding_mask=(attention_mask == 0))
```

**Task**

- Complete `mean_pool(hidden, attention_mask)`: the average of the real tokens' vectors only.
- Complete the class `FineTuneClassifier(encoder, n_classes, unfreeze_last_layer=False)`: freeze the whole encoder, optionally make its last encoder layer trainable again, and add `head`. Its `forward(ids, attention_mask)` returns logits.
- Complete `fine_tune_step(model, optimizer, ids, attention_mask, labels)`: one training step, returning the loss as a float.

**Syntax toolbox** (not in order; some are decoys)

- `attention_mask.unsqueeze(-1).float()`, `attention_mask.unsqueeze(1)`
- `(hidden * m).sum(dim=1) / m.sum(dim=1)`, `hidden.mean(dim=1)`
- `p.requires_grad = False`, `self.encoder.eval()`
- `self.encoder.layers.layers[-1].parameters()`, `self.encoder.layers.layers[0].parameters()`
- `nn.Linear(encoder.dim, n_classes)`
- `F.cross_entropy(logits, labels)`, `F.mse_loss(logits, labels)`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`

**Example 1**

```
Input:  hidden = [[[1, 2], [3, 4], [100, 100]]], attention_mask = [[1, 1, 0]]
Output: [[2, 3]]
Explanation: the third position is padding, so only the first two vectors are averaged.
```

**Example 2**

```
Input:  FineTuneClassifier(PretrainedEncoder(), 2), trainable parameters
Output: 66
Explanation: only the head trains: 32 x 2 + 2.
```

**Example 3**

```
Input:  FineTuneClassifier(PretrainedEncoder(), 2, unfreeze_last_layer=True), trainable parameters
Output: 12770
Explanation: one encoder layer has 12,704 parameters (attention 4,224 + feed-forward 8,352 + two LayerNorms 128), plus the 66 in the head.
```

<details><summary>Solution</summary>

```python
def mean_pool(hidden, attention_mask):
    m = attention_mask.unsqueeze(-1).float()          # [batch, T, 1]
    return (hidden * m).sum(dim=1) / m.sum(dim=1)


class FineTuneClassifier(nn.Module):
    def __init__(self, encoder, n_classes, unfreeze_last_layer=False):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        if unfreeze_last_layer:
            for p in self.encoder.layers.layers[-1].parameters():
                p.requires_grad = True
        self.head = nn.Linear(encoder.dim, n_classes)

    def forward(self, ids, attention_mask):
        hidden = self.encoder(ids, attention_mask)
        return self.head(mean_pool(hidden, attention_mask))


def fine_tune_step(model, optimizer, ids, attention_mask, labels):
    model.train()
    optimizer.zero_grad()
    loss = F.cross_entropy(model(ids, attention_mask), labels)
    loss.backward()
    optimizer.step()
    return loss.item()
```

**Why the decoys are wrong**

- `hidden.mean(dim=1)` averages the padding vectors in as well, so the same sentence gets a different vector depending on how much it was padded.
- `self.encoder.eval()` does not freeze anything; it only changes Dropout and normalisation behaviour.
- The last layer is the one to unfreeze: later layers are the most task-specific, earlier ones hold general language features.

Build the optimizer from the trainable parameters only, with a small learning rate for any unfrozen pretrained layer:
`torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)`. Fine-tuning BERT works the same way, with the `[CLS]` vector (`hidden[:, 0]`) often used in place of the mean.

</details>
