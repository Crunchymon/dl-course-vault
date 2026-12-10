# Section B practice: numerical and conceptual questions

Eighteen questions in the style of the written paper's Section B (20 marks of conceptual and numerical questions, calculator allowed). They are ordered by priority: post-Mid-Sem topics first. Suggested marks are a guide to how much working to show.

These are not portal questions. They were written to match what the course teaches, and the numbers in every solution were checked by computer. Logs are natural logs unless stated.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

---

## B1: Self-attention by hand

*4 marks · Topic 7.2*

Two tokens have embeddings x₁ = [1, 1] and x₂ = [2, 0]. Use them directly as queries, keys and values (W_Q = W_K = W_V = I), with d_k = 2.

1. Compute the score matrix QKᵀ.
2. Compute the scaled scores and the attention weights.
3. Compute the output vector for each token.

<details><summary>Solution</summary>

1. QKᵀ = [[x₁·x₁, x₁·x₂], [x₂·x₁, x₂·x₂]] = [[2, 2], [2, 4]]
2. Divide by √2 = 1.414: [[1.414, 1.414], [1.414, 2.828]].
   - Row 1: equal scores, so weights [0.5, 0.5].
   - Row 2: softmax([1.414, 2.828]) = [1/(1 + e^1.414), ...] = [0.1956, 0.8044].
3. Output = weights · V:
   - z₁ = 0.5·[1, 1] + 0.5·[2, 0] = **[1.5, 0.5]**
   - z₂ = 0.1956·[1, 1] + 0.8044·[2, 0] = **[1.804, 0.196]**

Each output is a weighted average of all the value vectors, so every token's new vector contains information from the other token.

</details>

---

## B2: Causal mask

*3 marks · Topic 7.3*

A decoder computes these scaled scores for three tokens (row = query, column = key):

```
[[2, 1, 0],
 [1, 3, 1],
 [0, 1, 2]]
```

1. Write the causal mask.
2. Compute the attention weights after masking.
3. Why must the mask be applied before the softmax and not after?

<details><summary>Solution</summary>

1. Allowed positions (1 = may attend): [[1, 0, 0], [1, 1, 0], [1, 1, 1]]. Masked scores become −∞.
2. - Row 1: softmax([2]) = [1, 0, 0]
   - Row 2: softmax([1, 3]) = [0.1192, 0.8808, 0]
   - Row 3: softmax([0, 1, 2]) = [0.0900, 0.2447, 0.6652]
3. Zeroing weights after the softmax leaves rows that no longer sum to 1, and the future tokens have already influenced the normalisation. Setting the scores to −∞ first gives exactly zero weight and a proper distribution over the allowed tokens.

</details>

---

## B3: Parameters of a transformer encoder layer

*4 marks · Topic 7.3*

An encoder layer has d_model = 512, 8 heads and a feed-forward size of 2048. All linear layers have biases.

1. What is the dimension of each head?
2. Count the parameters in the multi-head attention block.
3. Count the parameters in the feed-forward block and the two LayerNorms.
4. How many parameters do 6 such layers have? Does the count change if 16 heads are used instead?

<details><summary>Solution</summary>

1. 512 / 8 = **64** per head.
2. Four linear layers (W_Q, W_K, W_V and the output projection), each 512 × 512 + 512 = 262,656. Total **1,050,624**.
3. Feed-forward: (512 × 2048 + 2048) + (2048 × 512 + 512) = 1,050,624 + 1,049,088 = **2,099,712**. Each LayerNorm has a scale and a shift per dimension: 2 × 512 = 1024, so two give **2,048**.
4. One layer: 1,050,624 + 2,099,712 + 2,048 = **3,152,384**. Six layers: **18,914,304**. Changing the number of heads does not change the count: the heads split the same 512 dimensions.

</details>

---

## B4: Sinusoidal positional encoding

*3 marks · Topic 7.2*

With d_model = 4, PE(pos, 2i) = sin(pos / 10000^(2i/d)) and PE(pos, 2i+1) = cos(pos / 10000^(2i/d)).

1. Compute the encoding for position 0 and position 1.
2. Why does a transformer need this at all?
3. Give one difference between sinusoidal and learned position embeddings.

<details><summary>Solution</summary>

1. For i = 0 the divisor is 1; for i = 1 it is 10000^(2/4) = 100.
   - PE(0) = [sin 0, cos 0, sin 0, cos 0] = **[0, 1, 0, 1]**
   - PE(1) = [sin 1, cos 1, sin 0.01, cos 0.01] = **[0.8415, 0.5403, 0.0100, 0.99995]**
2. Self-attention is a weighted sum over a set of tokens. Shuffling the input only shuffles the output, so without position information "dog bites man" and "man bites dog" look the same.
3. Sinusoidal encodings are fixed (no parameters) and defined for any position; learned embeddings (BERT, ViT) are a trained table with max_len × d parameters and cannot go beyond the maximum length they were trained with.

</details>

---

## B5: Vision Transformer arithmetic

*4 marks · Vision Transformers*

A ViT takes 224 × 224 RGB images, uses 16 × 16 patches and an embedding size of 768.

1. How many patches and how many tokens enter the encoder?
2. How many parameters does the patch projection have? The position embedding?
3. How many entries does one attention head's weight matrix have for one image?
4. If the patch size is changed to 32, how many tokens are there, and what is the trade-off?
5. Why does a ViT usually need more training data than a CNN?

<details><summary>Solution</summary>

1. (224/16)² = **196 patches**; with the [CLS] token, **197 tokens**.
2. Each patch has 16 × 16 × 3 = 768 values, projected to 768: 768 × 768 + 768 = **590,592**. Position embedding: 197 × 768 = **151,296**. The [CLS] token adds 768.
3. 197 × 197 = **38,809**.
4. (224/32)² + 1 = **50 tokens**. Attention cost grows with tokens², so this is about 15× cheaper, but each patch is coarser and fine detail is lost.
5. A CNN has locality and translation equivariance built in. A ViT has almost no such inductive bias and must learn these from data, so it overfits on small datasets. Remedies taught: pretrain on a very large dataset, or train with distillation from a CNN teacher (DeiT).

</details>

---

## B6: Unroll an RNN for two steps

*3 marks · Topic 5.1*

A one-unit RNN has h_t = tanh(w·x_t + u·h_(t−1) + b) with w = 0.5, u = 0.8, b = 0.1, and output y_t = 1.0·h_t − 0.2. The input is x₁ = 1, x₂ = 2 and h₀ = 0.

1. Compute h₁, h₂ and y₂.
2. How many parameters does this RNN have? How many would it have for a sequence of length 100?

<details><summary>Solution</summary>

1. - h₁ = tanh(0.5·1 + 0.8·0 + 0.1) = tanh(0.6) = **0.5370**
   - h₂ = tanh(0.5·2 + 0.8·0.5370 + 0.1) = tanh(1.5296) = **0.9104**
   - y₂ = 0.9104 − 0.2 = **0.7104**
2. Five: w, u, b and the output weight and bias. The same five for any length, because the weights are shared across time steps.

</details>

---

## B7: One LSTM step by hand

*5 marks · Topic 5.2*

A one-unit LSTM has previous cell state c = 1 and its gate pre-activations at this step are: input gate 0, forget gate 2, candidate 0.5, output gate 1.

1. Compute the gate values.
2. Compute the new cell state and hidden state.
3. Which single equation explains why an LSTM keeps information for longer than a vanilla RNN?

<details><summary>Solution</summary>

1. i = σ(0) = **0.5**, f = σ(2) = **0.8808**, g = tanh(0.5) = **0.4621**, o = σ(1) = **0.7311**
2. - c_new = f·c + i·g = 0.8808·1 + 0.5·0.4621 = **1.1119**
   - h_new = o·tanh(c_new) = 0.7311·tanh(1.1119) = 0.7311·0.8047 = **0.5883**
3. c_t = f_t·c_(t−1) + i_t·g_t. The cell state is updated by addition, so the gradient from c_t back to c_(t−1) is just f_t. With f_t near 1 it passes through many steps almost unchanged, instead of being multiplied by a weight and a tanh derivative every step.

</details>

---

## B8: LSTM and GRU parameter counts and shapes

*4 marks · Topic 5.2*

A recurrent layer has input size 10 and hidden size 20.

1. Count the parameters of a vanilla RNN, an LSTM and a GRU using the textbook form (one bias per gate).
2. PyTorch reports 2,560 for `nn.LSTM(10, 20)`. Why the difference?
3. `nn.LSTM(10, 20, num_layers=2, bidirectional=True, batch_first=True)` receives a tensor of shape (8, 15, 10). Give the shapes of `output`, `h_n` and `c_n`.

<details><summary>Solution</summary>

1. One block is 20 × (10 + 20) + 20 = 620.
   - RNN: 1 block = **620**
   - LSTM: 4 blocks (i, f, g, o) = **2,480**
   - GRU: 3 blocks (reset, update, candidate) = **1,860**
2. PyTorch keeps two bias vectors per block (`bias_ih` and `bias_hh`): 4 × (600 + 40) = 2,560. In the same way the GRU is 1,920 and the RNN 640.
3. - `output`: (8, 15, 40): every time step, both directions concatenated
   - `h_n`: (4, 8, 20): layers × directions, batch, hidden
   - `c_n`: (4, 8, 20)

</details>

---

## B9: Vanishing and exploding gradients through time

*3 marks · Topics 2.3, 5.2*

1. In an RNN the gradient is multiplied by about 0.5 at each step back in time. By what factor has it shrunk after 20 steps? After 50 steps with a factor of 0.9?
2. With a factor of 1.1 over 50 steps?
3. A gradient vector is g = [6, 8] and `clip_grad_norm_` is used with max_norm = 5. What is the clipped gradient?
4. Which of these problems does an LSTM help with, and which needs clipping?

<details><summary>Solution</summary>

1. 0.5²⁰ ≈ **9.5 × 10⁻⁷**. 0.9⁵⁰ ≈ **0.0052**.
2. 1.1⁵⁰ ≈ **117**.
3. ‖g‖ = 10, which exceeds 5, so scale by 5/10: **[3, 4]**. The direction is unchanged.
4. The LSTM's additive cell state reduces vanishing gradients. It does not stop exploding gradients; those are handled by gradient clipping.

</details>

---

## B10: TF-IDF and CBOW

*5 marks · Topics 6.1, 6.2*

A corpus has three documents:

- D1: "the food was good good"
- D2: "the food was cold"
- D3: "the service was slow"

Use tf = count / document length and idf = ln(N / df).

1. Compute the TF-IDF of "good", "food" and "the" in D1.
2. Give the bag-of-words count vector of D1 over the vocabulary [the, food, was, good, cold, service, slow].
3. For the sentence "i like deep learning models" with a window of 1 word on each side, list the CBOW (context, target) pairs when only full windows are used.
4. A CBOW model has a vocabulary of 5,000 and an embedding size of 100 (`nn.Embedding` followed by `nn.Linear` with bias). How many parameters?

<details><summary>Solution</summary>

1. - "good": tf = 2/5, df = 1, idf = ln 3 = 1.0986 → **0.4394**
   - "food": tf = 1/5, df = 2, idf = ln 1.5 = 0.4055 → **0.0811**
   - "the": df = 3, idf = ln 1 = 0 → **0**
2. **[1, 1, 1, 2, 0, 0, 0]**
3. ([i, deep], like), ([like, learning], deep), ([deep, models], learning): **3 pairs**. The first and last words have no full window.
4. Embedding 5,000 × 100 = 500,000; Linear 100 × 5,000 + 5,000 = 505,000. Total **1,005,000**.

</details>

---

## B11: Luong attention by hand

*4 marks · Topic 7.1*

An encoder produced three states h₁ = [1, 0], h₂ = [0, 1], h₃ = [1, 1]. The decoder state is s = [2, 1].

1. Compute the dot-product scores, the attention weights and the context vector.
2. Position 3 turns out to be padding. Recompute the weights and the context.
3. How would Bahdanau attention compute the score instead, and what does it cost?

<details><summary>Solution</summary>

1. Scores: s·h = [2, 1, 3]. Softmax: e² = 7.389, e¹ = 2.718, e³ = 20.086, sum 30.193 → **[0.2447, 0.0900, 0.6652]**.
   Context = 0.2447·[1, 0] + 0.0900·[0, 1] + 0.6652·[1, 1] = **[0.9100, 0.7553]**
2. Set the third score to −∞: softmax([2, 1]) = **[0.7311, 0.2689, 0]**; context = **[0.7311, 0.2689]**.
3. score = vᵀ tanh(W_q·s + W_k·h): a small feed-forward network. It needs extra parameters (W_q, W_k, v) and a tanh per pair, while the dot product needs none and is a single matrix multiply. Additive attention also works when the two states have different sizes.

These are the same numbers as coding question P8, so the answer can be checked in code.

</details>

---

## B12: Autoencoder sizes and reconstruction loss

*4 marks · Autoencoders*

An autoencoder for 28 × 28 images has layers 784 → 128 → 32 → 128 → 784, all fully connected with biases.

1. How many parameters does it have? What is the compression ratio at the bottleneck?
2. For an input x = [1, 0, 0.5, 1] the reconstruction is x̂ = [0.8, 0.1, 0.5, 0.6]. Compute the MSE reconstruction loss.
3. Is this autoencoder undercomplete or overcomplete? What could go wrong if the bottleneck had 2,000 units, and name two ways to prevent it.

<details><summary>Solution</summary>

1. (784·128 + 128) + (128·32 + 32) + (32·128 + 128) + (128·784 + 784) = 100,480 + 4,128 + 4,224 + 101,136 = **209,968**. Compression 784 / 32 = **24.5×**.
2. Squared errors: 0.04, 0.01, 0, 0.16. Mean = 0.21 / 4 = **0.0525**.
3. Undercomplete (32 < 784), so it is forced to learn a compressed representation. With 2,000 units (overcomplete) it could learn the identity function and copy its input without learning anything useful. Prevent that with a sparsity penalty on the code (sparse autoencoder) or by corrupting the input and reconstructing the clean version (denoising autoencoder).

</details>

---

## B13: VAE KL term and reparameterisation

*5 marks · VAEs*

For one input, a VAE encoder outputs μ = [0.5, −1.0] and log σ² = [0, −0.5].

1. Compute σ.
2. With ε = [1, −2], compute z.
3. Compute the KL divergence from N(0, I) using KL = −½ Σ (1 + log σ² − μ² − σ²).
4. What are the two terms of the VAE loss, and what does each one do?
5. Why is z not sampled directly from N(μ, σ²)?

<details><summary>Solution</summary>

1. σ = exp(½ log σ²) = [exp(0), exp(−0.25)] = **[1, 0.7788]**
2. z = μ + σ·ε = [0.5 + 1, −1 − 2·0.7788] = **[1.5, −2.5576]**
3. - Dimension 1: 1 + 0 − 0.25 − 1 = −0.25 → 0.125
   - Dimension 2: 1 − 0.5 − 1 − 0.6065 = −1.1065 → 0.5533
   - KL = **0.6783**
4. Reconstruction loss: makes the decoder's output match the input. KL term: pulls each encoded distribution towards N(0, I), which keeps the latent space smooth and without gaps so that sampling z ~ N(0, I) gives sensible outputs.
5. Sampling is not differentiable, so no gradient would reach the encoder. Writing z = μ + σ·ε moves the randomness into ε, which has no parameters, and makes z a differentiable function of μ and σ.

</details>

---

## B14: Transfer learning parameter count

*3 marks · Topic 4.5*

ResNet18 has 11,689,512 parameters, of which the final layer `fc = Linear(512, 1000)` has 513,000. It is adapted to a 5-class problem.

1. All layers are frozen and `fc` is replaced. How many parameters are trainable, and what percentage of the new model is that?
2. You have 300 images that look like ImageNet photos. Feature extraction or full fine-tuning?
3. You have 50,000 medical X-rays. What changes?

<details><summary>Solution</summary>

1. New head: 512 × 5 + 5 = **2,565**. New model: 11,689,512 − 513,000 + 2,565 = 11,179,077, so about **0.023%** is trainable.
2. Feature extraction: freeze the backbone and train only the head. The data is small (fine-tuning everything would overfit) and similar to the pretraining data (the features already fit).
3. A large dataset from a different domain: fine-tune more of the network, usually the later blocks or all of it, with a small learning rate for pretrained layers and a larger one for the new head.

</details>

---

## B15: CNN arithmetic

*5 marks · Topics 4.1, 4.2, 4.4*

1. A 32 × 32 RGB image goes through a convolution with 16 filters of size 5 × 5, stride 2, padding 1. Give the output shape and the number of parameters.
2. The result goes through 2 × 2 max pooling with stride 2 and is flattened. How many features?
3. What is the receptive field of three stacked 3 × 3 convolutions (stride 1)? Compare their weights with one 7 × 7 convolution, for C input and C output channels.
4. A 3 × 3 convolution maps 64 channels to 128. Compare the weights of a standard convolution with a depthwise separable one (ignore biases).

<details><summary>Solution</summary>

1. ⌊(32 + 2·1 − 5)/2⌋ + 1 = ⌊14.5⌋ + 1 = 15, so **16 × 15 × 15**. Parameters: 5·5·3·16 + 16 = **1,216**.
2. ⌊15/2⌋ = 7, so 16 × 7 × 7 = **784**.
3. Each 3 × 3 layer adds 2: 3 → 5 → **7**. Weights: 3 × 9C² = 27C² against 49C², so the stack is cheaper and has three non-linearities instead of one (the VGG idea).
4. Standard: 3·3·64·128 = **73,728**. Depthwise (3·3·64 = 576) plus pointwise (64·128 = 8,192) = **8,768**, about 8.4× fewer.

</details>

---

## B16: Optimizer updates by hand

*5 marks · Topics 2.4, 2.5, 2.6*

1. A dataset has 10,000 samples. How many weight updates per epoch with batch GD, mini-batch GD (batch size 64) and SGD?
2. SGD with momentum uses v ← 0.9·v + g and w ← w − 0.1·v. Starting from w = 1, v = 0, with gradients g₁ = 2 and g₂ = 2, find w after two steps.
3. Adam has β₁ = 0.9, β₂ = 0.999, learning rate 0.01 and starts with m = v = 0. The first gradient is 0.4. Compute m, v, the bias-corrected values and the size of the first update. What would the update be if the gradient were 40?

<details><summary>Solution</summary>

1. Batch: **1**. Mini-batch: ⌈10,000/64⌉ = **157**. SGD: **10,000**.
2. - Step 1: v = 2, w = 1 − 0.2 = 0.8
   - Step 2: v = 0.9·2 + 2 = 3.8, w = 0.8 − 0.38 = **0.42**
3. m = 0.1·0.4 = **0.04**; v = 0.001·0.16 = **0.00016**.
   m̂ = 0.04 / (1 − 0.9) = **0.4**; v̂ = 0.00016 / (1 − 0.999) = **0.16**.
   Update = 0.01 · 0.4 / (√0.16 + ε) = **0.01**.
   With a gradient of 40 the update is still 0.01: on the first step Adam moves by the learning rate whatever the gradient's size, because it divides by the gradient's own magnitude. Without bias correction the step would have been 0.01 · 0.04 / √0.00016 ≈ 0.032.

</details>

---

## B17: Regularisation and initialisation

*5 marks · Topics 3.2, 3.3, 3.4*

1. A weight is w = 2, the gradient of the data loss is 0.5, the learning rate is 0.1 and λ = 0.1. Compute the updated weight with an L2 penalty (λ/2)w² and with an L1 penalty λ|w|.
2. Activations [2, 4, 6, 8] pass through inverted dropout with p = 0.5 and the mask [1, 0, 1, 0]. What comes out in training? In evaluation?
3. BatchNorm receives the batch [2, 4, 6, 8] for one feature in training (γ = 1, β = 0). What comes out? What does it use in evaluation mode?
4. A layer has 300 inputs and 100 outputs. Give the weight variance under Xavier and under He initialisation, and say which activation each suits.

<details><summary>Solution</summary>

1. - L2: penalty gradient λw = 0.2; w = 2 − 0.1·(0.5 + 0.2) = **1.93**
   - L1: penalty gradient λ·sign(w) = 0.1; w = 2 − 0.1·(0.5 + 0.1) = **1.94**
   - The L2 pull shrinks with the weight; the L1 pull is constant, which is why L1 drives weights to exactly zero.
2. Training: kept values are scaled by 1/(1 − p) = 2 → **[4, 0, 12, 0]**. Evaluation: dropout is off → **[2, 4, 6, 8]**.
3. Mean 5, variance 5, standard deviation 2.236 → **[−1.342, −0.447, 0.447, 1.342]**. In evaluation mode it uses the running mean and variance collected during training, not the batch's own statistics.
4. Xavier: 2 / (fan_in + fan_out) = 2/400 = **0.005**, for tanh and sigmoid. He: 2 / fan_in = 2/300 = **0.00667**, for ReLU, which zeroes about half its inputs.

</details>

---

## B18: Short conceptual answers

*2 marks each · mixed*

Answer each in two or three sentences.

1. Why is the dot product divided by √d_k in scaled dot-product attention?
2. Give two differences between LayerNorm and BatchNorm, and say why transformers use LayerNorm.
3. Compare encoder-only, decoder-only and encoder-decoder transformers: one example model and the pretraining objective of each.
4. What is teacher forcing, and what problem does it cause at inference time?
5. What does CLIP learn, and how is it trained?
6. How does a VAE differ from a plain autoencoder?
7. Why does a bidirectional RNN not suit live next-word prediction?
8. What is the context-vector bottleneck, and how does attention remove it?

<details><summary>Solution</summary>

1. Dot products grow with the dimension (their variance is about d_k), and large scores push the softmax into a region where one weight is near 1 and the gradients are near zero. Dividing by √d_k keeps the scores at a steady scale.
2. BatchNorm normalises each feature across the batch and keeps running statistics for evaluation; LayerNorm normalises across the features of each token and behaves the same in training and evaluation. Transformers use LayerNorm because it does not depend on batch size or on padded sequences of different lengths.
3. Encoder-only: BERT, masked language modelling (predict masked tokens using both sides), with next-sentence prediction. Decoder-only: GPT, causal language modelling (predict the next token, with a causal mask). Encoder-decoder: the original Transformer or T5, sequence-to-sequence training, where the decoder also attends to the encoder through cross-attention.
4. During training the decoder is fed the correct previous token instead of its own prediction, which makes training faster and more stable. At inference it must use its own predictions, which it never practised recovering from, so errors build up (exposure bias).
5. A shared embedding space for images and text. An image encoder and a text encoder are trained with a contrastive loss so that matching image-caption pairs have high similarity and mismatched pairs low similarity, which allows zero-shot classification from text prompts.
6. A plain autoencoder maps each input to one point and is trained only on reconstruction; its latent space can have gaps. A VAE maps each input to a distribution (μ, σ), samples z with the reparameterisation trick and adds a KL term, so the latent space is continuous and can be sampled to generate new data.
7. Its backward direction reads the words that come after the current position. During live typing those words do not exist yet.
8. A basic encoder-decoder squeezes the whole source sentence into one fixed-size vector, so detail is lost as sentences get longer. Attention lets the decoder build a new context vector at every step as a weighted sum over all encoder states.

</details>
