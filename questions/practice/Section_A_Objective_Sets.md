# Section A practice: objective sets

Four sets in the written paper's Section A format: 5 multiple-choice, 5 match the following, 5 fill in the blanks and 5 true/false, one mark each. Twenty minutes per set is about exam pace.

These are not portal questions. The portal has only MCQs, so the match, fill-in and true/false items were written from the syllabus topic tree to cover the formats that have no past examples.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

---

## Set 1: RNN, LSTM, GRU and text

**Multiple choice**

1. An RNN trained on sentences of 10 words is run on a sentence of 60 words. The number of trainable parameters:
   - A. grows six times
   - B. stays the same
   - C. grows by one weight matrix per extra word
   - D. depends on the batch size
2. In an LSTM, which gate decides how much of the previous cell state is kept?
   - A. Input gate
   - B. Output gate
   - C. Forget gate
   - D. Reset gate
3. `nn.GRU(input_size=16, hidden_size=32, batch_first=True, bidirectional=True)` receives a tensor of shape (4, 9, 16). The shape of `output` is:
   - A. (4, 9, 32)
   - B. (9, 4, 64)
   - C. (4, 9, 64)
   - D. (2, 4, 32)
4. A word appears in every document of a corpus. Its TF-IDF weight (idf = log(N/df)) is:
   - A. the highest in the vocabulary
   - B. equal to its term frequency
   - C. zero
   - D. undefined
5. In a basic encoder-decoder without attention, the decoder receives from the encoder:
   - A. every encoder hidden state
   - B. only the final hidden state
   - C. the source embeddings
   - D. the encoder's weights

**Match the following**

| | Column A | | Column B |
|---|---|---|---|
| 6 | Update gate and reset gate | a | Counts words and ignores their order |
| 7 | Backpropagation through time | b | Feeding the correct previous token to the decoder during training |
| 8 | Bag of words | c | GRU |
| 9 | CBOW | d | Gradients of a shared weight are summed over all time steps |
| 10 | Teacher forcing | e | Predicts the centre word from the average of its context words |

**Fill in the blanks**

11. The LSTM cell state update is c_t = f_t ⊙ c_(t−1) + i_t ⊙ ______.
12. The three LSTM gates use the ______ activation, so their values lie between 0 and 1.
13. A textbook LSTM layer has ______ times as many parameters as a vanilla RNN layer of the same input and hidden size.
14. A word that is not in the vocabulary is mapped to the ______ token.
15. Rescaling the whole gradient vector when its norm exceeds a threshold is called gradient ______, and it is the standard fix for exploding gradients.

**True / false**

16. An LSTM removes the exploding gradient problem.
17. A bidirectional RNN can be used for live next-word prediction as the user types.
18. In an unrolled RNN the same weights are used at every time step.
19. "dog bites man" and "man bites dog" have the same bag-of-words vector.
20. GloVe learns word vectors from global co-occurrence counts, whereas CBOW learns from local context windows.

<details><summary>Answers</summary>

1. **B.** Weights are shared across time, so length does not change the count.
2. **C.**
3. **C.** (batch, T, 2 × hidden).
4. **C.** log(N/N) = 0.
5. **B.** That single vector is the bottleneck.
6. **c** · 7. **d** · 8. **a** · 9. **e** · 10. **b**
11. **g_t** (the candidate, tanh of the input and previous hidden state; also written c̃_t)
12. **sigmoid**
13. **four** (input, forget, candidate, output blocks)
14. **unknown** (`<UNK>`)
15. **clipping**
16. **False.** The additive cell state reduces vanishing gradients; exploding gradients need clipping.
17. **False.** The backward direction needs words that have not been typed yet.
18. **True.**
19. **True.**
20. **True.**

</details>

---

## Set 2: Attention, transformers and Vision Transformers

**Multiple choice**

1. In scaled dot-product attention the scores are divided by √d_k in order to:
   - A. make the weights sum to 1
   - B. keep the softmax out of its saturated region, where gradients are very small
   - C. reduce the number of parameters
   - D. add position information
2. Which component gives a transformer information about word order?
   - A. Layer normalization
   - B. The feed-forward block
   - C. Positional encoding
   - D. Residual connections
3. A decoder-only language model uses a causal mask so that:
   - A. padding tokens are ignored
   - B. each position attends only to itself and earlier positions
   - C. all heads learn the same pattern
   - D. the encoder output is hidden
4. A ViT receives a 224 × 224 image and uses 16 × 16 patches. The number of patch tokens (without the class token) is:
   - A. 14
   - B. 196
   - C. 197
   - D. 256
5. Compared with a CNN of similar size, a ViT trained from scratch on a small dataset usually does worse because it:
   - A. cannot use backpropagation
   - B. has no non-linearities
   - C. has weaker built-in assumptions (locality, translation equivariance) and must learn them from data
   - D. cannot process colour images

**Match the following**

| | Column A | | Column B |
|---|---|---|---|
| 6 | Bahdanau attention | a | Decoder queries attend to encoder outputs |
| 7 | Luong attention | b | Masked language modelling |
| 8 | Cross-attention | c | Score from a small feed-forward network: vᵀ tanh(W_q s + W_k h) |
| 9 | Encoder-only model (BERT) | d | Next-token prediction with a causal mask |
| 10 | Decoder-only model (GPT) | e | Score from a dot product or a single matrix: sᵀ W h |

**Fill in the blanks**

11. Attention(Q, K, V) = softmax(QKᵀ / ______) V.
12. In a transformer layer, each sub-layer's output is added to its input through a ______ connection and then normalised.
13. A multi-head attention block with d_model = 512 and 8 heads gives each head ______ dimensions.
14. Before a ViT's encoder, a learnable ______ token is placed in front of the patch tokens, and its final vector is used for classification.
15. To ignore padded positions, their attention scores are set to ______ before the softmax.

**True / false**

16. Without positional information, self-attention gives the same set of output vectors for a sentence and for a shuffled copy of it, only in shuffled order.
17. Layer normalization computes its statistics across the batch, like batch normalization.
18. Increasing the number of heads from 8 to 16, with d_model fixed, increases the number of parameters in the attention block.
19. Self-attention connects any two positions in one step, whereas an RNN needs a number of steps equal to their distance.
20. A ViT with a smaller patch size produces more tokens and costs more to run.

<details><summary>Answers</summary>

1. **B.**
2. **C.**
3. **B.**
4. **B.** (224/16)² = 196. With the class token there are 197.
5. **C.**
6. **c** · 7. **e** · 8. **a** · 9. **b** · 10. **d**
11. **√d_k**
12. **residual** (skip)
13. **64**
14. **class** (`[CLS]`)
15. **−∞** (negative infinity)
16. **True.** Self-attention is permutation-equivariant.
17. **False.** LayerNorm normalises across the features of each token, independently of the batch.
18. **False.** The heads split the same d_model; the count stays 4·(d² + d).
19. **True.**
20. **True.** Attention cost grows with the square of the number of tokens.

</details>

---

## Set 3: Autoencoders, VAEs and transfer learning

**Multiple choice**

1. An autoencoder is trained to:
   - A. predict class labels
   - B. reconstruct its own input
   - C. predict the next token
   - D. maximise the distance between inputs
2. An autoencoder whose bottleneck is smaller than its input is called:
   - A. overcomplete
   - B. undercomplete
   - C. sparse
   - D. variational
3. A sparse autoencoder prevents trivial copying by:
   - A. adding noise to the input
   - B. penalising the activations of the hidden code so that few units are active
   - C. removing the decoder
   - D. using a larger learning rate
4. You have 400 images from a domain similar to ImageNet. The most suitable strategy is to:
   - A. train a ResNet from scratch
   - B. freeze the pretrained backbone and train a new classifier head
   - C. fine-tune every layer with a large learning rate
   - D. remove the convolutional layers
5. Data augmentation such as random flips and crops is applied:
   - A. to the training set only
   - B. to the validation set only
   - C. to the test set only
   - D. to all three sets equally

**Match the following**

| | Column A | | Column B |
|---|---|---|---|
| 6 | Encoder | a | Reconstructs the clean input from a corrupted one |
| 7 | Decoder | b | Maps the input to the latent representation |
| 8 | Denoising autoencoder | c | `requires_grad = False` |
| 9 | Reparameterization trick | d | Maps the latent representation back to input space |
| 10 | Layer freezing | e | z = μ + σ·ε with ε ~ N(0, I) |

**Fill in the blanks**

11. The narrowest layer of an autoencoder, which holds the compressed code, is called the ______.
12. A common reconstruction loss for real-valued inputs is the ______ between the input and the output.
13. The VAE loss is the reconstruction loss plus the ______ divergence between the encoder's distribution and the prior.
14. In feature extraction, the pretrained ______ layers are kept fixed and only the new classifier is trained.
15. Early layers of a pretrained CNN learn ______ features such as edges and textures, which transfer well to new tasks.

**True / false**

16. An autoencoder needs labelled data.
17. An overcomplete autoencoder with no regularisation can learn to copy its input without learning useful features.
18. With linear activations and a squared-error loss, an undercomplete autoencoder learns the same subspace as PCA.
19. Calling `model.eval()` freezes a model's weights.
20. When fine-tuning, the pretrained layers are usually given a smaller learning rate than the new head.

<details><summary>Answers</summary>

1. **B.**
2. **B.**
3. **B.**
4. **B.** Small and similar data: feature extraction.
5. **A.** Validation and test get only the fixed preprocessing.
6. **b** · 7. **d** · 8. **a** · 9. **e** · 10. **c**
11. **bottleneck** (latent layer)
12. **mean squared error**
13. **KL** (Kullback-Leibler)
14. **convolutional** (backbone / base)
15. **generic** (low-level)
16. **False.** The input is its own target, so training is unsupervised.
17. **True.**
18. **True.**
19. **False.** It only switches Dropout and BatchNorm to inference behaviour.
20. **True.**

</details>

---

## Set 4: Pre-Mid-Sem revision

**Multiple choice**

1. A single perceptron cannot learn XOR because:
   - A. XOR has too many inputs
   - B. XOR is not linearly separable
   - C. the step function is not differentiable
   - D. the weights must be integers
2. A dataset has 6,400 samples and the batch size is 64. One epoch of mini-batch gradient descent makes:
   - A. 1 update
   - B. 64 updates
   - C. 100 updates
   - D. 6,400 updates
3. A 28 × 28 input passes through a 5 × 5 convolution with stride 1 and no padding. The output size is:
   - A. 28 × 28
   - B. 26 × 26
   - C. 24 × 24
   - D. 23 × 23
4. A model has 99% training accuracy and 72% test accuracy. This is:
   - A. high bias
   - B. high variance
   - C. underfitting
   - D. a correct fit
5. Which initialisation suits a deep ReLU network?
   - A. Zero
   - B. Constant
   - C. Xavier
   - D. He

**Match the following**

| | Column A | | Column B |
|---|---|---|---|
| 6 | AdaGrad | a | y = F(x) + x |
| 7 | RMSProp | b | Momentum plus adaptive learning rates, with bias correction |
| 8 | Adam | c | Accumulated sum of squared gradients; the learning rate keeps shrinking |
| 9 | Residual connection | d | Pushes some weights to exactly zero |
| 10 | L1 regularisation | e | Exponentially weighted average of squared gradients |

**Fill in the blanks**

11. The derivative of the sigmoid function has a maximum value of ______.
12. In PyTorch, `optimizer.______()` must be called each iteration because gradients accumulate.
13. In evaluation mode, batch normalization uses its ______ mean and variance.
14. Three stacked 3 × 3 convolutions (stride 1) have a receptive field of ______ × ______.
15. Stopping training when the ______ loss stops improving is called early stopping.

**True / false**

16. Dropout is active during inference.
17. MAE is more robust to outliers than MSE.
18. `nn.CrossEntropyLoss` expects softmax probabilities as its input.
19. Nesterov momentum evaluates the gradient at a look-ahead position.
20. Initialising every weight of a layer to the same constant lets the neurons learn different features.

<details><summary>Answers</summary>

1. **B.**
2. **C.** 6,400 / 64 = 100.
3. **C.** (28 − 5)/1 + 1 = 24.
4. **B.** A large train-test gap is overfitting.
5. **D.** Variance 2/fan_in.
6. **c** · 7. **e** · 8. **b** · 9. **a** · 10. **d**
11. **0.25** (at z = 0)
12. **zero_grad**
13. **running**
14. **7 × 7**
15. **validation**
16. **False.**
17. **True.**
18. **False.** It expects raw logits and applies log-softmax itself.
19. **True.**
20. **False.** Identical weights receive identical gradients (the symmetry problem).

</details>
