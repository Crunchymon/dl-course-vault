# End Sem priority list: which topics and questions to do first

This ranks every topic by how likely it is to appear in the End Sem, and points to the exact questions to practise for each. Portal questions are in [`bank/`](bank/); new questions written for the gaps are in [`practice/`](practice/).

The percentages are estimates, not anything the course has stated. They come from four things: the End Sem structure document, the syllabus sheet's question formats and coding coverage, how many questions each topic already has on the portal, and what the earlier exams asked.

## 1. The exam

From the End Sem structure document and syllabus sheet, as revised on 8 Dec 2026. The full text is in [DL_EndSem_Syllabus](../DL/syllabus/DL_EndSem_Syllabus.md).

| Paper | Marks | Time | Format |
|---|---|---|---|
| Coding (on the portal) | 60 | 1 h 30 min | 4 coding questions |
| Written | 40 | 1 h 30 min, calculator allowed | Section A: 20 one-mark objective questions (5 MCQ, 5 match the following, 5 fill in the blanks, 5 true/false). Section B: 20 marks of short analytical answers, derivations, comparison and architecture problems, and coding or pseudocode |

- Lectures after the Mid Sem carry more weight than those before it.
- Eight units: feed-forward networks, optimisation, generalisation and regularisation, CNNs (with transfer learning and augmentation), sequence modelling and NLP, transformers, Vision Transformers, autoencoders and VAEs.
- **The 8 Dec revision narrowed units 7 and 8.** Their question formats are now "MCQ, architecture, design, CNN-versus-ViT, theory basics" for ViT and "MCQ, loss derivation, latent space, theory basics" for autoencoders. Neither lists coding or numericals. The topic tree stops at image patches and patch tokens for ViT, and at undercomplete and sparse autoencoders (bottleneck, latent representation, reconstruction, decoder).
- The sheet's coding and pseudocode coverage: forward and backward propagation; optimizer updates; advanced optimizers; CNN; CNN output dimensions and receptive fields; text representation (TF-IDF, CBOW, bag of words); RNN and LSTM sequence processing; attention calculations; transformer fine-tuning; transfer learning; autoencoder losses.
- The Mid Sem coding paper had one question per unit, rising in difficulty (40, 80, 120 XP), in the portal's fill-in style with hidden tests and a syntax toolbox. Expect the same shape with four questions.

## 2. Coding paper: what takes the four slots

Sixty marks ride on four questions, so this table matters most. The sheet lists eleven coding topics: five from before the Mid Sem and six from after it. With the extra weight on later lectures, the likely split is three post-Mid-Sem questions and one pre-Mid-Sem, or two and two.

| Rank | Topic | Chance of a question | What you must be able to write | Practise |
|---|---|---|---|---|
| 1 | **RNN and LSTM sequence processing** | ~70% | Unroll an RNN by hand; one LSTM step from the gate equations; `Embedding → LSTM → Linear` and which tensor feeds the classifier; next-word training data | Bank [5.1-C1, 5.1-C2](bank/05_RNN_LSTM_GRU.md#51-sequence-modelling--vanilla-rnns), [5.2-C1 to 5.2-C4](bank/05_RNN_LSTM_GRU.md#52-long-term-deps-lstm-gru-birnn); new [P7](practice/Coding_Practice.md#p7-ticket-router-one-lstm-step-and-a-bidirectional-classifier) |
| 2 | **Attention calculations** (self-attention, Bahdanau, Luong) | ~60% | `softmax(QKᵀ/√d_k)V` with a padding mask; causal mask; splitting into heads; Luong and Bahdanau scores with `bmm`; sinusoidal positions | New [P1](practice/Coding_Practice.md#p1-review-summariser-scaled-dot-product-self-attention), [P2](practice/Coding_Practice.md#p2-autocomplete-multi-head-attention-with-a-causal-mask), [P8](practice/Coding_Practice.md#p8-translator-luong-and-bahdanau-attention-with-padding), [P3](practice/Coding_Practice.md#p3-word-order-sinusoidal-positional-encoding); bank [7.3-C1](bank/07_Attention_and_Transformers.md#73-multi-head-attention-transformer-layers-bert) |
| 3 | **One or two pre-Mid-Sem questions** (forward/backward propagation, optimizer updates, CNN dimensions and receptive fields) | ~70% for at least one | A forward pass and manual backward pass; one SGD-momentum, RMSProp or Adam update; conv/pool output size, flatten size and receptive field; the five-line training loop | Bank [4.1-C1, 4.1-C4, 4.1-C8](bank/04_CNNs_and_Transfer_Learning.md#41-cnn-fundamentals-filters-stride-padding-shapes), [2.2-C2, 2.2-C3](bank/02_Training_and_Optimisers.md#22-computational-graphs--backprop), [2.4-C1](bank/02_Training_and_Optimisers.md#24-gd-variants-batch-sgd-mini-batch), [2.5-C2](bank/02_Training_and_Optimisers.md#25-momentum-nag-ewma-lr-scheduling), [2.6-C2](bank/02_Training_and_Optimisers.md#26-adagrad-rmsprop-adam-adamw) |
| 4 | **Text representation: TF-IDF, CBOW, bag of words** | ~45% | Count vectors over a vocabulary; tf × log(N/df); n-grams; building CBOW (context, target) pairs and the `Embedding → mean → Linear` model | Bank [6.1-C1 to 6.1-C4](bank/06_NLP_Embeddings_Seq2Seq.md#61-text-representation-tokens-bow-tf-idf), [6.2-C1](bank/06_NLP_Embeddings_Seq2Seq.md#62-word-embeddings-cbow-glove) |
| 5 | **Transfer learning** | ~40% | Freeze with `requires_grad = False`; replace the head; count trainable parameters; two learning rates with parameter groups; ImageNet preprocessing | Bank [4.5-C1 to 4.5-C5](bank/04_CNNs_and_Transfer_Learning.md#45-transfer-learning--data-augmentation); new [P9](practice/Coding_Practice.md#p9-crop-disease-app-freeze-swap-the-head-two-learning-rates) |
| 6 | **Transformer fine-tuning** | ~35% | Freeze a pretrained encoder; add a classification head on `[CLS]` or a masked mean; padding mask; one training step with a small learning rate | New [P10](practice/Coding_Practice.md#p10-complaint-sorter-fine-tune-a-pretrained-transformer-encoder); bank [7.3-C1, 7.3-C2](bank/07_Attention_and_Transformers.md#73-multi-head-attention-transformer-layers-bert) |
| 7 | **Autoencoder losses** | ~30% | Encoder and decoder around a bottleneck; reconstruction loss against the clean input; a sparsity penalty on the code | No portal questions. New [P5](practice/Coding_Practice.md#p5-old-photo-restorer-a-denoising-autoencoder) |
| - | Vision Transformer, VAE | under 10% | Theory only in the revised syllabus | New [P4](practice/Coding_Practice.md#p4-leaf-scanner-vit-patch-embedding), [P6](practice/Coding_Practice.md#p6-handwriting-generator-vae-reparameterisation-and-loss), only if time is left |

Do one question from each of ranks 1 to 5 before doing a second from any of them.

## 3. Written paper: topics by expected marks

Section A spreads one-mark questions across all eight units. Section B is where a topic can be worth 4 to 6 marks at once, and it can ask for pseudocode as well as numericals, so be able to write the attention formula, an LSTM step and a training loop as short pseudocode.

### Tier 1: expect several marks each (do first)

| Topic | Section A hooks | Likely Section B question | Practise |
|---|---|---|---|
| **Self-attention, multi-head attention, transformer layers** (unit 6) | Q/K/V roles, why divide by √d_k, why positions are added, LayerNorm vs BatchNorm, causal vs padding mask, cross-attention, encoder-only vs decoder-only models and their pretraining objectives | Attention weights for 2 or 3 tokens by hand; apply a causal mask; count parameters of an attention block or encoder layer | [Set 2](practice/Section_A_Objective_Sets.md#set-2-attention-transformers-and-vision-transformers); [B1 to B5](practice/Section_B_Numericals.md#b1-self-attention-by-hand) |
| **LSTM, GRU, bidirectional RNNs** (5.2) | Gate roles, sigmoid vs tanh, additive cell update, GRU has two gates and no cell state, output shapes | One LSTM step with numbers; parameter count; why gradients survive | [Set 1](practice/Section_A_Objective_Sets.md#set-1-rnn-lstm-gru-and-text); [B7, B8](practice/Section_B_Numericals.md#b7-one-lstm-step-by-hand); bank [5.2](bank/05_RNN_LSTM_GRU.md#52-long-term-deps-lstm-gru-birnn) (18 MCQs) |
| **Autoencoders** (unit 8) | Reconstruction, encoder and decoder, bottleneck and latent representation, undercomplete vs overcomplete, sparse autoencoders. Denoising autoencoders and the VAE (reparameterisation, KL term) at definition level | Derive or state the reconstruction loss; explain what the bottleneck forces; parameter count of an autoencoder; possibly the VAE loss terms | [Set 3](practice/Section_A_Objective_Sets.md#set-3-autoencoders-vaes-and-transfer-learning); [B12](practice/Section_B_Numericals.md#b12-autoencoder-sizes-and-reconstruction-loss), then [B13](practice/Section_B_Numericals.md#b13-vae-kl-term-and-reparameterisation) |
| **Vanilla RNNs and BPTT** (5.1) | Shared weights, unrolling, many-to-one vs many-to-many, `output` vs `h_n` | Unroll two steps by hand; vanishing-gradient arithmetic | [B6, B9](practice/Section_B_Numericals.md#b6-unroll-an-rnn-for-two-steps); bank [5.1](bank/05_RNN_LSTM_GRU.md#51-sequence-modelling--vanilla-rnns) |
| **Encoder-decoder and Bahdanau / Luong attention** (6.3, 7.1) | Context-vector bottleneck, teacher forcing, exposure bias, additive vs multiplicative | Luong weights and context vector by hand, with a padded position | [B11](practice/Section_B_Numericals.md#b11-luong-attention-by-hand); bank [6.3](bank/06_NLP_Embeddings_Seq2Seq.md#63-seq2seq-encoder-decoder), [7.1](bank/07_Attention_and_Transformers.md#71-bahdanau--luong-attention) |

### Tier 2: one or two marks each, plus a possible numerical

| Topic | What gets asked | Practise |
|---|---|---|
| **Vision Transformers** (unit 7; theory only) | Image patches and patch tokens, patch projection, `[CLS]`, position embeddings, CNN versus ViT (weaker inductive bias, so more data is needed), how a ViT is trained; patch and token counts | [Set 2](practice/Section_A_Objective_Sets.md#set-2-attention-transformers-and-vision-transformers); [B5](practice/Section_B_Numericals.md#b5-vision-transformer-arithmetic) |
| **Text representation and embeddings** (6.1, 6.2) | BoW ignores order, TF-IDF value, unknown token, CBOW averages context, GloVe uses global counts | [B10](practice/Section_B_Numericals.md#b10-tf-idf-and-cbow); bank [6.1](bank/06_NLP_Embeddings_Seq2Seq.md#61-text-representation-tokens-bow-tf-idf), [6.2](bank/06_NLP_Embeddings_Seq2Seq.md#62-word-embeddings-cbow-glove) |
| **Transfer learning and augmentation** (4.5) | Feature extraction vs fine-tuning, which layers to freeze, augment training data only | [B14](practice/Section_B_Numericals.md#b14-transfer-learning-parameter-count); bank [4.5](bank/04_CNNs_and_Transfer_Learning.md#45-transfer-learning--data-augmentation) |
| **CNN arithmetic** (4.1, 4.2, 4.4) | Output size ⌊(n + 2p − k)/s⌋ + 1, parameter count, receptive field, depthwise-separable saving. The most repeated numerical in the course | [B15](practice/Section_B_Numericals.md#b15-cnn-arithmetic); bank [4.1](bank/04_CNNs_and_Transfer_Learning.md#41-cnn-fundamentals-filters-stride-padding-shapes) (5 exam questions) |
| **Optimizers** (2.4, 2.5, 2.6) | Updates per epoch, momentum, AdaGrad → RMSProp → Adam, bias correction | [B16](practice/Section_B_Numericals.md#b16-optimizer-updates-by-hand); bank [2.4](bank/02_Training_and_Optimisers.md#24-gd-variants-batch-sgd-mini-batch), [2.6](bank/02_Training_and_Optimisers.md#26-adagrad-rmsprop-adam-adamw) |
| **Regularisation** (3.2, 3.3, 3.4) | L1 vs L2 update by hand, dropout and BatchNorm in eval mode, Xavier vs He, early stopping | [B17](practice/Section_B_Numericals.md#b17-regularisation-and-initialisation); [Set 4](practice/Section_A_Objective_Sets.md#set-4-pre-mid-sem-revision); bank [unit 3](bank/03_Generalisation_and_Regularisation.md) |

### Tier 3: a single mark at most (skim)

| Topic | Keep in mind |
|---|---|
| Perceptron, XOR, forward pass, activations (unit 1) | XOR needs a hidden layer; a hand forward pass with ReLU; sigmoid/tanh ranges; dead ReLU. [Bank unit 1](bank/01_Foundations.md) |
| Losses and backprop (2.1, 2.2) | MSE vs MAE with outliers; cross-entropy takes logits; chain rule on a tiny network. [Bank unit 2](bank/02_Training_and_Optimisers.md) |
| Bias-variance, double descent, metrics (3.1) | Read the train/test error pattern; precision, recall and F1 on imbalanced data |
| Vanishing / exploding gradients (2.3) | Covered by the RNN material; add gradient clipping by norm |
| Optuna and data splits (3.5) | 19 lab questions, never in an exam. Tune on validation, never on test |
| AlexNet, VGG, ResNet, Inception (4.3, 4.4) | y = F(x) + x; stacked 3×3 filters; 1×1 bottlenecks |
| GANs, diffusion, CLIP, LLM post-training, RAG, quantisation, LoRA | Not in the End Sem syllabus |

**Derivations.** Section B lists derivation as a format, and the portal has none. [Section_B_Derivations](practice/Section_B_Derivations.md) has 13, ordered by priority; do D1 to D5 (RNN gradients, LSTM cell state, √d_k, autoencoder loss, VAE loss) and D6 (backpropagation) first.

## 4. The first questions to do

In this order. It covers every Tier 1 topic and the likely coding slots.

**Coding (12)**
1. Bank 5.2-C1: [Inside One LSTM Cell](bank/05_RNN_LSTM_GRU.md#52-long-term-deps-lstm-gru-birnn)
2. Bank 5.2-C3: Train an LSTM Next-Word Predictor
3. Bank 5.1-C1: [Unroll an RNN by Hand](bank/05_RNN_LSTM_GRU.md#51-sequence-modelling--vanilla-rnns)
4. Practice [P1](practice/Coding_Practice.md#p1-review-summariser-scaled-dot-product-self-attention): scaled dot-product self-attention
5. Practice [P8](practice/Coding_Practice.md#p8-translator-luong-and-bahdanau-attention-with-padding): Luong and Bahdanau attention
6. Bank 6.1-C3: [Flipkart Reviews: TF-IDF](bank/06_NLP_Embeddings_Seq2Seq.md#61-text-representation-tokens-bow-tf-idf)
7. Bank 6.2-C1: [Word Vectors with CBOW](bank/06_NLP_Embeddings_Seq2Seq.md#62-word-embeddings-cbow-glove)
8. Bank 4.1-C1: [Padding-Invariant CNN](bank/04_CNNs_and_Transfer_Learning.md#41-cnn-fundamentals-filters-stride-padding-shapes) (Mid Sem, 120 XP)
9. Bank 2.6-C2: [Optimizer Zoo on a Ravine](bank/02_Training_and_Optimisers.md#26-adagrad-rmsprop-adam-adamw)
10. Bank 4.5-C4: [Partial Fine-Tuning with Two Learning Rates](bank/04_CNNs_and_Transfer_Learning.md#45-transfer-learning--data-augmentation)
11. Practice [P10](practice/Coding_Practice.md#p10-complaint-sorter-fine-tune-a-pretrained-transformer-encoder): fine-tune a pretrained transformer encoder, then bank 7.3-C1: [Build a Mini BERT Encoder](bank/07_Attention_and_Transformers.md#73-multi-head-attention-transformer-layers-bert)
12. Practice [P5](practice/Coding_Practice.md#p5-old-photo-restorer-a-denoising-autoencoder): autoencoder and its reconstruction loss

**Numericals (9)**
13. [B1](practice/Section_B_Numericals.md#b1-self-attention-by-hand): self-attention by hand
14. [B2](practice/Section_B_Numericals.md#b2-causal-mask): causal mask
15. [B11](practice/Section_B_Numericals.md#b11-luong-attention-by-hand): Luong attention
16. [B7](practice/Section_B_Numericals.md#b7-one-lstm-step-by-hand): one LSTM step
17. [B8](practice/Section_B_Numericals.md#b8-lstm-and-gru-parameter-counts-and-shapes): LSTM/GRU parameters and shapes
18. [B10](practice/Section_B_Numericals.md#b10-tf-idf-and-cbow): TF-IDF and CBOW
19. [B3](practice/Section_B_Numericals.md#b3-parameters-of-a-transformer-encoder-layer): transformer parameter count
20. [B12](practice/Section_B_Numericals.md#b12-autoencoder-sizes-and-reconstruction-loss): autoencoder sizes and loss
21. [B15](practice/Section_B_Numericals.md#b15-cnn-arithmetic) and [B16](practice/Section_B_Numericals.md#b16-optimizer-updates-by-hand): CNN arithmetic and optimizer updates

**Objective and theory (6 sittings)**
22. [Set 2](practice/Section_A_Objective_Sets.md#set-2-attention-transformers-and-vision-transformers): attention, transformers, ViT
23. [Set 1](practice/Section_A_Objective_Sets.md#set-1-rnn-lstm-gru-and-text): RNN, LSTM, GRU, text
24. [Set 3](practice/Section_A_Objective_Sets.md#set-3-autoencoders-vaes-and-transfer-learning): autoencoders, VAEs, transfer learning; then [B18](practice/Section_B_Numericals.md#b18-short-conceptual-answers) and [B5](practice/Section_B_Numericals.md#b5-vision-transformer-arithmetic) for the theory answers
25. Bank [5.2 objective questions](bank/05_RNN_LSTM_GRU.md#52-long-term-deps-lstm-gru-birnn) (18) and [7.1](bank/07_Attention_and_Transformers.md#71-bahdanau--luong-attention) (8)
26. Bank [6.3](bank/06_NLP_Embeddings_Seq2Seq.md#63-seq2seq-encoder-decoder) (8) and [6.1](bank/06_NLP_Embeddings_Seq2Seq.md#61-text-representation-tokens-bow-tf-idf) (7)
27. [Set 4](practice/Section_A_Objective_Sets.md#set-4-pre-mid-sem-revision), then re-solve the [Mid Sem quiz](../DL/contests/Deep_Learning_Mid_sem_Quiz.md) and [Contest 1](../DL/contests/Deep_Learning_Contest_1_2024_batch.md)

## 5. Where the evidence is thin

- **Self-attention, transformer fine-tuning, ViT and autoencoders have no portal questions** (the bank has 0 MCQs for 7.2 and nothing for units 7 and 8). Their rank comes from the syllabus sheet, not from past questions. The practice sets were written to fill this gap, and the course's own [transformer worksheet](../DL/syllabus/DL_Resources.md) is the closest thing to official practice for unit 6.
- **Units 7 and 8 are described two ways in the sheet.** The unit summary still names denoising autoencoders, VAE reparameterisation and KL divergence; the topic tree and the revision note stop at undercomplete and sparse autoencoders. This list follows the narrower reading and keeps the VAE at definition level.
- **Contest 2** covered the post-Mid-Sem material and was MCQ only, but just one of its questions was saved, so there is no exam-condition sample for units 5 and 6.
- **Match-the-following, fill-in-the-blank and pseudocode questions** have never appeared on the portal. The sets in `practice/` follow the formats the structure document describes.
