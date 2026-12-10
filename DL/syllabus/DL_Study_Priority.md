# DL — Study Priority List (for the End Sem)

Built from every question on the portal: 358 question appearances (342 unique) across 36 revision quizzes, 4 contest/mid-sem papers and 21 assignment sets. Read it alongside [[DL_Topic_Map]]. Every section number (e.g. [[DL_Topic_Map#7.2 Self-Attention — Dot-Product, Scaled Attention & Positional Encoding|7.2]]) links to that sub-topic's concept list, lectures, notes and practice files.

> **Update, 10 Dec 2026.** The End Sem structure and syllabus have since been published: see [[DL_EndSem_Syllabus]]. Vision Transformers and autoencoders are in the syllabus (theory questions), and the coding paper lists text representation, attention calculations, transformer fine-tuning and autoencoder losses. The up-to-date ranking, with the questions to practise for each topic, is in `../../questions/00_Priority_List.md`. Where this file disagrees with it (for example row 26 below), follow the newer list.

**Assumptions**
- You know the pre-mid-sem syllabus (Topics 1–3 and [[DL_Topic_Map#4.1 CNN Fundamentals — Filters, Stride, Padding & Feature Maps|4.1]]–[[DL_Topic_Map#4.4 ResNet, Inception & Depthwise Separable Convolutions|4.4]]) but aren't fully comfortable with it, so it gets a **focused revision pass** on the patterns that keep coming back, not a skim.
- The End Sem is next and is 40% of the grade. Post-mid-sem topics (transfer learning, RNNs, NLP, attention, transformers) carry **more weight** there, so they come first.
- Contest 1, the Mid Sem quiz and the Mid Sem coding paper are the evidence for what exams ask. Contest 2 only has one saved question.

**Top 5 sub-topics:** [[DL_Topic_Map#7.2 Self-Attention — Dot-Product, Scaled Attention & Positional Encoding|7.2]] self-attention, [[DL_Topic_Map#7.3 Multi-Head Attention, Transformer Layers, Layer Norm & Masked Self-Attention|7.3]] transformer layers, [[DL_Topic_Map#5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs|5.2]] LSTM/GRU, [[DL_Topic_Map#7.1 Attention Mechanisms — Bahdanau (Additive) & Luong (Multiplicative)|7.1]] Bahdanau/Luong attention, [[DL_Topic_Map#6.3 Sequence-to-Sequence Models — Encoder-Decoder & the Context Vector Bottleneck|6.3]] encoder-decoder.

---

## 1. What the data shows

### Questions per sub-topic (all portal questions so far)

| Sub-topic | Unique questions | XP (marks proxy) | In exams (Q / XP) | Question types |
|---|---|---|---|---|
| [[DL_Topic_Map#4.1 CNN Fundamentals — Filters, Stride, Padding & Feature Maps\|4.1]] CNN fundamentals (filters, stride, padding, shapes) | 24 | 311 | 5 / 138 | 16 MCQ, 8 coding |
| [[DL_Topic_Map#2.7 PyTorch Training Workflow — Tensors, Autograd, nn.Module, DataLoader & the Training Loop\|2.7]] PyTorch training workflow | 27 | 204 | 1 / 3 | 19 MCQ, 8 coding |
| [[DL_Topic_Map#2.4 Gradient Descent Variants — Batch, Stochastic & Mini-batch\|2.4]] GD variants (batch, SGD, mini-batch) | 15 | 150 | 8 / 94 | 12 MCQ, 3 coding |
| [[DL_Topic_Map#5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs\|5.2]] Long-term dependencies, LSTM, GRU, BiRNN | 22 | 150 | 0 | 18 MCQ, 4 coding |
| [[DL_Topic_Map#4.5 Transfer Learning, Data Augmentation & CNN Limitations\|4.5]] Transfer learning & data augmentation | 12 | 129 | 0 | 7 MCQ, 5 coding |
| [[DL_Topic_Map#2.1 Loss Functions & Maximum Likelihood — MSE, MAE, Cross-Entropy, Hinge\|2.1]] Loss functions & MLE | 19 | 126 | 5 / 8 | 15 MCQ, 4 coding |
| [[DL_Topic_Map#6.1 Text Representation — Tokenisation, One-Hot, Bag of Words, N-grams & TF-IDF\|6.1]] Text representation (tokens, BoW, TF-IDF) | 11 | 104 | 0 | 7 MCQ, 4 coding |
| [[DL_Topic_Map#2.2 Computational Graphs, Chain Rule & Backpropagation\|2.2]] Computational graphs & backprop | 16 | 99 | 3 / 6 | 13 MCQ, 3 coding |
| [[DL_Topic_Map#3.5 Hyperparameter Tuning with Optuna & Train-Validation-Test Splits (lab)\|3.5]] Optuna & data splits (lab) | 19 | 98 | 0 | 16 MCQ, 3 coding |
| [[DL_Topic_Map#5.1 Sequence Modelling & Vanilla RNNs — Unrolling and BPTT\|5.1]] Sequence modelling & vanilla RNNs | 12 | 89 | 0 | 10 MCQ, 2 coding |
| [[DL_Topic_Map#3.3 Dropout & Batch Normalisation\|3.3]] Dropout & batch norm | 16 | 88 | 3 / 12 | 14 MCQ, 2 coding |
| [[DL_Topic_Map#1.3 Activation Functions — Sigmoid, Tanh, ReLU Family, ELU, GELU & Softmax\|1.3]] Activation functions | 16 | 82 | 5 / 9 | 14 MCQ, 2 coding |
| [[DL_Topic_Map#2.6 Adaptive Optimisers — AdaGrad, RMSProp, Adam & AdamW\|2.6]] AdaGrad, RMSProp, Adam, AdamW | 15 | 79 | 4 / 12 | 13 MCQ, 2 coding |
| [[DL_Topic_Map#2.5 Momentum, Nesterov, EWMA & Learning Rate Scheduling\|2.5]] Momentum, NAG, EWMA, LR scheduling | 14 | 69 | 3 / 4 | 12 MCQ, 2 coding |
| [[DL_Topic_Map#1.1 Introduction to Deep Learning — the Perceptron, Linear Models & XOR\|1.1]] Intro, perceptron, XOR | 11 | 66 | 2 / 6 | 9 MCQ, 2 coding |
| [[DL_Topic_Map#3.2 L1, L2 Regularisation & Weight Decay\|3.2]] L1, L2, weight decay | 8 | 66 | 2 / 8 | 6 MCQ, 2 coding |
| [[DL_Topic_Map#1.2 Shallow Neural Networks & Forward Propagation\|1.2]] Shallow networks & forward pass | 9 | 61 | 6 / 49 | 8 MCQ, 1 coding |
| [[DL_Topic_Map#3.4 Early Stopping & Weight Initialisation — Zero, Random, Xavier, He\|3.4]] Early stopping & initialisation | 11 | 60 | 5 / 18 | 10 MCQ, 1 coding |
| [[DL_Topic_Map#3.1 Bias-Variance, Overfitting, Underfitting, Double Descent & Evaluation Metrics\|3.1]] Bias-variance, overfitting, double descent, metrics | 14 | 59 | 4 / 11 | 13 MCQ, 1 coding |
| [[DL_Topic_Map#4.4 ResNet, Inception & Depthwise Separable Convolutions\|4.4]] ResNet, Inception, depthwise separable | 8 | 52 | 2 / 10 | 7 MCQ, 1 coding |
| [[DL_Topic_Map#6.2 Word Embeddings — CBOW & GloVe\|6.2]] Word embeddings (CBOW, GloVe) | 7 | 42 | 0 | 6 MCQ, 1 coding |
| [[DL_Topic_Map#7.3 Multi-Head Attention, Transformer Layers, Layer Norm & Masked Self-Attention\|7.3]] Multi-head attention, transformer layers, BERT | 2 | 40 | 0 | 2 coding |
| [[DL_Topic_Map#6.3 Sequence-to-Sequence Models — Encoder-Decoder & the Context Vector Bottleneck\|6.3]] Seq2seq encoder-decoder | 8 | 33 | 0 | 8 MCQ |
| [[DL_Topic_Map#7.1 Attention Mechanisms — Bahdanau (Additive) & Luong (Multiplicative)\|7.1]] Bahdanau & Luong attention | 8 | 33 | 0 | 8 MCQ |
| [[DL_Topic_Map#4.2 Pooling, Receptive Field & Translation Invariance\|4.2]] Pooling, receptive field, translation invariance | 7 | 25 | 3 / 12 | 7 MCQ |
| [[DL_Topic_Map#2.3 Gradient Flow — Vanishing & Exploding Gradients\|2.3]] Vanishing / exploding gradients | 7 | 20 | 1 / 1 | 7 MCQ |
| [[DL_Topic_Map#4.3 Classic Architectures — AlexNet, VGG & the Shattered Gradients Problem\|4.3]] AlexNet, VGG, shattered gradients | 4 | 16 | 2 / 8 | 4 MCQ |
| [[DL_Topic_Map#1.4 Universal Approximation Theorem — Depth vs Width\|1.4]], [[DL_Topic_Map#7.2 Self-Attention — Dot-Product, Scaled Attention & Positional Encoding\|7.2]], [[DL_Topic_Map#8.1 Autoencoders, VAEs, GANs & Contrastive Learning (week 6)\|8.1]]–[[DL_Topic_Map#8.4 AI Engineering — RAG, Agents, Quantisation & Edge Deployment (week 11)\|8.4]] | 0 | 0 | 0 | none on the portal yet |

Every question was classified by hand (the mapping is in `_raw/tools/freq.py`), so there are no keyword-matching errors. XP is a rough stand-in for marks: the contests and Mid Sem show XP per question, coding questions use the portal's earnable points (20 per lab question, 40–120 in the Mid Sem coding paper), and revision quizzes use the quiz's total XP divided by its question count. "In exams" counts only Contest 1, the Mid Sem quiz and coding paper, and Contest 2.

### What this means
1. **The newest material has no exam evidence yet.** [[DL_Topic_Map#7.2 Self-Attention — Dot-Product, Scaled Attention & Positional Encoding|7.2]] and [[DL_Topic_Map#7.3 Multi-Head Attention, Transformer Layers, Layer Norm & Masked Self-Attention|7.3]] (self-attention, positional encoding, multi-head attention, transformer layers) were taught in the last two lectures and have almost no practice questions. They are the core of the End Sem, so their priority comes from **syllabus weight**, not frequency.
2. **Post-mid-sem topics have plenty of practice questions** ([[DL_Topic_Map#5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs|5.2]] 22, [[DL_Topic_Map#6.1 Text Representation — Tokenisation, One-Hot, Bag of Words, N-grams & TF-IDF|6.1]] 11, [[DL_Topic_Map#4.5 Transfer Learning, Data Augmentation & CNN Limitations|4.5]] 12), all from revision quizzes and labs. Contest 2 only saved one question, so you haven't been tested on them under exam conditions yet.
3. **The exam format is predictable.** The Mid Sem had two papers: a 30-question MCQ quiz (2–6 XP each, mostly scenario reasoning and small numericals) and a 3-question PyTorch coding paper worth 240 XP. Expect the same split in the End Sem.
4. **Marks concentrate on coding.** One Mid Sem coding question was worth 40–120 XP; one MCQ was worth 2–6. That's why [[DL_Topic_Map#4.1 CNN Fundamentals — Filters, Stride, Padding & Feature Maps|4.1]] (padding-invariant CNN, 120 XP) and [[DL_Topic_Map#2.4 Gradient Descent Variants — Batch, Stochastic & Mini-batch|2.4]] (mini-batch loop, 80 XP) top the exam column, and why [[DL_Topic_Map#2.7 PyTorch Training Workflow — Tensors, Autograd, nn.Module, DataLoader & the Training Loop|2.7]] (the PyTorch training loop) matters even though it's never asked as theory.
5. **The most repeated single question in the course** is "why call `optimizer.zero_grad()` before `loss.backward()`": at least 9 times across quizzes and labs.

---

## 2. Priority list

### 🔴 Priority 1: post-mid-sem core (study first, in this order)

New, heavily weighted in the End Sem, and each builds on the one before.

| # | Sub-topic | Concepts to master | Likely question types |
|---|---|---|---|
| 1 | **[[DL_Topic_Map#5.1 Sequence Modelling & Vanilla RNNs — Unrolling and BPTT\|5.1]] Vanilla RNNs** | RNN cell equation; shared weights; unrolling; BPTT sums gradients over time; many-to-one vs many-to-many; `output` vs `h_n` shapes | Unroll an RNN by hand for 2–3 steps; which tensor feeds the classifier; why longer input doesn't add weights |
| 2 | **[[DL_Topic_Map#5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs\|5.2]] LSTM, GRU, BiRNN** | Vanishing gradients through time; **LSTM gates and cell state**; forget gate ≈ 1; GRU update/reset gates; bidirectional output size 2 × hidden; `pack_padded_sequence` | One LSTM step by hand; output shape of a (bi)LSTM/GRU; "why does the RNN forget the first word"; LSTM next-word coding |
| 3 | **[[DL_Topic_Map#6.1 Text Representation — Tokenisation, One-Hot, Bag of Words, N-grams & TF-IDF\|6.1]] Text representation** | Tokenisation and the unknown token; subword tokenisation; one-hot; **BoW ignores order**; N-grams; **TF-IDF = tf × log(N/df)** | Compute a TF-IDF value; BoW vectors for two reordered sentences; fill-in BoW/TF-IDF code |
| 4 | **[[DL_Topic_Map#6.2 Word Embeddings — CBOW & GloVe\|6.2]] Word embeddings** | `nn.Embedding`; **CBOW** (context → centre, order ignored, building pairs); **GloVe vs CBOW** (global counts vs local windows) | Build CBOW pairs for a window; GloVe vs CBOW conceptual MCQ |
| 5 | **[[DL_Topic_Map#6.3 Sequence-to-Sequence Models — Encoder-Decoder & the Context Vector Bottleneck\|6.3]] Encoder-decoder** | Variable-length translation; **context-vector bottleneck**; step-by-step decoding; teacher forcing and exposure bias | Why accuracy drops with sentence length; why the decoder can't run on the whole target at inference |
| 6 | **[[DL_Topic_Map#7.1 Attention Mechanisms — Bahdanau (Additive) & Luong (Multiplicative)\|7.1]] Bahdanau & Luong attention** | Context vector per decoder step; **additive vs multiplicative scores**; `bmm` score shapes; softmax over source positions; **masking pads with −inf** | Score-shape questions; spot the softmax-dimension bug; additive vs multiplicative cost |
| 7 | **[[DL_Topic_Map#7.2 Self-Attention — Dot-Product, Scaled Attention & Positional Encoding\|7.2]] Self-attention & positional encoding** | Queries, keys, values; **softmax(QKᵀ/√d_k)V**; why scale by √d_k; attention coefficients; **positional encoding** (attention is order-blind) | Compute attention weights for a 2–3 token example; why scaling; sinusoidal encoding; parameter counts |
| 8 | **[[DL_Topic_Map#7.3 Multi-Head Attention, Transformer Layers, Layer Norm & Masked Self-Attention\|7.3]] Multi-head attention & transformer layers** | Multi-head split/concat/project; encoder layer = attention + FFN + residual + **LayerNorm**; LayerNorm vs BatchNorm; **causal mask**; padding mask; BERT inputs ([CLS], [SEP], segment ids, position ids) | Build/complete a transformer encoder in PyTorch (Lab 19 pattern); count embedding parameters; which mask to use where |
| 9 | **[[DL_Topic_Map#4.5 Transfer Learning, Data Augmentation & CNN Limitations\|4.5]] Transfer learning & augmentation** | Feature extraction vs fine-tuning; freezing (`requires_grad=False`); two learning rates; where the head is in ResNet/VGG/AlexNet/EfficientNet; ImageNet preprocessing; augmentation on training data only | Replace a pretrained head (coding); choose a strategy by dataset size/similarity |

### 🟠 Priority 2: pre-mid-sem revision with the most exam weight (do after Priority 1)

Ordered by how many marks they've carried in exams and how often they come back.

| # | Sub-topic | Revise these recurring patterns |
|---|---|---|
| 10 | **[[DL_Topic_Map#4.1 CNN Fundamentals — Filters, Stride, Padding & Feature Maps\|4.1]] CNN fundamentals** (most XP of anything) | **Output size ⌊(n + 2p − k)/s⌋ + 1** and flatten size (asked ≥ 10 times); 'same' vs 'valid' padding; stride doesn't change parameters; **hand convolution with an edge kernel** (6 XP in the Mid Sem); channels-first shapes, `permute` vs `reshape`; the padding-invariant CNN (Mid Sem coding, 120 XP) |
| 11 | **[[DL_Topic_Map#2.7 PyTorch Training Workflow — Tensors, Autograd, nn.Module, DataLoader & the Training Loop\|2.7]] PyTorch training workflow** | The 5-line loop (zero_grad → forward → loss → backward → step); **why zero_grad** (gradients accumulate); `Dataset`/`DataLoader`; `nn.Module`; `CrossEntropyLoss` takes logits + long labels; `eval()` + `no_grad()`. Every coding question needs this. |
| 12 | **[[DL_Topic_Map#2.4 Gradient Descent Variants — Batch, Stochastic & Mini-batch\|2.4]] GD variants** | **Updates per epoch: 1, ⌈N/B⌉, N** (Contest 1 ×3, Mid Sem Q4, Lab Quiz 7); SGD noise; learning rate too large; mini-batch training loop (Mid Sem coding, 80 XP) |
| 13 | **[[DL_Topic_Map#3.3 Dropout & Batch Normalisation\|3.3]] Dropout & batch norm** | Dropout off at inference; BN uses **running statistics in eval mode**; BN over (N, H, W) per channel; forgetting `model.eval()` (asked 8+ times) |
| 14 | **[[DL_Topic_Map#3.4 Early Stopping & Weight Initialisation — Zero, Random, Xavier, He\|3.4]] Early stopping & initialisation** | Symmetry problem with zero/constant init; **Xavier (fan-in + fan-out, tanh) vs He (2/fan_in, ReLU)**; early stopping on validation loss (5 Mid Sem questions) |
| 15 | **[[DL_Topic_Map#2.6 Adaptive Optimisers — AdaGrad, RMSProp, Adam & AdamW\|2.6]] Adaptive optimisers** | AdaGrad's shrinking LR → RMSProp's EWMA → **Adam = momentum + RMSProp**; **bias correction**; Adam on large vs noisy gradients (6 XP in the Mid Sem) |
| 16 | **[[DL_Topic_Map#3.2 L1, L2 Regularisation & Weight Decay\|3.2]] L1 / L2** | **Hand weight update with L2 and L1** (Mid Sem Q11–12, 4 XP each); L1 → sparsity, L2 → shrinkage; `weight_decay` |
| 17 | **[[DL_Topic_Map#4.4 ResNet, Inception & Depthwise Separable Convolutions\|4.4]] ResNet, Inception, depthwise separable** | y = F(x) + x; **degradation problem** (6 XP in the Mid Sem); Inception multi-scale and 1×1 bottlenecks; depthwise + pointwise cost |
| 18 | **[[DL_Topic_Map#3.1 Bias-Variance, Overfitting, Underfitting, Double Descent & Evaluation Metrics\|3.1]] Bias-variance & metrics** | Bias vs variance from error patterns (6 XP); train-test gap; double descent; **precision/recall/F1 on imbalanced data** (the one saved Contest 2 question) |
| 19 | **[[DL_Topic_Map#4.2 Pooling, Receptive Field & Translation Invariance\|4.2]] Pooling & receptive field** / **[[DL_Topic_Map#4.3 Classic Architectures — AlexNet, VGG & the Shattered Gradients Problem\|4.3]] VGG & shattered gradients** | Max vs average pooling for fine edges; receptive field grows with depth; pooling and shift invariance; adaptive pooling for a pretrained head; shattered gradients → identity bypass |
| 20 | **[[DL_Topic_Map#2.1 Loss Functions & Maximum Likelihood — MSE, MAE, Cross-Entropy, Hinge\|2.1]] Losses** / **[[DL_Topic_Map#2.2 Computational Graphs, Chain Rule & Backpropagation\|2.2]] Backprop** | MSE vs MAE with outliers (asked 4+ times); BCE formula and logits; hand backprop through a 1-1-1 sigmoid net (Contest 1 Q13); autograd `x.grad` values |

### 🟢 Priority 3: low effort or low yield (skim last)

| # | Sub-topic | Why it's low priority |
|---|---|---|
| 21 | **[[DL_Topic_Map#2.5 Momentum, Nesterov, EWMA & Learning Rate Scheduling\|2.5]] Momentum, NAG, LR scheduling** | Conceptual MCQs only (1–2 XP). Know velocity, look-ahead and why decay helps. |
| 22 | **[[DL_Topic_Map#2.3 Gradient Flow — Vanishing & Exploding Gradients\|2.3]] Vanishing / exploding gradients** | Already revised through [[DL_Topic_Map#5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs\|5.2]]; add gradient clipping by norm. |
| 23 | **[[DL_Topic_Map#1.1 Introduction to Deep Learning — the Perceptron, Linear Models & XOR\|1.1]]–[[DL_Topic_Map#1.3 Activation Functions — Sigmoid, Tanh, ReLU Family, ELU, GELU & Softmax\|1.3]] Perceptron, forward pass, activations** | Cheap Contest 1 marks: XOR, hand forward pass with ReLU, activation ranges, dead ReLU. One pass is enough. |
| 24 | **[[DL_Topic_Map#3.5 Hyperparameter Tuning with Optuna & Train-Validation-Test Splits (lab)\|3.5]] Optuna & data splits** | 19 lab questions but never in an exam. Remember "tune on validation, never on test" and `log=True`. |
| 25 | **[[DL_Topic_Map#1.4 Universal Approximation Theorem — Depth vs Width\|1.4]] Universal Approximation Theorem** | Never asked directly. Know the one-line statement and depth vs width. |
| 26 | **[[DL_Topic_Map#8.1 Autoencoders, VAEs, GANs & Contrastive Learning (week 6)\|8.1]]–[[DL_Topic_Map#8.4 AI Engineering — RAG, Agents, Quantisation & Edge Deployment (week 11)\|8.4]] Autoencoders, diffusion, LLMs, RAG** | In the handbook but not taught as of 1 Dec 2026, with no questions. Ask the instructor whether any of it is in the End Sem; if autoencoders/VAEs are, move them into Priority 1. |

---

## 3. The "general questions": patterns that keep repeating

Know these cold. Each has come up at least twice.

| Pattern | Formula / key idea | Seen in |
|---|---|---|
| Why `optimizer.zero_grad()` before `loss.backward()` | gradients accumulate across `.backward()` calls | Quiz 9 Q1, Lab Quiz 6 Q6, 7 Q7, 8 Q6, 9 Q4, 10 Q1, 11 Q8, 12 Q4, DL_02, Lab_12 Q6 |
| Conv / pool output size, flatten size | ⌊(n + 2p − k)/s⌋ + 1; C × H × W | Quiz 12 Q3–4, Lab Quiz 11 Q9–12, Lab Quiz 12 Q10/12, Lab_11, Mid Sem Q20–21, Mid Sem coding Q3 |
| Updates per epoch | batch 1, mini-batch ⌈N/B⌉, SGD N | Contest 1 Q8/14/15, Lab Quiz 7 Q1, Mid Sem Q4 |
| `model.eval()` with dropout and batch norm | dropout off; BN uses running mean/var | Quiz 9 Q3/6, Quiz 10 Q4, Lab Quiz 10 Q2/5, Lab Quiz 12 Q5/14, Mid Sem Q13/Q30, Lab_13 Q2 |
| AdaGrad → RMSProp → Adam | accumulator shrinks LR; EWMA fixes it; Adam = momentum + RMSProp + bias correction | Quiz 7 Q4, Quiz 8 Q3, Lab Quiz 8 Q3/4/7/11/12, Contest 1 Q5/23/24, Mid Sem Q14 |
| Xavier vs He, symmetry | Xavier 2/(fan_in + fan_out) for tanh; He 2/fan_in for ReLU; identical weights never diverge | Quiz 11 Q2–5, Mid Sem Q15–18 |
| XOR needs a nonlinear hidden layer | not linearly separable | Quiz 1 Q4, Quiz 2 Q4, Contest 1 Q3, Mid Sem Q6, Lab_13 Q8 |
| Hand forward pass / backprop | ReLU/sigmoid by hand; chain rule | Lab Quiz 2 Q1, Contest 1 Q4/11/13, Lab Quiz 6 Q2/4, Lab Quiz 8 Q9 |
| MSE vs MAE with outliers | MSE squares errors, MAE is robust | Quiz 4 Q3, Contest 1 Q17/18/22 |
| L1 vs L2 | L1 → exact zeros; L2 → shrink; hand update | Quiz 10 Q1/3/6, Mid Sem Q11/12 |
| Train-test gap = overfitting | high variance; regularise | Lab Quiz 9 Q1/3, Mid Sem Q7, Lab_08, Lab_18 Q3 |
| RNN forgets early words | gradients shrink through time → LSTM/GRU | Quiz 17 Q5/7/8, Lab Quiz 14 Q6/8/9/10, Lab_18 Q1 |
| Context-vector bottleneck → attention | one fixed vector can't hold a long sentence | Quiz 19 Q3/6, Lab Quiz 16 Q1/2/4 |
| BoW ignores order | "dog bites man" = "man bites dog" | Quiz 18 Q2, Lab Quiz 15 Q1, Quiz 16 Q3 |

## 4. Most important questions to prepare (by expected marks)

1. **One PyTorch coding problem.** The Mid Sem coding paper was 240 XP for three questions: a feed-forward forward pass (40), a mini-batch training loop (80) and a CNN with shape arithmetic (120). For the End Sem, expect the same style on newer material: an RNN/LSTM model (Lab_15, Lab_16), a transfer-learning head swap (Lab_14) or a transformer encoder (Lab_19).
2. **Self-attention numericals:** compute scaled dot-product weights for a small example, apply a causal or padding mask, and count parameters (embeddings, heads).
3. **Attention and seq2seq reasoning:** additive vs multiplicative, score shapes, the bottleneck, teacher forcing.
4. **LSTM/GRU:** gate roles, one step by hand, output shapes for (bi)directional layers.
5. **CNN numericals:** output and flatten sizes, hand convolution (a 6-XP Mid Sem question), Inception cost, depthwise separable savings.
6. **Regularisation and optimiser numericals:** L1/L2 weight updates, Adam behaviour, updates per epoch.
7. **Text representation numericals:** TF-IDF values, BoW vectors, CBOW pairs.
8. **Short scenario MCQs** (the 6-XP Mid Sem ones): bias vs variance from error patterns, ResNet vs plain degradation, eval-mode bugs.

## 5. Suggested study sequence

1. **RNN → LSTM/GRU** ([[DL_Topic_Map#5.1 Sequence Modelling & Vanilla RNNs — Unrolling and BPTT|5.1]]–[[DL_Topic_Map#5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs|5.2]]). Finish by redoing Lab_15 and Lab_16 and Lab Quiz 14.
2. **Text → embeddings → encoder-decoder** ([[DL_Topic_Map#6.1 Text Representation — Tokenisation, One-Hot, Bag of Words, N-grams & TF-IDF|6.1]]–[[DL_Topic_Map#6.3 Sequence-to-Sequence Models — Encoder-Decoder & the Context Vector Bottleneck|6.3]]). Do the TF-IDF and CBOW labs (Lab_17), then Quiz 19 and Lab Quiz 16 Q1–4.
3. **Attention → self-attention → transformers** ([[DL_Topic_Map#7.1 Attention Mechanisms — Bahdanau (Additive) & Luong (Multiplicative)|7.1]]–[[DL_Topic_Map#7.3 Multi-Head Attention, Transformer Layers, Layer Norm & Masked Self-Attention|7.3]]). Work a small QKᵀ/√d example by hand, then Lab_19 (mini BERT).
4. **Transfer learning** ([[DL_Topic_Map#4.5 Transfer Learning, Data Augmentation & CNN Limitations|4.5]]): Lab_14.
5. **Revision sprint:** re-solve the Mid Sem quiz and Contest 1 from `../contests/`, redo the three Mid Sem coding questions, and drill the patterns in section 3. Most revision quizzes were never attempted, so their answers aren't saved; check your working against the notes.
6. **Skim** Priority 3, and ask whether any of [[DL_Topic_Map#8.1 Autoencoders, VAEs, GANs & Contrastive Learning (week 6)|8.1]]–[[DL_Topic_Map#8.4 AI Engineering — RAG, Agents, Quantisation & Edge Deployment (week 11)|8.4]] is in the End Sem.
