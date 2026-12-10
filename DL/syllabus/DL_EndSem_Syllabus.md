# DL End Sem: exam structure and syllabus

Source: the "Deep Learning End-Semester Examination Structure & Syllabus" document and its syllabus sheet, shared in the section's chat space on 3 Dec 2026 and revised on 8 Dec 2026. The revision removed parts of the exam structure that were causing confusion and narrowed the coverage of autoencoders and Vision Transformers. This file records the revised version as read on 10 Dec 2026.

See also: [[DL_Topic_Map]], [[DL_Study_Priority]], [[DL_Resources]], and the question priority list in `../../questions/00_Priority_List.md`.

## 1. Exam structure

Course code CSA01C3302 · B.Tech CS & AI · Batch 2024 · Semester V · 100 marks

| Component | Marks | Duration | Details |
|---|---|---|---|
| System-based coding examination | 60 | 1 h 30 min | Four coding questions |
| Written examination | 40 | 1 h 30 min | Calculator allowed. Two sections |

**Written paper**

| Section | Question type | Questions | Marks |
|---|---|---|---|
| A | Multiple-choice | 5 | 5 |
| A | Match the following | 5 | 5 |
| A | Fill in the blanks | 5 | 5 |
| A | True / false | 5 | 5 |
| B | Conceptual and numerical: short analytical answers, derivations, comparison and architecture problems, coding or pseudocode | | 20 |

**Weightage:** topics covered in lectures after the Mid Sem carry more weight than those covered before it.

## 2. Units

Lecture numbers are the instructor's own numbering (the lecture-content Drive folders), not the portal's.

| Unit | Lectures | Core coverage | Question formats |
|---|---|---|---|
| 1. Feed-Forward Neural Networks | 1-4 | Perceptron, linear models, XOR, shallow networks, activation functions, loss functions, backpropagation and gradient flow | MCQ, derivation, short analysis, pseudocode, coding |
| 2. Neural-Network Optimization | 5-6 | Gradient-descent variants, learning-rate schedules, momentum, NAG, AdaGrad, RMSProp, Adam and AdamW | MCQ, numerical update, comparison, pseudocode, coding, architecture |
| 3. Generalization and Regularization | 7-9 | Bias-variance analysis, double descent, L1/L2, dropout, batch normalization, early stopping and initialization | MCQ, conceptual analysis, method selection, pseudocode, coding, numerical |
| 4. Convolutional Neural Networks | 10-12 | CNN fundamentals, AlexNet, VGG, ResNet, Inception, separable convolutions, transfer learning and augmentation | MCQ, numerical, architecture design, pseudocode, coding |
| 5. Sequence Modelling and NLP | 13-16 | RNNs, LSTM, GRU, bidirectional networks, text representations, embeddings, encoder-decoder models and attention | MCQ, sequence tracing, attention analysis, pseudocode, coding, numerical |
| 6. Transformers | 17-19 | Self-attention, positional encoding, multi-head attention, transformer layers, model families and pretraining objectives | MCQ, attention calculation, architecture, Bahdanau, Luong, self-attention, pseudocode, coding, numerical |
| 7. Vision Transformers | 20 | Image patches, patch projections, CLS token, positional embeddings, ViT architecture and comparison with CNNs | MCQ, architecture, design, CNN-versus-ViT, training, theory basics |
| 8. Autoencoders and VAEs | 21-23 | Undercomplete, sparse and denoising autoencoders; latent spaces, VAE reparameterization, KL divergence and generation | MCQ, loss derivation, latent space, theory basics |

Units 7 and 8 list no coding or numerical format: they are theory, architecture and loss-derivation questions.

**Coding question and pseudocode coverage** (as written in the sheet)

- Forward and backward propagation
- Optimizer updates; advanced optimizers
- CNN; CNN output dimensions and receptive fields
- Text representation: TF-IDF, CBOW, bag of words
- RNN and LSTM sequence processing
- Attention calculations
- Transformer fine-tuning
- Transfer learning
- Autoencoder losses

## 3. Topic tree

The sheet's "complete topic-level source data used to construct the examination syllabus".

| Module | Topic group | Topics |
|---|---|---|
| Feed Forward Neural Network | Introduction to Neural Networks | The Perceptron; Linear Models; The XOR Problem; Shallow Neural Network; Forward Propagation Network |
| | Activation Functions | Sigmoid; Tanh; ReLU and Leaky ReLU; ELU; Softmax Function |
| | Universal Approximation | Universal Approximation Theorem; Depth trade-off; Width trade-off |
| | Loss Functions | Maximum Likelihood Estimation; MSE; MAE; Cross-entropy loss |
| | Backpropagation | Computational Graphs; Chain rule; Forward Pass; Backward Pass; Backpropagation Algorithm |
| | Gradient Flow | Gradient Flow; Vanishing Gradients; Exploding Gradients |
| Neural Network Optimization | Types of Gradient Descent | Vanilla GD; Stochastic GD; Mini-batch GD |
| | Learning Rate Optimization | Fixed Learning Rate; Learning Rate Scheduling |
| | Momentum-Based Methods | EWMA; SGD with Momentum; Nesterov Accelerated Gradient |
| | Adaptive Learning Rate Methods | AdaGrad; RMSProp; Adam |
| Regularization Techniques | Bias-Variance Analysis | Underfitting; Overfitting; Bias-Variance Tradeoff; Double Descent |
| | Regularization Methods | L1; L2; Dropout; Batch Normalization; Early Stopping |
| | Normalization & Initialization | Zero; Constant; Random; He; Xavier initialization |
| Convolutional Neural Networks | CNN Fundamentals | Filters / Kernels; Stride; Padding; Feature Maps; Pooling; Receptive Field; Translation Invariance |
| | Classic Architectures | AlexNet; VGG |
| | Deep CNN Architectures | The Shattered Gradients Problem; Residual Connections; ResNet; Inception Networks; Depthwise Separable Convolutions |
| | Transfer Learning | Pretrained Models; Feature Extraction; Layer Freezing; Data Augmentation; CNN Limitations (Motivation for ViT) |
| Sequence Modeling | Recurrent Neural Networks | Sequential Data Intuition; RNN Unrolling; Long-Term Dependencies |
| | Gated Architectures | LSTM; GRU |
| | Sequence-to-Sequence Models | Encoder-Decoder Architecture; Context Vector Bottleneck |
| | Attention Mechanism | Bahdanau Attention (Additive); Luong Attention (Multiplicative) |
| NLP Fundamentals | Text Representation | Tokenization; Bag of Words; TF-IDF |
| | Word Embeddings | Word Embeddings; CBOW; Embedding Applications |
| Transformers | Self-Attention | Dot-Product Self-Attention; Scaled Self-Attention; Attention Coefficients; Positional Encoding |
| | Transformer Architecture | Multi-Head Attention; Transformer Layers; Layer Normalization; Masked (Causal) Self-Attention; Cross-Attention |
| | Transformer Families | Encoder-Only Models (basic); Decoder-Only Models (basic) |
| Vision Transformers (ViT) | Vision Transformers | Image patches; patch tokens; causal masking |
| Autoencoders | | Input reconstruction; Decoder |
| | Undercomplete Autoencoders | Bottleneck; latent representation |
| | Sparse Autoencoders | Sparse Autoencoders |

**Differences worth noticing**

- The topic tree for units 7 and 8 is much shorter than their "core coverage" line in section 2. The tree stops at patches and patch tokens for ViT, and at undercomplete and sparse autoencoders; it does not list denoising autoencoders, VAEs, the reparameterization trick or KL divergence, which the coverage line still names. Prepare the tree's topics properly and know the others at a definition level.
- GloVe, bidirectional RNNs and AdamW are in lectures or in the coverage line but not in the tree.
- Not in the syllabus at all: GANs, contrastive learning, diffusion, CLIP as a separate topic, LLM post-training, RAG, quantisation, LoRA.

## 4. Earlier exam syllabi

**Contest 1** (11 Sep 2026, online, calculators allowed)

- Feed Forward Neural Network: perceptron, linear models, XOR, shallow network, forward propagation
- Activation functions: sigmoid, tanh, ReLU and Leaky ReLU, ELU, softmax; Universal Approximation Theorem, depth, width
- Loss functions: MSE, MAE, cross-entropy
- Backpropagation: computational graphs, chain rule, forward and backward pass, the algorithm, gradient flow, vanishing and exploding gradients
- Optimization: vanilla GD, SGD, mini-batch GD; fixed learning rate and scheduling; EWMA, SGD with momentum, NAG; AdaGrad, RMSProp, Adam

**Contest 2** (22 Nov 2026, MCQ only)

- Transfer learning: pretrained models, feature extraction, layer freezing, data augmentation, CNN limitations (motivation for ViT)
- Recurrent neural networks: sequential data intuition, RNN unrolling, long-term dependencies
- Gated architectures: LSTM, GRU, bidirectional RNNs
- Text representation: tokenization, bag of words, TF-IDF
- Word embeddings: word embeddings, CBOW, embedding applications
- Sequence-to-sequence models: encoder-decoder architecture, context vector bottleneck
- Attention mechanism: Bahdanau (additive), Luong (multiplicative)
