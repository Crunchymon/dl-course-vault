# DL Syllabus — Deep Learning (handbook outline)

Source: the programme handbook pages, [[syllabus/DL_Syllabus_Deep_Learning.pdf|DL_Syllabus_Deep_Learning.pdf]]. There is no separate exam-wise syllabus doc for this subject. For what each exam actually covered, see the exam-coverage table in [[DL_Topic_Map]].

---

## 1. Course details

| Field | Value |
|---|---|
| Course title | Deep Learning |
| Course code | CSA332 |
| Programme | BTech CS & AI · BTech CS & DS (Batch 2024, NST) |
| Credits | 4 |
| LTP | 2-0-4 |
| Mode | Regular classroom |
| Period | 11 weeks |
| Academic year and semester | 2026-27, Semester 5 |
| Category | Core |
| Portal courses | DL - E (lectures) and DL Lab 1 - E (labs) |

**Pre-requisites:** Mathematics II (Probability & Statistics), Data Structures & Algorithms, Mathematics III (Linear Algebra and Calculus), Introductory AI / Machine Learning.

## 2. Subject overview

- **Vision:** develop "AI Engineers" with both the mathematical intuition to understand representation limits and the engineering skills to build scalable, grounded AI products.
- **Relevance:** deep learning powers today's AI in computer vision, NLP and generative modelling.
- **Approach:** mathematical understanding, architectural intuition and applied practice through structured labs, from basic neural networks up to attention, transformers and LLMs.

**Guiding questions**
- How do linear algebra and probability shape the mechanics of deep learning models?
- What optimisation strategies let deep networks learn efficiently?
- How do CNNs, RNNs and Transformers model complex data?
- How can regularisation and autoencoders improve representation learning?
- What are the limits, risks and emerging frontiers of large-scale AI systems?

## 3. Educational objectives

- **Understand:** first principles (Universal Approximation, generalisation gaps in high dimensions); the link between State-Space Models (SSMs/Mamba) and linear attention; forward/backward diffusion and multimodal CLIP.
- **Apply:** design, train and fine-tune modern architectures, including GNNs and latent-variable models; build RAG systems and ReAct-style agentic workflows; implement LLM post-training from reward modelling to DPO.
- **Analyze:** benchmarks such as MMLU and GPQA; LLM scaling-law trade-offs (compute, data, parameters); edge deployment with INT4/INT8 quantisation (QAMR) and budget forcing.
- **Evaluate:** which architecture (CNN, RNN, Transformer, Autoencoder) suits which vision, speech or language task.
- **Create:** end-to-end deep learning solutions in modern frameworks, from feedforward to transformer models.

## 4. Learning outcomes

| Domain | Outcomes |
|---|---|
| Skills | Design, implement and train deep networks in PyTorch/TensorFlow; apply optimisers and regularisation; fine-tune CNNs, RNNs, Autoencoders and Transformers |
| Knowledge | Theory of neural networks, activation functions and optimisation; structure of CNNs, RNNs, Autoencoders and Transformers; backpropagation and gradient descent |
| Attitudes / values | Interplay of theory, design and experiment; curiosity about evolving architectures; ethics, transparency and interpretability |

## 5. Programme outline (week plan)

| Week | Content | Activity / out-of-class | Assignments / assessments |
|---|---|---|---|
| 1 | Linear Algebra & Probability; Approximation Theory: SVD, PCA, Bayes; Universal Approximation Theorem | NumPy matrix ops; build XOR network; proof worksheet on representation limits | Same as activity |
| 2–3 | Perceptron, UAT, ANN, feedforward networks, backpropagation, chain rule, learning-rate decay and training mechanics; generalisation theory; scaling rules; activation functions, dropout, optimisers | Gradients, computational graphs; learning in high dimensions; optimal LR scaling | Derive gradient updates; problem set on generalisation bounds; build an NN from scratch |
| 4 | CNNs and vision algorithms: image convolution, feature extraction, architectures | Image convolution, feature extraction, architecture | CNN-based digit recognition, image augmentation |
| 5 | Sequence modelling, encoder-decoder architecture, RNNs/LSTMs: linear recurrent networks and gating; vanishing and exploding gradients; long-term dependencies | Same as content | Build an RNN/LSTM; construct a simple gated recurrent unit |
| 6 | Autoencoders (VAEs); GAN basics; similarity-based representation learning | Denoising and variational AEs; GAN training; contrastive learning (SimCLR) | VAE latent-space visualisation; contrastive learning notebook |
| 7–8 | Transformers in depth; types of attention and self-attention; Vision Transformers: multi-head attention, encoder-decoder stacks, positional encoding | Same as content | Build a mini-transformer; attention-map visualisation lab |
| 9 | Generative AI: diffusion models (DDPM); multimodal learning (CLIP); forward/backward noising; text-to-image architectures | Same as content | Implement a 1D diffusion model; fine-tune a CLIP-style model |
| 10 | LLM tools, scaling laws; post-training (RLHF, DPO, RLVR): compute-optimal scaling, alignment via human/AI feedback | Same as content | DPO lab on a preference dataset; reward model vs DPO; scaling-law worksheet (MMLU/GPQA numbers) |
| 11 | AI engineering: RAG, quantisation and edge deployment: vector databases, tool-using agents, INT4/INT8 compression (QLoRA/QAMR), 2-bit and 4-bit quantisation* | Same as content | Build a production RAG pipeline; quantisation-aware fine-tuning experiment |

\* Covered if time permits.

As taught (see [[DL_Topic_Map]]): weeks 1–5 and 7–8 have been lectured, with an extra block on NLP text representation and word embeddings between RNNs and attention. Weeks 6 and 9–11 had not been lectured as of 1 Dec 2026.

## 6. Evaluation criteria

| Component | Weight |
|---|---|
| In-class / post-class assignments | 5% |
| Contest | 10% |
| Projects | 25% |
| Mid Semester | 20% |
| End Semester | 40% |

## 7. Readings and references

**Primary text**
- Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023. Free online: [udlbook.github.io/udlbook](https://udlbook.github.io/udlbook)

**Reference**
- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016. Free online: [deeplearningbook.org](https://www.deeplearningbook.org/)
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.), O'Reilly, 2023.
- François Chollet, *Deep Learning with Python* (2nd ed.), Manning, 2021.

**Videos / online**
- Deep Learning Specialization, Andrew Ng, Coursera (DeepLearning.AI)
- MIT OpenCourseWare 6.S191, Introduction to Deep Learning
- NPTEL Deep Learning (CS7015), Prof. Mitesh Khapra, IIT Madras

**Other resources**
- Course management system for lecture slides, lab notebooks and assignment submissions
- Discussion: Slack / Gmail
- Kaggle / Colab for coding assignments and training notebooks
