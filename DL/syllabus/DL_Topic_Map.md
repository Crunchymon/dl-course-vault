# DL — Topic Map (Topics → Sub-topics → Concepts)

Deep Learning (DL - E lectures + DL Lab 1 - E), 2024 batch, odd semester 2026.

**See also:** [[DL_Study_Priority]], which says what to study first.

**How to read this**
- `##` **Topic** = course module (from the handbook's Programme Outline, plus one block the lectures added: NLP and word embeddings)
- `###` **Sub-topic** = lecture-level unit (grouped from the portal lecture titles)
- bullets = **Concepts** (handbook wording, filled out with what the lectures, quizzes, contests and labs actually test)
- The italic line under each sub-topic says where to study and practise it:
  - **Lec** = main-course lecture number on the portal (each number links to that lecture's page)
  - **Lab** = DL Lab lecture number on the portal
  - **Notes** = files in `../notes/` (Lectures 4, 5 and 8, and lab notebooks 3, 5, 6, 8). Lectures 1–3 only have Google Drive folders, linked as "Drive". The `.ipynb` and `.pptx` files open as attachments in Obsidian. Lectures 6–7 and 9–26 had no notes uploaded.
  - **Exams** = which exam is likely to include it: C1 = Contest 1, MS = Mid Sem, C2 = Contest 2. Every sub-topic is in the End Sem (ES).
  - **Practice** = files in `../quizzes/`, `../contests/`, `../assignments/`. Each of those files links back to the original question on the portal.

**Sources:** [[syllabus/DL_Syllabus|DL_Syllabus.md]] (handbook outline; original [[syllabus/DL_Syllabus_Deep_Learning.pdf|DL_Syllabus_Deep_Learning.pdf]]), portal lecture titles and topic tags, the notes in `../notes/`, and every quiz, contest and assignment question. There is no exam-wise syllabus doc for this subject.

**Exam coverage at a glance**

| Exam | Date | Covers |
|---|---|---|
| Contest 1 | 11 Sep 2026 | Topics 1–2 (Lec 1–9: foundations, losses, backprop, optimisers) |
| Mid Sem (quiz + coding) | 14 Oct 2026 | Topics 1–3 and 4.1–4.4, plus transfer learning from 4.5 (Lec 1–18) |
| Contest 2 | 22 Nov 2026 | Probably 4.5 through 7.1, plus the start of 7.2 (Lec 19–24). Only one question (on metrics, 3.1) was saved, so this is uncertain |
| End Sem | after 1 Dec 2026 | Whole course, 40% of the grade |

Exam coverage is inferred: no exam-wise syllabus exists, so each exam is taken to cover the lectures held before its date, checked against the topics its questions actually test.

---

## 1. Neural Network Foundations (handbook weeks 1–3)

### 1.1 Introduction to Deep Learning — the Perceptron, Linear Models & XOR
*Lec [1](https://my.newtonschool.co/course/v0lmd610dxck/lecture/4j1n1x5pa6ov) · Lab [1](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/6sh9e2tmwwcd) · Notes: [Drive (Lec 1–2)](https://drive.google.com/drive/folders/1EJ4LIZ6UbzzdN1uDtKMGoF8tXoo0av18?usp=drive_link) · Exams: C1, MS · Practice: [[quizzes/Quiz_01_Deep_Learning_DL|Quiz_01]], [[quizzes/Lab_Quiz_01_Deep_Learning_DL|Lab_Quiz_01]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_01_Deep_Learning_DL_Feed_Forward_Neural_Network_Intro|Lab_01]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Machine learning vs deep learning: hand-crafted features vs learned representations
- AlexNet (2012) as the start of the deep learning era, and the credit/visibility case study
- The perceptron: weighted sum + bias → step threshold → binary output
- Linear models y = wx + b; role of the bias (shifts the decision boundary)
- Decision boundary of a linear model is a line (2D) / hyperplane
- The XOR problem: not linearly separable, so a single perceptron (or any stack of purely linear layers) can't solve it
- Perceptron learning rule vs gradient descent with a sigmoid neuron (AND gate lab)
- Lab skill: NumPy perceptron; XOR needs a hidden layer (Lab 13 'Gate Alarm')

### 1.2 Shallow Neural Networks & Forward Propagation
*Lec [2](https://my.newtonschool.co/course/v0lmd610dxck/lecture/buy34i1yhuqb) · Lab [1](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/6sh9e2tmwwcd), [2](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/tmv242d3tv9o) · Notes: [Drive (Lec 1–2)](https://drive.google.com/drive/folders/1EJ4LIZ6UbzzdN1uDtKMGoF8tXoo0av18?usp=drive_link) · Exams: C1, MS · Practice: [[quizzes/Quiz_02_Shallow_Neural_Network|Quiz_02]], [[quizzes/Lab_Quiz_02_Forward_Propagation_Network_Revision|Lab_Quiz_02]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[contests/Deep_Learning_Mid_Sem_Assignment|Mid_Sem_Assignment]]*
- Shallow network: input → one hidden layer → output
- Forward propagation order: weighted sum → activation, layer by layer from input to output
- Hand-computing a forward pass with ReLU/sigmoid units (1-1-1 and 2-1-1 networks)
- Counting trainable weights and biases from a network diagram
- How a nonlinear hidden layer lets a shallow network solve XOR
- Lab skill: feed-forward network and forward pass in PyTorch (Mid Sem coding Q1)

### 1.3 Activation Functions — Sigmoid, Tanh, ReLU Family, ELU, GELU & Softmax
*Lec [2](https://my.newtonschool.co/course/v0lmd610dxck/lecture/buy34i1yhuqb), [3](https://my.newtonschool.co/course/v0lmd610dxck/lecture/v3xwt7ozuzqu) · Lab [3](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/2g2c6bvm1plx), [4](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/mr5jimhy1qz7) · Notes: [Drive (Lec 1–2)](https://drive.google.com/drive/folders/1EJ4LIZ6UbzzdN1uDtKMGoF8tXoo0av18?usp=drive_link), [Drive (Lec 3)](https://drive.google.com/drive/folders/1dFwGfgOvE9a-1veKjbuvSMYV3qb5Swe5?usp=drive_link), [[notes/Lab_Lecture_03_Notes.ipynb|Lab 3 notebook]] · Exams: C1, MS · Practice: [[quizzes/Quiz_02_Shallow_Neural_Network|Quiz_02]], [[quizzes/Quiz_03_ELU|Quiz_03]], [[quizzes/Lab_Quiz_03_Activation_Functions|Lab_Quiz_03]], [[quizzes/Lab_Quiz_04_ReLU_and_Leaky_ReLU|Lab_Quiz_04]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[assignments/Lab_02_Activation_Functions_Sigmoid_Tanh_Post_Class|Lab_02]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Why nonlinearity: stacked linear layers collapse into one linear layer
- Sigmoid: range (0, 1), σ(0) = 0.5, probability output for binary classification; saturation
- Tanh: range (−1, 1), zero-centred, so it usually trains faster than sigmoid in hidden layers; saturates at large |z|
- Saturation → vanishing gradients for sigmoid/tanh
- ReLU max(0, z); Leaky ReLU max(αz, z); the dead ReLU problem and how Leaky ReLU fixes it
- ELU α(e^z − 1) for z < 0 (e.g. ELU(−2) ≈ −0.86 vs ReLU 0); GELU
- Output ranges of linear, sigmoid, tanh, ReLU
- Softmax: exponentiate then normalise; used only at the multi-class output layer

### 1.4 Universal Approximation Theorem — Depth vs Width
*Lec [4](https://my.newtonschool.co/course/v0lmd610dxck/lecture/qg00sebsz45y) · Lab [5](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/1e8swhtg3x3w) · Notes: [[notes/Lecture_04_Whiteboard.pdf|Lec 4 whiteboard]] · Exams: C1, MS · Practice: none on the portal yet*
- Universal Approximation Theorem: one hidden layer with enough units can approximate any continuous function
- Width trade-off: a shallow net may need exponentially many units
- Depth trade-off: deeper networks represent some functions far more efficiently
- Representation limits of linear models (links to XOR in 1.1)
- Handbook week 1 also lists linear algebra and probability (SVD, PCA, Bayes) as background; not lectured separately
- No portal question tests UAT directly; the closest are Quiz_02 Q4, Mid Sem Q6 and Lab_13 Q8 (XOR needs a nonlinear hidden layer)

---

## 2. Training Neural Networks — Losses, Backpropagation & Optimisers (handbook weeks 2–3)

### 2.1 Loss Functions & Maximum Likelihood — MSE, MAE, Cross-Entropy, Hinge
*Lec [3](https://my.newtonschool.co/course/v0lmd610dxck/lecture/v3xwt7ozuzqu), [4](https://my.newtonschool.co/course/v0lmd610dxck/lecture/qg00sebsz45y), [5](https://my.newtonschool.co/course/v0lmd610dxck/lecture/f3ll5mm407h3) · Lab [5](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/1e8swhtg3x3w) · Notes: [Drive (Lec 3)](https://drive.google.com/drive/folders/1dFwGfgOvE9a-1veKjbuvSMYV3qb5Swe5?usp=drive_link), [[notes/Lecture_04_Whiteboard.pdf|Lec 4 whiteboard]], [[notes/Lecture_05_Whiteboard.pdf|Lec 5 whiteboard]], [[notes/Lab_Lecture_05_Notes.ipynb|Lab 5 notebook]] · Exams: C1, MS · Practice: [[quizzes/Quiz_04_Mean_Squared_Error_MSE|Quiz_04]], [[quizzes/Lab_Quiz_05_Universal_Approximation_Theorem|Lab_Quiz_05]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[assignments/DL_01_Mean_Squared_Error_MSE_Mean_Absolute_Error_MAE_Cro|DL_01]], [[assignments/Lab_03_Universal_Approximation_Theorem_Depth_trade_off_Wi|Lab_03]], [[assignments/Lab_12_Deep_Learning_coding_questions|Lab_12]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Maximum likelihood estimation; minimising negative log-likelihood instead of maximising likelihood
- Gaussian likelihood with fixed variance → MSE
- MSE: squares errors, smooth, gradient grows with the error, very sensitive to outliers
- MAE: absolute error, robust to outliers
- Binary cross-entropy −[y log p + (1 − y) log(1 − p)]; huge loss for a confident wrong prediction
- Minimising BCE = maximising the Bernoulli likelihood
- Categorical cross-entropy; why the loss takes raw logits (log_softmax inside); BCEWithLogitsLoss for numerical stability
- Why MSE trains worse than cross-entropy for classification
- Hinge loss max(0, 1 − y·f(x)); zero for confidently correct points
- Choosing loss and output head for regression / binary / multi-class
- Lab skill: NumPy BCE with clipping; BCE vs MSE experiment

### 2.2 Computational Graphs, Chain Rule & Backpropagation
*Lec [5](https://my.newtonschool.co/course/v0lmd610dxck/lecture/f3ll5mm407h3), [6](https://my.newtonschool.co/course/v0lmd610dxck/lecture/pk36hdsnpffr) · Lab [6](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/9die5rx6vhr6) · Notes: [[notes/Lecture_05_Whiteboard.pdf|Lec 5 whiteboard]], [[notes/Lab_Lecture_06_Notes.ipynb|Lab 6 notebook]] · Exams: C1, MS · Practice: [[quizzes/Quiz_04_Mean_Squared_Error_MSE|Quiz_04]], [[quizzes/Quiz_05_Chain_rule|Quiz_05]], [[quizzes/Lab_Quiz_06_Backpropagation|Lab_Quiz_06]], [[quizzes/Lab_Quiz_08_Gradient_Flow|Lab_Quiz_08]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/DL_02_Chain_rule_Forward_Pass_Backward_Pass_Backpropagat|DL_02]], [[assignments/Lab_04_Backpropagation_Computational_Graphs_Chain_rule_Fo|Lab_04]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]], [[assignments/Lab_12_Deep_Learning_coding_questions|Lab_12]]*
- Computational graph: nodes are operations, edges carry values forward and gradients backward
- Forward pass computes outputs and loss; backward pass computes gradients
- Chain rule ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w
- Backpropagation reuses intermediate gradients from output to input (efficiency)
- Hand backprop through a 1-1-1 sigmoid network with ½(ŷ − y)² loss
- PyTorch autograd: requires_grad, .backward(), x.grad (e.g. y = x² at x = 2 → 4; y = x³ → 12)
- Gradient accumulation across .backward() calls; torch.no_grad()
- Lab skill: neural network from scratch in NumPy (forward + backward)

### 2.3 Gradient Flow — Vanishing & Exploding Gradients
*Lec [6](https://my.newtonschool.co/course/v0lmd610dxck/lecture/pk36hdsnpffr) · Lab [7](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/0ir8fkj76d1z), [8](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/zlfki89q8ksk), [9](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/reovazrmvpfb) · Notes: none uploaded · Exams: C1, MS · Practice: [[quizzes/Quiz_05_Chain_rule|Quiz_05]], [[quizzes/Quiz_11_Early_Stopping|Quiz_11]], [[quizzes/Lab_Quiz_08_Gradient_Flow|Lab_Quiz_08]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]]*
- Vanishing gradients: repeated multiplication by small factors (e.g. sigmoid' ≤ 0.25) → early layers stop learning
- Exploding gradients: factors > 1 → huge updates, unstable or NaN loss
- Reading per-layer gradient norms to diagnose vanishing gradients
- Gradient clipping by global norm (keeps direction) vs per-element clipping
- Remedies: ReLU-family activations, careful initialisation (3.4), batch norm (3.3), residual connections (4.4)

### 2.4 Gradient Descent Variants — Batch, Stochastic & Mini-batch
*Lec [7](https://my.newtonschool.co/course/v0lmd610dxck/lecture/0h743qo1g0ct) · Lab [7](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/0ir8fkj76d1z), [8](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/zlfki89q8ksk) · Notes: [[notes/Lecture_08_Optimizers_Classroom.ipynb|Lec 8 notebook]] · Exams: C1, MS · Practice: [[quizzes/Quiz_06_Neural_Network_Optimization|Quiz_06]], [[quizzes/Lab_Quiz_07_Gradient_Flow|Lab_Quiz_07]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[contests/Deep_Learning_Mid_Sem_Assignment|Mid_Sem_Assignment]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_05_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie|Lab_05]], [[assignments/Lab_12_Deep_Learning_coding_questions|Lab_12]]*
- Update rule θ ← θ − η∇L(θ)
- Batch (vanilla) GD: whole dataset per step, 1 update per epoch
- SGD: one sample per step, N updates per epoch, noisy path that oscillates around the minimum
- Mini-batch GD: B samples per step, ⌈N/B⌉ updates per epoch; the practical compromise
- Counting updates when the batch size changes (e.g. 8,000 samples, batch 400 → 40)
- Learning rate too large → divergence/oscillation; too small → slow
- Lab skill: rewrite an SGD loop as batch GD; full-batch GD by hand; mini-batch training loop (Mid Sem coding Q2)

### 2.5 Momentum, Nesterov, EWMA & Learning Rate Scheduling
*Lec [8](https://my.newtonschool.co/course/v0lmd610dxck/lecture/h99tpltmxiw7) · Lab [8](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/zlfki89q8ksk) · Notes: [[notes/Lecture_08_Advanced_Optimizers_EWMA_to_AdamW.pptx|Lec 8 deck (pptx)]], [[notes/Lecture_08_Optimizers_Classroom.ipynb|Lec 8 notebook]], [[notes/Lab_Lecture_08_Notes.ipynb|Lab 8 notebook]] · Exams: C1, MS · Practice: [[quizzes/Quiz_07_Learning_Rate_Scheduling|Quiz_07]], [[quizzes/Lab_Quiz_07_Gradient_Flow|Lab_Quiz_07]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[assignments/Lab_05_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie|Lab_05]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]]*
- Exponentially weighted moving average: higher β = smoother but slower to react
- SGD with momentum: velocity accumulates past gradients, damps oscillation in ravines, can roll past shallow minima
- Nesterov Accelerated Gradient: gradient at the look-ahead position, corrects overshoot
- PyTorch: optim.SGD(momentum=…, nesterov=True)
- Fixed learning rate vs learning-rate scheduling (decay to stop oscillating near the minimum)
- Lab skill: momentum update by hand and with torch.optim

### 2.6 Adaptive Optimisers — AdaGrad, RMSProp, Adam & AdamW
*Lec [8](https://my.newtonschool.co/course/v0lmd610dxck/lecture/h99tpltmxiw7), [9](https://my.newtonschool.co/course/v0lmd610dxck/lecture/jbcec5m24336) · Lab [9](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/reovazrmvpfb), [10](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/3wcv2kjy9wsg) · Notes: [[notes/Lecture_08_Advanced_Optimizers_EWMA_to_AdamW.pptx|Lec 8 deck (pptx)]], [[notes/Lecture_08_Optimizers_Classroom.ipynb|Lec 8 notebook]], [[notes/Lab_Lecture_08_Notes.ipynb|Lab 8 notebook]] · Exams: C1, MS · Practice: [[quizzes/Quiz_06_Neural_Network_Optimization|Quiz_06]], [[quizzes/Quiz_07_Learning_Rate_Scheduling|Quiz_07]], [[quizzes/Quiz_08_RMSProp|Quiz_08]], [[quizzes/Lab_Quiz_08_Gradient_Flow|Lab_Quiz_08]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_06_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie_part2|Lab_06]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Per-parameter adaptive learning rates; why they help compared with one fixed η
- AdaGrad: accumulates squared gradients forever, so the effective learning rate shrinks towards zero
- RMSProp: EWMA of squared gradients instead, so the learning rate does not collapse
- Adam = momentum (first moment) + RMSProp (second moment); bias correction m̂ = m/(1 − β₁ᵗ)
- Adam update equations; typical lr 1e-3 vs larger SGD rates
- How Adam treats parameters with large vs small/noisy gradients
- AdamW: decoupled weight decay
- Lab skill: optimiser zoo on a ravine loss (SGD, momentum, NAG, AdaGrad, RMSProp, Adam)

### 2.7 PyTorch Training Workflow — Tensors, Autograd, nn.Module, DataLoader & the Training Loop
*Lab [1](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/6sh9e2tmwwcd), [6](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/9die5rx6vhr6), [7](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/0ir8fkj76d1z), [10](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/3wcv2kjy9wsg) · Notes: [[notes/Lab_Lecture_06_Notes.ipynb|Lab 6 notebook]] · Exams: C1, MS (inside coding questions) · Practice: [[quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks|Quiz_09]], [[quizzes/Lab_Quiz_06_Backpropagation|Lab_Quiz_06]], [[quizzes/Lab_Quiz_07_Gradient_Flow|Lab_Quiz_07]], [[quizzes/Lab_Quiz_08_Gradient_Flow|Lab_Quiz_08]], [[quizzes/Lab_Quiz_09_AdamW|Lab_Quiz_09]], [[quizzes/Lab_Quiz_10_AdamW|Lab_Quiz_10]], [[quizzes/Lab_Quiz_11_Convolutional_Neural_Networks|Lab_Quiz_11]], [[quizzes/Lab_Quiz_12_VGG|Lab_Quiz_12]], [[contests/Deep_Learning_Contest_1_2024_batch|Contest_1]], [[assignments/Lab_01_Deep_Learning_DL_Feed_Forward_Neural_Network_Intro|Lab_01]], [[assignments/Lab_05_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie|Lab_05]], [[assignments/Lab_07_AdamW_Regularization_Techniques_in_Neural_Networks|Lab_07]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]], [[assignments/Lab_12_Deep_Learning_coding_questions|Lab_12]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Tensor operations: shapes, sum along a dim, broadcasting, matrix products
- nn.Module: layers in __init__, computation in forward; counting parameters
- Custom Dataset (__len__, __getitem__) and DataLoader (batch_size, shuffle, last partial batch)
- Training loop: zero_grad → forward → loss → backward → step; why zero_grad is needed (gradients accumulate)
- Evaluation: model.eval() + torch.no_grad(); torch.max(outputs, 1) for predictions
- nn.CrossEntropyLoss expects raw logits and integer (long) class labels

---

## 3. Generalisation & Regularisation (handbook weeks 2–3)

### 3.1 Bias-Variance, Overfitting, Underfitting, Double Descent & Evaluation Metrics
*Lec [9](https://my.newtonschool.co/course/v0lmd610dxck/lecture/jbcec5m24336), [10](https://my.newtonschool.co/course/v0lmd610dxck/lecture/dojvs6p1w8k5) · Lab [10](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/3wcv2kjy9wsg), [11](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/84uzz8wuog5c) · Notes: none uploaded · Exams: MS, C2 · Practice: [[quizzes/Quiz_08_RMSProp|Quiz_08]], [[quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks|Quiz_09]], [[quizzes/Lab_Quiz_07_Gradient_Flow|Lab_Quiz_07]], [[quizzes/Lab_Quiz_09_AdamW|Lab_Quiz_09]], [[contests/Deep_Learning_Contest_2_for_Created_for_Request|Contest_2]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_18_RNN_LSTM_Text_Representations|Lab_18]]*
- Underfitting (high bias): high train and test error
- Overfitting (high variance): train ≫ test accuracy, validation loss rises while training loss falls
- Bias-variance trade-off; recognising bias vs variance from error patterns across samples
- Double descent: test error falls, rises near the interpolation threshold, then falls again
- Fixes for overfitting: regularisation, dropout, more data, early stopping, pruning (decision trees)
- Metrics on imbalanced data: accuracy misleads; precision, recall, F1; adjusting the decision threshold
- Perplexity of a language model (lower is better)

### 3.2 L1, L2 Regularisation & Weight Decay
*Lec [11](https://my.newtonschool.co/course/v0lmd610dxck/lecture/4agtd03kg8dd) · Lab [11](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/84uzz8wuog5c), [12](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/5if0u6rjyp9z) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks|Quiz_09]], [[quizzes/Quiz_10_L1_Regularization|Quiz_10]], [[quizzes/Lab_Quiz_10_AdamW|Lab_Quiz_10]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_08_AdamW_Double_Descent_Regularization_Methods_L1_Reg|Lab_08]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]]*
- L1 penalty λΣ|w|: drives weights exactly to zero (sparsity, feature selection)
- L2 penalty λΣw²: shrinks weights towards zero but rarely to zero
- Elastic net: L1 + L2 for correlated features
- Hand update with L2: w ← w − η(∂J/∂w + 2λw); with L1: sign(w) term
- weight_decay in torch.optim = L2; AdamW decouples it
- Lab skill: show that weight decay shrinks weight norms and reduces overfitting

### 3.3 Dropout & Batch Normalisation
*Lec [11](https://my.newtonschool.co/course/v0lmd610dxck/lecture/4agtd03kg8dd) · Lab [13](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/li7d8xckglgo), [14](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/fg46wemahmq4) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks|Quiz_09]], [[quizzes/Quiz_10_L1_Regularization|Quiz_10]], [[quizzes/Lab_Quiz_10_AdamW|Lab_Quiz_10]], [[quizzes/Lab_Quiz_11_Convolutional_Neural_Networks|Lab_Quiz_11]], [[quizzes/Lab_Quiz_12_VGG|Lab_Quiz_12]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_08_AdamW_Double_Descent_Regularization_Methods_L1_Reg|Lab_08]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Dropout: randomly zero activations with probability p during training; placement after activation
- Dropout at inference: off (inverted dropout scales at training time)
- Batch norm: normalise each feature/channel over the batch, then scale and shift (γ, β)
- BatchNorm2d statistics over (N, H, W) per channel
- Batch norm allows higher learning rates and stabilises training
- Eval mode: BN uses running mean/variance; forgetting model.eval() changes results
- model.train() vs model.eval() switching between epochs

### 3.4 Early Stopping & Weight Initialisation — Zero, Random, Xavier, He
*Lec [12](https://my.newtonschool.co/course/v0lmd610dxck/lecture/x9gcfi749pkt), [13](https://my.newtonschool.co/course/v0lmd610dxck/lecture/oek9f40hz0n5), [14](https://my.newtonschool.co/course/v0lmd610dxck/lecture/rqnpb8s7dgzt) · Lab [14](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/fg46wemahmq4) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_11_Early_Stopping|Quiz_11]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Early stopping: monitor validation loss, patience, restore best weights
- Zero / constant initialisation: symmetry problem, all neurons learn the same thing
- Small random initialisation breaks symmetry, but the scale matters (vanishing/exploding)
- Xavier/Glorot: variance from fan-in and fan-out, for tanh/sigmoid
- He: variance 2/fan_in for ReLU (ReLU zeroes half the inputs)

### 3.5 Hyperparameter Tuning with Optuna & Train-Validation-Test Splits (lab)
*Lab [14](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/fg46wemahmq4), [17](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/dskwl2yb40lg), [18](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/1miwhjrzmwsd), [19](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/3hpwhu6zw9ct) · Notes: none uploaded · Exams: lab only so far · Practice: [[quizzes/Lab_Quiz_11_Convolutional_Neural_Networks|Lab_Quiz_11]], [[quizzes/Lab_Quiz_12_VGG|Lab_Quiz_12]], [[assignments/Lab_09_Deep_Learning_Practice_LAB_1|Lab_09]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Parameters (learned) vs hyperparameters (chosen)
- Optuna: objective function, trial.suggest_float/int/categorical, log=True for learning rates
- create_study(direction='maximize'), n_trials, study.best_params
- TPE sampler vs grid/random search; MedianPruner and n_warmup_steps (needs intermediate reports)
- Fresh model and optimiser inside each trial; the unassigned-optimiser bug
- Tune on a validation split, never on the test set; scale features after the split (no leakage)
- Lab skill: leak-free train/validation loaders

---

## 4. Convolutional Neural Networks & Vision (handbook week 4)

### 4.1 CNN Fundamentals — Filters, Stride, Padding & Feature Maps
*Lec [14](https://my.newtonschool.co/course/v0lmd610dxck/lecture/rqnpb8s7dgzt) · Lab [14](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/fg46wemahmq4) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_12_Xavier_Initilization|Quiz_12]], [[quizzes/Lab_Quiz_11_Convolutional_Neural_Networks|Lab_Quiz_11]], [[quizzes/Lab_Quiz_12_VGG|Lab_Quiz_12]], [[contests/Deep_Learning_Mid_Sem_Assignment|Mid_Sem_Assignment]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_10_Convolutional_Neural_Networks_Normalization_Initia|Lab_10]], [[assignments/Lab_11_CNN_Practice_questions|Lab_11]], [[assignments/Lab_12_Deep_Learning_coding_questions|Lab_12]], [[assignments/Lab_13_DL_Coding_Practice|Lab_13]]*
- Why convolution beats fully-connected layers for images: local connectivity and weight sharing
- Filters/kernels detect local patterns (edges); output channels = number of filters
- Output size = ⌊(n + 2p − k)/s⌋ + 1; 'same' vs 'valid' padding
- Stride 2 halves the output; stride doesn't change the parameter count
- Feature-map activations: a high value means the filter's pattern is present there
- Hand convolution with an edge kernel (horizontal/vertical boundary, crack detector)
- Shape tracking: channels-first (N, C, H, W), permute vs reshape, unsqueeze, flatten size (64×7×7 = 3136)
- Lab skill: build a simple CNN for CIFAR-10/MNIST; conv/pool output-size calculator; padding-invariant CNN (Mid Sem coding Q3)

### 4.2 Pooling, Receptive Field & Translation Invariance
*Lec [15](https://my.newtonschool.co/course/v0lmd610dxck/lecture/rhdz3lm1pmun), [16](https://my.newtonschool.co/course/v0lmd610dxck/lecture/v1ebz4jyko2l) · Lab [14](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/fg46wemahmq4) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_12_Xavier_Initilization|Quiz_12]], [[quizzes/Lab_Quiz_11_Convolutional_Neural_Networks|Lab_Quiz_11]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]]*
- Max pooling vs average pooling; pooling stride downsamples (32×28×28 → 32×14×14)
- Average pooling keeps fine, continuous structure better than max pooling
- Receptive field grows with stacked 3×3 layers: deeper neurons see larger structures
- Translation invariance from pooling; convolution itself is equivariant, so a 1-pixel shift can change a pooled score

### 4.3 Classic Architectures — AlexNet, VGG & the Shattered Gradients Problem
*Lec [15](https://my.newtonschool.co/course/v0lmd610dxck/lecture/rhdz3lm1pmun), [16](https://my.newtonschool.co/course/v0lmd610dxck/lecture/v1ebz4jyko2l) · Lab [15](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/xuqjdy86ccdb), [16](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/rrqftzwfhjvo), [17](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/dskwl2yb40lg) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_12_Xavier_Initilization|Quiz_12]], [[quizzes/Quiz_13_Pooling|Quiz_13]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]]*
- AlexNet: large early filters, ReLU, dropout, GPUs
- VGG: only stacked 3×3 filters (same receptive field, fewer parameters, more nonlinearity)
- Adaptive pooling to a fixed 7×7 grid so a pretrained head still fits
- Shattered gradients in deep plain networks: gradients become like white noise; identity bypasses keep them correlated

### 4.4 ResNet, Inception & Depthwise Separable Convolutions
*Lec [17](https://my.newtonschool.co/course/v0lmd610dxck/lecture/4fq28qwjaove), [18](https://my.newtonschool.co/course/v0lmd610dxck/lecture/k2dllr1hj48d) · Lab [17](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/dskwl2yb40lg), [18](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/1miwhjrzmwsd), [19](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/3hpwhu6zw9ct) · Notes: none uploaded · Exams: MS · Practice: [[quizzes/Quiz_14_Residual_Connections|Quiz_14]], [[quizzes/Quiz_15_Depthwise_Separable_Convolutions|Quiz_15]], [[contests/Deep_Learning_Mid_sem_Quiz|Mid_Sem_Quiz]], [[assignments/Lab_12_Deep_Learning_coding_questions|Lab_12]]*
- Residual block y = F(x) + x; identity shortcuts help gradient flow
- Degradation problem: deeper plain nets get higher training error; ResNets don't
- Inception: parallel 1×1, 3×3, 5×5 convs + pooling, concatenated; 1×1 bottlenecks cut compute
- Depthwise separable convolution = depthwise + pointwise (1×1); far fewer multiplications
- Lab skill: ResNet BasicBlock with a skip connection

### 4.5 Transfer Learning, Data Augmentation & CNN Limitations
*Lec [18](https://my.newtonschool.co/course/v0lmd610dxck/lecture/k2dllr1hj48d), [19](https://my.newtonschool.co/course/v0lmd610dxck/lecture/a7t97jm0132a), [20](https://my.newtonschool.co/course/v0lmd610dxck/lecture/np4lbkdly40f) · Lab [19](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/3hpwhu6zw9ct) · Notes: none uploaded · Exams: MS (transfer learning), C2 · Practice: [[quizzes/Quiz_15_Depthwise_Separable_Convolutions|Quiz_15]], [[quizzes/Quiz_16_Data_Augmentation|Quiz_16]], [[quizzes/Lab_Quiz_12_VGG|Lab_Quiz_12]], [[assignments/Lab_14_Transfer_Learning_Coding_Questions|Lab_14]]*
- Pretrained models (ImageNet); feature extraction: freeze the backbone, train a new head
- Freezing layers (requires_grad = False); partial fine-tuning with two learning rates
- Strategy by dataset size and similarity to the pretraining data
- Where the classifier head sits in AlexNet, VGG16, ResNet18, EfficientNet
- Preprocessing for pretrained CNNs: resize, 3 channels, ImageNet normalisation
- Data augmentation (flips, rotations, crops) on training data only, to improve generalisation
- CNN limitations (local receptive fields, weak global context) as the motivation for Vision Transformers

---

## 5. Sequence Modelling — RNNs, LSTMs & GRUs (handbook week 5)

### 5.1 Sequence Modelling & Vanilla RNNs — Unrolling and BPTT
*Lec [20](https://my.newtonschool.co/course/v0lmd610dxck/lecture/np4lbkdly40f), [21](https://my.newtonschool.co/course/v0lmd610dxck/lecture/lexq1a5oyw91) · Lab [20](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/8gk2czdlak0l) · Notes: none uploaded · Exams: C2 · Practice: [[quizzes/Quiz_16_Data_Augmentation|Quiz_16]], [[quizzes/Quiz_17_RNN_Unrolling|Quiz_17]], [[quizzes/Lab_Quiz_13_Sequence_Modeling|Lab_Quiz_13]], [[assignments/Lab_15_RNN_Practice_Questions|Lab_15]]*
- Sequential data intuition: order matters (an averaged-embedding model ignores it)
- RNN cell: h_t = tanh(W_x x_t + W_h h_{t−1} + b), same weights at every step
- Unrolling: one copy per time step; longer input means a longer graph, not more weights
- Backpropagation through time: shared-weight gradient is the sum over time steps
- Many-to-one vs many-to-many outputs (output at every step for tagging)
- nn.RNN / nn.RNNCell outputs: output vs h_n, h_n.squeeze(0) before a Linear layer
- Unknown tokens, confidence thresholds ('I don't know'), batch_size = 1 vs padding
- Lab skill: unroll an RNN by hand; train an RNN quiz bot

### 5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs
*Lec [21](https://my.newtonschool.co/course/v0lmd610dxck/lecture/lexq1a5oyw91) · Lab [21](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/uyb0yc5pl8s3) · Notes: none uploaded · Exams: C2 · Practice: [[quizzes/Quiz_17_RNN_Unrolling|Quiz_17]], [[quizzes/Lab_Quiz_14_Gated_Architectures|Lab_Quiz_14]], [[assignments/Lab_16_Coding_LSTMs|Lab_16]], [[assignments/Lab_18_RNN_LSTM_Text_Representations|Lab_18]]*
- Vanishing/exploding gradients through time; gradient norm vs distance from the output
- Why vanilla RNNs fail on long-range clues
- LSTM: cell state + forget, input and output gates; additive cell update preserves information
- Forget gate ≈ 1 keeps that cell dimension
- GRU: update and reset gates, no separate cell state, fewer parameters
- Bidirectional RNNs: past + future context; unsuitable for real-time next-word prediction
- PyTorch shapes: batch_first, bidirectional output size (2 × hidden), (h_n, c_n), pack_padded_sequence
- Lab skill: one LSTM cell by hand; next-word training pairs and an LSTM autocomplete model

---

## 6. NLP Fundamentals, Word Embeddings & Encoder-Decoder Models (lectures 22–23)

### 6.1 Text Representation — Tokenisation, One-Hot, Bag of Words, N-grams & TF-IDF
*Lec [22](https://my.newtonschool.co/course/v0lmd610dxck/lecture/6fb3k93c1wng) · Lab [22](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/y6i5jm2p1xxv) · Notes: none uploaded · Exams: C2 · Practice: [[quizzes/Quiz_18_NLP_Fundamentals|Quiz_18]], [[quizzes/Lab_Quiz_13_Sequence_Modeling|Lab_Quiz_13]], [[quizzes/Lab_Quiz_15_NLP_Fundamentals|Lab_Quiz_15]], [[assignments/Lab_17_Text_representation_practice_questions|Lab_17]], [[assignments/Lab_18_RNN_LSTM_Text_Representations|Lab_18]]*
- Tokenisation: word-level vocabulary and the unknown token; subword tokenisation for unseen words
- One-hot encoding (vector of size V)
- Bag of Words: counts, ignores order ('dog bites man' = 'man bites dog')
- N-grams keep local order ('not good')
- TF-IDF = term frequency × log(N/df); common words like 'the' get weight ≈ 0
- Lab skill: one-hot, BoW, TF-IDF and N-gram code

### 6.2 Word Embeddings — CBOW & GloVe
*Lec [22](https://my.newtonschool.co/course/v0lmd610dxck/lecture/6fb3k93c1wng), [23](https://my.newtonschool.co/course/v0lmd610dxck/lecture/d01x4yutrga6) · Lab [22](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/y6i5jm2p1xxv), [23](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/1ad5pya07p3x), [24](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/yy6qfsixngem) · Notes: none uploaded · Exams: C2 · Practice: [[quizzes/Quiz_18_NLP_Fundamentals|Quiz_18]], [[quizzes/Quiz_19_GloVe|Quiz_19]], [[quizzes/Lab_Quiz_15_NLP_Fundamentals|Lab_Quiz_15]], [[assignments/Lab_17_Text_representation_practice_questions|Lab_17]]*
- Dense word embeddings; similar words get similar vectors (car ≈ automobile)
- nn.Embedding lookup; only looked-up rows get gradients
- CBOW: predict the centre word from averaged context vectors (order ignored); building (context, target) pairs
- GloVe: learns from global co-occurrence counts vs CBOW's local prediction windows
- Embedding applications (semantic search)

### 6.3 Sequence-to-Sequence Models — Encoder-Decoder & the Context Vector Bottleneck
*Lec [23](https://my.newtonschool.co/course/v0lmd610dxck/lecture/d01x4yutrga6) · Lab [23](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/1ad5pya07p3x), [24](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/yy6qfsixngem) · Notes: none uploaded · Exams: C2 · Practice: [[quizzes/Quiz_19_GloVe|Quiz_19]], [[quizzes/Lab_Quiz_16_GloVe|Lab_Quiz_16]]*
- Encoder-decoder for variable input/output lengths (translation)
- Fixed-size context vector bottleneck: quality drops on long sentences
- Decoder runs step by step at inference, feeding back its own previous output
- Teacher forcing in training and exposure bias at inference

---

## 7. Attention & Transformers (handbook weeks 7–8)

### 7.1 Attention Mechanisms — Bahdanau (Additive) & Luong (Multiplicative)
*Lec [23](https://my.newtonschool.co/course/v0lmd610dxck/lecture/d01x4yutrga6), [24](https://my.newtonschool.co/course/v0lmd610dxck/lecture/39zkackcwcnh) · Lab [24](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/yy6qfsixngem), [25](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/15ao25ohero7) · Notes: none uploaded · Exams: C2 · Practice: [[quizzes/Quiz_19_GloVe|Quiz_19]], [[quizzes/Quiz_20_Bahdanau_Attention_Additive|Quiz_20]], [[quizzes/Lab_Quiz_16_GloVe|Lab_Quiz_16]]*
- Attention fixes the bottleneck: a new context vector per decoder step over all encoder outputs
- Bahdanau (additive): small feed-forward network scores (decoder state, encoder state)
- Luong (multiplicative): dot or general score; cheaper (matrix multiply)
- Score shapes: query (B, 1, H) · enc_out (B, T, H) → (B, 1, T); dimension mismatch with bidirectional encoders
- Softmax over source positions; masking padded positions with −inf before softmax
- Bug: softmax over a size-1 dimension gives weights of exactly 1.0

### 7.2 Self-Attention — Dot-Product, Scaled Attention & Positional Encoding
*Lec [24](https://my.newtonschool.co/course/v0lmd610dxck/lecture/39zkackcwcnh), [25](https://my.newtonschool.co/course/v0lmd610dxck/lecture/zfshrscvtmmq) · Lab [25](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/15ao25ohero7), [26](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/4qrnk0i5bbhg) · Notes: none uploaded · Exams: C2 (Lec 24 part), ES · Practice: none on the portal yet*
- Self-attention: every token attends to every token of the same sequence (queries, keys, values)
- Dot-product attention and attention coefficients (softmax of scores)
- Scaled dot-product attention: divide by √d_k to keep softmax from saturating
- Positional encoding: attention is order-agnostic, so position must be added
- Transformer architecture overview

### 7.3 Multi-Head Attention, Transformer Layers, Layer Norm & Masked Self-Attention
*Lec [26](https://my.newtonschool.co/course/v0lmd610dxck/lecture/0zn5hofkaxzg) · Lab [26](https://my.newtonschool.co/course/8igxwgsuxh8m/lecture/4qrnk0i5bbhg) · Notes: none uploaded · Exams: ES · Practice: [[assignments/Lab_19_Transformer_Encoder|Lab_19]]*
- Multi-head attention: several heads in parallel, concatenated and projected
- Transformer layer: attention + feed-forward, residual connections, layer normalisation
- Layer norm vs batch norm
- Masked (causal) self-attention for decoders; padding masks (src_key_padding_mask)
- BERT encoder: word + position + segment embeddings, [CLS]/[SEP]/[PAD], attention_mask, pooler output (Lab 19)
- Handbook also lists Vision Transformers and encoder-decoder stacks

---

## 8. Handbook Modules Not Yet Taught (weeks 6, 9–11)

### 8.1 Autoencoders, VAEs, GANs & Contrastive Learning (week 6)
*Lec none yet · Notes: none uploaded · Exams: ES if taught · Practice: none on the portal yet*
- Denoising and variational autoencoders; latent-space visualisation
- GAN basics and training
- Similarity-based representation learning: contrastive learning (SimCLR)

### 8.2 Diffusion Models & Multimodal CLIP (week 9)
*Lec none yet · Notes: none uploaded · Exams: ES if taught · Practice: none on the portal yet*
- DDPM: forward and backward noising processes
- Text-to-image architectures
- Multimodal learning with CLIP

### 8.3 LLMs — Scaling Laws & Post-Training with RLHF, DPO, RLVR (week 10)
*Lec none yet · Notes: none uploaded · Exams: ES if taught · Practice: none on the portal yet*
- LLM tools; compute-optimal scaling laws (compute, data, parameters)
- Benchmarks: MMLU, GPQA
- Post-training: reward models, RLHF, DPO, RLVR

### 8.4 AI Engineering — RAG, Agents, Quantisation & Edge Deployment (week 11)
*Lec none yet · Notes: none uploaded · Exams: ES if taught · Practice: none on the portal yet*
- Retrieval-augmented generation and vector databases
- Tool-using agents (ReAct)
- INT4/INT8 quantisation, QLoRA/QAMR, 2-bit and 4-bit quantisation (if time permits)
