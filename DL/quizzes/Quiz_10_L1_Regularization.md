# L1 Regularization, L2 Regularization, Dropouts, Batch normalization - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 14 Sep 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/d8zhnab3hgmh
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** L1 Regularization, L2 Regularization, Dropouts, Batch normalization

---

## Questions

### Question 1/6

What effect does L1 regularization have on model weights?

- **A.** It only increases all weights
- **B.** It has no effect on weights
- **C.** It drives some weights exactly to zero
- **D.** It always doubles the weights

---

### Question 2/6

What does Batch Normalization do to the inputs of a layer during training, and what is its primary practical benefit?

- **A.** It normalizes each mini-batch's activations to have roughly zero mean and unit variance (then applies a learnable scale and shift), which stabilizes and speeds up training by reducing sensitivity to initialization and internal covariate shift
- **B.** It removes the need for any weight initialization scheme entirely
- **C.** It replaces the loss function with a normalized version
- **D.** It only operates at inference time and has no effect during training

---

### Question 3/6

Why does L2 regularization shrink weights toward zero without usually making them exactly zero?

- **A.** Because it is applied only after training completes
- **B.** Because its penalty gradient shrinks proportionally to the weight's own value
- **C.** Because it penalizes only the largest weight in the network
- **D.** Because it replaces the loss function entirely`

---

### Question 4/6

During inference (test time), how is dropout typically handled to keep expected activation magnitudes consistent with training?

- **A.** All weights are multiplied by zero
- **B.** Dropout is turned off and activations are scaled by the keep probability (or scaled during training via inverted dropout)
- **C.** Dropout continues to randomly zero units exactly as in training
- **D.** The network is retrained from scratch without hidden layers

---

### Question 5/6

Why can batch normalization allow the use of higher learning rates during training?

- **A.** It removes the need for any activation function
- **B.** It permanently fixes all weights after the first epoch
- **C.** It normalizes layer inputs to stable mean and variance, reducing internal covariate shift and smoothing the loss landscape
- **D.** It converts the network into a linear model

---

### Question 6/6

A model needs both automatic feature selection AND stable coefficients when predictors are highly correlated. Which regularization choice best balances these goals, and why?

- **A.** Pure L1 only, since it always outperforms every other method regardless of correlation
- **B.** Pure L2 only, since it can zero out irrelevant features
- **C.** No regularization, since correlated features cancel out naturally
- **D.** Elastic Net, since it combines L1's sparsity with L2's ability to share weight across correlated features

---

## Topics covered

**Syllabus units:** 3.2 L1, L2 & Weight Decay; 3.3 Dropout & Batch Normalisation

- L1 drives weights to exactly zero (sparsity), Q1
- L2 shrinks weights but rarely to zero, Q3
- Elastic net for feature selection with correlated predictors, Q6
- Batch normalisation: what it does and its training benefit, Q2
- Batch norm allows higher learning rates, Q5
- Dropout at inference time (scaling keeps activations consistent), Q4
