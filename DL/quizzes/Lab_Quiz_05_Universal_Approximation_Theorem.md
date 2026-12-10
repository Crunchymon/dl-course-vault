# Universal Approximation Theorem, Depth trade off, Width Trade off, Loss Function ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 25 Aug 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/k5almmjvex49
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Maximum Likelihood Estimation, Mean Squared Error (MSE), Cross-entropy loss

---

## Questions

### Question 1/6

Loss functions are often derived via maximum likelihood estimation (MLE), but in practice we minimize the negative log-likelihood (NLL) instead of directly maximizing the likelihood. Why?

- **A.** Because negative numbers are required by gradient descent optimizers
- **B.** Because multiplying many small probabilities together underflows toward zero, while summing their logs stays numerically usable and shares the same minimum
- **C.** Because autograd frameworks only support functions that decrease during training
- **D.** Because the negative log-likelihood is always convex, unlike the raw likelihood

---

### Question 2/6

For a binary classifier, consider the loss for a single example when the true label is y = 1 but the model predicts p = 0.001 (very confident in the wrong direction). What happens to the loss?

- **A.** The loss is small because the prediction is close to a valid probability
- **B.** The loss approaches infinity, since -log(p) blows up as p approaches 0, driving a large gradient signal
- **C.** The loss is undefined and training crashes
- **D.** The loss stays constant regardless of how wrong the prediction is

---

### Question 3/6

Assume a regression network's output (mu) is treated as the mean of a Gaussian distribution over the true target y, with fixed variance sigma^2. If you take the negative log-likelihood of y under this Gaussian and drop the constants that don't depend on mu, what do you get?

- **A.** Cross-entropy loss
- **B.** The squared error (up to a constant scaling factor), i.e. least-squares loss
- **C.** The absolute error
- **D.** The KL divergence between two Gaussians

---

### Question 4/6

For binary classification, it's common to use a fused sigmoid + binary cross-entropy operation (e.g. BCEWithLogitsLoss) rather than manually applying a sigmoid and then a separate BCE loss. What's the main reason to prefer the fused version?

- **A.** It trains faster because it skips the sigmoid entirely
- **B.** It combines sigmoid and the Bernoulli negative log-likelihood into one numerically stable step, avoiding log(0)-style blow-ups when logits are large in magnitude
- **C.** It only works with two input features
- **D.** It automatically balances class weights for imbalanced datasets

---

### Question 5/6

A cross-entropy loss function for multiclass classification is typically designed to take raw logits as input, not probabilities, since it applies log_softmax internally. What goes wrong if you feed it already-softmaxed probabilities instead?

- **A.** It throws a shape error immediately
- **B.** Nothing, softmax is idempotent, so applying it twice has no effect
- **C.** Softmax effectively gets applied twice, distorting the probability distribution and producing incorrect loss values and gradients
- **D.** The loss becomes exactly zero regardless of predictions

---

### Question 6/6

Why does using mean squared error (MSE) on a classification problem tend to train worse than using cross-entropy?

- **A.** MSE implicitly assumes a Gaussian-distributed target, which is the wrong distributional assumption for categorical/binary labels; it doesn't penalize confident wrong predictions as sharply and yields weaker gradients when outputs saturate
- **B.** MSE is computationally more expensive to calculate than cross-entropy
- **C.** MSE cannot be combined with linear layers
- **D.** There is no real difference; both converge to the same solution equally fast

---

## Topics covered

**Syllabus unit:** 2.1 Loss Functions & Maximum Likelihood

- Why we minimise negative log-likelihood instead of maximising likelihood, Q1
- BCE for a confident wrong prediction (p = 0.001, y = 1) is very large, Q2
- Gaussian NLL with fixed variance reduces to MSE, Q3
- Fused sigmoid + BCE (BCEWithLogitsLoss) for numerical stability, Q4
- Feeding softmaxed probabilities into a cross-entropy loss that expects logits, Q5
- Why MSE trains worse than cross-entropy for classification, Q6
