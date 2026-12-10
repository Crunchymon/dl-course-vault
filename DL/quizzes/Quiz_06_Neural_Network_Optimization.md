# Neural Network Optimization, Types of Gradient Descent, Vanilla Gradient Descent ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 31 Aug 2026
- **Questions:** 4
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/w3sojkxpzzwe
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Learning Rate Optimization, Vanilla Gradient Descent, Stochastic Gradient Descent (SGD), Mini-batch Gradient Descent

---

## Questions

### Question 1/4

In vanilla (batch) gradient descent, the update rule is θ ← θ − η∇θL(θ). What does the gradient ∇θL(θ) use to compute the update at each step?

- **A.** A single randomly chosen training example
- **B.** The loss computed over the entire training dataset
- **C.** Only the previous update's direction, ignoring the current loss
- **D.** A randomly sampled subset that changes size every step

---

### Question 2/4

How does SGD's per-step update differ from vanilla gradient descent's, and what is the main consequence?

- **A.** SGD uses the gradient from just one training example per step, which is noisier but much cheaper, letting it take many more updates in the same time
- **B.** SGD uses a larger dataset than vanilla GD, making it slower but more accurate
- **C.** SGD never updates the parameters, only vanilla GD does
- **D.** SGD is identical to vanilla GD but uses a different loss function

---

### Question 3/4

Mini-batch gradient descent computes the gradient over a small batch of, say, 32 examples. What tradeoff does this represent between vanilla GD and SGD?

- **A.** It has all the noise of SGD with none of the computational savings
- **B.** It balances gradient-estimate stability (more examples than SGD) against compute cost (fewer examples than full-batch), while also enabling efficient parallel hardware use
- **C.** It removes the need for a learning rate entirely
- **D.** It is mathematically identical to vanilla gradient descent for any batch size

---

### Question 4/4

Adaptive learning rate methods (e.g., AdaGrad, RMSProp, Adam) scale each parameter's effective learning rate using a running statistic of that parameter's past gradients. What problem does this primarily address compared to plain SGD with a single fixed η for all parameters?

- **A.** It removes the need for a loss function
- **B.** Parameters with small, infrequent gradients get relatively larger effective updates, and parameters with large, frequent gradients get relatively smaller ones, instead of forcing every parameter to share one global step size
- **C.** It guarantees the loss surface becomes convex
- **D.** It eliminates the need for a validation set

---

## Topics covered

**Syllabus units:** 2.4 Gradient Descent Variants; 2.6 Adaptive Optimisers

- Vanilla (batch) gradient descent uses the whole training set per update, Q1
- SGD's per-sample update and its noisy path, Q2
- Mini-batch GD as the trade-off between batch GD and SGD, Q3
- What adaptive learning-rate methods fix compared with one fixed η, Q4
