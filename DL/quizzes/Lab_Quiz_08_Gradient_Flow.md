# Gradient Flow, Vanishing Gradients, Exploding Gradients, Adaptive Learning Rate  ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 08 Sep 2026
- **Questions:** 12
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/2fumtkc9bbg2
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Gradient Flow, Vanishing Gradients, Exploding Gradients, Adaptive Learning Rate Methods

---

## Questions

### Question 1/12

In a deep neural network, gradients of the early layers become extremely close to zero during backpropagation. What problem is occurring?

- **A.** Exploding gradient
- **B.** Overfitting
- **C.** Vanishing gradient
- **D.** Forward propagation failure

---

### Question 2/12

During neural-network training, gradient values become extremely large and the loss becomes unstable or NaN. What does this most likely indicate?

- **A.** Vanishing gradients
- **B.** Exploding gradients
- **C.** Underfitting
- **D.** Normal gradient flow

---

### Question 3/12

AdaGrad scales each parameter step by dividing the learning rate by the square root of the accumulated sum of squared gradients. What is the well-known downside of this accumulation?

- **A.** The accumulator only ever grows, so the effective learning rate decays toward zero and training can stall before reaching the minimum
- **B.** The accumulator can become negative, causing the update to reverse direction
- **C.** It requires storing the full history of every gradient in memory
- **D.** It only works when all parameters share the same gradient magnitude

---

### Question 4/12

The Adam optimizer is often described as fusing two independent ideas from earlier optimizers. Which two?

- **A.** Weight decay and gradient clipping
- **B.** Learning-rate warmup and cosine annealing
- **C.** Momentum (a running mean of gradients) and adaptive per-parameter learning rates (a running mean of squared gradients)
- **D.** Batch normalization and dropout

---

### Question 5/12

Suppose a gradient is repeatedly multiplied by 0.2 while propagating backward through several layers. What is the most likely effect as the network becomes deeper?

- **A.** The gradient becomes progressively smaller, potentially causing vanishing gradients.
- **B.** The gradient becomes progressively larger, causing exploding gradients.
- **C.** The gradient always remains exactly 0.2.
- **D.** Network depth has no effect on gradient flow.

---

### Question 6/12

Which line belongs in the blank of this PyTorch training loop, and why?

```
for xb, yb in loader:
    ______
    loss = loss_fn(model(xb), yb)
    loss.backward()
    optimizer.step()
```

- **A.** optimizer.zero_grad(), because backward() accumulates gradients into .grad, so they must be cleared each iteration
- **B.** optimizer.step(), to apply the update before computing the loss
- **C.** loss.backward() a second time, because gradients must be computed twice per batch
- **D.** Nothing is needed; PyTorch resets gradients automatically before each backward()

---

### Question 7/12

RMSProp modifies AdaGrad by replacing the cumulative sum of squared gradients with an exponentially-weighted moving average of squared gradients. Why does this single change matter?

- **A.** It makes the optimizer identical to plain SGD
- **B.** It adds a momentum (velocity) term to the update
- **C.** It lets old squared gradients be forgotten, keeping the denominator bounded so the effective learning rate stays stable
- **D.** It removes the need for a numerical-stability constant epsilon

---

### Question 8/12

In practice, Adam is typically used with a learning rate around 1e-3, while SGD with momentum often uses a much larger rate such as 0.05. Why do adaptive methods use a smaller learning rate?

- **A.** Adam can only accept learning rates below 0.01 or it throws an error
- **B.** Adaptive methods already normalize each step by the gradient magnitude, so the base learning rate needs to be smaller
- **C.** SGD ignores its learning rate entirely when momentum is enabled
- **D.** A smaller learning rate is required because Adam does not use gradients

---

### Question 9/12

Consider x = torch.tensor(2.0, requires_grad=True), y = x**3, followed by y.backward(). What value is stored in x.grad?

- **A.** 3.0
- **B.** 4.0
- **C.** 6.0
- **D.** 12.0

---

### Question 10/12

After loss.backward(), gradient norms are 0.000001, 0.0002, 0.03, and 0.8 from the earliest to the latest layer. What is the most appropriate interpretation?

- **A.** Gradient flow is perfectly uniform across all layers.
- **B.** Earlier layers have much smaller gradients, suggesting a vanishing-gradient problem.
- **C.** The model definitely has exploding gradients.
- **D.** The forward pass has not occurred.

---

### Question 11/12

The Adam optimizer maintains first and second moment estimates m and v, both initialized to zero, then applies bias-correction by dividing each by (1 minus beta raised to the power t). Why is this correction necessary?

- **A.** It prevents the gradients from ever becoming negative
- **B.** Because m and v start at zero, they are biased toward zero in the early steps; the correction rescales them so early updates are not artificially small
- **C.** It converts Adam into plain SGD after the first epoch
- **D.** It ensures the learning rate decays to zero over time

---

### Question 12/12

In a from-scratch Adam implementation, b1 and b2 are the decay rates for the first and second moments and grad_w is the current gradient. Which pair of updates is correct?

```
m = ______
v = ______
```

- **A.** m = b1*m + (1-b1)*grad_w  and  v = b2*v + (1-b2)*grad_w**2
- **B.** m = b1*m + grad_w  and  v = b2*v + grad_w**2
- **C.** m = b1*m + (1-b1)*grad_w**2  and  v = b2*v + (1-b2)*grad_w
- **D.** m = (1-b1)*m + b1*grad_w  and  v = (1-b2)*v + b2*grad_w**2

---

## Topics covered

**Syllabus units:** 2.3 Vanishing & Exploding Gradients; 2.6 Adaptive Optimisers; 2.2 Backpropagation; 2.7 PyTorch Training Workflow

- Recognising vanishing and exploding gradients, Q1, Q2
- Repeated multiplication by 0.2 through layers, Q5
- Reading per-layer gradient norms, Q10
- AdaGrad's downside (accumulator only grows), Q3
- Adam = momentum + RMSProp, Q4
- RMSProp's EWMA change and why it matters, Q7
- Why adaptive methods use smaller learning rates, Q8
- Adam bias correction, Q11
- Adam moment updates from scratch, Q12
- Missing line in a PyTorch training loop, Q6
- x.grad after y = x³ (= 12 at x = 2), Q9
