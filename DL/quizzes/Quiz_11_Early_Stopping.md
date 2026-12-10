# Early Stopping, zero initilization, Normalization & Initialization, constant Ini ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 21 Sep 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/r8i52tyimb4b
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Normalization & Initialization, Early Stopping

---

## Questions

### Question 1/6

In early stopping, what is monitored to decide when to halt training?

- **A.** The number of layers in the network
- **B.** The size of the training dataset
- **C.** The learning rate value only
- **D.** Validation loss (or another validation metric), stopping when it stops improving

---

### Question 2/6

If all the weights in a neural network layer are initialized to exactly zero, what problem occurs during training?

- **A.** Training becomes extremely fast since gradients are trivial to compute
- **B.** All neurons in that layer receive identical gradients and update identically, so they stay symmetric and the network fails to learn diverse features (the symmetry problem)
- **C.** The network immediately achieves the global minimum
- **D.** Zero initialization only affects the bias term, not the weights

---

### Question 3/6

Why is small random initialization (e.g., drawing weights from a small Gaussian) generally preferred over zero initialization, yet still risky if the scale is not chosen carefully?

- **A.** Random initialization breaks symmetry between neurons, but if the values are too large or too small, it can still cause vanishing or exploding activations/gradients in deep networks
- **B.** Random initialization guarantees the loss will always converge to zero
- **C.** Random initialization removes the need for any activation function
- **D.** Random initialization only matters for convolutional layers, not fully connected ones

---

### Question 4/6

Xavier (Glorot) initialization sets the variance of weights based on both the number of input units (fan-in) and output units (fan-out) of a layer. What problem was this specifically designed to solve, and for which activation functions is it best suited?

- **A.** It was designed to keep the variance of activations and gradients roughly constant across layers, and works best with saturating activations like sigmoid or tanh
- **B.** It was designed exclusively for ReLU networks and ignores fan-out entirely
- **C.** It was designed to eliminate the need for backpropagation
- **D.** It sets all weights to the same fixed value regardless of layer size

---

### Question 5/6

He initialization scales weight variance as 2/fan_in rather than the Xavier formula. Why was this modification necessary specifically for ReLU-based networks?

- **A.** ReLU has no effect on variance, so He initialization is mathematically identical to Xavier for any activation
- **B.** ReLU zeroes out roughly half of its inputs (all negative values), which halves the variance of the output compared to a linear layer; He initialization compensates by doubling the variance factor to keep signal variance stable across layers
- **C.** He initialization was designed only for recurrent networks, not feedforward or convolutional ones
- **D.** He initialization removes the need for a fan-in term entirely

---

### Question 6/6

Gradient clipping by norm rescales the entire gradient vector when its L2 norm exceeds a threshold, rather than clipping each element independently. Why is clipping by global norm generally preferred over clipping each gradient value independently?

- **A.** Clipping by norm is computationally cheaper because it requires no extra computation at all
- **B.** Clipping by norm preserves the relative direction of the gradient vector (it only rescales magnitude), whereas clipping individual elements independently can distort the direction of the update and harm optimization
- **C.** Clipping by norm and clipping by value always produce mathematically identical results
- **D.** Clipping by norm only works for convolutional layers

---

## Topics covered

**Syllabus units:** 3.4 Early Stopping & Weight Initialisation; 2.3 Vanishing & Exploding Gradients

- Early stopping monitors validation performance, Q1
- Zero initialisation: symmetry problem, Q2
- Small random initialisation and why its scale matters, Q3
- Xavier initialisation (fan-in + fan-out) for tanh/sigmoid, Q4
- He initialisation (2/fan_in) for ReLU, Q5
- Gradient clipping by global norm vs per element, Q6
