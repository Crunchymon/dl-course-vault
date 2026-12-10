# Chain rule, Forward Pass, Backward Pass, Backpropagation Algorithm, Gradient Flo ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 26 Aug 2026
- **Questions:** 4
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/nuwjo0e2esi5
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Vanishing Gradients, Chain rule, Forward Pass, Backpropagation Algorithm

---

## Questions

### Question 1/4

In backpropagation, loss L depends on weight w through a chain of intermediate variables: w → z → a → L. Which expression correctly applies the chain rule to compute ∂L/∂w?

- **A.** ∂L/∂w = ∂L/∂a + ∂a/∂z + ∂z/∂w
- **B.** ∂L/∂w = (∂L/∂a) · (∂a/∂z) · (∂z/∂w)
- **C.** ∂L/∂w = (∂L/∂a) / (∂a/∂z) / (∂z/∂w)
- **D.** ∂L/∂w = max(∂L/∂a, ∂a/∂z, ∂z/∂w)

---

### Question 2/4

Which statement correctly distinguishes the forward pass from the backward pass when training a neural network?

- **A.** The forward pass computes gradients of the loss w.r.t. the weights; the backward pass computes the model's predictions
- **B.** The forward pass and backward pass refer to exactly the same computation, just under different names
- **C.** The forward pass propagates inputs through the network layer by layer to compute the output and loss; the backward pass propagates gradients of the loss back through the network to update the weights
- **D.** The forward pass runs only once ever during training, while the backward pass runs at every training step using that same single forward pass

---

### Question 3/4

The backpropagation algorithm computes gradients for every weight in a deep network efficiently. What is the key strategy that makes it efficient?

- **A.** Recomputing the entire loss independently for every single weight by slightly perturbing it (numerical differentiation)
- **B.** Applying the chain rule from the output layer back to the input layer, reusing already-computed downstream gradients as they flow backward, so each layer's gradient is computed with a small constant amount of extra work instead of retracing the whole graph
- **C.** Randomly guessing gradient values and refining them through trial and error
- **D.** Computing the gradient only for the very first layer, then copying that same value to every other layer

---

### Question 4/4

Vanishing and exploding gradients are two opposite failure modes that can occur when backpropagating through many layers. What generally causes each?

- **A.** Vanishing gradients are caused by too high a learning rate, and exploding gradients by too low a learning rate — both unrelated to network depth
- **B.** Both occur only when using the ReLU activation function, and never occur with sigmoid or tanh
- **C.** Repeatedly multiplying gradients by factors consistently less than 1 across many layers (e.g., small weights or saturated sigmoid/tanh derivatives) causes gradients to shrink toward zero (vanishing); repeatedly multiplying by factors consistently greater than 1 causes gradients to grow exponentially (exploding)
- **D.** Vanishing gradients occur only during the forward pass, while exploding gradients occur only at weight initialization, before any training begins

---

## Topics covered

**Syllabus units:** 2.2 Computational Graphs, Chain Rule & Backpropagation; 2.3 Vanishing & Exploding Gradients

- Chain rule ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w, Q1
- Forward pass vs backward pass, Q2
- Why backpropagation is efficient (reusing intermediate gradients), Q3
- Causes of vanishing vs exploding gradients, Q4
