# Shallow Neural Network, Forward Propagation Network, Activation Functions, Sigmo ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 12 Aug 2026
- **Questions:** 5
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/alhcu7zgfipg
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Activation Functions, Shallow Neural Network, Forward Propagation Network, Sigmoid, Tanh

---

## Questions

### Question 1/5

*XP: 1*

Why is the sigmoid function's output range of (0, 1) particularly useful for a binary classification output layer?

- **A.** Because it guarantees the gradient is always zero
- **B.** Because the output can be directly interpreted as the probability of the positive class
- **C.** Because it always produces negative outputs
- **D.** Because it is unbounded, like a linear function

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Sigmoid squashes any real-valued input into (0,1), and this bounded range maps naturally onto a probability, which is why it's the standard choice for binary classification output neurons.

</details>

---

### Question 2/5

*XP: 1*

A binary classification model applies a Linear layer followed by a Sigmoid activation. What is the purpose of the Sigmoid layer here?

- **A.** To normalize the input features before training
- **B.** To squash the raw linear output into a (0, 1) range representing a probability, suited for binary classification
- **C.** To speed up gradient descent convergence
- **D.** To convert the output into a one-hot encoded vector

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Sigmoid squashes the linear output into (0,1), which is exactly what a binary cross-entropy loss expects as input: a predicted probability.

</details>

---

### Question 3/5

*XP: 2*

Tanh is often preferred over sigmoid for hidden layers mainly because:

- **A.** Tanh is unbounded, unlike sigmoid
- **B.** Tanh completely eliminates the vanishing gradient problem
- **C.** Tanh has no derivative, so backpropagation is simpler
- **D.** Tanh's output is zero-centered, which helps gradients not consistently push weights in one direction during optimization

<details><summary>Answer</summary>

**Correct answer:** D

**Explanation:** Because tanh ranges over (-1, 1) and is centered at 0, its outputs don't all carry the same sign, which avoids the zig-zagging weight updates that can happen when every activation is positive (as with sigmoid).

</details>

---

### Question 4/5

*XP: 3*

How does adding a single hidden layer with nonlinear activation allow a shallow neural network to solve the XOR problem?

- **A.** It simply increases the number of inputs without changing separability
- **B.** It removes the need for weights between hidden and output layers
- **C.** The hidden layer creates intermediate nonlinear feature combinations that transform the input space into one where the classes become linearly separable
- **D.** It converts the problem into a purely linear regression task

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** Each hidden unit applies a nonlinear function to a linear combination of inputs, effectively bending the decision boundary. Combining two or more such units lets the network carve out the XOR pattern, which is impossible with a single linear boundary.

</details>

---

### Question 5/5

*XP: 3*

In forward propagation through a multi-layer network, in what order are computations performed?

- **A.** From output to input, then reversed
- **B.** Only the final layer is computed; hidden layers are skipped
- **C.** Layer by layer from input to output, applying weights, bias, and activation at each layer before passing the result forward
- **D.** All layers are computed simultaneously in a single matrix multiplication regardless of order

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** Forward propagation computes each layer's pre-activation (weighted sum plus bias) and activation in sequence, using the previous layer's output as the next layer's input, moving from the input layer to the output layer.

</details>

---

## Topics covered

**Syllabus units:** 1.3 Activation Functions; 1.2 Shallow Neural Networks & Forward Propagation

- Sigmoid output range (0, 1) as a probability for binary classification, Q1, Q2
- Tanh vs sigmoid in hidden layers (zero-centred output), Q3
- A nonlinear hidden layer lets a shallow network solve XOR, Q4
- Order of computations in forward propagation (weighted sum → activation, layer by layer), Q5
