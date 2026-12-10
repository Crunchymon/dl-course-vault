# Unit 1: Neural network foundations: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [1.1 Intro to DL, perceptron, XOR](#11-intro-to-dl-perceptron-xor): 9 MCQ, 2 coding
- [1.2 Shallow networks & forward pass](#12-shallow-networks--forward-pass): 8 MCQ, 1 coding
- [1.3 Activation functions](#13-activation-functions): 14 MCQ, 2 coding
- [1.4 UAT, depth vs width](#14-uat-depth-vs-width): 0 MCQ, 0 coding

---

## 1.1 Intro to DL, perceptron, XOR

### 1.1 · Objective questions

#### 1.1-Q1

*Source: [Contest 1 Q3](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

A student trains a **single perceptron** on the following XOR dataset:  
x₁    x₂    XOR Target  
0    0    0  
0    1    1  
1    0    1  
1    1    0

The perceptron uses the step function:

Step(z)={1,   z≥0  
0,​  z<0​ }

Even after further training, the single perceptron cannot correctly classify all four inputs.

**Which of the following modifications correctly constructs a model that represents XOR?**

- **A.**

  ```
  Replace the step activation of the single perceptron with a sigmoid activation. The output is computed as:
  
  ŷ = σ(w₁x₁ + w₂x₂ + b)
  
  where the sigmoid function is:
  
  σ(z) = 1 / (1 + e⁻ᶻ)
  
  Train w₁, w₂, and b using gradient descent, and classify the output as class 1 whenever ŷ ≥ 0.5.
  ```
- **B.**

  ```
  Keep a single perceptron but increase the number of training epochs and adjust the learning rate during training. The output is computed as:
  
  z = w₁x₁ + w₂x₂ + b
  
  ŷ = Step(z)
  
  Update the weights and bias repeatedly using the perceptron learning rule until the classification error stops decreasing.
  ```
- **C.**

  ```
  Use a single perceptron in which the two inputs are added together and compared with a fixed threshold. Compute:
  
  z = x₁ + x₂ − 1
  
  and then calculate:
  
  ŷ = Step(z)
  
  Thus, the output becomes class 1 whenever the combined input value reaches or exceeds the selected threshold.
  ```
- **D.**

  ```
  Introduce two hidden units and compute:
  
  h₁ = Step(x₁ + x₂ − 0.5)
  
  h₂ = Step(x₁ + x₂ − 1.5)
  
  Then combine the outputs of the two hidden units using:
  
  ŷ = Step(h₁ − 2h₂ − 0.5)
  
  The hidden units therefore create intermediate representations before producing the final XOR output.
  ```

<details><summary>Answer (from the portal)</summary>

**Correct answer:** D

**Explanation:** perceptron only creates a straight decision boundary

</details>

#### 1.1-Q2

*Source: [Mid Sem quiz Q6](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A network uses several linear layers but no nonlinear activation. It receives only the two original binary inputs and must classify all four XOR cases using a threshold on one output. Training has converged but classification remains imperfect. Which change directly removes the representational limitation?

- **A.** Add a hidden ReLU layer of sufficient width
- **B.** Add wider linear layers while keeping all activations linear
- **C.** Use smaller learning-rate steps while keeping the same model
- **D.** Run additional epochs while keeping the same linear layers

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** A composition of linear layers is still linear. Thresholding its scalar output creates a linear decision boundary, which cannot separate XOR. A sufficiently wide nonlinear hidden layer can represent XOR. Width or depth alone without nonlinearities does not change the linear function class; changing optimization settings does not remove this representational limitation.

</details>

#### 1.1-Q3

*Source: [Quiz 01 Q1](../../DL/quizzes/Quiz_01_Deep_Learning_DL.md)*

What is the key distinction between traditional Machine Learning and Deep Learning, as discussed in the lecture?

- **A.** Traditional ML uses GPUs while Deep Learning uses CPUs.
- **B.** Traditional ML relies on human-curated (hand-crafted) features, while Deep Learning learns its own feature representations.
- **C.** Deep Learning only works on image data, while traditional ML works on all data types
- **D.** There is no real difference; the terms are interchangeable.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Classical ML depends on hand-crafted features; deep learning learns the feature representation itself.

</details>

#### 1.1-Q4

*Source: [Quiz 01 Q2](../../DL/quizzes/Quiz_01_Deep_Learning_DL.md)*

The AlexNet paper that triggered the 2012 "Big Bang" in AI was authored by Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton. Why is this story used as a case study?

- **A.** To show that only senior professors get credit for breakthroughs.
- **B.** To highlight how AlexNet failed and was later replaced by better models.
- **C.** To illustrate that the first author and primary technical architect (Krizhevsky) is far less publicly known than his co-authors, raising questions about how credit and visibility work in research
- **D.** To prove that GPUs were not important to AlexNet's success

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** The lecture used it as a credit-and-visibility story: the first author and main builder is the least known of the three.

</details>

#### 1.1-Q5

*Source: [Quiz 01 Q3](../../DL/quizzes/Quiz_01_Deep_Learning_DL.md)*

What does a single perceptron with a step activation function compute?

- **A.** The average of all input values only
- **B.** A weighted sum of inputs passed through a threshold to produce a binary output
- **C.** A random output regardless of inputs
- **D.** The maximum input value

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A perceptron takes a weighted sum of its inputs plus a bias and thresholds it to 0 or 1.

</details>

#### 1.1-Q6

*Source: [Quiz 01 Q4](../../DL/quizzes/Quiz_01_Deep_Learning_DL.md)*

Why can a single-layer perceptron not correctly classify the XOR function?

- **A.** Because XOR requires floating point weights only
- **B.** Because XOR's outputs are not linearly separable, so no single straight line can divide the classes
- **C.** Because XOR only has one input variable
- **D.** Because perceptrons cannot use binary inputs

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** XOR is not linearly separable, and one perceptron can only draw one straight line.

</details>

#### 1.1-Q7

*Source: [Quiz 01 Q5](../../DL/quizzes/Quiz_01_Deep_Learning_DL.md)*

In a linear model, what geometric shape does the decision boundary form in 2D input space?

- **A.** A spiral curve
- **B.** A closed circle
- **C.** A set of disconnected points
- **D.** A straight line

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** w·x + b = 0 is a line in 2D (a hyperplane in general).

</details>

#### 1.1-Q8

*Source: [Lab Quiz 01 Q1](../../DL/quizzes/Lab_Quiz_01_Deep_Learning_DL.md)*

A single perceptron with inputs x₁, x₂, weights w₁, w₂, and bias b computes its output y using which rule?

- **A.** y = step(w₁x₁ + w₂x₂ + b)
- **B.** y = (w₁x₁)(w₂x₂) + b
- **C.** y = max(x₁, x₂) + b
- **D.** y = (x₁ + x₂) / (w₁ + w₂)

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Weighted sum plus bias, then the step function.

</details>

#### 1.1-Q9

*Source: [Lab Quiz 01 Q2](../../DL/quizzes/Lab_Quiz_01_Deep_Learning_DL.md)*

In the linear model y = wx + b, what is the role of the bias term b?

- **A.** It scales the input x by a fixed factor
- **B.** It shifts the line vertically, so it need not pass through the origin (0, 0)
- **C.** It squashes y into the range [0, 1]
- **D.** It removes the need for the weight w

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The bias shifts the line so it does not have to pass through the origin.

</details>

### 1.1 · Coding questions

#### 1.1-C1: Single-Cell Perceptron - AND Gate with Gradient Descent

*Source: [Lab 01 Q1](../../DL/assignments/Lab_01_Deep_Learning_DL_Feed_Forward_Neural_Network_Intro.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** The Perceptron

**Original link:** https://my.newtonschool.co/playground/newton-box/9dkxg1eln8bk/

Rohan is prototyping a smart switch for his apartment in Bangalore: a single artificial neuron that should turn a light ON only when **both** the living-room switch **and** the kitchen switch are ON (a logical AND gate). His first attempt used a hard step-function perceptron trained with the classic perceptron learning rule, and it worked — but he wants to retrain the same neuron using **gradient descent** instead, so it generalizes to the smoother, probability-based neurons used in real neural networks.

A step function has zero gradient almost everywhere, so it cannot be used with gradient descent. You will replace it with the **sigmoid** activation function, and derive the weight-update rule from the derivative of the sigmoid instead of the simple "was the prediction right or wrong" rule.

Complete the `Perceptron` class using `numpy`:

- `predict(x)` must compute the weighted sum `z = weights · x + bias` and return `sigmoid(z)` — a continuous value between 0 and 1, not a hard 0/1 label.
- `train(X, y)` must update `self.weights` and `self.bias` using **gradient descent**: for each training example, compute `error = y_true - y_pred`, then the gradient `error * y_pred * (1 - y_pred)` (the sigmoid derivative folded in), then update `weights += learning_rate * gradient * x` and `bias += learning_rate * gradient`.
- Accumulate the squared error per epoch and stop training early once it drops below `0.1` — since sigmoid output never reaches an exact 0 or 1, you cannot wait for zero error the way a step-function perceptron could.

The infra cell above your workbench already defines `sigmoid(z)` and loads the AND-gate training data (`X`, `y`), and seeds numpy's random generator so your results are reproducible. Do not redefine or reseed anything yourself — just complete the class.

|  Rule |  Detail |
|---|---|
|  Library |  Only `numpy` — no `scikit-learn` or deep learning frameworks |  
|  Activation |  Sigmoid, not step function |  
|  Update rule |  Gradient descent (sigmoid-derivative delta rule), not the raw perceptron rule |  
|  Classification |  Threshold `predict(x) >= 0.5` to get the 0/1 class label |  
|  Do not rename |  Keep the class name `Perceptron` and method names `predict`, `train` exactly as given |

#### 1.1-C2: Gate Alarm: Why XOR Needs a Hidden Layer

*Source: [Lab 13 Q8](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/skzv4o0gj0sz/

A metro gate has two sensors. The alarm must ring when **exactly one** sensor fires: this is the XOR pattern. A single neuron can draw only one straight line, so it cannot separate XOR. A network with a hidden layer can. In this question you check that with real numbers.

```
single neuron : y_one = sigmoid(X @ w + b)
hidden layer  : hidden = sigmoid(X @ W1 + b1)
                y_two  = sigmoid(hidden @ W2 + b2)
```

**Task:** All weights are given as tensors. Fill every `...` in the notebook steps:

- `y_one`: the single neuron's output for all 4 inputs, shape `[4, 1]`, using `@` and `torch.sigmoid`.
- `hidden`: the hidden layer output, shape `[4, 2]`.
- `y_two`: the network output, shape `[4, 1]`, computed from `hidden`.
- `labels_one`, `labels_two`: `1.0` where the output is greater than `0.5`, else `0.0` (compare, then `.float()`).
- `correct_one`, `correct_two`: how many labels equal `y`, as plain `int`s via `.item()`.

**Example 1:**

```
Input:  X = [[0,0], [0,1], [1,0], [1,1]], w = [[6.0], [6.0]], b = [-3.0]
Output: y_one = [0.047, 0.953, 0.953, 1.0] (rounded), correct_one = 3
Explanation: the neuron behaves like OR, so it wrongly rings for input [1, 1].
```

**Example 2:**

```
Input:  W1 = [[6.0, -6.0], [6.0, -6.0]], b1 = [-3.0, 9.0], W2 = [[8.0], [8.0]], b2 = [-12.0]
Output: y_two = [0.026, 0.962, 0.962, 0.026] (rounded), correct_two = 4
Explanation: hidden neuron 1 acts like OR, hidden neuron 2 like NAND;
             the output neuron combines them with AND, which gives XOR.
```

**Constraints:**

- `X` is always the 4 XOR inputs; `w` is `[2, 1]`, `W1` is `[2, 2]`, `W2` is `[2, 1]`.
- No output is exactly `0.5`.

**Important:** Your code will be tested with weights different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.


---

## 1.2 Shallow networks & forward pass

### 1.2 · Objective questions

#### 1.2-Q1

*Source: [Contest 1 Q2](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 3 XP*

Consider the neural network architecture shown in the diagram:  

![image](../../DL/contests/images/3025b2b7fe884637af3f03f392c5cb38.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/ckeditor_uploads/2026/09/02/3025b2b7fe884637af3f03f392c5cb38.png)*

  
How many trainable weights and biases does this network contain in total?

- **A.** 168 weights and 25 biases
- **B.** 193 weights and 24 biases
- **C.** 168 weights and 24 biases
- **D.** 193 weights and 25 biases

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Weights between the input layer and Hidden Layer 1:    2×16=32,
Weights between Hidden Layer 1 and Hidden Layer 2:   16×8=128,
Weights between Hidden Layer 2 and the output layer:   8×1=8,

Therefore, the total number of weights is:

32+128+8=168,

Each neuron in the hidden and output layers has its own bias:

16+8+1=25 biases,

The input layer does not have trainable biases because it only receives and passes the input values; it does not perform a weighted-sum calculation. 

	​

</details>

#### 1.2-Q2

*Source: [Contest 1 Q4](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

For the neural network shown, the hidden neurons and the output neuron uses **ReLU activation.**  

![image](../../DL/contests/images/6d66b826fb744f49b9325c67058b4fc2.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/ckeditor_uploads/2026/09/10/6d66b826fb744f49b9325c67058b4fc2.png)*

For the input:

**x = 0.8**

what is the final output **y** of the network?

- **A.** 0
- **B.** −0.76
- **C.** 0.76
- **D.** 0.14

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** a1 = ReLU(0.3 - 0.8) => ReLU(-0.5) => 0,

a2 = ReLU(-1 + 2(0.8)) => ReLU(0.6) => 0.6,

a3 = ReLU(-0.5 + 0.65(0.8)) => ReLU(0.02) => 0.02,

y = -0.3 + 2(0) - 1(0.6) + 7(0.02) => -0.76

Since the output layer also uses ReLU:  ŷ = ReLU(−0.76) = 0

</details>

#### 1.2-Q3

*Source: [Contest 1 Q9](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

What is the main purpose of the forward pass?

- **A.** To compute the prediction from the input using the current parameters
- **B.** To update the parameters before a prediction is produced
- **C.** To propagate gradients from the loss toward the input
- **D.** To remove the hidden neuron after each training example

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** The forward pass uses the current weights, biases, and activations to transform the input into a prediction.

</details>

#### 1.2-Q4

*Source: [Contest 1 Q11](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

A 1-1-1 network uses h = ReLU(w1x + b1) and y_hat = w2h + b2. If x = 2, w1 = 1.5, b1 = -1, w2 = 2, and b2 = 0.5, what is y_hat?

- **A.** 2.5
- **B.** 4
- **C.** 4.5
- **D.** 5.5

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** The hidden value is h = ReLU(1.5 × 2 - 1) = ReLU(2) = 2. Therefore, y_hat = 2 × 2 + 0.5 = 4.5.

</details>

#### 1.2-Q5

*Source: [Contest 1 Q30](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

Which of the following best describes what happens to the **input data during forward propagation** in a neural network?

- **A.** It is converted directly into gradients
- **B.** It flows layer by layer to compute the final prediction
- **C.** It is used only to update the bias values
- **D.** It flows backward from the output layer to the input layer

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** In forward propagation, input data moves from the input layer → hidden layers → output layer. Each layer performs a weighted sum, applies an activation function, and passes its output to the next layer until the final prediction is obtained.

</details>

#### 1.2-Q6

*Source: [Quiz 02 Q4](../../DL/quizzes/Quiz_02_Shallow_Neural_Network.md) · 3 XP*

How does adding a single hidden layer with nonlinear activation allow a shallow neural network to solve the XOR problem?

- **A.** It simply increases the number of inputs without changing separability
- **B.** It removes the need for weights between hidden and output layers
- **C.** The hidden layer creates intermediate nonlinear feature combinations that transform the input space into one where the classes become linearly separable
- **D.** It converts the problem into a purely linear regression task

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** Each hidden unit applies a nonlinear function to a linear combination of inputs, effectively bending the decision boundary. Combining two or more such units lets the network carve out the XOR pattern, which is impossible with a single linear boundary.

</details>

#### 1.2-Q7

*Source: [Quiz 02 Q5](../../DL/quizzes/Quiz_02_Shallow_Neural_Network.md) · 3 XP*

In forward propagation through a multi-layer network, in what order are computations performed?

- **A.** From output to input, then reversed
- **B.** Only the final layer is computed; hidden layers are skipped
- **C.** Layer by layer from input to output, applying weights, bias, and activation at each layer before passing the result forward
- **D.** All layers are computed simultaneously in a single matrix multiplication regardless of order

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** Forward propagation computes each layer's pre-activation (weighted sum plus bias) and activation in sequence, using the previous layer's output as the next layer's input, moving from the input layer to the output layer.

</details>

#### 1.2-Q8

*Source: [Lab Quiz 02 Q1](../../DL/quizzes/Lab_Quiz_02_Forward_Propagation_Network_Revision.md)*

A shallow network has inputs x₁ = 1, x₂ = 2 feeding one hidden unit h with ReLU activation, weights w₁ = 1, w₂ = -0.5, bias b = 0.5; the hidden unit feeds the output y with weight w_out = 3 and bias b_out = -1 (see diagram below the table). Using pre = w₁x₁ + w₂x₂ + b, h = ReLU(pre), y = w_out·h + b_out, what is y?  

  

![image](../../DL/quizzes/images/30e499c013d7447c856610f7c01aadea.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/ckeditor_uploads/2026/07/15/30e499c013d7447c856610f7c01aadea.png)*

![image](../../DL/quizzes/images/6fca18d377124f88992949cdc0497f36.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/thumbnail/assessment/question/6fca18d377124f88992949cdc0497f36.png)*

- **A.** y = -0.5
- **B.** y = 0.5
- **C.** y = 1.5
- **D.** y = 2.0

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** pre = 1·1 + (−0.5)·2 + 0.5 = 0.5, h = ReLU(0.5) = 0.5, y = 3·0.5 − 1 = 0.5.

</details>

### 1.2 · Coding questions

#### 1.2-C1: Build a Simple Feed-Forward Neural Network and Perform a Forward Pass

*Source: [Mid Sem coding paper Q1](../../DL/contests/Deep_Learning_Mid_Sem_Assignment.md) · **asked in an exam***

**Type:** Newton Box · **Difficulty:** Medium · **Portal topic tag:** Feed Forward Neural Network

**Original link:** https://my.newtonschool.co/playground/newton-box/l5lymtyc18yt/

You are given data for 5 students. Each student has 4 numerical features:

1. study time
2. assignment score
3. quiz score
4. attendance

Your task is to build a simple feed-forward neural network using PyTorch and perform a forward pass.


---

## 1.3 Activation functions

### 1.3 · Objective questions

#### 1.3-Q1

*Source: [Contest 1 Q25](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

Match each activation function to its correct output range. For each of the following functions, identify the range of values its output can take: `Linear`, `Sigmoid`, `Tanh`, and `ReLU`. Which option lists all four ranges correctly?

- **A.** Linear `(-∞, ∞)`, Sigmoid `(0, 1)`, Tanh `(-1, 1)`, ReLU `[0, ∞)`
- **B.** Linear `[0, ∞)`, Sigmoid `(-1, 1)`, Tanh `(0, 1)`, ReLU `(-∞, ∞)`
- **C.** Linear `(-∞, ∞)`, Sigmoid `(-1, 1)`, Tanh `(0, 1)`, ReLU `[0, ∞)`
- **D.** Linear `(0, 1)`, Sigmoid `(0, 1)`, Tanh `(-1, 1)`, ReLU `(0, ∞)`

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** `Linear` is unbounded, so its output spans `(-∞, ∞)`. `Sigmoid` squashes any input to `(0, 1)`, while `Tanh` maps to the zero-centered range `(-1, 1)` — these two are *swapped* in option C. `ReLU` outputs `max(0, x)`, giving `[0, ∞)` with *0 included*, not the open interval `(0, ∞)` shown in option D.

</details>

#### 1.3-Q2

*Source: [Contest 1 Q26](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

You're comparing `tanh` and `sigmoid` on zero-mean, standardized inputs. Both are monotonic S-curves. What's the *practical* reason `tanh` often trains faster in hidden layers?

- **A.** tanh has a larger maximum gradient than sigmoid and also produces zero-centered activations. Its derivative can reach 1.0, whereas the maximum sigmoid derivative is 0.25, so gradient signals can be stronger and weight updates are often better balanced around zero.
- **B.** tanh produces only non-negative activations, similar to ReLU, which prevents negative intermediate values from propagating through the network. This allows the optimizer to update weights more consistently and therefore usually speeds up convergence.
- **C.** tanh completely avoids the vanishing-gradient problem because its derivative remains close to 1 for all possible input values. As a result, gradients can propagate through many hidden layers without becoming significantly smaller during backpropagation.
- **D.** tanh directly converts hidden-layer activations into probability-like values between 0 and 1. Because these values can be interpreted as confidence scores, the loss function receives better-scaled inputs and therefore converges more rapidly during training.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** **Correct answer: A**

Sigmoid outputs are always positive, so gradients during backprop all share the same sign — causing zig-zag updates. `tanh` is zero-centered, avoiding this, and has a steeper max gradient (1.0 vs 0.25), speeding up early training. It still saturates at the extremes though, so it doesn't eliminate vanishing gradients entirely — just delays it (which is why C is wrong).

</details>

#### 1.3-Q3

*Source: [Contest 1 Q27](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

Consider the following statements about activation functions:  
(1) Stacking layers that all use a linear activation `f(z) = z` collapses to a single linear layer, no matter how many layers you add.  
(2) Both `sigmoid` and `tanh` saturate (flatten) at large `|z|`, which can cause the vanishing-gradient problem.  
(3) `ReLU` is zero-centered, so its outputs are balanced around 0.  
(4) A "dying ReLU" neuron outputs 0 for some inputs and has zero gradient there, so it stops learning.  
(5) `Softmax` outputs are always positive and sum to exactly 1, which is why it is used at the output layer for multi-class classification.  
(6) `Sigmoid` outputs can be negative for large negative `z`.  

Which of the above statements are *incorrect*?

- **A.** (1) and (4) only
- **B.** (3) and (6) only
- **C.** (3), (5) and (6) only
- **D.** (2) and (3) only

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** The incorrect statements are (3) and (6). (3) is wrong because `ReLU` is *not* zero-centered — its range is `[0, ∞)`, so its outputs are always non-negative; zero-centering is a property of `tanh`. (6) is wrong because `sigmoid`'s range is `(0, 1)`, so its output is always strictly positive and never negative. All other statements are correct: stacked linear layers collapse into one linear map (1); `sigmoid` and `tanh` saturate at large `|z|` and can cause vanishing gradients (2); a "dying ReLU" that always outputs 0 has zero gradient and stops learning (4); and `softmax` outputs are positive and sum to 1 (5).

</details>

#### 1.3-Q4

*Source: [Contest 1 Q28](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

**Consider the following statements about activation functions used in neural networks:(1)** If you sketch `tanh(x)`, the curve is an S-shape squeezed between `-1` and `1` and is symmetric about the origin — this zero-centering is why `tanh` is often preferred over `sigmoid` in *hidden* layers.

**(2)** Picture the `sigmoid` curve flattening out as `x → ∞`: it gets closer and closer to `1` but never actually touches it. Because of this, a `sigmoid` output unit is capable of predicting an exact probability of `1.0` for inputs that are large enough.

**(3)** Somewhat surprisingly, if you use `softmax` with exactly two output units, the probability it assigns to class 1 turns out to be mathematically identical to what a single `sigmoid` unit would output — so the two setups are just different implementations of the same idea.

**(4)** In case of `ReLU` graph : for `x ≥ 0` it's the straight line `y = x`, so the slope (gradient) of `ReLU` at any positive input is always exactly `1`, no matter how large that input gets — unlike `sigmoid` or `tanh`, whose gradients shrink toward `0` as inputs grow large in magnitude.

**(5)** The `Leaky ReLU` graph is almost identical to plain `ReLU`, except the "flat" part for `x < 0` isn't actually flat — it's tilted very slightly downward, letting a small gradient trickle through even for negative inputs.

**(6)** If a network's hidden layers use only linear activations (no `ReLU`, `tanh`, or `sigmoid` anywhere in between), then stacking 10 hidden layers together is mathematically no more powerful than using just a single hidden layer — the whole deep stack collapses into one equivalent linear transformation.

**Which of the above statements are *incorrect*?**

- **A.** (2) and (4) only
- **B.** (1) and (3) only
- **C.** (2) only
- **D.** (3) and (6) only

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** Statement (2) contradicts itself. It correctly starts by saying the `sigmoid` curve "never actually touches" `1` as `x → ∞` — that part is true, sigmoid's output range is the open interval `(0, 1)`, excluding both endpoints. But then it claims a sigmoid unit *can* output an exact `1.0` for large enough inputs — which directly contradicts what was just said. No finite input ever makes `sigmoid(x)` equal exactly `1`; it only gets arbitrarily close.

The rest are all correct, even though some sound like they should be traps:

- **(1)** True. `tanh` really is a rescaled, zero-centered version of `sigmoid` (`tanh(x) = 2·sigmoid(2x) - 1`), and that zero-centering helps gradients flow more symmetrically during training, which is why it's often favored in hidden layers.
- **(3)** True. Two-class `softmax` reduces algebraically to the same function as a single `sigmoid` unit — the extra output unit is redundant, since the two class probabilities must sum to `1` either way.
- **(4)** True. For `x ≥ 0`, `ReLU(x) = x`, so its gradient is a constant `1` with no saturation — unlike `sigmoid`/`tanh`, whose gradients shrink toward `0` for large `|x|`. This is one of the real reasons `ReLU` helps against vanishing gradients on the positive side.
- **(5)** True. `Leaky ReLU` replaces the flat `0` region of `ReLU` for `x < 0` with a small nonzero slope (e.g. `0.01x`), so gradient can still flow even when the input is negative.
- **(6)** True. A composition of linear functions is itself linear, so stacking any number of purely linear layers collapses mathematically into a single linear transformation — depth adds no extra representational power without a nonlinear activation somewhere in between.

</details>

#### 1.3-Q5

*Source: [Contest 1 Q29](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 3 XP*

A neural network with `ReLU` hidden layers is trained with a fairly high learning rate. Partway through training, a large fraction of neurons output 0 for every input in the batch and stop updating entirely. Which change to the *hidden-layer* activation most directly mitigates this failure while keeping most of `ReLU`'s benefits?

- **A.** Replace `ReLU` with `sigmoid` in every hidden layer
- **B.** Replace `ReLU` with `Leaky ReLU`
- **C.** Replace `ReLU` with `softmax` in every hidden layer
- **D.** Replace `ReLU` with a linear activation (no non-linearity)

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** This is the "dying ReLU" problem: `ReLU` outputs 0 and has zero gradient for all negative inputs, so a neuron pushed into the negative region for every sample gets no gradient and never recovers. `Leaky ReLU` (and variants like PReLU/ELU) give a small non-zero slope for negative inputs, so those units keep receiving gradient and can recover — while retaining `ReLU`'s non-saturating behavior for positive inputs. Reverting to `sigmoid` (A) reintroduces saturation and vanishing gradients; `softmax` (C) is an output-layer function that normalizes across units and is not used as a hidden-layer activation; and a linear activation (D) removes all non-linearity, collapsing the network's expressive power.

</details>

#### 1.3-Q6

*Source: [Quiz 02 Q1](../../DL/quizzes/Quiz_02_Shallow_Neural_Network.md) · 1 XP*

Why is the sigmoid function's output range of (0, 1) particularly useful for a binary classification output layer?

- **A.** Because it guarantees the gradient is always zero
- **B.** Because the output can be directly interpreted as the probability of the positive class
- **C.** Because it always produces negative outputs
- **D.** Because it is unbounded, like a linear function

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Sigmoid squashes any real-valued input into (0,1), and this bounded range maps naturally onto a probability, which is why it's the standard choice for binary classification output neurons.

</details>

#### 1.3-Q7

*Source: [Quiz 02 Q2](../../DL/quizzes/Quiz_02_Shallow_Neural_Network.md) · 1 XP*

A binary classification model applies a Linear layer followed by a Sigmoid activation. What is the purpose of the Sigmoid layer here?

- **A.** To normalize the input features before training
- **B.** To squash the raw linear output into a (0, 1) range representing a probability, suited for binary classification
- **C.** To speed up gradient descent convergence
- **D.** To convert the output into a one-hot encoded vector

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Sigmoid squashes the linear output into (0,1), which is exactly what a binary cross-entropy loss expects as input: a predicted probability.

</details>

#### 1.3-Q8

*Source: [Quiz 02 Q3](../../DL/quizzes/Quiz_02_Shallow_Neural_Network.md) · 2 XP*

Tanh is often preferred over sigmoid for hidden layers mainly because:

- **A.** Tanh is unbounded, unlike sigmoid
- **B.** Tanh completely eliminates the vanishing gradient problem
- **C.** Tanh has no derivative, so backpropagation is simpler
- **D.** Tanh's output is zero-centered, which helps gradients not consistently push weights in one direction during optimization

<details><summary>Answer (from the portal)</summary>

**Correct answer:** D

**Explanation:** Because tanh ranges over (-1, 1) and is centered at 0, its outputs don't all carry the same sign, which avoids the zig-zagging weight updates that can happen when every activation is positive (as with sigmoid).

</details>

#### 1.3-Q9

*Source: [Quiz 03 Q1](../../DL/quizzes/Quiz_03_ELU.md), [Lab Quiz 04 Q3](../../DL/quizzes/Lab_Quiz_04_ReLU_and_Leaky_ReLU.md)*

In the lab you computed ELU at z = -2 with alpha = 1, using the formula alpha*(e^z - 1). What is the approximate output (to 2 decimals), and how does this compare with what ReLU would give for the same input?

- **A.** It removes all nonlinearity from the network entirely.
- **B.** It guarantees that the loss function becomes convex.
- **C.** It pushes the mean activation closer to zero (reducing bias shift), which can speed up learning, while maintaining a non-zero gradient for z<0, thereby reducing the likelihood of dead neurons.
- **D.** It eliminates the need for backpropagation.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** The options do not match the stem (portal error). Numerically ELU(−2) = e^−2 − 1 ≈ −0.86 while ReLU gives 0; C is the only true statement about ELU: mean activation nearer zero and a non-zero gradient for z < 0.

</details>

#### 1.3-Q10

*Source: [Quiz 03 Q2](../../DL/quizzes/Quiz_03_ELU.md)*

Why is softmax typically applied only at the output layer of a multi-class classifier, rather than in hidden layers?

- **A.** Softmax normalizes outputs into a probability distribution summing to 1, which is meaningful for choosing one class among many, but would destroy independent, useful feature signals if forced onto hidden layer activations
- **B.** Softmax only works when inputs are already binary
- **C.** Softmax cannot be differentiated, so it is incompatible with backpropagation
- **D.** Softmax always outputs exactly zero for any negative logit

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Softmax couples all units into one distribution summing to 1, which suits a one-of-many output but would destroy independent hidden features.

</details>

#### 1.3-Q11

*Source: [Lab Quiz 03 Q1](../../DL/quizzes/Lab_Quiz_03_Activation_Functions.md)*

The sigmoid activation function is defined as σ(z) = 1 / (1 + e⁻ᶻ)  
find σ(0) and explain its significance in the shape and symmetry of the sigmoid function.

- **A.** 0.5 — it is the inflection point of the S-curve, where the gradient is at its maximum (0.25)
- **B.** 1 — sigmoid saturates immediately at the origin
- **C.** 0 — sigmoid always starts at zero
- **D.** -0.5 — sigmoid is centered below zero

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** σ(0) = 1/(1 + 1) = 0.5, the centre of the S-curve, where the slope σ(1 − σ) peaks at 0.25.

</details>

#### 1.3-Q12

*Source: [Lab Quiz 03 Q2](../../DL/quizzes/Lab_Quiz_03_Activation_Functions.md)*

The tanh activation function maps any input to a value between −1 and +1. As the input becomes very large and positive (for example, z=5), the output of tanh(z) approaches +1.  

What is the most important implication of this behavior during neural network training?

- **A.** The neuron remains in the linear region, so gradients stay large and learning becomes faster.
- **B.** The neuron saturates near +1, causing its gradient to become very small, which slows or even stops learning during backpropagation.
- **C.** The output continues increasing beyond +1, leading to exploding gradients.
- **D.** The neuron produces random outputs, making the model unstable.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Near ±1 the derivative 1 − tanh² is close to 0, so the neuron saturates and its gradient vanishes.

</details>

#### 1.3-Q13

*Source: [Lab Quiz 04 Q1](../../DL/quizzes/Lab_Quiz_04_ReLU_and_Leaky_ReLU.md)*

Given z = −3, compute the outputs of ReLU(z) = max(0, z) and Leaky ReLU(z) = max(αz, z) with α = 0.01. What output does each function give?

- **A.** ReLU gives -0.03, and Leaky ReLU gives 0
- **B.** ReLU gives -3, and Leaky ReLU gives -3
- **C.** ReLU gives 0, and Leaky ReLU also gives 0
- **D.** ReLU gives 0, and Leaky ReLU gives -0.03

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** ReLU(−3) = 0; Leaky ReLU(−3) = 0.01 × (−3) = −0.03.

</details>

#### 1.3-Q14

*Source: [Lab Quiz 04 Q2](../../DL/quizzes/Lab_Quiz_04_ReLU_and_Leaky_ReLU.md)*

A neural network produces a set of **logits** (raw output scores) before the final classification layer. The **Softmax** function first applies the exponential operation to each logit and then normalizes the results. Why is exponentiating the logits necessary instead of directly dividing the raw logits by their sum?

- **A.** Because exponentiating is the only way to guarantee the outputs sum to exactly 1.
- **B.** Because raw logits can be negative or zero, and exponentiating ensures every value becomes strictly positive before normalization while also increasing the relative differences between logits, allowing the largest logit to receive the highest probability.
- **C.** Because dividing raw logits directly is computationally slower than exponentiating them.
- **D.** Because Softmax only works correctly when all logits are already positive numbers.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Logits can be negative or zero; exp makes every value positive and widens the gaps before normalising.

</details>

### 1.3 · Coding questions

#### 1.3-C1: Spot the Dead ReLU Neuron

*Source: [Lab 02 Q1](../../DL/assignments/Lab_02_Activation_Functions_Sigmoid_Tanh_Post_Class.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Activation Functions

**Original link:** https://my.newtonschool.co/playground/newton-box/7q3tg26il5wy/

A small feedforward network has one hidden layer of 3 ReLU units followed by a single output unit. Instead of `nn.Linear` or `nn.Module`, every weight and bias is a plain scalar:

![image](../../DL/assignments/images/3fc3e70bbcd40e87.jpg)

- `w1, b1`, `w2, b2`, `w3, b3` — one weight/bias pair per hidden neuron
- `v1, v2, v3, b_out` — one weight per hidden neuron feeding the output, plus an output bias

These scalars and the input tensor `x` are already defined for you in the infra cell. One of the three hidden weights is negative, which means that for a certain range of positive inputs, that neuron's pre-activation never crosses zero — after `ReLU` it stays permanently at zero. This is the classic **dead ReLU** failure mode: the neuron contributes nothing to the output no matter what the input is, because its gradient is also zero everywhere in that range, so it can never recover during training.

**Task:** in the workbench cell, using the provided scalars and `x`, compute:

- `z1, z2, z3` — `w * x + b` for each neuron. Shape `(N, 1)` each.
- `a1, a2, a3` — `torch.relu` applied to each `z`. Shape `(N, 1)` each.
- `a` — `a1, a2, a3` concatenated along `dim=1`. Shape `(N, 3)`.
- `y` — `b_out + v1*a1 + v2*a2 + v3*a3`. Shape `(N, 1)`.
- `is_dead` — boolean per neuron: `True` if that neuron's activation is 0 for every one of the `N` inputs. Shape `(3,)`.

Use `torch.relu` per neuron and combine the activations with `torch.cat` — do not build the network with `nn.Linear` or `nn.Module`. Use the provided scalars and `x` directly rather than hardcoding numbers, since the exact configuration is randomized per test run. Do not rename any of the required variables, and do not reassign `w1, b1, w2, b2, w3, b3, v1, v2, v3, b_out`, or `x`.

#### 1.3-C2: Activation Functions and the Dead ReLU Neuron

*Source: [Lab 13 Q9](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/7bic9gq57poj/

Each hidden neuron computes a pre-activation `z = w * x + b` and then applies an activation function. ReLU outputs `0` for every negative `z`. If a neuron's `z` is negative for **all** inputs, the neuron always outputs 0 and stops learning. This is a *dead* ReLU neuron. Leaky ReLU avoids this by letting a small slope through for negative values.

**Task:** Given the input tensor `x` and one weight and bias per neuron in `w` and `b` (3 neurons), fill every `...` in the notebook steps:

- `z`: the pre-activations, shape `[N_POINTS, 3]`, where `z[i][j] = w[j] * x[i] + b[j]`. Use `x.unsqueeze(1)` and broadcasting.
- `a_sigmoid`, `a_tanh`, `a_relu`: `torch.sigmoid`, `torch.tanh`, `torch.relu` applied to `z`.
- `a_leaky`: `nn.LeakyReLU(negative_slope=0.1)` applied to `z`.
- `dead`: a boolean tensor with one value per neuron, `True` when that neuron's ReLU output is `0` for every input (use `.all(dim=...)`).
- `n_dead`: the number of dead neurons, as a plain `int`.

**Example 1:**

```
Input:  x = torch.linspace(-2.0, 2.0, 9), w = [1.5, -2.0, 0.5], b = [-1.0, 0.5, -3.0]
Output: z[0] = [-4.0, 4.5, -4.0]
        a_leaky[0] = [-0.4, 4.5, -0.4]
Explanation: for x = -2.0: 1.5*(-2) - 1 = -4.0, -2*(-2) + 0.5 = 4.5, 0.5*(-2) - 3 = -4.0;
             Leaky ReLU multiplies the negatives by 0.1.
```

**Example 2:**

```
Input:  the same data
Output: dead = [False, False, True], n_dead = 1
Explanation: neuron 3 has z = 0.5x - 3, which is at most -2.0 on [-2, 2],
             so its ReLU output is always 0.
```

**Constraints:**

- 3 neurons; 5 ≤ `N_POINTS` ≤ 20
- `X_START` < `X_END`

**Important:** Your code will be tested with inputs and weights different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.


---

## 1.4 UAT, depth vs width

No portal questions for this sub-topic. See the practice sets in [`../practice/`](../practice/).
