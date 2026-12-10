# Deep Learning Contest 1 2024 batch

- **Subject:** DL - E (Deep Learning)
- **Type:** Quiz contest
- **Date:** 11 Sep 2026
- **Questions:** 30
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/nn54z54arn2a
- **Contest list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Contest&subject=v0lmd610dxck&contest-tab=quiz

---

## Questions

### Question 1/30

*XP: 3*

Newton School wants to find the **total attendance for each section across all 3 days**.

Consider the following PyTorch tensor:  

import torch  

attendance = [  
[45, 50, 38, 42, 47],  
[40, 44, 35, 39, 41],  
[48, 52, 40, 45, 49]  
]  

attendance_tensor = torch.tensor(attendance)  

total_attendance = __________  

Which line of code correctly computes the total attendance for each section across all 3 days?

- **A.** attendance_tensor.sum(dim=1)
- **B.** attendance_tensor.sum(dim=0)
- **C.** attendance_tensor.mean(dim=0)
- **D.** attendance_tensor.sum()

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** dim=0 means we sum down the rows, combining the attendance values for each section across all 3 days.

For example, for the first section:

45 + 40 + 48 = 133

</details>

---

### Question 2/30

*XP: 3*

Consider the neural network architecture shown in the diagram:  

![image](images/3025b2b7fe884637af3f03f392c5cb38.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/ckeditor_uploads/2026/09/02/3025b2b7fe884637af3f03f392c5cb38.png)*

  
How many trainable weights and biases does this network contain in total?

- **A.** 168 weights and 25 biases
- **B.** 193 weights and 24 biases
- **C.** 168 weights and 24 biases
- **D.** 193 weights and 25 biases

<details><summary>Answer</summary>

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

---

### Question 3/30

*XP: 2*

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

<details><summary>Answer</summary>

**Correct answer:** D

**Explanation:** perceptron only creates a straight decision boundary

</details>

---

### Question 4/30

*XP: 2*

For the neural network shown, the hidden neurons and the output neuron uses **ReLU activation.**  

![image](images/6d66b826fb744f49b9325c67058b4fc2.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/ckeditor_uploads/2026/09/10/6d66b826fb744f49b9325c67058b4fc2.png)*

For the input:

**x = 0.8**

what is the final output **y** of the network?

- **A.** 0
- **B.** −0.76
- **C.** 0.76
- **D.** 0.14

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** a1 = ReLU(0.3 - 0.8) => ReLU(-0.5) => 0,

a2 = ReLU(-1 + 2(0.8)) => ReLU(0.6) => 0.6,

a3 = ReLU(-0.5 + 0.65(0.8)) => ReLU(0.02) => 0.02,

y = -0.3 + 2(0) - 1(0.6) + 7(0.02) => -0.76

Since the output layer also uses ReLU:  ŷ = ReLU(−0.76) = 0

</details>

---

### Question 5/30

*XP: 2*

Which of the following best describes how the **Adam optimizer** updates the parameters of a neural network?

- **A.** It uses only the current gradient to update the parameters.
- **B.** It maintains an exponentially decaying average of past gradients and squared gradients to adapt the learning rate for each parameter.
- **C.** It uses only the second moment (squared gradients) and ignores the direction of the gradient.
- **D.** It randomly changes the learning rate after every iteration.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Adam (Adaptive Moment Estimation) combines ideas from Momentum and RMSProp:

It maintains the first moment (m_t), an exponential moving average of gradients:

m_t = beta_1 * m_(t-1} + ( 1 - beta_1 ) * g_t 

It maintains the second moment \(v_t\), an exponential moving average of squared gradients:

v_t = beta_2 * v_{t-1} + ( 1 - beta_2 ) * g_t^2 

These are used to adapt the update size for each parameter.

Therefore, B is correct because Adam uses both the gradient history (momentum) and squared-gradient history (adaptive learning rate).

</details>

---

### Question 6/30

*XP: 2*

In Nesterov Accelerated Gradient (NAG), how does evaluating the gradient at a 'look-ahead' position improve optimization over standard Momentum?

- **A.** It completely eliminates the need to compute any gradient operations during training
- **B.** It provides a predictive corrective force before making the full update step, reducing overshoot near sharp turns or valleys
- **C.** It guarantees that the learning rate increases exponentially on flat surface regions
- **D.** It forces mini-batch gradients to remain strictly orthogonal across all consecutive steps

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** By computing the gradient at the predicted future position, NAG acts as a dampening factor that reduces overshoot when approaching steep inclines or minima.

</details>

---

### Question 7/30

*XP: 1*

What is the primary formula used in standard Gradient Descent to update a parameter vector w with learning rate η and loss function L(w)?

- **A.** w := w + η ∇L(w)
- **B.** w := w - η ∇L(w)
- **C.** w := w - η / ∇L(w)
- **D.** w := η (w - ∇L(w))

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** In gradient descent, parameters are updated by moving in the opposite direction of the gradient: w := w - η ∇L(w).

</details>

---

### Question 8/30

*XP: 1*

In Full Batch Gradient Descent, how many data points are used per update step and how many update steps occur per epoch?

- **A.** 1 data point per update step; N update steps per epoch
- **B.** A subset batch B data points per update step; N/B update steps per epoch
- **C.** All N data points in the dataset per update step; 1 update step per epoch
- **D.** All N data points in the dataset per update step; N update steps per epoch

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** Full batch gradient descent processes the entire dataset (N data points) to compute a single gradient calculation per update step, resulting in exactly 1 update step per epoch.

</details>

---

### Question 9/30

*XP: 1*

What is the main purpose of the forward pass?

- **A.** To compute the prediction from the input using the current parameters
- **B.** To update the parameters before a prediction is produced
- **C.** To propagate gradients from the loss toward the input
- **D.** To remove the hidden neuron after each training example

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** The forward pass uses the current weights, biases, and activations to transform the input into a prediction.

</details>

---

### Question 10/30

*XP: 1*

Why do vanishing gradients commonly occur in networks that use sigmoid activations?

- **A.** The derivative of the sigmoid function becomes very small when the input z is strongly positive or strongly negative. During backpropagation, these small derivatives are multiplied across several layers, causing the gradient to shrink and making earlier layers learn very slowly.
- **B.** The sigmoid function forces the loss value to become exactly zero after the forward pass whenever the output is close to 0 or 1. Since the loss is zero, backpropagation cannot produce any gradient for updating the network weights.
- **C.** The sigmoid activation automatically reduces the learning rate whenever its output approaches the saturated regions. This eventually makes the effective learning rate equal to zero, so all gradients disappear before they can reach the earlier layers.
- **D.** The sigmoid function removes or resets some of the network weights when its output becomes very small. As more weights are removed during training, fewer gradient paths remain available, which eventually causes the gradients to vanish

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** For extreme positive or negative z, sigmoid becomes saturated and its derivative approaches zero. Multiplying these small derivatives during backpropagation causes the gradient reaching earlier layers to vanish.

</details>

---

### Question 11/30

*XP: 2*

A 1-1-1 network uses h = ReLU(w1x + b1) and y_hat = w2h + b2. If x = 2, w1 = 1.5, b1 = -1, w2 = 2, and b2 = 0.5, what is y_hat?

- **A.** 2.5
- **B.** 4
- **C.** 4.5
- **D.** 5.5

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** The hidden value is h = ReLU(1.5 × 2 - 1) = ReLU(2) = 2. Therefore, y_hat = 2 × 2 + 0.5 = 4.5.

</details>

---

### Question 12/30

*XP: 1*

What is the main purpose of backward propagation?

- **A.** To calculate gradients of the loss with respect to model parameters so the parameters can be updated
- **B.** To generate predictions without using the model parameters
- **C.** To randomly initialize every weight after each training example
- **D.** To reduce the number of examples in the training dataset

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Backward propagation computes how much each parameter contributed to the loss by propagating gradients from the output toward earlier layers. An optimizer then uses these gradients to update the parameters.

</details>

---

### Question 13/30

*XP: 3*

####

![image](images/ea38d3ef6e644d1d96eb6355102bc5f6.png)

*(original: https://d3dyfaf3iutrxo.cloudfront.net/ckeditor_uploads/2026/09/01/ea38d3ef6e644d1d96eb6355102bc5f6.png)*

Question

A 1-1-1 neural network uses:

h = sigmoid(w1x + b1)

ŷ = sigmoid(w2h + b2)

and the loss function:

L = ½(ŷ − y)^2

Given:

- x = 2
- y = 0
- w1 = 0.5
- b1 = −1
- w2 = 2
- b2 = 0
- Learning rate: η = 0.1

What are the values of all four parameters w1, b1, w2, and b2 after one **simultaneous gradient-descent update**?

- **A.** w1 = 0.49, b1 = -1.01, w2 = 1.99, b2 = -0.01
- **B.** w1 = 0.40, b1 = -1.05, w2 = 1.95, b2 = -0.10
- **C.** w1 = 0.51, b1 = -0.99, w2 = 2.01, b2 = 0.01
- **D.** w1 = 0.49, b1 = -0.99, w2 = 1.99, b2 = 0.01

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** The hidden activation is h = sigmoid(0) = 0.50. The output pre-activation is 1, so y_hat = sigmoid(1) = 0.7311. With squared-error loss, the output delta is (y_hat - y)y_hat(1 - y_hat) = 0.1437. This gives dw2 = 0.0719, db2 = 0.1437, dw1 = 0.1437, and db1 = 0.0719. After the simultaneous update and rounding to two decimals: w1 = 0.49, b1 = -1.01, w2 = 1.99, and b2 = -0.01.

</details>

---

### Question 14/30

*XP: 1*

For a dataset of size N and a mini-batch size B, how many data points are processed per update step and how many weight update steps are executed per epoch in Mini-batch Gradient Descent?

- **A.** N data points per update step; 1 update step per epoch
- **B.** B data points per update step; N/B update steps per epoch
- **C.** 1 data point per update step; N update steps per epoch
- **D.** B data points per update step; 1 update step per epoch

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Mini-batch gradient descent evaluates a mini-batch of size B per step, leading to N/B update steps to process the whole epoch.

</details>

---

### Question 15/30

*XP: 1*

In Stochastic Gradient Descent (SGD), how many data points are evaluated per gradient update step, and how many parameter update steps occur in one full epoch over N dataset samples?

- **A.** N data points per step; 1 update step per epoch
- **B.** B data points per step; N/B update steps per epoch
- **C.** 1 data point per step; N update steps per epoch
- **D.** 1 data point per step; 1 update step per epoch

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** Pure SGD selects 1 sample per parameter update step, completing N updates across a dataset of N samples per epoch.

</details>

---

### Question 16/30

*XP: 1*

Why is Learning Rate Scheduling widely employed during neural network training?

- **A.** Learning rate scheduling removes the need to compute gradients after the initial training iterations. Once the model identifies a useful direction in the loss landscape, the scheduler continues updating the weights without repeatedly calculating gradient vectors.
- **B.** Learning rate scheduling allows the optimizer to use relatively larger learning rates during the early stages of training for faster progress, and smaller learning rates later so that weight updates become more precise as the model approaches a minimum.
- **C.** Learning rate scheduling automatically increases the mini-batch size as training progresses. By processing progressively larger batches, the optimizer obtains more stable gradient estimates and therefore reduces the learning rate at each successive training stage
- **D.** Learning rate scheduling gradually changes the mathematical shape of the loss surface from non-convex to convex. As the learning rate decreases, local minima and saddle points disappear, allowing the optimizer to move toward a unique global minimum.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** A higher initial learning rate accelerates exploration/progress, whereas reducing the rate later prevents oscillations around local minima.

</details>

---

### Question 17/30

*XP: 1*

A model is being trained to predict stock returns. The researchers want a loss function that is **smooth and easy to optimize using gradient descent**. However, this loss function is also **very sensitive to outliers**, because a single large error can strongly increase the total loss.

Which loss function is being described?

- **A.** Mean Absolute Error
- **B.** Cross-entropy loss
- **C.** Mean Squared Error
- **D.** Hinge loss

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** MSE's squared term makes it smooth and differentiable everywhere (convenient for optimization), but that same squaring means the penalty grows quadratically with error size — so one large outlier can dominate the total loss and skew the fit far more than several small errors would. This smooth-but-outlier-sensitive trade-off is MSE's defining characteristic.

</details>

---

### Question 18/30

*XP: 1*

A model is being trained on data that contains some **outliers**. The researchers want a loss function that is **less sensitive to large errors** because it uses the **absolute difference** between predicted and actual values.

- **A.** Mean Squared Error
- **B.** Mean Absolute Error
- **C.** Cross-entropy loss
- **D.** Hinge loss

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** MAE takes the absolute difference

</details>

---

### Question 19/30

*XP: 2*

Which of the following is the correct formula for Binary Cross-Entropy loss for a single sample, given true label y ∈ {0, 1} and predicted probability p?  
A. L = −[ y·log(p) + (1−y)·log(1−p) ]  
B. L = −[ y·log(p) − (1−y)·log(1−p) ]  
C. L = (y − p)²  
D. L = −[ p·log(y) + (1−p)·log(1−y) ]

- **A.** A is correct.
- **B.** B is correct.
- **C.** C is correct.
- **D.** D is correct.

<details><summary>Answer</summary>

**Correct answer:** A

</details>

---

### Question 20/30

*XP: 1*

When using a momentum-based optimizer, starting parameter optimization from a point farther from a minimum can sometimes help the optimizer cross shallow local minima or small loss barriers because

- **A.** Starting farther away automatically reduces the learning rate, helping the optimizer avoid getting trapped.
- **B.** Momentum can build up over several steps and carry the optimizer across shallow minima or small barriers.
- **C.** Starting farther away makes the loss surface more linear and removes nearby local minima.
- **D.** Starting farther away causes gradients to become very small, allowing smoother movement across the loss surface.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Starting further up a slope allows momentum to build up significant velocity, giving the optimizer enough kinetic energy to traverse local hills or escape sub-optimal local minima.

</details>

---

### Question 21/30

*XP: 3*

For MSE loss, how does the magnitude of the gradient with respect to a prediction ŷ relate to the size of the error (y − ŷ)?

- **A.** The gradient magnitude is constant regardless of error size, similar to MAE
- **B.** The gradient magnitude is proportional to the error itself — larger errors produce proportionally larger gradients
- **C.** The gradient magnitude is inversely proportional to the error
- **D.** The gradient magnitude is proportional to the square root of the error

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** d/dŷ (y − ŷ)² = −2(y − ŷ), so the gradient scales linearly with error size. This is the key practical contrast with MAE, whose gradient magnitude is constant (±1) no matter how large the error is — MSE naturally takes bigger corrective steps on bigger errors.

</details>

---

### Question 22/30

*XP: 1*

A regression model is trained on a dataset that contains a few very large errors. The researchers want a loss function that is **less affected by these outliers** because it does not square the errors.

- **A.** Mean Squared Error (MSE)
- **B.** Mean Absolute Error (MAE)
- **C.** Cross-Entropy Loss
- **D.** Binary Cross-Entropy Loss

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Since MAE uses |error| rather than error².

</details>

---

### Question 23/30

*XP: 2*

Why does the AdaGrad optimization algorithm explicitly store and maintain a cumulative sum of squared past gradients for each parameter?

- **A.** To gradually increase the learning rate for parameters that receive frequent gradient updates.
- **B.** To reduce step sizes for frequently updated parameters while keeping larger steps for sparse parameters.
- **C.** To prevent the effective learning rate from becoming smaller during long training runs.
- **D.** To avoid performing separate element-wise updates for different parameters during optimization.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** AdaGrad scales step sizes inversely proportional to the square root of the sum of all historical squared gradients, automatically adapting rates per parameter.

</details>

---

### Question 24/30

*XP: 2*

How does RMSProp's use of an exponentially weighted moving average (EWMA) alter AdaGrad's accumulation of squared gradients, and what theoretical limitation of AdaGrad does it address?

- **A.** It gives more weight to recent gradients, causing step sizes to increase and helping the optimizer move faster.
- **B.** It gives more weight to recent squared gradients, preventing the accumulated denominator from growing indefinitely and shrinking learning rates excessively.
- **C.** It gives more weight to recent gradients, replacing adaptive scaling with momentum-based updates across all parameters.
- **D.** It gives more weight to recent gradients, making all parameter-specific learning rates gradually become equal during training.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** AdaGrad's sum of squared gradients grows infinitely, driving effective learning rates to zero. RMSProp uses EWMA to discount old gradients, maintaining steady learning rates throughout deep network training.

</details>

---

### Question 25/30

*XP: 1*

Match each activation function to its correct output range. For each of the following functions, identify the range of values its output can take: `Linear`, `Sigmoid`, `Tanh`, and `ReLU`. Which option lists all four ranges correctly?

- **A.** Linear `(-∞, ∞)`, Sigmoid `(0, 1)`, Tanh `(-1, 1)`, ReLU `[0, ∞)`
- **B.** Linear `[0, ∞)`, Sigmoid `(-1, 1)`, Tanh `(0, 1)`, ReLU `(-∞, ∞)`
- **C.** Linear `(-∞, ∞)`, Sigmoid `(-1, 1)`, Tanh `(0, 1)`, ReLU `[0, ∞)`
- **D.** Linear `(0, 1)`, Sigmoid `(0, 1)`, Tanh `(-1, 1)`, ReLU `(0, ∞)`

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** `Linear` is unbounded, so its output spans `(-∞, ∞)`. `Sigmoid` squashes any input to `(0, 1)`, while `Tanh` maps to the zero-centered range `(-1, 1)` — these two are *swapped* in option C. `ReLU` outputs `max(0, x)`, giving `[0, ∞)` with *0 included*, not the open interval `(0, ∞)` shown in option D.

</details>

---

### Question 26/30

*XP: 1*

You're comparing `tanh` and `sigmoid` on zero-mean, standardized inputs. Both are monotonic S-curves. What's the *practical* reason `tanh` often trains faster in hidden layers?

- **A.** tanh has a larger maximum gradient than sigmoid and also produces zero-centered activations. Its derivative can reach 1.0, whereas the maximum sigmoid derivative is 0.25, so gradient signals can be stronger and weight updates are often better balanced around zero.
- **B.** tanh produces only non-negative activations, similar to ReLU, which prevents negative intermediate values from propagating through the network. This allows the optimizer to update weights more consistently and therefore usually speeds up convergence.
- **C.** tanh completely avoids the vanishing-gradient problem because its derivative remains close to 1 for all possible input values. As a result, gradients can propagate through many hidden layers without becoming significantly smaller during backpropagation.
- **D.** tanh directly converts hidden-layer activations into probability-like values between 0 and 1. Because these values can be interpreted as confidence scores, the loss function receives better-scaled inputs and therefore converges more rapidly during training.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** **Correct answer: A**

Sigmoid outputs are always positive, so gradients during backprop all share the same sign — causing zig-zag updates. `tanh` is zero-centered, avoiding this, and has a steeper max gradient (1.0 vs 0.25), speeding up early training. It still saturates at the extremes though, so it doesn't eliminate vanishing gradients entirely — just delays it (which is why C is wrong).

</details>

---

### Question 27/30

*XP: 2*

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

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** The incorrect statements are (3) and (6). (3) is wrong because `ReLU` is *not* zero-centered — its range is `[0, ∞)`, so its outputs are always non-negative; zero-centering is a property of `tanh`. (6) is wrong because `sigmoid`'s range is `(0, 1)`, so its output is always strictly positive and never negative. All other statements are correct: stacked linear layers collapse into one linear map (1); `sigmoid` and `tanh` saturate at large `|z|` and can cause vanishing gradients (2); a "dying ReLU" that always outputs 0 has zero gradient and stops learning (4); and `softmax` outputs are positive and sum to 1 (5).

</details>

---

### Question 28/30

*XP: 2*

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

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** Statement (2) contradicts itself. It correctly starts by saying the `sigmoid` curve "never actually touches" `1` as `x → ∞` — that part is true, sigmoid's output range is the open interval `(0, 1)`, excluding both endpoints. But then it claims a sigmoid unit *can* output an exact `1.0` for large enough inputs — which directly contradicts what was just said. No finite input ever makes `sigmoid(x)` equal exactly `1`; it only gets arbitrarily close.

The rest are all correct, even though some sound like they should be traps:

- **(1)** True. `tanh` really is a rescaled, zero-centered version of `sigmoid` (`tanh(x) = 2·sigmoid(2x) - 1`), and that zero-centering helps gradients flow more symmetrically during training, which is why it's often favored in hidden layers.
- **(3)** True. Two-class `softmax` reduces algebraically to the same function as a single `sigmoid` unit — the extra output unit is redundant, since the two class probabilities must sum to `1` either way.
- **(4)** True. For `x ≥ 0`, `ReLU(x) = x`, so its gradient is a constant `1` with no saturation — unlike `sigmoid`/`tanh`, whose gradients shrink toward `0` for large `|x|`. This is one of the real reasons `ReLU` helps against vanishing gradients on the positive side.
- **(5)** True. `Leaky ReLU` replaces the flat `0` region of `ReLU` for `x < 0` with a small nonzero slope (e.g. `0.01x`), so gradient can still flow even when the input is negative.
- **(6)** True. A composition of linear functions is itself linear, so stacking any number of purely linear layers collapses mathematically into a single linear transformation — depth adds no extra representational power without a nonlinear activation somewhere in between.

</details>

---

### Question 29/30

*XP: 3*

A neural network with `ReLU` hidden layers is trained with a fairly high learning rate. Partway through training, a large fraction of neurons output 0 for every input in the batch and stop updating entirely. Which change to the *hidden-layer* activation most directly mitigates this failure while keeping most of `ReLU`'s benefits?

- **A.** Replace `ReLU` with `sigmoid` in every hidden layer
- **B.** Replace `ReLU` with `Leaky ReLU`
- **C.** Replace `ReLU` with `softmax` in every hidden layer
- **D.** Replace `ReLU` with a linear activation (no non-linearity)

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** This is the "dying ReLU" problem: `ReLU` outputs 0 and has zero gradient for all negative inputs, so a neuron pushed into the negative region for every sample gets no gradient and never recovers. `Leaky ReLU` (and variants like PReLU/ELU) give a small non-zero slope for negative inputs, so those units keep receiving gradient and can recover — while retaining `ReLU`'s non-saturating behavior for positive inputs. Reverting to `sigmoid` (A) reintroduces saturation and vanishing gradients; `softmax` (C) is an output-layer function that normalizes across units and is not used as a hidden-layer activation; and a linear activation (D) removes all non-linearity, collapsing the network's expressive power.

</details>

---

### Question 30/30

*XP: 1*

Which of the following best describes what happens to the **input data during forward propagation** in a neural network?

- **A.** It is converted directly into gradients
- **B.** It flows layer by layer to compute the final prediction
- **C.** It is used only to update the bias values
- **D.** It flows backward from the output layer to the input layer

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** In forward propagation, input data moves from the input layer → hidden layers → output layer. Each layer performs a weighted sum, applies an activation function, and passes its output to the next layer until the final prediction is obtained.

</details>

---

## Topics covered

**Syllabus units:** 1.1–1.3 Foundations and Activation Functions; 2.1–2.7 Losses, Backpropagation and Optimisers

- PyTorch tensor sum along a dimension, Q1
- Counting weights and biases from a network diagram, Q2
- Single perceptron can't learn XOR, Q3
- Hand forward pass with ReLU units, Q4, Q11
- Purpose of the forward pass and of forward propagation, Q9, Q30
- Purpose of backpropagation, Q12
- Hand backprop through a 1-1-1 sigmoid network with ½(ŷ − y)² loss, Q13
- Sigmoid saturation causes vanishing gradients, Q10
- Gradient descent update rule, Q7
- Data points and updates per epoch for batch, mini-batch and SGD, Q8, Q14, Q15
- Momentum and Nesterov look-ahead, Q6, Q20
- Why learning-rate scheduling is used, Q16
- Adam's update, Q5
- AdaGrad's accumulator and RMSProp's EWMA fix, Q23, Q24
- MSE vs MAE and outliers, Q17, Q18, Q22
- Binary cross-entropy formula, Q19
- MSE gradient grows with the error, Q21
- Output ranges of linear, sigmoid, tanh and ReLU, Q25
- Tanh vs sigmoid in hidden layers; saturation statements, Q26, Q27, Q28
- Dead ReLU fix (Leaky ReLU), Q29
