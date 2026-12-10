# Unit 2: Losses, backpropagation and optimisers: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [2.1 Loss functions & MLE](#21-loss-functions--mle): 15 MCQ, 4 coding
- [2.2 Computational graphs & backprop](#22-computational-graphs--backprop): 13 MCQ, 3 coding
- [2.3 Vanishing / exploding gradients](#23-vanishing--exploding-gradients): 7 MCQ, 0 coding
- [2.4 GD variants (batch, SGD, mini-batch)](#24-gd-variants-batch-sgd-mini-batch): 12 MCQ, 3 coding
- [2.5 Momentum, NAG, EWMA, LR scheduling](#25-momentum-nag-ewma-lr-scheduling): 12 MCQ, 2 coding
- [2.6 AdaGrad, RMSProp, Adam, AdamW](#26-adagrad-rmsprop-adam-adamw): 13 MCQ, 2 coding
- [2.7 PyTorch training workflow](#27-pytorch-training-workflow): 19 MCQ, 8 coding

---

## 2.1 Loss functions & MLE

### 2.1 · Objective questions

#### 2.1-Q1

*Source: [Contest 1 Q17](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

A model is being trained to predict stock returns. The researchers want a loss function that is **smooth and easy to optimize using gradient descent**. However, this loss function is also **very sensitive to outliers**, because a single large error can strongly increase the total loss.

Which loss function is being described?

- **A.** Mean Absolute Error
- **B.** Cross-entropy loss
- **C.** Mean Squared Error
- **D.** Hinge loss

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** MSE's squared term makes it smooth and differentiable everywhere (convenient for optimization), but that same squaring means the penalty grows quadratically with error size — so one large outlier can dominate the total loss and skew the fit far more than several small errors would. This smooth-but-outlier-sensitive trade-off is MSE's defining characteristic.

</details>

#### 2.1-Q2

*Source: [Contest 1 Q18](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

A model is being trained on data that contains some **outliers**. The researchers want a loss function that is **less sensitive to large errors** because it uses the **absolute difference** between predicted and actual values.

- **A.** Mean Squared Error
- **B.** Mean Absolute Error
- **C.** Cross-entropy loss
- **D.** Hinge loss

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** MAE takes the absolute difference

</details>

#### 2.1-Q3

*Source: [Contest 1 Q19](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

Which of the following is the correct formula for Binary Cross-Entropy loss for a single sample, given true label y ∈ {0, 1} and predicted probability p?  
A. L = −[ y·log(p) + (1−y)·log(1−p) ]  
B. L = −[ y·log(p) − (1−y)·log(1−p) ]  
C. L = (y − p)²  
D. L = −[ p·log(y) + (1−p)·log(1−y) ]

- **A.** A is correct.
- **B.** B is correct.
- **C.** C is correct.
- **D.** D is correct.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

</details>

#### 2.1-Q4

*Source: [Contest 1 Q21](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 3 XP*

For MSE loss, how does the magnitude of the gradient with respect to a prediction ŷ relate to the size of the error (y − ŷ)?

- **A.** The gradient magnitude is constant regardless of error size, similar to MAE
- **B.** The gradient magnitude is proportional to the error itself — larger errors produce proportionally larger gradients
- **C.** The gradient magnitude is inversely proportional to the error
- **D.** The gradient magnitude is proportional to the square root of the error

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** d/dŷ (y − ŷ)² = −2(y − ŷ), so the gradient scales linearly with error size. This is the key practical contrast with MAE, whose gradient magnitude is constant (±1) no matter how large the error is — MSE naturally takes bigger corrective steps on bigger errors.

</details>

#### 2.1-Q5

*Source: [Contest 1 Q22](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

A regression model is trained on a dataset that contains a few very large errors. The researchers want a loss function that is **less affected by these outliers** because it does not square the errors.

- **A.** Mean Squared Error (MSE)
- **B.** Mean Absolute Error (MAE)
- **C.** Cross-Entropy Loss
- **D.** Binary Cross-Entropy Loss

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Since MAE uses |error| rather than error².

</details>

#### 2.1-Q6

*Source: [Quiz 04 Q1](../../DL/quizzes/Quiz_04_Mean_Squared_Error_MSE.md)*

"A regression model predicting a loan default risk score is trained with  
L = (1/n) Σᵢ₌₁ⁿ (yᵢ - ŷᵢ)²  
What is this loss function called, and why is the term (yᵢ - ŷᵢ) squared?"

- **A.** MAE, L = (1/n) Σᵢ |yᵢ - ŷᵢ| — squaring keeps errors interpretable in the original units
- **B.** MSE — squaring makes every error non-negative and penalizes large errors more heavily than small ones
- **C.** Cross-Entropy, L = -Σᵢ yᵢ log(ŷᵢ) — squaring converts errors into probabilities
- **D.** Hinge Loss, L = max(0, 1 - yf(x)) — squaring creates a safety margin around each prediction

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** It is MSE; squaring removes the sign and punishes large errors much more than small ones.

</details>

#### 2.1-Q7

*Source: [Quiz 04 Q3](../../DL/quizzes/Quiz_04_Mean_Squared_Error_MSE.md)*

Given L_MSE = (1/n) Σᵢ (yᵢ - ŷᵢ)² and L_MAE = (1/n) Σᵢ |yᵢ - ŷᵢ|, a bank switches from L_MSE to L_MAE after a few extremely large fraudulent transactions were distorting training. Which statement explains why?

- **A.** ∂L_MAE/∂ŷᵢ = 0 whenever yᵢ is an outlier
- **B.** L_MAE grows as O(|error|) rather than O(error²), so a single large outlier contributes proportionally less to the total loss than it would under L_MSE
- **C.** L_MAE requires ŷᵢ ∈ [0, 1] for every prediction
- **D.** L_MAE = (L_MSE)² for every regression task

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** MAE grows linearly with the error, MSE quadratically, so one outlier dominates MSE but not MAE.

</details>

#### 2.1-Q8

*Source: [Quiz 04 Q4](../../DL/quizzes/Quiz_04_Mean_Squared_Error_MSE.md)*

Binary cross-entropy is  
L = -(1/n) Σᵢ₌₁ⁿ [yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ)]  
Minimizing L over θ is equivalent to maximizing which likelihood expression?

- **A.** Πᵢ (yᵢ - ŷᵢ)²
- **B.** Πᵢ max(0, 1 - yᵢf(xᵢ))
- **C.** Πᵢ ŷᵢ^yᵢ · (1 - ŷᵢ)^(1 - yᵢ)   — the Bernoulli likelihood
- **D.** Πᵢ N(yᵢ ; ŷᵢ, σ²)   — the Gaussian likelihood

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** BCE is the negative log of the Bernoulli likelihood Π ŷ^y (1 − ŷ)^(1 − y).

</details>

#### 2.1-Q9

*Source: [Quiz 04 Q5](../../DL/quizzes/Quiz_04_Mean_Squared_Error_MSE.md)*

Hinge loss is defined as  
L(y, f(x)) = max(0, 1 - y·f(x)),  y ∈ {-1, +1}  
For a correctly classified point with y·f(x) = 2.5, what is L?

- **A.** L = 2.5
- **B.** L = 0
- **C.** L = 1
- **D.** L = -1.5

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** max(0, 1 − 2.5) = max(0, −1.5) = 0: the point is beyond the margin.

</details>

#### 2.1-Q10

*Source: [Lab Quiz 05 Q1](../../DL/quizzes/Lab_Quiz_05_Universal_Approximation_Theorem.md)*

Loss functions are often derived via maximum likelihood estimation (MLE), but in practice we minimize the negative log-likelihood (NLL) instead of directly maximizing the likelihood. Why?

- **A.** Because negative numbers are required by gradient descent optimizers
- **B.** Because multiplying many small probabilities together underflows toward zero, while summing their logs stays numerically usable and shares the same minimum
- **C.** Because autograd frameworks only support functions that decrease during training
- **D.** Because the negative log-likelihood is always convex, unlike the raw likelihood

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A product of many small probabilities underflows; the log turns it into a sum with the same optimum.

</details>

#### 2.1-Q11

*Source: [Lab Quiz 05 Q2](../../DL/quizzes/Lab_Quiz_05_Universal_Approximation_Theorem.md)*

For a binary classifier, consider the loss for a single example when the true label is y = 1 but the model predicts p = 0.001 (very confident in the wrong direction). What happens to the loss?

- **A.** The loss is small because the prediction is close to a valid probability
- **B.** The loss approaches infinity, since -log(p) blows up as p approaches 0, driving a large gradient signal
- **C.** The loss is undefined and training crashes
- **D.** The loss stays constant regardless of how wrong the prediction is

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** −log(0.001) ≈ 6.9 and it grows without bound as p → 0, so confident wrong answers get a very large loss and gradient.

</details>

#### 2.1-Q12

*Source: [Lab Quiz 05 Q3](../../DL/quizzes/Lab_Quiz_05_Universal_Approximation_Theorem.md)*

Assume a regression network's output (mu) is treated as the mean of a Gaussian distribution over the true target y, with fixed variance sigma^2. If you take the negative log-likelihood of y under this Gaussian and drop the constants that don't depend on mu, what do you get?

- **A.** Cross-entropy loss
- **B.** The squared error (up to a constant scaling factor), i.e. least-squares loss
- **C.** The absolute error
- **D.** The KL divergence between two Gaussians

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** −log N(y; μ, σ²) = (y − μ)²/(2σ²) + const, i.e. squared error.

</details>

#### 2.1-Q13

*Source: [Lab Quiz 05 Q4](../../DL/quizzes/Lab_Quiz_05_Universal_Approximation_Theorem.md)*

For binary classification, it's common to use a fused sigmoid + binary cross-entropy operation (e.g. BCEWithLogitsLoss) rather than manually applying a sigmoid and then a separate BCE loss. What's the main reason to prefer the fused version?

- **A.** It trains faster because it skips the sigmoid entirely
- **B.** It combines sigmoid and the Bernoulli negative log-likelihood into one numerically stable step, avoiding log(0)-style blow-ups when logits are large in magnitude
- **C.** It only works with two input features
- **D.** It automatically balances class weights for imbalanced datasets

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** BCEWithLogitsLoss uses the log-sum-exp trick, so it never evaluates log(0) for large-magnitude logits.

</details>

#### 2.1-Q14

*Source: [Lab Quiz 05 Q5](../../DL/quizzes/Lab_Quiz_05_Universal_Approximation_Theorem.md)*

A cross-entropy loss function for multiclass classification is typically designed to take raw logits as input, not probabilities, since it applies log_softmax internally. What goes wrong if you feed it already-softmaxed probabilities instead?

- **A.** It throws a shape error immediately
- **B.** Nothing, softmax is idempotent, so applying it twice has no effect
- **C.** Softmax effectively gets applied twice, distorting the probability distribution and producing incorrect loss values and gradients
- **D.** The loss becomes exactly zero regardless of predictions

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** CrossEntropyLoss applies log_softmax itself, so probabilities get squashed a second time and the loss and gradients are wrong.

</details>

#### 2.1-Q15

*Source: [Lab Quiz 05 Q6](../../DL/quizzes/Lab_Quiz_05_Universal_Approximation_Theorem.md)*

Why does using mean squared error (MSE) on a classification problem tend to train worse than using cross-entropy?

- **A.** MSE implicitly assumes a Gaussian-distributed target, which is the wrong distributional assumption for categorical/binary labels; it doesn't penalize confident wrong predictions as sharply and yields weaker gradients when outputs saturate
- **B.** MSE is computationally more expensive to calculate than cross-entropy
- **C.** MSE cannot be combined with linear layers
- **D.** There is no real difference; both converge to the same solution equally fast

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** MSE assumes Gaussian targets; with a saturated sigmoid its gradient is tiny even when the prediction is confidently wrong.

</details>

### 2.1 · Coding questions

#### 2.1-C1: Learning to implement BCE Loss on batch of predictions

*Source: [DL 01 Q1](../../DL/assignments/DL_01_Mean_Squared_Error_MSE_Mean_Absolute_Error_MAE_Cro.md), [Lab 03 Q1](../../DL/assignments/Lab_03_Universal_Approximation_Theorem_Depth_trade_off_Wi.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Cross-entropy loss

**Original link:** https://my.newtonschool.co/playground/newton-box/i3nt3g4r499m/

Write a Python function binary_cross_entropy(y_true, y_pred) that computes the BCE loss for a batch of predictions. Assume y_true and y_pred are NumPy arrays.  
Handle numerical stability by clipping predictions to avoid log⁡(0)\log(0).  
Verify your function on:  
**y_true **= np.array([1, 0, 1])  
** y_pred **= np.array([0.9, 0.1, 0.8])

#### 2.1-C2: BCE VS MSE

*Source: [Lab 03 Q2](../../DL/assignments/Lab_03_Universal_Approximation_Theorem_Depth_trade_off_Wi.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Mean Squared Error (MSE)

**Original link:** https://my.newtonschool.co/playground/newton-box/mcubh504ygfo/

Train a **logistic regression **model (you may use PyTorch or TensorFlow) on a binary classification dataset (e.g., sklearn’s make_classification). Train the model twice: once with **Binary Cross Entropy loss**, once with **Mean Squared Error (SSR)**. Plot the loss curves and compare convergence speed.  
Explain why one loss is better suited for this task

#### 2.1-C3: Picking the Right Loss: Regression, Binary and Multi-class

*Source: [Lab 12 Q1](../../DL/assignments/Lab_12_Deep_Learning_coding_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/c4tgxll4xbjw/

A food-delivery app runs three models. A *regression* model predicts delivery time, a *binary* classifier predicts whether an order will be late, and a *multi-class* classifier predicts the cuisine (North Indian, South Indian, Chinese). Each task needs its own loss function, and each built-in PyTorch loss expects a particular kind of input. Compute every loss by hand and with the built-in class, and make them agree.

```
MSE = mean((y_true - y_pred)^2)          MAE = mean(|y_true - y_pred|)
BCE = -mean(t*log(p) + (1-t)*log(1-p))   CE  = -mean(log(softmax(logits)[true class]))
```

**Task:** Fill every `...` in the notebook steps:

- `mse_manual`, `mae_manual`: by hand with `torch.mean`, `** 2` and `torch.abs`.
- `mse_builtin`, `mae_builtin`: with `nn.MSELoss()` and `nn.L1Loss()`.
- `probs`: `torch.sigmoid` of `logits`.
- `bce`: `nn.BCELoss()` on the probabilities. `bce_logits`: `nn.BCEWithLogitsLoss()` on the correct input. Both must give the same value.
- `ce`: `nn.CrossEntropyLoss()` on `class_logits` and `class_labels`.
- `ce_manual`: by hand. Use `torch.softmax(..., dim=1)`, pick each row's true-class probability with `p[torch.arange(n), class_labels]`, then `-torch.log(...)` and `.mean()`.

**Example 1:**

```
Input:  y_true = [30.0, 25.0, 42.0, 18.0, 35.0], y_pred = [28.0, 27.5, 40.0, 22.0, 31.0]
Output: mse = 9.25, mae = 2.9
Explanation: the errors are 2, -2.5, 2, -4, 4 -> mean of squares 9.25, mean of absolute values 2.9.
```

**Example 2:**

```
Input:  logits = [1.2, -0.8, 2.5, -1.5], targets = [1.0, 0.0, 1.0, 1.0]
Output: bce = 0.6037, bce_logits = 0.6037 (rounded)
Explanation: passing probs to BCEWithLogitsLoss would apply sigmoid twice
             and give 0.5454, which is wrong.
```

**Example 3:**

```
Input:  class_logits = [[2.0, 0.5, -1.0], [0.2, 1.8, 0.1], [-0.5, 0.3, 1.1]], class_labels = [0, 2, 2]
Output: ce = ce_manual = 0.9227 (rounded)
```

**Constraints:**

- 1 to 10 samples per model; 3 classes for the multi-class model.
- `targets` are `0.0` / `1.0` floats; `class_labels` are integer class ids.

**Important:** Your code will be tested on model outputs different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 2.1-C4: One Network, Three Tasks: Pick the Loss and the Head

*Source: [Lab 13 Q3](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/u35kaaw4jy8h/

A food-delivery app asks three questions about the same orders: *how long will the delivery take?* (regression), *will it be late?* (binary) and *which cuisine is it?* (multi-class). The network body is the same each time. What changes is the **size of the last layer**, the **loss function** and the **format of the target**.

**Key idea:** the network always outputs **raw scores**, with no sigmoid or softmax at the end, and the loss is chosen to match.

- Regression: 1 output, `nn.MSELoss`, float target shaped like the output.
- Binary: 1 output (a logit), `nn.BCEWithLogitsLoss` (it applies the sigmoid itself), float 0/1 target shaped like the output.
- Multi-class: one output per class, `nn.CrossEntropyLoss` (it applies softmax itself), integer class ids of shape `[N]`.

**Given:** `X_t` (shape `[n, 5]`), `TASKS` = `{"regression": y_time, "binary": y_late, "multiclass": y_cuisine}`, `N_CLASSES`, `SEED`. `torch` and `nn` are already imported.

**Your task** (workbench cell). `task` is `"regression"`, `"binary"` or `"multiclass"`:

1. `head_size(task, n_classes)` → the number of outputs of the last layer.
2. `make_criterion(task)` → the loss object for the task.
3. `prepare_target(task, y)` → `y` in the dtype and shape that loss expects (values unchanged).
4. `build_net(task, num_features, n_classes)` → `nn.Sequential`: Linear(num_features → 16), ReLU, Linear(16 → head size), with nothing after the last Linear.
5. `train_task(task, X, y, n_classes, steps, lr)` → `(model, losses)`: `steps` full-batch updates with the given Adam optimizer; `losses` holds plain floats.

**Syntax toolbox** (not in order; some are decoys):

- `nn.MSELoss()`, `nn.L1Loss()`
- `nn.BCELoss()`, `nn.BCEWithLogitsLoss()`
- `nn.CrossEntropyLoss()`
- `nn.Sigmoid()`, `nn.Softmax(dim=1)`
- `nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))`
- Float column: `y.float().reshape(-1, 1)`
- Integer class ids: `y.long()`
- `optimizer.zero_grad()`, `loss = criterion(model(X), target)`, `loss.backward()`, `optimizer.step()`
- Tensor → Python number: `loss.item()`

**Example:**

```
Input:  head_size("multiclass", 4), prepare_target("binary", torch.tensor([1, 0, 1]))
Output: 4, tensor([[1.], [0.], [1.]])
Explanation: four cuisines need four scores; BCE-with-logits needs float targets shaped [N, 1].
```

**Important:** your code will be tested with hidden values for the number of rows, number of classes, learning rate and seed.

Edit only the workbench cell and don't rename the functions.


---

## 2.2 Computational graphs & backprop

### 2.2 · Objective questions

#### 2.2-Q1

*Source: [Contest 1 Q12](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

What is the main purpose of backward propagation?

- **A.** To calculate gradients of the loss with respect to model parameters so the parameters can be updated
- **B.** To generate predictions without using the model parameters
- **C.** To randomly initialize every weight after each training example
- **D.** To reduce the number of examples in the training dataset

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Backward propagation computes how much each parameter contributed to the loss by propagating gradients from the output toward earlier layers. An optimizer then uses these gradients to update the parameters.

</details>

#### 2.2-Q2

*Source: [Contest 1 Q13](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 3 XP*

####

![image](../../DL/contests/images/ea38d3ef6e644d1d96eb6355102bc5f6.png)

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

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** The hidden activation is h = sigmoid(0) = 0.50. The output pre-activation is 1, so y_hat = sigmoid(1) = 0.7311. With squared-error loss, the output delta is (y_hat - y)y_hat(1 - y_hat) = 0.1437. This gives dw2 = 0.0719, db2 = 0.1437, dw1 = 0.1437, and db1 = 0.0719. After the simultaneous update and rounding to two decimals: w1 = 0.49, b1 = -1.01, w2 = 1.99, and b2 = -0.01.

</details>

#### 2.2-Q3

*Source: [Mid Sem quiz Q1](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 2 XP*

Backpropagation computes the gradient of the loss with respect to a weight in an early layer primarily by repeatedly applying which calculus rule along the path from the output to that weight?

- **A.** The product rule applied only at the output layer
- **B.** The chain rule
- **C.** Bayes’ rule applied to hidden-layer activations
- **D.** The quotient rule applied to every weight

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Backpropagation applies the chain rule through the computational graph. Local derivatives are combined to obtain each parameter’s effect on the loss. The product and quotient rules alone do not describe this propagation, and Bayes’ rule concerns probabilities.

</details>

#### 2.2-Q4

*Source: [Quiz 04 Q2](../../DL/quizzes/Quiz_04_Mean_Squared_Error_MSE.md)*

What is a computational graph in the context of training neural networks?

- **A.** A visualization used only to display the final trained model's predictions
- **B.** A directed graph where nodes represent operations or variables and edges represent the flow of data, used to structure both the forward computation and the gradient computation
- **C.** A graph that plots training accuracy against the number of epochs
- **D.** A random graph structure used only to initialize network weights

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Nodes are variables/operations, edges carry data; the same graph is walked backwards for gradients.

</details>

#### 2.2-Q5

*Source: [Quiz 05 Q1](../../DL/quizzes/Quiz_05_Chain_rule.md)*

In backpropagation, loss L depends on weight w through a chain of intermediate variables: w → z → a → L. Which expression correctly applies the chain rule to compute ∂L/∂w?

- **A.** ∂L/∂w = ∂L/∂a + ∂a/∂z + ∂z/∂w
- **B.** ∂L/∂w = (∂L/∂a) · (∂a/∂z) · (∂z/∂w)
- **C.** ∂L/∂w = (∂L/∂a) / (∂a/∂z) / (∂z/∂w)
- **D.** ∂L/∂w = max(∂L/∂a, ∂a/∂z, ∂z/∂w)

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Chain rule: multiply the local derivatives along the path.

</details>

#### 2.2-Q6

*Source: [Quiz 05 Q2](../../DL/quizzes/Quiz_05_Chain_rule.md)*

Which statement correctly distinguishes the forward pass from the backward pass when training a neural network?

- **A.** The forward pass computes gradients of the loss w.r.t. the weights; the backward pass computes the model's predictions
- **B.** The forward pass and backward pass refer to exactly the same computation, just under different names
- **C.** The forward pass propagates inputs through the network layer by layer to compute the output and loss; the backward pass propagates gradients of the loss back through the network to update the weights
- **D.** The forward pass runs only once ever during training, while the backward pass runs at every training step using that same single forward pass

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Forward computes outputs and loss; backward sends gradients of the loss back to the weights.

</details>

#### 2.2-Q7

*Source: [Quiz 05 Q3](../../DL/quizzes/Quiz_05_Chain_rule.md)*

The backpropagation algorithm computes gradients for every weight in a deep network efficiently. What is the key strategy that makes it efficient?

- **A.** Recomputing the entire loss independently for every single weight by slightly perturbing it (numerical differentiation)
- **B.** Applying the chain rule from the output layer back to the input layer, reusing already-computed downstream gradients as they flow backward, so each layer's gradient is computed with a small constant amount of extra work instead of retracing the whole graph
- **C.** Randomly guessing gradient values and refining them through trial and error
- **D.** Computing the gradient only for the very first layer, then copying that same value to every other layer

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Backprop reuses the downstream gradient at each layer instead of recomputing the loss per weight.

</details>

#### 2.2-Q8

*Source: [Lab Quiz 06 Q1](../../DL/quizzes/Lab_Quiz_06_Backpropagation.md)*

In PyTorch, what is the main purpose of setting requires_grad=True for a tensor?

- **A.** It makes the tensor trainable by automatically changing its value.
- **B.** It tells PyTorch to track operations involving the tensor so gradients can be computed during backpropagation.
- **C.** It converts the tensor into a neural-network layer.
- **D.** It immediately calculates the gradient of the tensor.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** It tells autograd to record operations on the tensor so that .backward() can fill its .grad.

</details>

#### 2.2-Q9

*Source: [Lab Quiz 06 Q2](../../DL/quizzes/Lab_Quiz_06_Backpropagation.md)*

Given x = 2, y = x**2, and z = 3*y + 1, what value is obtained for z during the forward pass?

- **A.** 7
- **B.** 12
- **C.** 13
- **D.** 25

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** y = 2² = 4, z = 3·4 + 1 = 13.

</details>

#### 2.2-Q10

*Source: [Lab Quiz 06 Q3](../../DL/quizzes/Lab_Quiz_06_Backpropagation.md)*

If z depends on y and y depends on x, which mathematical rule is primarily used to compute dz/dx during backpropagation?

- **A.** Product Rule
- **B.** Chain Rule
- **C.** Quotient Rule
- **D.** Integration Rule

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** dz/dx = dz/dy · dy/dx.

</details>

#### 2.2-Q11

*Source: [Lab Quiz 06 Q4](../../DL/quizzes/Lab_Quiz_06_Backpropagation.md)*

Consider x = torch.tensor(2.0, requires_grad=True), y = x**2, followed by y.backward(). What value is stored in x.grad?

- **A.** 2.0
- **B.** 4.0
- **C.** 8.0
- **D.** None

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** dy/dx = 2x = 4.

</details>

#### 2.2-Q12

*Source: [Lab Quiz 06 Q5](../../DL/quizzes/Lab_Quiz_06_Backpropagation.md)*

For a computational graph x → h → y → Loss, in which direction are gradients calculated during backpropagation?

- **A.** x → h → y → Loss
- **B.** Randomly across the computational graph
- **C.** Loss → y → h → x
- **D.** Only for the final output layer

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Gradients flow from the loss back to the input.

</details>

#### 2.2-Q13

*Source: [Lab Quiz 08 Q9](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

Consider x = torch.tensor(2.0, requires_grad=True), y = x**3, followed by y.backward(). What value is stored in x.grad?

- **A.** 3.0
- **B.** 4.0
- **C.** 6.0
- **D.** 12.0

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** dy/dx = 3x² = 3·4 = 12.

</details>

### 2.2 · Coding questions

#### 2.2-C1: Backpropagation [Autograd Gradient Step Tracer]

*Source: [DL 02 Q1](../../DL/assignments/DL_02_Chain_rule_Forward_Pass_Backward_Pass_Backpropagat.md), [Lab 04 Q1](../../DL/assignments/Lab_04_Backpropagation_Computational_Graphs_Chain_rule_Fo.md), [Lab 09 Q3](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Backpropagation Algorithm

**Original link:** https://my.newtonschool.co/playground/newton-box/cvdjmp8cqr6w/

Ananya is debugging a training loop that seems to explode after a few iterations — she suspects gradients are silently piling up between steps. Before fixing the bug, she wants a small, isolated tool that repeatedly measures the gradient of a loss **at the same point**, so any accumulation bug becomes obvious: if nothing about the model changes, every measurement should come back identical.

Complete the function `logistic_grad_steps(x, y, w_init, b_init, steps)`. It must use **PyTorch's autograd** (`requires_grad=True`, `.backward()`, `.grad`) to repeatedly compute the gradient of the binary cross-entropy loss for a single logistic-regression neuron:

```
y_pred = sigmoid(w * x + b)
loss   = bce_loss(y_pred, y)
```

at the **same** `w` and `b`, `steps` times in a row — **without ever updating `w` or `b`**. Since neither parameter changes between repetitions, every one of the `steps` results must be numerically identical to the first — but only if you correctly reset the gradients between `.backward()` calls. If you forget, PyTorch accumulates gradients across calls, and each repetition's gradient will silently grow.

|  Rule |  Detail |
|---|---|
|  Real autograd only |  Create `w`/`b` as tracked tensors (`requires_grad=True`) and call `.backward()` — do not hand-derive the gradient formula, and do not import `math`. |  
|  Reuse the provided loss |  Call the `bce_loss(y_pred, y_true)` helper defined in the cell above — do not reimplement binary cross-entropy yourself. |  
|  No training |  Do not update `w` or `b` between repetitions — this function only *measures* the gradient repeatedly at a fixed point, it is not a training loop. |  
|  Return shape |  A list of exactly `steps` tuples `(loss, w_grad, b_grad)`, each a plain Python `float` (use `.item()`), not a tensor. |  
|  Reset gradients |  PyTorch accumulates `.grad` across `.backward()` calls by default — clear it before each repetition's backward pass runs again. |  

**Hints**

- `torch.tensor(w_init, dtype=torch.float64, requires_grad=True)` turns a plain float into a tracked tensor.
- `w.grad` is `None` until the first `.backward()` call — only try to clear it after it has actually been populated.
- Clear gradients *after* recording a repetition's values, so the next repetition's `.backward()` starts from a clean slate.
- Convert every tensor you store into the result list with `.item()` — the return value should contain plain floats, no tensors.

#### 2.2-C2: Implementing a neural network from scratch using Numpy.

*Source: [Lab 09 Q10](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Introduction to Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/dwjyqopx3lup/

Implement a simple neural network from scratch using **NumPy** to solve a **binary classification** problem. The goal is to create a neural network that can classify binary data, using a small dataset, and train the network using **backpropagation** and **gradient descent**. The network will have 2 input neurons, 1 hidden layer with 3 neurons, and 1 output neuron.

#### 2.2-C3: Autograd Detective: Gradients, Accumulation and no_grad

*Source: [Lab 12 Q6](../../DL/assignments/Lab_12_Deep_Learning_coding_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/5g1bdrtqjwwh/

PyTorch's **autograd** records every operation on a tensor created with `requires_grad=True`. Calling `.backward()` on a result fills `.grad` with the derivative. Two details often cause bugs in training loops. First, gradients *add up* across `backward()` calls until you clear them. Second, sometimes you need to switch tracking off with `torch.no_grad()` or `.detach()`.

**Task:** Fill every `...` in the notebook steps. Every gradient is a Python `float` read with `.item()`:

- `grad_y`: `dy/dx` of `y = x**2 + 3*x` at `X_VAL`, using `torch.tensor(..., requires_grad=True)`, `.backward()` and `x.grad`.
- `grad_z`: `dz/dx` of `z = torch.log(1 + x2**2)` at `X_VAL`, on a new tensor `x2`.
- `grad_after_two`: `x3.grad` after building `x3 ** 2` and calling `backward()` on it twice. `grad_after_zero`: `x3.grad` after `x3.grad.zero_()`.
- `loss`, `dw`, `db`: for one neuron `sigmoid(w * x_feat + b)` with `nn.BCELoss()`, where `w` and `b` start at `W_INIT` and `B_INIT`.
- `z_off`: `w * x_feat + b` computed inside `with torch.no_grad():`. `w_det`: `w.detach()`.

**Example 1:**

```
Input:  X_VAL = 3.0
Output: grad_y = 9.0, grad_z = 0.6, grad_after_two = 12.0, grad_after_zero = 0.0
Explanation: 2*3 + 3 = 9; 2*3 / (1 + 9) = 0.6; two backward calls add 6 + 6 = 12.
```

**Example 2:**

```
Input:  x_feat = 1.5, target = 1.0, W_INIT = 0.5, B_INIT = -1.0
Output: loss = 0.8259, dw = -0.8433, db = -0.5622 (rounded)
        flags = (True, False, False)
Explanation: y_pred = sigmoid(-0.25) = 0.4378; db = y_pred - target; dw = db * x_feat.
```

**Constraints:**

- -5.0 ≤ `X_VAL` ≤ 5.0; `target` is `0.0` or `1.0`.

**Important:** Your code will be tested with values different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.


---

## 2.3 Vanishing / exploding gradients

### 2.3 · Objective questions

#### 2.3-Q1

*Source: [Contest 1 Q10](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

Why do vanishing gradients commonly occur in networks that use sigmoid activations?

- **A.** The derivative of the sigmoid function becomes very small when the input z is strongly positive or strongly negative. During backpropagation, these small derivatives are multiplied across several layers, causing the gradient to shrink and making earlier layers learn very slowly.
- **B.** The sigmoid function forces the loss value to become exactly zero after the forward pass whenever the output is close to 0 or 1. Since the loss is zero, backpropagation cannot produce any gradient for updating the network weights.
- **C.** The sigmoid activation automatically reduces the learning rate whenever its output approaches the saturated regions. This eventually makes the effective learning rate equal to zero, so all gradients disappear before they can reach the earlier layers.
- **D.** The sigmoid function removes or resets some of the network weights when its output becomes very small. As more weights are removed during training, fewer gradient paths remain available, which eventually causes the gradients to vanish

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** For extreme positive or negative z, sigmoid becomes saturated and its derivative approaches zero. Multiplying these small derivatives during backpropagation causes the gradient reaching earlier layers to vanish.

</details>

#### 2.3-Q2

*Source: [Quiz 05 Q4](../../DL/quizzes/Quiz_05_Chain_rule.md)*

Vanishing and exploding gradients are two opposite failure modes that can occur when backpropagating through many layers. What generally causes each?

- **A.** Vanishing gradients are caused by too high a learning rate, and exploding gradients by too low a learning rate — both unrelated to network depth
- **B.** Both occur only when using the ReLU activation function, and never occur with sigmoid or tanh
- **C.** Repeatedly multiplying gradients by factors consistently less than 1 across many layers (e.g., small weights or saturated sigmoid/tanh derivatives) causes gradients to shrink toward zero (vanishing); repeatedly multiplying by factors consistently greater than 1 causes gradients to grow exponentially (exploding)
- **D.** Vanishing gradients occur only during the forward pass, while exploding gradients occur only at weight initialization, before any training begins

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** A long product of factors below 1 shrinks to zero; a long product of factors above 1 blows up.

</details>

#### 2.3-Q3

*Source: [Quiz 11 Q6](../../DL/quizzes/Quiz_11_Early_Stopping.md)*

Gradient clipping by norm rescales the entire gradient vector when its L2 norm exceeds a threshold, rather than clipping each element independently. Why is clipping by global norm generally preferred over clipping each gradient value independently?

- **A.** Clipping by norm is computationally cheaper because it requires no extra computation at all
- **B.** Clipping by norm preserves the relative direction of the gradient vector (it only rescales magnitude), whereas clipping individual elements independently can distort the direction of the update and harm optimization
- **C.** Clipping by norm and clipping by value always produce mathematically identical results
- **D.** Clipping by norm only works for convolutional layers

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Scaling the whole vector keeps its direction; clipping element by element changes the direction.

</details>

#### 2.3-Q4

*Source: [Lab Quiz 08 Q1](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

In a deep neural network, gradients of the early layers become extremely close to zero during backpropagation. What problem is occurring?

- **A.** Exploding gradient
- **B.** Overfitting
- **C.** Vanishing gradient
- **D.** Forward propagation failure

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Near-zero gradients in early layers is the vanishing gradient problem.

</details>

#### 2.3-Q5

*Source: [Lab Quiz 08 Q2](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

During neural-network training, gradient values become extremely large and the loss becomes unstable or NaN. What does this most likely indicate?

- **A.** Vanishing gradients
- **B.** Exploding gradients
- **C.** Underfitting
- **D.** Normal gradient flow

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Huge gradients and NaN loss mean exploding gradients.

</details>

#### 2.3-Q6

*Source: [Lab Quiz 08 Q5](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

Suppose a gradient is repeatedly multiplied by 0.2 while propagating backward through several layers. What is the most likely effect as the network becomes deeper?

- **A.** The gradient becomes progressively smaller, potentially causing vanishing gradients.
- **B.** The gradient becomes progressively larger, causing exploding gradients.
- **C.** The gradient always remains exactly 0.2.
- **D.** Network depth has no effect on gradient flow.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** 0.2^L shrinks exponentially with depth L.

</details>

#### 2.3-Q7

*Source: [Lab Quiz 08 Q10](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

After loss.backward(), gradient norms are 0.000001, 0.0002, 0.03, and 0.8 from the earliest to the latest layer. What is the most appropriate interpretation?

- **A.** Gradient flow is perfectly uniform across all layers.
- **B.** Earlier layers have much smaller gradients, suggesting a vanishing-gradient problem.
- **C.** The model definitely has exploding gradients.
- **D.** The forward pass has not occurred.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Norms fall by orders of magnitude towards the first layer: vanishing gradients.

</details>


---

## 2.4 GD variants (batch, SGD, mini-batch)

### 2.4 · Objective questions

#### 2.4-Q1

*Source: [Contest 1 Q7](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

What is the primary formula used in standard Gradient Descent to update a parameter vector w with learning rate η and loss function L(w)?

- **A.** w := w + η ∇L(w)
- **B.** w := w - η ∇L(w)
- **C.** w := w - η / ∇L(w)
- **D.** w := η (w - ∇L(w))

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** In gradient descent, parameters are updated by moving in the opposite direction of the gradient: w := w - η ∇L(w).

</details>

#### 2.4-Q2

*Source: [Contest 1 Q8](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

In Full Batch Gradient Descent, how many data points are used per update step and how many update steps occur per epoch?

- **A.** 1 data point per update step; N update steps per epoch
- **B.** A subset batch B data points per update step; N/B update steps per epoch
- **C.** All N data points in the dataset per update step; 1 update step per epoch
- **D.** All N data points in the dataset per update step; N update steps per epoch

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** Full batch gradient descent processes the entire dataset (N data points) to compute a single gradient calculation per update step, resulting in exactly 1 update step per epoch.

</details>

#### 2.4-Q3

*Source: [Contest 1 Q14](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

For a dataset of size N and a mini-batch size B, how many data points are processed per update step and how many weight update steps are executed per epoch in Mini-batch Gradient Descent?

- **A.** N data points per update step; 1 update step per epoch
- **B.** B data points per update step; N/B update steps per epoch
- **C.** 1 data point per update step; N update steps per epoch
- **D.** B data points per update step; 1 update step per epoch

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Mini-batch gradient descent evaluates a mini-batch of size B per step, leading to N/B update steps to process the whole epoch.

</details>

#### 2.4-Q4

*Source: [Contest 1 Q15](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

In Stochastic Gradient Descent (SGD), how many data points are evaluated per gradient update step, and how many parameter update steps occur in one full epoch over N dataset samples?

- **A.** N data points per step; 1 update step per epoch
- **B.** B data points per step; N/B update steps per epoch
- **C.** 1 data point per step; N update steps per epoch
- **D.** 1 data point per step; 1 update step per epoch

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** Pure SGD selects 1 sample per parameter update step, completing N updates across a dataset of N samples per epoch.

</details>

#### 2.4-Q5

*Source: [Mid Sem quiz Q2](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 2 XP*

A model is trained with a learning rate that is far too large for the loss surface. What is the most likely observed behavior?

- **A.** The loss decreases very slowly but steadily
- **B.** The loss decreases smoothly and reaches the minimum faster than usual
- **C.** The loss oscillates or diverges instead of decreasing steadily
- **D.** The loss stays exactly constant throughout training

<details><summary>Answer (from the portal)</summary>

**Correct answer:** C

**Explanation:** An excessively large learning rate causes each update to overshoot the minimum, producing oscillation or outright divergence rather than steady, smooth convergence. Slow steady decrease describes a rate that is too small, not too large, and a constant loss would mean no learning is happening at all.

</details>

#### 2.4-Q6

*Source: [Mid Sem quiz Q3](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

During training, Stochastic Gradient Descent (SGD) may continue to move back and forth around a region of low loss instead of following a smooth path directly toward the minimum. Which explanation best accounts for this behavior?

- **A.** Each parameter update is based on the gradient from an individual training example, so the update direction can differ from the gradient of the complete dataset.
- **B.** Each parameter update uses an unbiased estimate of the full-dataset gradient, so successive updates are expected to follow nearly identical directions.
- **C.** SGD repeatedly evaluates the complete training set before updating the parameters, but random initialization causes fluctuations near the minimum.
- **D.** SGD produces different parameter updates mainly because the objective function itself changes whenever a different training example is selected.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** In SGD, each update is computed from a single training example. Although such gradients can provide useful estimates of the overall direction, individual examples may suggest noticeably different directions. This introduces gradient variance, producing a noisy optimization trajectory and possible oscillations near a minimum.

</details>

#### 2.4-Q7

*Source: [Mid Sem quiz Q4](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A neural network is trained on **8,000 samples** for **30 epochs** using mini-batch SGD. The batch size is reduced from **400 to 40**, while the learning rate, optimizer, dataset, and number of epochs remain unchanged. Assume every mini-batch causes one parameter update and that batches are sampled independently.

- **A.** The model performs 10× more parameter updates over training, while each update is based on a gradient estimate with generally higher variance.
- **B.** The model performs the same total number of updates, but the gradients become noisier because fewer samples contribute to each estimate.
- **C.** The model performs 10× more updates per epoch, but averaging gradients over more updates makes each individual gradient estimate less variable.
- **D.** The model performs 10× fewer updates per epoch, while the reduced batch size increases stochasticity and therefore gradient variance.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Reasoning:
With batch size 400:
\[
8000/400 = 20 \text{ updates/epoch}
\]
With batch size 40:
\[
8000/40 = 200 \text{ updates/epoch}
\]
So the number of updates rises from \(20\times30=600\) to \(200\times30=6000\), i.e. 10× more updates.
Because each gradient estimate now uses only 40 samples instead of 400, it generally has higher sampling variance, so the gradient is noisier.
This is harder because students must apply both update-count calculation and gradient-variance reasoning, while avoiding the tempting misconception that more updates automatically make each gradient estimate less noisy.

</details>

#### 2.4-Q8

*Source: [Quiz 06 Q1](../../DL/quizzes/Quiz_06_Neural_Network_Optimization.md)*

In vanilla (batch) gradient descent, the update rule is θ ← θ − η∇θL(θ). What does the gradient ∇θL(θ) use to compute the update at each step?

- **A.** A single randomly chosen training example
- **B.** The loss computed over the entire training dataset
- **C.** Only the previous update's direction, ignoring the current loss
- **D.** A randomly sampled subset that changes size every step

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Batch GD uses the loss over the whole training set for every update.

</details>

#### 2.4-Q9

*Source: [Quiz 06 Q2](../../DL/quizzes/Quiz_06_Neural_Network_Optimization.md)*

How does SGD's per-step update differ from vanilla gradient descent's, and what is the main consequence?

- **A.** SGD uses the gradient from just one training example per step, which is noisier but much cheaper, letting it take many more updates in the same time
- **B.** SGD uses a larger dataset than vanilla GD, making it slower but more accurate
- **C.** SGD never updates the parameters, only vanilla GD does
- **D.** SGD is identical to vanilla GD but uses a different loss function

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** One example per update: noisy but cheap, so many more updates in the same time.

</details>

#### 2.4-Q10

*Source: [Quiz 06 Q3](../../DL/quizzes/Quiz_06_Neural_Network_Optimization.md)*

Mini-batch gradient descent computes the gradient over a small batch of, say, 32 examples. What tradeoff does this represent between vanilla GD and SGD?

- **A.** It has all the noise of SGD with none of the computational savings
- **B.** It balances gradient-estimate stability (more examples than SGD) against compute cost (fewer examples than full-batch), while also enabling efficient parallel hardware use
- **C.** It removes the need for a learning rate entirely
- **D.** It is mathematically identical to vanilla gradient descent for any batch size

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A mini-batch is steadier than one example and cheaper than the full set, and it vectorises well on a GPU.

</details>

#### 2.4-Q11

*Source: [Lab Quiz 07 Q1](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

A training set has N samples. In one epoch, how many weight updates (optimizer steps) are performed by Batch Gradient Descent, Mini-batch Gradient Descent (batch size B), and Stochastic Gradient Descent, respectively?

- **A.** N, N/B, 1
- **B.** 1, N/B, N
- **C.** 1, B, N
- **D.** N, B, 1

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Batch: 1 update per epoch; mini-batch: N/B (rounded up); SGD: N.

</details>

#### 2.4-Q12

*Source: [Lab Quiz 07 Q8](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

Why is Mini-batch Gradient Descent the most common choice in practice, compared to the two extremes?

- **A.** It performs exactly one weight update per epoch, making it the fastest to converge
- **B.** It eliminates the need for a learning rate
- **C.** It captures most of the fast per-epoch convergence of Stochastic GD while being far cheaper per epoch, sitting between the two extremes
- **D.** It guarantees the loss reaches exactly zero on the training set

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** It keeps most of SGD's many-updates-per-epoch speed at a much lower cost per epoch.

</details>

### 2.4 · Coding questions

#### 2.4-C1: Build a Mini-batch Gradient Descent Training Loop (Placement Predictor)

*Source: [Mid Sem coding paper Q2](../../DL/contests/Deep_Learning_Mid_Sem_Assignment.md) · **asked in an exam***

**Type:** Newton Box · **Difficulty:** Hard · **Portal topic tag:** Types of Gradient Descent

**Original link:** https://my.newtonschool.co/playground/newton-box/brywx0pudun5/

Predict whether a student gets **Placed** (1/0) from their **CGPA** and the number of **DSA problems solved**. The model is ready; you write the loop that trains it.

**Key idea:** `batch_size` decides how many weight updates happen in one epoch.

- Batch GD: `batch_size = n` → 1 update
- Mini-batch GD: `batch_size = 32` → `n / 32` updates, rounded up
- Stochastic GD: `batch_size = 1` → `n` updates

If `n` doesn't divide evenly, the last batch is smaller. It is still one update, but it counts for less in the epoch's average loss.

**Given:** `X_train_t` (shape `[n, 2]`), `y_train_t` (shape `[n, 1]`), `n_train`, `build_model()`. `math`, `torch` and `nn` are already imported.

**Your task** (workbench cell):

1. `updates_per_epoch(n, b)` → the number of updates in one epoch.
2. `fit(model, epochs, batch_size, lr=0.1)` → `(epoch_losses, n_updates)`

   - Create the SGD optimizer and the BCE loss **once**, before training.
   - Every epoch, shuffle the rows, then go through them in chunks of `batch_size`.
   - Make **one** weight update per batch, and count it in `n_updates`.
   - `epoch_losses`: one `float` per epoch, the average loss **per row**.

**Syntax toolbox** (not in order; some are decoys):

- Optimizer: `torch.optim.SGD(model.parameters(), lr=lr)`
- Loss function: `nn.BCELoss()`
- Shuffled positions 0 … n-1: `torch.randperm(n)`
- Positions 0 … n-1 in order: `torch.arange(n)`
- One chunk of positions: `perm[i:i + batch_size]`
- Rows at those positions: `X_train_t[idx]`
- Forward pass + loss: `loss = criterion(model(xb), yb)`
- Compute gradients: `loss.backward()`
- Clear old gradients: `optimizer.zero_grad()`
- Update the weights: `optimizer.step()`
- Tensor → Python number: `loss.item()`
- Rows in a batch: `len(xb)`
- Round-up division: `math.ceil(a / b)`

**Grading:** the tests use hidden values for `n`, batch size, epochs and random seed. They check what your loop *does*, not how it is written, so any correct code passes. A failed test tells you which concept went wrong.

**Rules:** edit only the workbench cell, don't rename the functions, and take batches from `X_train_t` / `y_train_t`.

#### 2.4-C2: Trim Stochastic GD down to Batch GD

*Source: [Lab 05 Q1](../../DL/assignments/Lab_05_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Stochastic Gradient Descent (SGD)

**Original link:** https://my.newtonschool.co/playground/newton-box/wtdpdcm16fbv/

The training function below implements **Stochastic Gradient Descent (SGD)** for a small binary- classification network built with PyTorch. Each epoch it **shuffles** the training rows and then walks them **one sample at a time**, calling `optimizer. step()` once per sample — that is `n_train` parameter updates for every epoch.

Your task is to **trim this down to full- batch Gradient Descent (Batch GD)**. In Batch GD the model looks at the *entire* training set at once and performs **exactly one parameter update per epoch**.

**Complete the function `fit(model, epochs, lr)`** so that:

- Each epoch runs the forward pass, loss, `backward()`, and `optimizer. step()` **once on the whole training set** (`X_train_t`, `y_train_t`).
- The shuffle (`torch. randperm`), the inner per- sample `for` loop, and the row slicing are all **removed**.
- The function returns the total number of parameter updates performed — which for Batch GD must equal the number of `epochs`.

You should only be **removing / un- indenting** lines. Do not add new training logic, and keep using the PyTorch objects already provided (`torch. optim. SGD`, `nn. BCELoss`). The data, the scaler, and the `build_model()` helper are set up for you in the non- editable setup cell — do not modify them.

**Library:** PyTorch (`torch`).

#### 2.4-C3: Train a Neuron by Hand: Full-batch Gradient Descent

*Source: [Lab 12 Q5](../../DL/assignments/Lab_12_Deep_Learning_coding_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/tw6leptj13ln/

Predict whether a household gets a **high electricity bill** (1/0) from daily **AC hours** and **family size**. The model `MySimpleNN` (one sigmoid neuron, written with raw tensors) is ready. You write the **full-batch** gradient-descent loop that trains it by hand, without `torch.optim`.

**Key idea:** one epoch = one forward pass over *all* rows, one backward pass, one update.

- The update `w = w - lr * grad` must change the tensors **in place** and must **not** be recorded in the graph.
- PyTorch **adds** new gradients onto old ones, so they must be reset after each update.

**Given:** `X_train_t` (shape `[n, 2]`), `y_train_t` (shape `[n, 1]`), `MySimpleNN(num_features)` with `.weights`, `.bias`, `.forward(X)` and `.loss_function(y_pred, y)`. `torch` is already imported.

**Your task** (workbench cell):

1. `n_learnable(num_features)` → how many numbers `MySimpleNN` learns.
2. `train(model, epochs, lr)` → `loss_history`

   - Every epoch: forward pass on all training rows, loss, gradients, in-place update of `weights` and `bias`, gradient reset.
   - `loss_history`: one `float` per epoch, the loss of that epoch's forward pass.

3. `accuracy(model, X, y)` → fraction of rows where `probability > 0.5` matches `y`, as a `float`, computed without building a graph.

**Syntax toolbox** (not in order; some are decoys):

- Predictions: `model.forward(X_train_t)`
- Loss: `model.loss_function(y_pred, y_train_t)`
- Compute gradients: `loss.backward()`
- Stop recording operations: `with torch.no_grad():`
- Cut one tensor out of the graph: `tensor.detach()`
- In-place update: `model.weights -= lr * model.weights.grad`
- New tensor, not in place: `model.weights = model.weights - lr * model.weights.grad`
- Reset a gradient: `model.weights.grad.zero_()`
- Tensor → Python number: `loss.item()`
- 0/1 labels from probabilities: `(probs > 0.5).float()`
- Mean of matches: `(a == b).float().mean()`

**Example:**

```
Input:  n_learnable(2)
Output: 3
Explanation: 2 weights (one per feature) + 1 bias.
```

**Important:** your code will be tested with hidden values for the number of rows, epochs, learning rate and random seed.

Edit only the workbench cell, don't rename the functions, and train on `X_train_t` / `y_train_t`.


---

## 2.5 Momentum, NAG, EWMA, LR scheduling

### 2.5 · Objective questions

#### 2.5-Q1

*Source: [Contest 1 Q6](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

In Nesterov Accelerated Gradient (NAG), how does evaluating the gradient at a 'look-ahead' position improve optimization over standard Momentum?

- **A.** It completely eliminates the need to compute any gradient operations during training
- **B.** It provides a predictive corrective force before making the full update step, reducing overshoot near sharp turns or valleys
- **C.** It guarantees that the learning rate increases exponentially on flat surface regions
- **D.** It forces mini-batch gradients to remain strictly orthogonal across all consecutive steps

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** By computing the gradient at the predicted future position, NAG acts as a dampening factor that reduces overshoot when approaching steep inclines or minima.

</details>

#### 2.5-Q2

*Source: [Contest 1 Q16](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

Why is Learning Rate Scheduling widely employed during neural network training?

- **A.** Learning rate scheduling removes the need to compute gradients after the initial training iterations. Once the model identifies a useful direction in the loss landscape, the scheduler continues updating the weights without repeatedly calculating gradient vectors.
- **B.** Learning rate scheduling allows the optimizer to use relatively larger learning rates during the early stages of training for faster progress, and smaller learning rates later so that weight updates become more precise as the model approaches a minimum.
- **C.** Learning rate scheduling automatically increases the mini-batch size as training progresses. By processing progressively larger batches, the optimizer obtains more stable gradient estimates and therefore reduces the learning rate at each successive training stage
- **D.** Learning rate scheduling gradually changes the mathematical shape of the loss surface from non-convex to convex. As the learning rate decreases, local minima and saddle points disappear, allowing the optimizer to move toward a unique global minimum.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** A higher initial learning rate accelerates exploration/progress, whereas reducing the rate later prevents oscillations around local minima.

</details>

#### 2.5-Q3

*Source: [Contest 1 Q20](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 1 XP*

When using a momentum-based optimizer, starting parameter optimization from a point farther from a minimum can sometimes help the optimizer cross shallow local minima or small loss barriers because

- **A.** Starting farther away automatically reduces the learning rate, helping the optimizer avoid getting trapped.
- **B.** Momentum can build up over several steps and carry the optimizer across shallow minima or small barriers.
- **C.** Starting farther away makes the loss surface more linear and removes nearby local minima.
- **D.** Starting farther away causes gradients to become very small, allowing smoother movement across the loss surface.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Starting further up a slope allows momentum to build up significant velocity, giving the optimizer enough kinetic energy to traverse local hills or escape sub-optimal local minima.

</details>

#### 2.5-Q4

*Source: [Quiz 07 Q1](../../DL/quizzes/Quiz_07_Learning_Rate_Scheduling.md)*

An exponentially weighted moving average blends a new observation with the running average using a decay factor close to 1, such as 0.9 or 0.99. Why does a higher decay factor produce a smoother but slower-to-react average, while a lower one makes the average more reactive but noisier?

- **A.** A higher decay factor puts more weight on the accumulated past and less on the newest observation, so the average changes slowly and smooths out noise; a lower decay factor weights the newest observation more heavily, reacting quickly but tracking noise more closely
- **B.** The decay factor only controls the sign of the update, not its smoothness
- **C.** The decay factor has no effect on smoothness, only on the overall magnitude of the average
- **D.** A higher decay factor always causes the average to diverge to infinity

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** v = βv + (1 − β)x: a high β keeps more of the past (smooth, slow); a low β follows the newest value (fast, noisy).

</details>

#### 2.5-Q5

*Source: [Quiz 07 Q2](../../DL/quizzes/Quiz_07_Learning_Rate_Scheduling.md)*

SGD with momentum keeps a running 'velocity' built from past gradients, rather than reacting only to the current gradient at each step. What core idea does this add to plain gradient descent?

- **A.** It lets the optimizer keep moving in directions that have been consistently downhill across recent steps, building up speed the way physical momentum would
- **B.** It keeps a running average of the model's past output predictions instead of its gradients
- **C.** It replaces the loss function with a simpler approximation to speed up computation
- **D.** It forces the learning rate to double at every step

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Velocity builds up along directions that keep pointing downhill.

</details>

#### 2.5-Q6

*Source: [Quiz 07 Q3](../../DL/quizzes/Quiz_07_Learning_Rate_Scheduling.md)*

Standard momentum computes the gradient at the current position, then applies the accumulated velocity. Nesterov Accelerated Gradient instead computes the gradient at a 'look-ahead' position — roughly where the velocity is about to carry the parameters. What advantage does this give NAG over standard momentum?

- **A.** It lets the optimizer 'peek' at where momentum is about to carry it, so if that direction is starting to lead uphill, the gradient there gives a corrective signal earlier, before the update overshoots rather than after
- **B.** It removes the need for a velocity term entirely
- **C.** It always uses a larger learning rate than standard momentum
- **D.** It evaluates two full gradients per step, which mathematically guarantees a lower final loss

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The look-ahead gradient corrects the step before it overshoots.

</details>

#### 2.5-Q7

*Source: [Quiz 07 Q5](../../DL/quizzes/Quiz_07_Learning_Rate_Scheduling.md)*

Training with a fixed learning rate throughout can cause oscillation near the minimum once the loss surface flattens. Why does learning rate scheduling (e.g., decaying η over epochs) help address this?

- **A.** A large step size is needed throughout training to guarantee convergence, so scheduling is never beneficial
- **B.** Scheduling increases the learning rate over time so training accelerates as the loss decreases
- **C.** A large fixed step size that helps escape flat regions early on can cause overshooting once close to a minimum; shrinking η later allows smaller, more precise steps that settle into the minimum
- **D.** Scheduling replaces the gradient computation, so the loss function itself changes each epoch

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Big steps help early; near the minimum they overshoot, so a decayed rate lets the model settle.

</details>

#### 2.5-Q8

*Source: [Lab Quiz 07 Q4](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

In stochastic gradient descent with momentum, a velocity term accumulates an exponentially-weighted running average of past gradients. What is the primary benefit of stepping along this velocity instead of the raw gradient?

- **A.** It guarantees convergence to the global minimum of any loss function
- **B.** It accelerates progress along consistent directions while damping oscillations across steep, alternating directions
- **C.** It gives every parameter its own independent learning rate
- **D.** It eliminates the need to choose a learning rate

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Momentum speeds up consistent directions and cancels oscillation across steep ones.

</details>

#### 2.5-Q9

*Source: [Lab Quiz 07 Q5](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

In PyTorch, which single `torch.optim` class implements plain SGD, SGD with momentum, and Nesterov accelerated gradient, switched on via its arguments?

- **A.** torch.optim.Adam
- **B.** torch.optim.SGD
- **C.** torch.optim.RMSprop
- **D.** There are three separate classes: SGD, Momentum, and Nesterov

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** torch.optim.SGD has momentum= and nesterov= arguments.

</details>

#### 2.5-Q10

*Source: [Lab Quiz 07 Q6](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

Which call constructs a Nesterov Accelerated Gradient (NAG) optimizer in PyTorch?

- **A.** torch.optim.Adam(params, lr=0.05, nesterov=True)
- **B.** torch.optim.NAG(params, lr=0.05)
- **C.** torch.optim.SGD(params, lr=0.05, momentum=0.9, nesterov=True)
- **D.** torch.optim.SGD(params, lr=0.05, nesterov=True)

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Nesterov is an option of SGD and needs momentum > 0; D raises an error because momentum is 0.

</details>

#### 2.5-Q11

*Source: [Lab Quiz 07 Q9](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

Nesterov Accelerated Gradient (NAG) differs from standard momentum in one key way. What is it?

- **A.** It evaluates the gradient at a look-ahead point (where momentum is about to carry the parameters) rather than at the current position
- **B.** It uses a separate learning rate for every parameter
- **C.** It squares the gradient before accumulating it into the velocity
- **D.** It disables momentum entirely on the steep axis

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** NAG evaluates the gradient at the look-ahead point.

</details>

#### 2.5-Q12

*Source: [Lab Quiz 07 Q11](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

You are implementing SGD with momentum from scratch. Complete the parameter update:

```
grad_w = compute_gradient(w)
m = beta * m + grad_w
w = ______   # complete this line
```

- **A.** w - eta*grad_w
- **B.** w - eta*m
- **C.** w - eta*(m + grad_w)
- **D.** w - eta*beta*m

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The step uses the velocity: w = w − η·m.

</details>

### 2.5 · Coding questions

#### 2.5-C1: Momentum Step using Pytorch

*Source: [Lab 05 Q3](../../DL/assignments/Lab_05_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie.md), [Lab 09 Q8](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Momentum-Based Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/oxa2tzmkyw90/

The SGD-with-Momentum update keeps a running *velocity* (the "momentum buffer") `m` and steps along it:

```
m_t     = momentum * m_(t-1) + grad
w_(t+1) = w - lr * m_t
```

When you write this by hand it is two lines. But PyTorch already implements it inside `torch.optim.SGD(..., momentum=...)` — the catch is that on the **very first** step PyTorch *initialises* the momentum buffer to the raw gradient, so a single `opt.step()` will not reproduce a hand-written step that started from a **non-zero** previous velocity. To make the library reproduce that exact step, you must **prime the optimizer's momentum buffer** with the previous velocity before stepping.

Complete the function `primed_sgd_step` so that, using `torch.optim.SGD`, it reproduces one hand-written momentum update. You are given the current weight `w` (a leaf tensor with `requires_grad=True`), the gradient `grad`, the previous velocity `m_prev`, the learning rate `lr`, and the momentum coefficient `momentum`. Your function must:

1. build a `torch.optim.SGD` optimizer over `[w]` with the given `lr` and `momentum`;
2. **prime** the buffer: `optimizer.state[w] = {"momentum_buffer": m_prev}`;
3. hand-feed the gradient (`w.grad = grad`) and take **one** `optimizer.step()`.

Reference loop body:

```
optimizer = torch.optim.SGD([w], lr=lr, momentum=momentum)
optimizer.state[w] = {"momentum_buffer": m_prev.clone()}
w.grad = grad.clone()
optimizer.step()
```

The function returns the updated weight, detached. This must match the hand rule `w - lr * (momentum * m_prev + grad)` — so **plain SGD without priming will fail**, because it would use `grad` alone instead of the accumulated velocity. The hidden tests run your function on **different random inputs** and different `lr`/`momentum` values, so hard-coding the numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

#### 2.5-C2: SGD + Momentum By Hand

*Source: [Lab 09 Q6](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Momentum-Based Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/7yyc9c6u11lt/

Every neural network you train is steered by an **optimizer** — the rule that turns a gradient into a parameter update. The simplest rule, plain gradient descent, only ever looks at the *current* gradient, so on an ill-conditioned loss surface it **zig-zags**: it overshoots in steep directions while crawling in flat ones.

**SGD with Momentum** fixes this by keeping a running *velocity* `m` — an exponentially-weighted memory of past gradients — and stepping along that velocity instead of along the raw gradient. Gradients that keep pointing the same way **accumulate into speed**; gradients that flip sign every step **cancel out**. This is the first building block of nearly every modern optimizer (it reappears inside Adam as the "first moment").

Your task is to complete the function `momentum_step` in the editable cell so it performs **one** momentum update. Use plain `torch` tensor arithmetic — no `torch.optim`, no training loop. Given the current weight `w`, its gradient `grad_w`, the previous velocity `m_prev`, the momentum coefficient `beta` (β), and the learning rate `eta` (η), compute and return the new velocity and the updated weight:

```
m_t     = beta * m_prev + grad_w        (new velocity / first moment)
w_(t+1) = w - eta * m_t                 (updated weight)
```

The function must **return a tuple** `(m, w_new)`, where both are 1-D tensors with the same shape as `w`. Do not rename the function, and do not modify any cell other than the one marked editable.

**Worked example** (so you can check your understanding):

- `w = [1.0, -2.0]`, `grad_w = [0.5, 4.0]`, `m_prev = [0.2, -0.1]`, `beta = 0.9`, `eta = 0.1`
- `m = 0.9 * [0.2, -0.1] + [0.5, 4.0] = [0.68, 3.91]`
- `w_new = [1.0, -2.0] - 0.1 * [0.68, 3.91] = [0.932, -2.391]`

The hidden tests evaluate your function on **different, randomly generated inputs** and with different `beta`/`eta` values, so hard-coding these example numbers will fail. Implement the general update rule.


---

## 2.6 AdaGrad, RMSProp, Adam, AdamW

### 2.6 · Objective questions

#### 2.6-Q1

*Source: [Contest 1 Q5](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

Which of the following best describes how the **Adam optimizer** updates the parameters of a neural network?

- **A.** It uses only the current gradient to update the parameters.
- **B.** It maintains an exponentially decaying average of past gradients and squared gradients to adapt the learning rate for each parameter.
- **C.** It uses only the second moment (squared gradients) and ignores the direction of the gradient.
- **D.** It randomly changes the learning rate after every iteration.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Adam (Adaptive Moment Estimation) combines ideas from Momentum and RMSProp:

It maintains the first moment (m_t), an exponential moving average of gradients:

m_t = beta_1 * m_(t-1} + ( 1 - beta_1 ) * g_t 

It maintains the second moment \(v_t\), an exponential moving average of squared gradients:

v_t = beta_2 * v_{t-1} + ( 1 - beta_2 ) * g_t^2 

These are used to adapt the update size for each parameter.

Therefore, B is correct because Adam uses both the gradient history (momentum) and squared-gradient history (adaptive learning rate).

</details>

#### 2.6-Q2

*Source: [Contest 1 Q23](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

Why does the AdaGrad optimization algorithm explicitly store and maintain a cumulative sum of squared past gradients for each parameter?

- **A.** To gradually increase the learning rate for parameters that receive frequent gradient updates.
- **B.** To reduce step sizes for frequently updated parameters while keeping larger steps for sparse parameters.
- **C.** To prevent the effective learning rate from becoming smaller during long training runs.
- **D.** To avoid performing separate element-wise updates for different parameters during optimization.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** AdaGrad scales step sizes inversely proportional to the square root of the sum of all historical squared gradients, automatically adapting rates per parameter.

</details>

#### 2.6-Q3

*Source: [Contest 1 Q24](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 2 XP*

How does RMSProp's use of an exponentially weighted moving average (EWMA) alter AdaGrad's accumulation of squared gradients, and what theoretical limitation of AdaGrad does it address?

- **A.** It gives more weight to recent gradients, causing step sizes to increase and helping the optimizer move faster.
- **B.** It gives more weight to recent squared gradients, preventing the accumulated denominator from growing indefinitely and shrinking learning rates excessively.
- **C.** It gives more weight to recent gradients, replacing adaptive scaling with momentum-based updates across all parameters.
- **D.** It gives more weight to recent gradients, making all parameter-specific learning rates gradually become equal during training.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** AdaGrad's sum of squared gradients grows infinitely, driving effective learning rates to zero. RMSProp uses EWMA to discount old gradients, maintaining steady learning rates throughout deep network training.

</details>

#### 2.6-Q4

*Source: [Mid Sem quiz Q14](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 6 XP*

Two parameters in a neural network experience different gradient histories during training. Parameter **w1** consistently receives gradients with large magnitudes, while parameter **w2** receives smaller and more variable gradients. Adam keeps moving averages of both the gradients and squared gradients separately for each parameter.

- **A.** Adam uses the average gradient to retain directional information and the squared-gradient average to scale each parameter’s effective update size.
- **B.** Adam uses the average gradient to control update magnitude and the squared-gradient average to determine each parameter’s preferred update direction.
- **C.** Adam uses the average gradient to combine parameter histories and the squared-gradient average to enforce nearly identical updates across parameters
- **D.** Adam uses the average gradient mainly for recent-step information and the squared-gradient average to decide whether momentum should influence the update

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Adam keeps two running statistics for each parameter. The average gradient captures the general direction in which the parameter has been moving, similar to momentum. The average of squared gradients reflects how large the recent gradients have been and is used to scale the step size for that specific parameter.

</details>

#### 2.6-Q5

*Source: [Quiz 06 Q4](../../DL/quizzes/Quiz_06_Neural_Network_Optimization.md)*

Adaptive learning rate methods (e.g., AdaGrad, RMSProp, Adam) scale each parameter's effective learning rate using a running statistic of that parameter's past gradients. What problem does this primarily address compared to plain SGD with a single fixed η for all parameters?

- **A.** It removes the need for a loss function
- **B.** Parameters with small, infrequent gradients get relatively larger effective updates, and parameters with large, frequent gradients get relatively smaller ones, instead of forcing every parameter to share one global step size
- **C.** It guarantees the loss surface becomes convex
- **D.** It eliminates the need for a validation set

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Per-parameter scaling: rarely updated parameters get bigger steps, frequently updated ones smaller.

</details>

#### 2.6-Q6

*Source: [Quiz 07 Q4](../../DL/quizzes/Quiz_07_Learning_Rate_Scheduling.md)*

AdaGrad divides each parameter's learning rate by a value that keeps accumulating the square of every past gradient for that parameter, and this accumulator never resets or shrinks. What happens to the effective learning rate over a long training run as a result?

- **A.** It shrinks steadily as training progresses, and can eventually become so small that learning effectively stalls well before convergence
- **B.** It grows without bound, causing the optimizer to take increasingly large, unstable steps
- **C.** It stays constant, since the accumulator only affects direction, not step size
- **D.** It oscillates unpredictably between large and small values every step

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The sum of squared gradients only grows, so lr/√G keeps shrinking and learning can stall.

</details>

#### 2.6-Q7

*Source: [Quiz 08 Q3](../../DL/quizzes/Quiz_08_RMSProp.md)*

RMSProp replaces AdaGrad's ever-growing accumulator with an exponentially weighted moving average of squared gradients instead. Why does this prevent the effective learning rate from permanently collapsing toward zero the way it can under AdaGrad?

- **A.** Because the moving average decays old gradient information over time rather than accumulating it forever, it can shrink back down if recent gradients become small, so the effective learning rate isn't locked into a one-way decline
- **B.** Because RMSProp removes the square root from its update rule entirely
- **C.** Because RMSProp resets its internal accumulator to zero at the start of every epoch
- **D.** Because RMSProp does not need a small stabilizing constant, unlike AdaGrad

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The EWMA forgets old squared gradients, so the denominator can come back down.

</details>

#### 2.6-Q8

*Source: [Lab Quiz 08 Q3](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

AdaGrad scales each parameter step by dividing the learning rate by the square root of the accumulated sum of squared gradients. What is the well-known downside of this accumulation?

- **A.** The accumulator only ever grows, so the effective learning rate decays toward zero and training can stall before reaching the minimum
- **B.** The accumulator can become negative, causing the update to reverse direction
- **C.** It requires storing the full history of every gradient in memory
- **D.** It only works when all parameters share the same gradient magnitude

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The accumulator only grows, so the effective learning rate decays towards zero.

</details>

#### 2.6-Q9

*Source: [Lab Quiz 08 Q4](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

The Adam optimizer is often described as fusing two independent ideas from earlier optimizers. Which two?

- **A.** Weight decay and gradient clipping
- **B.** Learning-rate warmup and cosine annealing
- **C.** Momentum (a running mean of gradients) and adaptive per-parameter learning rates (a running mean of squared gradients)
- **D.** Batch normalization and dropout

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Adam = momentum (first moment) + RMSProp-style scaling (second moment).

</details>

#### 2.6-Q10

*Source: [Lab Quiz 08 Q7](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

RMSProp modifies AdaGrad by replacing the cumulative sum of squared gradients with an exponentially-weighted moving average of squared gradients. Why does this single change matter?

- **A.** It makes the optimizer identical to plain SGD
- **B.** It adds a momentum (velocity) term to the update
- **C.** It lets old squared gradients be forgotten, keeping the denominator bounded so the effective learning rate stays stable
- **D.** It removes the need for a numerical-stability constant epsilon

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Old squared gradients are forgotten, so the denominator stays bounded.

</details>

#### 2.6-Q11

*Source: [Lab Quiz 08 Q8](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

In practice, Adam is typically used with a learning rate around 1e-3, while SGD with momentum often uses a much larger rate such as 0.05. Why do adaptive methods use a smaller learning rate?

- **A.** Adam can only accept learning rates below 0.01 or it throws an error
- **B.** Adaptive methods already normalize each step by the gradient magnitude, so the base learning rate needs to be smaller
- **C.** SGD ignores its learning rate entirely when momentum is enabled
- **D.** A smaller learning rate is required because Adam does not use gradients

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Adam divides by √v, so each step is roughly lr in size whatever the gradient scale; a smaller base rate is enough.

</details>

#### 2.6-Q12

*Source: [Lab Quiz 08 Q11](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

The Adam optimizer maintains first and second moment estimates m and v, both initialized to zero, then applies bias-correction by dividing each by (1 minus beta raised to the power t). Why is this correction necessary?

- **A.** It prevents the gradients from ever becoming negative
- **B.** Because m and v start at zero, they are biased toward zero in the early steps; the correction rescales them so early updates are not artificially small
- **C.** It converts Adam into plain SGD after the first epoch
- **D.** It ensures the learning rate decays to zero over time

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** m and v start at 0 and are biased towards 0 early on; dividing by (1 − β^t) removes the bias.

</details>

#### 2.6-Q13

*Source: [Lab Quiz 08 Q12](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

In a from-scratch Adam implementation, b1 and b2 are the decay rates for the first and second moments and grad_w is the current gradient. Which pair of updates is correct?

```
m = ______
v = ______
```

- **A.** m = b1*m + (1-b1)*grad_w  and  v = b2*v + (1-b2)*grad_w**2
- **B.** m = b1*m + grad_w  and  v = b2*v + grad_w**2
- **C.** m = b1*m + (1-b1)*grad_w**2  and  v = b2*v + (1-b2)*grad_w
- **D.** m = (1-b1)*m + b1*grad_w  and  v = (1-b2)*v + b2*grad_w**2

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** m is the EWMA of the gradient, v is the EWMA of the squared gradient.

</details>

### 2.6 · Coding questions

#### 2.6-C1: Optimize a Ravine with torch.optim.Adam

*Source: [Lab 06 Q1](../../DL/assignments/Lab_06_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie_part2.md), [Lab 09 Q7](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Adam

**Original link:** https://my.newtonschool.co/playground/newton-box/a7hucxxofutu/

In practice you almost never hand-write an optimizer's update rule — PyTorch ships every common optimizer inside `torch.optim`, and you drive them all with the **same three-line training loop**: zero the gradients, back-propagate the loss, take a step. In this exercise you will use **Adam**, the "just works" default of modern deep learning, which combines momentum with a per-parameter adaptive learning rate.

You are given a 2-D parameter `w` (a leaf tensor with `requires_grad=True`) and a loss function `loss_fn(w)` that defines an ill-conditioned quadratic "ravine" with its minimum at the origin. Complete the function `run_adam` so that it:

1. builds a `torch.optim.Adam` optimizer over the single parameter `w`, using the given learning rate `lr`; and
2. runs `steps` optimization iterations — each iteration must **zero the gradients**, compute `loss_fn(w)`, **back-propagate**, and take **one optimizer step**.

The function then returns the optimized parameter, detached. The standard loop body is:

```
optimizer = torch.optim.Adam([w], lr=lr)
for _ in range(steps):
    optimizer.zero_grad()
    loss = loss_fn(w)
    loss.backward()
    optimizer.step()
```

You must actually use `torch.optim.Adam` (not SGD or a hand-written update) — the hidden tests replay Adam's exact trajectory and will reject any other optimizer. They also run your function with **different curvatures, starting points, learning rates, and step counts**, so hard-coding the final numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

#### 2.6-C2: Optimizer Zoo on a Ravine

*Source: [Lab 13 Q12](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/ycs4mejknzye/

A loss surface shaped like a **ravine** (almost flat along `w[0]`, very steep along `w[1]`) is hard for plain gradient descent: it bounces between the steep walls and crawls along the valley. Build an **optimizer zoo** and record the path each optimizer takes from the same starting point.

```
ravine_loss(w) = 0.1 * w[0]**2 + 2.0 * w[1]**2
```

**Key idea:** momentum keeps a running *velocity* `v = beta * v + g` (it starts at 0), so steps that agree keep adding up and steps that flip sign cancel out. Adaptive optimizers (Adagrad, RMSprop, Adam) also scale each step separately for each weight.

**Given:** `ravine_loss(w)`, `START` (the starting point), `STEPS`, `LRS` (a learning rate per optimizer name), `GRADS` and `BETA`. `torch` is already imported.

**Your task** (workbench cell):

1. `momentum_velocity(grads, beta)` → the velocity after each gradient, as a list of floats.
2. `make_optimizer(name, params, lr)` → the optimizer for each name, built on `params` with learning rate `lr`:

   - `"sgd"`: plain SGD
   - `"momentum"`: SGD with momentum 0.9
   - `"nesterov"`: SGD with momentum 0.9 and Nesterov
   - `"adagrad"`: Adagrad
   - `"rmsprop"`: RMSprop with smoothing constant 0.9
   - `"adam"`: Adam with betas (0.9, 0.999)

3. `run(name, lr, steps)` → `(path, final_loss)`: take `steps` optimizer steps on `ravine_loss(w)`. Record `w` **after** every step as a list of 2 floats. `final_loss` is the loss at the final point, as a `float`.

**Syntax toolbox** (not in order; some are decoys):

- `torch.optim.SGD(params, lr=lr)`
- `torch.optim.SGD(params, lr=lr, momentum=0.9)`
- `torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)`
- `torch.optim.Adagrad(params, lr=lr)`
- `torch.optim.RMSprop(params, lr=lr, alpha=0.9)`
- `torch.optim.RMSprop(params, lr=lr, momentum=0.9)`
- `torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))`
- `torch.optim.Adam(params, lr=lr, momentum=0.9)`
- Loss: `loss = ravine_loss(w)`
- Clear old gradients: `optimizer.zero_grad()`
- Compute gradients: `loss.backward()`
- Update `w`: `optimizer.step()`
- Current point as a list: `w.detach().tolist()`
- Tensor → Python number: `loss.item()`

**Example:**

```
Input:  momentum_velocity([1.0, 2.0, -1.0], 0.9)
Output: [1.0, 2.9, 1.61]
Explanation: v = 0.9*0 + 1 = 1.0, then 0.9*1.0 + 2 = 2.9, then 0.9*2.9 - 1 = 1.61.
```

**Important:** your code will be tested with a hidden start point, number of steps, learning rates and gradient list.

Edit only the workbench cell and don't rename the functions.


---

## 2.7 PyTorch training workflow

### 2.7 · Objective questions

#### 2.7-Q1

*Source: [Contest 1 Q1](../../DL/contests/Deep_Learning_Contest_1_2024_batch.md) · **asked in an exam** · 3 XP*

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

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** dim=0 means we sum down the rows, combining the attendance values for each section across all 3 days.

For example, for the first section:

45 + 40 + 48 = 133

</details>

#### 2.7-Q2

*Source: [Quiz 09 Q1](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md), [Lab Quiz 10 Q1](../../DL/quizzes/Lab_Quiz_10_AdamW.md)*

Why must you call optimizer.zero_grad() before loss.backward() in each training iteration of a standard PyTorch loop?

- **A.** To reset the model weights to their initial values each step
- **B.** Because PyTorch accumulates gradients by default, so old gradients must be cleared to avoid summing across batches
- **C.** To switch the model from evaluation mode back into training mode
- **D.** To free GPU memory used by the previous forward pass

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** .grad accumulates across backward() calls, so it must be cleared every iteration.

</details>

#### 2.7-Q3

*Source: [Lab Quiz 06 Q6](../../DL/quizzes/Lab_Quiz_06_Backpropagation.md)*

Why is the gradient-clearing step called before the backward pass on every epoch of a training loop?

- **A.** To reset the model's weights to their initial random values
- **B.** To clear gradients accumulated from the previous iteration, since gradients accumulate by default
- **C.** To reset the loss value to zero before computing it
- **D.** To free up GPU memory before the forward pass

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Gradients accumulate by default.

</details>

#### 2.7-Q4

*Source: [Lab Quiz 07 Q2](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

To create a custom PyTorch Dataset, which three methods must be implemented, and what does __getitem__ return?

- **A.** __init__, __len__, __getitem__; and __getitem__ returns a full batch of samples
- **B.** __init__, __size__, __next__; and __getitem__ returns the number of samples
- **C.** __init__, __len__, __getitem__; and __getitem__ returns a single (features, label) pair at the given index
- **D.** __init__, __iter__, __call__; and __getitem__ returns the whole dataset as a tensor

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** __init__, __len__, __getitem__; __getitem__ returns one (features, label) pair.

</details>

#### 2.7-Q5

*Source: [Lab Quiz 07 Q3](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

When defining a model by subclassing nn.Module, where are the layers declared and where is the computation performed?

- **A.** Layers are declared in __init__; the computation is defined in the forward method
- **B.** Layers are declared in forward; the computation is defined in __init__
- **C.** Both layers and computation must be placed inside __len__
- **D.** Layers and computation are both defined outside the class, then passed in as arguments

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Layers go in __init__, the computation in forward.

</details>

#### 2.7-Q6

*Source: [Lab Quiz 07 Q7](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

In a PyTorch training loop, why must optimizer.zero_grad() be called before loss.backward() on each batch?

- **A.** It resets the model weights to their initial values
- **B.** PyTorch accumulates gradients by default, so old gradients must be cleared or they add to the new ones
- **C.** It shuffles the training data before each batch
- **D.** It is required to move the tensors onto the GPU

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Gradients accumulate by default.

</details>

#### 2.7-Q7

*Source: [Lab Quiz 07 Q10](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

A DataLoader wraps a Dataset of 100 samples with batch_size=32 and shuffle=True. Which statement is correct?

- **A.** The DataLoader requires you to write manual index-slicing code to form the batches
- **B.** The DataLoader produces batches by calling the Dataset's __len__ and __getitem__, yielding 4 batches (32, 32, 32, and 4)
- **C.** The DataLoader returns all 100 samples in a single batch because shuffling is on
- **D.** The DataLoader produces exactly 32 batches, one per sample in the first chunk

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** ceil(100/32) = 4 batches: 32, 32, 32, 4.

</details>

#### 2.7-Q8

*Source: [Lab Quiz 08 Q6](../../DL/quizzes/Lab_Quiz_08_Gradient_Flow.md)*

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

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** zero_grad() goes first, because backward() adds into .grad.

</details>

#### 2.7-Q9

*Source: [Lab Quiz 09 Q2](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

When you define a custom dataset by subclassing torch.utils.data.Dataset, which two methods must you implement for it to work with a DataLoader?

- **A.** __init__ and forward
- **B.** __len__ and __getitem__
- **C.** __iter__ and __next__
- **D.** load and batch

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A Dataset needs __len__ and __getitem__.

</details>

#### 2.7-Q10

*Source: [Lab Quiz 09 Q4](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

In a PyTorch training loop, why is optimizer.zero_grad() called before loss.backward() on each iteration?

- **A.** It resets the model's weights to their initial values before each step
- **B.** Gradients accumulate (add up) by default, so they must be cleared each iteration or they'd sum across batches
- **C.** It initializes the optimizer's internal state for the current batch
- **D.** It detaches the computation graph so backward() runs faster

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Gradients accumulate by default.

</details>

#### 2.7-Q11

*Source: [Lab Quiz 09 Q5](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

Before evaluating a trained model on a test set, why is the evaluation loop typically wrapped in 'with torch.no_grad():'?

- **A.** It switches layers like Dropout and BatchNorm into evaluation mode
- **B.** It disables gradient tracking, reducing memory use and speeding up inference since no backward pass is needed
- **C.** It prevents the model's weights from being randomly reinitialized
- **D.** It automatically moves all tensors to the GPU

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** no_grad() stops graph building: less memory, faster. It does not change Dropout or BatchNorm; that is model.eval().

</details>

#### 2.7-Q12

*Source: [Lab Quiz 09 Q6](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

You are building a multi-class classifier in PyTorch and use nn.CrossEntropyLoss as the loss function. What should the final nn.Linear layer output, and what form should the target labels take?

- **A.** Softmax probabilities from the network; targets as one-hot encoded vectors
- **B.** Raw scores (logits), one per class; targets as integer class indices
- **C.** Log-softmax values; targets as float probabilities
- **D.** Sigmoid outputs per class; targets as one-hot encoded vectors

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** CrossEntropyLoss expects raw logits and integer class indices.

</details>

#### 2.7-Q13

*Source: [Lab Quiz 11 Q8](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In a standard PyTorch training loop, `optimizer.zero_grad()` is called before `loss.backward()` on each mini-batch. What happens if you omit `optimizer.zero_grad()`?

- **A.** Gradients from the current batch replace the previous batch's gradients, which is the desired behavior.
- **B.** Gradients accumulate (add up) across batches by default, so each update uses a mix of stale gradients, corrupting training.
- **C.** The model's weights are reset to their initial random values every batch.
- **D.** Training runs faster with no downside because zeroing gradients is optional.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Without zero_grad() the gradients add up across batches and the updates are wrong.

</details>

#### 2.7-Q14

*Source: [Lab Quiz 11 Q16](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

A custom PyTorch `Dataset` stores image pixels and integer class labels. Which tensor dtypes are appropriate so the data works with `nn.CrossEntropyLoss`?

- **A.** Features as `torch.long`, labels as `torch.float32`.
- **B.** Features as `torch.float32`, labels as `torch.long`.
- **C.** Both features and labels as `torch.float32`.
- **D.** Both features and labels as `torch.long`.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Float features, long (int64) class labels.

</details>

#### 2.7-Q15

*Source: [Lab Quiz 11 Q17](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

When using `nn.CrossEntropyLoss` for multi-class classification in PyTorch, what should the model's final layer output?

- **A.** Raw scores (logits) — `CrossEntropyLoss` applies softmax internally
- **B.** Probabilities from an explicit `softmax` layer added at the end
- **C.** A single scalar per image after a `sigmoid`
- **D.** One-hot encoded class labels

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Logits; the loss applies log-softmax internally.

</details>

#### 2.7-Q16

*Source: [Lab Quiz 11 Q19](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

When evaluating a trained model on a test set, why is it important to wrap the loop in `torch.no_grad()` and call `model.eval()` first?

- **A.** `model.eval()` deletes the dropout and batch-norm layers from the network permanently.
- **B.** `model.eval()` switches layers like Dropout and BatchNorm to inference behavior, and `torch.no_grad()` disables gradient tracking to save memory and computation.
- **C.** They are only needed on GPU; on CPU both calls are ignored.
- **D.** `torch.no_grad()` increases accuracy by scaling the outputs.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** eval() switches Dropout/BatchNorm to inference behaviour; no_grad() turns off gradient tracking.

</details>

#### 2.7-Q17

*Source: [Lab Quiz 12 Q4](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

During CNN training, a student removes optimizer.zero_grad() but keeps these steps for every batch: outputs = model(images) loss = criterion(outputs, labels) loss.backward() optimizer.step() What happens to the gradients?

- **A.** They are automatically cleared by optimizer.step().
- **B.** They are replaced by each new loss.backward() call.
- **C.** They remain fixed after the first parameter update.
- **D.** They accumulate across batches unless explicitly cleared.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** They accumulate until cleared; step() does not clear them.

</details>

#### 2.7-Q18

*Source: [Lab Quiz 12 Q7](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A CNN produces an output tensor of shape (32, 10) for a batch of 32 images. Predictions are obtained using: _, predicted = torch.max(outputs, dim=1) What does predicted contain?

- **A.** The highest class score for each of the 32 images.
- **B.** The image index with the highest score for each class.
- **C.** The class index with the highest score for each image.
- **D.** The probability assigned to the true class for each image.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** torch.max over dim=1 returns (values, indices); the second is the predicted class per image.

</details>

#### 2.7-Q19

*Source: [Lab Quiz 12 Q13](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A CNN classifies images into 10 mutually exclusive classes using nn.CrossEntropyLoss(). Each target is an integer class index from 0 to 9. What should the final layer pass directly to this loss function?

- **A.** Ten sigmoid outputs representing independent probabilities
- **B.** Ten raw logits representing class scores
- **C.** Ten softmax outputs representing class probabilities
- **D.** One integer representing the predicted class

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Ten raw logits.

</details>

### 2.7 · Coding questions

#### 2.7-C1: PyTorch Tensor Operations

*Source: [Lab 01 Q2](../../DL/assignments/Lab_01_Deep_Learning_DL_Feed_Forward_Neural_Network_Intro.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Introduction to Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/7q7wt9e8o2rw/

#### 2.7-C2: Build a CustomDataset that drives a DataLoader

*Source: [Lab 05 Q2](../../DL/assignments/Lab_05_Gradient_Flow_Vanishing_Gradients_Exploding_Gradie.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Vanilla Gradient Descent

**Original link:** https://my.newtonschool.co/playground/newton-box/nn2wup3nnq38/

A `DataLoader` in PyTorch never batches data by itself. It repeatedly asks a `Dataset` two questions: *"how many samples do you have?"* (`__len__`) and *"give me sample `i`"* (`__getitem__`). Once those two methods work, a plain `torch.utils.data.DataLoader` can iterate the data and stack it into batches for you — you never write any batching code yourself.

In the workbench cell, a `CustomDataset` class is started for you. Its `__init__` already stores the feature tensor and label tensor as `self.features` and `self.labels`. The infra cell builds those tensors and wraps your dataset in a `DataLoader`.

**Task:** Complete the two methods on `CustomDataset` using the `torch` tensors `self.features` and `self.labels`:

- `__len__(self)` — return the number of samples as an `int` (the length of the first dimension of `self.features`).
- `__getitem__(self, index)` — return the **single** `(features, label)` pair at position `index`: the features of that one sample and its one label.

**Important:** `__getitem__` must return exactly *one* sample. Do not stack, batch, or add an extra dimension — the `DataLoader` is what collects many single samples and stacks them into a batch of shape `[batch_size, num_features]`.

Only the workbench cell is editable. Do not rename the `CustomDataset` class or its methods, and do not edit the setup, infra, or test cells. When you are done, run the cells top to bottom.

#### 2.7-C3: Build a Deeper Network with nn.Module

*Source: [Lab 07 Q1](../../DL/assignments/Lab_07_AdamW_Regularization_Techniques_in_Neural_Networks.md), [Lab 09 Q11](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Techniques in Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/oh2gffexjztu/

Every model you train in PyTorch is a subclass of `nn.Module`. You declare the **layers** as attributes in `__init__`, and you describe how data flows through them in `forward`. This two-method pattern is the backbone of every network in the framework, from a tiny classifier to a large transformer.

In this task you build a deeper **multi-layer perceptron** (MLP) — the standard classifier for flattened image data such as the 28×28 = **784**-pixel Fashion-MNIST images. Your network must implement exactly this architecture:

```
num_features → 256 → ReLU → 128 → ReLU → 10
```

That is **three** `nn.Linear` layers, with a `ReLU` non-linearity after the first and the second. The ReLU is what makes the network more than a single linear map — without it, stacking three `Linear` layers would collapse into one.

Complete the class `MyMLP` in the editable cell so that:

- `MyMLP` subclasses `nn.Module` and calls `super().__init__()`.
- `__init__(self, num_features)` defines the layers; the **first** `Linear` maps `num_features → 256` — use the argument, do **not** hard-code `784`.
- `forward(self, x)` passes `x` through the layers (`Linear → ReLU → Linear → ReLU → Linear`) and **returns** the result, an output of shape `(batch, 10)`.

Use `torch` / `torch.nn` only — no training loop and no data loading are required. Do not rename the class, and do not modify any cell other than the one marked editable. Using `nn.Sequential` inside `__init__` is one clean way to hold the layers.

The hidden tests build your network with a **different** `num_features` and batch size than the defaults shown in the notebook, and they check that the output genuinely depends on the input. A network that hard-codes the input size, drops the ReLU, or returns a constant tensor will fail.

#### 2.7-C4: Train a Network Until It Learns

*Source: [Lab 07 Q2](../../DL/assignments/Lab_07_AdamW_Regularization_Techniques_in_Neural_Networks.md), [Lab 09 Q12](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Techniques in Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/i7eyhkwm83u3/

Defining a neural network does not make it smart — a freshly built model classifies no better than random guessing. A model only becomes useful inside the **training loop**, where you repeatedly show it batches of data, measure how wrong its predictions are, and nudge its weights in the direction that reduces that error.

In PyTorch that loop is always the same five steps, run once per batch:

1. **Forward** — `outputs = model(batch_X)`
2. **Loss** — `loss = criterion(outputs, batch_y)`
3. **Zero the gradients** — `optimizer.zero_grad()`
4. **Backward** — `loss.backward()`
5. **Step** — `optimizer.step()`

The model, the data `loader`, the `criterion`, the `optimizer`, the number of `epochs`, and an empty `losses` list are **all set up for you** in the non-editable infra cell. Your task is to complete the editable cell with the **full training loop**: for each epoch, loop over every batch in `loader`, run the five steps, and append that epoch's **average loss** to `losses`.

**Contract**

- After the loop, `losses` holds **exactly one** value per epoch — each the *average* batch loss for that epoch (`sum of batch losses / number of batches`), stored as a Python `float`.
- Use the provided `model`, `criterion`, `optimizer`, and `loader` — do not rebuild them.
- Run the five steps in order, calling `optimizer.zero_grad()` **before** `loss.backward()` so gradients from different batches do not pile up.

Use `torch` only. Do not modify any cell other than the one marked editable. If your loop is correct, the recorded loss falls sharply as the network fits the data.

The hidden tests run your loop with a **different** number of epochs and a different random seed than the notebook shows, and — crucially — they check that the trained `model` actually classifies the data correctly afterward. A hand-written list of fake decreasing numbers will not pass, because it never trains the model.

#### 2.7-C5: Food Orders: Dataset and DataLoader

*Source: [Lab 12 Q4](../../DL/assignments/Lab_12_Deep_Learning_coding_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/axiqnx9subbz/

A delivery app wants to train a model on its order history in batches. PyTorch splits the job between two classes. A `Dataset` answers two questions: how many samples there are (`__len__`) and what sample `i` is (`__getitem__`). A `DataLoader` asks the dataset for samples and stacks them into batches, optionally in a shuffled order.

**Task:** Given `X_orders` (shape `[N_ORDERS, 3]`: distance, items, raining) and `y_late` (shape `[N_ORDERS]`), fill every `...` in the notebook steps:

- In `CustomDataset`, `__len__` returns the number of samples and `__getitem__(index)` returns **one** `(features, label)` pair.
- `orders`: a `CustomDataset` over `X_orders` and `y_late`. `n_orders`: `len(orders)`. `features_3, label_3`: `orders[3]`.
- `loader`: `DataLoader(orders, batch_size=BATCH_SIZE, shuffle=False)`. `n_batches`: `len(loader)`. `batch_shapes`: a list with `tuple(xb.shape)` for every feature batch.
- `shuffled_loader`: the same loader with `shuffle=True`. `epoch_distances`: the distance (column 0) of every order in the order the shuffled batches arrive, as a Python list (`torch.cat` then `.tolist()`).

**Example 1:**

```
Input:  N_ORDERS = 10, BATCH_SIZE = 4
Output: n_orders = 10, features_3 = [9.6, 5.0, 1.0], label_3 = 1
        n_batches = 3, batch_shapes = [(4, 3), (4, 3), (2, 3)]
Explanation: 10 orders in batches of 4 -> two full batches and one batch of 2.
```

**Example 2:**

```
Input:  the same data, shuffle=True
Output: epoch_distances holds all 10 distances, each once, in a mixed order
Explanation: shuffling changes which orders share a batch, but one epoch still visits every order once.
```

**Constraints:**

- 5 ≤ `N_ORDERS` ≤ 50, 1 ≤ `BATCH_SIZE` ≤ `N_ORDERS`

**Important:** Your code will be tested with a different number of orders, batch size and data from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the class or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 2.7-C6: Kirana Store Weekly Sales

*Source: [Lab 13 Q7](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/aq0dhi5v5xml/

A kirana store in Jaipur writes down how many units of rice, atta, milk and sugar it sells each day. The table is stored as a PyTorch tensor `units` of shape `[days, items]`. The price of each item is in the tensor `prices` of shape `[items]`. Answer the shopkeeper's questions using tensor operations only: no Python loops and no typed-in numbers.

**Task:** Fill every `...` in the notebook steps:

- `units_f`: a `float32` copy of `units` (for example with `.float()`).
- `n_days`, `n_items`: read from `units_f.shape`.
- `item_totals`: units of each item over the whole week (`sum` with the right `dim`).
- `day_totals`: units sold on each day.
- `daily_revenue`: rupees earned on each day, using `@` or `torch.matmul` between `units_f` and `prices`.
- `best_day`, `best_item`: positions found with `torch.argmax`, as plain `int`s via `.item()`.
- `days_above_avg`: number of days whose revenue is greater than `daily_revenue.mean()`, as an `int`.

**Example 1:**

```
Input:  units = [[12, 8, 30, 5], [10, 6, 28, 4], ... 7 days ...]
        prices = [62.0, 48.0, 30.0, 45.0]
Output: item_totals = [98.0, 64.0, 228.0, 42.0]
        daily_revenue[0] = 2253.0
Explanation: day 0 earns 12*62 + 8*48 + 30*30 + 5*45 = 2253.
```

**Example 2:**

```
Input:  the same data
Output: best_day = 5, best_item = 2, days_above_avg = 4
Explanation: day 5 earns the most (3517.0); milk (index 2) sells the most units;
             4 days earn more than the average of 2554.0.
```

**Constraints:**

- 2 ≤ days ≤ 10, 2 ≤ items ≤ 6
- `units` holds non-negative integers; `prices` holds positive floats.

**Important:** Your code will be tested on data different from the one shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 2.7-C7: Flat Rent Regressor with nn.Module

*Source: [Lab 13 Q10](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/d1bkvqqzuu0h/

A rental startup in Bangalore wants a neural network that predicts the monthly rent of a flat. Before training it, the team checks that the model is wired correctly. They build it as a PyTorch `nn.Module` class, run one forward pass, and count the learnable parameters. Rent is a number, not a class, so the last layer has **no activation**.

```
Input(num_features) -> Linear(num_features, 4) -> ReLU -> Linear(4, 1)
```

**Task:** Fill every `...` in the notebook steps:

- In class `RentNN`, `__init__(self, num_features)` creates `self.hidden`, `self.relu` and `self.output` in that order, using `nn.Linear` and `nn.ReLU`.
- `forward(self, X)` passes `X` through hidden, then ReLU, then output, and returns the result.
- `model`: a `RentNN` whose input size is the number of columns of `X` (`X.shape[1]`).
- `rent_pred`: the forward pass output `model(X)`, shape `[number of flats, 1]`.
- `n_params`: the total number of weights and biases, using `model.parameters()` and `p.numel()`, as an `int`.
- `avg_rent`: the mean of `rent_pred`, as a Python `float` via `.item()`.

**Example 1:**

```
Input:  X has shape [6, 3]  (6 flats, 3 features)
Output: rent_pred.shape = [6, 1]
        parameter shapes = [(4, 3), (4,), (1, 4), (1,)], n_params = 21
Explanation: 3*4 + 4 weights and biases in the hidden layer, plus 4*1 + 1 in the output layer.
```

**Example 2:**

```
Input:  X has shape [8, 5]  (8 flats, 5 features)
Output: rent_pred.shape = [8, 1], n_params = 29
Explanation: the hidden layer now has 5*4 + 4 values; the input size must come from X.shape[1].
```

**Constraints:**

- 2 ≤ flats ≤ 20, 2 ≤ features ≤ 6
- The seed is set for you right before the model is created; create `hidden` before `output`.

**Important:** Your code will be tested on data with a different number of flats and features from the one shown in the notebook.

Only the cells with `...` are editable. Do not rename the class or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 2.7-C8: Train for One Epoch, Then Evaluate Honestly

*Source: [Lab 13 Q11](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/9bgpkf8yxlyq/

A helpdesk classifies support tickets as **low / medium / high** priority from 6 numeric signals. The model `MyNN` contains a `Dropout` layer. You write the function that trains it for one epoch and an **honest** `evaluate()` that measures it.

**Key idea:** the same model behaves differently in two modes.

- `model.train()`: Dropout is active. Use this while learning.
- `model.eval()`: Dropout is off. Use this while measuring, together with `torch.no_grad()` so no graph is built.
- `criterion` returns the *average* loss of a batch. If the last batch is smaller, a plain average of batch losses is not the average per row.

**Given:** `train_loader`, `test_loader` (no shuffling), `criterion = nn.CrossEntropyLoss()`, `build_model()`. `torch` and `nn` are already imported.

**Your task** (workbench cell):

1. `n_correct(scores, labels)` → number of rows whose highest score is at the true class, as an `int`.
2. `train_one_epoch(model, loader, optimizer, criterion)`: put the model in training mode, then make **one** weight update per batch.
3. `evaluate(model, loader, criterion)` → `(avg_loss, acc)`

   - Evaluation mode, no graph, no weight changes.
   - `avg_loss`: average loss **per row**. `acc`: correct rows / all rows. Both plain `float`s.

**Syntax toolbox** (not in order; some are decoys):

- Training mode: `model.train()`
- Evaluation mode: `model.eval()`
- No graph inside a block: `with torch.no_grad():`
- Forward pass + loss: `loss = criterion(model(xb), yb)`
- Clear old gradients: `optimizer.zero_grad()`
- Compute gradients: `loss.backward()`
- Update the weights: `optimizer.step()`
- Predicted class per row: `scores.argmax(dim=1)`
- Largest score in each column: `scores.argmax(dim=0)`
- Count matches: `(a == b).sum().item()`
- Rows in a batch: `len(xb)`
- Tensor → Python number: `loss.item()`

**Example:**

```
Input:  scores = [[2.0, 0.1, -1.0], [0.3, 0.2, 0.9]], labels = [0, 1]
Output: n_correct = 1
Explanation: row 0 predicts class 0 (correct), row 1 predicts class 2 (true class is 1).
```

**Important:** your code will be tested with hidden values for the number of rows, batch sizes and random seed.

Edit only the workbench cell and don't rename the functions.
