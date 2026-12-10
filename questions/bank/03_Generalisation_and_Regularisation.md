# Unit 3: Generalisation and regularisation: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [3.1 Bias-variance, overfitting, double descent, metrics](#31-bias-variance-overfitting-double-descent-metrics): 13 MCQ, 1 coding
- [3.2 L1 / L2 / weight decay](#32-l1--l2--weight-decay): 6 MCQ, 2 coding
- [3.3 Dropout & batch norm](#33-dropout--batch-norm): 14 MCQ, 2 coding
- [3.4 Early stopping & initialisation](#34-early-stopping--initialisation): 10 MCQ, 1 coding
- [3.5 Hyperparameter tuning (Optuna) & data splits](#35-hyperparameter-tuning-optuna--data-splits): 16 MCQ, 3 coding

---

## 3.1 Bias-variance, overfitting, double descent, metrics

### 3.1 · Objective questions

#### 3.1-Q1

*Source: [Mid Sem quiz Q7](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 2 XP*

A model achieves 99% accuracy on training data but only 62% on the test set. Which phenomenon does this most likely indicate?

- **A.** Underfitting
- **B.** Overfitting
- **C.** Data leakage in the test set
- **D.** Vanishing gradients

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** A large train-test gap (99% vs 62%) is the classic signature of overfitting: the model has memorized training-specific patterns/noise instead of learning generalizable features. Underfitting would show poor performance on both sets.

</details>

#### 3.1-Q2

*Source: [Mid Sem quiz Q8](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 6 XP*

Question: Two classification models are evaluated across multiple training samples using a confusion matrix and metrics such as precision, recall, and classification error. Model A exhibits consistently similar error patterns across different training samples but maintains a relatively high average error rate. Model B achieves a lower average error rate, but its precision and recall fluctuate substantially across different training samples. Which statement most accurately characterizes the bias–variance properties of these models?

- **A.** Model A has high variance, Model B has high bias
- **B.** Model A has high bias, Model B has high variance
- **C.** Both suffer equally from bias and variance
- **D.** Model A is overfitting, Model B is underfitting

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Consistent error across samples but high on average = systematic error = high bias. Error that fluctuates a lot with the sample = sensitivity to training data = high variance. This matches Model A -> high bias, Model B -> high variance.

</details>

#### 3.1-Q3

*Source: [Mid Sem quiz Q9](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 2 XP*

Test error vs. model complexity first decreases, then increases near the interpolation threshold, then decreases again with further complexity. This pattern is best described as:

- **A.** The classical bias-variance tradeoff
- **B.** Double descent
- **C.** Gradient explosion
- **D.** Early stopping behavior

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** This dip-spike-dip shape is precisely what distinguishes double descent from the classical single U-shaped bias-variance curve.

</details>

#### 3.1-Q4

*Source: [Contest 2 Q1](../../DL/contests/Deep_Learning_Contest_2_for_Created_for_Request.md) · **asked in an exam** · 1 XP*

A fraud detection dataset has 98% legitimate and 2% fraudulent transactions. Which metric is most appropriate to evaluate the classifier, and why?

- **A.** Accuracy, because it is the most commonly used metric
- **B.** Precision-Recall AUC (or F1-score), because accuracy is misleading when classes are highly imbalanced and we care about correctly identifying the minority (fraud) class
- **C.** Mean Squared Error, since it penalizes misclassification
- **D.** R-squared, since it measures goodness of fit

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** With 98% negatives, a trivial always-predict-legitimate model achieves 98% accuracy while catching zero fraud. Precision-Recall AUC or F1-score focus on the positive (minority) class performance, better reflecting real-world usefulness for imbalanced problems.

</details>

#### 3.1-Q5

*Source: [Quiz 08 Q1](../../DL/quizzes/Quiz_08_RMSProp.md)*

A linear regression model performs poorly on both the training set and the test set, with high error on each. What does this most likely indicate?

- **A.** The model is overfitting to noise in the training data
- **B.** The model is underfitting: it is too simple to capture the underlying pattern in the data
- **C.** The train/test split was done incorrectly
- **D.** The model has memorized the training data perfectly

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** High error on both train and test = underfitting (high bias).

</details>

#### 3.1-Q6

*Source: [Quiz 08 Q2](../../DL/quizzes/Quiz_08_RMSProp.md)*

A binary classifier is evaluated on a highly imbalanced dataset where 98% of examples belong to the negative class. The model achieves 98% accuracy but an F1 score of only 0.05 for the positive class. What does this discrepancy most likely reveal?

- **A.** The model is an excellent classifier overall since accuracy is very high
- **B.** Accuracy is misleading here because a model that simply predicts the majority class would also score ~98% accuracy; the low F1 score reveals the model is failing to identify the rare positive class
- **C.** The F1 score must be calculated incorrectly since accuracy is high
- **D.** ROC-AUC would necessarily also be close to 1.0 in this scenario

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Predicting "negative" every time already scores 98%; the F1 shows the positive class is being missed.

</details>

#### 3.1-Q7

*Source: [Quiz 09 Q5](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md)*

A decision tree is grown to full depth with no pruning and achieves near-zero training error but much higher validation error. Which technique would most directly address this problem?

- **A.** Adding more layers to increase model capacity further
- **B.** Increasing the learning rate to speed up convergence
- **C.** Limiting tree depth, pruning, or adding regularization to reduce the model's tendency to fit noise in the training data
- **D.** Removing the validation set entirely to simplify evaluation

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** That is overfitting; limit depth, prune or regularise.

</details>

#### 3.1-Q8

*Source: [Quiz 09 Q7](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md)*

In the double descent phenomenon observed in modern deep learning, how does test error typically behave as model complexity (e.g., number of parameters) increases past the point where the model exactly interpolates the training data?

- **A.** Test error increases monotonically forever once the model can perfectly fit the training data
- **B.** Test error follows the classical U-shape and then stays flat indefinitely
- **C.** Test error rises to a peak near the interpolation threshold, then decreases again as complexity increases further, producing a second descent beyond the classical bias-variance U-shape
- **D.** Test error is completely unaffected by model complexity in the overparameterized regime

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Test error peaks near the interpolation threshold and then falls again.

</details>

#### 3.1-Q9

*Source: [Quiz 09 Q8](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md)*

Language Model A has a perplexity of 20 on a test corpus, while Language Model B has a perplexity of 200 on the same corpus. What does this comparison indicate?

- **A.** Model B is better because higher perplexity means higher confidence
- **B.** Model A is better calibrated to the corpus: lower perplexity means the model assigns higher probability, on average, to the actual next words, indicating less "surprise" or uncertainty
- **C.** Perplexity has no relationship to how well a language model predicts text
- **D.** Both models are equally good since perplexity only measures training time

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Lower perplexity = higher average probability on the true next word.

</details>

#### 3.1-Q10

*Source: [Lab Quiz 07 Q12](../../DL/quizzes/Lab_Quiz_07_Gradient_Flow.md)*

A logistic-regression classifier outputs a probability, and a threshold of 0.5 is used to decide the predicted class. In a medical screening setting where missing a malignant case is the costliest error, how might you adjust the threshold?

- **A.** Raise the threshold above 0.5, since that catches more malignant cases
- **B.** Lower the threshold below 0.5, so borderline cases are flagged as malignant, increasing recall at the cost of precision
- **C.** The threshold must always stay at exactly 0.5 regardless of error costs
- **D.** Remove the threshold entirely and report raw probabilities as class labels

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A lower threshold flags more cases as malignant: higher recall, lower precision.

</details>

#### 3.1-Q11

*Source: [Lab Quiz 09 Q1](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

A neural network reaches 98% accuracy on its training data but only 89% on unseen test data. What does this large gap most directly indicate?

- **A.** Underfitting - the model is too simple to capture the patterns
- **B.** Overfitting - the model has memorized the training data instead of generalizing
- **C.** The learning rate is too low
- **D.** The test set is corrupted or mislabeled

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A large train-test gap is overfitting.

</details>

#### 3.1-Q12

*Source: [Lab Quiz 09 Q3](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

During training, the average loss per epoch keeps dropping steadily toward zero while test-set accuracy stops improving. What is this most likely a sign of?

- **A.** The model is generalizing better with every epoch
- **B.** The optimizer has stopped updating the weights
- **C.** The model is beginning to memorize the training data (overfitting)
- **D.** The learning rate has automatically decayed to zero

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Training loss still falling while test accuracy is flat = memorising.

</details>

#### 3.1-Q13

*Source: [Lab Quiz 09 Q7](../../DL/quizzes/Lab_Quiz_09_AdamW.md)*

Which set of techniques is specifically intended to reduce overfitting in a neural network?

- **A.** Dropout, Batch Normalization, and weight decay (L2 regularization)
- **B.** Increasing the learning rate, adding more layers, and training longer
- **C.** Removing the validation set and training on all available data
- **D.** Switching the loss from cross-entropy to mean squared error

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Dropout, batch norm and weight decay all regularise.

</details>

### 3.1 · Coding questions

#### 3.1-C1: Clothes Classifier: Catch the Overfitting Gap

*Source: [Lab 18 Q3](../../DL/assignments/Lab_18_RNN_LSTM_Text_Representations.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/0m8fokvqr7lz/

A clothing store in Mumbai sorts product photos into clothing classes with a small neural network. Each photo arrives as a flat row of pixels from 0 to 255. With few photos and many training epochs, the network starts to **memorise** the training photos instead of learning what the classes look like. The sign of this is a large **gap**: train accuracy far above test accuracy. This is **overfitting**.

**Given:** `X_train_raw`, `y_train`, `X_test_raw`, `y_test`, and the settings `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS` and `GAP_LIMIT`. `torch`, `nn`, `optim`, `Dataset` and `DataLoader` are already imported.

**Task:** In the workbench cell:

- Complete the function `scale_pixels(X)`: return the pixels scaled to 0-1 as decimals, without changing `X`.
- Complete the class `CustomDataset(features, labels)`: store the features as `float32` and the labels as `long`, and give back one `(features, label)` pair at a time.
- Complete the function `make_loaders(train_dataset, test_dataset, batch_size)`: return `(train_loader, test_loader)`. The train loader shuffles, and the test loader keeps its order.
- Complete the class `MyNN(num_features, num_classes)`: Linear layers `num_features → 128 → 64 → num_classes` with ReLU between them, returning raw scores.
- Complete the function `train_model(model, loader, learning_rate, epochs)`: start in training mode, use `nn.CrossEntropyLoss` and plain `optim.SGD`, make one update per batch, and return a list with the average loss of each epoch as plain numbers.
- Complete the function `accuracy(model, loader)`: return correct rows / all rows as a plain number, in evaluation mode with no graph.
- Complete the function `overfit_report(train_acc, test_acc, gap_limit)`: return `(gap, verdict)`, where `gap` is `train_acc - test_acc` and `verdict` is `"overfitting"` if the gap is greater than `gap_limit`, otherwise `"healthy"`.

**Syntax toolbox** (not in order; some are decoys):

- `X / 255.0`
- `X // 255`
- `features.to(torch.float32)`
- `labels.to(torch.long)`
- `labels.to(torch.float32)`
- `DataLoader(dataset, batch_size=batch_size, shuffle=True)`
- `DataLoader(dataset, batch_size=batch_size, shuffle=False)`
- `nn.Sequential(...)`, `nn.Linear(a, b)`, `nn.ReLU()`
- `nn.Softmax(dim=1)`
- `nn.CrossEntropyLoss()`
- `optim.SGD(model.parameters(), lr=learning_rate)`
- `model.train()`, `model.eval()`
- `with torch.no_grad():`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- `loss.item()`
- `len(loader)`
- `_, predicted = torch.max(outputs, 1)`
- `_, predicted = torch.max(outputs, 0)`
- `(predicted == batch_labels).sum().item()`
- `batch_labels.shape[0]`

**Example 1:**

```
Input:  X = `[0, 51, 255]`
Output: scale_pixels(X) = `[0.0, 0.2, 1.0]`
Explanation: each pixel is divided by 255.
```

**Example 2:**

```
Input:  batches of 4, 4 and 2 rows with 3, 4 and 1 correct predictions
Output: accuracy = 0.8
Explanation: 8 correct out of 10 rows. Averaging the three batch accuracies would give the wrong answer.
```

**Example 3:**

```
Input:  train_acc = 0.96, test_acc = 0.71, gap_limit = 0.2
Output: gap = 0.25, verdict = "overfitting"
Explanation: 0.25 is greater than 0.2, so the model does much better on photos it has already seen.
```

**Constraints:**

- 100 ≤ training rows ≤ 200, and 200 ≤ test rows ≤ 400.
- 3 ≤ `num_classes` ≤ 6, and the last batch may be smaller than `batch_size`.
- Call the model as `model(x)`.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the functions or classes.


---

## 3.2 L1 / L2 / weight decay

### 3.2 · Objective questions

#### 3.2-Q1

*Source: [Mid Sem quiz Q11](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A neural network uses L2 regularization, where the loss function is:

**J(w) = J_data(w) + λ Σw²**

For a particular weight, **w = 2.0**, the gradient from the data-loss term is **−0.6**. If the learning rate is **0.1** and the L2 regularization coefficient **λ = 0.05**, what will be the value of this weight after one gradient-descent update?

- **A.** 2.04
- **B.** 2.05
- **C.** 1.96
- **D.** 1.94

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** egularized gradient = -0.6 + 2(λ)(w) = -0.6 + 2(0.05)(2) = -0.4

Updated weight = w - η(gradient) = 2 - 0.1(-0.4) = 2.04

Therefore, the updated weight is 2.04.

</details>

#### 3.2-Q2

*Source: [Mid Sem quiz Q12](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A neural network is trained using **L1 regularization** with a learning rate of **0.1** and regularization strength **λ = 0.05**. Consider two weights:

-  

**w₁ = 1.5**, with data-loss gradient = **−0.4**

-  

**w₂ = −0.8**, with data-loss gradient = **+0.3**

For L1 regularization, the regularization term contributes **+λ for a positive weight** and **−λ for a negative weight** during the update.

After one gradient-descent step, which pair of updated weights is correct?

- **A.** w₁ = 1.535, w₂ = −0.825
- **B.** w₁ = 1.545, w₂ = −0.835
- **C.** w₁ = 1.535, w₂ = −0.835
- **D.** w₁ = 1.545, w₂ = −0.825

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Reasoning:

For w₁, the effective update uses:

−0.4 + 0.05 = −0.35

Therefore:

w₁ = 1.5 − 0.1(−0.35) = 1.535

For w₂, because the weight is negative:

0.3 − 0.05 = 0.25

Therefore:

w₂ = −0.8 − 0.1(0.25) = −0.825

Hence, the correct pair is:

A. w₁ = 1.535, w₂ = −0.825

</details>

#### 3.2-Q3

*Source: [Quiz 09 Q2](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md), [Lab Quiz 10 Q3](../../DL/quizzes/Lab_Quiz_10_AdamW.md)*

In PyTorch's SGD optimizer, what does setting the weight_decay argument (e.g. optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4)) accomplish?

- **A.** It applies L2 regularization by penalizing large weights, shrinking them toward zero each step
- **B.** It gradually decreases the learning rate over epochs
- **C.** It randomly drops a fraction of weights during each forward pass
- **D.** It normalizes the inputs to each layer to zero mean and unit variance

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** weight_decay adds λw to the gradient, which is L2 regularisation.

</details>

#### 3.2-Q4

*Source: [Quiz 10 Q1](../../DL/quizzes/Quiz_10_L1_Regularization.md)*

What effect does L1 regularization have on model weights?

- **A.** It only increases all weights
- **B.** It has no effect on weights
- **C.** It drives some weights exactly to zero
- **D.** It always doubles the weights

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** L1's constant-size pull pushes some weights exactly to zero (sparsity).

</details>

#### 3.2-Q5

*Source: [Quiz 10 Q3](../../DL/quizzes/Quiz_10_L1_Regularization.md)*

Why does L2 regularization shrink weights toward zero without usually making them exactly zero?

- **A.** Because it is applied only after training completes
- **B.** Because its penalty gradient shrinks proportionally to the weight's own value
- **C.** Because it penalizes only the largest weight in the network
- **D.** Because it replaces the loss function entirely`

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The L2 gradient is 2λw, so the pull weakens as the weight gets small and never quite reaches zero.

</details>

#### 3.2-Q6

*Source: [Quiz 10 Q6](../../DL/quizzes/Quiz_10_L1_Regularization.md)*

A model needs both automatic feature selection AND stable coefficients when predictors are highly correlated. Which regularization choice best balances these goals, and why?

- **A.** Pure L1 only, since it always outperforms every other method regardless of correlation
- **B.** Pure L2 only, since it can zero out irrelevant features
- **C.** No regularization, since correlated features cancel out naturally
- **D.** Elastic Net, since it combines L1's sparsity with L2's ability to share weight across correlated features

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Elastic Net = L1 (sparsity) + L2 (stability with correlated features).

</details>

### 3.2 · Coding questions

#### 3.2-C1: What Does Weight Decay Actually Do? (It Shrinks the Weights)

*Source: [Lab 08 Q2](../../DL/assignments/Lab_08_AdamW_Double_Descent_Regularization_Methods_L1_Reg.md), [Lab 09 Q2](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/3supsqtgrlus/

Weight decay — also called **L2 regularization** — is one of the standard cures for overfitting. It works by **penalizing large weights**: at every optimizer step it pulls each weight a little toward zero, so the network can't grow the big, spiky weights it would need to memorize the training set. The name "decay" is literal — the weights end up *smaller*.

In this task you will demonstrate that mechanism directly, using `torch` and `torch.optim`, without training a full network. A harness drives **two identical parameter tensors** with the **same** sequence of gradients: one through an optimizer with **no** weight decay, the other through an optimizer with a **strong** weight decay. Because everything else is identical, any difference in the final weights is caused by weight decay alone — and the decayed tensor must have a strictly smaller L2 norm.

Complete the function `make_optimizers` so it returns a tuple `(opt_no_decay, opt_decay)`:

- `opt_no_decay` = `optim.SGD(params_no_decay, lr=lr, weight_decay=0.0)`
- `opt_decay` = `optim.SGD(params_decay, lr=lr, weight_decay=weight_decay)`

The function signature is:

```
def make_optimizers(params_no_decay, params_decay, lr, weight_decay):
    ...
    return opt_no_decay, opt_decay
```

The hidden tests run the experiment and check that the no-decay optimizer is plain SGD (result equals `w0 - lr*sum(grads)`), that the decayed optimizer follows the L2 update `w ← w - lr*(grad + weight_decay*w)`, that both optimizers report the correct `weight_decay`, and — the headline — that the decayed weights come out with a **smaller** total norm. The grader uses **different** `lr`, `weight_decay`, seed, and step count than the visible defaults, so hard-coding the printed numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

#### 3.2-C2: Overfitting Network with L2 Regularization (weight_decay) in Deep Learning

*Source: [Lab 08 Q3](../../DL/assignments/Lab_08_AdamW_Double_Descent_Regularization_Methods_L1_Reg.md), [Lab 09 Q9](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** L1 Regularization

**Original link:** https://my.newtonschool.co/playground/newton-box/kobvunobepeu/

A small PyTorch network `MyNN` is trained on a toy 3-class dataset: every row has 10 numeric features, there are only **200 training rows** and **1000 test rows**, and **20% of the training labels are wrong** (the test labels are all correct). Because 1 in 5 training labels is wrong, a model that learns the real pattern can only reach about **80% train accuracy**. Without regularization this network reaches **almost 100% train accuracy** while its **test accuracy is stuck near 70%** — it has memorized the wrong labels. That is overfitting.

One of the simplest fixes is **L2 regularization**, which adds a penalty for large weights to the loss:

```
Loss = CrossEntropy + (λ / 2) * sum(w^2)
```

In PyTorch you do not write this penalty yourself. Passing `weight_decay=λ` to `torch.optim.SGD` makes every update step become `w ← w - lr * (grad + λ * w)`, which pulls each weight a little toward zero so the network cannot grow the large weights it needs to memorize noise. `weight_decay` is a knob: too small and nothing changes, too large and the model underfits.

The notebook already generates the data, builds the `DataLoader`s, defines `MyNN`, and provides an `evaluate()` helper. Most of the training loop is written for you too.

**Task:** Complete the function `train_model(weight_decay)` using `torch` and `torch.optim` by filling in the 5 missing lines marked `TODO`:

1. Create the optimizer with `optim.SGD` over `model.parameters()`, using `lr=learning_rate` and L2 regularization switched on through the function's `weight_decay` argument.
2. Put the model in training mode at the start of every epoch with `model.train()`.
3. Clear the old gradients with `optimizer.zero_grad()`.
4. Backpropagate the loss with `loss.backward()`.
5. Update the weights with `optimizer.step()`.

The function signature is:

```
def train_model(weight_decay):
    ...
    return model, optimizer, history
```

Each `TODO` in the editable cell has a hint comment under it. A locked cell then calls your function twice — `train_model(0.0)` as the baseline and `train_model(weight_decay)` with L2 switched on — and prints the train accuracy, test accuracy, train–test gap, and total weight size of both runs, each averaged over the last 10 epochs. With L2, train accuracy should drop toward 80%, the gap should shrink, test accuracy should rise, and the weights should get much smaller.

The hidden tests check that the optimizer is SGD with the correct learning rate and `weight_decay`, that `model.train()` is called every epoch, that the baseline really trains, and that switching on L2 **shrinks the weights**, **shrinks the train–test gap**, and **improves test accuracy**. The grader uses **different** `weight_decay`, learning rate, epoch count, and seeds than the visible defaults, so hard-coding numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.


---

## 3.3 Dropout & batch norm

### 3.3 · Objective questions

#### 3.3-Q1

*Source: [Mid Sem quiz Q10](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 2 XP*

What does applying dropout during training involve?

- **A.** Randomly deactivating a subset of neurons on each training pass
- **B.** Permanently removing a fraction of the weights
- **C.** Reducing the learning rate at fixed intervals
- **D.** Removing outlier data points before training

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Dropout works by randomly zeroing out a fraction of neurons/activations on each forward pass during training, forcing the network not to rely on any single path.

</details>

#### 3.3-Q2

*Source: [Mid Sem quiz Q13](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

During normal inference, which statistics does Batch Normalization typically use?

- **A.** Mean and variance calculated from each prediction batch
- **B.** Running mean and variance collected during model training
- **C.** Fixed mean and variance selected before model training
- **D.** Mean and variance calculated from the final model output

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** During normal inference, Batch Normalization typically uses running estimates of the mean and variance collected during training.

</details>

#### 3.3-Q3

*Source: [Mid Sem quiz Q30](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 6 XP*

The following code shows an evaluation loop for a trained custom PyTorch model containing `nn.Dropout` and `nn.BatchNorm2d` layers. The team wrote the following code to compute test loss:  

"""  
import torch  

def evaluate_model(model, test_loader, criterion):  
# Set evaluation mode  
model.eval()  

total_loss = 0.0  
for inputs, labels in test_loader:  
# Forward pass  
outputs = model(inputs)  
loss = criterion(outputs, labels)  
total_loss += loss.item()  

return total_loss / len(test_loader)  
"""

Evaluate this evaluation function. What is the main issue with this implementation, and how will it affect execution?

- **A.** model.eval() disables gradient tracking, so calling loss.item() will raise a RuntimeError because the gradient history was not calculated.
- **B.** The code unnecessarily tracks gradient history, leading to high memory consumption and slower execution during inference.
- **C.** model.eval() freezes model weights, but nn.BatchNorm2d will still continue to compute and update its running mean and variance statistics on the test data.
- **D.** model.eval() only affects top-level layers; child sub-modules like nn.Dropout inside custom sub-networks will remain in training mode unless .eval() is called on them individually.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Calling model.eval() changes the behavior of layers like nn.Dropout (deactivates dropping) and nn.BatchNorm2d (uses stored running stats instead of batch stats). However, model.eval() does NOT stop PyTorch from tracking gradients or building the autograd computation graph. To disable gradient computation and save memory/GPU VRAM during evaluation, you must wrap the loop in with torch.no_grad(): or torch.inference_mode()

</details>

#### 3.3-Q4

*Source: [Quiz 09 Q3](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md), [Lab Quiz 10 Q2](../../DL/quizzes/Lab_Quiz_10_AdamW.md)*

In PyTorch, what is the effect of calling model.eval() before running inference on a network that contains nn.Dropout and nn.BatchNorm1d layers?

- **A.** It freezes all weights so no gradients are computed during inference
- **B.** Dropout is turned off (no units are dropped) and BatchNorm uses its running statistics instead of batch statistics
- **C.** It permanently removes the Dropout and BatchNorm layers from the model
- **D.** It has no effect unless you also wrap the code in torch.no_grad()

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Dropout off; BatchNorm switches to its running statistics.

</details>

#### 3.3-Q5

*Source: [Quiz 09 Q4](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md), [Lab Quiz 10 Q4](../../DL/quizzes/Lab_Quiz_10_AdamW.md)*

Where is nn.Dropout(0.3) typically placed in a feed-forward block, and what does the 0.3 mean?

- **A.** Before the Linear layer; 0.3 means 30% of the weights are permanently deleted
- **B.** After the activation (e.g. ReLU); 0.3 is the probability that each activation is set to zero during training
- **C.** After the output layer; 0.3 is the fraction of the learning rate applied to dropped units
- **D.** Only during evaluation; 0.3 scales the test accuracy by 30%

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** After the activation; p = 0.3 is the probability of zeroing each activation in training.

</details>

#### 3.3-Q6

*Source: [Quiz 09 Q6](../../DL/quizzes/Quiz_09_Regularization_Techniques_in_Neural_Networks.md), [Lab Quiz 10 Q5](../../DL/quizzes/Lab_Quiz_10_AdamW.md)*

A network with nn.BatchNorm1d layers is trained, then evaluated with model.eval(). During evaluation, which statistics does BatchNorm use to normalize activations?

- **A.** The mean and variance of the current evaluation batch
- **B.** The running (moving-average) mean and variance accumulated during training
- **C.** Fixed values of 0 and 1, ignoring the data entirely
- **D.** The mean and variance of the entire training set, recomputed at eval time

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The running mean and variance collected during training.

</details>

#### 3.3-Q7

*Source: [Quiz 10 Q2](../../DL/quizzes/Quiz_10_L1_Regularization.md)*

What does Batch Normalization do to the inputs of a layer during training, and what is its primary practical benefit?

- **A.** It normalizes each mini-batch's activations to have roughly zero mean and unit variance (then applies a learnable scale and shift), which stabilizes and speeds up training by reducing sensitivity to initialization and internal covariate shift
- **B.** It removes the need for any weight initialization scheme entirely
- **C.** It replaces the loss function with a normalized version
- **D.** It only operates at inference time and has no effect during training

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Normalise each mini-batch to zero mean and unit variance, then apply learnable scale and shift.

</details>

#### 3.3-Q8

*Source: [Quiz 10 Q4](../../DL/quizzes/Quiz_10_L1_Regularization.md)*

During inference (test time), how is dropout typically handled to keep expected activation magnitudes consistent with training?

- **A.** All weights are multiplied by zero
- **B.** Dropout is turned off and activations are scaled by the keep probability (or scaled during training via inverted dropout)
- **C.** Dropout continues to randomly zero units exactly as in training
- **D.** The network is retrained from scratch without hidden layers

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Dropout is off at test time; the scaling is done either at test time or (inverted dropout) by 1/keep_prob in training.

</details>

#### 3.3-Q9

*Source: [Quiz 10 Q5](../../DL/quizzes/Quiz_10_L1_Regularization.md)*

Why can batch normalization allow the use of higher learning rates during training?

- **A.** It removes the need for any activation function
- **B.** It permanently fixes all weights after the first epoch
- **C.** It normalizes layer inputs to stable mean and variance, reducing internal covariate shift and smoothing the loss landscape
- **D.** It converts the network into a linear model

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Stable layer inputs and a smoother loss surface allow bigger steps.

</details>

#### 3.3-Q10

*Source: [Lab Quiz 11 Q5](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

What does `nn.Dropout(p=0.4)` do in a neural network?

- **A.** Permanently removes 40% of the network's weights to shrink the model
- **B.** Randomly zeroes 40% of activations during training only, to reduce overfitting
- **C.** Reduces the learning rate by 40% each epoch
- **D.** Drops 40% of the training samples from each batch

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Zeroes 40% of activations, in training only.

</details>

#### 3.3-Q11

*Source: [Lab Quiz 11 Q6](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In a parameterized PyTorch network, each hidden block is defined as `Linear` → `BatchNorm1d` → `ReLU` → `Dropout`. What is the main purpose of including `Dropout` in this block?

- **A.** It speeds up matrix multiplication by removing neurons permanently from the network.
- **B.** It normalizes activations to zero mean and unit variance within each mini-batch.
- **C.** It randomly zeros a fraction of activations during training to reduce overfitting (regularization).
- **D.** It guarantees the network converges to the global minimum of the loss.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Dropout is the regulariser in the block; normalising is BatchNorm's job.

</details>

#### 3.3-Q12

*Source: [Lab Quiz 12 Q5](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A CNN contains both Dropout and Batch Normalization with default settings. A student evaluates it using torch.no_grad() but forgets to call model.eval() after training. What happens?

- **A.** Dropout becomes inactive, but Batch Normalization uses batch statistics.
- **B.** Dropout stays active, but Batch Normalization uses running statistics.
- **C.** Dropout stays active, and Batch Normalization uses batch statistics.
- **D.** Dropout becomes inactive, and Batch Normalization uses running statistics.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** no_grad() does not change the mode, so the model is still in train mode: dropout active, BN on batch statistics.

</details>

#### 3.3-Q13

*Source: [Lab Quiz 12 Q14](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A CNN with Dropout and default Batch Normalization is evaluated after every training epoch using model.eval(). Before the next epoch, the training function calls model.train(). Why is this necessary?

- **A.** It reinitializes the learned weights before the next backward pass.
- **B.** It restores Dropout and Batch Normalization to training behaviour.
- **C.** It clears stored gradients before the first batch of the next epoch.
- **D.** It moves model parameters back to the device used for training.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** train() turns Dropout and BatchNorm's training behaviour back on.

</details>

#### 3.3-Q14

*Source: [Lab Quiz 12 Q18](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

During training, nn.BatchNorm2d(64) receives a tensor with shape (32, 64, 8, 8). How are the mean and variance used for normalization calculated?

- **A.** One pair per image, using all its channels and spatial positions.
- **B.** One pair per spatial position, using all images and channels.
- **C.** One pair per channel, using all images and spatial positions.
- **D.** One pair for the tensor, using all images, channels and positions.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** BatchNorm2d keeps one mean/variance per channel, computed over (N, H, W).

</details>

### 3.3 · Coding questions

#### 3.3-C1: Assemble a Regularized MLP Block (BatchNorm + Dropout + Weight Decay)

*Source: [Lab 08 Q1](../../DL/assignments/Lab_08_AdamW_Double_Descent_Regularization_Methods_L1_Reg.md), [Lab 09 Q1](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/z48xpjwjypcn/

A colleague's Fashion-MNIST classifier scores about **98% on the training set but only 89% on the test set** — a textbook case of overfitting: the network *memorized* the training data instead of learning to generalize. The three standard tools to close that train–test gap are **Batch Normalization**, **Dropout**, and **weight decay (L2 regularization)**. This task is about wiring all three in *correctly* — the precise, error-prone step the fix depends on.

Complete the function `build_regularized` so that it returns a tuple `(model, optimizer)`, built with `torch`, `torch.nn`, and `torch.optim`.

The `model` must be an `nn.Sequential` for a two-hidden-layer MLP. Insert a `nn.BatchNorm1d` after **each** hidden `nn.Linear`, and a `nn.Dropout(p)` after **each** `nn.ReLU`, in exactly this order:

```
Linear(num_features, hidden1) -> BatchNorm1d(hidden1) -> ReLU -> Dropout(p)
Linear(hidden1, hidden2)      -> BatchNorm1d(hidden2) -> ReLU -> Dropout(p)
Linear(hidden2, num_classes)
```

The `optimizer` must be `torch.optim.SGD` over `model.parameters()`, using the given `lr` and with **`weight_decay` switched on** (this is the L2 term).

The function signature is:

```
def build_regularized(num_features, hidden1, hidden2, num_classes, p, lr, weight_decay):
    ...
    return model, optimizer
```

The hidden tests introspect and exercise your returned objects: they check the exact layer order, the `Linear` input/output sizes, the dropout probability, that `weight_decay` genuinely shrinks the weights on a step, and that `Dropout` behaves correctly in `train()` vs `eval()`. The grader runs your code with **different** `num_features`, `p`, `lr`, and `weight_decay` values than the visible defaults, so hard-coding shapes or numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

#### 3.3-C2: Dropout and BatchNorm: Train Mode vs Eval Mode

*Source: [Lab 13 Q2](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/2vg2u4dm2anc/

A tea estate grades batches of tea as **0, 1 or 2** from 8 raw sensor readings. Build a small network with **BatchNorm** and **Dropout**, train it, and predict with it. Both layers behave differently during training and during prediction.

**Key idea:**

- `Dropout(p)` in training mode zeroes each unit with probability `p` and scales the units it keeps by `1 / (1 - p)`. In evaluation mode it does nothing.
- `BatchNorm1d` in training mode normalises with the batch's statistics and updates its running statistics. In evaluation mode it uses the saved statistics and changes nothing.
- So: `model.train()` before learning, `model.eval()` + `torch.no_grad()` before predicting.

**Given:** `X_train_t` (shape `[n, 8]`), `y_train_t` (class ids), `HIDDEN`, `P_DROP`. `torch` and `nn` are already imported.

**Your task** (workbench cell):

1. `dropout_scale(p)` → the factor Dropout applies to kept units. `expected_kept(n_units, p)` → the average number of units that survive.
2. `MyNN(num_features, hidden, p_drop)`: `self.model` is one `nn.Sequential` with Linear(num_features → hidden), BatchNorm1d, ReLU, Dropout(p_drop), Linear(hidden → 3). `forward` returns its output.
3. `train_steps(model, X, y, steps, lr)` → list of `steps` losses (plain floats), one full-batch update per step, in training mode.
4. `predict(model, X)` → the predicted class per row, in evaluation mode, without a graph.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Linear(in_features, out_features)`
- `nn.BatchNorm1d(num_units)`
- `nn.BatchNorm2d(num_channels)`
- `nn.ReLU()`
- `nn.Dropout(p_drop)`
- `nn.Sequential(layer1, layer2, ...)`
- `model.train()`, `model.eval()`
- `with torch.no_grad():`
- `optimizer.zero_grad()`, `loss = criterion(model(X), y)`, `loss.backward()`, `optimizer.step()`
- Predicted class per row: `scores.argmax(dim=1)`
- Probabilities per row: `torch.softmax(scores, dim=1)`
- Tensor → Python number: `loss.item()`

**Example:**

```
Input:  dropout_scale(0.5), expected_kept(100, 0.5)
Output: 2.0, 50.0
Explanation: half the units are dropped on average; the survivors are doubled,
             so the expected total stays the same.
```

**Important:** your code will be tested with hidden values for the number of rows, hidden units, dropout probability and seed.

Edit only the workbench cell and don't rename the class or the functions.


---

## 3.4 Early stopping & initialisation

### 3.4 · Objective questions

#### 3.4-Q1

*Source: [Mid Sem quiz Q5](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 2 XP*

What is the primary purpose of early stopping during neural network training?

- **A.** To halt training once a monitored validation metric stops improving, reducing overfitting
- **B.** To halt training once the training loss reaches exactly zero
- **C.** To halt training after a fixed number of epochs regardless of performance
- **D.** To halt training the first time the learning rate is reduced

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Early stopping tracks a validation metric and halts training -- usually restoring the best-seen checkpoint -- once that metric stops improving, which helps prevent the model from continuing to fit noise in the training data at the expense of generalization. It is not tied to reaching zero training loss, a fixed epoch count, or a learning-rate event.

</details>

#### 3.4-Q2

*Source: [Mid Sem quiz Q15](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A multilayer neural network is initialized such that every neuron within a hidden layer has the same non-zero weight values and the same bias. The training data contain diverse input patterns, and the optimizer updates parameters normally.

Which statement best explains why this initialization can still prevent the hidden neurons from learning diverse features?

- **A.** Neurons with identical initial parameters process the same inputs similarly and receive matching gradient updates, so their parameters remain synchronized during training.
- **B.** Neurons with identical initial parameters process different samples independently, but the optimizer gradually forces their parameters toward a common solution
- **C.** Neurons with identical initial parameters initially behave similarly, but differences in training samples are sufficient to make their gradient updates become independent.
- **D.** Neurons with identical initial parameters receive similar activations, but nonlinear activation functions automatically create enough variation to break the symmetry

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** If neurons in the same layer begin with identical weights and biases, they compute the same transformation of the input. During backpropagation, they also receive the same gradient information, so their parameters are updated in the same way.
Therefore, the neurons remain symmetric and learn essentially the same feature instead of different features. This is why random initialization is generally used to break symmetry.

</details>

#### 3.4-Q3

*Source: [Mid Sem quiz Q16](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

Why are different neurons normally initialized with different random weights?

- **A.** To make all neurons begin with identical output values
- **B.** To remove the need for nonlinear activation functions
- **C.** To guarantee the initial training loss is zero
- **D.** To let different neurons learn different feature representations

<details><summary>Answer (from the portal)</summary>

**Correct answer:** D

**Explanation:** Different random weights break symmetry, allowing different neurons to learn different feature representations.

</details>

#### 3.4-Q4

*Source: [Mid Sem quiz Q17](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

Why does He initialization use a larger weight variance than Xavier initialization for ReLU layers?

- **A.** ReLU doubles the magnitude of every positive activation value.
- **B.** ReLU discards negative activations, which reduces signal variance.
- **C.** ReLU requires positive biases to maintain nonzero gradients.
- **D.** ReLU normalizes each activation using the batch variance.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** ReLU sets negative pre-activations to zero, causing some signal loss. He initialization uses a larger variance to compensate for this effect.

</details>

#### 3.4-Q5

*Source: [Mid Sem quiz Q18](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

In a deep neural network using tanh activations, Xavier initialization chooses the initial weight scale based on the number of inputs and outputs of a layer. Which statement best explains the purpose of this choice?

- **A.** It helps keep the variance of activations and gradients reasonably stable across layers, reducing the risk of vanishing or exploding signals.
- **B.** It forces all neurons in a layer to begin with nearly identical outputs, reducing random fluctuations during the first few training steps.
- **C.** It increases the magnitude of weights in deeper layers so that weak gradients can be amplified as they move backward through the network
- **D.** It ensures that each layer receives zero-mean activations regardless of the input distribution, removing the need for normalization methods.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Xavier initialization selects the weight variance so that the scale of signals is not drastically amplified or reduced as they pass through successive layers. This helps both forward activations and backward gradients remain in a useful range, especially with activations such as tanh or sigmoid-like functions.
Bloom’s Level: Understand — the student must explain the purpose of Xavier initialization rather than calculate the initialization values.

</details>

#### 3.4-Q6

*Source: [Quiz 11 Q1](../../DL/quizzes/Quiz_11_Early_Stopping.md)*

In early stopping, what is monitored to decide when to halt training?

- **A.** The number of layers in the network
- **B.** The size of the training dataset
- **C.** The learning rate value only
- **D.** Validation loss (or another validation metric), stopping when it stops improving

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Validation loss (or metric); stop when it stops improving for `patience` epochs.

</details>

#### 3.4-Q7

*Source: [Quiz 11 Q2](../../DL/quizzes/Quiz_11_Early_Stopping.md)*

If all the weights in a neural network layer are initialized to exactly zero, what problem occurs during training?

- **A.** Training becomes extremely fast since gradients are trivial to compute
- **B.** All neurons in that layer receive identical gradients and update identically, so they stay symmetric and the network fails to learn diverse features (the symmetry problem)
- **C.** The network immediately achieves the global minimum
- **D.** Zero initialization only affects the bias term, not the weights

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Identical weights get identical gradients, so the neurons never become different (symmetry problem).

</details>

#### 3.4-Q8

*Source: [Quiz 11 Q3](../../DL/quizzes/Quiz_11_Early_Stopping.md)*

Why is small random initialization (e.g., drawing weights from a small Gaussian) generally preferred over zero initialization, yet still risky if the scale is not chosen carefully?

- **A.** Random initialization breaks symmetry between neurons, but if the values are too large or too small, it can still cause vanishing or exploding activations/gradients in deep networks
- **B.** Random initialization guarantees the loss will always converge to zero
- **C.** Random initialization removes the need for any activation function
- **D.** Random initialization only matters for convolutional layers, not fully connected ones

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Random values break symmetry, but the wrong scale still makes signals vanish or explode.

</details>

#### 3.4-Q9

*Source: [Quiz 11 Q4](../../DL/quizzes/Quiz_11_Early_Stopping.md)*

Xavier (Glorot) initialization sets the variance of weights based on both the number of input units (fan-in) and output units (fan-out) of a layer. What problem was this specifically designed to solve, and for which activation functions is it best suited?

- **A.** It was designed to keep the variance of activations and gradients roughly constant across layers, and works best with saturating activations like sigmoid or tanh
- **B.** It was designed exclusively for ReLU networks and ignores fan-out entirely
- **C.** It was designed to eliminate the need for backpropagation
- **D.** It sets all weights to the same fixed value regardless of layer size

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Xavier keeps activation and gradient variance steady across layers; it suits sigmoid/tanh.

</details>

#### 3.4-Q10

*Source: [Quiz 11 Q5](../../DL/quizzes/Quiz_11_Early_Stopping.md)*

He initialization scales weight variance as 2/fan_in rather than the Xavier formula. Why was this modification necessary specifically for ReLU-based networks?

- **A.** ReLU has no effect on variance, so He initialization is mathematically identical to Xavier for any activation
- **B.** ReLU zeroes out roughly half of its inputs (all negative values), which halves the variance of the output compared to a linear layer; He initialization compensates by doubling the variance factor to keep signal variance stable across layers
- **C.** He initialization was designed only for recurrent networks, not feedforward or convolutional ones
- **D.** He initialization removes the need for a fan-in term entirely

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** ReLU zeroes about half the inputs and halves the variance, so He uses 2/fan_in to compensate.

</details>

### 3.4 · Coding questions

#### 3.4-C1: Early Stopping with a Best-Weights Checkpoint

*Source: [Lab 13 Q4](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/b2d7vw7jbxnx/

A bank trains a large network to predict **loan default** on a small, noisy training set. After a few epochs the network starts memorising the wrong labels: training loss keeps falling while validation loss climbs back up. **Early stopping** watches the validation loss, stops when it has not improved for `patience` epochs, and gives back the weights from the **best** epoch.

**Key idea:**

- An epoch *improves* when its validation loss is strictly lower than the best so far. Each epoch without improvement adds 1 to a wait counter, and an improvement resets it to 0.
- Stop right after the counter reaches `patience`.
- `model.state_dict()` returns *references* to the live weights, which keep changing as training continues. A snapshot must be a **copy**.

**Given:** `build_model()`, `train_one_epoch(model, optimizer)`, `val_loss(model)` (returns a float), `MAX_EPOCHS`, `PATIENCE`. `torch`, `nn` and `copy` are already imported.

**Your task** (workbench cell):

1. `best_epoch(val_losses)` → the epoch number (counting from 1) with the lowest loss. On a tie, the earliest one.
2. `stop_epoch(val_losses, patience)` → how many epochs run under the rule above (all of them if it never triggers).
3. `train_with_early_stopping(model, max_epochs, patience)` → `history` (validation loss per epoch that ran, plain floats)

   - At every new best: remember the loss and a snapshot of the weights, and reset the wait.
   - Otherwise wait one more epoch; leave the loop when the wait reaches `patience`.
   - After the loop, load the best weights back into `model`.

**Syntax toolbox** (not in order; some are decoys):

- Lowest value and its position: `min(values)`, `values.index(v)`
- Epoch numbers from 1: `for epoch, loss in enumerate(values, start=1):`
- Live weights (references): `model.state_dict()`
- Independent copy: `copy.deepcopy(model.state_dict())`
- Restore weights: `model.load_state_dict(best_state)`
- Leave a loop: `break`
- Skip to the next epoch: `continue`

**Example:**

```
Input:  val_losses = [5, 4, 4, 3, 3.5, 3.6, 3.7, 2], patience = 2
Output: best_epoch = 8, stop_epoch = 6
Explanation: the best is 3 at epoch 4; epochs 5 and 6 do not improve, so training stops after
             epoch 6 and never sees the 2 at epoch 8. With patience = 3 it would also stop (after epoch 7).
```

**Important:** your code will be tested with hidden values for the dataset sizes, max epochs, patience, seed and loss sequences.

Edit only the workbench cell and don't rename the functions.


---

## 3.5 Hyperparameter tuning (Optuna) & data splits

### 3.5 · Objective questions

#### 3.5-Q1

*Source: [Lab Quiz 11 Q1](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

When using Optuna to optimize a model, what is the role of the *objective function*?

- **A.** It defines the neural network architecture and returns the trained model object.
- **B.** It receives a `trial`, suggests hyperparameters, trains/evaluates a model, and returns a score for Optuna to optimize.
- **C.** It permanently fixes the hyperparameters so every trial uses identical settings.
- **D.** It only logs results to disk and has no effect on which hyperparameters are tried next.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The objective takes a trial, suggests hyperparameters, trains/evaluates and returns the score.

</details>

#### 3.5-Q2

*Source: [Lab Quiz 11 Q4](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In deep learning, what is the key difference between a model's *parameters* and its *hyperparameters*?

- **A.** Parameters are set manually before training; hyperparameters are learned from data during training.
- **B.** Parameters are learned from data during training; hyperparameters are chosen before training and are not learned by the model.
- **C.** Parameters and hyperparameters are the same thing, just named differently by different frameworks.
- **D.** Hyperparameters are the weights and biases; parameters are settings like learning rate and batch size.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Parameters are learned; hyperparameters are chosen before training.

</details>

#### 3.5-Q3

*Source: [Lab Quiz 11 Q7](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In an Optuna objective, `batch_size` is defined with `trial.suggest_categorical("batch_size", [16, 32, 64, 128])` and the `DataLoader` is created inside the objective function rather than once beforehand. Why?

- **A.** `DataLoader` objects cannot be reused across function calls in Python.
- **B.** Because `batch_size` is a tuned hyperparameter, the `DataLoader` must be rebuilt each trial to use the batch size that trial selected.
- **C.** Creating the `DataLoader` inside the objective disables shuffling automatically.
- **D.** It forces every trial to use the same batch size for fair comparison.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The batch size is tuned, so the DataLoader has to be rebuilt per trial.

</details>

#### 3.5-Q4

*Source: [Lab Quiz 11 Q13](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

When tuning a learning rate over the range 1e-5 to 1e-1 in Optuna, why is `suggest_float("learning_rate", 1e-5, 1e-1, log=True)` preferred over linear sampling?

- **A.** Log-scale sampling is required whenever the lower bound is a negative number.
- **B.** It forces Optuna to try only round numbers like 0.1, 0.01, and 0.001.
- **C.** The learning rate spans several orders of magnitude, so log-scale spends the search budget evenly across scales instead of clustering near the upper bound.
- **D.** Log sampling makes training deterministic and removes the need to set a random seed.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Learning rates span orders of magnitude; a log scale samples each decade evenly.

</details>

#### 3.5-Q5

*Source: [Lab Quiz 11 Q14](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In an Optuna study created with `optuna.create_study(direction='maximize')` and evaluated on classification accuracy, which statement is correct?

- **A.** The study will try to find hyperparameters that *minimize* accuracy, since Optuna always minimizes internally.
- **B.** `direction='maximize'` is appropriate here; if you were optimizing a loss value instead, you would use `direction='minimize'`.
- **C.** The direction argument only affects logging and has no impact on which trials are considered best.
- **D.** You must return the negative of accuracy from the objective function for maximization to work.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Maximise accuracy, minimise loss.

</details>

#### 3.5-Q6

*Source: [Lab Quiz 11 Q15](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

When building a data pipeline in PyTorch, why is scaling features (e.g., dividing pixel values by 255) applied *after* the train/test split rather than before?

- **A.** Scaling before the split makes the code run slower.
- **B.** It prevents information from the test set from leaking into the training process, keeping evaluation honest.
- **C.** PyTorch `DataLoader` objects cannot handle unscaled data.
- **D.** Scaling before the split changes the number of samples in each set.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Fitting any preprocessing after the split keeps test information out of training (no leakage).

</details>

#### 3.5-Q7

*Source: [Lab Quiz 11 Q18](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

A student tunes the optimizer inside an Optuna objective but writes `optim.Adam(model.parameters(), lr=learning_rate)` without assigning it to a variable, while an `optimizer` variable from earlier code still exists. What is the likely consequence?

- **A.** Training crashes immediately with a `NameError` because no optimizer is defined.
- **B.** The newly created optimizer is discarded; training silently uses the pre-existing `optimizer`, so the tuned learning rate and optimizer choice have no effect even though results still look plausible.
- **C.** PyTorch automatically detects and uses the most recently created optimizer object.
- **D.** Both optimizers are used together, averaging their weight updates.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The new optimizer is thrown away and the old one is silently used, so the tuning has no effect.

</details>

#### 3.5-Q8

*Source: [Lab Quiz 11 Q20](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

Why does Optuna's default TPE (Tree-structured Parzen Estimator) sampler typically find good hyperparameters more efficiently than grid search or random search for the same number of trials?

- **A.** TPE evaluates every possible combination in the search space exhaustively.
- **B.** TPE uses results from previous trials to build a probabilistic model and focuses future trials on promising regions of the search space.
- **C.** TPE ignores previous trial results and samples purely at random, which happens to be faster.
- **D.** TPE only works when all hyperparameters are categorical.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** TPE models earlier results and samples more from promising regions.

</details>

#### 3.5-Q9

*Source: [Lab Quiz 12 Q3](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

An Optuna objective trains a CNN and returns its validation accuracy: study = optuna.create_study(direction="maximize") study.optimize(objective, n_trials=50) What does n_trials=50 mean?

- **A.** Train one CNN for exactly 50 epochs.
- **B.** Evaluate each CNN on exactly 50 validation batches.
- **C.** Run the objective 50 times with sampled hyperparameter configurations.
- **D.** Train 50 CNNs simultaneously with identical hyperparameter configurations.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** 50 trials = 50 runs of the objective, each with its own sampled hyperparameters.

</details>

#### 3.5-Q10

*Source: [Lab Quiz 12 Q6](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A dataset is split into training and test sets. Optuna repeatedly evaluates models on the test set and uses those scores to select the best hyperparameters. Which change would make the final performance estimate more reliable?

- **A.** Select hyperparameters using training accuracy and report that same accuracy.
- **B.** Shuffle the test set before every trial and retain its highest accuracy.
- **C.** Increase the number of trials and average the five highest test accuracies.
- **D.** Tune on a validation set and evaluate the selected model on an untouched test set.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Tune on validation; keep the test set untouched for the final number.

</details>

#### 3.5-Q11

*Source: [Lab Quiz 12 Q9](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A 50,000-image training set is split into 40,000 training and 10,000 validation images. An independent test set contains 10,000 images. Tuning uses fixed subsets of 12,000 training and 3,000 validation images. Which allocation correctly describes tuning?

- **A.** Use 12,000 images to update weights and 3,000 test images to rank trials.
- **B.** Use 3,000 images to update weights and 12,000 training images to rank trials.
- **C.** Use all 15,000 subset images to update weights and rank trials on training accuracy.
- **D.** Use 12,000 images to update weights and 3,000 validation images to rank trials.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Train on the 12,000 training images, rank trials on the 3,000 validation images.

</details>

#### 3.5-Q12

*Source: [Lab Quiz 12 Q15](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A learning rate is searched using trial.suggest_float("learning_rate", 1e-4, 3e-2, log=True). What does log=True specify?

- **A.** The learning rate is reduced logarithmically after every training epoch.
- **B.** Only powers of ten within the specified search interval can be selected.
- **C.** The selected value is a logarithm that must be exponentiated before use.
- **D.** The search uses logarithmic spacing and returns an actual learning rate.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Sampling is uniform in log space; the returned value is a real learning rate.

</details>

#### 3.5-Q13

*Source: [Lab Quiz 12 Q16](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

After tuning on a 12,000-image training subset, a fresh CNN is created using study.best_params and trained on the full 40,000-image training split. Which statement correctly describes the transfer from tuning to final training?

- **A.** The best trial's learned weights are copied, while its hyperparameters are discarded.
- **B.** The selected hyperparameters are reused, while the new CNN learns fresh weights.
- **C.** The best trial's optimizer state is copied, while all selected settings are resampled.
- **D.** The new CNN keeps the subset-trained weights and learns only from validation data.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Only the hyperparameters carry over; the weights are trained fresh.

</details>

#### 3.5-Q14

*Source: [Lab Quiz 12 Q17](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

An Optuna objective creates a fresh CNN and optimizer inside every trial. A student instead creates them once outside the objective and reuses them across trials. What is the main problem?

- **A.** Later scores depend on earlier training, confounding hyperparameter comparisons.
- **B.** Later trials cannot generate predictions because the model already has weights.
- **C.** Validation batches automatically become training batches after the first trial.
- **D.** Each optimizer update resets the hyperparameters selected by the current trial.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Later trials would start from earlier trials' weights, so the comparison is unfair.

</details>

#### 3.5-Q15

*Source: [Lab Quiz 12 Q19](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

An Optuna trial allows two training epochs with epoch indices 0 and 1. It reports validation accuracy and checks pruning only after each epoch. The pruner has n_warmup_steps=1. Assuming the startup-trial requirement is met, what is the earliest point at which this trial can be pruned?

- **A.** Before the first epoch, based on the sampled learning rate.
- **B.** After epoch index 0, before the second epoch starts.
- **C.** After epoch index 1, once both scheduled epochs have run.
- **D.** Only after returning the final accuracy to the study.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Optuna skips pruning while step < n_warmup_steps, so step 0 is protected and the first possible prune is after the report at step 1.

</details>

#### 3.5-Q16

*Source: [Lab Quiz 12 Q20](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

An Optuna study uses MedianPruner(), but its objective reports accuracy only by returning it after training finishes. No intermediate results or pruning checks are included. What happens?

- **A.** The pruner stops trials automatically when training loss increases.
- **B.** Trials finish their training because no intermediate pruning checks occur.
- **C.** The pruner stops half the trials after comparing their final accuracies.
- **D.** Trials stop whenever their accuracy falls below the best completed trial.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Without trial.report() and trial.should_prune() the pruner never gets a chance, so every trial runs to the end.

</details>

### 3.5 · Coding questions

#### 3.5-C1: Build the Optimizer Optuna Actually Tuned

*Source: [Lab 09 Q4](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Normalization & Initialization

**Original link:** https://my.newtonschool.co/playground/newton-box/c0y6fei8gokd/

When you tune a neural network with **Optuna**, the objective function suggests a fresh set of hyperparameters on every trial and must actually *use* them. A notorious, near-invisible bug is forgetting to **assign** the optimizer: writing `optim.Adam(...)` instead of `optimizer = optim.Adam(...)`. The optimizer object is built and thrown away, training silently falls back to whatever `optimizer` already existed, and the tuned optimizer, learning rate, and weight decay never take effect — yet the accuracy numbers still look plausible.

In this task you fix that at the source. Complete the function `build_optimizer` using `torch` and `torch.optim` so it constructs the **correct** optimizer from the tuned hyperparameters and **returns** it:

- `optimizer_name == "Adam"` → `optim.Adam`
- `optimizer_name == "SGD"` → `optim.SGD`
- `optimizer_name == "RMSprop"` → `optim.RMSprop`

Every branch must build the optimizer over `parameters` and pass `lr=learning_rate` and `weight_decay=weight_decay`, then return the optimizer object. The function signature is:

```
def build_optimizer(optimizer_name, parameters, learning_rate, weight_decay):
    ...
    return optimizer
```

The hidden tests build an optimizer for each name and check that the returned object is the right optimizer class, that the tuned `learning_rate` and `weight_decay` actually reach it (read back from `param_groups`), and that the three names produce three *distinct* optimizers. The grader injects **different** optimizer name, learning rate, and weight decay than the visible defaults, so hard-coding the printed numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

#### 3.5-C2: Define the Optuna Search Space

*Source: [Lab 09 Q5](../../DL/assignments/Lab_09_Deep_Learning_Practice_LAB_1.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Normalization & Initialization

**Original link:** https://my.newtonschool.co/playground/newton-box/oq31t45wnuwd/

Optuna does not "learn" hyperparameters the way a network learns weights — it **searches** them. On every trial, your objective function asks a `trial` object to suggest a value for each hyperparameter, and those `trial.suggest_*` calls *are* the search space: their ranges, log scale, step size, and category lists tell Optuna's sampler exactly where it is allowed to look.

Complete the function `suggest_hyperparameters(trial)` using the `optuna` `trial` API. Make the correct suggestion call for each of the eight hyperparameters and return them in a dict whose key matches the suggested name:

- `num_hidden_layers` — integer in `[1, 5]`
- `neurons_per_layer` — integer in `[8, 128]`, `step=8`
- `epochs` — integer in `[10, 50]`, `step=10`
- `learning_rate` — float in `[1e-5, 1e-1]`, `log=True`
- `dropout_rate` — float in `[0.1, 0.5]`, `step=0.1`
- `batch_size` — categorical from `[16, 32, 64, 128]`
- `optimizer` — categorical from `["Adam", "SGD", "RMSprop"]`
- `weight_decay` — float in `[1e-5, 1e-3]`, `log=True`

Learning rate and weight decay span several orders of magnitude, so they use `log=True` — log-scale sampling spends the budget where small differences matter most. The function signature is:

```
def suggest_hyperparameters(trial):
    ...
    return { "num_hidden_layers": ..., ..., "weight_decay": ... }
```

The hidden tests run a small study and read back the **recorded search-space distributions** — the parameter type (int / float / categorical), the low and high bounds, the `log` flag, the `step`, and the category lists — so every range must be exactly right. Returning a dict of plain numbers without calling `trial.suggest_*` records no distributions and fails. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

#### 3.5-C3: Leak-free Train / Validation Loaders

*Source: [Lab 13 Q1](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/4tx9cece2p7a/

An agri-tech startup predicts whether a farm gets a **good harvest** (1/0) from rainfall, fertilizer and temperature. Before training, the rows must be split into a **training** part and a **validation** part and wrapped in data loaders. A split that leaks rows, or a loader that never reshuffles, quietly spoils every later result.

**Key idea:**

- Every row goes to exactly **one** part, chosen at random, so the validation score is measured on unseen rows.
- The training loader gives a **new** order every epoch. The validation loader only measures, so its order stays fixed.

**Given:** `X_all` (shape `[n, 3]`), `y_all` (shape `[n]`), `SEED`, `BATCH_SIZE`, `VAL_FRACTION`. `torch`, `Dataset`, `DataLoader` and `random_split` are already imported.

**Your task** (workbench cell):

1. `CustomDataset`: `__len__` returns the number of samples. `__getitem__(index)` returns **one** `(features, label)` pair.
2. `split_sizes(n, val_fraction)` → `(n_train, n_val)`, where `n_val` is `n * val_fraction` rounded **down** and `n_train` takes the rest.
3. `make_loaders(X, y, batch_size, val_fraction)` → `(train_loader, val_loader)`

   - Split the dataset at random into the two sizes (seed the split's generator with `SEED`).
   - Training loader: `batch_size`, reshuffled every epoch. Validation loader: `batch_size`, fixed order.

**Syntax toolbox** (not in order; some are decoys):

- Number of rows: `self.features.shape[0]`
- One row: `self.features[index], self.labels[index]`
- A slice of rows: `self.features[index:index + 1]`
- Round down: `int(n * val_fraction)`
- Round to nearest: `round(n * val_fraction)`
- Random split: `random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(SEED))`
- First rows / last rows: `X[:n_train]`, `X[n_train:]`
- Loader: `DataLoader(subset, batch_size=batch_size, shuffle=True)`
- Loader: `DataLoader(subset, batch_size=batch_size, shuffle=False)`

**Example:**

```
Input:  split_sizes(101, 0.2)
Output: (81, 20)
Explanation: 101 * 0.2 = 20.2 -> 20 validation rows; the other 81 rows are for training.
```

**Important:** your code will be tested with hidden values for the number of rows, batch size, validation fraction and seed.

Edit only the workbench cell and don't rename the class or the functions.
