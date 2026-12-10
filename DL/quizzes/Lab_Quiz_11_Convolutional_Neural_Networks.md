# Convolutional Neural Networks, Normalization & Initialization, Batch normalizati ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 24 Sep 2026
- **Questions:** 20
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/9uymczk803y9
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Normalization & Initialization, CNN Fundamentals

---

## Questions

### Question 1/20

When using Optuna to optimize a model, what is the role of the *objective function*?

- **A.** It defines the neural network architecture and returns the trained model object.
- **B.** It receives a `trial`, suggests hyperparameters, trains/evaluates a model, and returns a score for Optuna to optimize.
- **C.** It permanently fixes the hyperparameters so every trial uses identical settings.
- **D.** It only logs results to disk and has no effect on which hyperparameters are tried next.

---

### Question 2/20

In a Convolutional Neural Network, a 2D convolution layer is preferred over a fully-connected layer for image input mainly because it:

- **A.** Flattens the image into a 1D vector before processing, reducing memory use
- **B.** Slides the same small filter across all positions, preserving spatial structure and sharing weights
- **C.** Guarantees the output has more channels than the input
- **D.** Removes the need for any non-linear activation function

---

### Question 3/20

In a convolutional layer such as `nn.Conv2d(32, 64, kernel_size=3, ...)`, what determines the number of feature maps (channels) in the output?

- **A.** The kernel size (here 3×3)
- **B.** The number of filters the layer learns (here 64)
- **C.** The height and width of the input image
- **D.** The stride of the convolution

---

### Question 4/20

In deep learning, what is the key difference between a model's *parameters* and its *hyperparameters*?

- **A.** Parameters are set manually before training; hyperparameters are learned from data during training.
- **B.** Parameters are learned from data during training; hyperparameters are chosen before training and are not learned by the model.
- **C.** Parameters and hyperparameters are the same thing, just named differently by different frameworks.
- **D.** Hyperparameters are the weights and biases; parameters are settings like learning rate and batch size.

---

### Question 5/20

What does `nn.Dropout(p=0.4)` do in a neural network?

- **A.** Permanently removes 40% of the network's weights to shrink the model
- **B.** Randomly zeroes 40% of activations during training only, to reduce overfitting
- **C.** Reduces the learning rate by 40% each epoch
- **D.** Drops 40% of the training samples from each batch

---

### Question 6/20

In a parameterized PyTorch network, each hidden block is defined as `Linear` → `BatchNorm1d` → `ReLU` → `Dropout`. What is the main purpose of including `Dropout` in this block?

- **A.** It speeds up matrix multiplication by removing neurons permanently from the network.
- **B.** It normalizes activations to zero mean and unit variance within each mini-batch.
- **C.** It randomly zeros a fraction of activations during training to reduce overfitting (regularization).
- **D.** It guarantees the network converges to the global minimum of the loss.

---

### Question 7/20

In an Optuna objective, `batch_size` is defined with `trial.suggest_categorical("batch_size", [16, 32, 64, 128])` and the `DataLoader` is created inside the objective function rather than once beforehand. Why?

- **A.** `DataLoader` objects cannot be reused across function calls in Python.
- **B.** Because `batch_size` is a tuned hyperparameter, the `DataLoader` must be rebuilt each trial to use the batch size that trial selected.
- **C.** Creating the `DataLoader` inside the objective disables shuffling automatically.
- **D.** It forces every trial to use the same batch size for fair comparison.

---

### Question 8/20

In a standard PyTorch training loop, `optimizer.zero_grad()` is called before `loss.backward()` on each mini-batch. What happens if you omit `optimizer.zero_grad()`?

- **A.** Gradients from the current batch replace the previous batch's gradients, which is the desired behavior.
- **B.** Gradients accumulate (add up) across batches by default, so each update uses a mix of stale gradients, corrupting training.
- **C.** The model's weights are reset to their initial random values every batch.
- **D.** Training runs faster with no downside because zeroing gradients is optional.

---

### Question 9/20

A grayscale image of shape `(1, 28, 28)` is passed through `nn.Conv2d(1, 32, kernel_size=3, padding='same')` with stride 1. What is the output shape?

- **A.** `(32, 26, 26)`
- **B.** `(32, 28, 28)`
- **C.** `(1, 28, 28)`
- **D.** `(32, 14, 14)`

---

### Question 10/20

A feature map of shape `(32, 28, 28)` is passed through `nn.MaxPool2d(kernel_size=2, stride=2)`. What is the output shape?

- **A.** `(32, 14, 14)`
- **B.** `(64, 14, 14)`
- **C.** `(32, 28, 28)`
- **D.** `(16, 14, 14)`

---

### Question 11/20

A CNN's convolutional stack outputs a tensor of shape `(64, 7, 7)` per image. Before the first `nn.Linear` layer, the tensor is flattened. What `in_features` must that `Linear` layer use?

- **A.** `64`
- **B.** `448`
- **C.** `3136`
- **D.** `784`

---

### Question 12/20

In a typical CNN feature extractor, a Conv layer uses `padding='same'` with stride 1, while downsampling is handled by `nn.MaxPool2d(2, stride=2)`. What is the role of the *stride* in the pooling layer?

- **A.** It sets how many filters the pooling layer learns
- **B.** It controls how far the pooling window moves each step; stride 2 makes the windows non-overlapping and halves the spatial size
- **C.** It adds a border of zeros around the feature map
- **D.** It determines the number of output channels

---

### Question 13/20

When tuning a learning rate over the range 1e-5 to 1e-1 in Optuna, why is `suggest_float("learning_rate", 1e-5, 1e-1, log=True)` preferred over linear sampling?

- **A.** Log-scale sampling is required whenever the lower bound is a negative number.
- **B.** It forces Optuna to try only round numbers like 0.1, 0.01, and 0.001.
- **C.** The learning rate spans several orders of magnitude, so log-scale spends the search budget evenly across scales instead of clustering near the upper bound.
- **D.** Log sampling makes training deterministic and removes the need to set a random seed.

---

### Question 14/20

In an Optuna study created with `optuna.create_study(direction='maximize')` and evaluated on classification accuracy, which statement is correct?

- **A.** The study will try to find hyperparameters that *minimize* accuracy, since Optuna always minimizes internally.
- **B.** `direction='maximize'` is appropriate here; if you were optimizing a loss value instead, you would use `direction='minimize'`.
- **C.** The direction argument only affects logging and has no impact on which trials are considered best.
- **D.** You must return the negative of accuracy from the objective function for maximization to work.

---

### Question 15/20

When building a data pipeline in PyTorch, why is scaling features (e.g., dividing pixel values by 255) applied *after* the train/test split rather than before?

- **A.** Scaling before the split makes the code run slower.
- **B.** It prevents information from the test set from leaking into the training process, keeping evaluation honest.
- **C.** PyTorch `DataLoader` objects cannot handle unscaled data.
- **D.** Scaling before the split changes the number of samples in each set.

---

### Question 16/20

A custom PyTorch `Dataset` stores image pixels and integer class labels. Which tensor dtypes are appropriate so the data works with `nn.CrossEntropyLoss`?

- **A.** Features as `torch.long`, labels as `torch.float32`.
- **B.** Features as `torch.float32`, labels as `torch.long`.
- **C.** Both features and labels as `torch.float32`.
- **D.** Both features and labels as `torch.long`.

---

### Question 17/20

When using `nn.CrossEntropyLoss` for multi-class classification in PyTorch, what should the model's final layer output?

- **A.** Raw scores (logits) — `CrossEntropyLoss` applies softmax internally
- **B.** Probabilities from an explicit `softmax` layer added at the end
- **C.** A single scalar per image after a `sigmoid`
- **D.** One-hot encoded class labels

---

### Question 18/20

A student tunes the optimizer inside an Optuna objective but writes `optim.Adam(model.parameters(), lr=learning_rate)` without assigning it to a variable, while an `optimizer` variable from earlier code still exists. What is the likely consequence?

- **A.** Training crashes immediately with a `NameError` because no optimizer is defined.
- **B.** The newly created optimizer is discarded; training silently uses the pre-existing `optimizer`, so the tuned learning rate and optimizer choice have no effect even though results still look plausible.
- **C.** PyTorch automatically detects and uses the most recently created optimizer object.
- **D.** Both optimizers are used together, averaging their weight updates.

---

### Question 19/20

When evaluating a trained model on a test set, why is it important to wrap the loop in `torch.no_grad()` and call `model.eval()` first?

- **A.** `model.eval()` deletes the dropout and batch-norm layers from the network permanently.
- **B.** `model.eval()` switches layers like Dropout and BatchNorm to inference behavior, and `torch.no_grad()` disables gradient tracking to save memory and computation.
- **C.** They are only needed on GPU; on CPU both calls are ignored.
- **D.** `torch.no_grad()` increases accuracy by scaling the outputs.

---

### Question 20/20

Why does Optuna's default TPE (Tree-structured Parzen Estimator) sampler typically find good hyperparameters more efficiently than grid search or random search for the same number of trials?

- **A.** TPE evaluates every possible combination in the search space exhaustively.
- **B.** TPE uses results from previous trials to build a probabilistic model and focuses future trials on promising regions of the search space.
- **C.** TPE ignores previous trial results and samples purely at random, which happens to be faster.
- **D.** TPE only works when all hyperparameters are categorical.

---

## Topics covered

**Syllabus units:** 4.1 CNN Fundamentals; 4.2 Pooling; 3.3 Dropout & Batch Normalisation; 3.5 Hyperparameter Tuning (Optuna); 2.7 PyTorch Training Workflow

- Conv2d vs fully-connected layers for images, Q2
- Output channels = number of filters, Q3
- Output shape with padding='same', Q9
- Flatten size before the first Linear layer (64×7×7), Q11
- MaxPool2d(2, 2) output shape and the role of pooling stride, Q10, Q12
- What nn.Dropout(p=0.4) does and why it sits in a hidden block, Q5, Q6
- Optuna objective function, Q1
- Parameters vs hyperparameters, Q4
- DataLoader built inside the objective (batch size is tuned), Q7
- log=True when sampling learning rates, Q13
- direction='maximize' with accuracy, Q14
- Scaling features after the train/test split (no leakage), Q15
- Unassigned optimiser bug in an Optuna objective, Q18
- TPE sampler vs grid/random search, Q20
- Omitting optimizer.zero_grad(), Q8
- Tensor dtypes for images and labels with CrossEntropyLoss, Q16
- Final layer outputs raw logits, Q17
- model.eval() and torch.no_grad() at evaluation, Q19
