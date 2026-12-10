# Deep Learning coding questions

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 6
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/6: Picking the Right Loss: Regression, Binary and Multi-class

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

---

### Question 2/6: ResNet BasicBlock with a Skip Connection

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/eg716c2iorvh/

Very deep CNNs become hard to train: the signal and its gradients fade as they pass through many layers. **ResNet** fixes this with a **skip connection**. Each `BasicBlock` adds its input back onto the output of its two conv layers, so even if the convs learn nothing useful, the input still flows through. Build that block.

```
main path : conv1 (3x3, stride s, padding 1) -> bn1 -> ReLU -> conv2 (3x3, stride 1, padding 1) -> bn2
shortcut  : x itself                 if the shape does not change
            1x1 conv (stride s) -> BatchNorm2d   if channels change or s != 1
output    : ReLU(main path + shortcut)
```

**Key idea:** the two paths are **added**, so they must have the same shape. When the block changes the number of channels or halves the size (stride 2), a 1x1 conv on the shortcut reshapes `x` to match. The final ReLU comes **after** the addition.

**Given:** `CONFIGS` (block settings used in the experiment cell). `torch` and `nn` are already imported.

**Your task** (workbench cell):

1. `block_out_shape(c_in, h, w, c_out, stride)` → `(channels, height, width)` coming out of the block.
2. `BasicBlock(in_c, out_c, stride=1)` with layers named `conv1`, `bn1`, `conv2`, `bn2`, `relu` and `shortcut`. Both 3x3 convs have `padding=1` and `bias=False`. `shortcut` is an empty `nn.Sequential()` when the shape does not change, otherwise `nn.Sequential(1x1 conv with this stride and no bias, BatchNorm2d)`.
3. `forward(x)`: the main path, plus the shortcut, then the final ReLU.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Conv2d(in_c, out_c, kernel_size=(3,3), stride=stride, padding=1, bias=False)`
- `nn.Conv2d(in_c, out_c, kernel_size=(3,3), stride=stride, padding=0, bias=False)`
- `nn.Conv2d(in_c, out_c, kernel_size=(1,1), stride=stride, bias=False)`
- `nn.BatchNorm2d(out_c)`, `nn.BatchNorm1d(out_c)`
- `nn.ReLU()`
- Pass-through: `nn.Sequential()`
- Shape changes? `if stride != 1 or in_c != out_c:`
- Add the paths: `out = out + self.shortcut(x)`
- Stack the paths: `torch.cat([out, self.shortcut(x)], dim=1)`
- Round-down division: `a // b`

**Example:**

```
Input:  block_out_shape(64, 32, 32, 128, 2)
Output: (128, 16, 16)
Explanation: (32 + 2*1 - 3) // 2 + 1 = 16; conv2 keeps 16; the block outputs 128 channels.
```

**Important:** your code will be tested with hidden block settings (channels, strides and input sizes) and seed.

Edit only the workbench cell and don't rename the class, its layers or the function.

---

### Question 3/6: Stripe-Pattern CNN: Train and Test

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/zg0isus4euji/

A textile mill scans fabric and sorts each gray image patch by its stripe pattern: **horizontal**, **vertical** or **diagonal**. Build a small CNN with **BatchNorm** and write the `train_and_test` routine that trains it and reports its accuracy on the training and test images.

```
[N, 1, S, S] -> Conv(1->8, 3x3, 'same') -> BatchNorm2d -> ReLU -> MaxPool(2x2)
             -> Conv(8->16, 3x3, 'same') -> BatchNorm2d -> ReLU -> MaxPool(2x2)
             -> Flatten -> Linear(flat, 32) -> ReLU -> Linear(32, 3)
```

**Key idea:**

- Every 2x2 max pool with stride 2 halves each side of the image (rounding down), so the flattened size depends on the image size.
- Train with `model.train()` (BatchNorm uses the statistics of each batch). Measure with `model.eval()` and `torch.no_grad()` (BatchNorm uses its saved statistics, and no graph is built).
- Accuracy = 100 × correct images / all images, counted over every batch of the loader.

**Given:** `train_loader`, `test_loader`, `classes`, `IMG_SIZE`. `torch`, `nn` and `optim` are already imported. `train_and_test` already creates `criterion` and `optimizer`.

**Your task** (workbench cell):

1. `flat_features(channels, size, n_pools)` → the number of features after `n_pools` 2x2 pools.
2. `CNN(img_size)`: `self.network` and `self.fc_layers` as in the diagram, with the first `Linear` sized by `flat_features`.
3. `train_and_test(model, num_epochs, learning_rate)` → `{'train': %, 'test': %}`

   - Train for `num_epochs` epochs over `train_loader` with **one** update per batch.
   - Then measure accuracy on `train_loader` and `test_loader`, as plain floats in percent.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Conv2d(in_c, out_c, kernel_size=(3,3), padding='same')`
- `nn.BatchNorm2d(channels)`, `nn.BatchNorm1d(features)`
- `nn.ReLU()`, `nn.MaxPool2d(kernel_size=(2,2), stride=(2,2))`, `nn.Flatten()`, `nn.Linear(a, b)`
- `model.train()`, `model.eval()`, `with torch.no_grad():`
- `outputs = model(images)`, `loss = criterion(outputs, labels)`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- Predicted class per image: `outputs.argmax(dim=1)`
- Largest score in each column: `outputs.argmax(dim=0)`
- Images in a batch: `labels.size(0)`; batches in a loader: `len(loader)`
- Count matches: `(predicted == labels).sum().item()`
- Round-down division and powers: `a // b`, `2 ** n`

**Example:**

```
Input:  flat_features(16, 16, 2)
Output: 256
Explanation: 16 -> 8 -> 4 after two pools; 16 channels x 4 x 4 = 256.
```

**Important:** your code will be tested with hidden values for the image size, number of images, batch size and seed.

Edit only the workbench cell and don't rename the class or the functions.

---

### Question 4/6: Food Orders: Dataset and DataLoader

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

---

### Question 5/6: Train a Neuron by Hand: Full-batch Gradient Descent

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

### Question 6/6: Autograd Detective: Gradients, Accumulation and no_grad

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

## Topics covered

**Syllabus units:** 2.1 Loss Functions; 2.2 Autograd; 2.4 Gradient Descent; 2.7 PyTorch Training Workflow; 4.1 CNN Fundamentals; 4.4 ResNet

- Picking the loss for regression, binary and multi-class tasks, Q1
- ResNet BasicBlock with a skip connection, Q2
- Small CNN with BatchNorm: train and test, Q3
- Dataset and DataLoader for order data, Q4
- Full-batch gradient descent by hand on a sigmoid neuron, Q5
- Autograd: gradient accumulation and no_grad, Q6
