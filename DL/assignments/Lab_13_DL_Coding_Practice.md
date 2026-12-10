# DL Coding Practice

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 12
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/12: Leak-free Train / Validation Loaders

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

---

### Question 2/12: Dropout and BatchNorm: Train Mode vs Eval Mode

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

### Question 3/12: One Network, Three Tasks: Pick the Loss and the Head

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

### Question 4/12: Early Stopping with a Best-Weights Checkpoint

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

### Question 5/12: Tile Crack Detector: Convolution by Hand

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/jjevyp0afto5/

A tile factory's camera looks for cracks. In a gray tile image a crack shows up as a thin bright **vertical line**. A convolution slides a small filter over the image and, at every position, multiplies the 3x3 patch by the filter and adds the results. A vertical-line filter gives a large response exactly where such a line is.

```
x [1, 1, H, W] -> Conv2d(1, 1, 3x3, padding='same', no bias) -> ReLU -> MaxPool2d(2x2, stride 2)
```

**Task:** Given `image` (shape `[IMG_SIZE, IMG_SIZE]`) and `kernel` (shape `[3, 3]`), fill every `...` in the notebook steps:

- `x`: the image as a batch of one gray image, shape `[1, 1, IMG_SIZE, IMG_SIZE]` (use `unsqueeze`).
- `conv`: `nn.Conv2d` with 1 input channel, 1 output channel, `kernel_size=(3,3)`, `padding='same'` and `bias=False`. Copy `kernel` into `conv.weight` inside `torch.no_grad()` (reshape it to `[1, 1, 3, 3]`).
- `edge_map`: `conv(x)` followed by `nn.ReLU()`.
- `pooled`: `nn.MaxPool2d(kernel_size=(2,2), stride=(2,2))` applied to `edge_map`.
- `crack_column`: the column whose total response (summed over all rows) is largest, as a plain `int`.

**Example 1:**

```
Input:  IMG_SIZE = 10, crack in column 6, background 0.2,
        kernel = [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]]
Output: edge_map.shape = [1, 1, 10, 10], pooled.shape = [1, 1, 5, 5], crack_column = 6
Explanation: inside the image, on the crack the filter gives 3 * (2*0.9 - 0.2 - 0.2) = 4.2;
             next to it the result is negative, so ReLU makes it 0.
```

**Example 2:**

```
Input:  an 11 x 11 image
Output: pooled.shape = [1, 1, 5, 5]
Explanation: (11 - 2) // 2 + 1 = 5 -> the last odd row and column are dropped.
```

**Constraints:**

- 6 ≤ `IMG_SIZE` ≤ 20; the crack is never in the first or last column.
- `kernel` is always 3x3.

**Important:** Your code will be tested with a different image size, crack position and filter from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 6/12: Traffic Signs Through a CNN

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/6a5nlttdu9nr/

A dashboard camera sends traffic-sign photos as a tensor `images` of shape `[N, H, W, 3]` with integer values from 0 to 255. A PyTorch CNN expects **channels first** (`[N, 3, H, W]`) and **normalized floats**. Before trusting the network, the team also wants every layer's output size worked out **by hand**, so the flattened size fed to the first `Linear` is never a guess.

```
out = (in - kernel_size + 2 * padding) // stride + 1

Conv(3->16, 3x3, padding='same') -> ReLU -> MaxPool(2x2, stride 2)
-> Conv(16->32, 3x3) -> ReLU -> MaxPool(2x2, stride 2) -> Flatten -> Linear(n_flat, 64) -> ReLU -> Linear(64, 4)
```

**Task:** Fill every `...` in the notebook steps:

- `x`: `images` as `[N, 3, IMG_SIZE, IMG_SIZE]` `float32` values between 0 and 1 (`permute`, `.float()`, divide by 255).
- `x_norm`: `(x - 0.5) / 0.5`.
- `conv_out(size, kernel_size, padding=0, stride=1)`: the formula above, returning an `int`.
- `size_conv1`, `size_pool1`, `size_conv2`, `size_pool2`: one side of the image after each layer, using `conv_out` (for a 3x3 kernel, `padding='same'` means padding 1; a pool is a conv with no padding). `n_flat` = 32 × side × side.
- `CNN(n_flat, n_classes)`: `self.network` (the conv part) and `self.fc_layers` (Flatten and the two `Linear` layers), created in that order. `forward` runs them one after the other.
- `model`: `CNN(n_flat, len(classes))`. `feat`: `model.network(x_norm)`.
- `logits`: `model(x_norm)`. `predicted_names`: one class name per image, using `argmax(dim=1)` and `classes`.

**Example 1:**

```
Input:  IMG_SIZE = 32
Output: size_conv1 = 32, size_pool1 = 16, size_conv2 = 14, size_pool2 = 7, n_flat = 1568
Explanation: 'same' keeps 32; the pool halves it to 16; the unpadded 3x3 conv loses 2 -> 14;
             the pool halves it to 7; 32 channels x 7 x 7 = 1568.
```

**Example 2:**

```
Input:  conv_out(28, 5, 2, 2)
Output: 14
Explanation: (28 - 5 + 2*2) // 2 + 1 = 27 // 2 + 1 = 14.
```

**Constraints:**

- 1 ≤ `N_IMAGES` ≤ 16, 16 ≤ `IMG_SIZE` ≤ 64
- `classes` has 4 names; the seed is set for you right before the model is created.

**Important:** Your code will be tested with a different number of images, image size and size cases from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the class, the function or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 7/12: Kirana Store Weekly Sales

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

---

### Question 8/12: Gate Alarm: Why XOR Needs a Hidden Layer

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

### Question 9/12: Activation Functions and the Dead ReLU Neuron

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

### Question 10/12: Flat Rent Regressor with nn.Module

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

---

### Question 11/12: Train for One Epoch, Then Evaluate Honestly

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

---

### Question 12/12: Optimizer Zoo on a Ravine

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

## Topics covered

**Syllabus units:** 1.1 XOR; 1.3 Activation Functions; 2.1 Losses; 2.6 Optimisers; 2.7 PyTorch Training Workflow; 3.3 Dropout & Batch Norm; 3.4 Early Stopping; 3.5 Data Splits; 4.1 CNN Fundamentals

- Leak-free train/validation loaders, Q1
- Dropout and BatchNorm in train vs eval mode, Q2
- Picking the loss and output head for three tasks, Q3
- Early stopping with a best-weights checkpoint, Q4
- Convolution by hand (vertical-line crack filter), Q5
- Preparing images for a CNN (channels first, normalisation), Q6
- Tensor operations on a sales table, Q7
- nn.Module regressor and parameter count, Q10
- One training epoch plus honest evaluation, Q11
- XOR needs a hidden layer, Q8
- Activation functions and the dead ReLU neuron, Q9
- Optimiser zoo on a ravine loss, Q12
