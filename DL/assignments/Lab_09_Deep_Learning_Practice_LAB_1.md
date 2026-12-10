# Deep Learning Practice LAB 1

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 12
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/12: Assemble a Regularized MLP Block (BatchNorm + Dropout + Weight Decay)

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/i68p94i4vf5l/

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

---

### Question 2/12: What Does Weight Decay Actually Do? (It Shrinks the Weights)

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/qpfb39ttiiep/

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

---

### Question 3/12: Backpropagation [Autograd Gradient Step Tracer]

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Backpropagation Algorithm

**Original link:** https://my.newtonschool.co/playground/newton-box/wvsjgkylu5tb/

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

---

### Question 4/12: Build the Optimizer Optuna Actually Tuned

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

---

### Question 5/12: Define the Optuna Search Space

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

---

### Question 6/12: SGD + Momentum By Hand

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

### Question 7/12: Optimize a Ravine with torch.optim.Adam

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Adam

**Original link:** https://my.newtonschool.co/playground/newton-box/9y66lt5iyr7b/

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

---

### Question 8/12: Momentum Step using Pytorch

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Momentum-Based Methods

**Original link:** https://my.newtonschool.co/playground/newton-box/k2c1eb4p5f8m/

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

---

### Question 9/12: Overfitting Network with L2 Regularization (weight_decay) in Deep Learning

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** L1 Regularization

**Original link:** https://my.newtonschool.co/playground/newton-box/jzb83z2j3zxj/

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

### Question 10/12: Implementing a neural network from scratch using Numpy.

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Introduction to Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/dwjyqopx3lup/

Implement a simple neural network from scratch using **NumPy** to solve a **binary classification** problem. The goal is to create a neural network that can classify binary data, using a small dataset, and train the network using **backpropagation** and **gradient descent**. The network will have 2 input neurons, 1 hidden layer with 3 neurons, and 1 output neuron.

---

### Question 11/12: Build a Deeper Network with nn.Module

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Techniques in Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/0dw24t9c9bdz/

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

---

### Question 12/12: Train a Network Until It Learns

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Regularization Techniques in Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/0wurgquppkj3/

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

---

## Topics covered

**Syllabus units:** 3.2 Weight Decay; 3.3 Dropout & Batch Normalisation; 3.5 Optuna; 2.2 Backpropagation; 2.5 Momentum; 2.6 Adam; 2.7 PyTorch Training Workflow

- Regularised MLP block (BatchNorm + Dropout + weight decay), Q1
- Weight decay shrinks weights; L2 against overfitting, Q2, Q9
- Autograd gradient tracer, Q3
- Neural network from scratch in NumPy (forward and backward), Q10
- Building the optimiser Optuna tuned; defining the search space, Q4, Q5
- SGD + momentum by hand and with torch.optim, Q6, Q8
- Adam on a ravine loss, Q7
- nn.Module network and training loop, Q11, Q12
