# AdamW, Double Descent, Regularization Methods, L1 Regularization, L2 Regularizat ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 3
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/3: Assemble a Regularized MLP Block (BatchNorm + Dropout + Weight Decay)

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

---

### Question 2/3: What Does Weight Decay Actually Do? (It Shrinks the Weights)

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

---

### Question 3/3: Overfitting Network with L2 Regularization (weight_decay) in Deep Learning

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

## Topics covered

**Syllabus units:** 3.3 Dropout & Batch Normalisation; 3.2 L1, L2 & Weight Decay

- Regularised MLP block: BatchNorm + Dropout + weight decay, Q1
- Weight decay shrinks weight norms, Q2
- Reducing overfitting with L2 (weight_decay), Q3
