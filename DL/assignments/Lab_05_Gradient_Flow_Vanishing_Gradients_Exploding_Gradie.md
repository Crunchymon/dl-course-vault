# Gradient Flow, Vanishing Gradients, Exploding Gradients, Neural Network Optimiza ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 3
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/3: Trim Stochastic GD down to Batch GD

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

---

### Question 2/3: Build a CustomDataset that drives a DataLoader

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Vanilla Gradient Descent

**Original link:** https://my.newtonschool.co/playground/newton-box/nn2wup3nnq38/

A `DataLoader` in PyTorch never batches data by itself. It repeatedly asks a `Dataset` two questions: *"how many samples do you have?"* (`__len__`) and *"give me sample `i`"* (`__getitem__`). Once those two methods work, a plain `torch.utils.data.DataLoader` can iterate the data and stack it into batches for you — you never write any batching code yourself.

In the workbench cell, a `CustomDataset` class is started for you. Its `__init__` already stores the feature tensor and label tensor as `self.features` and `self.labels`. The infra cell builds those tensors and wraps your dataset in a `DataLoader`.

**Task:** Complete the two methods on `CustomDataset` using the `torch` tensors `self.features` and `self.labels`:

- `__len__(self)` — return the number of samples as an `int` (the length of the first dimension of `self.features`).
- `__getitem__(self, index)` — return the **single** `(features, label)` pair at position `index`: the features of that one sample and its one label.

**Important:** `__getitem__` must return exactly *one* sample. Do not stack, batch, or add an extra dimension — the `DataLoader` is what collects many single samples and stacks them into a batch of shape `[batch_size, num_features]`.

Only the workbench cell is editable. Do not rename the `CustomDataset` class or its methods, and do not edit the setup, infra, or test cells. When you are done, run the cells top to bottom.

---

### Question 3/3: Momentum Step using Pytorch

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

---

## Topics covered

**Syllabus units:** 2.4 Gradient Descent Variants; 2.5 Momentum; 2.7 PyTorch Training Workflow

- Converting an SGD training loop into batch GD, Q1
- Custom Dataset that drives a DataLoader, Q2
- Momentum step with torch.optim.SGD, Q3
