# Chain rule, Forward Pass, Backward Pass, Backpropagation Algorithm, Gradient Flo ... - Post Class

- **Subject:** DL - E (Deep Learning)
- **Type:** Assignment (Post Class)
- **Questions:** 1
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=v0lmd610dxck
- Each question below has its own original link.

---

## Questions

### Question 1/1: Backpropagation [Autograd Gradient Step Tracer]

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

---

## Topics covered

**Syllabus unit:** 2.2 Backpropagation (PyTorch autograd)

- Tracing gradients across steps: accumulation without zero_grad, Q1
