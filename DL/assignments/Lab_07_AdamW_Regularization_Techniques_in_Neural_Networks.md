# AdamW, Regularization Techniques in Neural Networks, Bias-Variance Analysis, Und ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Build a Deeper Network with nn.Module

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

---

### Question 2/2: Train a Network Until It Learns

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

---

## Topics covered

**Syllabus unit:** 2.7 PyTorch Training Workflow

- Building a deeper network with nn.Module, Q1
- Writing the training loop until the network learns, Q2
