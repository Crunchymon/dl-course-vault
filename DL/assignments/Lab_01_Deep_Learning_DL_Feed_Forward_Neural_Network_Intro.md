# Deep Learning (DL), Feed Forward Neural Network, Introduction to Neural Networks ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Single-Cell Perceptron - AND Gate with Gradient Descent

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** The Perceptron

**Original link:** https://my.newtonschool.co/playground/newton-box/9dkxg1eln8bk/

Rohan is prototyping a smart switch for his apartment in Bangalore: a single artificial neuron that should turn a light ON only when **both** the living-room switch **and** the kitchen switch are ON (a logical AND gate). His first attempt used a hard step-function perceptron trained with the classic perceptron learning rule, and it worked — but he wants to retrain the same neuron using **gradient descent** instead, so it generalizes to the smoother, probability-based neurons used in real neural networks.

A step function has zero gradient almost everywhere, so it cannot be used with gradient descent. You will replace it with the **sigmoid** activation function, and derive the weight-update rule from the derivative of the sigmoid instead of the simple "was the prediction right or wrong" rule.

Complete the `Perceptron` class using `numpy`:

- `predict(x)` must compute the weighted sum `z = weights · x + bias` and return `sigmoid(z)` — a continuous value between 0 and 1, not a hard 0/1 label.
- `train(X, y)` must update `self.weights` and `self.bias` using **gradient descent**: for each training example, compute `error = y_true - y_pred`, then the gradient `error * y_pred * (1 - y_pred)` (the sigmoid derivative folded in), then update `weights += learning_rate * gradient * x` and `bias += learning_rate * gradient`.
- Accumulate the squared error per epoch and stop training early once it drops below `0.1` — since sigmoid output never reaches an exact 0 or 1, you cannot wait for zero error the way a step-function perceptron could.

The infra cell above your workbench already defines `sigmoid(z)` and loads the AND-gate training data (`X`, `y`), and seeds numpy's random generator so your results are reproducible. Do not redefine or reseed anything yourself — just complete the class.

|  Rule |  Detail |
|---|---|
|  Library |  Only `numpy` — no `scikit-learn` or deep learning frameworks |  
|  Activation |  Sigmoid, not step function |  
|  Update rule |  Gradient descent (sigmoid-derivative delta rule), not the raw perceptron rule |  
|  Classification |  Threshold `predict(x) >= 0.5` to get the 0/1 class label |  
|  Do not rename |  Keep the class name `Perceptron` and method names `predict`, `train` exactly as given |

---

### Question 2/2: PyTorch Tensor Operations

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Introduction to Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/7q7wt9e8o2rw/



---

## Topics covered

**Syllabus units:** 1.1 The Perceptron; 2.7 PyTorch Training Workflow

- Single sigmoid neuron learning an AND gate with gradient descent, Q1
- PyTorch tensor operations, Q2
