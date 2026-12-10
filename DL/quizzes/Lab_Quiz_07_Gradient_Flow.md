# Gradient Flow, Vanishing Gradients, Exploding Gradients, Neural Network Optimiza ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 03 Sep 2026
- **Questions:** 12
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/zo23fdbyycqh
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Types of Gradient Descent, Momentum-Based Methods

---

## Questions

### Question 1/12

A training set has N samples. In one epoch, how many weight updates (optimizer steps) are performed by Batch Gradient Descent, Mini-batch Gradient Descent (batch size B), and Stochastic Gradient Descent, respectively?

- **A.** N, N/B, 1
- **B.** 1, N/B, N
- **C.** 1, B, N
- **D.** N, B, 1

---

### Question 2/12

To create a custom PyTorch Dataset, which three methods must be implemented, and what does __getitem__ return?

- **A.** __init__, __len__, __getitem__; and __getitem__ returns a full batch of samples
- **B.** __init__, __size__, __next__; and __getitem__ returns the number of samples
- **C.** __init__, __len__, __getitem__; and __getitem__ returns a single (features, label) pair at the given index
- **D.** __init__, __iter__, __call__; and __getitem__ returns the whole dataset as a tensor

---

### Question 3/12

When defining a model by subclassing nn.Module, where are the layers declared and where is the computation performed?

- **A.** Layers are declared in __init__; the computation is defined in the forward method
- **B.** Layers are declared in forward; the computation is defined in __init__
- **C.** Both layers and computation must be placed inside __len__
- **D.** Layers and computation are both defined outside the class, then passed in as arguments

---

### Question 4/12

In stochastic gradient descent with momentum, a velocity term accumulates an exponentially-weighted running average of past gradients. What is the primary benefit of stepping along this velocity instead of the raw gradient?

- **A.** It guarantees convergence to the global minimum of any loss function
- **B.** It accelerates progress along consistent directions while damping oscillations across steep, alternating directions
- **C.** It gives every parameter its own independent learning rate
- **D.** It eliminates the need to choose a learning rate

---

### Question 5/12

In PyTorch, which single `torch.optim` class implements plain SGD, SGD with momentum, and Nesterov accelerated gradient, switched on via its arguments?

- **A.** torch.optim.Adam
- **B.** torch.optim.SGD
- **C.** torch.optim.RMSprop
- **D.** There are three separate classes: SGD, Momentum, and Nesterov

---

### Question 6/12

Which call constructs a Nesterov Accelerated Gradient (NAG) optimizer in PyTorch?

- **A.** torch.optim.Adam(params, lr=0.05, nesterov=True)
- **B.** torch.optim.NAG(params, lr=0.05)
- **C.** torch.optim.SGD(params, lr=0.05, momentum=0.9, nesterov=True)
- **D.** torch.optim.SGD(params, lr=0.05, nesterov=True)

---

### Question 7/12

In a PyTorch training loop, why must optimizer.zero_grad() be called before loss.backward() on each batch?

- **A.** It resets the model weights to their initial values
- **B.** PyTorch accumulates gradients by default, so old gradients must be cleared or they add to the new ones
- **C.** It shuffles the training data before each batch
- **D.** It is required to move the tensors onto the GPU

---

### Question 8/12

Why is Mini-batch Gradient Descent the most common choice in practice, compared to the two extremes?

- **A.** It performs exactly one weight update per epoch, making it the fastest to converge
- **B.** It eliminates the need for a learning rate
- **C.** It captures most of the fast per-epoch convergence of Stochastic GD while being far cheaper per epoch, sitting between the two extremes
- **D.** It guarantees the loss reaches exactly zero on the training set

---

### Question 9/12

Nesterov Accelerated Gradient (NAG) differs from standard momentum in one key way. What is it?

- **A.** It evaluates the gradient at a look-ahead point (where momentum is about to carry the parameters) rather than at the current position
- **B.** It uses a separate learning rate for every parameter
- **C.** It squares the gradient before accumulating it into the velocity
- **D.** It disables momentum entirely on the steep axis

---

### Question 10/12

A DataLoader wraps a Dataset of 100 samples with batch_size=32 and shuffle=True. Which statement is correct?

- **A.** The DataLoader requires you to write manual index-slicing code to form the batches
- **B.** The DataLoader produces batches by calling the Dataset's __len__ and __getitem__, yielding 4 batches (32, 32, 32, and 4)
- **C.** The DataLoader returns all 100 samples in a single batch because shuffling is on
- **D.** The DataLoader produces exactly 32 batches, one per sample in the first chunk

---

### Question 11/12

You are implementing SGD with momentum from scratch. Complete the parameter update:

```
grad_w = compute_gradient(w)
m = beta * m + grad_w
w = ______   # complete this line
```

- **A.** w - eta*grad_w
- **B.** w - eta*m
- **C.** w - eta*(m + grad_w)
- **D.** w - eta*beta*m

---

### Question 12/12

A logistic-regression classifier outputs a probability, and a threshold of 0.5 is used to decide the predicted class. In a medical screening setting where missing a malignant case is the costliest error, how might you adjust the threshold?

- **A.** Raise the threshold above 0.5, since that catches more malignant cases
- **B.** Lower the threshold below 0.5, so borderline cases are flagged as malignant, increasing recall at the cost of precision
- **C.** The threshold must always stay at exactly 0.5 regardless of error costs
- **D.** Remove the threshold entirely and report raw probabilities as class labels

---

## Topics covered

**Syllabus units:** 2.4 Gradient Descent Variants; 2.5 Momentum & Nesterov; 2.7 PyTorch Training Workflow; 3.1 Metrics

- Updates per epoch for batch GD, mini-batch GD and SGD, Q1
- Why mini-batch GD is the usual choice, Q8
- Custom Dataset methods and __getitem__, Q2
- nn.Module: layers in __init__, computation in forward, Q3
- optimizer.zero_grad() before loss.backward(), Q7
- DataLoader with 100 samples and batch_size=32 (last batch of 4), Q10
- Momentum velocity and its benefit, Q4
- torch.optim.SGD covers plain SGD, momentum and NAG; constructing NAG, Q5, Q6
- How NAG differs from standard momentum, Q9
- Momentum update from scratch, Q11
- Lowering the decision threshold when missed positives are costly, Q12
