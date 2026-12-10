# Backpropagation, Computational Graphs, Chain rule, Forward Pass, Backward Pass,  ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 27 Aug 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/knin0fbeytdu
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Chain rule, Forward Pass, Backward Pass, Backpropagation Algorithm

---

## Questions

### Question 1/6

In PyTorch, what is the main purpose of setting requires_grad=True for a tensor?

- **A.** It makes the tensor trainable by automatically changing its value.
- **B.** It tells PyTorch to track operations involving the tensor so gradients can be computed during backpropagation.
- **C.** It converts the tensor into a neural-network layer.
- **D.** It immediately calculates the gradient of the tensor.

---

### Question 2/6

Given x = 2, y = x**2, and z = 3*y + 1, what value is obtained for z during the forward pass?

- **A.** 7
- **B.** 12
- **C.** 13
- **D.** 25

---

### Question 3/6

If z depends on y and y depends on x, which mathematical rule is primarily used to compute dz/dx during backpropagation?

- **A.** Product Rule
- **B.** Chain Rule
- **C.** Quotient Rule
- **D.** Integration Rule

---

### Question 4/6

Consider x = torch.tensor(2.0, requires_grad=True), y = x**2, followed by y.backward(). What value is stored in x.grad?

- **A.** 2.0
- **B.** 4.0
- **C.** 8.0
- **D.** None

---

### Question 5/6

For a computational graph x → h → y → Loss, in which direction are gradients calculated during backpropagation?

- **A.** x → h → y → Loss
- **B.** Randomly across the computational graph
- **C.** Loss → y → h → x
- **D.** Only for the final output layer

---

### Question 6/6

Why is the gradient-clearing step called before the backward pass on every epoch of a training loop?

- **A.** To reset the model's weights to their initial random values
- **B.** To clear gradients accumulated from the previous iteration, since gradients accumulate by default
- **C.** To reset the loss value to zero before computing it
- **D.** To free up GPU memory before the forward pass

---

## Topics covered

**Syllabus units:** 2.2 Computational Graphs, Chain Rule & Backpropagation; 2.7 PyTorch Training Workflow

- requires_grad=True and autograd, Q1
- Forward-pass value through a small graph (z = 3x² + 1 at x = 2), Q2
- Chain rule for dz/dx, Q3
- x.grad after y = x² and y.backward(), Q4
- Gradients flow from the loss back to the inputs, Q5
- Clearing gradients before each backward pass, Q6
