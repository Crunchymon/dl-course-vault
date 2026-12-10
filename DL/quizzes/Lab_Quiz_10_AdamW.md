# AdamW, Double Descent, Regularization Methods, L1 Regularization, L2 Regularizat ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 17 Sep 2026
- **Questions:** 5
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/3sh0vh96fjgi
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Regularization Methods

---

## Questions

### Question 1/5

Why must you call optimizer.zero_grad() before loss.backward() in each training iteration of a standard PyTorch loop?

- **A.** To reset the model weights to their initial values each step
- **B.** Because PyTorch accumulates gradients by default, so old gradients must be cleared to avoid summing across batches
- **C.** To switch the model from evaluation mode back into training mode
- **D.** To free GPU memory used by the previous forward pass

---

### Question 2/5

In PyTorch, what is the effect of calling model.eval() before running inference on a network that contains nn.Dropout and nn.BatchNorm1d layers?

- **A.** It freezes all weights so no gradients are computed during inference
- **B.** Dropout is turned off (no units are dropped) and BatchNorm uses its running statistics instead of batch statistics
- **C.** It permanently removes the Dropout and BatchNorm layers from the model
- **D.** It has no effect unless you also wrap the code in torch.no_grad()

---

### Question 3/5

In PyTorch's SGD optimizer, what does setting the weight_decay argument (e.g. optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4)) accomplish?

- **A.** It applies L2 regularization by penalizing large weights, shrinking them toward zero each step
- **B.** It gradually decreases the learning rate over epochs
- **C.** It randomly drops a fraction of weights during each forward pass
- **D.** It normalizes the inputs to each layer to zero mean and unit variance

---

### Question 4/5

Where is nn.Dropout(0.3) typically placed in a feed-forward block, and what does the 0.3 mean?

- **A.** Before the Linear layer; 0.3 means 30% of the weights are permanently deleted
- **B.** After the activation (e.g. ReLU); 0.3 is the probability that each activation is set to zero during training
- **C.** After the output layer; 0.3 is the fraction of the learning rate applied to dropped units
- **D.** Only during evaluation; 0.3 scales the test accuracy by 30%

---

### Question 5/5

A network with nn.BatchNorm1d layers is trained, then evaluated with model.eval(). During evaluation, which statistics does BatchNorm use to normalize activations?

- **A.** The mean and variance of the current evaluation batch
- **B.** The running (moving-average) mean and variance accumulated during training
- **C.** Fixed values of 0 and 1, ignoring the data entirely
- **D.** The mean and variance of the entire training set, recomputed at eval time

---

## Topics covered

**Syllabus units:** 3.3 Dropout & Batch Normalisation; 3.2 Weight Decay; 2.7 PyTorch Training Workflow

- optimizer.zero_grad() before loss.backward(), Q1
- model.eval() with dropout and batch norm, Q2
- BatchNorm uses running statistics in eval mode, Q5
- Placement and meaning of nn.Dropout(0.3), Q4
- weight_decay in optim.SGD = L2 penalty, Q3
