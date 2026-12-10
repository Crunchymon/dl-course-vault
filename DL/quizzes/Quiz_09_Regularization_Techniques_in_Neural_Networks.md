# Regularization Techniques in Neural Networks, Overfitting, Bias-Variance Tradeof ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 09 Sep 2026
- **Questions:** 8
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/f9lzyd9stvly
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Regularization Methods, Overfitting, Double Descent

---

## Questions

### Question 1/8

Why must you call optimizer.zero_grad() before loss.backward() in each training iteration of a standard PyTorch loop?

- **A.** To reset the model weights to their initial values each step
- **B.** Because PyTorch accumulates gradients by default, so old gradients must be cleared to avoid summing across batches
- **C.** To switch the model from evaluation mode back into training mode
- **D.** To free GPU memory used by the previous forward pass

---

### Question 2/8

In PyTorch's SGD optimizer, what does setting the weight_decay argument (e.g. optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4)) accomplish?

- **A.** It applies L2 regularization by penalizing large weights, shrinking them toward zero each step
- **B.** It gradually decreases the learning rate over epochs
- **C.** It randomly drops a fraction of weights during each forward pass
- **D.** It normalizes the inputs to each layer to zero mean and unit variance

---

### Question 3/8

In PyTorch, what is the effect of calling model.eval() before running inference on a network that contains nn.Dropout and nn.BatchNorm1d layers?

- **A.** It freezes all weights so no gradients are computed during inference
- **B.** Dropout is turned off (no units are dropped) and BatchNorm uses its running statistics instead of batch statistics
- **C.** It permanently removes the Dropout and BatchNorm layers from the model
- **D.** It has no effect unless you also wrap the code in torch.no_grad()

---

### Question 4/8

Where is nn.Dropout(0.3) typically placed in a feed-forward block, and what does the 0.3 mean?

- **A.** Before the Linear layer; 0.3 means 30% of the weights are permanently deleted
- **B.** After the activation (e.g. ReLU); 0.3 is the probability that each activation is set to zero during training
- **C.** After the output layer; 0.3 is the fraction of the learning rate applied to dropped units
- **D.** Only during evaluation; 0.3 scales the test accuracy by 30%

---

### Question 5/8

A decision tree is grown to full depth with no pruning and achieves near-zero training error but much higher validation error. Which technique would most directly address this problem?

- **A.** Adding more layers to increase model capacity further
- **B.** Increasing the learning rate to speed up convergence
- **C.** Limiting tree depth, pruning, or adding regularization to reduce the model's tendency to fit noise in the training data
- **D.** Removing the validation set entirely to simplify evaluation

---

### Question 6/8

A network with nn.BatchNorm1d layers is trained, then evaluated with model.eval(). During evaluation, which statistics does BatchNorm use to normalize activations?

- **A.** The mean and variance of the current evaluation batch
- **B.** The running (moving-average) mean and variance accumulated during training
- **C.** Fixed values of 0 and 1, ignoring the data entirely
- **D.** The mean and variance of the entire training set, recomputed at eval time

---

### Question 7/8

In the double descent phenomenon observed in modern deep learning, how does test error typically behave as model complexity (e.g., number of parameters) increases past the point where the model exactly interpolates the training data?

- **A.** Test error increases monotonically forever once the model can perfectly fit the training data
- **B.** Test error follows the classical U-shape and then stays flat indefinitely
- **C.** Test error rises to a peak near the interpolation threshold, then decreases again as complexity increases further, producing a second descent beyond the classical bias-variance U-shape
- **D.** Test error is completely unaffected by model complexity in the overparameterized regime

---

### Question 8/8

Language Model A has a perplexity of 20 on a test corpus, while Language Model B has a perplexity of 200 on the same corpus. What does this comparison indicate?

- **A.** Model B is better because higher perplexity means higher confidence
- **B.** Model A is better calibrated to the corpus: lower perplexity means the model assigns higher probability, on average, to the actual next words, indicating less "surprise" or uncertainty
- **C.** Perplexity has no relationship to how well a language model predicts text
- **D.** Both models are equally good since perplexity only measures training time

---

## Topics covered

**Syllabus units:** 3.1 Bias-Variance, Overfitting & Double Descent; 3.2 L1, L2 & Weight Decay; 3.3 Dropout & Batch Normalisation; 2.7 PyTorch Training Workflow

- Why optimizer.zero_grad() comes before loss.backward(), Q1
- weight_decay in optim.SGD = L2 regularisation, Q2
- model.eval() turns dropout off and makes batch norm use running statistics, Q3, Q6
- Placement and meaning of nn.Dropout(0.3), Q4
- Fixing an overfit full-depth decision tree (pruning / regularisation), Q5
- Double descent past the interpolation threshold, Q7
- Comparing language models by perplexity, Q8
