# AdamW, Regularization Techniques in Neural Networks, Bias-Variance Analysis, Und ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 10 Sep 2026
- **Questions:** 7
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/v3jilg6i9hff
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Regularization Techniques in Neural Networks

---

## Questions

### Question 1/7

A neural network reaches 98% accuracy on its training data but only 89% on unseen test data. What does this large gap most directly indicate?

- **A.** Underfitting - the model is too simple to capture the patterns
- **B.** Overfitting - the model has memorized the training data instead of generalizing
- **C.** The learning rate is too low
- **D.** The test set is corrupted or mislabeled

---

### Question 2/7

When you define a custom dataset by subclassing torch.utils.data.Dataset, which two methods must you implement for it to work with a DataLoader?

- **A.** __init__ and forward
- **B.** __len__ and __getitem__
- **C.** __iter__ and __next__
- **D.** load and batch

---

### Question 3/7

During training, the average loss per epoch keeps dropping steadily toward zero while test-set accuracy stops improving. What is this most likely a sign of?

- **A.** The model is generalizing better with every epoch
- **B.** The optimizer has stopped updating the weights
- **C.** The model is beginning to memorize the training data (overfitting)
- **D.** The learning rate has automatically decayed to zero

---

### Question 4/7

In a PyTorch training loop, why is optimizer.zero_grad() called before loss.backward() on each iteration?

- **A.** It resets the model's weights to their initial values before each step
- **B.** Gradients accumulate (add up) by default, so they must be cleared each iteration or they'd sum across batches
- **C.** It initializes the optimizer's internal state for the current batch
- **D.** It detaches the computation graph so backward() runs faster

---

### Question 5/7

Before evaluating a trained model on a test set, why is the evaluation loop typically wrapped in 'with torch.no_grad():'?

- **A.** It switches layers like Dropout and BatchNorm into evaluation mode
- **B.** It disables gradient tracking, reducing memory use and speeding up inference since no backward pass is needed
- **C.** It prevents the model's weights from being randomly reinitialized
- **D.** It automatically moves all tensors to the GPU

---

### Question 6/7

You are building a multi-class classifier in PyTorch and use nn.CrossEntropyLoss as the loss function. What should the final nn.Linear layer output, and what form should the target labels take?

- **A.** Softmax probabilities from the network; targets as one-hot encoded vectors
- **B.** Raw scores (logits), one per class; targets as integer class indices
- **C.** Log-softmax values; targets as float probabilities
- **D.** Sigmoid outputs per class; targets as one-hot encoded vectors

---

### Question 7/7

Which set of techniques is specifically intended to reduce overfitting in a neural network?

- **A.** Dropout, Batch Normalization, and weight decay (L2 regularization)
- **B.** Increasing the learning rate, adding more layers, and training longer
- **C.** Removing the validation set and training on all available data
- **D.** Switching the loss from cross-entropy to mean squared error

---

## Topics covered

**Syllabus units:** 3.1 Overfitting; 2.7 PyTorch Training Workflow

- Large train-test gap = overfitting, Q1
- Training loss falling while test accuracy stalls, Q3
- Techniques that reduce overfitting, Q7
- Custom Dataset methods, Q2
- optimizer.zero_grad() before loss.backward(), Q4
- torch.no_grad() for evaluation, Q5
- nn.CrossEntropyLoss: raw logits and integer class labels, Q6
