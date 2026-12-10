# RMSProp, Adam, AdamW, Bias-Variance Analysis, Underfitting - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 07 Sep 2026
- **Questions:** 3
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/moketp5pwxxd
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** RMSProp, Bias-Variance Analysis, Underfitting

---

## Questions

### Question 1/3

A linear regression model performs poorly on both the training set and the test set, with high error on each. What does this most likely indicate?

- **A.** The model is overfitting to noise in the training data
- **B.** The model is underfitting: it is too simple to capture the underlying pattern in the data
- **C.** The train/test split was done incorrectly
- **D.** The model has memorized the training data perfectly

---

### Question 2/3

A binary classifier is evaluated on a highly imbalanced dataset where 98% of examples belong to the negative class. The model achieves 98% accuracy but an F1 score of only 0.05 for the positive class. What does this discrepancy most likely reveal?

- **A.** The model is an excellent classifier overall since accuracy is very high
- **B.** Accuracy is misleading here because a model that simply predicts the majority class would also score ~98% accuracy; the low F1 score reveals the model is failing to identify the rare positive class
- **C.** The F1 score must be calculated incorrectly since accuracy is high
- **D.** ROC-AUC would necessarily also be close to 1.0 in this scenario

---

### Question 3/3

RMSProp replaces AdaGrad's ever-growing accumulator with an exponentially weighted moving average of squared gradients instead. Why does this prevent the effective learning rate from permanently collapsing toward zero the way it can under AdaGrad?

- **A.** Because the moving average decays old gradient information over time rather than accumulating it forever, it can shrink back down if recent gradients become small, so the effective learning rate isn't locked into a one-way decline
- **B.** Because RMSProp removes the square root from its update rule entirely
- **C.** Because RMSProp resets its internal accumulator to zero at the start of every epoch
- **D.** Because RMSProp does not need a small stabilizing constant, unlike AdaGrad

---

## Topics covered

**Syllabus units:** 3.1 Bias-Variance, Overfitting & Metrics; 2.6 Adaptive Optimisers

- High train and test error = underfitting (high bias), Q1
- Accuracy vs F1 on an imbalanced dataset, Q2
- RMSProp's EWMA of squared gradients keeps the learning rate from collapsing like AdaGrad's, Q3
