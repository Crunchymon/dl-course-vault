# ReLU and Leaky ReLU, ELU, GELU, Softmax Function - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 20 Aug 2026
- **Questions:** 3
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/a2eqe3kuzz6x
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** ReLU and Leaky ReLU, ELU, Softmax Function

---

## Questions

### Question 1/3

Given z = −3, compute the outputs of ReLU(z) = max(0, z) and Leaky ReLU(z) = max(αz, z) with α = 0.01. What output does each function give?

- **A.** ReLU gives -0.03, and Leaky ReLU gives 0
- **B.** ReLU gives -3, and Leaky ReLU gives -3
- **C.** ReLU gives 0, and Leaky ReLU also gives 0
- **D.** ReLU gives 0, and Leaky ReLU gives -0.03

---

### Question 2/3

A neural network produces a set of **logits** (raw output scores) before the final classification layer. The **Softmax** function first applies the exponential operation to each logit and then normalizes the results. Why is exponentiating the logits necessary instead of directly dividing the raw logits by their sum?

- **A.** Because exponentiating is the only way to guarantee the outputs sum to exactly 1.
- **B.** Because raw logits can be negative or zero, and exponentiating ensures every value becomes strictly positive before normalization while also increasing the relative differences between logits, allowing the largest logit to receive the highest probability.
- **C.** Because dividing raw logits directly is computationally slower than exponentiating them.
- **D.** Because Softmax only works correctly when all logits are already positive numbers.

---

### Question 3/3

In the lab you computed ELU at z = -2 with alpha = 1, using the formula alpha*(e^z - 1). What is the approximate output (to 2 decimals), and how does this compare with what ReLU would give for the same input?

- **A.** It removes all nonlinearity from the network entirely.
- **B.** It guarantees that the loss function becomes convex.
- **C.** It pushes the mean activation closer to zero (reducing bias shift), which can speed up learning, while maintaining a non-zero gradient for z<0, thereby reducing the likelihood of dead neurons.
- **D.** It eliminates the need for backpropagation.

---

## Topics covered

**Syllabus unit:** 1.3 Activation Functions

- ReLU vs Leaky ReLU at z = −3, Q1
- Why softmax exponentiates logits before normalising, Q2
- ELU at z = −2 vs ReLU, Q3
