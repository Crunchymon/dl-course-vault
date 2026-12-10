# ELU, GELU, Softmax Function, Loss Functions - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 17 Aug 2026
- **Questions:** 2
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/6q8p9lpddgz1
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** ELU, Softmax Function

---

## Questions

### Question 1/2

In the lab you computed ELU at z = -2 with alpha = 1, using the formula alpha*(e^z - 1). What is the approximate output (to 2 decimals), and how does this compare with what ReLU would give for the same input?

- **A.** It removes all nonlinearity from the network entirely.
- **B.** It guarantees that the loss function becomes convex.
- **C.** It pushes the mean activation closer to zero (reducing bias shift), which can speed up learning, while maintaining a non-zero gradient for z<0, thereby reducing the likelihood of dead neurons.
- **D.** It eliminates the need for backpropagation.

---

### Question 2/2

Why is softmax typically applied only at the output layer of a multi-class classifier, rather than in hidden layers?

- **A.** Softmax normalizes outputs into a probability distribution summing to 1, which is meaningful for choosing one class among many, but would destroy independent, useful feature signals if forced onto hidden layer activations
- **B.** Softmax only works when inputs are already binary
- **C.** Softmax cannot be differentiated, so it is incompatible with backpropagation
- **D.** Softmax always outputs exactly zero for any negative logit

---

## Topics covered

**Syllabus unit:** 1.3 Activation Functions

- ELU at z = −2 with α = 1 (≈ −0.86) compared with ReLU (0), Q1
- Why softmax is used only at the multi-class output layer, Q2
