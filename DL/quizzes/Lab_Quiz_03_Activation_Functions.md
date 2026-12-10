# Activation Functions, Sigmoid, Tanh - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 18 Aug 2026
- **Questions:** 2
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/02yin1vfl6xk
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Sigmoid, Tanh

---

## Questions

### Question 1/2

The sigmoid activation function is defined as σ(z) = 1 / (1 + e⁻ᶻ)  
find σ(0) and explain its significance in the shape and symmetry of the sigmoid function.

- **A.** 0.5 — it is the inflection point of the S-curve, where the gradient is at its maximum (0.25)
- **B.** 1 — sigmoid saturates immediately at the origin
- **C.** 0 — sigmoid always starts at zero
- **D.** -0.5 — sigmoid is centered below zero

---

### Question 2/2

The tanh activation function maps any input to a value between −1 and +1. As the input becomes very large and positive (for example, z=5), the output of tanh(z) approaches +1.  

What is the most important implication of this behavior during neural network training?

- **A.** The neuron remains in the linear region, so gradients stay large and learning becomes faster.
- **B.** The neuron saturates near +1, causing its gradient to become very small, which slows or even stops learning during backpropagation.
- **C.** The output continues increasing beyond +1, leading to exploding gradients.
- **D.** The neuron produces random outputs, making the model unstable.

---

## Topics covered

**Syllabus unit:** 1.3 Activation Functions

- Sigmoid at 0 (= 0.5) and the curve's symmetry, Q1
- Tanh saturation at large inputs and its effect on gradients, Q2
