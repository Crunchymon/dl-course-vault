# Residual Connections, ResNet, Inception Networks, Depthwise Separable Convolutio ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 05 Oct 2026
- **Questions:** 4
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/yu9ttvmeoueq
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Residual Connections, ResNet, Inception Networks

---

## Questions

### Question 1/4

In a residual (skip) connection, if F(x) is the output of a stack of convolutional layers applied to input x, what is the output y of the residual block?

- **A.** y = F(x)
- **B.** y = F(x) + x
- **C.** y = F(F(x))
- **D.** y = x - F(x)

---

### Question 2/4

Why do identity shortcut connections in ResNet help mitigate the vanishing gradient / degradation problem in very deep networks?

- **A.** They increase the number of trainable parameters, giving the optimizer more freedom
- **B.** The identity path lets gradients flow backward directly and unmodified, so even if F(x)'s gradient shrinks, the total gradient at that layer doesn't vanish
- **C.** They replace backpropagation with a faster forward-only training method
- **D.** They normalize activations to have zero mean and unit variance at every layer

---

### Question 3/4

An Inception module applies 1×1, 3×3, and 5×5 convolutions (plus pooling) in parallel on the same input and concatenates their outputs. What is the main motivation for this design?

- **A.** To reduce the total number of layers needed in the network
- **B.** To capture features at multiple spatial scales simultaneously, while 1×1 convolutions reduce channel depth to control computational cost
- **C.** To force the network to only learn edge-detector-like filters
- **D.** To eliminate the need for any pooling layers in the network

---

### Question 4/4

In a residual block, a stack of convolutional layers computes F(x) = 2 for a given input x = 5. What is the residual block's output y = F(x) + x?

- **A.** y = 2
- **B.** y = 5
- **C.** y = 7
- **D.** y = 10

---

## Topics covered

**Syllabus unit:** 4.4 ResNet, Inception & Depthwise Separable Convolutions

- Residual block output y = F(x) + x, Q1, Q4
- Identity shortcuts ease vanishing gradients and the degradation problem, Q2
- Inception module: parallel multi-scale convolutions, Q3
