# Xavier Initilization, He initilization, Convolutional Neural Networks, CNN Funda ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 23 Sep 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/68bxrbp5n3h5
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** CNN Fundamentals, Filters / Kernels

---

## Questions

### Question 1/6

Why does stacking multiple convolutional layers with small filters (e.g., several 3x3 layers) increase a neuron's effective receptive field on the original input, even though each individual filter only looks at a 3x3 region?

- **A.** Each layer's output neuron depends only on a 3x3 region of the previous layer, but since that previous layer's neurons themselves each depend on a 3x3 region of the layer before it, the effective region of the ORIGINAL input that influences a deep neuron grows with each additional layer
- **B.** Stacking layers has no effect on receptive field; only the size of the first filter matters
- **C.** Receptive field only grows when pooling layers are used, never from convolution alone
- **D.** Each additional convolutional layer resets the receptive field back to 1x1

---

### Question 2/6

In a convolutional neural network, what is the basic function of a filter (kernel) when it is convolved across an input image?

- **A.** It randomly shuffles pixel values to add noise for regularization
- **B.** It slides across the input computing a weighted sum (dot product) over a local patch at each position, producing a single output value that detects a particular local pattern such as an edge or texture
- **C.** It converts every input image into a one-dimensional vector before feature extraction.
- **D.** It removes the need for any learnable parameters in the network

---

### Question 3/6

A 7x7 input is convolved with a 3x3 filter using stride 1. With "valid" (no) padding, the output is 5x5. What padding scheme would instead produce a 7x7 output (i.e., preserve the spatial dimensions), and why is this useful?

- **A.** "Same" padding, which adds enough zero-padding around the border so the output spatial size matches the input size, useful for building deep networks without repeatedly shrinking feature maps
- **B.** Doubling the stride to 2, which increases the output size back to 7x7
- **C.** Using a 1x1 filter instead, which always preserves size regardless of padding
- **D.** Padding has no effect on output spatial dimensions, only on the number of channels

---

### Question 4/6

Increasing the stride of a convolutional filter from 1 to 2 (with the same filter size and padding) has what effect on the output feature map?

- **A.** The output feature map becomes larger since larger strides sample more positions
- **B.** The output feature map becomes roughly half the spatial size in each dimension, since the filter skips every other position, effectively downsampling the input while reducing computation
- **C.** Stride only affects the number of channels in the output, not spatial size
- **D.** Stride has no effect on the output; it only changes the filter's weights

---

### Question 5/6

Pooling layers (such as max pooling) are often credited with helping CNNs achieve a degree of translation invariance. What does this mean, and how does pooling contribute to it?

- **A.** Translation invariance means the network's output stays IDENTICAL to small shifts of the input pattern; pooling contributes by summarizing a local neighborhood into one value (e.g., the max), so small positional shifts of a feature within that neighborhood do not change the pooled output
- **B.** Translation invariance means the network can classify images regardless of their content, and pooling has no relationship to this property
- **C.** Translation invariance requires removing all convolutional layers and using only pooling
- **D.** Pooling increases spatial resolution, which is what causes translation invariance

---

### Question 6/6

VGG is often described as a philosophical successor to AlexNet that simplified CNN design by using only small 3x3 convolutional filters stacked in depth, rather than the larger filters (e.g., 11x11, 5x5) used in early AlexNet layers. What was the key architectural insight behind this design choice?

- **A.** Stacking multiple small 3x3 filters can achieve the same receptive field as one larger filter while using fewer parameters and adding more non-linear activations in between, which increases representational power for a similar or lower computational cost
- **B.** Small filters were used purely to reduce the number of layers in the network
- **C.** VGG replaced convolution entirely with fully connected layers throughout the network
- **D.** Larger filters always outperform smaller filters in every CNN architecture, so VGG's choice was a step backward

---

## Topics covered

**Syllabus units:** 4.1 CNN Fundamentals; 4.2 Pooling, Receptive Field & Translation Invariance; 4.3 Classic Architectures

- Stacked 3×3 layers grow the effective receptive field, Q1
- What a filter (kernel) does when convolved over an image, Q2
- 'Same' padding preserves spatial size (7×7 → 7×7), Q3
- Stride 2 shrinks the output feature map, Q4
- Pooling and translation invariance, Q5
- VGG's design: stacks of small 3×3 filters instead of large ones, Q6
