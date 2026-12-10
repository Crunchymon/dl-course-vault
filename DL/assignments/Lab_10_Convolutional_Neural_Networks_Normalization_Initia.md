# Convolutional Neural Networks, Normalization & Initialization, Batch normalizati ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Implementing a simple CNN in PyTorch from scratch

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** CNN Fundamentals

**Original link:** https://my.newtonschool.co/playground/newton-box/n0x0zrln42ta/

Implement a simple CNN from scratch in PyTorch for classifying images from the CIFAR-10 dataset. Your network should have:  
2 convolutional layers (with ReLU + MaxPooling)  
1 fully connected hidden layer  
Softmax output layer for 10-class classification

---

### Question 2/2: Custom PyTorch CNN Block with Summary

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** CNN Fundamentals

**Original link:** https://my.newtonschool.co/playground/newton-box/fitsw9jbj0af/

*Write a PyTorch function that takes the following arguments and returns a custom nn.Sequential CNN block:*

|     *def conv_block(in_channels, out_channels, kernel_size, stride=1, padding=1):        # your code here*    |
|---|  

*This block should include a convolution layer, batch normalization, ReLU activation, and max pooling.*

*Test it: Use conv_block(3, 64, 3) and print the summary.*

---

## Topics covered

**Syllabus unit:** 4.1 CNN Fundamentals

- Simple CNN for CIFAR-10 (2 conv + ReLU + max-pool, 1 FC), Q1
- Reusable nn.Sequential conv block with a summary, Q2
