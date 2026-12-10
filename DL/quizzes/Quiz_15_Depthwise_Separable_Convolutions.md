# Depthwise Separable Convolutions, Transfer Learning, Pretrained Models, Feature  ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 19 Oct 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/lwrvq4bpajnv
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Transfer Learning, Depthwise Separable Convolutions, Pretrained Models, Feature Extraction, Layer Freezing

---

## Questions

### Question 1/6

What does it mean to use a 'pretrained model' in transfer learning?

- **A.** Training a brand-new model from randomly initialized weights on your target dataset
- **B.** Using a model architecture without ever training its weights
- **C.** Manually setting all weights to zero before training
- **D.** Starting from a model whose weights were already learned on a large, typically different, dataset, then adapting it to your target task

---

### Question 2/6

When using a pretrained CNN purely for 'feature extraction,' what is the typical workflow?

- **A.** Retrain every layer of the pretrained network from scratch on the new dataset
- **B.** Discard the convolutional base entirely and keep only the original classifier head
- **C.** Remove the original classifier head, keep the convolutional base's weights fixed, and train only a new classifier on top of the extracted features
- **D.** Randomly reinitialize the convolutional base before extracting features

---

### Question 3/6

What does 'freezing' a layer mean during fine-tuning of a pretrained model?

- **A.** The layer's weights are excluded from gradient updates, so they stay fixed at their pretrained values during training
- **B.** The layer's weights are set to update at a much higher learning rate than other layers
- **C.** The layer is physically removed from the network
- **D.** The layer's activation function is replaced with the identity function

---

### Question 4/6

What is the primary purpose of data augmentation techniques such as random flips, rotations, and crops during CNN training?

- **A.** To reduce the size of the training dataset for faster training
- **B.** To artificially increase the diversity of training examples, helping the model generalize better and reducing overfitting
- **C.** To remove noisy or mislabeled samples from the dataset
- **D.** To convert the dataset into a format compatible with pretrained models

---

### Question 5/6

A depthwise separable convolution splits a standard convolution into a depthwise step and a pointwise step. Why does this reduce computational cost compared to a standard convolution?

- **A.** It skips the depthwise step entirely, using only 1×1 convolutions
- **B.** It applies a single filter per input channel (depthwise) followed by 1×1 convolutions to combine channels (pointwise), avoiding the full cross-channel, cross-spatial multiplication of a standard convolution
- **C.** It removes the need for padding, which is the main computational bottleneck
- **D.** It increases the number of filters used per layer to compensate for lower accuracy

---

### Question 6/6

You are fine-tuning a pretrained CNN on a small, domain-specific dataset that is fairly different from the original pretraining dataset. Which strategy is generally most appropriate?

- **A.** Freeze all layers including the classifier head, so nothing is ever updated
- **B.** Freeze the early layers (generic, low-level features) and fine-tune the later layers plus the new classifier head, since deeper features are more task/domain-specific
- **C.** Freeze only the classifier head and randomly reinitialize all convolutional layers
- **D.** Never freeze any layers, always train the entire network from scratch regardless of dataset size

---

## Topics covered

**Syllabus units:** 4.5 Transfer Learning & Data Augmentation; 4.4 Depthwise Separable Convolutions

- What a pretrained model is, Q1
- Feature extraction workflow with a frozen pretrained CNN, Q2
- Freezing layers during fine-tuning, Q3
- Purpose of data augmentation (flips, rotations, crops), Q4
- Fine-tuning strategy for a small dataset that differs from the pretraining data, Q6
- Why depthwise separable convolution is cheaper, Q5
