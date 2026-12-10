# VGG, Deep CNN Architectures, The Shattered Gradients Problem, Residual Connectio ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 26 Oct 2026
- **Questions:** 20
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/d4dbrszi1ass
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Transfer Learning

---

## Questions

### Question 1/20

Random rotations and horizontal flips are applied to training images, while validation images receive only fixed preprocessing. What is the main reason?

- **A.** Augmentation increases the number of batches in every training epoch.
- **B.** Augmentation exposes varied inputs while validation measures performance consistently.
- **C.** Augmentation balances class frequencies while validation preserves their original proportions.
- **D.** Augmentation changes the training labels while validation keeps the original labels.

---

### Question 2/20

A PyTorch CNN receives grayscale images prepared using images.reshape(-1, 1, 28, 28). What does the 1 represent?

- **A.** One image in each training batch
- **B.** One grayscale channel per image
- **C.** One convolutional filter in the model
- **D.** One target class for all images

---

### Question 3/20

An Optuna objective trains a CNN and returns its validation accuracy: study = optuna.create_study(direction="maximize") study.optimize(objective, n_trials=50) What does n_trials=50 mean?

- **A.** Train one CNN for exactly 50 epochs.
- **B.** Evaluate each CNN on exactly 50 validation batches.
- **C.** Run the objective 50 times with sampled hyperparameter configurations.
- **D.** Train 50 CNNs simultaneously with identical hyperparameter configurations.

---

### Question 4/20

During CNN training, a student removes optimizer.zero_grad() but keeps these steps for every batch: outputs = model(images) loss = criterion(outputs, labels) loss.backward() optimizer.step() What happens to the gradients?

- **A.** They are automatically cleared by optimizer.step().
- **B.** They are replaced by each new loss.backward() call.
- **C.** They remain fixed after the first parameter update.
- **D.** They accumulate across batches unless explicitly cleared.

---

### Question 5/20

A CNN contains both Dropout and Batch Normalization with default settings. A student evaluates it using torch.no_grad() but forgets to call model.eval() after training. What happens?

- **A.** Dropout becomes inactive, but Batch Normalization uses batch statistics.
- **B.** Dropout stays active, but Batch Normalization uses running statistics.
- **C.** Dropout stays active, and Batch Normalization uses batch statistics.
- **D.** Dropout becomes inactive, and Batch Normalization uses running statistics.

---

### Question 6/20

A dataset is split into training and test sets. Optuna repeatedly evaluates models on the test set and uses those scores to select the best hyperparameters. Which change would make the final performance estimate more reliable?

- **A.** Select hyperparameters using training accuracy and report that same accuracy.
- **B.** Shuffle the test set before every trial and retain its highest accuracy.
- **C.** Increase the number of trials and average the five highest test accuracies.
- **D.** Tune on a validation set and evaluate the selected model on an untouched test set.

---

### Question 7/20

A CNN produces an output tensor of shape (32, 10) for a batch of 32 images. Predictions are obtained using: _, predicted = torch.max(outputs, dim=1) What does predicted contain?

- **A.** The highest class score for each of the 32 images.
- **B.** The image index with the highest score for each class.
- **C.** The class index with the highest score for each image.
- **D.** The probability assigned to the true class for each image.

---

### Question 8/20

An RGB image is stored as a NumPy array with shape (32, 32, 3). A student replaces permute(2, 0, 1) with reshape(3, 32, 32) before sending it to a PyTorch CNN. Which statement is correct?

- **A.** Both operations preserve the same channel and pixel arrangement.
- **B.** reshape changes the shape but does not correctly reorder the RGB axes.
- **C.** permute averages the colour channels, whereas reshape preserves them.
- **D.** reshape normalizes the pixel values, whereas permute only reorders them.

---

### Question 9/20

A 50,000-image training set is split into 40,000 training and 10,000 validation images. An independent test set contains 10,000 images. Tuning uses fixed subsets of 12,000 training and 3,000 validation images. Which allocation correctly describes tuning?

- **A.** Use 12,000 images to update weights and 3,000 test images to rank trials.
- **B.** Use 3,000 images to update weights and 12,000 training images to rank trials.
- **C.** Use all 15,000 subset images to update weights and rank trials on training accuracy.
- **D.** Use 12,000 images to update weights and 3,000 validation images to rank trials.

---

### Question 10/20

A CNN receives a batch of 64 RGB images of size 32 × 32. Two blocks each use a stride-1 convolution with same padding followed by 2 × 2 max pooling with stride 2. The convolutions output 32 and 64 channels, respectively. What tensor shape enters the first Linear layer after nn.Flatten()?

- **A.** (64, 4,096)
- **B.** (64, 16,384)
- **C.** (64, 12,288)
- **D.** (1, 262,144)

---

### Question 11/20

A single RGB image has shape (32, 32, 3). After permute(2, 0, 1), the prediction code applies unsqueeze(0). What changes?

- **A.** The tensor becomes (3, 1, 32, 32), adding a dimension after channels.
- **B.** The tensor becomes (1, 32, 32, 3), restoring the original axis order.
- **C.** The tensor becomes (3, 32, 32, 1), adding a trailing output dimension.
- **D.** The tensor becomes (1, 3, 32, 32), adding a leading batch dimension.

---

### Question 12/20

A CNN processes 28 × 28 images through two consecutive blocks. Each block contains nn.Conv2d(..., out_channels=32, kernel_size=3, padding="same"), nn.ReLU(), nn.BatchNorm2d(32), and nn.MaxPool2d(kernel_size=2, stride=2). The convolutions use stride 1. How many features does each image have immediately after flattening the second block's output?

- **A.** 32 × 14 × 14 = 6,272
- **B.** 64 × 7 × 7 = 3,136
- **C.** 32 × 7 × 7 = 1,568
- **D.** 32 × 28 × 28 = 25,088

---

### Question 13/20

A CNN classifies images into 10 mutually exclusive classes using nn.CrossEntropyLoss(). Each target is an integer class index from 0 to 9. What should the final layer pass directly to this loss function?

- **A.** Ten sigmoid outputs representing independent probabilities
- **B.** Ten raw logits representing class scores
- **C.** Ten softmax outputs representing class probabilities
- **D.** One integer representing the predicted class

---

### Question 14/20

A CNN with Dropout and default Batch Normalization is evaluated after every training epoch using model.eval(). Before the next epoch, the training function calls model.train(). Why is this necessary?

- **A.** It reinitializes the learned weights before the next backward pass.
- **B.** It restores Dropout and Batch Normalization to training behaviour.
- **C.** It clears stored gradients before the first batch of the next epoch.
- **D.** It moves model parameters back to the device used for training.

---

### Question 15/20

A learning rate is searched using trial.suggest_float("learning_rate", 1e-4, 3e-2, log=True). What does log=True specify?

- **A.** The learning rate is reduced logarithmically after every training epoch.
- **B.** Only powers of ten within the specified search interval can be selected.
- **C.** The selected value is a logarithm that must be exponentiated before use.
- **D.** The search uses logarithmic spacing and returns an actual learning rate.

---

### Question 16/20

After tuning on a 12,000-image training subset, a fresh CNN is created using study.best_params and trained on the full 40,000-image training split. Which statement correctly describes the transfer from tuning to final training?

- **A.** The best trial's learned weights are copied, while its hyperparameters are discarded.
- **B.** The selected hyperparameters are reused, while the new CNN learns fresh weights.
- **C.** The best trial's optimizer state is copied, while all selected settings are resampled.
- **D.** The new CNN keeps the subset-trained weights and learns only from validation data.

---

### Question 17/20

An Optuna objective creates a fresh CNN and optimizer inside every trial. A student instead creates them once outside the objective and reuses them across trials. What is the main problem?

- **A.** Later scores depend on earlier training, confounding hyperparameter comparisons.
- **B.** Later trials cannot generate predictions because the model already has weights.
- **C.** Validation batches automatically become training batches after the first trial.
- **D.** Each optimizer update resets the hyperparameters selected by the current trial.

---

### Question 18/20

During training, nn.BatchNorm2d(64) receives a tensor with shape (32, 64, 8, 8). How are the mean and variance used for normalization calculated?

- **A.** One pair per image, using all its channels and spatial positions.
- **B.** One pair per spatial position, using all images and channels.
- **C.** One pair per channel, using all images and spatial positions.
- **D.** One pair for the tensor, using all images, channels and positions.

---

### Question 19/20

An Optuna trial allows two training epochs with epoch indices 0 and 1. It reports validation accuracy and checks pruning only after each epoch. The pruner has n_warmup_steps=1. Assuming the startup-trial requirement is met, what is the earliest point at which this trial can be pruned?

- **A.** Before the first epoch, based on the sampled learning rate.
- **B.** After epoch index 0, before the second epoch starts.
- **C.** After epoch index 1, once both scheduled epochs have run.
- **D.** Only after returning the final accuracy to the study.

---

### Question 20/20

An Optuna study uses MedianPruner(), but its objective reports accuracy only by returning it after training finishes. No intermediate results or pruning checks are included. What happens?

- **A.** The pruner stops trials automatically when training loss increases.
- **B.** Trials finish their training because no intermediate pruning checks occur.
- **C.** The pruner stops half the trials after comparing their final accuracies.
- **D.** Trials stop whenever their accuracy falls below the best completed trial.

---

## Topics covered

**Syllabus units:** 4.1 CNN Fundamentals; 3.5 Hyperparameter Tuning (Optuna) & Data Splits; 3.3 Dropout & Batch Normalisation; 4.5 Data Augmentation; 2.7 PyTorch Training Workflow

- Augmentation on training images only, Q1
- Channel dimension in reshape(-1, 1, 28, 28), Q2
- permute vs reshape for HWC → CHW, Q8
- unsqueeze(0) adds the batch dimension, Q11
- Shape after two conv + pool blocks, Q10, Q12
- Optuna n_trials, Q3
- Tuning on the test set gives an optimistic estimate; use a validation split, Q6
- Allocating train, validation and test subsets, Q9
- log=True sampling, Q15
- Retraining with study.best_params on the full split, Q16
- Fresh model and optimiser in every trial, Q17
- MedianPruner with n_warmup_steps, and with no intermediate reports, Q19, Q20
- Removing optimizer.zero_grad() makes gradients accumulate, Q4
- torch.max(outputs, dim=1) gives predicted class indices, Q7
- CrossEntropyLoss takes raw logits, Q13
- Forgetting model.eval() with dropout and batch norm, Q5
- model.train() before the next epoch, Q14
- BatchNorm2d statistics over (N, H, W) per channel, Q18
