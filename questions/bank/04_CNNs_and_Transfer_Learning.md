# Unit 4: CNNs, vision and transfer learning: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [4.1 CNN fundamentals (filters, stride, padding, shapes)](#41-cnn-fundamentals-filters-stride-padding-shapes): 16 MCQ, 8 coding
- [4.2 Pooling, receptive field, translation invariance](#42-pooling-receptive-field-translation-invariance): 7 MCQ, 0 coding
- [4.3 AlexNet, VGG, shattered gradients](#43-alexnet-vgg-shattered-gradients): 4 MCQ, 0 coding
- [4.4 ResNet, Inception, depthwise separable](#44-resnet-inception-depthwise-separable): 7 MCQ, 1 coding
- [4.5 Transfer learning & data augmentation](#45-transfer-learning--data-augmentation): 7 MCQ, 5 coding

---

## 4.1 CNN fundamentals (filters, stride, padding, shapes)

### 4.1 · Objective questions

#### 4.1-Q1

*Source: [Mid Sem quiz Q19](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 6 XP*

**Question:**

Consider a single-channel grayscale image *I* containing a sharp horizontal boundary where the top half of the image consists of bright pixels (value = 200) and the bottom half consists of dark pixels (value = 20).

A 2D convolutional layer applies the following 3×3 kernel *K* to this image (using standard 2D cross-correlation without flipping, stride = 1, bias = 0):

**K = **

|  1 |  2 |  1 |
|---|---|---|
|  0 |  0 |  0 |  
|  -1 |  -2 |  -1 |  

Immediately following this convolution, the resulting feature map is passed through a ReLU activation function: `ReLU(z) = max(0, z)`.

An engineer analyzes the activation output at pixels directly along the horizontal edge boundary. Which of the following best describes the output behavior of the feature map, and what underlying property of the filter/activation interaction causes it?

- **A.** The ReLU feature map produces strong positive activation values along the horizontal boundary when transitioning from top (bright) to bottom (dark), but outputs exactly zero when transitioning from top (dark) to bottom (bright) due to filter polarity.
- **B.** The filter acts as a vertical edge detector (Gx), so it outputs zero along the horizontal boundary regardless of brightness direction before or after ReLU. So it should be used in early layers of the network to detect high level features before we pass the feature maps to the next layer.
- **C.** The filter output produces identical non-zero activation magnitudes for both top-to-bottom bright-to-dark and dark-to-bright transitions, as ReLU preserves absolute magnitude differences.
- **D.** The filter smoothing row [1, 2, 1] cancels out the gradient computation along the boundary, producing zero activation across the entire output feature map.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Because the filter gives a positive sign for top-to-bottom bright-to-dark transitions and a negative sign for dark-to-bright transitions, the ReLU function clips the negative output to zero. As a result, the feature map fires strongly for one edge direction but completely ignores the opposite direction.

</details>

#### 4.1-Q2

*Source: [Mid Sem quiz Q20](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

The stride of a convolutional layer is changed from 1 to 2 while the kernel size and channel counts stay the same. What happens to the number of learnable parameters?

- **A.** It stays the same
- **B.** It halves
- **C.** It doubles
- **D.** It drops to a quarter

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** The number of parameters (kernel weights and biases) depends only on the kernel size and channel counts. Stride changes how many positions the same weights are applied at, which affects the output size, not the parameter count.

</details>

#### 4.1-Q3

*Source: [Mid Sem quiz Q21](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

In a convolution, what does “valid” padding mean?

- **A.** No padding; only fully-fitting kernel positions are kept
- **B.** Padding is chosen so the output size equals the input size
- **C.** Padding is added only on the right and bottom edges
- **D.** The input is mirrored at its edges before convolving

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** A “valid” convolution uses no padding and keeps only the positions where the whole kernel lies inside the input, so the output is smaller than the input. The second option describes “same” padding, and the last describes reflection padding.

</details>

#### 4.1-Q4

*Source: [Mid Sem quiz Q22](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A CNN applies the same learned filter across an entire image. In the resulting feature map, locations P and Q have activation values of **8.2** and **0.4**, respectively. Assume the same activation function and no normalization is applied between the convolution and the feature map.A researcher makes four interpretations of these observations. Which interpretation is the most technically justified?

- **A.** The image region corresponding to P matches the pattern represented by the filter more strongly than the region corresponding to Q.
- **B.** The image region corresponding to P necessarily contains greater pixel intensity than the region corresponding to Q.
- **C.** The image region corresponding to P contains more visual information because its feature-map value is numerically larger.
- **D.** The image region corresponding to P contributes more strongly to every later CNN layer because its activation value is larger.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** A feature-map value indicates how strongly the local input region responds to the particular learned filter. Therefore, the larger activation at P provides evidence that the local pattern around P matches the feature detected by that filter more strongly.

</details>

#### 4.1-Q5

*Source: [Quiz 12 Q2](../../DL/quizzes/Quiz_12_Xavier_Initilization.md)*

In a convolutional neural network, what is the basic function of a filter (kernel) when it is convolved across an input image?

- **A.** It randomly shuffles pixel values to add noise for regularization
- **B.** It slides across the input computing a weighted sum (dot product) over a local patch at each position, producing a single output value that detects a particular local pattern such as an edge or texture
- **C.** It converts every input image into a one-dimensional vector before feature extraction.
- **D.** It removes the need for any learnable parameters in the network

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** A filter slides over the image and takes a dot product with each local patch to detect a pattern.

</details>

#### 4.1-Q6

*Source: [Quiz 12 Q3](../../DL/quizzes/Quiz_12_Xavier_Initilization.md)*

A 7x7 input is convolved with a 3x3 filter using stride 1. With "valid" (no) padding, the output is 5x5. What padding scheme would instead produce a 7x7 output (i.e., preserve the spatial dimensions), and why is this useful?

- **A.** "Same" padding, which adds enough zero-padding around the border so the output spatial size matches the input size, useful for building deep networks without repeatedly shrinking feature maps
- **B.** Doubling the stride to 2, which increases the output size back to 7x7
- **C.** Using a 1x1 filter instead, which always preserves size regardless of padding
- **D.** Padding has no effect on output spatial dimensions, only on the number of channels

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** "Same" padding (p = 1 for a 3×3 filter) keeps 7×7, so depth does not shrink the maps.

</details>

#### 4.1-Q7

*Source: [Quiz 12 Q4](../../DL/quizzes/Quiz_12_Xavier_Initilization.md)*

Increasing the stride of a convolutional filter from 1 to 2 (with the same filter size and padding) has what effect on the output feature map?

- **A.** The output feature map becomes larger since larger strides sample more positions
- **B.** The output feature map becomes roughly half the spatial size in each dimension, since the filter skips every other position, effectively downsampling the input while reducing computation
- **C.** Stride only affects the number of channels in the output, not spatial size
- **D.** Stride has no effect on the output; it only changes the filter's weights

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Stride 2 roughly halves the height and width.

</details>

#### 4.1-Q8

*Source: [Lab Quiz 11 Q2](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In a Convolutional Neural Network, a 2D convolution layer is preferred over a fully-connected layer for image input mainly because it:

- **A.** Flattens the image into a 1D vector before processing, reducing memory use
- **B.** Slides the same small filter across all positions, preserving spatial structure and sharing weights
- **C.** Guarantees the output has more channels than the input
- **D.** Removes the need for any non-linear activation function

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The same small filter is shared across positions and spatial structure is kept.

</details>

#### 4.1-Q9

*Source: [Lab Quiz 11 Q3](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In a convolutional layer such as `nn.Conv2d(32, 64, kernel_size=3, ...)`, what determines the number of feature maps (channels) in the output?

- **A.** The kernel size (here 3×3)
- **B.** The number of filters the layer learns (here 64)
- **C.** The height and width of the input image
- **D.** The stride of the convolution

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Output channels = number of filters (64).

</details>

#### 4.1-Q10

*Source: [Lab Quiz 11 Q9](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

A grayscale image of shape `(1, 28, 28)` is passed through `nn.Conv2d(1, 32, kernel_size=3, padding='same')` with stride 1. What is the output shape?

- **A.** `(32, 26, 26)`
- **B.** `(32, 28, 28)`
- **C.** `(1, 28, 28)`
- **D.** `(32, 14, 14)`

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** "Same" padding keeps 28×28; 32 filters give (32, 28, 28).

</details>

#### 4.1-Q11

*Source: [Lab Quiz 11 Q11](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

A CNN's convolutional stack outputs a tensor of shape `(64, 7, 7)` per image. Before the first `nn.Linear` layer, the tensor is flattened. What `in_features` must that `Linear` layer use?

- **A.** `64`
- **B.** `448`
- **C.** `3136`
- **D.** `784`

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** 64 × 7 × 7 = 3136.

</details>

#### 4.1-Q12

*Source: [Lab Quiz 12 Q2](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A PyTorch CNN receives grayscale images prepared using images.reshape(-1, 1, 28, 28). What does the 1 represent?

- **A.** One image in each training batch
- **B.** One grayscale channel per image
- **C.** One convolutional filter in the model
- **D.** One target class for all images

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** One grayscale channel.

</details>

#### 4.1-Q13

*Source: [Lab Quiz 12 Q8](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

An RGB image is stored as a NumPy array with shape (32, 32, 3). A student replaces permute(2, 0, 1) with reshape(3, 32, 32) before sending it to a PyTorch CNN. Which statement is correct?

- **A.** Both operations preserve the same channel and pixel arrangement.
- **B.** reshape changes the shape but does not correctly reorder the RGB axes.
- **C.** permute averages the colour channels, whereas reshape preserves them.
- **D.** reshape normalizes the pixel values, whereas permute only reorders them.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** reshape only reinterprets the flat data; permute actually moves the channel axis.

</details>

#### 4.1-Q14

*Source: [Lab Quiz 12 Q10](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A CNN receives a batch of 64 RGB images of size 32 × 32. Two blocks each use a stride-1 convolution with same padding followed by 2 × 2 max pooling with stride 2. The convolutions output 32 and 64 channels, respectively. What tensor shape enters the first Linear layer after nn.Flatten()?

- **A.** (64, 4,096)
- **B.** (64, 16,384)
- **C.** (64, 12,288)
- **D.** (1, 262,144)

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** 32 → 16 → 8 spatially with 64 channels at the end: 64 × 8 × 8 = 4096 per image, batch 64.

</details>

#### 4.1-Q15

*Source: [Lab Quiz 12 Q11](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A single RGB image has shape (32, 32, 3). After permute(2, 0, 1), the prediction code applies unsqueeze(0). What changes?

- **A.** The tensor becomes (3, 1, 32, 32), adding a dimension after channels.
- **B.** The tensor becomes (1, 32, 32, 3), restoring the original axis order.
- **C.** The tensor becomes (3, 32, 32, 1), adding a trailing output dimension.
- **D.** The tensor becomes (1, 3, 32, 32), adding a leading batch dimension.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** unsqueeze(0) adds a batch dimension: (1, 3, 32, 32).

</details>

#### 4.1-Q16

*Source: [Lab Quiz 12 Q12](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

A CNN processes 28 × 28 images through two consecutive blocks. Each block contains nn.Conv2d(..., out_channels=32, kernel_size=3, padding="same"), nn.ReLU(), nn.BatchNorm2d(32), and nn.MaxPool2d(kernel_size=2, stride=2). The convolutions use stride 1. How many features does each image have immediately after flattening the second block's output?

- **A.** 32 × 14 × 14 = 6,272
- **B.** 64 × 7 × 7 = 3,136
- **C.** 32 × 7 × 7 = 1,568
- **D.** 32 × 28 × 28 = 25,088

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** 28 → 14 → 7 with 32 channels: 32 × 7 × 7 = 1568.

</details>

### 4.1 · Coding questions

#### 4.1-C1: Padding-Invariant CNN for Variable-Size Images

*Source: [Mid Sem coding paper Q3](../../DL/contests/Deep_Learning_Mid_Sem_Assignment.md) · **asked in an exam***

**Type:** Newton Box · **Portal topic tag:** Convolutional Neural Network (CNN)

**Original link:** https://my.newtonschool.co/playground/newton-box/ybmfx074avys/

**Padding-Invariant CNN for Variable-Size Images**

Priya is batching grayscale inspection images that have different heights and widths. To put them in one tensor, each batch is zero-padded to its largest image. A careless CNN then averages over padded pixels too, so a small image gets *different* logits depending on how large its batch neighbours are. Complete the dataset, collator, loader and model using **PyTorch** so that every image receives exactly the logits it would get if it were processed alone.

**Input**

All tensors are on CPU. `records` is a non-empty list of `(image, label)` pairs. Each image is a float32 tensor of shape `[1, H, W]` with 7 ≤ H, W ≤ 40 (values may be negative); each label is an integer in [0, K), with 2 ≤ K ≤ 5. Inputs must not be modified.

**What to complete**

- `RaggedImages(records)` — a `torch.utils.data.Dataset` whose `__getitem__` returns the i-th `(image, label)` pair, in the original order.
- `pad_collate(batch)` — returns `(images, sizes, labels)`:

   - `images`: float32 `[B, 1, Hmax, Wmax]`, each image zero-padded on the **right and bottom** only, up to the largest height/width in that batch;
   - `sizes`: long `[B, 2]` holding each image's original `(H, W)`;
   - `labels`: long `[B]`. Sample order is preserved.

- `make_loader(records, batch_size)` — a real `DataLoader` over `RaggedImages` using `pad_collate`, with `shuffle=False`, `drop_last=False`, `num_workers=0`.
- `PaddingInvariantCNN(num_classes)` — an `nn.Module` with exactly these learnable layers:

   - `conv1 = nn.Conv2d(1, 4, 3, stride=2, padding=0)`
   - `conv2 = nn.Conv2d(4, 6, 3, stride=1, padding=0)`
   - `head = nn.Linear(6, num_classes)`
`forward(images, sizes)` applies `conv1 → ReLU → conv2 → ReLU` **once on the whole padded batch**, then averages each image's conv2 activations over only the spatial positions that come from its real pixels, and returns raw logits `[B, K]` from `head`.

**The key idea**

An unpadded convolution with kernel `k` and stride `s` turns an input length `n` into `(n − k) // s + 1`. Applying this rule through both convolutions to an image's original `(H, W)` tells you how many conv2 rows and columns are valid for it. Because of right/bottom padding, those valid positions are always the top-left block of the conv2 map. Everything outside that block comes from padding and must be ignored, even though the convolution biases make it nonzero. Derive the valid region from `sizes`, never from pixel values.

Example: images of shape `[1,7,9]` and `[1,12,8]` collate to `[2,1,12,9]` with sizes `[[7,9],[12,8]]`. Their valid conv2 grids are 1×2 and 3×1. The output is `[2,K]`.

**Rules**

- No resizing, cropping, or running the CNN separately per image — each conv layer runs once per batch.
- No softmax, normalization layers, extra learnable layers, or `.detach()`. All parameters must receive gradients, and padded pixels must receive **zero** gradient.
- Must work for singleton batches, odd and even sizes, the minimum size 7×7, any sample order and an incomplete final batch.

**Useful PyTorch tools (not in order; not all required)**

- `torch.utils.data.Dataset`, `DataLoader(..., collate_fn=...)`
- `F.pad(x, (left, right, top, bottom))`, `torch.stack`, `torch.tensor(..., dtype=torch.long)`
- `tensor.shape[-2:]`, `tensor.max(dim=0).values`, `.tolist()`
- `nn.Conv2d`, `nn.Linear`, `F.relu`
- `torch.arange`, broadcasting with `[:, None]`, comparison operators to build boolean masks
- `tensor.sum(dim)`, `tensor.mean(dim)`, `tensor.prod(dim)`
- `F.adaptive_avg_pool2d`, `F.interpolate`

**Grading**

The grader uses hidden images, sizes, labels, record counts, batch sizes and model weights. It compares your logits and gradients against processing each original image alone with ordinary spatial average pooling. No training or accuracy threshold is involved.

#### 4.1-C2: Implementing a simple CNN in PyTorch from scratch

*Source: [Lab 10 Q1](../../DL/assignments/Lab_10_Convolutional_Neural_Networks_Normalization_Initia.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** CNN Fundamentals

**Original link:** https://my.newtonschool.co/playground/newton-box/n0x0zrln42ta/

Implement a simple CNN from scratch in PyTorch for classifying images from the CIFAR-10 dataset. Your network should have:  
2 convolutional layers (with ReLU + MaxPooling)  
1 fully connected hidden layer  
Softmax output layer for 10-class classification

#### 4.1-C3: Custom PyTorch CNN Block with Summary

*Source: [Lab 10 Q2](../../DL/assignments/Lab_10_Convolutional_Neural_Networks_Normalization_Initia.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** CNN Fundamentals

**Original link:** https://my.newtonschool.co/playground/newton-box/fitsw9jbj0af/

*Write a PyTorch function that takes the following arguments and returns a custom nn.Sequential CNN block:*

|     *def conv_block(in_channels, out_channels, kernel_size, stride=1, padding=1):        # your code here*    |
|---|  

*This block should include a convolution layer, batch normalization, ReLU activation, and max pooling.*

*Test it: Use conv_block(3, 64, 3) and print the summary.*

#### 4.1-C4: Conv & Pool Output-Size Calculator

*Source: [Lab 11 Q1](../../DL/assignments/Lab_11_CNN_Practice_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium · **Portal topic tag:** Convolutional Neural Networks

**Original link:** https://my.newtonschool.co/playground/newton-box/n6seog30uxt9/

AI Town is fitting every camera with a CNN, and each layer must fit the one before it. The camera engineers need a calculator that tells them how big an image will be after an `nn.Conv2d` or `nn.MaxPool2d` layer, **without running the layer**.

Along one side of the image (height or width), a convolution produces:

```
out = (in - kernel_size + 2 * padding) / stride + 1      -> rounded DOWN
```

A `MaxPool2d` layer follows the **same formula with padding 0**. When no stride is given, PyTorch uses `stride = kernel_size`.

**Task:** Complete the two functions in the workbench cell:

- `conv_out(size, kernel_size, padding=0, stride=1)`: return the output size of a conv layer as an `int`.
- `pool_out(size, kernel_size=2, stride=None)`: return the output size of a max-pool layer as an `int`. If `stride` is `None`, use `kernel_size` as the stride.

**Syntax toolbox** (not in order, and not every item is needed):

- `a // b`: divides and rounds down to an int
- `a / b`: divides and gives a float
- `round(x)`: rounds to the *nearest* whole number
- `if stride is None:`: checks whether an argument was left out
- `return conv_out(size, kernel_size, 0, stride)`: calls one of your functions from another

**Example 1:**

```
Input:  conv_out(28, 5)
Output: 24
Explanation: (28 - 5 + 2*0) / 1 + 1 = 24
```

**Constraints:**

- `1 <= size <= 100`
- `1 <= kernel_size <= size + 2 * padding`
- `0 <= padding <= 3`
- `1 <= stride <= 4`, or `stride = None` for `pool_out`
- Both functions must return an `int`.

**Important:** Use the formula only. Do not build or run a real `nn.Conv2d` or `nn.MaxPool2d` inside your functions. Your functions will be tested on sizes different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename `conv_out` or `pool_out`, and do not edit the setup, infra, or test cells. When you are done, run the cells top to bottom.

#### 4.1-C5: Play with the Convolution shapes

*Source: [Lab 11 Q2](../../DL/assignments/Lab_11_CNN_Practice_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/x8p16az47noh/

AI Town's camera engineers already know the image size going *into* a conv layer and the size they need coming *out*. What they don't know is the setting that gets them there. Work the conv formula **backwards** to find the missing padding, stride or kernel size, then use it to build a layer that fits.

Along one side of the image (height or width), a convolution produces:

```
out = (in - kernel_size + 2 * padding) / stride + 1      -> rounded DOWN
```

**Task:** Complete the steps in the notebook:

- `find_padding(in_size, out_size, kernel_size)`: with stride 1, return the padding (an `int`) that turns `in_size` into `out_size`.
- `find_stride(in_size, out_size, kernel_size, padding)`: return a stride (an `int`) that turns `in_size` into `out_size`. If several strides give the same output size, any one of them is accepted.
- `find_kernel(in_size, out_size, padding=0)`: with stride 1, return the kernel size (an `int`) that turns `in_size` into `out_size`.
- `conv_layer`: an `nn.Conv2d` with 3 input channels, 16 output channels and `kernel_size=KERNEL` that keeps an `IMG_SIZE x IMG_SIZE` image the same size.

**Syntax toolbox** (not in order, and not every item is needed):

- `a // b`: divides and rounds down to an int
- `a / b`: divides and gives a float
- `round(x)`: rounds to the *nearest* whole number
- `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)`: creates a conv layer
- `find_padding(IMG_SIZE, IMG_SIZE, KERNEL)`: calls your function with the given variables

**Example:**

```
Input:  find_padding(32, 32, 5)
Output: 2
Explanation: (32 - 5 + 2*2) / 1 + 1 = 32
```

**Constraints:**

- `8 <= in_size <= 100`
- `2 <= out_size`
- `0 <= padding <= 3`
- `1 <= stride <= 4`
- `1 <= kernel_size <= 9`
- Every input has at least one valid answer inside these ranges.

**Important:** Your code will be tested on sizes different from the ones shown in the notebook, so use the variables and function arguments, not fixed numbers.

Do not rename `find_padding`, `find_stride`, `find_kernel` or `conv_layer`, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 4.1-C6: Stripe-Pattern CNN: Train and Test

*Source: [Lab 12 Q3](../../DL/assignments/Lab_12_Deep_Learning_coding_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/zg0isus4euji/

A textile mill scans fabric and sorts each gray image patch by its stripe pattern: **horizontal**, **vertical** or **diagonal**. Build a small CNN with **BatchNorm** and write the `train_and_test` routine that trains it and reports its accuracy on the training and test images.

```
[N, 1, S, S] -> Conv(1->8, 3x3, 'same') -> BatchNorm2d -> ReLU -> MaxPool(2x2)
             -> Conv(8->16, 3x3, 'same') -> BatchNorm2d -> ReLU -> MaxPool(2x2)
             -> Flatten -> Linear(flat, 32) -> ReLU -> Linear(32, 3)
```

**Key idea:**

- Every 2x2 max pool with stride 2 halves each side of the image (rounding down), so the flattened size depends on the image size.
- Train with `model.train()` (BatchNorm uses the statistics of each batch). Measure with `model.eval()` and `torch.no_grad()` (BatchNorm uses its saved statistics, and no graph is built).
- Accuracy = 100 × correct images / all images, counted over every batch of the loader.

**Given:** `train_loader`, `test_loader`, `classes`, `IMG_SIZE`. `torch`, `nn` and `optim` are already imported. `train_and_test` already creates `criterion` and `optimizer`.

**Your task** (workbench cell):

1. `flat_features(channels, size, n_pools)` → the number of features after `n_pools` 2x2 pools.
2. `CNN(img_size)`: `self.network` and `self.fc_layers` as in the diagram, with the first `Linear` sized by `flat_features`.
3. `train_and_test(model, num_epochs, learning_rate)` → `{'train': %, 'test': %}`

   - Train for `num_epochs` epochs over `train_loader` with **one** update per batch.
   - Then measure accuracy on `train_loader` and `test_loader`, as plain floats in percent.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Conv2d(in_c, out_c, kernel_size=(3,3), padding='same')`
- `nn.BatchNorm2d(channels)`, `nn.BatchNorm1d(features)`
- `nn.ReLU()`, `nn.MaxPool2d(kernel_size=(2,2), stride=(2,2))`, `nn.Flatten()`, `nn.Linear(a, b)`
- `model.train()`, `model.eval()`, `with torch.no_grad():`
- `outputs = model(images)`, `loss = criterion(outputs, labels)`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- Predicted class per image: `outputs.argmax(dim=1)`
- Largest score in each column: `outputs.argmax(dim=0)`
- Images in a batch: `labels.size(0)`; batches in a loader: `len(loader)`
- Count matches: `(predicted == labels).sum().item()`
- Round-down division and powers: `a // b`, `2 ** n`

**Example:**

```
Input:  flat_features(16, 16, 2)
Output: 256
Explanation: 16 -> 8 -> 4 after two pools; 16 channels x 4 x 4 = 256.
```

**Important:** your code will be tested with hidden values for the image size, number of images, batch size and seed.

Edit only the workbench cell and don't rename the class or the functions.

#### 4.1-C7: Tile Crack Detector: Convolution by Hand

*Source: [Lab 13 Q5](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/jjevyp0afto5/

A tile factory's camera looks for cracks. In a gray tile image a crack shows up as a thin bright **vertical line**. A convolution slides a small filter over the image and, at every position, multiplies the 3x3 patch by the filter and adds the results. A vertical-line filter gives a large response exactly where such a line is.

```
x [1, 1, H, W] -> Conv2d(1, 1, 3x3, padding='same', no bias) -> ReLU -> MaxPool2d(2x2, stride 2)
```

**Task:** Given `image` (shape `[IMG_SIZE, IMG_SIZE]`) and `kernel` (shape `[3, 3]`), fill every `...` in the notebook steps:

- `x`: the image as a batch of one gray image, shape `[1, 1, IMG_SIZE, IMG_SIZE]` (use `unsqueeze`).
- `conv`: `nn.Conv2d` with 1 input channel, 1 output channel, `kernel_size=(3,3)`, `padding='same'` and `bias=False`. Copy `kernel` into `conv.weight` inside `torch.no_grad()` (reshape it to `[1, 1, 3, 3]`).
- `edge_map`: `conv(x)` followed by `nn.ReLU()`.
- `pooled`: `nn.MaxPool2d(kernel_size=(2,2), stride=(2,2))` applied to `edge_map`.
- `crack_column`: the column whose total response (summed over all rows) is largest, as a plain `int`.

**Example 1:**

```
Input:  IMG_SIZE = 10, crack in column 6, background 0.2,
        kernel = [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]]
Output: edge_map.shape = [1, 1, 10, 10], pooled.shape = [1, 1, 5, 5], crack_column = 6
Explanation: inside the image, on the crack the filter gives 3 * (2*0.9 - 0.2 - 0.2) = 4.2;
             next to it the result is negative, so ReLU makes it 0.
```

**Example 2:**

```
Input:  an 11 x 11 image
Output: pooled.shape = [1, 1, 5, 5]
Explanation: (11 - 2) // 2 + 1 = 5 -> the last odd row and column are dropped.
```

**Constraints:**

- 6 ≤ `IMG_SIZE` ≤ 20; the crack is never in the first or last column.
- `kernel` is always 3x3.

**Important:** Your code will be tested with a different image size, crack position and filter from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 4.1-C8: Traffic Signs Through a CNN

*Source: [Lab 13 Q6](../../DL/assignments/Lab_13_DL_Coding_Practice.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/6a5nlttdu9nr/

A dashboard camera sends traffic-sign photos as a tensor `images` of shape `[N, H, W, 3]` with integer values from 0 to 255. A PyTorch CNN expects **channels first** (`[N, 3, H, W]`) and **normalized floats**. Before trusting the network, the team also wants every layer's output size worked out **by hand**, so the flattened size fed to the first `Linear` is never a guess.

```
out = (in - kernel_size + 2 * padding) // stride + 1

Conv(3->16, 3x3, padding='same') -> ReLU -> MaxPool(2x2, stride 2)
-> Conv(16->32, 3x3) -> ReLU -> MaxPool(2x2, stride 2) -> Flatten -> Linear(n_flat, 64) -> ReLU -> Linear(64, 4)
```

**Task:** Fill every `...` in the notebook steps:

- `x`: `images` as `[N, 3, IMG_SIZE, IMG_SIZE]` `float32` values between 0 and 1 (`permute`, `.float()`, divide by 255).
- `x_norm`: `(x - 0.5) / 0.5`.
- `conv_out(size, kernel_size, padding=0, stride=1)`: the formula above, returning an `int`.
- `size_conv1`, `size_pool1`, `size_conv2`, `size_pool2`: one side of the image after each layer, using `conv_out` (for a 3x3 kernel, `padding='same'` means padding 1; a pool is a conv with no padding). `n_flat` = 32 × side × side.
- `CNN(n_flat, n_classes)`: `self.network` (the conv part) and `self.fc_layers` (Flatten and the two `Linear` layers), created in that order. `forward` runs them one after the other.
- `model`: `CNN(n_flat, len(classes))`. `feat`: `model.network(x_norm)`.
- `logits`: `model(x_norm)`. `predicted_names`: one class name per image, using `argmax(dim=1)` and `classes`.

**Example 1:**

```
Input:  IMG_SIZE = 32
Output: size_conv1 = 32, size_pool1 = 16, size_conv2 = 14, size_pool2 = 7, n_flat = 1568
Explanation: 'same' keeps 32; the pool halves it to 16; the unpadded 3x3 conv loses 2 -> 14;
             the pool halves it to 7; 32 channels x 7 x 7 = 1568.
```

**Example 2:**

```
Input:  conv_out(28, 5, 2, 2)
Output: 14
Explanation: (28 - 5 + 2*2) // 2 + 1 = 27 // 2 + 1 = 14.
```

**Constraints:**

- 1 ≤ `N_IMAGES` ≤ 16, 16 ≤ `IMG_SIZE` ≤ 64
- `classes` has 4 names; the seed is set for you right before the model is created.

**Important:** Your code will be tested with a different number of images, image size and size cases from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the class, the function or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.


---

## 4.2 Pooling, receptive field, translation invariance

### 4.2 · Objective questions

#### 4.2-Q1

*Source: [Mid Sem quiz Q23](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

You are analyzing a Convolutional Neural Network (CNN) trained to detect subtle, low-contrast structural cracks in industrial machinery images. During testing, you notice that while the model correctly localizes the region of interest, it frequently fails to detect fine line boundaries, causing the bounding boxes to collapse or miss the precise edges of the crack.  

Assuming the input resolution and convolutional layer stride remain fixed, which of the following modifications to the pooling strategy is most likely to resolve this issue, and why?

- **A.** Replace Max Pooling with Average Pooling, because Average Pooling preserves extreme feature values (brightest/darkest pixels) that define sharp edges.
- **B.** Replace Max Pooling with Average Pooling, because Average Pooling retains background texture information and smoothes features, preventing the loss of continuous fine-grained edge structures.
- **C.** Increase the stride of the Max Pooling layer, because a higher stride reduces spatial dimensions more aggressively and highlights high-frequency details.
- **D.** Retain Max Pooling but increase the pool size (e.g., from 2x2 to 4x4), because larger receptive fields capture global context better, which helps refine small edge details.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Average Pooling computes the mean of the feature map region, preserving background texture and smoother gradient transitions, which helps retain continuous fine-line structures.

Max Pooling selects only the maximum activation value within a window, discarding all other spatial and context information. For very fine or subtle features (like faint cracks), Max Pooling can lead to spatial information loss or noise sensitivity, making boundary edges jagged or discontinuous.

</details>

#### 4.2-Q2

*Source: [Mid Sem quiz Q24](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A CNN contains several stacked convolutional layers with 3 × 3 kernels and stride 1. A neuron in an early layer responds to a small local edge, while a neuron in a deeper layer responds to a larger structure such as part of an object.

- **A.** The deeper neuron depends indirectly on a larger region of the original image because successive convolutional layers expand its effective receptive field.
- **B.** The deeper neuron receives a larger kernel automatically because kernel size increases as information passes through successive convolutional layers.
- **C.** The deeper neuron observes the entire image because stacking convolutional layers removes the locality imposed by the earlier convolution operations.
- **D.** The deeper neuron responds to larger structures mainly because deeper layers contain more filters, even though each neuron sees the same input region as earlier layers.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Each convolutional neuron initially sees only a local region. But when convolutional layers are stacked, a neuron in a deeper layer depends on several neurons from the previous layer, and each of those already depends on a local region of the original image. Therefore, the effective receptive field grows with depth.

</details>

#### 4.2-Q3

*Source: [Mid Sem quiz Q25](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A convolutional stack is equivariant to interior shifts until a 2×2 max-pool with stride 2. Moving a small pattern one pixel changes the final score. Which analysis best explains the change?

- **A.** Shared kernels relearn filters separately at every shifted location.
- **B.** Stride-two pooling samples a different phase after a one-pixel shift.
- **C.** The max operator averages every feature map across all positions.
- **D.** Horizontal translation changes the learned convolution weights at test time.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** Stride-two pooling downsamples on a fixed spatial grid. A one-pixel translation changes alignment with that grid, so the pooled representation need not be a translated copy.

</details>

#### 4.2-Q4

*Source: [Quiz 12 Q1](../../DL/quizzes/Quiz_12_Xavier_Initilization.md)*

Why does stacking multiple convolutional layers with small filters (e.g., several 3x3 layers) increase a neuron's effective receptive field on the original input, even though each individual filter only looks at a 3x3 region?

- **A.** Each layer's output neuron depends only on a 3x3 region of the previous layer, but since that previous layer's neurons themselves each depend on a 3x3 region of the layer before it, the effective region of the ORIGINAL input that influences a deep neuron grows with each additional layer
- **B.** Stacking layers has no effect on receptive field; only the size of the first filter matters
- **C.** Receptive field only grows when pooling layers are used, never from convolution alone
- **D.** Each additional convolutional layer resets the receptive field back to 1x1

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Each layer sees 3×3 of the layer below, which itself saw 3×3, so the region of the input grows (3, 5, 7, ...).

</details>

#### 4.2-Q5

*Source: [Quiz 12 Q5](../../DL/quizzes/Quiz_12_Xavier_Initilization.md)*

Pooling layers (such as max pooling) are often credited with helping CNNs achieve a degree of translation invariance. What does this mean, and how does pooling contribute to it?

- **A.** Translation invariance means the network's output stays IDENTICAL to small shifts of the input pattern; pooling contributes by summarizing a local neighborhood into one value (e.g., the max), so small positional shifts of a feature within that neighborhood do not change the pooled output
- **B.** Translation invariance means the network can classify images regardless of their content, and pooling has no relationship to this property
- **C.** Translation invariance requires removing all convolutional layers and using only pooling
- **D.** Pooling increases spatial resolution, which is what causes translation invariance

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Pooling summarises a neighbourhood, so a small shift inside it leaves the output unchanged.

</details>

#### 4.2-Q6

*Source: [Lab Quiz 11 Q10](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

A feature map of shape `(32, 28, 28)` is passed through `nn.MaxPool2d(kernel_size=2, stride=2)`. What is the output shape?

- **A.** `(32, 14, 14)`
- **B.** `(64, 14, 14)`
- **C.** `(32, 28, 28)`
- **D.** `(16, 14, 14)`

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Pooling halves H and W and keeps the channels: (32, 14, 14).

</details>

#### 4.2-Q7

*Source: [Lab Quiz 11 Q12](../../DL/quizzes/Lab_Quiz_11_Convolutional_Neural_Networks.md)*

In a typical CNN feature extractor, a Conv layer uses `padding='same'` with stride 1, while downsampling is handled by `nn.MaxPool2d(2, stride=2)`. What is the role of the *stride* in the pooling layer?

- **A.** It sets how many filters the pooling layer learns
- **B.** It controls how far the pooling window moves each step; stride 2 makes the windows non-overlapping and halves the spatial size
- **C.** It adds a border of zeros around the feature map
- **D.** It determines the number of output channels

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Stride = how far the window moves; 2 gives non-overlapping windows and halves the size.

</details>


---

## 4.3 AlexNet, VGG, shattered gradients

### 4.3 · Objective questions

#### 4.3-Q1

*Source: [Mid Sem quiz Q26](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

A pretrained VGG-style model has a fixed fully connected head sized for a 7×7 feature grid. Inputs must remain 160×160, and the learned head weights must be reused. Which modification makes tensor dimensions compatible?

- **A.** Apply global average pooling to 1×1 and keep the original dense matrix.
- **B.** Resize the feature map to 14×14 before the original dense matrix.
- **C.** Add a 3×3 convolution before flattening, then keep the same dense matrix.
- **D.** Adaptively pool the feature map to 7×7 before the unchanged dense head.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** D

**Explanation:** The original dense head expects a flattened feature vector from a 7×7 grid. Adaptive pooling can provide that spatial size while retaining the pretrained dense weights; it does not guarantee unchanged accuracy.

</details>

#### 4.3-Q2

*Source: [Mid Sem quiz Q27](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

An experiment cannot change depth, width, data, or add skip paths. Which intervention/change most directly targets gradient shattering as proposed for deep plain networks?

- **A.** Add an additive identity bypass around transformation blocks so gradient covariance remains well-conditioned at extreme depths.
- **B.** Expand minibatch sample size across training iterations so gradient direction variance remains stable across deep layers.
- **C.** Raise dropout probability across intermediate feature maps so activation noise remains balanced along deep paths.
- **D.** Reduce step learning rate during optimization steps so weight magnitude updates remain small across successive epochs.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** Adding an identity shortcut (e.g., y = f(x) + x) fundamentally changes the backpropagation path.

Linear Path Propagation: The constant identity term  guarantees that a clean, un-multiplied linear pathway exists directly from the loss back to any intermediate layer.

Covariance Impact: Instead of decaying exponentially, the gradient covariance in residual-style architectures decays sublinearly  depending on scaling factors). This preserves spatial correlation and keeps the covariance matrix well-conditioned even at extreme depths.

</details>

#### 4.3-Q3

*Source: [Quiz 12 Q6](../../DL/quizzes/Quiz_12_Xavier_Initilization.md)*

VGG is often described as a philosophical successor to AlexNet that simplified CNN design by using only small 3x3 convolutional filters stacked in depth, rather than the larger filters (e.g., 11x11, 5x5) used in early AlexNet layers. What was the key architectural insight behind this design choice?

- **A.** Stacking multiple small 3x3 filters can achieve the same receptive field as one larger filter while using fewer parameters and adding more non-linear activations in between, which increases representational power for a similar or lower computational cost
- **B.** Small filters were used purely to reduce the number of layers in the network
- **C.** VGG replaced convolution entirely with fully connected layers throughout the network
- **D.** Larger filters always outperform smaller filters in every CNN architecture, so VGG's choice was a step backward

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Stacked 3×3 filters reach the same receptive field with fewer parameters and more non-linearities.

</details>

#### 4.3-Q4

*Source: [Quiz 13 Q1](../../DL/quizzes/Quiz_13_Pooling.md)*

The 'shattered gradients' problem observed in very deep plain (non-residual) networks refers to what phenomenon?

- **A.** Gradients become exactly zero at every layer, halting all learning permanently
- **B.** As depth increases, gradients w.r.t. the input become increasingly uncorrelated between nearby inputs, resembling white noise rather than a smooth signal
- **C.** Gradients grow exponentially and cause numerical overflow at every layer
- **D.** Gradients are computed correctly but the optimizer ignores them beyond a certain depth

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** In deep plain networks the gradients of nearby inputs become uncorrelated, like white noise.

</details>


---

## 4.4 ResNet, Inception, depthwise separable

### 4.4 · Objective questions

#### 4.4-Q1

*Source: [Mid Sem quiz Q28](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 6 XP*

A researcher observes that increasing the depth of a plain CNN eventually increases its **training error**, whereas a ResNet of comparable depth continues to optimize effectively. Which interpretation best explains this behavior?

- **A.** Residual connections preserve earlier representations while allowing deeper layers to learn additional transformations, thereby reducing the risk that useful information is progressively lost across many nonlinear layers.
- **B.** Residual connections reformulate the desired transformation relative to the block input, making it easier for added layers to represent mappings close to an identity transformation when substantial modification is unnecessary.
- **C.** Residual connections provide an alternative route for activations and gradients, making the optimization landscape smoother and ensuring that deeper networks converge toward solutions at least as accurate as shallower networks.
- **D.** Residual connections combine transformed and untransformed representations at each block, enabling deeper networks to reuse previously extracted features rather than repeatedly reconstructing them through successive convolutional operations.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** B

**Explanation:** ResNet does not require every added block to learn a completely new mapping from scratch. Instead, the block learns a transformation relative to its input.
If the extra layers are not useful, the residual part can become very small, so the block behaves nearly like an identity mapping. This prevents unnecessary deeper layers from degrading the already useful representation.
That is why B best explains why ResNet can optimize very deep networks more effectively than a plain CNN.
The other options mention valid benefits of skip connections, but they do not explain the degradation problem as directly as option B.

</details>

#### 4.4-Q2

*Source: [Mid Sem quiz Q29](../../DL/contests/Deep_Learning_Mid_sem_Quiz.md) · **asked in an exam** · 4 XP*

**You are designing a custom lightweight computer vision architecture inspired by the GoogLeNet (Inception v1) module. Your goal is to process an input feature map of shape **56 × 56 × 256** through a naive multi-scale feature extractor that applies 1×1, 3×3, and 5×5 convolutions in parallel, followed by a 3×3 max pooling branch.**

However, running 3×3 and 5×5 convolutions directly on 256 input channels requires a massive number of floating-point operations (FLOPs).  

To redesign this naive block into a computationally efficient Inception module without dropping spatial resolution or reducing the number of parallel branches, which architectural construction should you implement?

- **A.** Insert 1×1 convolutions with fewer filters (e.g., 64) before the 3×3 and 5×5 convolutions, and after the 3×3 max pooling layer, to reduce input channel depth before heavy spatial operations.
- **B.** Replace all 3×3 and 5×5 2D spatial convolutions with 1×1 3D depthwise convolutions, then concatenate their feature maps along the spatial dimension.
- **C.** Place a single 3×3 average pooling layer at the very beginning of the block to downsample spatial dimensions (56×56 → 28×28) before feeding the feature map into all parallel convolutional branches.
- **D.** Append 1×1 convolutions immediately after the 3×3 and 5×5 convolutions to shrink output channel depth back down to match the input channel depth.

<details><summary>Answer (from the portal)</summary>

**Correct answer:** A

**Explanation:** The core innovation of the Inception module (GoogLeNet) is the use of 1 x 1 convolutions as bottleneck layers for dimensionality reduction. Placing a 1 x 1 convolution before high-cost spatial convolutions (3 x 3 and 5 x 5) reduces the channel depth (e.g., from 256 down to 64), dramatically cutting the total FLOPs. For the max pooling path, the 1 x 1 convolution is placed after pooling to compress the channel depth of the pooled output.

</details>

#### 4.4-Q3

*Source: [Quiz 14 Q1](../../DL/quizzes/Quiz_14_Residual_Connections.md)*

In a residual (skip) connection, if F(x) is the output of a stack of convolutional layers applied to input x, what is the output y of the residual block?

- **A.** y = F(x)
- **B.** y = F(x) + x
- **C.** y = F(F(x))
- **D.** y = x - F(x)

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** y = F(x) + x.

</details>

#### 4.4-Q4

*Source: [Quiz 14 Q2](../../DL/quizzes/Quiz_14_Residual_Connections.md)*

Why do identity shortcut connections in ResNet help mitigate the vanishing gradient / degradation problem in very deep networks?

- **A.** They increase the number of trainable parameters, giving the optimizer more freedom
- **B.** The identity path lets gradients flow backward directly and unmodified, so even if F(x)'s gradient shrinks, the total gradient at that layer doesn't vanish
- **C.** They replace backpropagation with a faster forward-only training method
- **D.** They normalize activations to have zero mean and unit variance at every layer

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The identity path carries the gradient back unchanged (the +1 term).

</details>

#### 4.4-Q5

*Source: [Quiz 14 Q3](../../DL/quizzes/Quiz_14_Residual_Connections.md)*

An Inception module applies 1×1, 3×3, and 5×5 convolutions (plus pooling) in parallel on the same input and concatenates their outputs. What is the main motivation for this design?

- **A.** To reduce the total number of layers needed in the network
- **B.** To capture features at multiple spatial scales simultaneously, while 1×1 convolutions reduce channel depth to control computational cost
- **C.** To force the network to only learn edge-detector-like filters
- **D.** To eliminate the need for any pooling layers in the network

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Multi-scale features in parallel, with 1×1 convolutions cutting channels to control cost.

</details>

#### 4.4-Q6

*Source: [Quiz 14 Q4](../../DL/quizzes/Quiz_14_Residual_Connections.md)*

In a residual block, a stack of convolutional layers computes F(x) = 2 for a given input x = 5. What is the residual block's output y = F(x) + x?

- **A.** y = 2
- **B.** y = 5
- **C.** y = 7
- **D.** y = 10

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** 2 + 5 = 7.

</details>

#### 4.4-Q7

*Source: [Quiz 15 Q5](../../DL/quizzes/Quiz_15_Depthwise_Separable_Convolutions.md)*

A depthwise separable convolution splits a standard convolution into a depthwise step and a pointwise step. Why does this reduce computational cost compared to a standard convolution?

- **A.** It skips the depthwise step entirely, using only 1×1 convolutions
- **B.** It applies a single filter per input channel (depthwise) followed by 1×1 convolutions to combine channels (pointwise), avoiding the full cross-channel, cross-spatial multiplication of a standard convolution
- **C.** It removes the need for padding, which is the main computational bottleneck
- **D.** It increases the number of filters used per layer to compensate for lower accuracy

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** One filter per channel (depthwise) and then 1×1 mixing (pointwise): about k²·C + C·C' multiplies instead of k²·C·C'.

</details>

### 4.4 · Coding questions

#### 4.4-C1: ResNet BasicBlock with a Skip Connection

*Source: [Lab 12 Q2](../../DL/assignments/Lab_12_Deep_Learning_coding_questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/eg716c2iorvh/

Very deep CNNs become hard to train: the signal and its gradients fade as they pass through many layers. **ResNet** fixes this with a **skip connection**. Each `BasicBlock` adds its input back onto the output of its two conv layers, so even if the convs learn nothing useful, the input still flows through. Build that block.

```
main path : conv1 (3x3, stride s, padding 1) -> bn1 -> ReLU -> conv2 (3x3, stride 1, padding 1) -> bn2
shortcut  : x itself                 if the shape does not change
            1x1 conv (stride s) -> BatchNorm2d   if channels change or s != 1
output    : ReLU(main path + shortcut)
```

**Key idea:** the two paths are **added**, so they must have the same shape. When the block changes the number of channels or halves the size (stride 2), a 1x1 conv on the shortcut reshapes `x` to match. The final ReLU comes **after** the addition.

**Given:** `CONFIGS` (block settings used in the experiment cell). `torch` and `nn` are already imported.

**Your task** (workbench cell):

1. `block_out_shape(c_in, h, w, c_out, stride)` → `(channels, height, width)` coming out of the block.
2. `BasicBlock(in_c, out_c, stride=1)` with layers named `conv1`, `bn1`, `conv2`, `bn2`, `relu` and `shortcut`. Both 3x3 convs have `padding=1` and `bias=False`. `shortcut` is an empty `nn.Sequential()` when the shape does not change, otherwise `nn.Sequential(1x1 conv with this stride and no bias, BatchNorm2d)`.
3. `forward(x)`: the main path, plus the shortcut, then the final ReLU.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Conv2d(in_c, out_c, kernel_size=(3,3), stride=stride, padding=1, bias=False)`
- `nn.Conv2d(in_c, out_c, kernel_size=(3,3), stride=stride, padding=0, bias=False)`
- `nn.Conv2d(in_c, out_c, kernel_size=(1,1), stride=stride, bias=False)`
- `nn.BatchNorm2d(out_c)`, `nn.BatchNorm1d(out_c)`
- `nn.ReLU()`
- Pass-through: `nn.Sequential()`
- Shape changes? `if stride != 1 or in_c != out_c:`
- Add the paths: `out = out + self.shortcut(x)`
- Stack the paths: `torch.cat([out, self.shortcut(x)], dim=1)`
- Round-down division: `a // b`

**Example:**

```
Input:  block_out_shape(64, 32, 32, 128, 2)
Output: (128, 16, 16)
Explanation: (32 + 2*1 - 3) // 2 + 1 = 16; conv2 keeps 16; the block outputs 128 channels.
```

**Important:** your code will be tested with hidden block settings (channels, strides and input sizes) and seed.

Edit only the workbench cell and don't rename the class, its layers or the function.


---

## 4.5 Transfer learning & data augmentation

### 4.5 · Objective questions

#### 4.5-Q1

*Source: [Quiz 15 Q1](../../DL/quizzes/Quiz_15_Depthwise_Separable_Convolutions.md)*

What does it mean to use a 'pretrained model' in transfer learning?

- **A.** Training a brand-new model from randomly initialized weights on your target dataset
- **B.** Using a model architecture without ever training its weights
- **C.** Manually setting all weights to zero before training
- **D.** Starting from a model whose weights were already learned on a large, typically different, dataset, then adapting it to your target task

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Start from weights learned on a large dataset and adapt them.

</details>

#### 4.5-Q2

*Source: [Quiz 15 Q2](../../DL/quizzes/Quiz_15_Depthwise_Separable_Convolutions.md)*

When using a pretrained CNN purely for 'feature extraction,' what is the typical workflow?

- **A.** Retrain every layer of the pretrained network from scratch on the new dataset
- **B.** Discard the convolutional base entirely and keep only the original classifier head
- **C.** Remove the original classifier head, keep the convolutional base's weights fixed, and train only a new classifier on top of the extracted features
- **D.** Randomly reinitialize the convolutional base before extracting features

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Drop the old head, freeze the base, train a new classifier on its features.

</details>

#### 4.5-Q3

*Source: [Quiz 15 Q3](../../DL/quizzes/Quiz_15_Depthwise_Separable_Convolutions.md)*

What does 'freezing' a layer mean during fine-tuning of a pretrained model?

- **A.** The layer's weights are excluded from gradient updates, so they stay fixed at their pretrained values during training
- **B.** The layer's weights are set to update at a much higher learning rate than other layers
- **C.** The layer is physically removed from the network
- **D.** The layer's activation function is replaced with the identity function

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Frozen weights get no gradient updates (requires_grad = False).

</details>

#### 4.5-Q4

*Source: [Quiz 15 Q4](../../DL/quizzes/Quiz_15_Depthwise_Separable_Convolutions.md)*

What is the primary purpose of data augmentation techniques such as random flips, rotations, and crops during CNN training?

- **A.** To reduce the size of the training dataset for faster training
- **B.** To artificially increase the diversity of training examples, helping the model generalize better and reducing overfitting
- **C.** To remove noisy or mislabeled samples from the dataset
- **D.** To convert the dataset into a format compatible with pretrained models

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Augmentation adds variety, which improves generalisation.

</details>

#### 4.5-Q5

*Source: [Quiz 15 Q6](../../DL/quizzes/Quiz_15_Depthwise_Separable_Convolutions.md)*

You are fine-tuning a pretrained CNN on a small, domain-specific dataset that is fairly different from the original pretraining dataset. Which strategy is generally most appropriate?

- **A.** Freeze all layers including the classifier head, so nothing is ever updated
- **B.** Freeze the early layers (generic, low-level features) and fine-tune the later layers plus the new classifier head, since deeper features are more task/domain-specific
- **C.** Freeze only the classifier head and randomly reinitialize all convolutional layers
- **D.** Never freeze any layers, always train the entire network from scratch regardless of dataset size

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Keep the generic early layers frozen; fine-tune the later, more task-specific layers and the new head.

</details>

#### 4.5-Q6

*Source: [Quiz 16 Q2](../../DL/quizzes/Quiz_16_Data_Augmentation.md)*

Which limitation of standard CNNs is a key motivation behind Vision Transformers (ViTs)?

- **A.** CNNs cannot process color images, only grayscale
- **B.** CNNs cannot be trained using backpropagation
- **C.** CNNs require far more labeled data than any other architecture ever proposed
- **D.** CNNs' local receptive fields and convolutional inductive bias make it harder to directly model long-range, global relationships between distant regions of an image early in the network

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Convolution is local, so long-range relations only appear deep in the network; self-attention is global from the first layer.

</details>

#### 4.5-Q7

*Source: [Lab Quiz 12 Q1](../../DL/quizzes/Lab_Quiz_12_VGG.md)*

Random rotations and horizontal flips are applied to training images, while validation images receive only fixed preprocessing. What is the main reason?

- **A.** Augmentation increases the number of batches in every training epoch.
- **B.** Augmentation exposes varied inputs while validation measures performance consistently.
- **C.** Augmentation balances class frequencies while validation preserves their original proportions.
- **D.** Augmentation changes the training labels while validation keeps the original labels.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Augmentation is for training variety; validation must be deterministic so scores are comparable.

</details>

### 4.5 · Coding questions

#### 4.5-C1: Grape Leaf Doctor: Reuse ResNet18

*Source: [Lab 14 Q1](../../DL/assignments/Lab_14_Transfer_Learning_Coding_Questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/amhtcoodwz6x/

A Nashik agritech team wants to sort grape-leaf photos into a few disease classes. Training a CNN from scratch needs lots of photos, so they **reuse ResNet18**, a network already trained on 1000 everyday ImageNet classes. Its early layers already detect edges, textures and shapes. The team keeps those layers **frozen** (`requires_grad = False`) and replaces only the last layer, `model.fc`, with a new `nn.Linear` that has one output per disease class. Only that new head is trained.

```
new head    = nn.Linear(model.fc.in_features, NUM_CLASSES)
trainable % = 100 * trainable / total
```

The notebook builds ResNet18 with `torchvision.models.resnet18(weights=None)` so it runs offline; in a real project you would load `weights="DEFAULT"`.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `count_trainable(net)`: the total of `p.numel()` over the parameters of `net` whose `requires_grad` is `True`.
- Complete the function `freeze_and_swap(net, num_classes)`: set `requires_grad = False` on every parameter, then replace `net.fc` with `nn.Linear(net.fc.in_features, num_classes)`, and return `net`. It must work for any ResNet, not only ResNet18.
- `trainable`, `total`, `percent`: trainable parameters after the swap, all parameters, and `100 * trainable / total`.
- `optimizer`: `optim.Adam` over `model.fc.parameters()` only, with `lr=LR`.
- Put the model in evaluation mode with `model.eval()`, compute `logits = model(images)` inside `torch.no_grad()`, and set `predicted` to `logits.argmax(dim=1).tolist()`.

**Example 1:**

```
Input:  net = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2)) with net[0].weight frozen
Output: count_trainable(net) = 14
Explanation: the frozen 6x4 weight is skipped; bias 4 + weight 4x2 + bias 2 = 14.
```

**Example 2:**

```
Input:  ResNet18, NUM_CLASSES = 5
Output: model.fc = Linear(in_features=512, out_features=5), trainable = 2565
Explanation: 512 x 5 weights + 5 biases; every other parameter is frozen.
```

**Constraints:**

- 2 ≤ `NUM_CLASSES` ≤ 20, 1 ≤ `N_IMAGES` ≤ 8, 32 ≤ `IMG_SIZE` ≤ 96
- `freeze_and_swap` is also checked on a ResNet whose head has a different input size.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 4.5-C2: Where Is the Head? Four Famous CNNs

*Source: [Lab 14 Q2](../../DL/assignments/Lab_14_Transfer_Learning_Coding_Questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/ld4mjs35jvzx/

A Pune food-delivery app wants to tag dish photos (dosa, biryani, pizza, ...). The team tries four networks trained on ImageNet: AlexNet, VGG16, ResNet18 and EfficientNet-B0. They reuse each one the same way: **freeze** every layer, then replace only the final `Linear` layer (the *head*, 1000 ImageNet outputs) with a new one that has one output per dish class. The catch: the head sits in a different place in each network.

```
AlexNet, VGG16   -> model.classifier[6]    (classifier = Dropout, Linear, ReLU, ... , Linear)
ResNet18         -> model.fc
EfficientNet-B0  -> model.classifier[1]    (classifier = Dropout, Linear)
new head         =  nn.Linear(old_head.in_features, num_classes)
```

The notebook builds the networks with `torchvision.models.<name>(weights=None)` so it runs offline; in a real project you would load `weights="DEFAULT"`.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `get_head(model, arch)`: return the head of `model` for `arch` (`"alexnet"`, `"vgg16"`, `"resnet18"` or `"efficientnet_b0"`), using `if` / `elif`.
- Complete the function `replace_head(model, arch, num_classes)`: set `requires_grad = False` on every parameter, build `nn.Linear(get_head(model, arch).in_features, num_classes)`, assign it to the same place as the old head, and return `model`. Every other layer inside `classifier` must stay.
- `outputs`: for every architecture, call `.eval()` on the network and store `nets[arch](images)`, inside `torch.no_grad()`.

**Example 1:**

```
Input:  get_head(nets["efficientnet_b0"], "efficientnet_b0")
Output: Linear(in_features=1280, out_features=1000, bias=True)
Explanation: EfficientNet-B0's classifier is (Dropout, Linear); the head is classifier[1].
```

**Example 2:**

```
Input:  replace_head(nets["alexnet"], "alexnet", 5)
Output: classifier = Dropout, Linear(9216, 4096), ReLU, Dropout, Linear(4096, 4096), ReLU, Linear(4096, 5)
        trainable parameters: classifier.6.weight, classifier.6.bias
Explanation: only classifier[6] is new; everything else is frozen and kept.
```

**Constraints:**

- 2 ≤ each value in `NUM_CLASSES` ≤ 20, 1 ≤ `N_IMAGES` ≤ 4, 64 ≤ `IMG_SIZE` ≤ 96
- `replace_head` is also checked on bigger networks of the same families (ResNet50, EfficientNet-B2), whose heads have different input sizes.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 4.5-C3: Surat Fabric Sorter: Train Only the Head

*Source: [Lab 14 Q3](../../DL/assignments/Lab_14_Transfer_Learning_Coding_Questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/qbdo3f1cundi/

A Surat textile shop wants to sort fabric photos by pattern. Instead of training a CNN from scratch, the team uses **feature extraction**: a ResNet18 with every layer frozen and a new `fc` head with one output per class. The model, data loaders, loss and optimizer (Adam over `model.fc.parameters()` only) are ready. What is missing is the training and testing code.

```
test accuracy (%) = 100 * correct predictions / number of test images
one update        = clear old gradients -> forward -> loss -> backward -> step
```

The notebook builds ResNet18 with `torchvision.models.resnet18(weights=None)` so it runs offline; in a real project you would load `weights="DEFAULT"`.

**Task:** Complete the two functions in the workbench cell:

- Complete the function `test_model(model, test_loader)`: switch to evaluation mode, go through every test batch without tracking gradients, predict the class with the highest score, and return the accuracy as a percentage of **images**.
- Complete the function `train_model(model, optimizer, criterion, train_loader, test_loader, num_epochs=5)`: for every epoch, switch to training mode, make one weight update per batch, then call `test_model` and append its result to `test_accuracies`. Return the list.

**Syntax toolbox** (not all of these belong in a correct answer):

- `model.train()` / `model.eval()`
- `with torch.no_grad():` / `with torch.enable_grad():`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- `outputs = model(images)`, `loss = criterion(outputs, labels)`
- `_, predicted = torch.max(outputs, 1)` / `outputs.argmax(dim=1)`
- `(predicted == labels).sum().item()`
- `labels.size(0)` / `len(test_loader)`
- `model.requires_grad_(True)`
- `test_accuracies.append(...)`

**Example 1:**

```
Input:  test_loader with 3 batches of sizes 10, 10, 5; the model is right on 8, 6 and 3 images
Output: test_model(...) = 68.0
Explanation: 100 * (8 + 6 + 3) / (10 + 10 + 5) = 100 * 17 / 25 = 68.0
```

**Example 2:**

```
Input:  64 training photos, batch size 16, num_epochs = 3
Output: 12 optimizer steps; train_model returns a list of 3 accuracies
Explanation: 64 / 16 = 4 batches per epoch, one update each, for 3 epochs; one test after every epoch.
```

**Constraints:**

- 2 ≤ `NUM_CLASSES` ≤ 8, 32 ≤ `N_TRAIN` ≤ 128, 16 ≤ `N_TEST` ≤ 64, 1 ≤ `num_epochs` ≤ 4
- The last test batch can be smaller than the others.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the functions, and do not edit the other cells.

#### 4.5-C4: Partial Fine-Tuning with Two Learning Rates

*Source: [Lab 14 Q4](../../DL/assignments/Lab_14_Transfer_Learning_Coding_Questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/83zs2hxo9b6v/

A Chennai hospital wants to classify small X-ray patches. X-rays look very different from the everyday photos a ResNet18 was trained on, so freezing the whole network is not enough. The team uses **partial fine-tuning**: freeze the network, **unfreeze its last residual block** `layer4` so it can adapt to X-rays, and add a new `fc` head. The two parts get different learning rates: `layer4` already holds trained weights and needs only small adjustments, while the new head starts random and needs bigger steps.

```
conv1, bn1, layer1, layer2, layer3   frozen
layer4                               trainable, lr = lr_backbone (small)
fc (new Linear)                      trainable, lr = lr_head     (bigger)
```

The notebook builds ResNet18 with `torchvision.models.resnet18(weights=None)` so it runs offline; in a real project you would load `weights="DEFAULT"`.

**Task:** Complete the two functions in the workbench cell:

- Complete the function `count_trainable(module)`: the total of `p.numel()` over the parameters of `module` whose `requires_grad` is `True`.
- Complete the function `build_partial_finetune(model, num_classes, lr_backbone, lr_head)`: freeze every parameter, unfreeze every parameter of `model.layer4`, replace `model.fc` with `nn.Linear(model.fc.in_features, num_classes)`, and create an `optim.Adam` with two parameter groups (`layer4` with `lr_backbone`, `fc` with `lr_head`). Return `(model, optimizer)`.

**Syntax toolbox** (not all of these belong in a correct answer):

- `for param in model.parameters():` / `for param in model.layer4.parameters():`
- `param.requires_grad = False` / `param.requires_grad = True`
- `p.numel()`
- `nn.Linear(model.fc.in_features, num_classes)`
- `optim.Adam(model.parameters(), lr=lr_head)`
- `optim.Adam([{"params": ..., "lr": ...}, {"params": ..., "lr": ...}])`
- `model.layer4.parameters()`, `model.layer3.parameters()`, `model.fc.parameters()`

**Example 1:**

```
Input:  net = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2)) with net[0].weight frozen
Output: count_trainable(net) = 14
Explanation: the frozen 6x4 weight is skipped; bias 4 + weight 4x2 + bias 2 = 14.
```

**Example 2:**

```
Input:  build_partial_finetune(resnet18, 4, 0.0001, 0.001)
Output: trainable values: layer4 = 8393728, fc = 2052, everything else = 0
        optimizer groups: layer4 with lr 0.0001, fc with lr 0.001
Explanation: fc = 512 x 4 + 4 = 2052; after training, only layer4 and fc have changed.
```

**Constraints:**

- 2 ≤ `num_classes` ≤ 10, 0.00001 ≤ `lr_backbone` < `lr_head` ≤ 0.01

**Important:** Your functions will be tested on sizes and learning rates different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the functions, and do not edit the other cells.

#### 4.5-C5: Darjeeling Tea Leaves: Preparing Photos for a Pretrained CNN

*Source: [Lab 14 Q5](../../DL/assignments/Lab_14_Transfer_Learning_Coding_Questions.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/lulpsv27wqo6/

A tea estate in Darjeeling sends leaf photos for a disease classifier built on an ImageNet network. The photos come in **different sizes**, and some were scanned in **black and white** (one channel). The network expects every photo as a `[3, H, W]` tensor of one fixed size, normalized with the ImageNet mean and std. During training, random flips and small rotations show the network more variety; at test time the same photo must always give the same tensor.

```
MEAN = [0.485, 0.456, 0.406]    STD = [0.229, 0.224, 0.225]
normalize:    x_norm = (x - mean) / std
denormalize:  x      = x_norm * std + mean      (mean, std shaped [3, 1, 1])
```

**Task:** Fill every `...` in the notebook steps:

- `train_transform`: `transforms.Compose` of `Resize((IMG_SIZE, IMG_SIZE))`, `RandomHorizontalFlip()`, `RandomRotation(10)`, `ToTensor()`, `Normalize(mean=MEAN, std=STD)`, in this order.
- `test_transform`: the same without the two random steps.
- Complete the class `LeafDataset`: `__len__` returns the number of photos; `__getitem__(i)` converts photo `i` to RGB with `.convert("RGB")`, applies `self.transform`, and returns `(image, label)`.
- Complete the function `denormalize(img)`: return `img * std + mean` with `torch.tensor(...).view(3, 1, 1)`.
- `shown`: the first test photo, denormalized, with channels last (`permute(1, 2, 0)`).

**Example 1:**

```
Input:  a black-and-white photo of size (w, h) = (40, 72), IMG_SIZE = 64
Output: test_dataset[i][0].shape = (3, 64, 64)
Explanation: convert("RGB") copies the one channel into three; Resize makes it 64 x 64.
```

**Example 2:**

```
Input:  a normalized pixel with value 0.0 in the red channel
Output: denormalize gives 0.0 * 0.229 + 0.485 = 0.485
Explanation: a value of 0 after Normalize means "exactly the ImageNet mean".
```

**Constraints:**

- 32 ≤ `IMG_SIZE` ≤ 96, 3 ≤ number of photos ≤ 8, photo sides between 30 and 100 pixels
- Photo 0 and photo 1 are colour photos; any later photo can be black and white.

**Important:** Your code will be tested with a different image size and different photos from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the class, the functions or the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.
