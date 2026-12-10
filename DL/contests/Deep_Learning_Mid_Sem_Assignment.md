# Deep Learning Mid Sem Assignment

- **Subject:** DL - E (Deep Learning)
- **Type:** Assignment contest (coding / subjective)
- **Questions:** 3
- **Contest list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Contest&subject=v0lmd610dxck
- Each question below has its own original link.

---

## Questions

### Question 1/3: Build a Simple Feed-Forward Neural Network and Perform a Forward Pass

**Type:** Newton Box · **Difficulty:** Medium · **Portal topic tag:** Feed Forward Neural Network

**Original link:** https://my.newtonschool.co/playground/newton-box/l5lymtyc18yt/

You are given data for 5 students. Each student has 4 numerical features:

1. study time
2. assignment score
3. quiz score
4. attendance

Your task is to build a simple feed-forward neural network using PyTorch and perform a forward pass.

---

### Question 2/3: Build a Mini-batch Gradient Descent Training Loop (Placement Predictor)

**Type:** Newton Box · **Difficulty:** Hard · **Portal topic tag:** Types of Gradient Descent

**Original link:** https://my.newtonschool.co/playground/newton-box/brywx0pudun5/

Predict whether a student gets **Placed** (1/0) from their **CGPA** and the number of **DSA problems solved**. The model is ready; you write the loop that trains it.

**Key idea:** `batch_size` decides how many weight updates happen in one epoch.

- Batch GD: `batch_size = n` → 1 update
- Mini-batch GD: `batch_size = 32` → `n / 32` updates, rounded up
- Stochastic GD: `batch_size = 1` → `n` updates

If `n` doesn't divide evenly, the last batch is smaller. It is still one update, but it counts for less in the epoch's average loss.

**Given:** `X_train_t` (shape `[n, 2]`), `y_train_t` (shape `[n, 1]`), `n_train`, `build_model()`. `math`, `torch` and `nn` are already imported.

**Your task** (workbench cell):

1. `updates_per_epoch(n, b)` → the number of updates in one epoch.
2. `fit(model, epochs, batch_size, lr=0.1)` → `(epoch_losses, n_updates)`

   - Create the SGD optimizer and the BCE loss **once**, before training.
   - Every epoch, shuffle the rows, then go through them in chunks of `batch_size`.
   - Make **one** weight update per batch, and count it in `n_updates`.
   - `epoch_losses`: one `float` per epoch, the average loss **per row**.

**Syntax toolbox** (not in order; some are decoys):

- Optimizer: `torch.optim.SGD(model.parameters(), lr=lr)`
- Loss function: `nn.BCELoss()`
- Shuffled positions 0 … n-1: `torch.randperm(n)`
- Positions 0 … n-1 in order: `torch.arange(n)`
- One chunk of positions: `perm[i:i + batch_size]`
- Rows at those positions: `X_train_t[idx]`
- Forward pass + loss: `loss = criterion(model(xb), yb)`
- Compute gradients: `loss.backward()`
- Clear old gradients: `optimizer.zero_grad()`
- Update the weights: `optimizer.step()`
- Tensor → Python number: `loss.item()`
- Rows in a batch: `len(xb)`
- Round-up division: `math.ceil(a / b)`

**Grading:** the tests use hidden values for `n`, batch size, epochs and random seed. They check what your loop *does*, not how it is written, so any correct code passes. A failed test tells you which concept went wrong.

**Rules:** edit only the workbench cell, don't rename the functions, and take batches from `X_train_t` / `y_train_t`.

---

### Question 3/3: Padding-Invariant CNN for Variable-Size Images

**Type:** Newton Box · **Portal topic tag:** Convolutional Neural Network (CNN)

**Original link:** https://my.newtonschool.co/playground/newton-box/ybmfx074avys/

#### Padding-Invariant CNN for Variable-Size Images

Priya is batching grayscale inspection images that have different heights and widths. To put them in one tensor, each batch is zero-padded to its largest image. A careless CNN then averages over padded pixels too, so a small image gets *different* logits depending on how large its batch neighbours are. Complete the dataset, collator, loader and model using **PyTorch** so that every image receives exactly the logits it would get if it were processed alone.

#### Input

All tensors are on CPU. `records` is a non-empty list of `(image, label)` pairs. Each image is a float32 tensor of shape `[1, H, W]` with 7 ≤ H, W ≤ 40 (values may be negative); each label is an integer in [0, K), with 2 ≤ K ≤ 5. Inputs must not be modified.

#### What to complete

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

#### The key idea

An unpadded convolution with kernel `k` and stride `s` turns an input length `n` into `(n − k) // s + 1`. Applying this rule through both convolutions to an image's original `(H, W)` tells you how many conv2 rows and columns are valid for it. Because of right/bottom padding, those valid positions are always the top-left block of the conv2 map. Everything outside that block comes from padding and must be ignored, even though the convolution biases make it nonzero. Derive the valid region from `sizes`, never from pixel values.

Example: images of shape `[1,7,9]` and `[1,12,8]` collate to `[2,1,12,9]` with sizes `[[7,9],[12,8]]`. Their valid conv2 grids are 1×2 and 3×1. The output is `[2,K]`.

#### Rules

- No resizing, cropping, or running the CNN separately per image — each conv layer runs once per batch.
- No softmax, normalization layers, extra learnable layers, or `.detach()`. All parameters must receive gradients, and padded pixels must receive **zero** gradient.
- Must work for singleton batches, odd and even sizes, the minimum size 7×7, any sample order and an incomplete final batch.

#### Useful PyTorch tools (not in order; not all required)

- `torch.utils.data.Dataset`, `DataLoader(..., collate_fn=...)`
- `F.pad(x, (left, right, top, bottom))`, `torch.stack`, `torch.tensor(..., dtype=torch.long)`
- `tensor.shape[-2:]`, `tensor.max(dim=0).values`, `.tolist()`
- `nn.Conv2d`, `nn.Linear`, `F.relu`
- `torch.arange`, broadcasting with `[:, None]`, comparison operators to build boolean masks
- `tensor.sum(dim)`, `tensor.mean(dim)`, `tensor.prod(dim)`
- `F.adaptive_avg_pool2d`, `F.interpolate`

#### Grading

The grader uses hidden images, sizes, labels, record counts, batch sizes and model weights. It compares your logits and gradients against processing each original image alone with ordinary spatial average pooling. No training or accuracy threshold is involved.

---

## Topics covered

**Syllabus units:** 1.2 Forward Propagation; 2.4 Gradient Descent Variants; 4.1 CNN Fundamentals

- Feed-forward network and forward pass in PyTorch, Q1
- Mini-batch gradient descent training loop (placement predictor), Q2
- Conv output-size formula, padding masks and masked global average pooling for variable-size images; custom Dataset and collate_fn, Q3
