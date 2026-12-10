# Transfer Learning Coding Questions

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 5
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/5: Grape Leaf Doctor: Reuse ResNet18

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

---

### Question 2/5: Where Is the Head? Four Famous CNNs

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

---

### Question 3/5: Surat Fabric Sorter: Train Only the Head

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

---

### Question 4/5: Partial Fine-Tuning with Two Learning Rates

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

---

### Question 5/5: Darjeeling Tea Leaves: Preparing Photos for a Pretrained CNN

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

---

## Topics covered

**Syllabus unit:** 4.5 Transfer Learning

- Reusing ResNet18 with a new head, Q1
- Where the classifier head sits in AlexNet, VGG16, ResNet18 and EfficientNet-B0, Q2
- Feature extraction: train only the head, Q3
- Partial fine-tuning with two learning rates, Q4
- Preparing photos for a pretrained CNN (resize, 3 channels, normalisation), Q5
