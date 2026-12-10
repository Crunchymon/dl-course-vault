# CNN Practice questions

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Conv & Pool Output-Size Calculator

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

---

### Question 2/2: Play with the Convolution shapes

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

---

## Topics covered

**Syllabus unit:** 4.1 CNN Fundamentals — Output Sizes

- Conv and pool output-size calculator, Q1
- Working the conv formula backwards to find padding, stride or kernel, Q2
