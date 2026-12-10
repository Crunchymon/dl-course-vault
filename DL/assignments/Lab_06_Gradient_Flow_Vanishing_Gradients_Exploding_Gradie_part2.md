# Gradient Flow, Vanishing Gradients, Exploding Gradients, Adaptive Learning Rate  ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 1
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/1: Optimize a Ravine with torch.optim.Adam

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Adam

**Original link:** https://my.newtonschool.co/playground/newton-box/a7hucxxofutu/

In practice you almost never hand-write an optimizer's update rule — PyTorch ships every common optimizer inside `torch.optim`, and you drive them all with the **same three-line training loop**: zero the gradients, back-propagate the loss, take a step. In this exercise you will use **Adam**, the "just works" default of modern deep learning, which combines momentum with a per-parameter adaptive learning rate.

You are given a 2-D parameter `w` (a leaf tensor with `requires_grad=True`) and a loss function `loss_fn(w)` that defines an ill-conditioned quadratic "ravine" with its minimum at the origin. Complete the function `run_adam` so that it:

1. builds a `torch.optim.Adam` optimizer over the single parameter `w`, using the given learning rate `lr`; and
2. runs `steps` optimization iterations — each iteration must **zero the gradients**, compute `loss_fn(w)`, **back-propagate**, and take **one optimizer step**.

The function then returns the optimized parameter, detached. The standard loop body is:

```
optimizer = torch.optim.Adam([w], lr=lr)
for _ in range(steps):
    optimizer.zero_grad()
    loss = loss_fn(w)
    loss.backward()
    optimizer.step()
```

You must actually use `torch.optim.Adam` (not SGD or a hand-written update) — the hidden tests replay Adam's exact trajectory and will reject any other optimizer. They also run your function with **different curvatures, starting points, learning rates, and step counts**, so hard-coding the final numbers will fail. Do not rename the function, and edit only the cell marked `# === YOUR CODE HERE ===`.

---

## Topics covered

**Syllabus unit:** 2.6 Adaptive Optimisers — Adam

- Optimising a ravine loss with torch.optim.Adam, Q1
