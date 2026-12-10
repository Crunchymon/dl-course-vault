# Activation Functions, Sigmoid, Tanh - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 1
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/1: Spot the Dead ReLU Neuron

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Activation Functions

**Original link:** https://my.newtonschool.co/playground/newton-box/7q3tg26il5wy/

A small feedforward network has one hidden layer of 3 ReLU units followed by a single output unit. Instead of `nn.Linear` or `nn.Module`, every weight and bias is a plain scalar:

![image](images/3fc3e70bbcd40e87.jpg)

- `w1, b1`, `w2, b2`, `w3, b3` — one weight/bias pair per hidden neuron
- `v1, v2, v3, b_out` — one weight per hidden neuron feeding the output, plus an output bias

These scalars and the input tensor `x` are already defined for you in the infra cell. One of the three hidden weights is negative, which means that for a certain range of positive inputs, that neuron's pre-activation never crosses zero — after `ReLU` it stays permanently at zero. This is the classic **dead ReLU** failure mode: the neuron contributes nothing to the output no matter what the input is, because its gradient is also zero everywhere in that range, so it can never recover during training.

**Task:** in the workbench cell, using the provided scalars and `x`, compute:

- `z1, z2, z3` — `w * x + b` for each neuron. Shape `(N, 1)` each.
- `a1, a2, a3` — `torch.relu` applied to each `z`. Shape `(N, 1)` each.
- `a` — `a1, a2, a3` concatenated along `dim=1`. Shape `(N, 3)`.
- `y` — `b_out + v1*a1 + v2*a2 + v3*a3`. Shape `(N, 1)`.
- `is_dead` — boolean per neuron: `True` if that neuron's activation is 0 for every one of the `N` inputs. Shape `(3,)`.

Use `torch.relu` per neuron and combine the activations with `torch.cat` — do not build the network with `nn.Linear` or `nn.Module`. Use the provided scalars and `x` directly rather than hardcoding numbers, since the exact configuration is randomized per test run. Do not rename any of the required variables, and do not reassign `w1, b1, w2, b2, w3, b3, v1, v2, v3, b_out`, or `x`.

---

## Topics covered

**Syllabus unit:** 1.3 Activation Functions

- Spotting a dead ReLU neuron in a small network, Q1
