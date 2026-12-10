# Learning Rate Scheduling, Momentum-Based Methods, Exponentially Weighted Moving  ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 02 Sep 2026
- **Questions:** 5
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/gqewggbii81b
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Learning Rate Scheduling, Exponentially Weighted Moving Average (EWMA), SGD with Momentum, Nesterov Accelerated Gradient (NAG), AdaGrad

---

## Questions

### Question 1/5

An exponentially weighted moving average blends a new observation with the running average using a decay factor close to 1, such as 0.9 or 0.99. Why does a higher decay factor produce a smoother but slower-to-react average, while a lower one makes the average more reactive but noisier?

- **A.** A higher decay factor puts more weight on the accumulated past and less on the newest observation, so the average changes slowly and smooths out noise; a lower decay factor weights the newest observation more heavily, reacting quickly but tracking noise more closely
- **B.** The decay factor only controls the sign of the update, not its smoothness
- **C.** The decay factor has no effect on smoothness, only on the overall magnitude of the average
- **D.** A higher decay factor always causes the average to diverge to infinity

---

### Question 2/5

SGD with momentum keeps a running 'velocity' built from past gradients, rather than reacting only to the current gradient at each step. What core idea does this add to plain gradient descent?

- **A.** It lets the optimizer keep moving in directions that have been consistently downhill across recent steps, building up speed the way physical momentum would
- **B.** It keeps a running average of the model's past output predictions instead of its gradients
- **C.** It replaces the loss function with a simpler approximation to speed up computation
- **D.** It forces the learning rate to double at every step

---

### Question 3/5

Standard momentum computes the gradient at the current position, then applies the accumulated velocity. Nesterov Accelerated Gradient instead computes the gradient at a 'look-ahead' position — roughly where the velocity is about to carry the parameters. What advantage does this give NAG over standard momentum?

- **A.** It lets the optimizer 'peek' at where momentum is about to carry it, so if that direction is starting to lead uphill, the gradient there gives a corrective signal earlier, before the update overshoots rather than after
- **B.** It removes the need for a velocity term entirely
- **C.** It always uses a larger learning rate than standard momentum
- **D.** It evaluates two full gradients per step, which mathematically guarantees a lower final loss

---

### Question 4/5

AdaGrad divides each parameter's learning rate by a value that keeps accumulating the square of every past gradient for that parameter, and this accumulator never resets or shrinks. What happens to the effective learning rate over a long training run as a result?

- **A.** It shrinks steadily as training progresses, and can eventually become so small that learning effectively stalls well before convergence
- **B.** It grows without bound, causing the optimizer to take increasingly large, unstable steps
- **C.** It stays constant, since the accumulator only affects direction, not step size
- **D.** It oscillates unpredictably between large and small values every step

---

### Question 5/5

Training with a fixed learning rate throughout can cause oscillation near the minimum once the loss surface flattens. Why does learning rate scheduling (e.g., decaying η over epochs) help address this?

- **A.** A large step size is needed throughout training to guarantee convergence, so scheduling is never beneficial
- **B.** Scheduling increases the learning rate over time so training accelerates as the loss decreases
- **C.** A large fixed step size that helps escape flat regions early on can cause overshooting once close to a minimum; shrinking η later allows smaller, more precise steps that settle into the minimum
- **D.** Scheduling replaces the gradient computation, so the loss function itself changes each epoch

---

## Topics covered

**Syllabus units:** 2.5 Momentum, Nesterov, EWMA & LR Scheduling; 2.6 Adaptive Optimisers

- EWMA decay factor: higher β is smoother but slower to react, Q1
- SGD with momentum: velocity built from past gradients, Q2
- Nesterov: gradient at the look-ahead position, Q3
- Learning-rate scheduling stops oscillation near the minimum, Q5
- AdaGrad's ever-growing accumulator shrinks the effective learning rate, Q4
