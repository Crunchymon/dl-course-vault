# Universal Approximation Theorem, Depth trade off, Width Trade off, Loss Function ... - Post Class

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Learning to implement BCE Loss on batch of predictions

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Cross-entropy loss

**Original link:** https://my.newtonschool.co/playground/newton-box/1f6s543uzawo/

Write a Python function binary_cross_entropy(y_true, y_pred) that computes the BCE loss for a batch of predictions. Assume y_true and y_pred are NumPy arrays.  
Handle numerical stability by clipping predictions to avoid log⁡(0)\log(0).  
Verify your function on:  
**y_true **= np.array([1, 0, 1])  
** y_pred **= np.array([0.9, 0.1, 0.8])

---

### Question 2/2: BCE VS MSE

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Mean Squared Error (MSE)

**Original link:** https://my.newtonschool.co/playground/newton-box/mcubh504ygfo/

Train a **logistic regression **model (you may use PyTorch or TensorFlow) on a binary classification dataset (e.g., sklearn’s make_classification). Train the model twice: once with **Binary Cross Entropy loss**, once with **Mean Squared Error (SSR)**. Plot the loss curves and compare convergence speed.  
Explain why one loss is better suited for this task

---

## Topics covered

**Syllabus unit:** 2.1 Loss Functions

- Binary cross-entropy on a batch in NumPy, Q1
- Logistic regression trained with BCE vs MSE, Q2
