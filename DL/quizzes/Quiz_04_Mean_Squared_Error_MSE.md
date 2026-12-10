# Mean Squared Error (MSE), Mean Absolute Error (MAE), Cross-entropy loss, Hinge L ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 26 Aug 2026
- **Questions:** 5
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/ncha3q4p3lwd
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Mean Squared Error (MSE), Mean Absolute Error (MAE), Cross-entropy loss, Hinge Loss, Computational Graphs

---

## Questions

### Question 1/5

"A regression model predicting a loan default risk score is trained with  
L = (1/n) Σᵢ₌₁ⁿ (yᵢ - ŷᵢ)²  
What is this loss function called, and why is the term (yᵢ - ŷᵢ) squared?"

- **A.** MAE, L = (1/n) Σᵢ |yᵢ - ŷᵢ| — squaring keeps errors interpretable in the original units
- **B.** MSE — squaring makes every error non-negative and penalizes large errors more heavily than small ones
- **C.** Cross-Entropy, L = -Σᵢ yᵢ log(ŷᵢ) — squaring converts errors into probabilities
- **D.** Hinge Loss, L = max(0, 1 - yf(x)) — squaring creates a safety margin around each prediction

---

### Question 2/5

What is a computational graph in the context of training neural networks?

- **A.** A visualization used only to display the final trained model's predictions
- **B.** A directed graph where nodes represent operations or variables and edges represent the flow of data, used to structure both the forward computation and the gradient computation
- **C.** A graph that plots training accuracy against the number of epochs
- **D.** A random graph structure used only to initialize network weights

---

### Question 3/5

Given L_MSE = (1/n) Σᵢ (yᵢ - ŷᵢ)² and L_MAE = (1/n) Σᵢ |yᵢ - ŷᵢ|, a bank switches from L_MSE to L_MAE after a few extremely large fraudulent transactions were distorting training. Which statement explains why?

- **A.** ∂L_MAE/∂ŷᵢ = 0 whenever yᵢ is an outlier
- **B.** L_MAE grows as O(|error|) rather than O(error²), so a single large outlier contributes proportionally less to the total loss than it would under L_MSE
- **C.** L_MAE requires ŷᵢ ∈ [0, 1] for every prediction
- **D.** L_MAE = (L_MSE)² for every regression task

---

### Question 4/5

Binary cross-entropy is  
L = -(1/n) Σᵢ₌₁ⁿ [yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ)]  
Minimizing L over θ is equivalent to maximizing which likelihood expression?

- **A.** Πᵢ (yᵢ - ŷᵢ)²
- **B.** Πᵢ max(0, 1 - yᵢf(xᵢ))
- **C.** Πᵢ ŷᵢ^yᵢ · (1 - ŷᵢ)^(1 - yᵢ)   — the Bernoulli likelihood
- **D.** Πᵢ N(yᵢ ; ŷᵢ, σ²)   — the Gaussian likelihood

---

### Question 5/5

Hinge loss is defined as  
L(y, f(x)) = max(0, 1 - y·f(x)),  y ∈ {-1, +1}  
For a correctly classified point with y·f(x) = 2.5, what is L?

- **A.** L = 2.5
- **B.** L = 0
- **C.** L = 1
- **D.** L = -1.5

---

## Topics covered

**Syllabus units:** 2.1 Loss Functions & Maximum Likelihood; 2.2 Computational Graphs & Backpropagation

- MSE: name and why the error is squared, Q1
- MSE vs MAE with outliers (MAE is robust), Q3
- Binary cross-entropy = negative log of the Bernoulli likelihood, Q4
- Hinge loss for a correctly classified point (y·f(x) = 2.5 → 0), Q5
- What a computational graph is, Q2
