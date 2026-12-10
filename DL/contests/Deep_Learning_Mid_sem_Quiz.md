# Deep Learning Mid sem Quiz

- **Subject:** DL - E (Deep Learning)
- **Type:** Quiz contest
- **Date:** 14 Oct 2026
- **Questions:** 30
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/txayzac93yzq
- **Contest list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Contest&subject=v0lmd610dxck&contest-tab=quiz

---

## Questions

### Question 1/30

*XP: 2*

Backpropagation computes the gradient of the loss with respect to a weight in an early layer primarily by repeatedly applying which calculus rule along the path from the output to that weight?

- **A.** The product rule applied only at the output layer
- **B.** The chain rule
- **C.** Bayes’ rule applied to hidden-layer activations
- **D.** The quotient rule applied to every weight

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Backpropagation applies the chain rule through the computational graph. Local derivatives are combined to obtain each parameter’s effect on the loss. The product and quotient rules alone do not describe this propagation, and Bayes’ rule concerns probabilities.

</details>

---

### Question 2/30

*XP: 2*

A model is trained with a learning rate that is far too large for the loss surface. What is the most likely observed behavior?

- **A.** The loss decreases very slowly but steadily
- **B.** The loss decreases smoothly and reaches the minimum faster than usual
- **C.** The loss oscillates or diverges instead of decreasing steadily
- **D.** The loss stays exactly constant throughout training

<details><summary>Answer</summary>

**Correct answer:** C

**Explanation:** An excessively large learning rate causes each update to overshoot the minimum, producing oscillation or outright divergence rather than steady, smooth convergence. Slow steady decrease describes a rate that is too small, not too large, and a constant loss would mean no learning is happening at all.

</details>

---

### Question 3/30

*XP: 4*

During training, Stochastic Gradient Descent (SGD) may continue to move back and forth around a region of low loss instead of following a smooth path directly toward the minimum. Which explanation best accounts for this behavior?

- **A.** Each parameter update is based on the gradient from an individual training example, so the update direction can differ from the gradient of the complete dataset.
- **B.** Each parameter update uses an unbiased estimate of the full-dataset gradient, so successive updates are expected to follow nearly identical directions.
- **C.** SGD repeatedly evaluates the complete training set before updating the parameters, but random initialization causes fluctuations near the minimum.
- **D.** SGD produces different parameter updates mainly because the objective function itself changes whenever a different training example is selected.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** In SGD, each update is computed from a single training example. Although such gradients can provide useful estimates of the overall direction, individual examples may suggest noticeably different directions. This introduces gradient variance, producing a noisy optimization trajectory and possible oscillations near a minimum.

</details>

---

### Question 4/30

*XP: 4*

A neural network is trained on **8,000 samples** for **30 epochs** using mini-batch SGD. The batch size is reduced from **400 to 40**, while the learning rate, optimizer, dataset, and number of epochs remain unchanged. Assume every mini-batch causes one parameter update and that batches are sampled independently.

- **A.** The model performs 10× more parameter updates over training, while each update is based on a gradient estimate with generally higher variance.
- **B.** The model performs the same total number of updates, but the gradients become noisier because fewer samples contribute to each estimate.
- **C.** The model performs 10× more updates per epoch, but averaging gradients over more updates makes each individual gradient estimate less variable.
- **D.** The model performs 10× fewer updates per epoch, while the reduced batch size increases stochasticity and therefore gradient variance.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Reasoning:
With batch size 400:
\[
8000/400 = 20 \text{ updates/epoch}
\]
With batch size 40:
\[
8000/40 = 200 \text{ updates/epoch}
\]
So the number of updates rises from \(20\times30=600\) to \(200\times30=6000\), i.e. 10× more updates.
Because each gradient estimate now uses only 40 samples instead of 400, it generally has higher sampling variance, so the gradient is noisier.
This is harder because students must apply both update-count calculation and gradient-variance reasoning, while avoiding the tempting misconception that more updates automatically make each gradient estimate less noisy.

</details>

---

### Question 5/30

*XP: 2*

What is the primary purpose of early stopping during neural network training?

- **A.** To halt training once a monitored validation metric stops improving, reducing overfitting
- **B.** To halt training once the training loss reaches exactly zero
- **C.** To halt training after a fixed number of epochs regardless of performance
- **D.** To halt training the first time the learning rate is reduced

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Early stopping tracks a validation metric and halts training -- usually restoring the best-seen checkpoint -- once that metric stops improving, which helps prevent the model from continuing to fit noise in the training data at the expense of generalization. It is not tied to reaching zero training loss, a fixed epoch count, or a learning-rate event.

</details>

---

### Question 6/30

*XP: 4*

A network uses several linear layers but no nonlinear activation. It receives only the two original binary inputs and must classify all four XOR cases using a threshold on one output. Training has converged but classification remains imperfect. Which change directly removes the representational limitation?

- **A.** Add a hidden ReLU layer of sufficient width
- **B.** Add wider linear layers while keeping all activations linear
- **C.** Use smaller learning-rate steps while keeping the same model
- **D.** Run additional epochs while keeping the same linear layers

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** A composition of linear layers is still linear. Thresholding its scalar output creates a linear decision boundary, which cannot separate XOR. A sufficiently wide nonlinear hidden layer can represent XOR. Width or depth alone without nonlinearities does not change the linear function class; changing optimization settings does not remove this representational limitation.

</details>

---

### Question 7/30

*XP: 2*

A model achieves 99% accuracy on training data but only 62% on the test set. Which phenomenon does this most likely indicate?

- **A.** Underfitting
- **B.** Overfitting
- **C.** Data leakage in the test set
- **D.** Vanishing gradients

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** A large train-test gap (99% vs 62%) is the classic signature of overfitting: the model has memorized training-specific patterns/noise instead of learning generalizable features. Underfitting would show poor performance on both sets.

</details>

---

### Question 8/30

*XP: 6*

Question: Two classification models are evaluated across multiple training samples using a confusion matrix and metrics such as precision, recall, and classification error. Model A exhibits consistently similar error patterns across different training samples but maintains a relatively high average error rate. Model B achieves a lower average error rate, but its precision and recall fluctuate substantially across different training samples. Which statement most accurately characterizes the bias–variance properties of these models?

- **A.** Model A has high variance, Model B has high bias
- **B.** Model A has high bias, Model B has high variance
- **C.** Both suffer equally from bias and variance
- **D.** Model A is overfitting, Model B is underfitting

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Consistent error across samples but high on average = systematic error = high bias. Error that fluctuates a lot with the sample = sensitivity to training data = high variance. This matches Model A -> high bias, Model B -> high variance.

</details>

---

### Question 9/30

*XP: 2*

Test error vs. model complexity first decreases, then increases near the interpolation threshold, then decreases again with further complexity. This pattern is best described as:

- **A.** The classical bias-variance tradeoff
- **B.** Double descent
- **C.** Gradient explosion
- **D.** Early stopping behavior

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** This dip-spike-dip shape is precisely what distinguishes double descent from the classical single U-shaped bias-variance curve.

</details>

---

### Question 10/30

*XP: 2*

What does applying dropout during training involve?

- **A.** Randomly deactivating a subset of neurons on each training pass
- **B.** Permanently removing a fraction of the weights
- **C.** Reducing the learning rate at fixed intervals
- **D.** Removing outlier data points before training

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Dropout works by randomly zeroing out a fraction of neurons/activations on each forward pass during training, forcing the network not to rely on any single path.

</details>

---

### Question 11/30

*XP: 4*

A neural network uses L2 regularization, where the loss function is:

**J(w) = J_data(w) + λ Σw²**

For a particular weight, **w = 2.0**, the gradient from the data-loss term is **−0.6**. If the learning rate is **0.1** and the L2 regularization coefficient **λ = 0.05**, what will be the value of this weight after one gradient-descent update?

- **A.** 2.04
- **B.** 2.05
- **C.** 1.96
- **D.** 1.94

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** egularized gradient = -0.6 + 2(λ)(w) = -0.6 + 2(0.05)(2) = -0.4

Updated weight = w - η(gradient) = 2 - 0.1(-0.4) = 2.04

Therefore, the updated weight is 2.04.

</details>

---

### Question 12/30

*XP: 4*

A neural network is trained using **L1 regularization** with a learning rate of **0.1** and regularization strength **λ = 0.05**. Consider two weights:

-  

**w₁ = 1.5**, with data-loss gradient = **−0.4**

-  

**w₂ = −0.8**, with data-loss gradient = **+0.3**

For L1 regularization, the regularization term contributes **+λ for a positive weight** and **−λ for a negative weight** during the update.

After one gradient-descent step, which pair of updated weights is correct?

- **A.** w₁ = 1.535, w₂ = −0.825
- **B.** w₁ = 1.545, w₂ = −0.835
- **C.** w₁ = 1.535, w₂ = −0.835
- **D.** w₁ = 1.545, w₂ = −0.825

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Reasoning:

For w₁, the effective update uses:

−0.4 + 0.05 = −0.35

Therefore:

w₁ = 1.5 − 0.1(−0.35) = 1.535

For w₂, because the weight is negative:

0.3 − 0.05 = 0.25

Therefore:

w₂ = −0.8 − 0.1(0.25) = −0.825

Hence, the correct pair is:

A. w₁ = 1.535, w₂ = −0.825

</details>

---

### Question 13/30

*XP: 4*

During normal inference, which statistics does Batch Normalization typically use?

- **A.** Mean and variance calculated from each prediction batch
- **B.** Running mean and variance collected during model training
- **C.** Fixed mean and variance selected before model training
- **D.** Mean and variance calculated from the final model output

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** During normal inference, Batch Normalization typically uses running estimates of the mean and variance collected during training.

</details>

---

### Question 14/30

*XP: 6*

Two parameters in a neural network experience different gradient histories during training. Parameter **w1** consistently receives gradients with large magnitudes, while parameter **w2** receives smaller and more variable gradients. Adam keeps moving averages of both the gradients and squared gradients separately for each parameter.

- **A.** Adam uses the average gradient to retain directional information and the squared-gradient average to scale each parameter’s effective update size.
- **B.** Adam uses the average gradient to control update magnitude and the squared-gradient average to determine each parameter’s preferred update direction.
- **C.** Adam uses the average gradient to combine parameter histories and the squared-gradient average to enforce nearly identical updates across parameters
- **D.** Adam uses the average gradient mainly for recent-step information and the squared-gradient average to decide whether momentum should influence the update

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Adam keeps two running statistics for each parameter. The average gradient captures the general direction in which the parameter has been moving, similar to momentum. The average of squared gradients reflects how large the recent gradients have been and is used to scale the step size for that specific parameter.

</details>

---

### Question 15/30

*XP: 4*

A multilayer neural network is initialized such that every neuron within a hidden layer has the same non-zero weight values and the same bias. The training data contain diverse input patterns, and the optimizer updates parameters normally.

Which statement best explains why this initialization can still prevent the hidden neurons from learning diverse features?

- **A.** Neurons with identical initial parameters process the same inputs similarly and receive matching gradient updates, so their parameters remain synchronized during training.
- **B.** Neurons with identical initial parameters process different samples independently, but the optimizer gradually forces their parameters toward a common solution
- **C.** Neurons with identical initial parameters initially behave similarly, but differences in training samples are sufficient to make their gradient updates become independent.
- **D.** Neurons with identical initial parameters receive similar activations, but nonlinear activation functions automatically create enough variation to break the symmetry

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** If neurons in the same layer begin with identical weights and biases, they compute the same transformation of the input. During backpropagation, they also receive the same gradient information, so their parameters are updated in the same way.
Therefore, the neurons remain symmetric and learn essentially the same feature instead of different features. This is why random initialization is generally used to break symmetry.

</details>

---

### Question 16/30

*XP: 4*

Why are different neurons normally initialized with different random weights?

- **A.** To make all neurons begin with identical output values
- **B.** To remove the need for nonlinear activation functions
- **C.** To guarantee the initial training loss is zero
- **D.** To let different neurons learn different feature representations

<details><summary>Answer</summary>

**Correct answer:** D

**Explanation:** Different random weights break symmetry, allowing different neurons to learn different feature representations.

</details>

---

### Question 17/30

*XP: 4*

Why does He initialization use a larger weight variance than Xavier initialization for ReLU layers?

- **A.** ReLU doubles the magnitude of every positive activation value.
- **B.** ReLU discards negative activations, which reduces signal variance.
- **C.** ReLU requires positive biases to maintain nonzero gradients.
- **D.** ReLU normalizes each activation using the batch variance.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** ReLU sets negative pre-activations to zero, causing some signal loss. He initialization uses a larger variance to compensate for this effect.

</details>

---

### Question 18/30

*XP: 4*

In a deep neural network using tanh activations, Xavier initialization chooses the initial weight scale based on the number of inputs and outputs of a layer. Which statement best explains the purpose of this choice?

- **A.** It helps keep the variance of activations and gradients reasonably stable across layers, reducing the risk of vanishing or exploding signals.
- **B.** It forces all neurons in a layer to begin with nearly identical outputs, reducing random fluctuations during the first few training steps.
- **C.** It increases the magnitude of weights in deeper layers so that weak gradients can be amplified as they move backward through the network
- **D.** It ensures that each layer receives zero-mean activations regardless of the input distribution, removing the need for normalization methods.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Xavier initialization selects the weight variance so that the scale of signals is not drastically amplified or reduced as they pass through successive layers. This helps both forward activations and backward gradients remain in a useful range, especially with activations such as tanh or sigmoid-like functions.
Bloom’s Level: Understand — the student must explain the purpose of Xavier initialization rather than calculate the initialization values.

</details>

---

### Question 19/30

*XP: 6*

#### Question:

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

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Because the filter gives a positive sign for top-to-bottom bright-to-dark transitions and a negative sign for dark-to-bright transitions, the ReLU function clips the negative output to zero. As a result, the feature map fires strongly for one edge direction but completely ignores the opposite direction.

</details>

---

### Question 20/30

*XP: 4*

The stride of a convolutional layer is changed from 1 to 2 while the kernel size and channel counts stay the same. What happens to the number of learnable parameters?

- **A.** It stays the same
- **B.** It halves
- **C.** It doubles
- **D.** It drops to a quarter

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** The number of parameters (kernel weights and biases) depends only on the kernel size and channel counts. Stride changes how many positions the same weights are applied at, which affects the output size, not the parameter count.

</details>

---

### Question 21/30

*XP: 4*

In a convolution, what does “valid” padding mean?

- **A.** No padding; only fully-fitting kernel positions are kept
- **B.** Padding is chosen so the output size equals the input size
- **C.** Padding is added only on the right and bottom edges
- **D.** The input is mirrored at its edges before convolving

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** A “valid” convolution uses no padding and keeps only the positions where the whole kernel lies inside the input, so the output is smaller than the input. The second option describes “same” padding, and the last describes reflection padding.

</details>

---

### Question 22/30

*XP: 4*

A CNN applies the same learned filter across an entire image. In the resulting feature map, locations P and Q have activation values of **8.2** and **0.4**, respectively. Assume the same activation function and no normalization is applied between the convolution and the feature map.A researcher makes four interpretations of these observations. Which interpretation is the most technically justified?

- **A.** The image region corresponding to P matches the pattern represented by the filter more strongly than the region corresponding to Q.
- **B.** The image region corresponding to P necessarily contains greater pixel intensity than the region corresponding to Q.
- **C.** The image region corresponding to P contains more visual information because its feature-map value is numerically larger.
- **D.** The image region corresponding to P contributes more strongly to every later CNN layer because its activation value is larger.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** A feature-map value indicates how strongly the local input region responds to the particular learned filter. Therefore, the larger activation at P provides evidence that the local pattern around P matches the feature detected by that filter more strongly.

</details>

---

### Question 23/30

*XP: 4*

You are analyzing a Convolutional Neural Network (CNN) trained to detect subtle, low-contrast structural cracks in industrial machinery images. During testing, you notice that while the model correctly localizes the region of interest, it frequently fails to detect fine line boundaries, causing the bounding boxes to collapse or miss the precise edges of the crack.  

Assuming the input resolution and convolutional layer stride remain fixed, which of the following modifications to the pooling strategy is most likely to resolve this issue, and why?

- **A.** Replace Max Pooling with Average Pooling, because Average Pooling preserves extreme feature values (brightest/darkest pixels) that define sharp edges.
- **B.** Replace Max Pooling with Average Pooling, because Average Pooling retains background texture information and smoothes features, preventing the loss of continuous fine-grained edge structures.
- **C.** Increase the stride of the Max Pooling layer, because a higher stride reduces spatial dimensions more aggressively and highlights high-frequency details.
- **D.** Retain Max Pooling but increase the pool size (e.g., from 2x2 to 4x4), because larger receptive fields capture global context better, which helps refine small edge details.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Average Pooling computes the mean of the feature map region, preserving background texture and smoother gradient transitions, which helps retain continuous fine-line structures.

Max Pooling selects only the maximum activation value within a window, discarding all other spatial and context information. For very fine or subtle features (like faint cracks), Max Pooling can lead to spatial information loss or noise sensitivity, making boundary edges jagged or discontinuous.

</details>

---

### Question 24/30

*XP: 4*

A CNN contains several stacked convolutional layers with 3 × 3 kernels and stride 1. A neuron in an early layer responds to a small local edge, while a neuron in a deeper layer responds to a larger structure such as part of an object.

- **A.** The deeper neuron depends indirectly on a larger region of the original image because successive convolutional layers expand its effective receptive field.
- **B.** The deeper neuron receives a larger kernel automatically because kernel size increases as information passes through successive convolutional layers.
- **C.** The deeper neuron observes the entire image because stacking convolutional layers removes the locality imposed by the earlier convolution operations.
- **D.** The deeper neuron responds to larger structures mainly because deeper layers contain more filters, even though each neuron sees the same input region as earlier layers.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Each convolutional neuron initially sees only a local region. But when convolutional layers are stacked, a neuron in a deeper layer depends on several neurons from the previous layer, and each of those already depends on a local region of the original image. Therefore, the effective receptive field grows with depth.

</details>

---

### Question 25/30

*XP: 4*

A convolutional stack is equivariant to interior shifts until a 2×2 max-pool with stride 2. Moving a small pattern one pixel changes the final score. Which analysis best explains the change?

- **A.** Shared kernels relearn filters separately at every shifted location.
- **B.** Stride-two pooling samples a different phase after a one-pixel shift.
- **C.** The max operator averages every feature map across all positions.
- **D.** Horizontal translation changes the learned convolution weights at test time.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Stride-two pooling downsamples on a fixed spatial grid. A one-pixel translation changes alignment with that grid, so the pooled representation need not be a translated copy.

</details>

---

### Question 26/30

*XP: 4*

A pretrained VGG-style model has a fixed fully connected head sized for a 7×7 feature grid. Inputs must remain 160×160, and the learned head weights must be reused. Which modification makes tensor dimensions compatible?

- **A.** Apply global average pooling to 1×1 and keep the original dense matrix.
- **B.** Resize the feature map to 14×14 before the original dense matrix.
- **C.** Add a 3×3 convolution before flattening, then keep the same dense matrix.
- **D.** Adaptively pool the feature map to 7×7 before the unchanged dense head.

<details><summary>Answer</summary>

**Correct answer:** D

**Explanation:** The original dense head expects a flattened feature vector from a 7×7 grid. Adaptive pooling can provide that spatial size while retaining the pretrained dense weights; it does not guarantee unchanged accuracy.

</details>

---

### Question 27/30

*XP: 4*

An experiment cannot change depth, width, data, or add skip paths. Which intervention/change most directly targets gradient shattering as proposed for deep plain networks?

- **A.** Add an additive identity bypass around transformation blocks so gradient covariance remains well-conditioned at extreme depths.
- **B.** Expand minibatch sample size across training iterations so gradient direction variance remains stable across deep layers.
- **C.** Raise dropout probability across intermediate feature maps so activation noise remains balanced along deep paths.
- **D.** Reduce step learning rate during optimization steps so weight magnitude updates remain small across successive epochs.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** Adding an identity shortcut (e.g., y = f(x) + x) fundamentally changes the backpropagation path.

Linear Path Propagation: The constant identity term  guarantees that a clean, un-multiplied linear pathway exists directly from the loss back to any intermediate layer.

Covariance Impact: Instead of decaying exponentially, the gradient covariance in residual-style architectures decays sublinearly  depending on scaling factors). This preserves spatial correlation and keeps the covariance matrix well-conditioned even at extreme depths.

</details>

---

### Question 28/30

*XP: 6*

A researcher observes that increasing the depth of a plain CNN eventually increases its **training error**, whereas a ResNet of comparable depth continues to optimize effectively. Which interpretation best explains this behavior?

- **A.** Residual connections preserve earlier representations while allowing deeper layers to learn additional transformations, thereby reducing the risk that useful information is progressively lost across many nonlinear layers.
- **B.** Residual connections reformulate the desired transformation relative to the block input, making it easier for added layers to represent mappings close to an identity transformation when substantial modification is unnecessary.
- **C.** Residual connections provide an alternative route for activations and gradients, making the optimization landscape smoother and ensuring that deeper networks converge toward solutions at least as accurate as shallower networks.
- **D.** Residual connections combine transformed and untransformed representations at each block, enabling deeper networks to reuse previously extracted features rather than repeatedly reconstructing them through successive convolutional operations.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** ResNet does not require every added block to learn a completely new mapping from scratch. Instead, the block learns a transformation relative to its input.
If the extra layers are not useful, the residual part can become very small, so the block behaves nearly like an identity mapping. This prevents unnecessary deeper layers from degrading the already useful representation.
That is why B best explains why ResNet can optimize very deep networks more effectively than a plain CNN.
The other options mention valid benefits of skip connections, but they do not explain the degradation problem as directly as option B.

</details>

---

### Question 29/30

*XP: 4*

#### You are designing a custom lightweight computer vision architecture inspired by the GoogLeNet (Inception v1) module. Your goal is to process an input feature map of shape **56 × 56 × 256** through a naive multi-scale feature extractor that applies 1×1, 3×3, and 5×5 convolutions in parallel, followed by a 3×3 max pooling branch.  

However, running 3×3 and 5×5 convolutions directly on 256 input channels requires a massive number of floating-point operations (FLOPs).  

To redesign this naive block into a computationally efficient Inception module without dropping spatial resolution or reducing the number of parallel branches, which architectural construction should you implement?

- **A.** Insert 1×1 convolutions with fewer filters (e.g., 64) before the 3×3 and 5×5 convolutions, and after the 3×3 max pooling layer, to reduce input channel depth before heavy spatial operations.
- **B.** Replace all 3×3 and 5×5 2D spatial convolutions with 1×1 3D depthwise convolutions, then concatenate their feature maps along the spatial dimension.
- **C.** Place a single 3×3 average pooling layer at the very beginning of the block to downsample spatial dimensions (56×56 → 28×28) before feeding the feature map into all parallel convolutional branches.
- **D.** Append 1×1 convolutions immediately after the 3×3 and 5×5 convolutions to shrink output channel depth back down to match the input channel depth.

<details><summary>Answer</summary>

**Correct answer:** A

**Explanation:** The core innovation of the Inception module (GoogLeNet) is the use of 1 x 1 convolutions as bottleneck layers for dimensionality reduction. Placing a 1 x 1 convolution before high-cost spatial convolutions (3 x 3 and 5 x 5) reduces the channel depth (e.g., from 256 down to 64), dramatically cutting the total FLOPs. For the max pooling path, the 1 x 1 convolution is placed after pooling to compress the channel depth of the pooled output.

</details>

---

### Question 30/30

*XP: 6*

The following code shows an evaluation loop for a trained custom PyTorch model containing `nn.Dropout` and `nn.BatchNorm2d` layers. The team wrote the following code to compute test loss:  

"""  
import torch  

def evaluate_model(model, test_loader, criterion):  
# Set evaluation mode  
model.eval()  

total_loss = 0.0  
for inputs, labels in test_loader:  
# Forward pass  
outputs = model(inputs)  
loss = criterion(outputs, labels)  
total_loss += loss.item()  

return total_loss / len(test_loader)  
"""

Evaluate this evaluation function. What is the main issue with this implementation, and how will it affect execution?

- **A.** model.eval() disables gradient tracking, so calling loss.item() will raise a RuntimeError because the gradient history was not calculated.
- **B.** The code unnecessarily tracks gradient history, leading to high memory consumption and slower execution during inference.
- **C.** model.eval() freezes model weights, but nn.BatchNorm2d will still continue to compute and update its running mean and variance statistics on the test data.
- **D.** model.eval() only affects top-level layers; child sub-modules like nn.Dropout inside custom sub-networks will remain in training mode unless .eval() is called on them individually.

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** Calling model.eval() changes the behavior of layers like nn.Dropout (deactivates dropping) and nn.BatchNorm2d (uses stored running stats instead of batch stats). However, model.eval() does NOT stop PyTorch from tracking gradients or building the autograd computation graph. To disable gradient computation and save memory/GPU VRAM during evaluation, you must wrap the loop in with torch.no_grad(): or torch.inference_mode()

</details>

---

## Topics covered

**Syllabus units:** 2.2–2.6 Backpropagation and Optimisers; 3.1–3.4 Generalisation and Regularisation; 4.1–4.4 CNNs; 1.1 XOR

- Backpropagation applies the chain rule, Q1
- Learning rate too large, Q2
- SGD oscillation around the minimum, Q3
- Updates per epoch when batch size drops from 400 to 40, Q4
- Linear layers can't solve XOR: add a nonlinear hidden layer, Q6
- Overfitting from a train-test gap, Q7
- Bias vs variance from error patterns across samples, Q8
- Double descent, Q9
- Dropout during training, Q10
- Hand weight update with L2 and with L1 regularisation, Q11, Q12
- Batch norm statistics at inference, Q13
- Adam on parameters with large vs small/noisy gradients, Q14
- Early stopping, Q5
- Identical initialisation (symmetry) and why weights are random, Q15, Q16
- He vs Xavier initialisation, Q17, Q18
- Hand convolution of an edge kernel on a horizontal boundary, Q19
- Stride doesn't change parameter count, Q20
- 'Valid' padding, Q21
- Feature-map activation values, Q22
- Max vs average pooling for fine edges, Q23
- Receptive field grows with depth, Q24
- Max pooling breaks shift equivariance, Q25
- Adaptive pooling to 7×7 for a pretrained VGG head, Q26
- Shattered gradients and identity bypasses, Q27
- Degradation in deep plain CNNs vs ResNet, Q28
- Inception compute cost on a 56×56×256 input, Q29
- Evaluation loop with dropout and batch norm (model.eval, no_grad), Q30
