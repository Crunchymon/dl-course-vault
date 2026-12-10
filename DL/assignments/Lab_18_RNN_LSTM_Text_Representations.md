# RNN, LSTM, Text Representations

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 3
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/3: Long Complaint Bot: Which Words Does an RNN Forget?

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/4sbrwxrgy7lt/

A bank's bot reads long customer complaints with an RNN, and the most important word is often at the very start. While the bot learns, the error signal travels **backwards through every word** and gets multiplied at each step. It can shrink to almost zero (vanishing gradient) or blow up (exploding gradient), so early words may barely affect learning.

You can measure this. Backpropagate from the final memory `h_n`, and the size of the gradient at each word tells you that word's **influence**. With a 1-unit RNN whose memory weight is `w`, a word `k` steps from the end has an influence of exactly `w^k`.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `signal_after(factor, n)`: return 1 multiplied by `factor`, `n` times.
- Complete the function `signal_fate(factor, n)`: using the signal after `n` steps, return `"vanishes"` if it is below `VANISH_BELOW`, `"explodes"` if it is above `EXPLODE_OVER`, and `"stays"` otherwise.
- Complete the function `word_influence(rnn, x)`: copy `x` with `x.clone().requires_grad_(True)`, run the RNN, call `h_n.sum().backward()`, and return `x_copy.grad.norm(dim=-1)[0]`, one value per word. The `x` passed in must not change.
- `influence`: the influence of each word of `x` on `rnn_long`.
- `toy_influence`: the influence of each word for `make_toy_rnn(W_SMALL)` on `torch.zeros(1, N_WORDS, 1)`.
- Complete the function `first_vs_last(influence)`: return the first word's influence divided by the last word's, as a plain number using `.item()`.
- Complete the function `memory_reach(influence, cutoff)`: return how many words have an influence of at least `cutoff` times the last word's influence, as a plain number using `.sum().item()`.

**Example 1:**

```
Input:  VANISH_BELOW = 0.001, EXPLODE_OVER = 1000
Output: signal_fate(0.5, 20) = "vanishes"
        signal_fate(2.0, 20) = "explodes"
        signal_fate(0.9, 5)  = "stays"
Explanation: 0.5^20 is about 0.000001 and 2^20 is about 1,000,000, but 0.9^5 is about 0.59.
```

**Example 2:**

```
Input:  rnn = make_toy_rnn(0.1), x = torch.zeros(1, 3, 1)
Output: word_influence(rnn, x) = [0.01, 0.1, 1.0]
Explanation: the first word is 2 steps from the end, so its influence is 0.1^2 = 0.01.
```

**Example 3:**

```
Input:  influence = [0.1, 0.8, 0.3, 4.0], cutoff = 0.05
Output: first_vs_last(influence) = 0.025
        memory_reach(influence, cutoff) = 3
Explanation: 0.1 / 4.0 = 0.025. The limit is 0.05 * 4.0 = 0.2, and 0.8, 0.3 and 4.0 reach it.
```

**Constraints:**

- The RNN has one layer, `batch_first=True`, and `x` has shape `[1, words, size]`.
- 10 ≤ words ≤ 60, and 0.5 ≤ `w` ≤ 1.5.
- Influence values can be as small as 1e-20, so never round them.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 2/3: Cafe Reviews: N-grams

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/od5fl7oazcsq/

A cafe in Pune sorts its customer reviews automatically. Counting single words cannot tell `not good` from `good`, because it throws away word order. An **N-gram** is a run of N consecutive words, so counting 2-grams keeps the phrase `not good` as one feature. A text of T words has T - N + 1 N-grams, and the number of features grows quickly as N grows.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `make_ngrams(words, n)`: return every run of `n` consecutive words, each joined with `' '.join`. Return an empty list if there are fewer than `n` words.
- Complete the function `build_vocab(docs, n_min, n_max)`: return a dict that gives each unique N-gram of every size from `n_min` to `n_max` a position, in `sorted` order, using `tokenize`.
- Complete the function `ngram_vector(text, vocab, n_min, n_max)`: return a vector made with `torch.zeros(len(vocab))` that holds the count of each known N-gram. Unknown N-grams are ignored.
- `matrix`: all of `REVIEWS` encoded with `torch.stack`, one row per review.
- `new_vector`: `NEW_REVIEW` encoded with the same vocabulary.
- Complete the function `feature_counts(docs, ranges)`: return one vocabulary size per `[n_min, n_max]` pair.
- Complete the function `same_features(text_1, text_2, n_min, n_max)`: build a vocabulary from the two texts and return whether their vectors are identical, using `torch.equal`.

**Example 1:**

```
Input:  words = ['coffee', 'too', 'sweet'], n = 2
Output: ['coffee too', 'too sweet']
Explanation: 3 words give 3 - 2 + 1 = 2 runs of 2 words.
```

**Example 2:**

```
Input:  docs = ['too sweet', 'too cold'], n_min = 1, n_max = 2
Output: {'cold': 0, 'sweet': 1, 'too': 2, 'too cold': 3, 'too sweet': 4}
Explanation: sizes 1 and 2 are both collected, then all N-grams are sorted and numbered.
```

**Example 3:**

```
Input:  text = 'too sweet too sweet bad', the vocab of Example 2, n_min = 1, n_max = 2
Output: [0., 2., 2., 0., 2.]
Explanation: 'sweet', 'too' and 'too sweet' each appear twice. 'bad', 'sweet too' and 'sweet bad' are not in the vocabulary, so they are ignored.
```

**Example 4:**

```
Input:  text_1 = 'tea hot milk cold', text_2 = 'tea cold milk hot'
Output: same_features(text_1, text_2, 1, 1) = True
        same_features(text_1, text_2, 2, 2) = False
Explanation: both texts use the same words, but only the 2-grams notice the different order.
```

**Constraints:**

- 2 ≤ number of reviews ≤ 10, and each review has 1 to 10 words.
- 1 ≤ `n_min` ≤ `n_max` ≤ 4, and `n` may be larger than the number of words.
- Words are separated by spaces and may contain capital letters, so always use `tokenize`. Every word is kept, including one-letter words.

**Important:** Your functions will be tested on reviews and N-gram sizes different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 3/3: Clothes Classifier: Catch the Overfitting Gap

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/0m8fokvqr7lz/

A clothing store in Mumbai sorts product photos into clothing classes with a small neural network. Each photo arrives as a flat row of pixels from 0 to 255. With few photos and many training epochs, the network starts to **memorise** the training photos instead of learning what the classes look like. The sign of this is a large **gap**: train accuracy far above test accuracy. This is **overfitting**.

**Given:** `X_train_raw`, `y_train`, `X_test_raw`, `y_test`, and the settings `BATCH_SIZE`, `LEARNING_RATE`, `EPOCHS` and `GAP_LIMIT`. `torch`, `nn`, `optim`, `Dataset` and `DataLoader` are already imported.

**Task:** In the workbench cell:

- Complete the function `scale_pixels(X)`: return the pixels scaled to 0-1 as decimals, without changing `X`.
- Complete the class `CustomDataset(features, labels)`: store the features as `float32` and the labels as `long`, and give back one `(features, label)` pair at a time.
- Complete the function `make_loaders(train_dataset, test_dataset, batch_size)`: return `(train_loader, test_loader)`. The train loader shuffles, and the test loader keeps its order.
- Complete the class `MyNN(num_features, num_classes)`: Linear layers `num_features → 128 → 64 → num_classes` with ReLU between them, returning raw scores.
- Complete the function `train_model(model, loader, learning_rate, epochs)`: start in training mode, use `nn.CrossEntropyLoss` and plain `optim.SGD`, make one update per batch, and return a list with the average loss of each epoch as plain numbers.
- Complete the function `accuracy(model, loader)`: return correct rows / all rows as a plain number, in evaluation mode with no graph.
- Complete the function `overfit_report(train_acc, test_acc, gap_limit)`: return `(gap, verdict)`, where `gap` is `train_acc - test_acc` and `verdict` is `"overfitting"` if the gap is greater than `gap_limit`, otherwise `"healthy"`.

**Syntax toolbox** (not in order; some are decoys):

- `X / 255.0`
- `X // 255`
- `features.to(torch.float32)`
- `labels.to(torch.long)`
- `labels.to(torch.float32)`
- `DataLoader(dataset, batch_size=batch_size, shuffle=True)`
- `DataLoader(dataset, batch_size=batch_size, shuffle=False)`
- `nn.Sequential(...)`, `nn.Linear(a, b)`, `nn.ReLU()`
- `nn.Softmax(dim=1)`
- `nn.CrossEntropyLoss()`
- `optim.SGD(model.parameters(), lr=learning_rate)`
- `model.train()`, `model.eval()`
- `with torch.no_grad():`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`
- `loss.item()`
- `len(loader)`
- `_, predicted = torch.max(outputs, 1)`
- `_, predicted = torch.max(outputs, 0)`
- `(predicted == batch_labels).sum().item()`
- `batch_labels.shape[0]`

**Example 1:**

```
Input:  X = `[0, 51, 255]`
Output: scale_pixels(X) = `[0.0, 0.2, 1.0]`
Explanation: each pixel is divided by 255.
```

**Example 2:**

```
Input:  batches of 4, 4 and 2 rows with 3, 4 and 1 correct predictions
Output: accuracy = 0.8
Explanation: 8 correct out of 10 rows. Averaging the three batch accuracies would give the wrong answer.
```

**Example 3:**

```
Input:  train_acc = 0.96, test_acc = 0.71, gap_limit = 0.2
Output: gap = 0.25, verdict = "overfitting"
Explanation: 0.25 is greater than 0.2, so the model does much better on photos it has already seen.
```

**Constraints:**

- 100 ≤ training rows ≤ 200, and 200 ≤ test rows ≤ 400.
- 3 ≤ `num_classes` ≤ 6, and the last batch may be smaller than `batch_size`.
- Call the model as `model(x)`.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the functions or classes.

---

## Topics covered

**Syllabus units:** 5.2 Long-Term Dependencies; 6.1 Text Representation; 3.1 Overfitting

- Which words an RNN forgets: gradients shrinking back through time, Q1
- N-gram features keep phrases like "not good", Q2
- Catching the train-test overfitting gap, Q3
