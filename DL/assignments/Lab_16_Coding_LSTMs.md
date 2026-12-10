# Coding LSTMs

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 3
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/3: Exam Notice Bot: Inside One LSTM Cell

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/2vtroua6x2y1/

A Pune college's notice bot reads every exam announcement **one word at a time**. A plain RNN keeps one memory vector and tends to lose older words. An **LSTM** keeps two memories: a **cell state** `c` for long-term memory and a **hidden state** `h` that it passes on. At every word, four gates decide what to forget, what to write and what to show.

```
i_t = sigmoid(W_ii @ x_t + W_hi @ h_(t-1) + b_i)      input gate      : how much new information to write
f_t = sigmoid(W_if @ x_t + W_hf @ h_(t-1) + b_f)      forget gate     : how much old memory to keep
g_t = tanh   (W_ig @ x_t + W_hg @ h_(t-1) + b_g)      cell candidate  : the new information
o_t = sigmoid(W_io @ x_t + W_ho @ h_(t-1) + b_o)      output gate     : how much memory to show
c_t = f_t * c_(t-1) + i_t * g_t
h_t = o_t * tanh(c_t)                                  h_0 = c_0 = zeros(HIDDEN)
```

`nn.LSTM` stores the four gates stacked in one tensor in the order **input, forget, cell candidate, output**: `weight_ih_l0` is `[4*HIDDEN, EMB_DIM]`, `weight_hh_l0` is `[4*HIDDEN, HIDDEN]`, and there are two biases, `bias_ih_l0` and `bias_hh_l0`, which are added together.

**Task:** Fill every `...` in the notebook steps:

- `W_ii, W_if, W_ig, W_io` and `W_hi, W_hf, W_hg, W_ho`: the four gate blocks of `lstm.weight_ih_l0` and `lstm.weight_hh_l0`, using `.chunk(4)`.
- `b_i, b_f, b_g, b_o`: the four gate blocks of `lstm.bias_ih_l0 + lstm.bias_hh_l0`.
- Complete the function `cell_update(f_t, i_t, g_t, c_prev)`: return `f_t * c_prev + i_t * g_t`.
- Complete the function `lstm_step(x_t, h_prev, c_prev)`: compute the four gates with `torch.sigmoid` / `torch.tanh`, then return `(h_t, c_t)`.
- Complete the function `unroll(sentence)`: look up the word vectors with `embedding(torch.tensor(...))`, start `h` and `c` at `torch.zeros(HIDDEN)`, call `lstm_step` once per word, and return `(torch.stack(hidden states), final c)`.
- `output, (h_n, c_n)`: run `lstm` on the word vectors of `SENTENCE` with a batch dimension added by `.unsqueeze(0)`.

**Example 1:**

```
Input:  HIDDEN = 3, EMB_DIM = 4
Output: lstm.weight_ih_l0.shape = (12, 4)  ->  W_ii, W_if, W_ig, W_io each (3, 4)
        lstm.weight_hh_l0.shape = (12, 3)  ->  W_hi, W_hf, W_hg, W_ho each (3, 3)
Explanation: rows 0-2 belong to the input gate, rows 3-5 to the forget gate, rows 6-8 to the candidate, rows 9-11 to the output gate.
```

**Example 2:**

```
Input:  f_t = [1, 1], i_t = [0, 0], g_t = [0.9, -0.4], c_prev = [0.5, -2.0]
Output: cell_update(f_t, i_t, g_t, c_prev) = [0.5, -2.0]
Explanation: the forget gate keeps all of the old memory and the input gate writes nothing, so the memory is unchanged.
```

**Example 3:**

```
Input:  SENTENCE = "the exam for batch b starts at 10 am in hall 3", EMB_DIM = 4, HIDDEN = 3
Output: states.shape = (12, 3), c_last.shape = (3,)
        output.shape = (1, 12, 3), h_n.shape = (1, 1, 3), c_n.shape = (1, 1, 3)
Explanation: 12 words means 12 steps. output[0] equals states, h_n[0, 0] equals states[-1] and c_n[0, 0] equals c_last.
```

**Constraints:**

- 2 ≤ `EMB_DIM`, `HIDDEN` ≤ 8; sentences have 3 to 15 words.
- `x_t` has shape `[EMB_DIM]`; `h_prev` and `c_prev` have shape `[HIDDEN]` (no batch dimension).

**Important:** Your functions will be tested on sizes, sentences and weights different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 2/3: Bootcamp FAQ Autocomplete: Build the Training Data

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/duez81k0p7t1/

A Bengaluru coding bootcamp wants its FAQ page to suggest the **next word** while a student types. A next-word model learns from pairs of **(words so far → next word)**, so every FAQ line must first be cut into such pairs and packed into one tensor.

```
line             : what is the course fee          ->  word numbers [1, 2, 3, 4, 5]
prefixes (len≥2) : [1, 2]  [1, 2, 3]  [1, 2, 3, 4]  [1, 2, 3, 4, 5]
left-padded      : [0, 0, 0, 1, 2]  [0, 0, 1, 2, 3]  [0, 1, 2, 3, 4]  [1, 2, 3, 4, 5]
X = all columns but the last,  y = last column
```

A sentence of `n` words gives `n - 1` training pairs. Padding goes on the **left**, so the word just before the target is always in the last column of `X`. The number 0 (`<unk>`) is used as padding.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `make_prefixes(sentence)`: every prefix of the list with at least 2 numbers, shortest first.
- `training_sequence`: the prefixes of every sentence in `input_numerical_sentences`, in order, in one flat list; `max_len`: the length of the longest one.
- Complete the function `left_pad(sequence, max_len)`: zeros on the left so the result has exactly `max_len` numbers.
- `padded_training_sequence`: every training sequence left-padded to `max_len`, as a `torch.tensor(..., dtype=torch.long)`.
- `X` and `y`: `X` is every column but the last, `y` is the last column.
- `index_to_word` (number → word) and the function `pair_words(k)`: return `(context_words, target_word)` for row `k`, dropping the padding zeros.

**Example 1:**

```
Input:  sentence = [5, 9, 2, 7]
Output: make_prefixes(sentence) = [[5, 9], [5, 9, 2], [5, 9, 2, 7]]
        left_pad([5, 9, 2, 7], 7) = [0, 0, 0, 5, 9, 2, 7]
```

**Example 2:**

```
Input:  input_numerical_sentences = [[1, 2, 3], [4], [5, 6]]
Output: training_sequence = [[1, 2], [1, 2, 3], [5, 6]],  max_len = 3
        X = [[0, 1], [1, 2], [0, 5]],  y = [2, 3, 6]
Explanation: the one-word sentence [4] gives no pairs.
```

**Example 3:**

```
Input:  row k with X[k] = [0, 0, 1, 2, 3, 4] and y[k] = 5, where 1..5 mean "what is the course fee"
Output: pair_words(k) = (['what', 'is', 'the', 'course'], 'fee')
```

**Constraints:**

- The corpus has 5 to 12 lines, each with 1 to 15 words; every corpus word is in `vocab`.
- `len(sequence) ≤ max_len` for `left_pad`.

**Important:** Your functions will be tested on a different FAQ corpus and different check values than the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 3/3: FAQ Autocomplete: Train an LSTM Next-Word Predictor

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/44nqydfg8mbn/

A Bengaluru coding bootcamp wants its FAQ page to **autocomplete** a student's question, one word at a time. An LSTM reads the words typed so far and scores every word of the vocabulary as the possible next word.

```
FAQ line "what is the course fee"  ->  (what -> is), (what is -> the), (what is the -> course), (what is the course -> fee)
prefix -> word ids, zeros on the LEFT -> Embedding -> LSTM -> h_n (hidden state after the last word) -> Linear -> one score per word
```

A line of `n` words gives `n - 1` training pairs. All inputs are left-padded with 0 to the same length so that the newest word is always in the last position. An LSTM returns `output, (h_n, c_n)`: the hidden state after every word, the final hidden state and the final cell state. To autocomplete, the model predicts one word, adds it to the text, and predicts again.

**Given:** `CORPUS`, `tokenize(text)`, `vocab` (`'<unk>'` is 0, also used for padding), `text_to_indices(tokens, vocab)`, `input_numerical_sentences`, `CustomDataset(X, y)`, and the settings `EMBED_DIM`, `HIDDEN_DIM`, `EPOCHS`, `BATCH_SIZE`, `LR`, `PROMPT`, `NUM_TOKENS`.

**Task:** Complete the workbench cell:

- Complete the function `count_training_pairs(lines)`: how many (words so far → next word) pairs the lines give, as an `int`.
- Complete the function `make_xy(input_numerical_sentences)`: build every prefix with at least 2 ids, left-pad to the longest length `max_len`, and return `X` (all columns but the last), `y` (the last column) and `max_len`, with `X` and `y` as LongTensors.
- Complete the class `LSTMModel(vocab_size, embed_dim, hidden_dim)`: an embedding, an LSTM that reads `[batch, words, features]`, and a linear layer. `forward` returns raw scores of shape `[batch, vocab_size]` from the final hidden state.
- Complete the function `train_model(model, dataloader, epochs, learning_rate)`: Adam with `lr=learning_rate`, one weight update per batch, and return the list of total loss per epoch (Python floats).
- Complete the function `predict_next(model, vocab, text, max_len)`: left-pad the text's word ids to `max_len - 1` (keep only the last `max_len - 1` ids if it is longer), run the model once, and return the highest-scoring word.
- Complete the function `generate(model, vocab, text, max_len, num_tokens)`: add `num_tokens` words, each separated by a space and predicted from the text so far.
- Complete the function `calculate_accuracy(model, dataloader)`: the percentage of rows whose highest-scoring word is the target, in evaluation mode and without building a graph.

**Syntax toolbox** (not in order; some are decoys):

- `sentence[:i+1]`
- `[0] * (max_len - len(sequence)) + sequence`
- `sequence + [0] * (max_len - len(sequence))`
- `torch.tensor(rows, dtype=torch.long)`
- `padded[:, :-1]`, `padded[:, -1]`
- `nn.Embedding(vocab_size, embed_dim)`
- `nn.LSTM(embed_dim, hidden_dim, batch_first=True)`
- `nn.Linear(hidden_dim, vocab_size)`
- `output, (h_n, c_n) = self.lstm(embedded)`
- `h_n.squeeze(0)`
- `c_n.squeeze(0)`
- `output[:, 0, :]`
- `nn.CrossEntropyLoss()`
- `torch.optim.Adam(model.parameters(), lr=learning_rate)`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, `loss.item()`
- `model.eval()`, `with torch.no_grad():`
- `.unsqueeze(0)`
- `value, index = torch.max(output, dim=1)`
- `list(vocab.keys())[index.item()]`
- `(predicted == batch_y).sum().item()`, `batch_y.size(0)`

**Example 1:**

```
Input:  input_numerical_sentences = [[3, 1, 4], [1], [5, 9]]
Output: make_xy(...) = (X = [[0, 3], [3, 1], [0, 5]], y = [1, 4, 9], max_len = 3)
        count_training_pairs(["what is the fee", "hinglish"]) = 3
Explanation: [1] is a one-word sentence and gives no pairs; zeros go on the left.
```

**Example 2:**

```
Input:  vocab of 80 words, EMBED_DIM = 32, HIDDEN_DIM = 64, batch of shape [16, 10]
Output: model(batch).shape = [16, 80]
Explanation: h_n has shape [1, 16, 64]; dropping its first dimension gives [16, 64], and the linear layer gives 80 scores per row.
```

**Example 3:**

```
Input:  text = "the course fee", max_len = 11, num_tokens = 2
Output: predict_next(...) = "is",  generate(...) = "the course fee is rs"
Explanation: "the course fee" becomes 10 word ids (7 zeros, then 3 ids). After "is" is added, "rs" is predicted from "the course fee is".
```

**Constraints:**

- The corpus has 10 to 20 lines of 1 to 15 words; 16 ≤ `EMBED_DIM`, `HIDDEN_DIM` ≤ 64; 8 ≤ `BATCH_SIZE` ≤ 32.
- Prompts may contain words that are not in `vocab` and may be longer than `max_len - 1` words.

**Important:** Your functions will be tested on a different FAQ corpus, sizes and settings than the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the functions or classes.

---

## Topics covered

**Syllabus unit:** 5.2 LSTM

- One LSTM cell step by hand (gates, cell state, hidden state), Q1
- Building (words so far → next word) training pairs with padding, Q2
- Training an LSTM next-word predictor, Q3
