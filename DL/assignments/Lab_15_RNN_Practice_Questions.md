# RNN Practice Questions

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Help-Desk Bot: Unroll an RNN by Hand

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/yxx6xmzryitn/

A Bengaluru help-desk bot reads each customer question **one word at a time**. After every word it updates a memory vector (the **hidden state**) from the current word and its old memory. The same cell, with the same weights, runs once per word. Writing this loop out step by step is called **unrolling** the RNN.

```
h_0 = zeros(HIDDEN)
h_t = tanh(W_xh @ x_t + W_hh @ h_(t-1) + b)        for t = 1 .. number of words
```

PyTorch's `nn.RNN` runs this same loop for you. It returns `output` (the memory after every word) and `h_n` (the memory after the last word).

**Task:** Fill every `...` in the notebook steps:

- Complete the function `text_to_indices(text, vocab)`: one number per token of `tokenize(text)`. Unknown words get `vocab['<UNK>']`.
- Complete the function `rnn_step(x_t, h_prev)`: return `torch.tanh(W_xh @ x_t + W_hh @ h_prev + b)`.
- Complete the function `unroll(sentence)`: look up the word vectors with `embedding(torch.tensor(...))`, start from `torch.zeros(HIDDEN)`, call `rnn_step` once per word, and return `torch.stack` of the memory after every word.
- `rnn`: `nn.RNN(input_size=EMB_DIM, hidden_size=HIDDEN, batch_first=True)`. Inside `torch.no_grad()`, copy `W_xh` into `rnn.weight_ih_l0`, `W_hh` into `rnn.weight_hh_l0` and `b` into `rnn.bias_ih_l0` with `.copy_()`, and fill `rnn.bias_hh_l0` with zeros using `.zero_()`. Then set `output, h_n = rnn(...)` on the word vectors of `SENTENCE` with a batch dimension added by `.unsqueeze(0)`.
- `memory_gap`: the largest absolute difference between the final memories of `SENTENCE` and `SCRAMBLED`, as a `float` read with `.item()`.

**Example 1:**

```
Input:  text = "Who wrote the capital of Kerala?"
        vocab = {'<UNK>': 0, 'what': 1, 'is': 2, 'the': 3, 'capital': 4, 'of': 5, 'france': 6, 'who': 7, 'wrote': 8, ...}
Output: [7, 8, 3, 4, 5, 0]
Explanation: "kerala" is not in vocab, so it becomes 0.
```

**Example 2:**

```
Input:  sentence = "What is the capital of France?", EMB_DIM = 4, HIDDEN = 3
Output: states.shape = (6, 3), output.shape = (1, 6, 3), h_n.shape = (1, 1, 3)
Explanation: 6 words means the cell runs 6 times, with one 3-number memory after each word.
            h_n[0, 0] equals states[-1], and output[0] equals states.
```

**Example 3:**

```
Input:  SENTENCE  = "What is the capital of France?"
        SCRAMBLED = "France of capital the is what?"
Output: memory_gap > 0
Explanation: the same words in a different order give a different final memory, because each memory depends on the one before it.
```

**Constraints:**

- 2 ≤ `EMB_DIM`, `HIDDEN` ≤ 8; sentences have 3 to 12 words.
- `x_t` has shape `[EMB_DIM]` and `h_prev` has shape `[HIDDEN]` (no batch dimension).

**Important:** Your functions will be tested on sizes, sentences and weights different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

---

### Question 2/2: Quiz Bot: Train an RNN

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/72vjw0j9365u/

A Chennai coaching centre wants a tiny quiz bot. It reads a question one word at a time with an RNN and answers with **one word**. When it is not sure, it should say **"I don't know"** instead of guessing.

```
question -> word numbers -> Embedding -> RNN -> h_n (memory after the last word) -> Linear -> one score per vocab word
answer   = vocab word with the highest probability, if that probability >= threshold, else "I don't know"
```

The vocabulary gives `'<UNK>'` the number 0 and every new word the next number, in the order the words first appear. The model only predicts the **first word** of each answer, so training is ordinary classification with `nn.CrossEntropyLoss`. Questions have different lengths, so the `DataLoader` uses `batch_size=1` and needs no padding.

**Given:** `QA_PAIRS` (list of `(question, answer)` strings), `tokenize(text)`, `text_to_indices(text, vocab)`, and the settings `EMB_DIM`, `HIDDEN_SIZE`, `EPOCHS`, `LR`, `THRESHOLD`.

**Task:** Complete the workbench cell:

- Complete the function `unroll_steps(question)`: how many times the RNN cell runs while reading the question, as an `int`.
- Complete the function `build_vocab(pairs)`: start from `{'<UNK>': 0}` and number every new token of each question and its answer, in order.
- Complete the class `QADataset`: `__len__` and `__getitem__`, which returns the question as a tensor of word numbers and the first answer word's number as a 0-d tensor.
- Complete the class `SimpleRNN(vocab_size, embedding_dim, hidden_size)`: an embedding, an RNN that reads `[batch, words, features]`, and a linear layer. `forward` returns raw scores of shape `[batch, vocab_size]` computed from the final memory.
- Complete the function `train_model(model, dataloader, epochs, learning_rate)`: Adam with `lr=learning_rate`, one weight update per question, and return the list of total loss per epoch (Python floats).
- Complete the function `predict(model, question, vocab, threshold)`: return the most likely answer word, or `"I don't know"` when its probability is below `threshold`.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Embedding(vocab_size, embedding_dim)`
- `nn.RNN(input_size=..., hidden_size=..., batch_first=True)`
- `nn.RNN(input_size=..., hidden_size=...)`
- `nn.Linear(hidden_size, vocab_size)`
- `output, h_n = self.rnn(embedded)`
- `h_n.squeeze(0)`
- `output[:, 0, :]`
- `output.mean(dim=1)`
- `vocab.get(token, vocab['<UNK>'])`
- `torch.tensor(list_of_ints)`
- `nn.CrossEntropyLoss()`
- `torch.optim.Adam(model.parameters(), lr=learning_rate)`
- `torch.optim.SGD(model.parameters(), lr=learning_rate)`
- `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, `loss.item()`
- `model.eval()`, `with torch.no_grad():`
- `.unsqueeze(0)`
- `torch.softmax(scores, dim=1)`
- `torch.softmax(scores, dim=0)`
- `value, index = torch.max(probs, dim=1)`
- `{number: word for word, number in vocab.items()}`

**Example 1:**

```
Input:  pairs = [("Who painted the Mona Lisa?", "Leonardo-da-Vinci"), ("Who discovered gravity?", "Newton")]
Output: build_vocab(pairs) = {'<UNK>': 0, 'who': 1, 'painted': 2, 'the': 3, 'mona': 4, 'lisa': 5,
                              'leonardo-da-vinci': 6, 'discovered': 7, 'gravity': 8, 'newton': 9}
        QADataset(pairs, vocab)[1] = (tensor([1, 7, 8]), tensor(9))
        unroll_steps("Who discovered gravity?") = 3
Explanation: 'who' is already in the vocab, so it keeps the number 1.
```

**Example 2:**

```
Input:  vocab of 10 words, EMB_DIM = 32, HIDDEN_SIZE = 48, question tensor of shape [1, 3]
Output: model(question).shape = [1, 10]
Explanation: h_n has shape [1, 1, 48]; dropping its first dimension gives [1, 48], and the linear layer gives 10 scores.
```

**Example 3:**

```
Input:  best word "newton" with probability 0.82
Output: predict(..., threshold=0.5) = "newton",  predict(..., threshold=0.9) = "I don't know"
```

**Constraints:**

- 20 ≤ number of quiz pairs ≤ 40; 16 ≤ `EMB_DIM`, `HIDDEN_SIZE` ≤ 64.
- `0.0 ≤ threshold ≤ 1.0`; the batch size of the training `DataLoader` is 1.

**Important:** Your functions will be tested on sizes, quiz pairs, learning rates and thresholds different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the functions or classes.

---

## Topics covered

**Syllabus unit:** 5.1 Sequence Modelling & Vanilla RNNs

- Unrolling an RNN by hand, word by word, Q1
- Training an RNN quiz bot with an unknown token and an "I don't know" threshold, Q2
