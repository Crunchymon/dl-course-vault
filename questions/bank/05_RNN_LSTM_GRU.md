# Unit 5: Sequence modelling: RNN, LSTM, GRU: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [5.1 Sequence modelling & vanilla RNNs](#51-sequence-modelling--vanilla-rnns): 10 MCQ, 2 coding
- [5.2 Long-term deps, LSTM, GRU, BiRNN](#52-long-term-deps-lstm-gru-birnn): 18 MCQ, 4 coding

---

## 5.1 Sequence modelling & vanilla RNNs

### 5.1 · Objective questions

#### 5.1-Q1

*Source: [Quiz 16 Q1](../../DL/quizzes/Quiz_16_Data_Augmentation.md)*

For which task is it most appropriate for an RNN to produce an output at every time step rather than only at the final step?

- **A.** Classifying a whole review as positive or negative overall
- **B.** Tagging each word in a sentence with its part of speech
- **C.** Assigning one category to a full year of sales data
- **D.** Identifying the language of an entire paragraph of text

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** POS tagging needs one label per word (many-to-many).

</details>

#### 5.1-Q2

*Source: [Quiz 16 Q3](../../DL/quizzes/Quiz_16_Data_Augmentation.md)*

A team must classify customer reviews as positive or negative. They compare a model that averages word embeddings into one vector (ignoring order) against an RNN. On which pair of reviews would the RNN's advantage be most clearly visible?

- **A.** "Great phone, fast delivery" vs. "Fast delivery, great phone"
- **B.** "Not good, quite bad" vs. "Very bad, quite poor"
- **C.** "Good but not cheap" vs. "Cheap but not good"
- **D.** "Love this" vs. "Absolutely love this"

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Same words, different order and opposite meaning: only an order-aware model can separate them.

</details>

#### 5.1-Q3

*Source: [Quiz 17 Q1](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

An RNN is unrolled over a sequence of length T and trained with backpropagation through time. How is the gradient for its single shared recurrent weight matrix obtained?

- **A.** Only the last time step's gradient is used
- **B.** Contributions from all time steps are summed
- **C.** Each step updates its own separate weight copy
- **D.** Earlier gradients are discarded for stability

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** In BPTT the shared weight's gradient is the sum of the contributions from every time step.

</details>

#### 5.1-Q4

*Source: [Quiz 17 Q2](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

An RNN trained on sequences of length 20 is later applied to a sequence of length 500. In terms of the unrolled computation graph, what changes?

- **A.** New weights are created for each additional time step
- **B.** The shared weights must be retrained for the new length
- **C.** Extra layers are added, each with its own distinct weights
- **D.** More steps are chained together, reusing the same weights

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** A longer sequence only means more unrolled steps with the same weights.

</details>

#### 5.1-Q5

*Source: [Lab Quiz 13 Q1](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

A 6-word input is processed with a for-loop that calls one nn.RNNCell per word. How many iterations run, and how many distinct weight sets are used?

- **A.** Six iterations, all using one shared set of weights
- **B.** Six iterations, each using its own separate weights
- **C.** One iteration, because the cell reads the whole sentence
- **D.** Six iterations, with weights reinitialized at each one

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Six iterations, one shared set of weights.

</details>

#### 5.1-Q6

*Source: [Lab Quiz 13 Q2](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

In an Embedding → nn.RNN → Linear model that predicts one answer word after reading a whole question, which tensor should feed the Linear layer?

- **A.** The output at the first word, which sees the topic
- **B.** The raw embeddings of all the question words
- **C.** h_n, the hidden state after the last word
- **D.** Only the recurrent weight matrix of the layer

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** h_n is the summary after the last word.

</details>

#### 5.1-Q7

*Source: [Lab Quiz 13 Q3](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

For a single-layer unidirectional nn.RNN, why is h_n.squeeze(0) applied before the Linear layer?

- **A.** h_n has a time dimension equal to the sequence length
- **B.** h_n has a leading layer dimension of size one
- **C.** squeeze converts the hidden state into integers
- **D.** Linear layers only accept tensors with no batch dimension

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** h_n has shape (num_layers × directions, batch, hidden) = (1, B, H); squeeze(0) drops the leading 1.

</details>

#### 5.1-Q8

*Source: [Lab Quiz 13 Q5](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

A trained model returns "I don't know" when its highest softmax probability is below a threshold. Why is this typically triggered by questions outside the training data?

- **A.** Softmax outputs exactly zero for any word it has not seen
- **B.** Unfamiliar input spreads probability over many words
- **C.** The RNN refuses to process any sequence it has not seen
- **D.** The threshold lowers itself for every new question asked

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** On unfamiliar input the probability is spread out, so the maximum is low.

</details>

#### 5.1-Q9

*Source: [Lab Quiz 13 Q6](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

Two sentences contain exactly the same words in different orders and are fed to an untrained nn.RNN. Why do their final hidden states differ?

- **A.** Each scrambled word receives a different embedding vector
- **B.** The RNN sorts the words alphabetically before reading them
- **C.** Random weights are redrawn every time the RNN is called
- **D.** State is built word by word, so order shapes the result

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** The state is built step by step, so order changes it.

</details>

#### 5.1-Q10

*Source: [Lab Quiz 13 Q7](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

Questions of different lengths are trained with batch_size=1 instead of padding. What is the trade-off?

- **A.** No padding needed, but updates get noisier
- **B.** Gradients cannot be computed from a single example
- **C.** The RNN can then read only one word of each question
- **D.** Shuffling of the training data becomes impossible

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** No padding is needed, but one-example gradients are noisy (and training is slower).

</details>

### 5.1 · Coding questions

#### 5.1-C1: Help-Desk Bot: Unroll an RNN by Hand

*Source: [Lab 15 Q1](../../DL/assignments/Lab_15_RNN_Practice_Questions.md)*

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

#### 5.1-C2: Quiz Bot: Train an RNN

*Source: [Lab 15 Q2](../../DL/assignments/Lab_15_RNN_Practice_Questions.md)*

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

## 5.2 Long-term deps, LSTM, GRU, BiRNN

### 5.2 · Objective questions

#### 5.2-Q1

*Source: [Quiz 17 Q3](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

A bidirectional RNN gives a representation at each time step. What information does this representation combine?

- **A.** Outputs from two stacked layers, both reading left to right
- **B.** Past context going forward, future context going backward
- **C.** Two identical forward passes averaged for extra stability
- **D.** Only the first and last time-step outputs of the sequence

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Forward pass = past context, backward pass = future context, concatenated.

</details>

#### 5.2-Q2

*Source: [Quiz 17 Q4](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

Which statement correctly describes a structural difference between a GRU and an LSTM?

- **A.** It uses no gates and relies on a plain tanh-based update
- **B.** It keeps a separate cell state and uses three gates
- **C.** It reads sequences in both directions by design
- **D.** It merges cell and hidden states, using two gates

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** A GRU has one state (no separate cell state) and two gates: update and reset.

</details>

#### 5.2-Q3

*Source: [Quiz 17 Q5](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

A vanilla RNN is trained for next-word prediction. It uses a clue from 3 words earlier correctly but fails when the clue was 40 words earlier, even though training loss keeps falling. What is the most accurate explanation?

- **A.** Weight sharing across time steps blocks access to earlier inputs
- **B.** Vanilla RNNs cannot store any information beyond ten steps
- **C.** The hidden state is reset to zero at every new time step
- **D.** Backward gradient signals to distant steps become very weak

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** The gradient reaching a step 40 words back is close to zero (vanishing gradient).

</details>

#### 5.2-Q4

*Source: [Quiz 17 Q6](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

Which task is a bidirectional RNN unsuitable for?

- **A.** Sentiment classification of a stored review
- **B.** Entity tagging in a complete sentence
- **C.** Live next-word prediction as a user types
- **D.** Labeling regions in a fully available DNA sequence

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Live next-word prediction has no future context to read.

</details>

#### 5.2-Q5

*Source: [Quiz 17 Q7](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

Which observation best indicates that a vanilla RNN is suffering from vanishing gradients on long sequences?

- **A.** Predictions depend mainly on the last few inputs only
- **B.** Loss suddenly becomes NaN within the first few updates
- **C.** Training loss swings wildly from one update to the next
- **D.** Weight values grow steadily without any upper bound

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The model only uses the most recent inputs; NaN or wild swings are signs of exploding gradients.

</details>

#### 5.2-Q6

*Source: [Quiz 17 Q8](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

Why does the cell state of an LSTM help preserve information over long time spans better than the hidden state of a vanilla RNN?

- **A.** Its updates are additive and gated, not repeatedly squashed
- **B.** It is rebuilt from scratch through a tanh at every single step
- **C.** It keeps a complete stored copy of every earlier input vector
- **D.** It uses fixed weights that are never learned during training

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** c_t = f·c_(t−1) + i·g is additive and gated, not squashed through tanh at every step.

</details>

#### 5.2-Q7

*Source: [Quiz 17 Q9](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

In an LSTM, the forget gate outputs values close to 1 for a particular cell-state dimension. What does this mean for that dimension?

- **A.** The stored value is erased and reset to exactly zero
- **B.** That dimension is ignored when new input arrives
- **C.** The stored value is mostly carried forward as is
- **D.** The stored value is replaced by the current input

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** f ≈ 1 keeps the stored value.

</details>

#### 5.2-Q8

*Source: [Quiz 17 Q10](../../DL/quizzes/Quiz_17_RNN_Unrolling.md)*

In a GRU, what does the reset gate mainly control?

- **A.** Whether the output is passed on to the next layer
- **B.** How much past state feeds the candidate state
- **C.** How many steps the network is unrolled over
- **D.** Whether weights are restored at each epoch start

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The reset gate decides how much of the previous state enters the candidate state.

</details>

#### 5.2-Q9

*Source: [Lab Quiz 14 Q1](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

In PyTorch, which module implements a gated recurrent architecture that is generally simpler than an LSTM?

- **A.** torch.nn.Linear
- **B.** torch.nn.GRU
- **C.** torch.nn.Conv2d
- **D.** torch.nn.Embedding

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** nn.GRU.

</details>

#### 5.2-Q10

*Source: [Lab Quiz 14 Q2](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

A PyTorch LSTM is created with input_size=50, hidden_size=32, batch_first=True, and bidirectional=True. If the input shape is (8, 5, 50), what is the shape of output?

- **A.** (8, 5, 32)
- **B.** (5, 8, 64)
- **C.** (8, 5, 64)
- **D.** (8, 5, 50)

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** (batch, T, 2 × hidden) = (8, 5, 64).

</details>

#### 5.2-Q11

*Source: [Lab Quiz 14 Q3](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

A dataset contains sequences of different lengths, padded so they can be grouped into batches for recurrent processing. Which PyTorch utility can represent the sequences using their actual lengths to avoid processing padded time steps unnecessarily?

- **A.** torch.nn.utils.rnn.pack_padded_sequence()
- **B.** torch.flatten()
- **C.** torch.nn.functional.softmax()
- **D.** torch.utils.data.random_split()

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** pack_padded_sequence.

</details>

#### 5.2-Q12

*Source: [Lab Quiz 14 Q4](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

For a PyTorch LSTM, what does c_n represent in the return values output, (h_n, c_n) = lstm(x)?

- **A.** The sequence of outputs at every time step
- **B.** The final cell state
- **C.** The input tensor after padding
- **D.** The model's loss value

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** c_n is the final cell state.

</details>

#### 5.2-Q13

*Source: [Lab Quiz 14 Q5](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

Which statement correctly describes a common architectural difference between a GRU and an LSTM?

- **A.** A GRU always processes sequences in both directions.
- **B.** An LSTM cannot learn information from earlier time steps.
- **C.** A GRU has a simpler gating structure and does not maintain a separate cell state.
- **D.** A GRU can only accept sequences with one time step.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** A GRU has simpler gating and no separate cell state.

</details>

#### 5.2-Q14

*Source: [Lab Quiz 14 Q6](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

Why do gradients flowing back through many RNN steps tend to vanish or explode?

- **A.** Each step uses a newly drawn random set of its weights
- **B.** Gradients are averaged over all steps, so they cancel out
- **C.** A similar factor multiplies at each step and compounds
- **D.** Longer sequences always contain more vocabulary words

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Roughly the same factor is multiplied at every step and compounds.

</details>

#### 5.2-Q15

*Source: [Lab Quiz 14 Q7](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

A PyTorch GRU uses the default batch_first=False setting and receives an input tensor with shape (4, 7, 10). How should these dimensions be interpreted?

- **A.** Batch size = 4, sequence length = 7, input features = 10
- **B.** Sequence length = 4, batch size = 7, input features = 10
- **C.** Sequence length = 7, input features = 4, batch size = 10
- **D.** Batch size = 7, sequence length = 10, input features = 4

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** With batch_first=False the input is (seq_len, batch, features) = (4, 7, 10).

</details>

#### 5.2-Q16

*Source: [Lab Quiz 14 Q8](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

For a 50-word sequence, the gradient norm of the final hidden state with respect to the last word is about 1e-1, but about 1e-12 for the first word. What does this imply?

- **A.** The first word is the most important word to the model
- **B.** Gradients at the start of the sequence are exploding
- **C.** The last word is ignored because it is so short
- **D.** Early words barely affect learning and get forgotten

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** A 1e-12 gradient means early words get almost no learning signal.

</details>

#### 5.2-Q17

*Source: [Lab Quiz 14 Q9](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

A model must answer using a key word at the very start of a 50-word question. Why is a vanilla RNN likely to struggle?

- **A.** The learning signal reaching that early word is tiny
- **B.** Vanilla RNNs cannot read more than fifty words
- **C.** The hidden state is reset to zero after each word
- **D.** The embedding layer drops words at the sequence start

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The learning signal that reaches the first word is tiny.

</details>

#### 5.2-Q18

*Source: [Lab Quiz 14 Q10](../../DL/quizzes/Lab_Quiz_14_Gated_Architectures.md)*

Why are LSTMs often better than basic RNNs at learning dependencies across long sequences?

- **A.** They remove the need for training data.
- **B.** Their gates and cell state help control what information is retained, updated, or forgotten.
- **C.** They always use fewer parameters than every basic RNN.
- **D.** They process every sequence in a single time step.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Gates and the cell state control what is kept, written and forgotten.

</details>

### 5.2 · Coding questions

#### 5.2-C1: Exam Notice Bot: Inside One LSTM Cell

*Source: [Lab 16 Q1](../../DL/assignments/Lab_16_Coding_LSTMs.md)*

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

#### 5.2-C2: Bootcamp FAQ Autocomplete: Build the Training Data

*Source: [Lab 16 Q2](../../DL/assignments/Lab_16_Coding_LSTMs.md)*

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

#### 5.2-C3: FAQ Autocomplete: Train an LSTM Next-Word Predictor

*Source: [Lab 16 Q3](../../DL/assignments/Lab_16_Coding_LSTMs.md)*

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

#### 5.2-C4: Long Complaint Bot: Which Words Does an RNN Forget?

*Source: [Lab 18 Q1](../../DL/assignments/Lab_18_RNN_LSTM_Text_Representations.md)*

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
