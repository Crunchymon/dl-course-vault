# Unit 7: Attention and transformers: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [7.1 Bahdanau & Luong attention](#71-bahdanau--luong-attention): 8 MCQ, 0 coding
- [7.2 Self-attention & positional encoding](#72-self-attention--positional-encoding): 0 MCQ, 0 coding
- [7.3 Multi-head attention, transformer layers, BERT](#73-multi-head-attention-transformer-layers-bert): 0 MCQ, 2 coding

---

## 7.1 Bahdanau & Luong attention

### 7.1 · Objective questions

#### 7.1-Q1

*Source: [Quiz 19 Q6](../../DL/quizzes/Quiz_19_GloVe.md)*

A translation model works well on short sentences but its quality drops sharply on long ones, even after increasing the hidden size. Which change most directly addresses the cause?

- **A.** Training for more epochs with the same design
- **B.** Letting the decoder look at every encoder state
- **C.** Reducing the vocabulary to the most frequent words
- **D.** Adding dropout to the output layer only

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Attention lets the decoder look at every encoder state.

</details>

#### 7.1-Q2

*Source: [Quiz 20 Q1](../../DL/quizzes/Quiz_20_Bahdanau_Attention_Additive.md)*

What makes Bahdanau attention "additive"?

- **A.** A small learned network scores the two states together
- **B.** The scores for all encoder states are simply added up
- **C.** Encoder states are added to the decoder's input embedding
- **D.** The context vector is added to the output scores directly

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** A small feed-forward network scores the pair: v·tanh(W_q q + W_k k).

</details>

#### 7.1-Q3

*Source: [Quiz 20 Q2](../../DL/quizzes/Quiz_20_Bahdanau_Attention_Additive.md)*

Why is Luong (multiplicative) attention often cheaper to compute than additive attention?

- **A.** It removes the need for an encoder in the model
- **B.** It computes the attention weights just once per sentence
- **C.** It needs few extra parameters and uses matrix products
- **D.** It uses a larger context vector than additive attention

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** A dot product (or one matrix) needs few parameters and is a single matrix multiply.

</details>

#### 7.1-Q4

*Source: [Lab Quiz 16 Q5](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

**The following additive (Bahdanau-style) attention module trains without errors. However, the attention weights are exactly **1.0 for every source position**, and the context vector remains the same regardless of the query.**

```
class AdditiveAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.W_q = nn.Linear(hidden, hidden)
        self.W_k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, query, keys):
        # query: (B, 1, H), keys: (B, T, H)
        scores = self.v(
            torch.tanh(self.W_q(query) + self.W_k(keys))
        )  # (B, T, 1)

        weights = torch.softmax(scores, dim=-1)

        return weights, (weights * keys).sum(dim=1)
```

**What is the bug in the implementation? **

- **A.** softmax runs over the last dimension, which has size 1, not over the T positions.
- **B.** tanh squashes every score to 0, so all softmax weights collapse to the same value.
- **C.** The layer v has bias=False, so the scores cannot differ between source positions.
- **D.** W_q(query) is broadcast over T, which gives every position an identical score.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** scores is (B, T, 1); softmax over the last dimension (size 1) always returns 1.0. It should be dim=1.

</details>

#### 7.1-Q5

*Source: [Lab Quiz 16 Q6](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

Which statement correctly contrasts Bahdanau (additive) and Luong (multiplicative) attention in a decoder at time step t?

- **A.** Bahdanau scores with the state after step t; Luong uses the state before step t.
- **B.** Bahdanau scores with a dot product of states; Luong uses a small feed-forward net.
- **C.** Both score with the previous decoder state, but only Bahdanau applies a softmax to scores.
- **D.** Bahdanau uses the previous state and feeds context to the RNN; Luong uses the new state.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Bahdanau scores with the previous decoder state and feeds the context into the RNN; Luong scores with the new state.

</details>

#### 7.1-Q6

*Source: [Lab Quiz 16 Q7](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

In a Luong attention layer, query has shape (B, 1, H) and holds the current decoder state, while enc_out has shape (B, T, H) and holds the encoder outputs. Which expression computes the dot-product score for every one of the T source positions at once?

- **A.** torch.bmm(query, enc_out), which directly returns scores of shape (B, 1, T).
- **B.** torch.bmm(query, enc_out.transpose(1, 2)), returning scores of shape (B, 1, T).
- **C.** torch.bmm(query.transpose(1, 2), enc_out), which returns a tensor of shape (B, H, H).
- **D.** (query * enc_out).sum(), which returns one scalar summed over the whole batch.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** (B, 1, H) bmm (B, H, T) gives (B, 1, T).

</details>

#### 7.1-Q7

*Source: [Lab Quiz 16 Q8](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

A translation model has a bidirectional GRU encoder with 128 hidden units per direction, so enc_out has a last dimension of 256, and a unidirectional GRU decoder with 128 hidden units, so query has a last dimension of 128. The dot score torch.bmm(query, enc_out.transpose(1, 2)) fails with a shape error. Which fix matches Luong's general (multiplicative) scoring?

- **A.** Apply a softmax over the feature axis of enc_out, then take the dot product with query.
- **B.** Transpose enc_out a second time, so that its feature axis becomes the sequence axis.
- **C.** Pass enc_out through nn.Linear(256, 128, bias=False), then dot it with query.
- **D.** Reduce enc_out to 128 features by using enc_out.mean(dim=1) before the scoring step.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Luong "general" inserts a learned matrix W: project 256 → 128, then take the dot product.

</details>

#### 7.1-Q8

*Source: [Lab Quiz 16 Q9](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

Source sentences of different lengths are padded to T = 5. For one sentence only the first three positions are real tokens, and mask = torch.tensor(`[1, 1, 1, 0, 0]`). Attention scores s of shape (1, 5) have been computed. Which line produces attention weights that ignore the padded positions and still sum to 1?

- **A.** torch.softmax(s.masked_fill(mask == 0, float('-inf')), dim=-1), masking before softmax
- **B.** torch.softmax(s.masked_fill(mask == 0, 0.0), dim=-1), setting padded scores to zero first
- **C.** torch.softmax(s, dim=-1) * mask, which zeroes the padded weights after the softmax
- **D.** torch.softmax(s, dim=-1) alone, since padding embeddings are zero vectors anyway

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Fill padded scores with −inf before the softmax so their weights are exactly 0 and the rest sum to 1.

</details>


---

## 7.2 Self-attention & positional encoding

No portal questions for this sub-topic. See the practice sets in [`../practice/`](../practice/).

---

## 7.3 Multi-head attention, transformer layers, BERT

### 7.3 · Coding questions

#### 7.3-C1: Build a Mini BERT Encoder

*Source: [Lab 19 Q1](../../DL/assignments/Lab_19_Transformer_Encoder.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Encoder/Decoder

**Original link:** https://my.newtonschool.co/playground/newton-box/6vpapc2ijvzq/

A support team in Chennai wants one vector per customer ticket and one vector per word, so later models can sort tickets and tag words. Build a small **BERT** encoder. BERT adds three embeddings for every token (which word, which position, which sentence), normalises them, and passes them through Transformer encoder layers. The output `last_hidden_state` holds a **contextual** vector for each token: the same word gets a different vector in a different sentence. `pooler_output` is one vector per sentence, taken from the `[CLS]` position.

```
embeddings        = LayerNorm(word[input_ids] + position[0..T-1] + segment[token_type_ids])
last_hidden_state = Encoder(embeddings, ignoring [PAD])          shape [batch, T, hidden]
pooler_output     = tanh(Linear(last_hidden_state[:, 0]))         shape [batch, hidden]
```

**Given:** a batch made by `make_batch()`: `input_ids` (sentence pairs `[CLS] A [SEP] B [SEP]` followed by `[PAD]`), `attention_mask` (1 for real tokens, 0 for pads) and `token_type_ids` (0 for the first sentence, 1 for the second). `torch` and `nn` are already imported.

**Task** (workbench cell):

- Complete the function `embedding_param_count(vocab_size, max_pos, hidden)`: the number of parameters in `BertEmbeddings`.
- Complete the class `BertEmbeddings(vocab_size, max_pos, hidden)` with layers named `word_embeddings`, `position_embeddings`, `token_type_embeddings` (2 segments) and `LayerNorm`. Its `forward(input_ids, token_type_ids)` returns the normalised sum, shape `[batch, T, hidden]`.
- Complete the class `MiniBert(vocab_size, max_pos, hidden, n_heads, n_layers)`: `encoder` has `n_layers` encoder layers with feed-forward size `4 * hidden`, `gelu`, `dropout=0.0` and `batch_first=True`; `pooler` is `Linear(hidden, hidden)`. Its `forward(input_ids, attention_mask, token_type_ids)` returns `{"last_hidden_state": ..., "pooler_output": ...}`, and no token may attend to padding.

**Syntax toolbox** (not in order; some are decoys):

- `nn.Embedding(vocab_size, hidden)`, `nn.Embedding(max_pos, hidden)`, `nn.Embedding(2, hidden)`
- `nn.LayerNorm(hidden)`, `nn.BatchNorm1d(hidden)`
- `torch.arange(input_ids.shape[1])`, `torch.randperm(input_ids.shape[1])`
- `nn.TransformerEncoderLayer(hidden, n_heads, dim_feedforward=4 * hidden, dropout=0.0, activation="gelu", batch_first=True)`
- `nn.TransformerEncoder(layer, num_layers=n_layers)`
- `self.encoder(x, src_key_padding_mask=(attention_mask == 0))`
- `self.encoder(x, src_key_padding_mask=(attention_mask == 1))`
- `last_hidden_state[:, 0]`, `last_hidden_state.mean(dim=1)`
- `torch.tanh(...)`, `torch.sigmoid(...)`
- `nn.Linear(hidden, hidden)`

**Example 1:**

```
Input:  embedding_param_count(1000, 64, 8)
Output: 8544
Explanation: (1000 + 64 + 2) x 8 = 8528 for the three tables, plus 8 + 8 for the LayerNorm weight and bias.
```

**Example 2:**

```
Input:  input_ids of shape [2, 10], hidden = 16
Output: last_hidden_state shape [2, 10, 16], pooler_output shape [2, 16]
Explanation: one contextual vector per token, and one vector per sentence from its [CLS] token.
```

**Example 3:**

```
Input:  [CLS] river bank [SEP]   and   [CLS] loan bank [SEP]
Output: the embedding of "bank" is the same in both; its last_hidden_state vectors differ
Explanation: the encoder mixes in the other words, so the output depends on context.
```

**Constraints:**

- 16 ≤ `hidden` ≤ 64, `hidden` is divisible by `n_heads`, and 1 ≤ `n_layers` ≤ 4.
- 2 ≤ batch ≤ 6, 6 ≤ T ≤ `max_pos` ≤ 32, and `vocab_size` ≤ 30522.
- Rows may end in any number of `[PAD]` tokens; the first row has none.

**Important:** Your functions will be tested on sizes different from the ones shown in the notebook.

Only the workbench cell is editable. Do not rename the function, the classes or their layers.

#### 7.3-C2: Support Bot: What BERT Actually Receives

*Source: [Lab 19 Q2](../../DL/assignments/Lab_19_Transformer_Encoder.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** BERT

**Original link:** https://my.newtonschool.co/playground/newton-box/9rlhzi9i9olq/

A food-delivery support team in Bengaluru sends customer messages to a BERT model. BERT never sees words: a **tokenizer** first turns each message into ids, wraps it with the special tokens `[CLS]` (start) and `[SEP]` (end), and makes every message in a batch the same length by adding `[PAD]`. The `attention_mask` is 1 for real tokens and 0 for pads, and a message longer than the model allows is cut down while still ending in `[SEP]`.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `encode(sentence, vocab)`: lowercase and split the sentence, map each word to its id (unknown words become the `[UNK]` id, using `vocab.get`), and wrap the list with the `[CLS]` and `[SEP]` ids.
- Complete the function `convert_ids_to_tokens(ids, id_to_token)`: return the token for each id.
- Complete the function `pad_batch(batch_ids, length, pad_id)`: return a dict with `"input_ids"` and `"attention_mask"`, both `torch.long` tensors of shape `[batch, length]`.
- `padded`: the encoded `SENTENCES` padded to the length of the longest one.
- Complete the function `truncate(ids, max_length)`: keep the first `max_length - 1` ids and then `[SEP]` when the list is too long; otherwise return it unchanged.
- Complete the function `tokenizer(sentences, vocab, max_length)`: encode, truncate and pad every row to exactly `max_length`. Return a dict with `"input_ids"`, `"token_type_ids"` (all zeros, made with `torch.zeros_like`) and `"attention_mask"`.

**Example 1:**

```
Input:  sentence = "Kavya wants refund", vocab = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "kavya": 7, "refund": 9}
Output: [101, 7, 100, 9, 102]
Explanation: "wants" is not in vocab, so it becomes the [UNK] id 100.
```

**Example 2:**

```
Input:  batch_ids = [[101, 7, 102], [101, 7, 100, 9, 102]], length = 5, pad_id = 0
Output: input_ids      = tensor([[101, 7, 102, 0, 0], [101, 7, 100, 9, 102]])
        attention_mask = tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
Explanation: the short row gets two pads, and the mask marks them with 0.
```

**Example 3:**

```
Input:  ids = [101, 7, 100, 9, 102], max_length = 4
Output: [101, 7, 100, 102]
Explanation: keep the first 3 ids, then [SEP], so the result still ends the sentence.
```

**Constraints:**

- 1 ≤ number of sentences ≤ 6, and each sentence has 1 to 8 words separated by single spaces, possibly with capital letters.
- 3 ≤ `max_length` ≤ 12.
- `vocab` always contains `[PAD]`, `[UNK]`, `[CLS]` and `[SEP]`, but their ids may differ from the ones in the notebook.

**Important:** Your functions will be tested on vocabularies, sentences and lengths different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.
