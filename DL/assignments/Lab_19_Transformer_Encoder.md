# Transformer: Encoder

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 2
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/2: Build a Mini BERT Encoder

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

---

### Question 2/2: Support Bot: What BERT Actually Receives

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

---

## Topics covered

**Syllabus unit:** 7.3 Transformer Layers — BERT Encoder

- Mini BERT: word + position + segment embeddings, LayerNorm, TransformerEncoder with a padding mask, pooler, Q1
- What BERT receives: tokenizer ids, [CLS]/[SEP]/[PAD], attention_mask, token_type_ids, Q2
