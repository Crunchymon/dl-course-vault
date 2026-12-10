# GloVe, Embedding Applications, Sequence Modeling, Sequence-to-Sequence Models, E ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 24 Nov 2026
- **Questions:** 10
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/bu0w9aprrk2z
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Sequence Modeling

---

## Questions

### Question 1/10

A unidirectional GRU encoder with hidden size 256 reads a 40-word sentence (batch size 1), producing output and h_n = encoder(x). Decoder A uses only h_n, whereas Decoder B uses attention over output. How many encoder-output values are available to each decoder at a decoding step?

- **A.** A: 256 and B: 256, since attention only re-weights the final hidden state.
- **B.** A: 10,240 and B: 256, since attention compresses all encoder outputs into a 10,240-dimensional context vector.
- **C.** A: 256 and B: 10,240, since attention can access all 40 encoder positions, each containing 256 values.
- **D.** A: 40 and B: 256, since each source position contributes only one value.

---

### Question 2/10

A GRU encoder is run on two batches of sentences: encoder = nn.GRU(32, 64, batch_first=True) _, h_n_a = encoder(torch.randn(3, 5, 32)) # 3 sentences, 5 words each _, h_n_b = encoder(torch.randn(3, 50, 32)) # 3 sentences, 50 words each In a basic encoder-decoder model, h_n is passed to the decoder as its starting state. What are the shapes of h_n_a and h_n_b, and what does this imply?

- **A.** (1, 3, 5) and (1, 3, 50); the context grows in step with the source length.
- **B.** (1, 3, 64) and (1, 3, 3200); the context size scales with the word count.
- **C.** Both (1, 3, 64); the context has a fixed size however long the source is.
- **D.** (5, 3, 64) and (50, 3, 64); the decoder gets one context vector per word.

---

### Question 3/10

An encoder processes a whole source batch of shape (B, T) in one call, but at inference time the decoder is run inside a Python for loop that feeds in one token at a time. Why can the decoder not be run on the entire target sentence in a single call at inference time?

- **A.** The decoder's embedding layer accepts only a single token per call.
- **B.** Recurrent decoders are limited to one layer unless a loop is used.
- **C.** The target length is unknown, so no tensor of that size can be created.
- **D.** Each step's input is the previous step's output, unknown beforehand.

---

### Question 4/10

A GRU encoder-decoder translation model with a 256-unit hidden state passes only the encoder's final hidden state h_n to the decoder. Its token accuracy on validation sentences, grouped by source length, is: 1-10 words: 92% 11-20 words: 85% 21-40 words: 61% 41+ words: 38% Which diagnosis is best supported by these results?

- **A.** The embedding layer is too small, since accuracy would then drop equally at every length.
- **B.** A fixed-size context must hold more content as sentences grow, so detail is lost.
- **C.** The output softmax is too large, which hurts long sentences more than short ones.
- **D.** The learning rate is too high, because that affects only the longest sentences.

---

### Question 5/10

#### The following additive (Bahdanau-style) attention module trains without errors. However, the attention weights are exactly **1.0 for every source position**, and the context vector remains the same regardless of the query.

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

---

### Question 6/10

Which statement correctly contrasts Bahdanau (additive) and Luong (multiplicative) attention in a decoder at time step t?

- **A.** Bahdanau scores with the state after step t; Luong uses the state before step t.
- **B.** Bahdanau scores with a dot product of states; Luong uses a small feed-forward net.
- **C.** Both score with the previous decoder state, but only Bahdanau applies a softmax to scores.
- **D.** Bahdanau uses the previous state and feeds context to the RNN; Luong uses the new state.

---

### Question 7/10

In a Luong attention layer, query has shape (B, 1, H) and holds the current decoder state, while enc_out has shape (B, T, H) and holds the encoder outputs. Which expression computes the dot-product score for every one of the T source positions at once?

- **A.** torch.bmm(query, enc_out), which directly returns scores of shape (B, 1, T).
- **B.** torch.bmm(query, enc_out.transpose(1, 2)), returning scores of shape (B, 1, T).
- **C.** torch.bmm(query.transpose(1, 2), enc_out), which returns a tensor of shape (B, H, H).
- **D.** (query * enc_out).sum(), which returns one scalar summed over the whole batch.

---

### Question 8/10

A translation model has a bidirectional GRU encoder with 128 hidden units per direction, so enc_out has a last dimension of 256, and a unidirectional GRU decoder with 128 hidden units, so query has a last dimension of 128. The dot score torch.bmm(query, enc_out.transpose(1, 2)) fails with a shape error. Which fix matches Luong's general (multiplicative) scoring?

- **A.** Apply a softmax over the feature axis of enc_out, then take the dot product with query.
- **B.** Transpose enc_out a second time, so that its feature axis becomes the sequence axis.
- **C.** Pass enc_out through nn.Linear(256, 128, bias=False), then dot it with query.
- **D.** Reduce enc_out to 128 features by using enc_out.mean(dim=1) before the scoring step.

---

### Question 9/10

Source sentences of different lengths are padded to T = 5. For one sentence only the first three positions are real tokens, and mask = torch.tensor(`[1, 1, 1, 0, 0]`). Attention scores s of shape (1, 5) have been computed. Which line produces attention weights that ignore the padded positions and still sum to 1?

- **A.** torch.softmax(s.masked_fill(mask == 0, float('-inf')), dim=-1), masking before softmax
- **B.** torch.softmax(s.masked_fill(mask == 0, 0.0), dim=-1), setting padded scores to zero first
- **C.** torch.softmax(s, dim=-1) * mask, which zeroes the padded weights after the softmax
- **D.** torch.softmax(s, dim=-1) alone, since padding embeddings are zero vectors anyway

---

### Question 10/10

A sequence-to-sequence model is trained with teacher forcing, where the decoder is fed the correct previous token at every step. It reaches a very low training loss, but at inference time, when the decoder is fed its own previous prediction, the outputs are poor and get worse for longer sentences. Which explanation is most likely?

- **A.** In training the decoder sees only correct previous tokens, so it cannot recover from errors.
- **B.** Teacher forcing makes the decoder ignore the encoder state, so it merely memorises the targets.
- **C.** The decoder hidden state is reset at every step in training but is carried over at inference.
- **D.** Teacher forcing inflates the gradient size, so the loss looks smaller than its true value.

---

## Topics covered

**Syllabus units:** 6.3 Sequence-to-Sequence Models; 7.1 Attention Mechanisms

- Values available to the decoder with and without attention (h_n vs all outputs), Q1
- Encoder h_n has the same shape whatever the sentence length (bottleneck), Q2
- Decoder runs token by token at inference, Q3
- Accuracy falling with source length: the context-vector bottleneck, Q4
- Teacher forcing and exposure bias, Q10
- Bug: softmax over the wrong dimension gives attention weights of 1.0, Q5
- Bahdanau (additive) vs Luong (multiplicative) at step t, Q6
- Luong dot-product scores with batched matrix multiply, Q7
- Dimension mismatch between a bidirectional encoder and the decoder query, Q8
- Masking padded positions before softmax, Q9
