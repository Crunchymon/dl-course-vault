# GloVe, Embedding Applications, Sequence Modeling, Sequence-to-Sequence Models, E ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 02 Nov 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/c6wlrdrh6ygo
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** GloVe, Embedding Applications, Encoder-Decoder Architecture, Context Vector Bottleneck

---

## Questions

### Question 1/6

A search engine returns documents about "automobile" for the query "car", even though the word "car" is not in those documents. Which technique most directly makes this possible?

- **A.** Word embeddings, which place related words together
- **B.** Bag of Words, which matches exact word occurrences only
- **C.** Tokenization, which splits text into smaller units
- **D.** TF-IDF, which rewards words unique to a document

---

### Question 2/6

Why is an encoder-decoder architecture well suited to tasks like machine translation, where the input and output lengths differ?

- **A.** Inputs and outputs are both padded to one fixed length
- **B.** The decoder produces exactly one output token per input token
- **C.** Input is encoded first, then output of any length is decoded
- **D.** The encoder directly copies the input tokens to the output

---

### Question 3/6

A basic encoder-decoder squeezes the whole input sentence into one fixed-size vector. What problem does this cause as input sentences get longer?

- **A.** Fixed space must hold more, so detail is lost
- **B.** The decoder cannot generate outputs longer than the input
- **C.** The encoder stops updating its weights during training
- **D.** The vocabulary size grows along with sentence length

---

### Question 4/6

How does the way GloVe learns word vectors differ from CBOW?

- **A.** It trains on only one local window at a time
- **B.** It uses co-occurrence counts from the whole corpus
- **C.** It ignores co-occurrence and uses only word spelling
- **D.** It requires labeled sentiment data for every word

---

### Question 5/6

At inference time, no target sentence is available. After the first step, what does a trained decoder typically receive as input at each step?

- **A.** The true target token from the training dataset
- **B.** A random token drawn from the full vocabulary
- **C.** The encoder's first hidden state at every step
- **D.** The token it predicted at the previous step

---

### Question 6/6

A translation model works well on short sentences but its quality drops sharply on long ones, even after increasing the hidden size. Which change most directly addresses the cause?

- **A.** Training for more epochs with the same design
- **B.** Letting the decoder look at every encoder state
- **C.** Reducing the vocabulary to the most frequent words
- **D.** Adding dropout to the output layer only

---

## Topics covered

**Syllabus units:** 6.2 Word Embeddings; 6.3 Sequence-to-Sequence Models; 7.1 Attention Mechanisms

- Embeddings capture similarity (car ≈ automobile in search), Q1
- GloVe (global co-occurrence) vs CBOW (local prediction), Q4
- Encoder-decoder for different input and output lengths, Q2
- Fixed-size context vector bottleneck on long sentences, Q3
- Decoder input at inference: its own previous prediction, Q5
- Attention as the fix for long-sentence quality loss, Q6
