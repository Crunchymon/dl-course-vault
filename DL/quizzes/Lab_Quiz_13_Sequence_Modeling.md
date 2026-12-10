# Sequence Modeling, Recurrent Neural Networks, Sequential Data Intuition, RNN Unr ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 27 Oct 2026
- **Questions:** 7
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/nhgddegdit59
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Sequential Data Intuition, RNN Unrolling

---

## Questions

### Question 1/7

A 6-word input is processed with a for-loop that calls one nn.RNNCell per word. How many iterations run, and how many distinct weight sets are used?

- **A.** Six iterations, all using one shared set of weights
- **B.** Six iterations, each using its own separate weights
- **C.** One iteration, because the cell reads the whole sentence
- **D.** Six iterations, with weights reinitialized at each one

---

### Question 2/7

In an Embedding → nn.RNN → Linear model that predicts one answer word after reading a whole question, which tensor should feed the Linear layer?

- **A.** The output at the first word, which sees the topic
- **B.** The raw embeddings of all the question words
- **C.** h_n, the hidden state after the last word
- **D.** Only the recurrent weight matrix of the layer

---

### Question 3/7

For a single-layer unidirectional nn.RNN, why is h_n.squeeze(0) applied before the Linear layer?

- **A.** h_n has a time dimension equal to the sequence length
- **B.** h_n has a leading layer dimension of size one
- **C.** squeeze converts the hidden state into integers
- **D.** Linear layers only accept tensors with no batch dimension

---

### Question 4/7

A word-level vocabulary reserves one index for an unknown token. At prediction time, a question contains a word never seen in training. What happens?

- **A.** The embedding lookup raises a KeyError and stops
- **B.** It maps to the unknown index, and the model runs
- **C.** The word is dropped, so the sequence gets shorter
- **D.** A fresh embedding row is created for it on the fly

---

### Question 5/7

A trained model returns "I don't know" when its highest softmax probability is below a threshold. Why is this typically triggered by questions outside the training data?

- **A.** Softmax outputs exactly zero for any word it has not seen
- **B.** Unfamiliar input spreads probability over many words
- **C.** The RNN refuses to process any sequence it has not seen
- **D.** The threshold lowers itself for every new question asked

---

### Question 6/7

Two sentences contain exactly the same words in different orders and are fed to an untrained nn.RNN. Why do their final hidden states differ?

- **A.** Each scrambled word receives a different embedding vector
- **B.** The RNN sorts the words alphabetically before reading them
- **C.** Random weights are redrawn every time the RNN is called
- **D.** State is built word by word, so order shapes the result

---

### Question 7/7

Questions of different lengths are trained with batch_size=1 instead of padding. What is the trade-off?

- **A.** No padding needed, but updates get noisier
- **B.** Gradients cannot be computed from a single example
- **C.** The RNN can then read only one word of each question
- **D.** Shuffling of the training data becomes impossible

---

## Topics covered

**Syllabus units:** 5.1 Sequence Modelling & Vanilla RNNs; 6.1 Text Representation

- RNNCell loop: one iteration per word, one shared weight set, Q1
- Which tensor feeds the Linear layer (final hidden state), Q2
- h_n.squeeze(0) before the Linear layer, Q3
- Confidence threshold ("I don't know") for out-of-distribution questions, Q5
- Same words in a different order give different hidden states, Q6
- batch_size = 1 instead of padding: the trade-off, Q7
- Unknown-token index for unseen words, Q4
