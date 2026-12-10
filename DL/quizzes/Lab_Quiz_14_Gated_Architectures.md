# Gated Architectures, Long-Term Dependencies, LSTM, GRU, Bidirectional RNNs - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 29 Oct 2026
- **Questions:** 10
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/da76p84volew
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** Gated Architectures, Long-Term Dependencies, LSTM, GRU

---

## Questions

### Question 1/10

In PyTorch, which module implements a gated recurrent architecture that is generally simpler than an LSTM?

- **A.** torch.nn.Linear
- **B.** torch.nn.GRU
- **C.** torch.nn.Conv2d
- **D.** torch.nn.Embedding

---

### Question 2/10

A PyTorch LSTM is created with input_size=50, hidden_size=32, batch_first=True, and bidirectional=True. If the input shape is (8, 5, 50), what is the shape of output?

- **A.** (8, 5, 32)
- **B.** (5, 8, 64)
- **C.** (8, 5, 64)
- **D.** (8, 5, 50)

---

### Question 3/10

A dataset contains sequences of different lengths, padded so they can be grouped into batches for recurrent processing. Which PyTorch utility can represent the sequences using their actual lengths to avoid processing padded time steps unnecessarily?

- **A.** torch.nn.utils.rnn.pack_padded_sequence()
- **B.** torch.flatten()
- **C.** torch.nn.functional.softmax()
- **D.** torch.utils.data.random_split()

---

### Question 4/10

For a PyTorch LSTM, what does c_n represent in the return values output, (h_n, c_n) = lstm(x)?

- **A.** The sequence of outputs at every time step
- **B.** The final cell state
- **C.** The input tensor after padding
- **D.** The model's loss value

---

### Question 5/10

Which statement correctly describes a common architectural difference between a GRU and an LSTM?

- **A.** A GRU always processes sequences in both directions.
- **B.** An LSTM cannot learn information from earlier time steps.
- **C.** A GRU has a simpler gating structure and does not maintain a separate cell state.
- **D.** A GRU can only accept sequences with one time step.

---

### Question 6/10

Why do gradients flowing back through many RNN steps tend to vanish or explode?

- **A.** Each step uses a newly drawn random set of its weights
- **B.** Gradients are averaged over all steps, so they cancel out
- **C.** A similar factor multiplies at each step and compounds
- **D.** Longer sequences always contain more vocabulary words

---

### Question 7/10

A PyTorch GRU uses the default batch_first=False setting and receives an input tensor with shape (4, 7, 10). How should these dimensions be interpreted?

- **A.** Batch size = 4, sequence length = 7, input features = 10
- **B.** Sequence length = 4, batch size = 7, input features = 10
- **C.** Sequence length = 7, input features = 4, batch size = 10
- **D.** Batch size = 7, sequence length = 10, input features = 4

---

### Question 8/10

For a 50-word sequence, the gradient norm of the final hidden state with respect to the last word is about 1e-1, but about 1e-12 for the first word. What does this imply?

- **A.** The first word is the most important word to the model
- **B.** Gradients at the start of the sequence are exploding
- **C.** The last word is ignored because it is so short
- **D.** Early words barely affect learning and get forgotten

---

### Question 9/10

A model must answer using a key word at the very start of a 50-word question. Why is a vanilla RNN likely to struggle?

- **A.** The learning signal reaching that early word is tiny
- **B.** Vanilla RNNs cannot read more than fifty words
- **C.** The hidden state is reset to zero after each word
- **D.** The embedding layer drops words at the sequence start

---

### Question 10/10

Why are LSTMs often better than basic RNNs at learning dependencies across long sequences?

- **A.** They remove the need for training data.
- **B.** Their gates and cell state help control what information is retained, updated, or forgotten.
- **C.** They always use fewer parameters than every basic RNN.
- **D.** They process every sequence in a single time step.

---

## Topics covered

**Syllabus unit:** 5.2 Long-Term Dependencies — LSTM, GRU & Bidirectional RNNs

- nn.GRU as the simpler gated architecture, Q1
- Bidirectional LSTM output shape (8, 5, 64), Q2
- pack_padded_sequence for variable-length sequences, Q3
- c_n is the final cell state, Q4
- GRU vs LSTM differences, Q5
- Why gradients vanish or explode across many RNN steps, Q6
- Gradient norm 1e-12 for the first word: long-range dependency lost, Q8
- Vanilla RNN struggling with a keyword at the start of a long question, Q9
- Why LSTMs handle long sequences better, Q10
- GRU input shape with batch_first=False (seq, batch, feature), Q7
