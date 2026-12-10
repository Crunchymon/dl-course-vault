# RNN Unrolling, Long-Term Dependencies, Gated Architectures, LSTM, GRU, Bidirecti ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 26 Oct 2026
- **Questions:** 10
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/xcs05jy7b2oy
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** RNN Unrolling, Long-Term Dependencies, LSTM, GRU, Bidirectional RNNs

---

## Questions

### Question 1/10

An RNN is unrolled over a sequence of length T and trained with backpropagation through time. How is the gradient for its single shared recurrent weight matrix obtained?

- **A.** Only the last time step's gradient is used
- **B.** Contributions from all time steps are summed
- **C.** Each step updates its own separate weight copy
- **D.** Earlier gradients are discarded for stability

---

### Question 2/10

An RNN trained on sequences of length 20 is later applied to a sequence of length 500. In terms of the unrolled computation graph, what changes?

- **A.** New weights are created for each additional time step
- **B.** The shared weights must be retrained for the new length
- **C.** Extra layers are added, each with its own distinct weights
- **D.** More steps are chained together, reusing the same weights

---

### Question 3/10

A bidirectional RNN gives a representation at each time step. What information does this representation combine?

- **A.** Outputs from two stacked layers, both reading left to right
- **B.** Past context going forward, future context going backward
- **C.** Two identical forward passes averaged for extra stability
- **D.** Only the first and last time-step outputs of the sequence

---

### Question 4/10

Which statement correctly describes a structural difference between a GRU and an LSTM?

- **A.** It uses no gates and relies on a plain tanh-based update
- **B.** It keeps a separate cell state and uses three gates
- **C.** It reads sequences in both directions by design
- **D.** It merges cell and hidden states, using two gates

---

### Question 5/10

A vanilla RNN is trained for next-word prediction. It uses a clue from 3 words earlier correctly but fails when the clue was 40 words earlier, even though training loss keeps falling. What is the most accurate explanation?

- **A.** Weight sharing across time steps blocks access to earlier inputs
- **B.** Vanilla RNNs cannot store any information beyond ten steps
- **C.** The hidden state is reset to zero at every new time step
- **D.** Backward gradient signals to distant steps become very weak

---

### Question 6/10

Which task is a bidirectional RNN unsuitable for?

- **A.** Sentiment classification of a stored review
- **B.** Entity tagging in a complete sentence
- **C.** Live next-word prediction as a user types
- **D.** Labeling regions in a fully available DNA sequence

---

### Question 7/10

Which observation best indicates that a vanilla RNN is suffering from vanishing gradients on long sequences?

- **A.** Predictions depend mainly on the last few inputs only
- **B.** Loss suddenly becomes NaN within the first few updates
- **C.** Training loss swings wildly from one update to the next
- **D.** Weight values grow steadily without any upper bound

---

### Question 8/10

Why does the cell state of an LSTM help preserve information over long time spans better than the hidden state of a vanilla RNN?

- **A.** Its updates are additive and gated, not repeatedly squashed
- **B.** It is rebuilt from scratch through a tanh at every single step
- **C.** It keeps a complete stored copy of every earlier input vector
- **D.** It uses fixed weights that are never learned during training

---

### Question 9/10

In an LSTM, the forget gate outputs values close to 1 for a particular cell-state dimension. What does this mean for that dimension?

- **A.** The stored value is erased and reset to exactly zero
- **B.** That dimension is ignored when new input arrives
- **C.** The stored value is mostly carried forward as is
- **D.** The stored value is replaced by the current input

---

### Question 10/10

In a GRU, what does the reset gate mainly control?

- **A.** Whether the output is passed on to the next layer
- **B.** How much past state feeds the candidate state
- **C.** How many steps the network is unrolled over
- **D.** Whether weights are restored at each epoch start

---

## Topics covered

**Syllabus units:** 5.1 Sequence Modelling & Vanilla RNNs; 5.2 Long-Term Dependencies, LSTM, GRU & Bidirectional RNNs

- BPTT: the shared weight's gradient is summed over time steps, Q1
- Longer input = longer unrolled graph with the same weights, Q2
- Bidirectional RNN representations and when they can't be used, Q3, Q6
- GRU vs LSTM structure, Q4
- Vanilla RNNs lose long-range clues (vanishing gradients through time), Q5, Q7
- LSTM cell state preserves information over long spans, Q8
- Forget gate ≈ 1 keeps that cell-state dimension, Q9
- GRU reset gate controls how much past state is used, Q10
