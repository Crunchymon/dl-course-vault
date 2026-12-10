# NLP Fundamentals, Text Representation, Tokenization, Bag of Words (BoW), TF-IDF, ... - Revision

- **Subject:** DL Lab 1 - E
- **Type:** Lecture revision quiz
- **Date:** 03 Nov 2026
- **Questions:** 6
- **Original link:** https://my.newtonschool.co/course/8igxwgsuxh8m/assessment/7qhoq0v2gzlw
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=8igxwgsuxh8m
- **Portal topic tags:** NLP Fundamentals

---

## Questions

### Question 1/6

Two sentences, "the dog bit the man" and "the man bit the dog", are encoded in two ways: (i) a bag-of-words count vector over the vocabulary {the, dog, bit, man} (ii) nn.Embedding(4, 16) followed by nn.LSTM(16, 32, batch_first=True), taking the final hidden state h_n Which statement is correct?

- **A.** Both encodings are identical, because the two sentences contain the same words.
- **B.** The bag-of-words vectors match, but the LSTM final states generally differ.
- **C.** The bag-of-words vectors differ, but the LSTM final hidden states are identical.
- **D.** Both encodings differ, because bag-of-words stores each word's position.

---

### Question 2/6

A word-level tokenizer builds its vocabulary from training text containing "play", "playing" and "played", with index 0 reserved for "". On new text, the following code is run and returns [2, 0]: vocab = {'': 0, 'play': 1, 'playing': 2, 'played': 3} ids = [vocab.get(w, 0) for w in "playing replayed".split()] What is the most accurate interpretation, and what is a standard remedy?

- **A.** "replayed" gets the id of "played", its nearest word; a larger embedding size fixes this.
- **B.** "replayed" raises a KeyError at lookup time; wrapping the call in try-except fixes this.
- **C.** "replayed" is added as a new id on the fly; a larger default in vocab.get fixes this.
- **D.** "replayed" becomes the unknown id and loses meaning; subword splitting fixes this.

---

### Question 3/6

The following code builds CBOW training pairs from one sentence of word ids, with a window of 2 words on each side: ids = [5, 8, 2, 9, 4, 7] w = 2 pairs = [(ids[i-w:i] + ids[i+1:i+w+1], ids[i]) for i in range(w, len(ids) - w)] How many (context, target) pairs are produced, and what is the first pair?

- **A.** 6 pairs; the first is ([8, 2, 9, 4], 5), as every word becomes a target.
- **B.** 4 pairs; the first is ([5, 8, 9, 4], 8), as the edges are padded out fully.
- **C.** 2 pairs; the first is ([5, 8, 9, 4], 2), as edge words lack full windows.
- **D.** 2 pairs; the first is ([8, 2, 4, 7], 9), as the last words come first.

---

### Question 4/6

A corpus has N = 1000 documents. The word "the" appears in all 1000 documents, and the word "photosynthesis" appears in only 5. In one document, "the" occurs 20 times and "photosynthesis" occurs 2 times. The following code computes TF-IDF using raw counts and IDF = log(N / df): import torch counts = torch.tensor([20., 2.]) # [the, photosynthesis] df = torch.tensor([1000., 5.]) N = 1000. tfidf = counts * torch.log(N / df) Which description of tfidf is correct?

- **A.** About [20.0, 2.0], because the IDF only rescales the whole count vector uniformly.
- **B.** About [0.0, 10.6], since the word in every document is zeroed and the rare word boosted.
- **C.** About [6.9, 1.6], because each word is scaled by the log of its own document frequency.
- **D.** About [20.0, 10.6], because only rare words are reweighted and common words stay as is.

---

### Question 5/6

A 10-word vocabulary uses 3-dimensional embeddings. A batch of token ids is looked up, a scalar loss is formed, and backpropagation is run: import torch import torch.nn as nn emb = nn.Embedding(10, 3) ids = torch.tensor([4, 7, 4]) emb(ids).sum().backward() Which rows of emb.weight.grad are nonzero, and how do they relate?

- **A.** All 10 rows, because the whole weight matrix takes part in the lookup.
- **B.** Rows 4 and 7, equal in size, because repeated indices are averaged out.
- **C.** Rows 4 and 7, with row 4 twice row 7, since every use adds its gradient.
- **D.** Only row 4 is nonzero, because the repeated index overwrites the other one.

---

### Question 6/6

A CBOW model predicts a centre word from four surrounding word ids: class CBOW(nn.Module): def __init__(self, vocab_size, dim): super().__init__() self.emb = nn.Embedding(vocab_size, dim) self.fc = nn.Linear(dim, vocab_size) def forward(self, context): # context: (batch, 4) return self.fc(self.emb(context).mean(dim=1)) For a trained model in eval mode, the context [1, 2, 3, 4] is replaced by [2, 1, 4, 3]. How does the output change?

- **A.** It does not change, because averaging the embeddings ignores the order of the words.
- **B.** It changes, because each position in the window is given its own separate embedding.
- **C.** It changes, because the mean over dim=1 weights the later words more than earlier ones.
- **D.** It does not change, because nn.Embedding sorts the ids before it looks them up.

---

## Topics covered

**Syllabus units:** 6.1 Text Representation; 6.2 Word Embeddings

- Bag of Words vs Embedding + LSTM on reordered sentences, Q1
- Word-level vocabulary returns the unknown index for unseen inflections, Q2
- TF-IDF computation ("the" in every document → 0), Q4
- Building CBOW (context, target) pairs with a window of 2, Q3
- nn.Embedding gradients flow only to looked-up rows, Q5
- CBOW model forward pass (average context embeddings → Linear), Q6
