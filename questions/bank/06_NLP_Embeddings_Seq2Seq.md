# Unit 6: Text representation, embeddings and encoder-decoder: question bank

Every portal question for this unit, pulled from the quizzes, contests and assignments and grouped by sub-topic. Exam questions come first in each group. Questions are verbatim; a question the portal reused is shown once with all its sources.

Back to the [priority list](../00_Priority_List.md) · [index](../README.md)

**Sub-topics**

- [6.1 Text representation (tokens, BoW, TF-IDF)](#61-text-representation-tokens-bow-tf-idf): 7 MCQ, 4 coding
- [6.2 Word embeddings (CBOW, GloVe)](#62-word-embeddings-cbow-glove): 6 MCQ, 1 coding
- [6.3 Seq2seq encoder-decoder](#63-seq2seq-encoder-decoder): 8 MCQ, 0 coding

---

## 6.1 Text representation (tokens, BoW, TF-IDF)

### 6.1 · Objective questions

#### 6.1-Q1

*Source: [Quiz 18 Q1](../../DL/quizzes/Quiz_18_NLP_Fundamentals.md)*

A word-level tokenizer built on a fixed vocabulary meets a word it never saw in training, such as a new brand name. Why does subword tokenization handle this better?

- **A.** It removes the need to keep any vocabulary at all
- **B.** It breaks the word into pieces already known
- **C.** It replaces the word with the most frequent word
- **D.** It lowercases the word before looking it up

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Subword tokenisation splits an unseen word into known pieces.

</details>

#### 6.1-Q2

*Source: [Quiz 18 Q2](../../DL/quizzes/Quiz_18_NLP_Fundamentals.md)*

Why do the sentences "dog bites man" and "man bites dog" receive identical Bag of Words representations?

- **A.** BoW removes verbs from a sentence before counting
- **B.** BoW treats each whole sentence as one single token
- **C.** BoW counts words but discards their order
- **D.** BoW assigns zero weight to any repeated word

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Bag of words counts words and throws away order.

</details>

#### 6.1-Q3

*Source: [Quiz 18 Q3](../../DL/quizzes/Quiz_18_NLP_Fundamentals.md)*

In a collection of news articles, the word "the" appears in almost every document. How does TF-IDF weight it compared with a word that appears in only a few documents?

- **A.** It gets the highest weight because it occurs so frequently
- **B.** It is weighted equally with the rarer words
- **C.** It is removed automatically from the vocabulary
- **D.** It gets a low weight, as nearly all documents contain it

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** IDF = log(N/df) is near 0 for a word in almost every document.

</details>

#### 6.1-Q4

*Source: [Lab Quiz 13 Q4](../../DL/quizzes/Lab_Quiz_13_Sequence_Modeling.md)*

A word-level vocabulary reserves one index for an unknown token. At prediction time, a question contains a word never seen in training. What happens?

- **A.** The embedding lookup raises a KeyError and stops
- **B.** It maps to the unknown index, and the model runs
- **C.** The word is dropped, so the sequence gets shorter
- **D.** A fresh embedding row is created for it on the fly

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The word maps to the unknown index and the model runs normally.

</details>

#### 6.1-Q5

*Source: [Lab Quiz 15 Q1](../../DL/quizzes/Lab_Quiz_15_NLP_Fundamentals.md)*

Two sentences, "the dog bit the man" and "the man bit the dog", are encoded in two ways: (i) a bag-of-words count vector over the vocabulary {the, dog, bit, man} (ii) nn.Embedding(4, 16) followed by nn.LSTM(16, 32, batch_first=True), taking the final hidden state h_n Which statement is correct?

- **A.** Both encodings are identical, because the two sentences contain the same words.
- **B.** The bag-of-words vectors match, but the LSTM final states generally differ.
- **C.** The bag-of-words vectors differ, but the LSTM final hidden states are identical.
- **D.** Both encodings differ, because bag-of-words stores each word's position.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** The count vectors are the same; an LSTM reads in order, so its final states differ.

</details>

#### 6.1-Q6

*Source: [Lab Quiz 15 Q2](../../DL/quizzes/Lab_Quiz_15_NLP_Fundamentals.md)*

A word-level tokenizer builds its vocabulary from training text containing "play", "playing" and "played", with index 0 reserved for "". On new text, the following code is run and returns [2, 0]: vocab = {'': 0, 'play': 1, 'playing': 2, 'played': 3} ids = [vocab.get(w, 0) for w in "playing replayed".split()] What is the most accurate interpretation, and what is a standard remedy?

- **A.** "replayed" gets the id of "played", its nearest word; a larger embedding size fixes this.
- **B.** "replayed" raises a KeyError at lookup time; wrapping the call in try-except fixes this.
- **C.** "replayed" is added as a new id on the fly; a larger default in vocab.get fixes this.
- **D.** "replayed" becomes the unknown id and loses meaning; subword splitting fixes this.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** "replayed" becomes the unknown id and its meaning is lost; subword tokenisation fixes this.

</details>

#### 6.1-Q7

*Source: [Lab Quiz 15 Q4](../../DL/quizzes/Lab_Quiz_15_NLP_Fundamentals.md)*

A corpus has N = 1000 documents. The word "the" appears in all 1000 documents, and the word "photosynthesis" appears in only 5. In one document, "the" occurs 20 times and "photosynthesis" occurs 2 times. The following code computes TF-IDF using raw counts and IDF = log(N / df): import torch counts = torch.tensor([20., 2.]) # [the, photosynthesis] df = torch.tensor([1000., 5.]) N = 1000. tfidf = counts * torch.log(N / df) Which description of tfidf is correct?

- **A.** About [20.0, 2.0], because the IDF only rescales the whole count vector uniformly.
- **B.** About [0.0, 10.6], since the word in every document is zeroed and the rare word boosted.
- **C.** About [6.9, 1.6], because each word is scaled by the log of its own document frequency.
- **D.** About [20.0, 10.6], because only rare words are reweighted and common words stay as is.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** the: 20 × ln(1000/1000) = 0; photosynthesis: 2 × ln(200) ≈ 10.6.

</details>

### 6.1 · Coding questions

#### 6.1-C1: Canteen Orders: One-Hot Encoding

*Source: [Lab 17 Q1](../../DL/assignments/Lab_17_Text_representation_practice_questions.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** One Hot Encoding

**Original link:** https://my.newtonschool.co/playground/newton-box/iuyr52maffrx/

A college canteen in Pune wants to turn its order slips into numbers. With **one-hot encoding**, every unique word gets its own position in a vector of size `V`, the vocabulary size. A word becomes a vector with a single 1. An order becomes a vector with a 1 for every word **present** in it, however many times that word appears.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `build_vocab(texts)`: return a dictionary of word to position, using `tokenize`, with the unique words numbered in sorted order.
- Complete the function `one_hot_word(word, vocab)`: return a vector made with `torch.zeros(len(vocab))`, with a 1 at the position of the word. An unknown word stays all zeros.
- Complete the function `one_hot_sentence(text, vocab)`: return a vector with a 1 for every known word in the text, using `tokenize`. Repeated words still give 1, and unknown words are ignored.
- `one_hot_matrix`: all of `ORDERS` encoded with `torch.stack`, one row per order.
- `new_vector`: `NEW_ORDER` encoded with the same vocabulary.
- Complete the function `word_overlap(word_1, word_2, vocab)`: return the dot product (`@`) of the two one-hot word vectors.

**Example 1:**

```
Input:  texts = ["dal rice", "rice roti"]
Output: build_vocab(texts) = {'dal': 0, 'rice': 1, 'roti': 2}
Explanation: there are 3 unique words, numbered in alphabetical order.
```

**Example 2:**

```
Input:  vocab = {'dal': 0, 'rice': 1, 'roti': 2}, text = "rice rice and roti"
Output: one_hot_sentence(text, vocab) = [0., 1., 1.]
Explanation: "rice" appears twice but still gives 1, and "and" is not in the vocabulary, so it is ignored.
```

**Example 3:**

```
Input:  vocab = {'dal': 0, 'rice': 1, 'roti': 2}
Output: word_overlap("rice", "rice", vocab) = 1.
        word_overlap("rice", "roti", vocab) = 0.
Explanation: different words share no position, so one-hot vectors cannot show that two words are related.
```

**Constraints:**

- 2 ≤ number of orders ≤ 10, and each order has 1 to 8 words.
- Words are separated by spaces and may contain capital letters, so always use `tokenize`.

**Important:** Your functions will be tested on orders different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 6.1-C2: Hostel Complaint Box: Bag of Words

*Source: [Lab 17 Q2](../../DL/assignments/Lab_17_Text_representation_practice_questions.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** Bag of Words (BoW)

**Original link:** https://my.newtonschool.co/playground/newton-box/bmj40t9pg00a/

A hostel warden in Bengaluru wants to know what students complain about most. **Bag of Words** turns each complaint into a vector of **word counts**, with one position per vocabulary word. It is called a "bag" because it keeps how many times each word appears but throws away their order.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `bow_vector(text, vocab)`: return a vector made with `torch.zeros(len(vocab))` that holds the count of each known word in the text, using `tokenize`. Unknown words are ignored.
- `bow`: all of `COMPLAINTS` encoded with `torch.stack`, one row per complaint.
- `new_vector`: `NEW_COMPLAINT` encoded with the same vocabulary.
- `word_totals`: the total count of each word across all complaints, using `.sum(dim=...)`.
- `top_word`: the word with the highest total, as a string, using `.argmax()` and `list(vocab)`.
- Complete the function `same_bag(text_1, text_2, vocab)`: return whether the two Bag of Words vectors are identical, using `torch.equal`.

**Example 1:**

```
Input:  vocab = {'dirty': 0, 'room': 1, 'water': 2}, text = "water water room leaking"
Output: bow_vector(text, vocab) = [0., 1., 2.]
Explanation: "water" appears twice and "room" once. "leaking" is not in the vocabulary, so it is ignored.
```

**Example 2:**

```
Input:  bow = [[0., 1., 2.],
               [1., 1., 0.]],  vocab = {'dirty': 0, 'room': 1, 'water': 2}
Output: word_totals = [1., 2., 2.]
Explanation: each value adds one word's count across all the rows.
```

**Example 3:**

```
Input:  vocab = {'clean': 0, 'not': 1, 'room': 2, 'water': 3}
Output: same_bag("room clean water not clean", "water not clean room clean", vocab) = True
        same_bag("room room water", "room water water", vocab) = False
Explanation: the first pair differs only in word order. The second pair has the same words with different counts.
```

**Constraints:**

- 2 ≤ number of complaints ≤ 10, and each complaint has 1 to 8 words.
- Words are separated by spaces and may contain capital letters, so always use `tokenize`.
- One word always has the highest total, so `top_word` has no ties.

**Important:** Your functions will be tested on complaints different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 6.1-C3: Flipkart Reviews: TF-IDF

*Source: [Lab 17 Q3](../../DL/assignments/Lab_17_Text_representation_practice_questions.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** TF-IDF

**Original link:** https://my.newtonschool.co/playground/newton-box/vei5x7tqhghf/

Every review of a phone on Flipkart says "phone", so that word tells a seller nothing. **TF-IDF** scores a word highly when it is **frequent in this review** but **rare across all reviews**.

```
TF(word, review) = count of word in review / total words in review
IDF(word)        = ln(N / df(word)) + 1        N  = number of reviews
                                               df = number of reviews containing the word
TF-IDF           = TF * IDF
```

**Task:** Fill every `...` in the notebook steps, using the given `bow` matrix (one row per review, one column per word):

- `tf`: each row of `bow` divided by its own total, using `.sum(dim=1, keepdim=True)`.
- `doc_freq`: the number of reviews containing each word, starting from `bow > 0`.
- `idf`: the formula above, using `torch.log`.
- `tfidf_matrix`: `tf` multiplied by `idf`.
- `least_useful_word`: the word with the lowest IDF, as a string, using `.argmin()` and `words`.
- `top_keywords`: a list with the highest-scoring word of each review, using `.argmax(dim=1)` and `words`.
- `new_tfidf`: the TF-IDF scores of `NEW_REVIEW`, using `bow_vector` and the existing `idf`. Unknown words are ignored, so TF divides by the number of known words only.

**Example 1:**

```
Input:  bow = [[1., 1., 0.],
               [1., 0., 2.]]
Output: tf = [[0.5000, 0.5000, 0.0000],
              [0.3333, 0.0000, 0.6667]]
Explanation: the first review has 2 words and the second has 3.
```

**Example 2:**

```
Input:  bow as in Example 1, so N = 2
Output: doc_freq = [2., 1., 1.]
        idf      = [1.0000, 1.6931, 1.6931]
Explanation: the third word appears twice but in only one review, so its df is 1. The first word is in every review, so its IDF is ln(2 / 2) + 1 = 1.
```

**Example 3:**

```
Input:  a word appears twice in a 5-word review with IDF 1.9163
        another word appears once in the same review with IDF 2.6094
Output: first word: 0.4 * 1.9163 = 0.7665
        second word: 0.2 * 2.6094 = 0.5219
Explanation: the second word is rarer, but the first appears more often here, so the first word is the keyword.
```

**Constraints:**

- 2 ≤ number of reviews ≤ 10, and each review has 1 to 8 words.
- Each review has one word with the highest TF-IDF score, and one word has the lowest IDF, so there are no ties.
- `NEW_REVIEW` contains at least one known word.

**Important:** Your code will be tested on reviews different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.

#### 6.1-C4: Cafe Reviews: N-grams

*Source: [Lab 18 Q2](../../DL/assignments/Lab_18_RNN_LSTM_Text_Representations.md)*

**Type:** Newton Box · **Difficulty:** Medium

**Original link:** https://my.newtonschool.co/playground/newton-box/od5fl7oazcsq/

A cafe in Pune sorts its customer reviews automatically. Counting single words cannot tell `not good` from `good`, because it throws away word order. An **N-gram** is a run of N consecutive words, so counting 2-grams keeps the phrase `not good` as one feature. A text of T words has T - N + 1 N-grams, and the number of features grows quickly as N grows.

**Task:** Fill every `...` in the notebook steps:

- Complete the function `make_ngrams(words, n)`: return every run of `n` consecutive words, each joined with `' '.join`. Return an empty list if there are fewer than `n` words.
- Complete the function `build_vocab(docs, n_min, n_max)`: return a dict that gives each unique N-gram of every size from `n_min` to `n_max` a position, in `sorted` order, using `tokenize`.
- Complete the function `ngram_vector(text, vocab, n_min, n_max)`: return a vector made with `torch.zeros(len(vocab))` that holds the count of each known N-gram. Unknown N-grams are ignored.
- `matrix`: all of `REVIEWS` encoded with `torch.stack`, one row per review.
- `new_vector`: `NEW_REVIEW` encoded with the same vocabulary.
- Complete the function `feature_counts(docs, ranges)`: return one vocabulary size per `[n_min, n_max]` pair.
- Complete the function `same_features(text_1, text_2, n_min, n_max)`: build a vocabulary from the two texts and return whether their vectors are identical, using `torch.equal`.

**Example 1:**

```
Input:  words = ['coffee', 'too', 'sweet'], n = 2
Output: ['coffee too', 'too sweet']
Explanation: 3 words give 3 - 2 + 1 = 2 runs of 2 words.
```

**Example 2:**

```
Input:  docs = ['too sweet', 'too cold'], n_min = 1, n_max = 2
Output: {'cold': 0, 'sweet': 1, 'too': 2, 'too cold': 3, 'too sweet': 4}
Explanation: sizes 1 and 2 are both collected, then all N-grams are sorted and numbered.
```

**Example 3:**

```
Input:  text = 'too sweet too sweet bad', the vocab of Example 2, n_min = 1, n_max = 2
Output: [0., 2., 2., 0., 2.]
Explanation: 'sweet', 'too' and 'too sweet' each appear twice. 'bad', 'sweet too' and 'sweet bad' are not in the vocabulary, so they are ignored.
```

**Example 4:**

```
Input:  text_1 = 'tea hot milk cold', text_2 = 'tea cold milk hot'
Output: same_features(text_1, text_2, 1, 1) = True
        same_features(text_1, text_2, 2, 2) = False
Explanation: both texts use the same words, but only the 2-grams notice the different order.
```

**Constraints:**

- 2 ≤ number of reviews ≤ 10, and each review has 1 to 10 words.
- 1 ≤ `n_min` ≤ `n_max` ≤ 4, and `n` may be larger than the number of words.
- Words are separated by spaces and may contain capital letters, so always use `tokenize`. Every word is kept, including one-letter words.

**Important:** Your functions will be tested on reviews and N-gram sizes different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions or variables, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.


---

## 6.2 Word embeddings (CBOW, GloVe)

### 6.2 · Objective questions

#### 6.2-Q1

*Source: [Quiz 18 Q4](../../DL/quizzes/Quiz_18_NLP_Fundamentals.md)*

In CBOW, the order of the context words around a target position does not affect the prediction. What is the main reason?

- **A.** Each context word is trained in a separate model
- **B.** Context words are sorted alphabetically before use
- **C.** Only the nearest context word is ever used
- **D.** Context vectors are averaged, so position is lost

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** CBOW averages the context vectors, so position is lost.

</details>

#### 6.2-Q2

*Source: [Quiz 19 Q1](../../DL/quizzes/Quiz_19_GloVe.md)*

A search engine returns documents about "automobile" for the query "car", even though the word "car" is not in those documents. Which technique most directly makes this possible?

- **A.** Word embeddings, which place related words together
- **B.** Bag of Words, which matches exact word occurrences only
- **C.** Tokenization, which splits text into smaller units
- **D.** TF-IDF, which rewards words unique to a document

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Embeddings place related words close together.

</details>

#### 6.2-Q3

*Source: [Quiz 19 Q4](../../DL/quizzes/Quiz_19_GloVe.md)*

How does the way GloVe learns word vectors differ from CBOW?

- **A.** It trains on only one local window at a time
- **B.** It uses co-occurrence counts from the whole corpus
- **C.** It ignores co-occurrence and uses only word spelling
- **D.** It requires labeled sentiment data for every word

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** GloVe fits global co-occurrence counts; CBOW learns from local windows.

</details>

#### 6.2-Q4

*Source: [Lab Quiz 15 Q3](../../DL/quizzes/Lab_Quiz_15_NLP_Fundamentals.md)*

The following code builds CBOW training pairs from one sentence of word ids, with a window of 2 words on each side: ids = [5, 8, 2, 9, 4, 7] w = 2 pairs = [(ids[i-w:i] + ids[i+1:i+w+1], ids[i]) for i in range(w, len(ids) - w)] How many (context, target) pairs are produced, and what is the first pair?

- **A.** 6 pairs; the first is ([8, 2, 9, 4], 5), as every word becomes a target.
- **B.** 4 pairs; the first is ([5, 8, 9, 4], 8), as the edges are padded out fully.
- **C.** 2 pairs; the first is ([5, 8, 9, 4], 2), as edge words lack full windows.
- **D.** 2 pairs; the first is ([8, 2, 4, 7], 9), as the last words come first.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** i runs over 2 and 3 only: 2 pairs; i = 2 gives context [5, 8, 9, 4] and target 2.

</details>

#### 6.2-Q5

*Source: [Lab Quiz 15 Q5](../../DL/quizzes/Lab_Quiz_15_NLP_Fundamentals.md)*

A 10-word vocabulary uses 3-dimensional embeddings. A batch of token ids is looked up, a scalar loss is formed, and backpropagation is run: import torch import torch.nn as nn emb = nn.Embedding(10, 3) ids = torch.tensor([4, 7, 4]) emb(ids).sum().backward() Which rows of emb.weight.grad are nonzero, and how do they relate?

- **A.** All 10 rows, because the whole weight matrix takes part in the lookup.
- **B.** Rows 4 and 7, equal in size, because repeated indices are averaged out.
- **C.** Rows 4 and 7, with row 4 twice row 7, since every use adds its gradient.
- **D.** Only row 4 is nonzero, because the repeated index overwrites the other one.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Only the rows that were looked up get gradient; row 4 was used twice, so its gradient is double.

</details>

#### 6.2-Q6

*Source: [Lab Quiz 15 Q6](../../DL/quizzes/Lab_Quiz_15_NLP_Fundamentals.md)*

A CBOW model predicts a centre word from four surrounding word ids: class CBOW(nn.Module): def __init__(self, vocab_size, dim): super().__init__() self.emb = nn.Embedding(vocab_size, dim) self.fc = nn.Linear(dim, vocab_size) def forward(self, context): # context: (batch, 4) return self.fc(self.emb(context).mean(dim=1)) For a trained model in eval mode, the context [1, 2, 3, 4] is replaced by [2, 1, 4, 3]. How does the output change?

- **A.** It does not change, because averaging the embeddings ignores the order of the words.
- **B.** It changes, because each position in the window is given its own separate embedding.
- **C.** It changes, because the mean over dim=1 weights the later words more than earlier ones.
- **D.** It does not change, because nn.Embedding sorts the ids before it looks them up.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** The mean of the embeddings does not depend on order.

</details>

### 6.2 · Coding questions

#### 6.2-C1: Students' Routines: Word Vectors with CBOW

*Source: [Lab 17 Q4](../../DL/assignments/Lab_17_Text_representation_practice_questions.md)*

**Type:** Newton Box · **Difficulty:** Easy · **Portal topic tag:** CBOW

**Original link:** https://my.newtonschool.co/playground/newton-box/soh7k09p8udw/

In the sentences about students' routines, "dosa" and "idli" never appear together, yet they are used in the same way. **CBOW (Continuous Bag of Words)** learns a short dense vector for each word by **predicting a word from the words around it**. Words used in similar contexts end up with similar vectors.

```
context words   -> nn.Embedding -> average the vectors -> nn.Linear -> one score per vocabulary word
similarity(a, b) = (a @ b) / (length of a * length of b)
```

**Task:** Fill every `...` in the notebook steps. The training loop is given.

- Complete the function `make_pairs(sentences, window)`: return a list of `(context, target)` pairs, one for every word of every sentence. The context is up to `window` words on each side of the target.
- Complete the class `CBOW`: create `self.embedding` with `nn.Embedding` and `self.linear` with `nn.Linear`, keeping its default bias. In `forward(context_ids)`, average the context vectors with `.mean(dim=0)` and return the raw scores of `self.linear`.
- Complete the function `similarity(word_1, word_2, vectors, vocab)`: return the cosine similarity of the two word vectors, for example using `@` and `torch.linalg.norm`.
- Complete the function `sentence_vector(text, vectors, vocab)`: return the average of the vectors of the known words, using `tokenize`. Unknown words are skipped.

**Example 1:**

```
Input:  sentences = [["kavya", "plays", "chess"]], window = 1
Output: make_pairs(sentences, window) = [(["plays"], "kavya"),
                                         (["kavya", "chess"], "plays"),
                                         (["plays"], "chess")]
Explanation: the first and last words have a neighbour on one side only.
```

**Example 2:**

```
Input:  vocab = {'chess': 0, 'kavya': 1}, vectors = [[3., 4.],
                                                     [4., 3.]]
Output: similarity("chess", "kavya", vectors, vocab) = 0.96
Explanation: the dot product is 24 and both vectors have length 5, so 24 / 25 = 0.96.
```

**Example 3:**

```
Input:  vocab and vectors as in Example 2, text = "kavya and chess"
Output: sentence_vector(text, vectors, vocab) = [3.5, 3.5]
Explanation: "and" has no vector, so only the other two words are averaged.
```

**Constraints:**

- 2 ≤ `VECTOR_SIZE` ≤ 16, and 1 ≤ `window` ≤ 3.
- Every sentence has at least 2 words, and `forward` receives one context at a time, with shape `[context words]`.
- Any text given to `sentence_vector` contains at least one known word.

**Important:** Your code will be tested on sentences, sizes and weights different from the ones shown in the notebook.

Only the cells with `...` are editable. Do not rename the functions, the class or its layers, and do not edit the cells under **Checks**. When you are done, run the cells top to bottom.


---

## 6.3 Seq2seq encoder-decoder

### 6.3 · Objective questions

#### 6.3-Q1

*Source: [Quiz 19 Q2](../../DL/quizzes/Quiz_19_GloVe.md)*

Why is an encoder-decoder architecture well suited to tasks like machine translation, where the input and output lengths differ?

- **A.** Inputs and outputs are both padded to one fixed length
- **B.** The decoder produces exactly one output token per input token
- **C.** Input is encoded first, then output of any length is decoded
- **D.** The encoder directly copies the input tokens to the output

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** Encode the whole input first, then decode an output of any length.

</details>

#### 6.3-Q2

*Source: [Quiz 19 Q3](../../DL/quizzes/Quiz_19_GloVe.md)*

A basic encoder-decoder squeezes the whole input sentence into one fixed-size vector. What problem does this cause as input sentences get longer?

- **A.** Fixed space must hold more, so detail is lost
- **B.** The decoder cannot generate outputs longer than the input
- **C.** The encoder stops updating its weights during training
- **D.** The vocabulary size grows along with sentence length

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** One fixed-size vector must hold more and more, so detail is lost (the bottleneck).

</details>

#### 6.3-Q3

*Source: [Quiz 19 Q5](../../DL/quizzes/Quiz_19_GloVe.md)*

At inference time, no target sentence is available. After the first step, what does a trained decoder typically receive as input at each step?

- **A.** The true target token from the training dataset
- **B.** A random token drawn from the full vocabulary
- **C.** The encoder's first hidden state at every step
- **D.** The token it predicted at the previous step

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** At inference the decoder is fed its own previous prediction.

</details>

#### 6.3-Q4

*Source: [Lab Quiz 16 Q1](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

A unidirectional GRU encoder with hidden size 256 reads a 40-word sentence (batch size 1), producing output and h_n = encoder(x). Decoder A uses only h_n, whereas Decoder B uses attention over output. How many encoder-output values are available to each decoder at a decoding step?

- **A.** A: 256 and B: 256, since attention only re-weights the final hidden state.
- **B.** A: 10,240 and B: 256, since attention compresses all encoder outputs into a 10,240-dimensional context vector.
- **C.** A: 256 and B: 10,240, since attention can access all 40 encoder positions, each containing 256 values.
- **D.** A: 40 and B: 256, since each source position contributes only one value.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** A sees only h_n (256 values); B can read all 40 × 256 = 10,240.

</details>

#### 6.3-Q5

*Source: [Lab Quiz 16 Q2](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

A GRU encoder is run on two batches of sentences: encoder = nn.GRU(32, 64, batch_first=True) _, h_n_a = encoder(torch.randn(3, 5, 32)) # 3 sentences, 5 words each _, h_n_b = encoder(torch.randn(3, 50, 32)) # 3 sentences, 50 words each In a basic encoder-decoder model, h_n is passed to the decoder as its starting state. What are the shapes of h_n_a and h_n_b, and what does this imply?

- **A.** (1, 3, 5) and (1, 3, 50); the context grows in step with the source length.
- **B.** (1, 3, 64) and (1, 3, 3200); the context size scales with the word count.
- **C.** Both (1, 3, 64); the context has a fixed size however long the source is.
- **D.** (5, 3, 64) and (50, 3, 64); the decoder gets one context vector per word.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** C

**Why:** h_n is (layers, batch, hidden) = (1, 3, 64) whatever the sentence length.

</details>

#### 6.3-Q6

*Source: [Lab Quiz 16 Q3](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

An encoder processes a whole source batch of shape (B, T) in one call, but at inference time the decoder is run inside a Python for loop that feeds in one token at a time. Why can the decoder not be run on the entire target sentence in a single call at inference time?

- **A.** The decoder's embedding layer accepts only a single token per call.
- **B.** Recurrent decoders are limited to one layer unless a loop is used.
- **C.** The target length is unknown, so no tensor of that size can be created.
- **D.** Each step's input is the previous step's output, unknown beforehand.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** D

**Why:** Each input is the previous output, which is not known in advance.

</details>

#### 6.3-Q7

*Source: [Lab Quiz 16 Q4](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

A GRU encoder-decoder translation model with a 256-unit hidden state passes only the encoder's final hidden state h_n to the decoder. Its token accuracy on validation sentences, grouped by source length, is: 1-10 words: 92% 11-20 words: 85% 21-40 words: 61% 41+ words: 38% Which diagnosis is best supported by these results?

- **A.** The embedding layer is too small, since accuracy would then drop equally at every length.
- **B.** A fixed-size context must hold more content as sentences grow, so detail is lost.
- **C.** The output softmax is too large, which hurts long sentences more than short ones.
- **D.** The learning rate is too high, because that affects only the longest sentences.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** B

**Why:** Accuracy falling with length is the fixed-size context bottleneck.

</details>

#### 6.3-Q8

*Source: [Lab Quiz 16 Q10](../../DL/quizzes/Lab_Quiz_16_GloVe.md)*

A sequence-to-sequence model is trained with teacher forcing, where the decoder is fed the correct previous token at every step. It reaches a very low training loss, but at inference time, when the decoder is fed its own previous prediction, the outputs are poor and get worse for longer sentences. Which explanation is most likely?

- **A.** In training the decoder sees only correct previous tokens, so it cannot recover from errors.
- **B.** Teacher forcing makes the decoder ignore the encoder state, so it merely memorises the targets.
- **C.** The decoder hidden state is reset at every step in training but is carried over at inference.
- **D.** Teacher forcing inflates the gradient size, so the loss looks smaller than its true value.

<details><summary>Answer (worked out, not from the portal)</summary>

**Answer:** A

**Why:** Exposure bias: the decoder never practised continuing from its own mistakes.

</details>
