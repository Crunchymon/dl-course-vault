# Text representation practice questions

- **Subject:** DL Lab 1 - E
- **Type:** Assignment (Post Class)
- **Questions:** 4
- **Assignments list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Assignments&subject=8igxwgsuxh8m
- Each question below has its own original link.

---

## Questions

### Question 1/4: Canteen Orders: One-Hot Encoding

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

---

### Question 2/4: Hostel Complaint Box: Bag of Words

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

---

### Question 3/4: Flipkart Reviews: TF-IDF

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

---

### Question 4/4: Students' Routines: Word Vectors with CBOW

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

## Topics covered

**Syllabus units:** 6.1 Text Representation; 6.2 Word Embeddings

- One-hot encoding, Q1
- Bag of Words counts, Q2
- TF-IDF, Q3
- Word vectors with CBOW, Q4
