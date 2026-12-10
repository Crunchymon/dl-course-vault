# NLP Fundamentals, Text Representation, Tokenization, Bag of Words (BoW), TF-IDF, ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 28 Oct 2026
- **Questions:** 4
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/mwz0a0fa0d58
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** Tokenization, Bag of Words (BoW), TF-IDF, CBOW

---

## Questions

### Question 1/4

A word-level tokenizer built on a fixed vocabulary meets a word it never saw in training, such as a new brand name. Why does subword tokenization handle this better?

- **A.** It removes the need to keep any vocabulary at all
- **B.** It breaks the word into pieces already known
- **C.** It replaces the word with the most frequent word
- **D.** It lowercases the word before looking it up

---

### Question 2/4

Why do the sentences "dog bites man" and "man bites dog" receive identical Bag of Words representations?

- **A.** BoW removes verbs from a sentence before counting
- **B.** BoW treats each whole sentence as one single token
- **C.** BoW counts words but discards their order
- **D.** BoW assigns zero weight to any repeated word

---

### Question 3/4

In a collection of news articles, the word "the" appears in almost every document. How does TF-IDF weight it compared with a word that appears in only a few documents?

- **A.** It gets the highest weight because it occurs so frequently
- **B.** It is weighted equally with the rarer words
- **C.** It is removed automatically from the vocabulary
- **D.** It gets a low weight, as nearly all documents contain it

---

### Question 4/4

In CBOW, the order of the context words around a target position does not affect the prediction. What is the main reason?

- **A.** Each context word is trained in a separate model
- **B.** Context words are sorted alphabetically before use
- **C.** Only the nearest context word is ever used
- **D.** Context vectors are averaged, so position is lost

---

## Topics covered

**Syllabus units:** 6.1 Text Representation; 6.2 Word Embeddings

- Subword tokenisation handles unseen words, Q1
- Bag of Words ignores word order, Q2
- TF-IDF gives words found in every document a low weight, Q3
- CBOW averages context vectors, so their order doesn't matter, Q4
