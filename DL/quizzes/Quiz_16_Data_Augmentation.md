# Data Augmentation, Sequence Modeling, CNN Limitations (Motivation for ViT), Recu ... - Revision

- **Subject:** DL - E (Deep Learning)
- **Type:** Lecture revision quiz
- **Date:** 21 Oct 2026
- **Questions:** 3
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/sh375e8je6qo
- **Quiz list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Quiz&subject=v0lmd610dxck
- **Portal topic tags:** CNN Limitations (Motivation for ViT), Sequential Data Intuition

---

## Questions

### Question 1/3

For which task is it most appropriate for an RNN to produce an output at every time step rather than only at the final step?

- **A.** Classifying a whole review as positive or negative overall
- **B.** Tagging each word in a sentence with its part of speech
- **C.** Assigning one category to a full year of sales data
- **D.** Identifying the language of an entire paragraph of text

---

### Question 2/3

Which limitation of standard CNNs is a key motivation behind Vision Transformers (ViTs)?

- **A.** CNNs cannot process color images, only grayscale
- **B.** CNNs cannot be trained using backpropagation
- **C.** CNNs require far more labeled data than any other architecture ever proposed
- **D.** CNNs' local receptive fields and convolutional inductive bias make it harder to directly model long-range, global relationships between distant regions of an image early in the network

---

### Question 3/3

A team must classify customer reviews as positive or negative. They compare a model that averages word embeddings into one vector (ignoring order) against an RNN. On which pair of reviews would the RNN's advantage be most clearly visible?

- **A.** "Great phone, fast delivery" vs. "Fast delivery, great phone"
- **B.** "Not good, quite bad" vs. "Very bad, quite poor"
- **C.** "Good but not cheap" vs. "Cheap but not good"
- **D.** "Love this" vs. "Absolutely love this"

---

## Topics covered

**Syllabus units:** 5.1 Sequence Modelling & Vanilla RNNs; 4.5 CNN Limitations

- Output at every time step (many-to-many tagging tasks), Q1
- Order matters: averaged embeddings vs an RNN on reordered reviews, Q3
- CNN limitations that motivate Vision Transformers (global context), Q2
