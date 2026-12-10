# DL question bank and End Sem priority list

Everything to practise for the Deep Learning End Sem, in one place.

**Start here:** [00_Priority_List.md](00_Priority_List.md) ranks the topics by how likely they are to be asked and lists the first questions to do.

## What is here

| Folder | Contents | Source |
|---|---|---|
| [`bank/`](bank/) | All 342 unique portal questions, grouped by unit and sub-topic, exam questions first | Pulled verbatim from `../DL/quizzes`, `../DL/contests` and `../DL/assignments`; every question links back to its source file |
| [`practice/`](practice/) | New questions for the topics and formats the portal does not cover | Written for this repo to match the course's style; not from the portal |

### Bank: portal questions by unit

| File | Sub-topics | Objective | Coding |
|---|---|---|---|
| [01_Foundations](bank/01_Foundations.md) | Perceptron and XOR, forward pass, activations, UAT | 31 | 5 |
| [02_Training_and_Optimisers](bank/02_Training_and_Optimisers.md) | Losses, backprop, gradient flow, GD variants, momentum, adaptive optimizers, PyTorch workflow | 91 | 22 |
| [03_Generalisation_and_Regularisation](bank/03_Generalisation_and_Regularisation.md) | Bias-variance, L1/L2, dropout and batch norm, early stopping and initialisation, Optuna | 59 | 9 |
| [04_CNNs_and_Transfer_Learning](bank/04_CNNs_and_Transfer_Learning.md) | CNN fundamentals, pooling, classic and deep architectures, transfer learning | 41 | 14 |
| [05_RNN_LSTM_GRU](bank/05_RNN_LSTM_GRU.md) | Vanilla RNNs, LSTM, GRU, bidirectional RNNs | 28 | 6 |
| [06_NLP_Embeddings_Seq2Seq](bank/06_NLP_Embeddings_Seq2Seq.md) | Text representation, word embeddings, encoder-decoder | 21 | 5 |
| [07_Attention_and_Transformers](bank/07_Attention_and_Transformers.md) | Bahdanau and Luong attention, self-attention, transformer layers | 8 | 2 |

Each question has an ID such as `5.2-Q7` (objective) or `5.2-C1` (coding); the number before the dash is the sub-topic in the [topic map](../DL/syllabus/DL_Topic_Map.md).

**Answers.** 66 objective questions carry the portal's own answer and explanation (the contests and the Mid Sem quiz). The portal did not expose answers for the other 213, so those have an answer and a one-line reason worked out for this bank, labelled "worked out, not from the portal". Treat those as a study aid and check any that look wrong against the lecture notes. Coding questions have no saved solutions; attempt them on the portal through the original link.

### Practice: new questions

| File | Contents |
|---|---|
| [Coding_Practice](practice/Coding_Practice.md) | 10 coding questions in the portal's fill-in style with tested solutions: self-attention, multi-head attention with a causal mask, positional encoding, transformer fine-tuning, autoencoder, LSTM, attention scores, transfer learning, plus ViT and VAE |
| [Section_B_Numericals](practice/Section_B_Numericals.md) | 18 numerical and conceptual questions with worked solutions |
| [Section_B_Derivations](practice/Section_B_Derivations.md) | 13 derivations with step-by-step solutions: vanishing gradients in RNNs, the LSTM cell state, the √d_k scaling, autoencoder and VAE losses, backpropagation, softmax with cross-entropy, Adam's bias correction, weight decay, He and Xavier initialisation |
| [Section_A_Objective_Sets](practice/Section_A_Objective_Sets.md) | 4 sets of 20 in the written paper's format: MCQ, match the following, fill in the blanks, true/false |

## Related files

- [End Sem structure and syllabus](../DL/syllabus/DL_EndSem_Syllabus.md)
- [Topic map](../DL/syllabus/DL_Topic_Map.md) and the earlier [study priority notes](../DL/syllabus/DL_Study_Priority.md)
- [Course resources and worksheets](../DL/syllabus/DL_Resources.md)
