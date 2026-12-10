# Deep Learning Contest 2 for (Created for Request)

- **Subject:** DL - E (Deep Learning)
- **Type:** Quiz contest
- **Date:** 22 Nov 2026
- **Questions:** 1
- **Original link:** https://my.newtonschool.co/course/v0lmd610dxck/assessment/nxzaml6reur7
- **Contest list page:** https://my.newtonschool.co/course/fj2b9gt1im6q/details?tab=course&subTab=Contest&subject=v0lmd610dxck&contest-tab=quiz

---

## Questions

### Question 1/1

*XP: 1*

A fraud detection dataset has 98% legitimate and 2% fraudulent transactions. Which metric is most appropriate to evaluate the classifier, and why?

- **A.** Accuracy, because it is the most commonly used metric
- **B.** Precision-Recall AUC (or F1-score), because accuracy is misleading when classes are highly imbalanced and we care about correctly identifying the minority (fraud) class
- **C.** Mean Squared Error, since it penalizes misclassification
- **D.** R-squared, since it measures goodness of fit

<details><summary>Answer</summary>

**Correct answer:** B

**Explanation:** With 98% negatives, a trivial always-predict-legitimate model achieves 98% accuracy while catching zero fraud. Precision-Recall AUC or F1-score focus on the positive (minority) class performance, better reflecting real-world usefulness for imbalanced problems.

</details>

---

## Topics covered

**Syllabus unit:** 3.1 Evaluation Metrics

- Choosing a metric for a 98/2 imbalanced fraud dataset (precision/recall/F1, not accuracy), Q1
