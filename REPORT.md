# Does "dark knowledge" help on SentNoB?

Mostly not here. All four students land between 0.629 and 0.638 test macro-F1, and the gaps are about the size of the seed-to-seed variation.

## A. Data

`load_dataset` puts `Train.csv`, `Val.csv` and `Test.csv` into one `train` split of 15,728 rows, so test sentences leak into training. I loaded the three files separately, ran the normalizer, then removed overlap with held-out splits, conflicting labels and duplicates. The test set is unchanged.

| Split | Raw | Overlap removed | Conflicts removed | Duplicates removed | Final |
|---|---|---|---|---|---|
| Train | 12,575 | 729 | 239 | 1,192 | 10,415 |
| Validation | 1,567 | 54 | 0 | 10 | 1,503 |
| Test | 1,586 | 0 | 0 | 0 | 1,586 |

## Setup and results

Max length 128, batch size 32, AdamW with learning rate 2e-5. The teacher ran 4 epochs and each student 12, keeping the best validation epoch. Validation picked T = 1 (macro-F1 0.650, 0.642, 0.642 and 0.638 for T = 1, 2, 4, 8).

A first run used 4 student epochs. Validation macro-F1 was still rising at the last epoch, so I raised it to 12 and reran all student experiments. I had already seen the first run's test scores (S1 0.541, S2 0.558, S3 0.555, S4 0.559).

| Model | Test macro-F1 | Parameters | CPU latency (median, batch 1, 2 threads) |
|---|---|---|---|
| Teacher | 0.666 | 110.6M | 62.1 ms |
| S1 | 0.629 ± 0.006 | 13.7M | 13.9 ms |
| S2 | 0.634 ± 0.007 | 13.7M | 13.9 ms |
| S3 | 0.634 ± 0.006 | 13.7M | 13.9 ms |
| S4 | 0.638 ± 0.007 | 13.7M | 13.9 ms |

The students share one architecture, so latency was measured once.

## D1. Gradient of the KL term, and why T²

Here, the temperature-scaled distributions are

- **Teacher:** `p = softmax(t / T)`
- **Student:** `q = softmax(s / T)`

The distillation loss is:

`KL(p || q) = Σᵢ pᵢ (log pᵢ − log qᵢ)`

Only `log qᵢ` depends on the student logits. Its derivative is

`∂log(qᵢ)/∂sⱼ = (δᵢⱼ − qⱼ) / T`

Therefore, the gradient of the KL term with respect to student logit `sⱼ` is:

`∂KL/∂sⱼ = −Σᵢ pᵢ(δᵢⱼ − qⱼ)/T = (qⱼ − pⱼ)/T`

When the loss includes the usual `0.5 T²` factor, this becomes:

`0.5 T² × ∂KL/∂sⱼ = 0.5 T(qⱼ − pⱼ)`

### Why the `T²` scaling matters

As `T` increases:

1. The teacher and student distributions become more uniform.
2. The difference `qⱼ − pⱼ` becomes smaller, roughly decreasing as `1/T`.
3. With zero-mean logits and 3 classes, `qⱼ − pⱼ ≈ (sⱼ − tⱼ)/(3T)`.

Combining these results, the KL gradient without scaling decreases roughly as `1/T²`:

`(qⱼ − pⱼ)/T ≈ (sⱼ − tⱼ)/(3T²)`

The `T²` factor compensates for this decrease and keeps the KL gradient on a scale comparable to the cross-entropy gradient.

For example, at `T = 8`, omitting the `T²` scaling would make the KL gradient approximately `64` times smaller. In that case, S3 would be trained almost entirely using `0.5 × CE(gold)` and would be expected to behave much like S1. This variant was not run.

## D2. What each step adds

| Step | Change | Gap per seed (42, 123, 2026) | Mean gap |
|---|---|---|---|
| S1 → S2 | add teacher's top class | +0.0115, +0.0009, +0.0034 | +0.0052 |
| S2 → S4 | add teacher's confidence | +0.0028, +0.0043, +0.0032 | +0.0035 |
| S4 → S3 | add the real split between the other two classes | -0.0034, -0.0074, -0.0018 | -0.0042 |

Mean test macro-F1 was 0.6290 (S1), 0.6343 (S2), 0.6335 (S3) and 0.6377 (S4).

**S1 → S2** has the largest mean gain, but most of it comes from seed 42. The teacher matches the gold label on 89.2% of training rows, so S2's target differs from S1's on only about 11% of them.

**S2 → S4** is positive on all three seeds and small. It suggests that knowing how sure the teacher is may help a little.

**S4 → S3** is negative on all three seeds. The real ratio between the two non-top classes, the usual "dark knowledge" argument, showed no benefit here. With three classes and a confident teacher there is little probability in that ratio to learn from.

S4 has the best mean, 0.0087 above S1. That is about a quarter of the 0.0369 gap between S1 and the teacher (0.6659).

## D3. Teacher confidence

| | Train | Validation |
|---|---|---|
| Mean top-class probability | 0.875 | 0.844 |
| Accuracy | 0.892 | 0.727 |
| Mean top-class probability at T = 1.5 | 0.780 | 0.751 |

On validation the teacher is overconfident by about 12 points. On train its confidence matches its accuracy, but that accuracy is inflated because it learned from these rows. The soft labels the students see are therefore close to one-hot and say little about which sentences are ambiguous. This may be why S3 and S2 score almost the same.

**Proposed fix:** build the soft labels by cross-fitting. Split train into 5 folds, train a teacher on 4 and predict the fifth, so every soft label comes from a teacher that never saw that sentence. Temperature scaling is cheaper, but one temperature fitted on validation pushes train confidence well below train accuracy. I have not tested either fix in a student.

## D4. Are the gaps bigger than seed variation?

Mostly not. The standard deviation across seeds is 0.0058 to 0.0074, and the gaps between method means are 0.0035 to 0.0087.

| Comparison | Mean paired gap | Paired t-test p |
|---|---|---|
| S2 - S1 | +0.0052 | 0.24 |
| S3 - S1 | +0.0045 | 0.35 |
| S4 - S1 | +0.0087 | 0.09 |
| S4 - S2 | +0.0035 | 0.02 |
| S3 - S4 | -0.0042 | 0.13 |

Only S4 - S2 falls below 0.05. It is one of five comparisons on three seeds, and would not pass a Bonferroni correction (threshold 0.01).

The predictions tell the same story. Two seeds of one method disagree on 9 to 11% of test sentences. Two methods with the same seed disagree on only 2 to 6%.

I cannot conclude that any student is better than another, or that dark knowledge is useless in general. The seed spread also leaves out other uncertainty: there is one teacher run, T was chosen with one seed, and the test set has only 1,586 sentences. The result applies to this dataset, this model pair and this loss weighting.

## E. Teacher and S3 (seed 42) disagreements

They disagree on 316 of 1,586 test sentences. These 10 are a random sample (random_state 42).

| Row | Sentence | Gold | Teacher | S3 | Who is right and why |
|---|---|---|---|---|---|
| 889 | এটা , কোন , যায়গা ভাই , বাংলাদেশে এখনো , কি এই রকম মানুষ আছে বিশ্বাস হয় না , এখনো কি এইরেটে খাবার দেয় আশাকরি জানাবেন | positive | positive | neutral | Teacher. Pleased surprise at the price, though the questions make neutral arguable. |
| 164 | নিজে কি যেই ভালো মানের বুজালেন বুঝা যায় আপনি দেখেন না | negative | negative | neutral | Teacher. A sarcastic criticism. |
| 858 | ভাই আপনি তো শুকায়ে গেলেন | positive | negative | positive | S3. "You've become thin" reads as positive/concerned surprise, matching the positive gold label. |
| 404 | সাবাশ নুরু ভাই । আপনারা রাজপত । ছেরে ঘরে ফিরে জাবেন না ঘরে ফিরে গেলে । নেই বিচার পাবেন না | positive | neutral | negative | Neither. It praises and encourages a protester. S3 may have reacted to the part about not getting justice. |
| 460 | ওই পুলিশদের উপযুক্ত শাস্তি হওয়া প্রয়োজন এরকম পুলিশ না থাকলে ভালো হয় আমাকে এরকম একবার হাসাতে চেয়েছিল আল্লাহ বাঁচিয়েছে | negative | neutral | negative | S3. It demands punishment for the police. |
| 1363 | বাংলাদেশের প্রত্যক্টা পইয়েন্টে পইয়েন্টে চূর বসাইচে সরকার ? / | negative | neutral | negative | S3. It accuses the government of putting thieves everywhere. |
| 109 | পরাতন ঢাকার নীরব হোটেলে খান | neutral | neutral | positive | Teacher. A plain suggestion of where to eat. |
| 43 | কৃতঙ্গতা স্বপ্ন ও পুলিশ জাহিদ ভাইয়ের প্রতি | positive | positive | neutral | Teacher. It expresses gratitude. |
| 314 | নিজের মানুষের সাথে কিসের বদলা ? সে ঝাল পছন্দ করে , রেয়ার খাবার ট্রাই করতে তার ভালো লাগে | neutral | positive | negative | Gold. It defends someone's taste in food without clear praise or complaint. |
| 422 | বড়াপাও এবং আমাদের বনচপ থেকে দুটোর নাম এবং উপাদানই আসলে বিদেশি | positive | neutral | positive | Teacher. A factual remark about food, so the gold label looks wrong. |
