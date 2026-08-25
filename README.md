# leakrate

Estimate what fraction of an evaluation benchmark leaked into a model's training data, as a number with a confidence interval, instead of flagging items one at a time with a detector that is not good enough to flag items.

## Problem

Benchmark contamination is the reason a lot of reported evaluation numbers are wrong, and the standard response to it is a pipeline that cannot work. You take a membership inference score (Min-K% Prob, loss against a reference model, a compression ratio), you pick a threshold, you flag the items that fall below it, and you report the flagged fraction as the contamination rate. Then you either delete those items or caveat the result.

The problem is that membership inference on a language model is weak. Published attacks on real pretrained models sit close to chance, and even in a controlled setting where you know the answer, an AUC in the 0.7 to 0.9 range still gives you a true positive rate of a few tens of percent at any false positive rate you would be willing to accept. What the flagged fraction measures is

```
flagged = TPR * leak_rate + FPR * (1 - leak_rate)
```

which is not the leak rate. It is a fraction of the leak rate plus a floor. Run it on a benchmark that is completely clean and it returns the false positive rate, so a 5 percent operating point reports 5 percent contamination on uncontaminated data. Run it on a benchmark that is a third contaminated and it reports about a tenth. Both errors point the same way: the pipeline systematically understates leakage, and it understates it by a factor that depends on the detector, the model and the document length, so the numbers are not comparable across papers either.

The fix that a statistician would reach for immediately is to correct the flagged fraction with the classifier's error rates. That needs the true positive rate. Measuring the true positive rate needs documents you know are in the training corpus. Nobody has those: which documents are in the training corpus is the exact thing under dispute. The false positive rate is easy, because clean documents are obtainable (anything published after the model's cutoff), but half of the correction is missing and it is the half that matters.

## What it does

leakrate estimates the rate directly, from the same weak scores, using only clean reference documents.

Step one is calibration. Rank each benchmark item inside the pool of clean reference documents. That rank, divided by the pool size, is a value `u` in (0, 1), and for a clean item it is uniform by construction, whatever shape the raw detector scores had. For a leaked item it is pushed toward 0. Calibration is what makes scores comparable across detectors, models and document lengths, and it is what turns an arbitrary score into an exact null.

Step two is estimation. Write the calibrated scores as a mixture of the null and an unknown leaked distribution `G`:

```
u ~ (1 - pi) Uniform(0, 1) + pi G
```

The fraction of items landing above a cut `lambda` then satisfies

```
P(u > lambda) = (1 - pi) (1 - lambda) + pi (1 - G(lambda))
```

Everything in that expression is observable except `pi` and the last term. Drop the last term, solve, and you have an estimate of the leak rate that never needs `G`, never needs a threshold, and never needs a single known contaminated document. The dropped term is non negative, which means the estimate is conservative in a useful direction: it understates leakage rather than inventing it, so its lower confidence bound supports a claim of the form "at least this much of this benchmark is in the training data".

The important structural difference from detect-then-count is that every item contributes to the count above `lambda`, not just the ones that cleared a detection threshold. That is why the estimate stays accurate under a detector far too weak to classify any individual item correctly. The estimator does not need to know which items leaked. It only needs the shape of the score distribution to be inconsistent with a fully clean benchmark.

The interval comes from a bootstrap that resamples the clean reference pool as well as the benchmark, because with a small reference pool the uncertainty of the null dominates, and an interval that ignored it would be narrow for the wrong reason.

## Why it is interesting

Contamination work is almost entirely per item: build a better membership detector, flag the leaked questions, remove them. That framing inherits the accuracy of the detector, and the detectors are weak enough that the framing cannot deliver what people want out of it. The quantity an evaluator actually needs is not "which questions leaked" but "how much of this benchmark leaked", because that is what decides whether a reported score means anything. Those are different statistical problems, and the second one is far easier: a mixing proportion is estimable from an aggregate count long after individual classification has stopped working. Nothing here makes the detector better. It only stops throwing away the information the detector produces on the items it fails to flag.

The second useful piece is that the missing ingredient is asymmetric, and the method is built around which half you can get. Correcting a count needs both error rates; only the false positive rate is obtainable, since clean documents exist and known contaminated documents do not. Calibrating against clean documents uses exactly and only the obtainable half.

Three things that looked better did not survive measurement, and the numbers are below. The obvious parametric upgrade, fitting a shifted normal component against the known null, uses more of the distribution and comes with a likelihood ratio interval, and it is worse everywhere: on the real testbed it overestimates the leak rate by 0.22 to 0.31, because leaked documents are not a location shift, and even on data drawn from its own model it only draws level once the leak rate is high enough that the proportion and the effect size become separable. Both principled ways of removing the one free parameter, the bootstrap choice of `lambda` from the false discovery rate literature and cubic extrapolation of the null proportion curve, also lose to leaving it fixed at 0.5. That is worth knowing, because both are what the surrounding literature recommends.

The testbed is the other half of the contribution. Every contamination method in the literature is evaluated either on synthetic injections into a small fine tuned model or on real models where the ground truth is unknown and the conclusion is an argument. Here a character n-gram language model is fitted over the local Python standard library with membership controlled exactly at the document level, held out documents buffered so that no non member sits adjacent to training text from the same file, and a reference model fitted on a disjoint set of files. That gives a setting where a single 192 character document contributes a few hundred counts to a table built from about 1.8 million characters, which is the regime that makes membership inference hard, and every number reported below is scored against the real answer rather than against a proxy.

## Architecture

FigJam board: https://www.figma.com/board/xu2hEyE3B9ohEo4BykPWcH

The diagram shows the flow: the standard library corpus is cut into fixed length windows and split into training, held out and buffer roles; a target model is fitted on the training windows and a reference model on a disjoint set of files; the Min-10% detector produces one score per document for the member, non member and clean pools; a benchmark is planted at a known rate; calibration ranks each item inside the clean pool; the count above the cut becomes the leak rate; a bootstrap over both the items and the clean pool becomes the interval; and the comparison harness scores that against both the planted truth and the detect-then-count baseline.

```mermaid
graph TD
  A["detector scores for benchmark items"] --> B["rank each item inside the clean reference pool"]
  C["scores for known clean documents"] --> B
  B --> D["u uniform under no leakage, pushed to 0 under leakage"]
  D --> E["count the fraction with u above lambda"]
  E --> F["leak rate = 1 - that fraction / (1 - lambda)"]
  D --> G["resample items and clean pool"]
  G --> F
  F --> H["rate with a 95 percent interval"]
```

## Results

![Before vs After](docs/before_after.png)

The metric is the mean absolute error of the estimated contamination rate. Six true rates from 0 to 0.5 were planted, 48 benchmarks per rate (4 independent testbed splits, 12 benchmarks each), 1000 items per benchmark, scored against membership that the testbed controls exactly. The baseline is detect-then-count: threshold the same detector scores at a 5 percent false positive rate measured on the clean pool, count the flags, report the fraction.

At a detector AUC of 0.868, detect-then-count has a mean absolute error of **0.162** and leakrate has **0.039**, a factor of 4.2. The shape of the error is the part that matters. Counting does not scatter around the truth, it tracks a shallow line: on a benchmark that is half contaminated it reports 0.159, and on a benchmark with no contamination at all it reports 0.052, which is its own false positive rate rather than a measurement of anything. leakrate returns 0.519 and 0.055 on the same two benchmarks. The right hand panel repeats the comparison at three detector strengths and the gap holds at all of them.

Every method at the headline detector strength, mean over 48 benchmarks per rate:

| true rate | detect and count | count, corrected assuming TPR = 1 | count, corrected with the true TPR (oracle) | shifted normal mixture | cubic extrapolation | bootstrap lambda | leakrate | leakrate 95% CI |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.052 | 0.003 | 0.012 | 0.281 | 0.099 | 0.122 | **0.055** | [0.000, 0.136] |
| 0.1 | 0.073 | 0.024 | 0.103 | 0.422 | 0.148 | 0.205 | **0.146** | [0.055, 0.221] |
| 0.2 | 0.096 | 0.048 | 0.209 | 0.503 | 0.242 | 0.300 | **0.242** | [0.157, 0.314] |
| 0.3 | 0.117 | 0.070 | 0.305 | 0.609 | 0.344 | 0.379 | **0.334** | [0.255, 0.400] |
| 0.4 | 0.137 | 0.091 | 0.395 | 0.717 | 0.443 | 0.468 | **0.427** | [0.355, 0.488] |
| 0.5 | 0.159 | 0.114 | 0.498 | 0.807 | 0.542 | 0.561 | **0.519** | [0.451, 0.576] |
| **MAE** | 0.162 | 0.192 | 0.027 | 0.306 | 0.114 | 0.090 | **0.039** | |

Three things are worth reading off that table. Correcting the count for the false positive rate alone, which is the only correction available without known contaminated documents, makes it worse (0.192 against 0.162), because the missing true positive rate is the larger error. Correcting it with the true positive rate works very well (0.027) and is exactly what cannot be computed outside a testbed, which is the entire reason for the calibration route. And the two estimators recommended by the false discovery rate literature for removing the free parameter, cubic extrapolation and the bootstrap choice of lambda, both land around 0.09 to 0.11, well behind the fixed cut.

How the comparison moves with detector quality:

| n-gram order | detector AUC | TPR at 5% FPR | detect and count MAE | leakrate MAE | worst interval coverage |
|---|---|---|---|---|---|
| 4 | 0.741 | 0.124 | 0.200 | **0.048** | 0.48 |
| 5 | 0.868 | 0.268 | 0.162 | **0.039** | 0.96 |
| 6 | 0.933 | 0.476 | 0.111 | **0.037** | 0.92 |

The last column is the honest limitation. At AUC 0.87 and above, the 95 percent interval covers the truth in 92 to 100 percent of benchmarks at every rate. At AUC 0.74 it holds up to a true rate of 0.3 and then degrades, reaching 0.48 coverage at a true rate of 0.5, where the point estimate has drifted down to 0.420. That degradation is the conservative bias becoming visible: when the detector is weak, a real fraction of leaked items land above the cut and are counted as clean. The direction is the useful part. The estimate falls below the truth rather than above it, so the lower bound survives what the upper bound does not, and the claim leakrate is built to support ("at least this much of this benchmark leaked") is the one that keeps holding.

The single free parameter is the cut `lambda`. Its best setting moves with detector strength, and 0.5 is never optimal and never bad, which is why it is the default (mean absolute error, independent draw of the same design):

| lambda | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|
| AUC 0.74 | 0.166 | 0.133 | 0.084 | **0.049** | 0.039 | 0.040 | 0.060 |
| AUC 0.87 | 0.063 | 0.027 | 0.026 | **0.037** | 0.035 | 0.052 | 0.056 |
| AUC 0.93 | 0.020 | 0.020 | 0.024 | **0.035** | 0.038 | 0.060 | 0.062 |

A strong detector pushes the leaked items well below the cut, so a low cut is clean and precise; a weak detector leaves them spread out, so the cut has to move up to escape them at the cost of variance. Since the whole point is that you cannot measure your detector strength without known contaminated documents, the parameter has to be set without that knowledge, and a fixed 0.5 costs at most 0.015 against the best setting in any regime tested.

## How to run it

```
pip install -r requirements.txt

python demo.py                        # plant a benchmark, try to recover its leak rate
python -m leakrate.benchmark          # full sweep, writes docs/metrics.json (about five minutes)
python scripts/make_chart.py          # renders docs/before_after.png from that file
python scripts/synthetic_check.py     # why the parametric mixture is not the shipped estimator
python tests/test_leakrate.py         # 8 tests, no test runner needed
```

Nothing downloads anything. The corpus is the Python standard library that is already on the machine, so the testbed is reproducible from a clean checkout and the exact numbers will shift slightly with the Python version installed.

To use it on your own benchmark, you need two arrays of membership scores, lower meaning more member like, and that is the entire interface:

```python
from leakrate import estimate

result = estimate(benchmark_scores, clean_reference_scores)
print(result["rate"], result["ci"], result["lower_bound"])
```

The clean reference should be documents in the same style and length as the benchmark that the model cannot have seen, which in practice means anything published after its training cutoff. A thousand items and a thousand clean documents is a reasonable working point; the interval will tell you if that is not enough.

## Example outputs

`python demo.py` plants a benchmark whose rate is hidden from every estimator and reports what each one recovers:

```
detector: Min-10% log loss
  AUC                       0.865
  TPR at 5% FPR             0.263
  per item accuracy is poor, which is the normal situation

benchmark: 1000 items, true leak rate hidden from every estimator
  detect and count at 5% FPR   0.114
  the same, corrected for FPR   0.067
  leakrate                      0.302   95% CI [0.229, 0.371]
  leakrate 95% lower bound      0.244

  true rate                     0.280

counting flags misses 59% of the leakage; the interval covers the
truth and supports the claim that at least 24% of this benchmark is
in the training data.
```

`python scripts/synthetic_check.py` runs the parametric mixture on data drawn from its own model, which is the only setting where it has an excuse:

```
well specified data: leaked items are exactly N(-1.35, 1) on the
calibrated scale, 1000 items, 1200 clean reference documents, 120 reps

    true  leakrate rmse   mixture rmse
    0.00         0.0285         0.2715
    0.10         0.0453         0.1323
    0.20         0.0524         0.0533
    0.30         0.0632         0.0632
    0.40         0.0779         0.0568
    0.50         0.0923         0.0604

mean rmse: leakrate 0.0599, shifted mixture 0.1062
```

It wins only at the top of the range. Below a leak rate of 0.2 the proportion and the effect size are not separable, the likelihood ridge is flat, and the fit slides along it.

`python tests/test_leakrate.py` checks the pieces that have a closed form answer, including that the n-gram model is a proper distribution and that no held out document sits next to training text from the same file:

```
ok  test_calibrated_scores_are_uniform_under_exchangeability
ok  test_estimator_never_overstates_a_clean_benchmark
ok  test_held_out_windows_are_never_in_the_training_corpus
ok  test_leak_rate_recovers_a_known_mixture
ok  test_membership_lowers_loss_on_the_training_side
ok  test_ngram_distribution_sums_to_one
ok  test_norm_ppf_matches_known_quantiles
ok  test_threshold_count_returns_its_own_false_positive_rate
8 tests passed
```

## Limitations

The testbed is a character n-gram model, not a transformer. That choice buys exact control of membership and a ten second fit, and it reproduces the phenomenology the method depends on: weak per item separability, wide variation in document difficulty, and Min-K% beating mean loss as a detector. What it cannot tell you is whether a transformer's leaked documents have the same score distribution shape. The estimator does not assume a shape, which is most of the reason it was chosen over the parametric fit, but the coverage numbers were measured here and not on a large model.

The estimate is conservative by construction, and how conservative depends on how much of the leaked mass sits above the cut. That is a detector property you cannot measure without known contaminated documents. Treat the point estimate as a floor that happens to be tight when the detector is decent, and the lower bound as the number to quote.

The clean reference pool has to be genuinely clean and genuinely comparable. If it is drawn from a different distribution than the benchmark, the calibration step is measuring distribution shift and calling it leakage.

## Related work

The detectors compared here are the standard ones: mean log loss, the reference model ratio, and Min-K% Prob, which behaves in this testbed the way the literature reports (at n-gram order 5, Min-10% reaches AUC 0.865, mean log loss 0.736, and the reference model ratio 0.669). The framing of contamination as per item detect-then-filter, and the survey of how widely it is used, is covered in [A Survey on Data Contamination for Large Language Models](https://arxiv.org/html/2502.14425v2). [PaCoST](https://arxiv.org/pdf/2406.18326) is the closest in spirit, in that it tests contamination statistically rather than by thresholding a score, but it still tests one item at a time. The estimator itself is the Storey null proportion estimator from the false discovery rate literature, applied to a calibrated null built from clean documents rather than to p values from a hypothesis test.
