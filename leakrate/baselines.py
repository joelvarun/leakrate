"""The detect-then-count pipeline that contamination work uses today."""

import numpy as np


def threshold_count(item_scores, clean_scores, fpr=0.05):
    """Flag every item whose score falls below a threshold set for a target
    false positive rate on clean data, then report the flagged fraction.

    What this measures is TPR * pi + FPR * (1 - pi), not pi. With a membership
    detector at a realistic operating point the TPR is a small number, so the
    flagged fraction is roughly a fixed fraction of the truth plus a floor, and
    on a perfectly clean benchmark it returns the false positive rate itself.
    """
    thr = np.quantile(clean_scores, fpr)
    return float(np.mean(item_scores <= thr))


def rogan_gladen(item_scores, clean_scores, fpr=0.05, tpr=1.0):
    """Correct the flagged fraction for classifier error.

    The false positive rate is known from the clean reference. The true positive
    rate is not, because measuring it needs documents known to be contaminated.
    Passing tpr=1 is the assumption implied by treating every flag as a
    detection; passing the true value is an oracle, reported to show that the
    counting route is not wrong in principle, only uncomputable in practice.
    """
    q = threshold_count(item_scores, clean_scores, fpr)
    return float(np.clip((q - fpr) / max(tpr - fpr, 1e-6), 0.0, 1.0))
