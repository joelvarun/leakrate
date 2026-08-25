"""Membership scores. Lower score means the document looks more like a member."""

import numpy as np


def mean_nll(target_tok, ref_tok=None):
    """Average log loss, the oldest membership score there is."""
    s = target_tok.mean(1)
    return s if ref_tok is None else s - ref_tok.mean(1)


def min_k_nll(target_tok, k=10, ref_tok=None):
    """Min-K% Prob: average log loss over the k percent most surprising tokens.

    A document the model has seen tends to have no badly surprising tokens left,
    so the upper tail of its per token loss moves more than its mean does.
    """
    x = target_tok if ref_tok is None else target_tok - ref_tok
    n = max(1, int(round(x.shape[1] * k / 100.0)))
    return np.sort(x, axis=1)[:, -n:].mean(1)


DETECTORS = {
    "mean_nll": lambda t, r: mean_nll(t),
    "ref_ratio": lambda t, r: mean_nll(t, r),
    "min_10": lambda t, r: min_k_nll(t, 10),
    "min_20": lambda t, r: min_k_nll(t, 20),
    "min_10_ref": lambda t, r: min_k_nll(t, 10, r),
}


def auc(member_scores, nonmember_scores):
    """P(member score < non member score), the usual detector quality number."""
    x = np.concatenate([member_scores, nonmember_scores])
    n1, n0 = len(member_scores), len(nonmember_scores)
    ranks = np.argsort(np.argsort(-x)) + 1.0
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
