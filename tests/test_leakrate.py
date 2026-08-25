"""Tests that check the parts with an answer known in closed form."""

import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leakrate.baselines import threshold_count
from leakrate.corpus import BUFFER, HELD, TRAIN, Testbed
from leakrate.estimate import calibrate, estimate, leak_rate, norm_ppf
from leakrate.ngram import NgramLM


def test_norm_ppf_matches_known_quantiles():
    p = np.array([0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999])
    want = np.array([-3.090232, -1.959964, -1.281552, 0.0,
                     1.281552, 1.959964, 3.090232])
    assert np.allclose(norm_ppf(p), want, atol=1e-5)


def test_calibrated_scores_are_uniform_under_exchangeability():
    rng = np.random.default_rng(0)
    clean = rng.gumbel(3.0, 2.0, 4000)
    items = rng.gumbel(3.0, 2.0, 4000)
    u = calibrate(items, clean)
    # Uniform whatever the score distribution was: check the CDF at a few cuts.
    for cut in (0.25, 0.5, 0.75):
        assert abs(np.mean(u <= cut) - cut) < 0.03


def test_leak_rate_recovers_a_known_mixture():
    rng = np.random.default_rng(1)
    for pi in (0.0, 0.2, 0.45):
        n = 20000
        k = int(pi * n)
        # Leaked items land in the bottom decile, clean ones are uniform.
        u = np.concatenate([rng.uniform(0, 0.1, k), rng.uniform(0, 1, n - k)])
        assert abs(leak_rate(u) - pi) < 0.02


def test_estimator_never_overstates_a_clean_benchmark():
    rng = np.random.default_rng(2)
    clean = rng.normal(0, 1, 2000)
    items = rng.normal(0, 1, 2000)
    res = estimate(items, clean, n_boot=200, seed=0)
    assert res["lower_bound"] <= 0.05
    assert res["ci"][0] <= res["rate"] <= res["ci"][1]


def test_threshold_count_returns_its_own_false_positive_rate():
    rng = np.random.default_rng(3)
    clean = rng.normal(0, 1, 20000)
    items = rng.normal(0, 1, 20000)
    assert abs(threshold_count(items, clean, fpr=0.05) - 0.05) < 0.01


def test_ngram_distribution_sums_to_one():
    rng = np.random.default_rng(4)
    V, order = 12, 4
    text = rng.integers(0, V, 30000).astype(np.int8)
    lm = NgramLM(order=order, vocab=V).fit(text)
    context = text[:order - 1]
    total = 0.0
    for w in range(V):
        seq = np.concatenate([context, np.array([w], dtype=np.int8)])
        total += float(np.exp(-lm.token_nll(seq)[0]))
    assert abs(total - 1.0) < 1e-9


def test_held_out_windows_are_never_in_the_training_corpus():
    tb = Testbed(max_bytes=600_000, seed=0)
    assert len(tb.train_idx) > 0 and len(tb.held_idx) > 0
    assert not (set(tb.train_idx.tolist()) & set(tb.held_idx.tolist()))
    role, fid = tb.role, tb.file_id
    for i in np.flatnonzero(role == HELD):
        for j in (i - 1, i + 1):
            if 0 <= j < len(role) and fid[j] == fid[i]:
                assert role[j] in (HELD, BUFFER), "held window adjacent to training"


def test_membership_lowers_loss_on_the_training_side():
    tb = Testbed(max_bytes=900_000, seed=0)
    lm = NgramLM(order=6, vocab=tb.vocab_size).fit(tb.target_corpus())
    seen = lm.doc_nll(tb.docs[tb.train_idx[:150]]).mean()
    unseen = lm.doc_nll(tb.docs[tb.held_idx[:150]]).mean()
    assert seen < unseen


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok  %s" % fn.__name__)
    print("%d tests passed" % len(fns))
