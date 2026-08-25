"""Fit the testbed models once and hand back the three score pools.

Three disjoint pools come out of this, and keeping them disjoint is the whole
experiment:

    member      documents the target model trained on
    nonmember   documents withheld from it, same distribution
    clean       further withheld documents, used only to calibrate the null

The clean pool is the stand in for data published after a model's cutoff. It is
the only extra thing leakrate asks for, and unlike known contaminated examples
it is something an evaluator can actually obtain.
"""

import numpy as np

from .corpus import Testbed
from .detectors import DETECTORS
from .ngram import NgramLM


def build_score_pools(order=5, detector="min_10", pool=1200, seed=0,
                      repeats=1, verbose=True):
    tb = Testbed(seed=seed)
    rng = np.random.default_rng(seed + 101)

    train = rng.permutation(tb.train_idx)
    held = rng.permutation(tb.held_idx)
    if len(held) < 2 * pool or len(train) < pool:
        raise RuntimeError("corpus too small for the requested pool size")
    member_idx = train[:pool]
    nonmember_idx = held[:pool]
    clean_idx = held[pool: 2 * pool]

    target = NgramLM(order, tb.vocab_size).fit(tb.target_corpus(member_idx, repeats))
    ref = NgramLM(order, tb.vocab_size).fit(tb.ref_text)

    fn = DETECTORS[detector]
    out = {}
    for name, idx in (("member", member_idx), ("nonmember", nonmember_idx),
                      ("clean", clean_idx)):
        docs = tb.docs[idx]
        out[name] = fn(target.doc_token_nll(docs), ref.doc_token_nll(docs))
        if verbose:
            print("  scored %-10s %d docs" % (name, len(idx)), flush=True)
    out["order"] = order
    out["detector"] = detector
    out["repeats"] = repeats
    return out


def save_pools(path, pools):
    np.savez(path, member=pools["member"], nonmember=pools["nonmember"],
             clean=pools["clean"], order=pools["order"],
             detector=pools["detector"], repeats=pools["repeats"])
