"""Vectorised character n-gram language model with Witten-Bell interpolation.

The testbed needs a model whose training set is known exactly, that can be fit
and scored in seconds, and that memorises a single document only weakly. A
smoothed n-gram model over a few million characters does all three: one 192
character window contributes about 190 counts to a table holding millions, so
its own log likelihood moves by a small but real amount. That is the same
regime as a benchmark item inside a pretraining corpus, and it is the regime
that makes membership inference hard.

Contexts are packed into int64 codes. With code = sum_j sym[i-j] * V**(j-1) the
nearest symbol carries the lowest weight, so the code for a shorter context is
just the code modulo V**(k-1) and every order shares one computation.
"""

import numpy as np


def _context_codes(arr, m, vocab):
    """Codes for the m symbols preceding each position, aligned to arr[m:]."""
    n = len(arr) - m
    codes = np.zeros(n, dtype=np.int64)
    for j in range(1, m + 1):
        codes += arr[m - j: m - j + n].astype(np.int64) * (vocab ** (j - 1))
    return codes


class NgramLM:
    def __init__(self, order=6, vocab=64):
        self.order = order
        self.vocab = vocab
        self.tables = []

    def fit(self, arr):
        V, m = self.vocab, self.order - 1
        ctx_full = _context_codes(arr, m, V)
        nxt = arr[m:].astype(np.int64)
        self.tables = []
        for k in range(1, self.order + 1):
            ctx = ctx_full % (V ** (k - 1)) if k > 1 else np.zeros_like(ctx_full)
            keys = np.sort(ctx * V + nxt)
            uk, cnt = np.unique(keys, return_counts=True)
            uctx, first = np.unique(uk // V, return_index=True)
            distinct = np.diff(np.append(first, len(uk)))
            total = np.add.reduceat(cnt, first)
            self.tables.append((uk, cnt.astype(np.float64), uctx,
                                total.astype(np.float64), distinct.astype(np.float64)))
        return self

    @staticmethod
    def _lookup(sorted_keys, values, query):
        idx = np.searchsorted(sorted_keys, query)
        idx_clipped = np.minimum(idx, len(sorted_keys) - 1)
        hit = sorted_keys[idx_clipped] == query
        return np.where(hit, values[idx_clipped], 0.0)

    def token_nll(self, arr):
        """Natural log loss per position, for positions order-1 onward."""
        V, m = self.vocab, self.order - 1
        ctx_full = _context_codes(arr, m, V)
        nxt = arr[m:].astype(np.int64)
        p = np.full(len(nxt), 1.0 / V)
        for k in range(1, self.order + 1):
            uk, cnt, uctx, total, distinct = self.tables[k - 1]
            ctx = ctx_full % (V ** (k - 1)) if k > 1 else np.zeros_like(ctx_full)
            c = self._lookup(uk, cnt, ctx * V + nxt)
            tot = self._lookup(uctx, total, ctx)
            dis = self._lookup(uctx, distinct, ctx)
            denom = tot + dis
            p = np.where(denom > 0, (c + dis * p) / np.maximum(denom, 1e-12), p)
        return -np.log(np.maximum(p, 1e-300))

    def doc_nll(self, docs):
        """Mean log loss per document for a (n_docs, doc_len) integer matrix."""
        m = self.order - 1
        out = np.empty(len(docs))
        for i, d in enumerate(docs):
            out[i] = self.token_nll(d).mean()
        return out

    def doc_token_nll(self, docs):
        """Per-token log loss, shape (n_docs, doc_len - order + 1)."""
        return np.stack([self.token_nll(d) for d in docs])
