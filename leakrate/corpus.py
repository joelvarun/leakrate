"""Build a contamination testbed with exact ground-truth membership.

The corpus is the local Python standard library, read as characters. Files are
split into two disjoint groups: one supplies the documents that the target model
trains on and the benchmark items are drawn from, the other trains a reference
model that has seen neither. Documents are fixed length character windows.

Every window carries a known label:

    TRAIN  window is part of the target model's training corpus (a member)
    HELD   window is withheld from the target model entirely (a non member)
    BUFFER window adjacent to a HELD window, dropped from both roles

The buffer exists so that a non member is never sitting next to a member from
the same file. Without it, a held out window shares long overlapping n grams
with its neighbours and looks like a member for a reason that has nothing to do
with membership.
"""

import glob
import os
import sysconfig

import numpy as np

TRAIN, HELD, BUFFER = 0, 1, 2


def _read_files(max_bytes):
    stdlib = sysconfig.get_paths()["stdlib"]
    paths = sorted(glob.glob(os.path.join(stdlib, "*.py")))
    out, total = [], 0
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
        except OSError:
            continue
        if len(text) < 4096:
            continue
        out.append(text)
        total += len(text)
        if total >= max_bytes:
            break
    if not out:
        raise RuntimeError("no readable standard library sources found")
    return out


def build_charset(texts, vocab_size):
    """Keep the vocab_size - 1 most frequent characters, fold the rest to UNK."""
    counts = {}
    for t in texts:
        for ch in t:
            counts[ch] = counts.get(ch, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    keep = [ch for ch, _ in ranked[: vocab_size - 1]]
    table = np.zeros(0x110000, dtype=np.int8)
    table[:] = vocab_size - 1
    for i, ch in enumerate(keep):
        table[ord(ch)] = i
    return table


def encode(text, table):
    codes = np.frombuffer(text.encode("utf-32-le", "ignore"), dtype=np.uint32)
    return table[codes]


class Testbed:
    """Windowed corpus with membership labels and a disjoint reference corpus."""

    def __init__(self, doc_len=192, vocab_size=64, held_frac=0.18,
                 ref_file_frac=0.25, max_bytes=6_000_000, seed=0):
        rng = np.random.default_rng(seed)
        texts = _read_files(max_bytes)
        table = build_charset(texts, vocab_size)

        order = rng.permutation(len(texts))
        n_ref = max(1, int(round(ref_file_frac * len(texts))))
        ref_ids = set(order[:n_ref].tolist())

        main_docs, ref_chunks = [], []
        for i, text in enumerate(texts):
            arr = encode(text, table)
            n_win = len(arr) // doc_len
            if n_win < 3:
                continue
            windows = arr[: n_win * doc_len].reshape(n_win, doc_len)
            if i in ref_ids:
                ref_chunks.append(windows.reshape(-1))
                continue
            role = np.full(n_win, TRAIN, dtype=np.int8)
            held = rng.random(n_win) < held_frac
            role[held] = HELD
            nb = np.zeros(n_win, dtype=bool)
            nb[1:] |= held[:-1]
            nb[:-1] |= held[1:]
            role[nb & (role == TRAIN)] = BUFFER
            main_docs.append((windows, role, np.full(n_win, i, dtype=np.int32)))

        self.vocab_size = vocab_size
        self.doc_len = doc_len
        self.docs = np.concatenate([w for w, _, _ in main_docs], axis=0)
        self.role = np.concatenate([r for _, r, _ in main_docs], axis=0)
        self.file_id = np.concatenate([f for _, _, f in main_docs], axis=0)
        self.ref_text = np.concatenate(ref_chunks)
        self.train_idx = np.flatnonzero(self.role == TRAIN)
        self.held_idx = np.flatnonzero(self.role == HELD)

    def target_corpus(self, member_idx=None, repeats=1):
        """Training text for the target model: every TRAIN window, in order.

        member_idx windows are appended repeats - 1 extra times, which is how a
        benchmark that has been mirrored across the web actually shows up.
        """
        parts = [self.docs[self.train_idx].reshape(-1)]
        if member_idx is not None and repeats > 1:
            extra = self.docs[member_idx].reshape(-1)
            parts.extend([extra] * (repeats - 1))
        return np.concatenate(parts)
