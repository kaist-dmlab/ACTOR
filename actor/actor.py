"""ACTOR: ACTive VLM-TTA for Online Retrieval.

ACTOR is a training-free, plug-in module that sits on top of *any* VLM
test-time adaptation (TTA) method.  For every test sample it receives the base
method's prediction (logits) and an image embedding, and decides whether to

  1. keep the base prediction            (confident sample),
  2. correct it from labeled memory      (retrieval-augmented correction),
  3. query a human label for the sample  (while the budget lasts), or
  4. apply the Top-K fallback correction (after the budget is exhausted).

ACTOR never modifies the VLM or the internal state of the base TTA method, so
the base method and "base + ACTOR" can be evaluated on exactly the same stream
in a single pass.
"""
from collections import deque
import math

import torch
import torch.nn.functional as F


def normalized_entropy(logits):
    """Prediction entropy, normalised by log2(#classes).

    The entropy itself uses the natural log; the normaliser log2|C| follows the
    original implementation and is what the threshold ``tau_u`` is defined on.
    """
    ent = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
    return float(ent) / math.log2(logits.size(-1))


class ACTOR:
    """Online retrieval-augmented correction with a human-labeling budget.

    Args:
        num_samples:   length of the test stream (to convert the budget ratio).
        budget:        labeling budget as a fraction of the stream (default 10%).
        tau_u:         uncertainty threshold on the normalised entropy.
        tau_r:         reliability threshold (mean cosine sim. of R and V).
        min_memory:    minimum labeled memory size N before retrieval is used.
        fallback_topk: K for the Top-K plausibility check after budget exhaustion.
        latency:       annotation latency Delta_t in samples (1 = the label of
                       sample t is available from sample t+1 on).
    """

    def __init__(self, num_samples, budget=0.1, tau_u=0.2, tau_r=0.85,
                 min_memory=5, fallback_topk=5, latency=1):
        assert latency >= 1, "future-only protocol: latency must be >= 1"
        self.max_queries = int(budget * num_samples)
        self.tau_u, self.tau_r = tau_u, tau_r
        self.min_memory, self.fallback_topk = min_memory, fallback_topk
        self.latency = latency

        self.mem_feats = None          # (M, d) L2-normalised keys
        self.mem_labels = []           # M labels
        self.pending = deque()         # (release_step, feat, label)
        self.num_queries = 0
        self.t = 0
        self.stats = dict(certain=0, corrected=0, queried=0, fallback=0, kept=0)

    # ------------------------------------------------------------------ memory
    def _release_annotations(self):
        while self.pending and self.pending[0][0] <= self.t:
            _, feat, label = self.pending.popleft()
            self.mem_feats = feat if self.mem_feats is None else torch.cat([self.mem_feats, feat])
            self.mem_labels.append(label)

    def _query(self, feat, label):
        self.num_queries += 1
        self.pending.append((self.t + self.latency, feat, label))

    @property
    def memory_size(self):
        return len(self.mem_labels)

    # -------------------------------------------------------------- retrieval
    def _retrieve(self, feat, k):
        sim = (feat @ self.mem_feats.t()).squeeze(0)
        return torch.topk(sim, min(k, sim.numel()))

    def _consistent_and_reliable(self, feat):
        """Referrer/Verifier check: Cons(x|R,V) * Rel(x|R,V) > tau_r."""
        vals, idx = self._retrieve(feat, 2)
        labels = [self.mem_labels[int(i)] for i in idx]
        referrer = labels[0]
        consistent = all(l == referrer for l in labels)
        reliability = float(vals.mean())
        return consistent and reliability > self.tau_r, referrer

    # ------------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, logits, feat, label):
        """Process one test sample.

        Args:
            logits: (1, C) base-TTA logits (or log-probabilities) for x_t.
            feat:   (1, d) image embedding of x_t used for retrieval.
            label:  ground-truth label; only revealed to ACTOR when it is queried.
        Returns:
            int: ACTOR's final prediction for x_t (emitted before any annotation).
        """
        self._release_annotations()
        feat = F.normalize(feat.float(), dim=-1)
        logits = logits.float()
        pred = int(logits.argmax(-1))
        self.t += 1

        if normalized_entropy(logits) <= self.tau_u:            # certain sample
            self.stats["certain"] += 1
            return pred

        if self.memory_size >= self.min_memory:                  # correction
            ok, referrer = self._consistent_and_reliable(feat)
            if ok:
                self.stats["corrected"] += 1
                return referrer

        if self.num_queries < self.max_queries:                  # query a label
            self._query(feat, int(label))
            self.stats["queried"] += 1
            return pred

        if self.memory_size > 0:                                 # budget exhausted
            _, idx = self._retrieve(feat, 1)
            referrer = self.mem_labels[int(idx[0])]
            topk = torch.topk(logits.squeeze(0), self.fallback_topk).indices.tolist()
            if referrer in topk:
                self.stats["fallback"] += 1
                return referrer

        self.stats["kept"] += 1
        return pred
