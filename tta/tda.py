"""TDA: Training-free Dynamic Adapter (Karmanov et al., CVPR 2024).

Positive / negative key-value caches built from the test stream with
pseudo-labels.  Adapted from the official implementation
(https://github.com/kdiAAA/TDA).
"""
import operator

import torch
import torch.nn.functional as F


def _update_cache(cache, pred, item, shot_capacity):
    """Keep at most `shot_capacity` lowest-entropy entries per class."""
    if pred in cache:
        if len(cache[pred]) < shot_capacity:
            cache[pred].append(item)
        elif item[1] < cache[pred][-1][1]:
            cache[pred][-1] = item
        cache[pred] = sorted(cache[pred], key=operator.itemgetter(1))
    else:
        cache[pred] = [item]


def _cache_logits(feat, cache, alpha, beta, num_classes, neg_mask=None):
    keys, values = [], []
    for c in sorted(cache.keys()):
        for item in cache[c]:
            keys.append(item[0])
            values.append(item[2] if neg_mask else c)
    keys = torch.cat(keys, dim=0).t()
    if neg_mask:
        values = torch.cat(values, dim=0)
        values = ((values > neg_mask[0]) & (values < neg_mask[1])).half()
    else:
        values = F.one_hot(torch.tensor(values, dtype=torch.int64),
                           num_classes=num_classes).cuda().half()
    affinity = feat @ keys
    return alpha * ((-1) * (beta - beta * affinity)).exp() @ values


class TDA:
    """Stateful TDA adapter; call :meth:`step` once per test sample."""

    def __init__(self, cfg, num_classes):
        self.num_classes = num_classes
        self.pos_cfg, self.neg_cfg = cfg["positive"], cfg["negative"]
        self.pos_cache, self.neg_cache = {}, {}

    @torch.no_grad()
    def step(self, feat, clip_logits, entropy, norm_entropy, prob_map, pred):
        """Return TDA-adapted logits for the current sample.

        Args:
            feat:         (1, d) normalised image feature.
            clip_logits:  (1, C) zero-shot CLIP logits.
            entropy:      (1,) entropy of the zero-shot prediction (cache key).
            norm_entropy: float, entropy / log2(C) (negative-cache gate).
            prob_map:     (1, C) zero-shot class probabilities.
            pred:         int, zero-shot pseudo-label.
        """
        pos, neg = self.pos_cfg, self.neg_cfg
        if pos["enabled"]:
            _update_cache(self.pos_cache, pred, [feat, entropy], pos["shot_capacity"])
        ent_lo, ent_hi = neg["entropy_threshold"]["lower"], neg["entropy_threshold"]["upper"]
        if neg["enabled"] and ent_lo < norm_entropy < ent_hi:
            _update_cache(self.neg_cache, pred, [feat, entropy, prob_map], neg["shot_capacity"])

        logits = clip_logits.clone()
        if pos["enabled"] and self.pos_cache:
            logits += _cache_logits(feat, self.pos_cache, pos["alpha"], pos["beta"], self.num_classes)
        if neg["enabled"] and self.neg_cache:
            mask = (neg["mask_threshold"]["lower"], neg["mask_threshold"]["upper"])
            logits -= _cache_logits(feat, self.neg_cache, neg["alpha"], neg["beta"],
                                    self.num_classes, mask)
        return logits
