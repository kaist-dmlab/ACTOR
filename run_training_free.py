"""Zero-shot / TDA-dagger / TDA, each with and without ACTOR, in a single pass.

ACTOR never changes the state of the base method, so all six variants can be
evaluated on the *same* shuffled test stream and the *same* augmented views:

  zeroshot        CLIP zero-shot, unified template "a photo of {}"
  tda_unified     TDA with the unified template                (TDA-dagger)
  tda             TDA with its original per-dataset templates  (TDA)
  <name>+actor    the same base method with ACTOR on top

Image views follow TDA: ImageNet-A/V/R/S use the original view + 63 AugMix
views (the 10% most confident views are averaged), all other datasets use a
single centre-cropped view.

Example:
  python run_training_free.py --dataset dtd --backbone RN50 --seed 1 \
      --data-root /path/to/data --out results/
"""
import argparse
import json
import os
import time

import torch
import yaml
from tqdm import tqdm

import clip
from actor import ACTOR
from tta.common import (UNIFIED_TEMPLATE, set_seed, load_dataset, build_loader,
                        single_view_transform, augmix_transform, gpu_crop_flip_views,
                        text_classifier,
                        entropy, avg_entropy, confident_views)
from tta.tda import TDA

MULTI_VIEW = {"A", "V", "R", "S"}
CONFIG_NAME = {"I": "imagenet", "A": "imagenet_a", "V": "imagenet_v",
               "R": "imagenet_r", "S": "imagenet_s"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True)
    p.add_argument("--backbone", choices=["RN50", "ViT-B/16"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-root", required=True)
    p.add_argument("--config-dir", default=os.path.join(os.path.dirname(__file__), "configs", "tda"))
    p.add_argument("--out", default="results")
    p.add_argument("--gpu-aug", action="store_true",
                   help="original view + 63 GPU random-crop/flip views (TDA-style view selection)")
    # ACTOR hyper-parameters (defaults of Tables 1 and 2)
    p.add_argument("--budget", type=float, default=0.1)
    p.add_argument("--tau-u", type=float, default=0.2)
    p.add_argument("--tau-r", type=float, default=0.85)
    p.add_argument("--min-memory", type=int, default=5)
    p.add_argument("--fallback-topk", type=int, default=5)
    p.add_argument("--latency", type=int, default=1)
    return p.parse_args()


def view_stats(logits):
    """Return (logits, entropy, prob_map, selected view idx) for TDA."""
    if logits.size(0) == 1:
        return logits, entropy(logits), logits.softmax(-1), None
    idx = confident_views(logits)
    sel = logits[idx]
    return sel.mean(0, keepdim=True), avg_entropy(sel), sel.softmax(-1).mean(0, keepdim=True), idx


def main():
    args = parse_args()
    model, _ = clip.load(args.backbone)
    model.eval()
    set_seed(args.seed)  # after model construction, which consumes the RNG

    dataset = load_dataset(args.dataset, args.data_root)
    if args.gpu_aug:
        tfm = single_view_transform()
        gen = torch.Generator(device="cuda")
        gen.manual_seed(args.seed)
    else:
        tfm = augmix_transform() if args.dataset in MULTI_VIEW else single_view_transform()
    loader = build_loader(dataset, tfm, args.seed)
    n, C = len(loader), len(dataset.classnames)
    with open(os.path.join(args.config_dir, CONFIG_NAME.get(args.dataset, args.dataset) + ".yaml")) as f:
        cfg = yaml.safe_load(f)

    W = {"unified": text_classifier(dataset.classnames, UNIFIED_TEMPLATE, model),
         "tda": text_classifier(dataset.classnames, dataset.template, model)}
    bases = {"zeroshot": "unified", "tda_unified": "unified", "tda": "tda"}
    tda = {m: TDA(cfg, C) for m in bases if m.startswith("tda")}
    actor_kw = dict(budget=args.budget, tau_u=args.tau_u, tau_r=args.tau_r,
                    min_memory=args.min_memory, fallback_topk=args.fallback_topk,
                    latency=args.latency)
    actors = {m: ACTOR(n, **actor_kw) for m in bases}
    correct = {k: 0 for m in bases for k in (m, m + "+actor")}

    start = time.time()
    with torch.no_grad():
        for images, target in tqdm(loader, desc=f"{args.dataset}/{args.backbone}/s{args.seed}",
                                   mininterval=30):
            images = torch.cat(images, 0) if isinstance(images, list) else images
            target = int(target)
            images = images.cuda()
            if args.gpu_aug:
                images = gpu_crop_flip_views(images.half(), generator=gen)
            feats = model.encode_image(images)
            feats = feats / feats.norm(dim=-1, keepdim=True)

            for m, tmpl in bases.items():
                all_logits = 100. * feats @ W[tmpl]
                if m == "zeroshot" and args.gpu_aug:
                    # --gpu-aug views are only used by TDA: zero-shot stays on the original view
                    logits, feat = all_logits[:1], feats[:1]
                else:
                    # dataset's standard views (single view, or 10% most confident AugMix views)
                    logits, ent, prob, idx = view_stats(all_logits)
                    feat = feats if idx is None else feats[idx].mean(0, keepdim=True)
                if m != "zeroshot":
                    logits = tda[m].step(feat, logits, ent, float(ent) / torch.log2(torch.tensor(float(C))).item(),
                                         prob, int(logits.argmax(-1)))
                correct[m] += int(int(logits.argmax(-1)) == target)
                correct[m + "+actor"] += int(actors[m].step(logits, feat, target) == target)

    acc = {k: 100. * v / n for k, v in correct.items()}
    result = dict(dataset=args.dataset, backbone=args.backbone, seed=args.seed,
                  num_samples=n, gpu_aug=args.gpu_aug, accuracy=acc,
                  actor_stats={m: a.stats for m, a in actors.items()},
                  actor_args=actor_kw, seconds=time.time() - start)
    print(json.dumps(result, indent=2))
    out_dir = os.path.join(args.out, args.backbone.replace("/", ""), args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"training_free_seed{args.seed}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
