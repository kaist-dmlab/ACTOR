"""TPT / C-TPT with and without ACTOR, evaluated in a single pass.

The prompt is reset before every sample, so ACTOR (which only post-processes
predictions) does not influence TPT; "tpt" and "tpt+actor" share the same
stream, augmented views and tuned prompts.

Settings follow the official TPT / C-TPT scripts: the original view + 63
AugMix views; C-TPT lambda=20 on ImageNet and its variants and lambda=50 on
the cross-domain datasets. The initial context is "a photo of a", except for
RN50 on the cross-domain datasets, which uses "a photo of".

Example:
  python run_tpt.py --dataset dtd --backbone RN50 --seed 1 --data-root /path/to/data
  python run_tpt.py --dataset dtd --backbone RN50 --seed 1 --data-root /path/to/data --ctpt
"""
import argparse
import json
import os
import time

import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm

import clip
from actor import ACTOR
from tta.common import set_seed, load_dataset, build_loader, augmix_transform, OOD_DATASETS
from tta.tpt import TPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True)
    p.add_argument("--backbone", choices=["RN50", "ViT-B/16"], required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--ctpt", action="store_true", help="C-TPT instead of TPT")
    p.add_argument("--lambda-term", type=float, default=None,
                   help="C-TPT weight (default: 20 on ImageNet & variants, 50 otherwise)")
    p.add_argument("--ctx-init", default=None,
                   help="initial context (default: 'a photo of' for RN50 on cross-domain "
                        "datasets, 'a photo of a' otherwise)")
    p.add_argument("--tag", default=None, help="name of the result file (default: tpt / ctpt)")
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--n-views", type=int, default=63)
    # ACTOR hyper-parameters (defaults of Tables 1 and 2)
    p.add_argument("--budget", type=float, default=0.1)
    p.add_argument("--tau-u", type=float, default=0.2)
    p.add_argument("--tau-r", type=float, default=0.85)
    p.add_argument("--min-memory", type=int, default=5)
    p.add_argument("--fallback-topk", type=int, default=5)
    p.add_argument("--latency", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    name = "ctpt" if args.ctpt else "tpt"
    # settings of the official TPT / C-TPT scripts
    ood = args.dataset in OOD_DATASETS
    if args.ctx_init is None:
        args.ctx_init = "a photo of" if (args.backbone == "RN50" and not ood) else "a photo of a"
    if args.lambda_term is None:
        args.lambda_term = 20.0 if ood else 50.0
    clip_model, _ = clip.load(args.backbone)
    clip_model.float()  # as in TPT/C-TPT: fp32 weights + autocast (GradScaler needs fp32 params)
    set_seed(args.seed)
    cudnn.benchmark = True

    dataset = load_dataset(args.dataset, args.data_root)
    tfm = augmix_transform(n_views=args.n_views, augmix=True)  # TPT "--I_augmix" on ImageNet sets
    loader = build_loader(dataset, tfm, args.seed)
    n = len(loader)

    tpt = TPT(clip_model, dataset.classnames, lr=args.lr, ctx_init=args.ctx_init,
              lambda_term=args.lambda_term if args.ctpt else 0.0)
    actor_kw = dict(budget=args.budget, tau_u=args.tau_u, tau_r=args.tau_r,
                    min_memory=args.min_memory, fallback_topk=args.fallback_topk,
                    latency=args.latency)
    actor = ACTOR(n, **actor_kw)
    correct = {name: 0, name + "+actor": 0}

    start = time.time()
    for images, target in tqdm(loader, desc=f"{name}/{args.dataset}/{args.backbone}/s{args.seed}",
                               mininterval=60):
        images = torch.cat(images, 0).cuda(non_blocking=True)
        target = int(target)
        logits, feat = tpt.step(images)
        correct[name] += int(int(logits.argmax(-1)) == target)
        correct[name + "+actor"] += int(actor.step(logits, feat, target) == target)

    acc = {k: 100. * v / n for k, v in correct.items()}
    result = dict(dataset=args.dataset, backbone=args.backbone, seed=args.seed, method=name,
                  num_samples=n, accuracy=acc, actor_stats={name: actor.stats},
                  actor_args=actor_kw, ctx_init=args.ctx_init,
                  lambda_term=args.lambda_term if args.ctpt else 0.0, seconds=time.time() - start)
    print(json.dumps(result, indent=2))
    out_dir = os.path.join(args.out, args.backbone.replace("/", ""), args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.tag or name}_seed{args.seed}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
