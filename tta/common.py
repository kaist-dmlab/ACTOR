"""Shared helpers: seeding, data loading, zero-shot classifiers, view selection."""
import math
import random

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

import clip
from datasets import build_dataset
from datasets.utils import build_data_loader, AugMixAugmenter

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

OOD_DATASETS = ["I", "A", "V", "R", "S"]
CD_DATASETS = ["fgvc", "caltech101", "stanford_cars", "dtd", "eurosat",
               "oxford_flowers", "food101", "oxford_pets", "sun397", "ucf101"]
_LONG_NAME = {"I": "imagenet", "A": "imagenet-a", "V": "imagenet-v",
              "R": "imagenet-r", "S": "imagenet-s"}

# The "unified" prompt shared by Zero-shot, TDA-dagger, TPT and C-TPT
# (TPT initialises its learnable context from "a photo of").
UNIFIED_TEMPLATE = ["a photo of {}"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(name, root):
    return build_dataset(_LONG_NAME.get(name, name), root)


def single_view_transform(n_px=224):
    return T.Compose([T.Resize(n_px, interpolation=BICUBIC), T.CenterCrop(n_px),
                      lambda im: im.convert("RGB"), T.ToTensor(),
                      T.Normalize(CLIP_MEAN, CLIP_STD)])


def gpu_crop_flip_views(img, n_views=63, scale=(0.5, 1.0), generator=None):
    """Original view + `n_views` random-resized-crop / horizontal-flip views,
    generated on the GPU from a single normalised (1,3,H,W) image.

    This is the `--gpu-aug` path of the original ACTOR/TDA code, which was used
    for the ViT-B/16 ImageNet training-free rows of Table 1.
    """
    import torch.nn.functional as F
    _, _, H, W = img.shape
    dev = img.device
    views = [img]
    for _ in range(n_views):
        area = (scale[0] + (scale[1] - scale[0]) *
                torch.rand(1, generator=generator, device=dev).item()) * H * W
        logr = torch.empty(1, device=dev).uniform_(-0.2877, 0.2877, generator=generator)
        ar = float(torch.exp(logr))  # aspect ratio in [3/4, 4/3]
        w = min(max(int(round((area * ar) ** 0.5)), 1), W)
        h = min(max(int(round((area / ar) ** 0.5)), 1), H)
        top = int(torch.randint(0, H - h + 1, (1,), generator=generator, device=dev))
        left = int(torch.randint(0, W - w + 1, (1,), generator=generator, device=dev))
        v = F.interpolate(img[:, :, top:top + h, left:left + w], size=(H, W),
                          mode="bicubic", align_corners=False)
        if torch.rand(1, generator=generator, device=dev).item() < 0.5:
            v = torch.flip(v, dims=[3])
        views.append(v)
    return torch.cat(views, 0)


def augmix_transform(n_views=63, augmix=True, n_px=224):
    """Original view + `n_views` augmented views (TPT / TDA protocol)."""
    base = T.Compose([T.Resize(n_px, interpolation=BICUBIC), T.CenterCrop(n_px)])
    pre = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
    return AugMixAugmenter(base, pre, n_views=n_views, augmix=augmix)


def build_loader(dataset, tfm, seed):
    """Batch-size-1 shuffled stream; the order is controlled by the torch seed and the
    random views of each sample by (seed, sample index)."""
    return build_data_loader(data_source=dataset.test, batch_size=1, is_train=False,
                             tfm=tfm, shuffle=True, aug_seed=seed)


@torch.no_grad()
def text_classifier(classnames, templates, clip_model):
    """(d, C) matrix of L2-normalised (template-ensembled) class embeddings."""
    weights = []
    for name in classnames:
        texts = clip.tokenize([t.format(name.replace("_", " ")) for t in templates]).cuda()
        emb = clip_model.encode_text(texts)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.mean(0)
        weights.append(emb / emb.norm())
    return torch.stack(weights, dim=1)


def entropy(logits):
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


def avg_entropy(logits):
    """Entropy of the averaged probability over views (TPT marginal entropy)."""
    logp = logits - logits.logsumexp(dim=-1, keepdim=True)
    avg = logp.logsumexp(dim=0) - math.log(logp.shape[0])
    avg = torch.clamp(avg, min=torch.finfo(avg.dtype).min)
    return -(avg * avg.exp()).sum(-1)


def confident_views(logits, ratio=0.1):
    """Indices of the `ratio` lowest-entropy views."""
    k = max(1, int(logits.size(0) * ratio))
    return torch.argsort(entropy(logits), descending=False)[:k]
