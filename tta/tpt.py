"""TPT (Shu et al., NeurIPS 2022) and C-TPT (Yoon et al., ICLR 2024).

A learnable text context (initialised from "a photo of") is tuned for one
step on every test sample by minimising the marginal entropy of the 10% most
confident augmented views.  C-TPT additionally maximises the dispersion of the
class text features (ATFD) with weight `lambda_term`.  The context is reset
before every sample.  Adapted from https://github.com/azshue/TPT and
https://github.com/hee-suk-yoon/C-TPT.
"""
from copy import deepcopy

import torch
import torch.nn as nn
import torch.utils.checkpoint

import clip
from clip.simple_tokenizer import SimpleTokenizer
from tta.common import avg_entropy, confident_views

_tokenizer = SimpleTokenizer()


class TextEncoder(nn.Module):
    """CLIP text tower applied to prompt embeddings.

    With ``checkpoint=True`` the residual blocks are gradient-checkpointed while
    tuning; the result is unchanged but memory drops enough to tune 1000-class
    prompts (ImageNet) with ViT-B/16 on a 24GB GPU.
    """

    def __init__(self, clip_model, checkpoint=False):
        super().__init__()
        self.checkpoint = checkpoint
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        # The text transformer is causal, so the EOS feature does not depend on the
        # padding after it: run only up to the longest prompt (identical output, but
        # several times faster than the full 77-token context).
        n = int(tokenized_prompts.argmax(dim=-1).max()) + 1
        x = (prompts[:, :n] + self.positional_embedding[:n].type(self.dtype)).permute(1, 0, 2)
        for block in self.transformer.resblocks:
            if self.checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(_block, block, x)
            else:
                x = _block(block, x)
        x = self.ln_final(x.permute(1, 0, 2)).type(self.dtype)
        return x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection


def _block(block, x):
    """``ResidualAttentionBlock.forward`` with the causal mask cropped to ``len(x)``."""
    n = x.shape[0]
    h = block.ln_1(x)
    mask = block.attn_mask[:n, :n].to(dtype=h.dtype, device=h.device)
    x = x + block.attn(h, h, h, need_weights=False, attn_mask=mask)[0]
    return x + block.mlp(block.ln_2(x))


class PromptLearner(nn.Module):
    """CoOp-style context "[ctx_1 .. ctx_n] {classname}." with the context at the front."""

    def __init__(self, clip_model, classnames, ctx_init="a photo of"):
        super().__init__()
        dtype, device = clip_model.dtype, clip_model.visual.conv1.weight.device
        n_ctx = len(ctx_init.split(" "))
        with torch.no_grad():
            emb = clip_model.token_embedding(clip.tokenize(ctx_init).to(device)).type(dtype)
        ctx = emb[0, 1:1 + n_ctx, :]
        self.ctx_init_state = ctx.detach().clone()
        self.ctx = nn.Parameter(ctx)

        names = [n.replace("_", " ") for n in classnames]
        prompts = [f"{ctx_init} {n}." for n in names]
        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            emb = clip_model.token_embedding(self.tokenized_prompts).type(dtype)
        self.register_buffer("token_prefix", emb[:, :1, :])            # SOS
        self.register_buffer("token_suffix", emb[:, 1 + n_ctx:, :])    # CLS, EOS
        self.n_cls = len(classnames)

    def reset(self):
        self.ctx.data.copy_(self.ctx_init_state)

    def forward(self):
        ctx = self.ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        return torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)


class ClipTestTimeTuning(nn.Module):
    def __init__(self, clip_model, classnames, ctx_init="a photo of"):
        super().__init__()
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model, checkpoint=len(classnames) > 400)
        self.logit_scale = clip_model.logit_scale.data
        self.prompt_learner = PromptLearner(clip_model, classnames, ctx_init)
        self.text_dispersion = None  # ATFD of the last forward (used by C-TPT)

    @property
    def dtype(self):
        return self.image_encoder.conv1.weight.dtype

    def text_features(self):
        t = self.text_encoder(self.prompt_learner(), self.prompt_learner.tokenized_prompts)
        return t / t.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_image(self, image):
        return self.image_encoder(image.type(self.dtype))

    def forward(self, image_features):
        """Logits for (un-normalised) image features from ``encode_image``."""
        txt = self.text_features()
        img = image_features / image_features.norm(dim=-1, keepdim=True)
        # average text feature dispersion (C-TPT)
        self.text_dispersion = torch.linalg.norm(txt - txt.mean(0), dim=-1).mean()
        return self.logit_scale.exp() * img @ txt.t()


class TPT:
    """Per-sample test-time prompt tuning; ``lambda_term > 0`` gives C-TPT."""

    def __init__(self, clip_model, classnames, lr=5e-3, steps=1, selection_p=0.1,
                 lambda_term=0.0, ctx_init="a photo of"):
        self.model = ClipTestTimeTuning(clip_model, classnames, ctx_init).cuda()
        for name, p in self.model.named_parameters():
            p.requires_grad_("prompt_learner" in name)
        self.optimizer = torch.optim.AdamW([self.model.prompt_learner.ctx], lr)
        self.optim_state = deepcopy(self.optimizer.state_dict())
        self.scaler = torch.cuda.amp.GradScaler(init_scale=1000)
        self.steps, self.selection_p, self.lambda_term = steps, selection_p, lambda_term

    def step(self, images):
        """Tune on the views of one sample, then predict its original view.

        Args:
            images: (1 + n_views, 3, H, W); index 0 is the un-augmented view.
        Returns:
            logits (1, C) for the original view and the retrieval feature
            (1, d): the mean image embedding of the selected confident views.
        """
        with torch.no_grad():
            self.model.prompt_learner.reset()
        self.optimizer.load_state_dict(self.optim_state)

        # the image encoder is frozen: encode the views once and reuse the features
        with torch.cuda.amp.autocast():
            img = self.model.encode_image(images)
        selected = None
        for _ in range(self.steps):
            with torch.cuda.amp.autocast():
                out = self.model(img)
                if selected is None:
                    selected = confident_views(out, self.selection_p)
                loss = avg_entropy(out[selected])
                if self.lambda_term > 0:
                    loss = loss - self.lambda_term * self.model.text_dispersion
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        with torch.no_grad(), torch.cuda.amp.autocast():
            logits = self.model(img[:1])
            feat = img[selected].mean(0, keepdim=True)
        return logits.float(), feat.float()
