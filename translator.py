"""The translator: the only part of the system that learns.

It reads every hidden state the sender produced for a text and squeezes them
into a fixed number of message vectors ("slots"). Each slot is mapped into the
receiver's input-embedding space, so the receiver takes the message in the
same way it takes word embeddings, but no word is ever produced in between.
"""

import torch
import torch.nn.functional as F
from torch import nn


def source_norm(dim: int) -> nn.LayerNorm:
    """Parameter-free LayerNorm for the sender's states.

    The sender is frozen, so its states need no gradient, and the Linear that follows can
    absorb any scale and shift. With learnable weights here, the Apple-GPU backward kernel
    returned NaN or garbage gradients for those weights on Qwen's states (which contain a
    few huge values), sporadically breaking training and inflating the clipped grad norm.
    """
    return nn.LayerNorm(dim, elementwise_affine=False)


class SlotBlock(nn.Module):
    """Slots read the sender's states, exchange information with each other, then pass an MLP."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_slots = nn.LayerNorm(width)
        self.norm_src = nn.LayerNorm(width)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mix = nn.LayerNorm(width)
        self.mix = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, slots, src, src_pad):
        q, kv = self.norm_slots(slots), self.norm_src(src)
        slots = slots + self.read(q, kv, kv, key_padding_mask=src_pad, need_weights=False)[0]
        h = self.norm_mix(slots)
        slots = slots + self.mix(h, h, h, need_weights=False)[0]
        return slots + self.mlp(self.norm_mlp(slots))


class Translator(nn.Module):
    def __init__(self, src_dim: int, tgt_dim: int, slots: int = 16, width: int = 512,
                 depth: int = 2, heads: int = 8, tgt_norm: float = 1.0):
        super().__init__()
        self.config = dict(kind="slots", src_dim=src_dim, tgt_dim=tgt_dim, slots=slots, width=width,
                           depth=depth, heads=heads, tgt_norm=tgt_norm)
        self.inp = nn.Sequential(source_norm(src_dim), nn.Linear(src_dim, width))
        self.slots = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.blocks = nn.ModuleList(SlotBlock(width, heads) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, tgt_dim))
        self.tgt_norm = tgt_norm

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor):
        """src: [batch, tokens, src_dim] sender states; src_mask: [batch, tokens], 1 = real token.

        Returns ([batch, slots, tgt_dim] message vectors, [batch, slots] mask of real vectors).
        Each vector is scaled to the norm of a typical receiver word embedding, so the
        message looks like input the receiver already knows how to read.
        """
        src = self.inp(src)
        pad = src_mask == 0
        slots = self.slots.unsqueeze(0).expand(src.shape[0], -1, -1)
        for block in self.blocks:
            slots = block(slots, src, pad)
        msg = F.normalize(self.out(slots), dim=-1) * self.tgt_norm
        return msg, torch.ones(msg.shape[:2], dtype=torch.long, device=msg.device)


class SelfBlock(nn.Module):
    """Pre-norm self-attention plus MLP over the sender's token sequence."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attn = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, pad):
        h = self.norm_attn(x)
        x = x + self.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class TokenTranslator(nn.Module):
    """No compression: one message vector per sender token.

    A diagnostic counterpart to Translator. The message is as long as the text, so if
    names and numbers get through here but not through 16 slots, compression is what
    loses them; if they fail here too, the cross-model mapping itself is the problem.
    """

    def __init__(self, src_dim: int, tgt_dim: int, width: int = 512, depth: int = 2,
                 heads: int = 8, tgt_norm: float = 1.0):
        super().__init__()
        self.config = dict(kind="per_token", src_dim=src_dim, tgt_dim=tgt_dim, width=width,
                           depth=depth, heads=heads, tgt_norm=tgt_norm)
        self.inp = nn.Sequential(source_norm(src_dim), nn.Linear(src_dim, width))
        self.blocks = nn.ModuleList(SelfBlock(width, heads) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, tgt_dim))
        self.tgt_norm = tgt_norm

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor):
        x = self.inp(src)
        pad = src_mask == 0
        for block in self.blocks:
            x = block(x, pad)
        return F.normalize(self.out(x), dim=-1) * self.tgt_norm, src_mask
