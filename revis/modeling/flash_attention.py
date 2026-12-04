# FlashAttention-2 for encoder / decoder self-attn.
# Masked decoder attn and the reflector observer still use SDPA / softmax
# because they need a dense mask or attention weights.
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_ENABLED = False
_FLASH_FUNC = None
_TIMM_PATCHED = False
_LOGGED = False


def flash_attn_available() -> bool:
    try:
        from flash_attn import flash_attn_func  # noqa: F401
    except ImportError:
        return False
    return True


def configure_flash_attn(enabled: bool) -> None:
    """Turn FlashAttention on or off for this process. Call before build_model."""
    global _ENABLED, _FLASH_FUNC
    if not enabled:
        _ENABLED = False
        logger.info("FlashAttention disabled")
        return
    try:
        from flash_attn import flash_attn_func
    except ImportError as exc:
        raise ImportError(
            "MODEL.BACKBONE.FLASH_ATTN=True but flash_attn is not installed"
        ) from exc
    _FLASH_FUNC = flash_attn_func
    _ENABLED = True
    print("FlashAttention enabled (flash_attn_func)", flush=True)
    torch.backends.cuda.enable_flash_sdp(True)
    try:
        from timm.layers import set_fused_attn

        set_fused_attn(True)
    except Exception:
        pass
    _patch_timm_attention()
    logger.info("FlashAttention enabled (%s)", getattr(flash_attn_func, "__module__", "flash_attn"))


def _can_use_flash(
    query: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
) -> bool:
    if not _ENABLED or _FLASH_FUNC is None:
        return False
    if attn_mask is not None:
        return False
    if not query.is_cuda:
        return False
    if query.dtype not in (torch.float16, torch.bfloat16):
        return False
    head_dim = query.shape[-1]
    if head_dim > 256 or head_dim % 8 != 0:
        return False
    if dropout_p < 0:
        return False
    return True


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
):
    """q/k/v are [B, H, S, D]. Uses flash_attn_func when legal, else SDPA."""
    global _LOGGED
    if _can_use_flash(query, attn_mask, dropout_p):
        if not _LOGGED:
            print(
                f"using flash_attn_func dtype={query.dtype} shape={tuple(query.shape)}",
                flush=True,
            )
            _LOGGED = True
        out = _FLASH_FUNC(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            dropout_p=dropout_p,
            causal=False,
        )
        return out.transpose(1, 2)
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
    )


def _patch_timm_attention() -> None:
    global _TIMM_PATCHED
    if _TIMM_PATCHED:
        return
    try:
        from timm.layers.attention import Attention
    except ImportError:
        return

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        dropout_p = self.attn_drop.p if self.training else 0.0
        x = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    Attention.forward = forward
    _TIMM_PATCHED = True
