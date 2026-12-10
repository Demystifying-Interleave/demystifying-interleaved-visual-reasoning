"""
Drop-in replacement for flash_attn when it's not available.
Uses PyTorch's native scaled_dot_product_attention (SDPA).
Handles GQA (grouped query attention) where num_q_heads != num_kv_heads.
"""
import torch
import torch.nn.functional as F


def flash_attn_varlen_func(
    q, k, v,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    **kwargs,
):
    """
    Emulate flash_attn_varlen_func using PyTorch SDPA.
    q: (total_q_tokens, num_q_heads, head_dim)
    k: (total_k_tokens, num_kv_heads, head_dim)
    v: (total_k_tokens, num_kv_heads, head_dim)
    cu_seqlens_q/k: cumulative sequence lengths (batch_size + 1,)
    """
    batch_size = len(cu_seqlens_q) - 1
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    head_dim = q.shape[-1]

    if softmax_scale is None:
        softmax_scale = head_dim ** -0.5

    # GQA: repeat k/v heads to match q heads
    num_groups = num_q_heads // num_kv_heads

    outputs = []
    for i in range(batch_size):
        q_start, q_end = cu_seqlens_q[i].item(), cu_seqlens_q[i + 1].item()
        k_start, k_end = cu_seqlens_k[i].item(), cu_seqlens_k[i + 1].item()

        # (Sq, Hq, D) -> (1, Hq, Sq, D)
        qi = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
        # (Sk, Hkv, D) -> (1, Hkv, Sk, D)
        ki = k[k_start:k_end].transpose(0, 1).unsqueeze(0)
        vi = v[k_start:k_end].transpose(0, 1).unsqueeze(0)

        # Expand kv heads for GQA: (1, Hkv, Sk, D) -> (1, Hq, Sk, D)
        if num_groups > 1:
            ki = ki.repeat_interleave(num_groups, dim=1)
            vi = vi.repeat_interleave(num_groups, dim=1)

        orig_dtype = qi.dtype
        oi = F.scaled_dot_product_attention(
            qi.to(torch.float32), ki.to(torch.float32), vi.to(torch.float32),
            dropout_p=dropout_p if torch.is_grad_enabled() else 0.0,
            is_causal=causal,
            scale=softmax_scale,
        ).to(orig_dtype)
        outputs.append(oi.squeeze(0).transpose(0, 1))  # (Sq, Hq, D)

    return torch.cat(outputs, dim=0)
