import os
import math
import torch
import torch.nn.functional as F
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import cm

from tqdm import tqdm
from typing import List
from einops import reduce

_CALL_IDX = 0

def build_attention_weight(
    q: torch.Tensor, 
    k: torch.Tensor, 
    head_idx: int = 0, 
    do_downsample: bool = True,
    block_size: int = 128,
    causal: bool = True,
) -> torch.Tensor:
    bsz, num_q_head, q_len, head_dim = q.shape
    bsz, num_kv_head, k_len, head_dim = k.shape
    scale = head_dim ** -0.5

    assert bsz == 1
    assert num_q_head == num_kv_head

    # 只支持 batch=1，取指定 head 的 Q/K，形状 [seq_len, head_dim]
    q_used = q[0, head_idx, :, :]
    k_used = k[0, head_idx, :, :]

    if do_downsample:
        subbatch_size = 512
        assert subbatch_size % block_size == 0

        padded_q_len = math.ceil(q_len / block_size) * block_size
        padded_k_len = math.ceil(k_len / block_size) * block_size

        if padded_q_len > q_len:
            q_used = F.pad(q_used, (0, 0, 0, padded_q_len - q_len), value=0.0)
        if padded_k_len > k_len:
            k_used = F.pad(k_used, (0, 0, 0, padded_k_len - k_len), value=0.0)

        result = torch.empty(
            (padded_q_len // block_size, padded_k_len // block_size), dtype=torch.float32
        )

        for l in tqdm(range(0, padded_q_len, subbatch_size), disable=True):
            r = min(l + subbatch_size, padded_q_len)
            attn = torch.einsum("md,nd->mn", q_used[l:r, :] * scale, k_used)

            if causal:
                mask = torch.ones(
                    [r - l, padded_k_len], dtype=torch.bool, device=attn.device
                ).tril(l)
                attn = attn.masked_fill(~mask, float("-inf"))

            attn = F.softmax(attn.float(), dim=-1)  # [subbatch, padded_k_len]
            attn_downsampled = reduce(
                attn, "(m bm) (n bn) -> m n", reduction="sum", bm=block_size, bn=block_size
            )  # [subbatch//block_size, padded_k_len//block_size]

            result[(l // block_size):(r // block_size), :] = attn_downsampled

        return result

    attn = torch.einsum("md,nd->mn", q_used * scale, k_used)
    if causal:
        mask = torch.ones([q_len, k_len], dtype=torch.bool, device=attn.device).tril()
        attn = attn.masked_fill(~mask, float("-inf"))
    return F.softmax(attn.float(), dim=-1)

def plot_full_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    head_idx: int,
    layer_idx: int,
    base_path: str,
    do_downsample: bool = False,
    block_size: int = 128,
    causal: bool = True,
    fig_size: tuple[float, float] = (7, 7),
    suffix: str = "full",
    dpi: int = 150,
    percentile: float = 99.0,
) -> None:
    if query_states.dim() != 4 or key_states.dim() != 4:
        # 期望形状为 [bsz, n_heads, seq_len, head_dim]
        return

    attn_weights = build_attention_weight(
        query_states,
        key_states,
        head_idx=head_idx,
        do_downsample=do_downsample,
        block_size=block_size,
        causal=causal,
    )
    attn_weights = attn_weights.cpu().numpy()
    

    plt.figure(figsize=fig_size, dpi=dpi)
    plt.axis('off')
    # use percentile-based clipping for better color contrast
    vmax = np.percentile(attn_weights, percentile)
    # vmax = None
    # masked_weights = np.ma.masked_greater(attn_weights, vmax)
    
    im = plt.imshow(attn_weights, cmap="viridis", aspect="auto", vmax=vmax)
    # im.set_clim(0, vmax)
    plt.savefig(os.path.join(
        base_path, f"layer{layer_idx}_head{head_idx}_{suffix}.png"
    ), bbox_inches='tight', pad_inches=0)
    plt.close()
