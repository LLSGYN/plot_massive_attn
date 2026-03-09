import os
import json
import argparse
import types
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import logging

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _load_model_config(model_key: str) -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "config", "models.json")
    with open(config_path, "r", encoding="utf-8") as f:
        configs = json.load(f)
    if model_key not in configs:
        raise ValueError(f"Model '{model_key}' not found in {config_path}")
    return configs[model_key]


def _get_heads(num_heads: int) -> list[int] | None:
    """
    Determine which heads to visualize.
    If heads_str is None, visualize all heads [0, num_heads).
    Otherwise, parse specification like '0,1,2-7'.
    """
    heads: list[int] = list(range(num_heads))
    return heads


def _parse_heads(heads_str: str | None, num_heads: int) -> list[int] | None:
    if heads_str is None:
        return _get_heads(num_heads)

    heads: set[int] = set()
    for part in heads_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if end < start:
                raise ValueError(f"Invalid head range: {part}")
            heads.update(range(start, end + 1))
        else:
            heads.add(int(part))

    valid_heads = sorted(head for head in heads if 0 <= head < num_heads)
    return valid_heads or None


def _get_rank_and_world_size() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    return rank, world_size, local_rank


def _visualize_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    *,
    layer_idx: int,
    heads_to_visualize: list[int],
    base_path: str,
    do_downsample: bool,
    block_size: int,
    causal: bool,
    percentile: float,
) -> None:
    from utils import build_attention_weight

    for head_idx in heads_to_visualize:
        if head_idx >= query_states.shape[1] or head_idx >= key_states.shape[1]:
            continue

        q_head = query_states[:, head_idx : head_idx + 1].detach().float().cpu()
        k_head = key_states[:, head_idx : head_idx + 1].detach().float().cpu()

        attn_weights = build_attention_weight(
            q_head,
            k_head,
            head_idx=0,
            do_downsample=do_downsample,
            block_size=block_size,
            causal=causal,
        ).numpy()

        plt.figure(figsize=(7, 7), dpi=150)
        plt.axis("off")
        vmax = np.percentile(attn_weights, percentile)
        plt.imshow(attn_weights, cmap="viridis", aspect="auto", vmax=vmax)
        plt.savefig(
            os.path.join(base_path, f"layer{layer_idx}_head{head_idx}_full.png"),
            bbox_inches="tight",
            pad_inches=0,
        )
        plt.close()


def patch_and_load(args, rank: int, heads_for_rank: list[int], device: torch.device):
    os.makedirs(args.output_dir, exist_ok=True)

    visualize_func = partial(
        _visualize_attention,
        heads_to_visualize=heads_for_rank,
        base_path=args.output_dir,
        do_downsample=not args.disable_downsample,
        block_size=args.block_size,
        causal=not args.non_causal,
        percentile=args.percentile,
    )

    logger.info(
        f"[Rank {rank}] Loading model from {args.model_name_or_path} "
        f"on device {device} (visualizing heads: {heads_for_rank}) -> {args.output_dir}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )

    model.to(device)
    model.eval()

    model_type = getattr(model.config, "model_type", None)
    if model_type not in {"llama", "qwen2"}:
        raise NotImplementedError(
            f"Not support model type: {model_type} ({args.model_name_or_path})"
        )

    if model_type == "llama":
        from llama_patch import new_attention_forward
        for layer_idx, layer in enumerate(model.model.layers):
            layer.self_attn.forward = types.MethodType(
                partial(
                    new_attention_forward,
                    visualize_func=visualize_func,
                ),
                layer.self_attn,
            )
            logger.info(
                f"[Rank {rank}] Patched forward on layer {layer_idx} self_attn"
            )
    elif model_type == "qwen2":
        from qwen2_patch import new_attention_forward
        for layer_idx, layer in enumerate(model.model.layers):
            layer.self_attn.forward = types.MethodType(
                partial(
                    new_attention_forward,
                    visualize_func=visualize_func,
                ),
                layer.self_attn,
            )
            logger.info(
                f"[Rank {rank}] Patched forward on layer {layer_idx} self_attn"
            )

    return model, tokenizer


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Distributed attention visualization runner."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model key defined in visualization/config/models.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Base directory to store visualization outputs.",
    )
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="Percentile used to determine attention heatmap vmax (0, 100].",
    )
    parser.add_argument(
        "--disable-downsample",
        action="store_true",
        help="If set, compute full attention scores without block downsampling.",
    )
    parser.add_argument(
        "--heads",
        type=str,
        default=None,
        help="Heads to visualize, e.g. '0,1,2-7'. Defaults to all heads.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Prompt string. If --input-dir is set, file content overrides this value.",
    )
    parser.add_argument(
        "--non-causal",
        action="store_true",
        help="If set, visualization will not apply causal masking.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Path to a text file containing the prompt. If set, overrides --prompt.",
    )

    return parser.parse_args()


def main():
    args = _parse_args()
    if not (0.0 < args.percentile <= 100.0):
        raise ValueError(f"--percentile must be in (0, 100], got {args.percentile}")

    if args.input_dir is not None:
        if not os.path.isdir(args.input_dir):
            raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
        with open(os.path.join(args.input_dir, "prompt.txt"), "r", encoding="utf-8") as f:
            # 合并换行，避免影响 tokenizer 行为
            args.prompt = " ".join(line.rstrip("\n") for line in f)
    elif args.prompt is None:
        raise ValueError("Either --input-dir or --prompt must be provided.")

    model_cfg = _load_model_config(args.model)
    args.model_name_or_path = model_cfg["model_path"]
    num_heads = int(model_cfg["num_heads"])

    rank, world_size, local_rank = _get_rank_and_world_size()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    logger.info(
        f"[Rank {rank}] world_size={world_size}, local_rank={local_rank}, device={device}"
    )
    logger.info(
        f"[Rank {rank}] visualization mode: "
        f"{'full' if args.disable_downsample else 'downsample'} "
        f"(block_size={args.block_size}, percentile={args.percentile})"
    )

    all_heads = _parse_heads(args.heads, num_heads)

    if all_heads is None:
        logger.warning(
            f"[Rank {rank}] No valid heads to visualize (heads specification: {args.heads!r})."
        )
        return

    heads_per_rank = max(1, (len(all_heads) + world_size - 1) // world_size)
    start = rank * heads_per_rank
    end = min(len(all_heads), (rank + 1) * heads_per_rank)
    heads_for_rank = all_heads[start:end]

    if not heads_for_rank:
        logger.warning(f"[Rank {rank}] No heads assigned to this rank, exiting.")
        return

    model, tokenizer = patch_and_load(args, rank, heads_for_rank, device)

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    # 只执行 prefill（前向计算），不做自回归生成
    with torch.no_grad():
        _ = model(**inputs, use_cache=False)

    logger.info(
        f"[Rank {rank}] Prefill-only visualization finished for heads {heads_for_rank}."
    )


if __name__ == "__main__":
    main()
