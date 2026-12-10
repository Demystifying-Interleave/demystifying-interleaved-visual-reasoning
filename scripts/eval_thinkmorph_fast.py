"""Fast ThinkMorph evaluation on LMUData TSV benchmarks.

Optimizations over run_thinkmorph_eval.sh:
  1. Multi-GPU sharding  (--num-workers / --worker-id)
  2. TaylorSeer diffusion cache  (--enable-taylorseer, with proper per-sample reset)
  3. Configurable diffusion steps  (--num-timesteps, default 25)
  4. Uses bagel_repo + DeviceAwareInferencer (avoids VLMEvalKit import issues)

Usage:
  # Single GPU quick test
  CUDA_VISIBLE_DEVICES=2 python eval_thinkmorph_fast.py --datasets VStarBench

  # 3-GPU parallel (launch 3 processes)
  CUDA_VISIBLE_DEVICES=1 python eval_thinkmorph_fast.py --datasets VStarBench MMVP --num-workers 3 --worker-id 0 &
  CUDA_VISIBLE_DEVICES=2 python eval_thinkmorph_fast.py --datasets VStarBench MMVP --num-workers 3 --worker-id 1 &
  CUDA_VISIBLE_DEVICES=4 python eval_thinkmorph_fast.py --datasets VStarBench MMVP --num-workers 3 --worker-id 2 &

  # Or use launch_eval.sh for convenience
"""
import argparse
import base64
import gc
import io
import json
import os
import re
import sys
import time
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

if "default" not in ROPE_INIT_FUNCTIONS:
    ROPE_INIT_FUNCTIONS["default"] = ROPE_INIT_FUNCTIONS["proportional"]

PROJECT_ROOT = os.environ.get("UNIFIED_LATENT_X_ROOT", str(Path(__file__).resolve().parents[1]))
MODEL_PATH = os.environ.get("THINKMORPH_CHECKPOINT", f"{PROJECT_ROOT}/checkpoints/ThinkMorph-7B")
BAGEL_REPO = os.environ.get("BAGEL_REPO", f"{PROJECT_ROOT}/bagel_repo")
sys.path.insert(0, BAGEL_REPO)

from data.transforms import ImageTransform
from data.data_utils import add_special_tokens, pil_img2rgb
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
    SiglipVisionConfig, SiglipVisionModel,
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.autoencoder import load_ae

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from test_interleaved_gen import DeviceAwareInferencer
from eval_common import load_row_images, MULTI_IMAGE, load_done_idxs, is_ext, ext_prompt, ext_answer, sample_indices

LMUDATA_ROOT = os.path.expanduser(os.environ.get("LMUData", "~/LMUData"))


# ---------------------------------------------------------------------------
# TaylorSeer reset
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demystify"))
import gt_images as G  # noqa: E402


def reset_taylorseer(model):
    """Reset TaylorSeer state on all layers after generate_image."""
    lm = model.language_model.model
    lm.enable_taylorseer = False
    if hasattr(lm, 'cache_dic'):
        lm.cache_dic = None
    if hasattr(lm, 'current'):
        lm.current = None
    for layer in lm.layers:
        layer.enable_taylorseer = False
        if hasattr(layer, 'cache_dic'):
            layer.cache_dic = None
        if hasattr(layer, 'current'):
            layer.current = None


class TaylorSeerInferencer(DeviceAwareInferencer):
    """DeviceAwareInferencer with TaylorSeer reset after each gen_image call."""

    def interleave_inference(self, *args, **kwargs):
        self.generated_latents = []
        return super().interleave_inference(*args, **kwargs)

    def gen_image(self, *args, **kwargs):
        img = super().gen_image(*args, **kwargs)
        reset_taylorseer(self.model)
        return img

    def gen_raw_latent(self, *args, **kwargs):
        latent = super().gen_raw_latent(*args, **kwargs)
        reset_taylorseer(self.model)
        return latent

    def _feed_raw_latent(self, raw_latent, image_shape, gen_context):
        self.generated_latents.append((raw_latent, image_shape))
        return super()._feed_raw_latent(raw_latent, image_shape, gen_context)

    @torch.no_grad()
    def save_thinking_images(self, output_list, sample_dir, idx):
        # Decode only after inference, so latent feedback still uses exactly the original latents.
        latents = iter(self.generated_latents)
        def images():
            for output in output_list:
                if isinstance(output, tuple) and output[0] == "RAW_LATENT":
                    latent, shape = next(latents)
                    yield self.decode_image(latent.to(next(self.vae_model.parameters()).dtype), shape)
                else:
                    yield output
        return save_generated_images(images(), sample_dir, idx)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def build_inferencer():
    llm_config = Qwen2Config.from_json_file(os.path.join(MODEL_PATH, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    if not hasattr(llm_config, "pad_token_id"):
        llm_config.pad_token_id = llm_config.eos_token_id

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(MODEL_PATH, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1

    vae_model, vae_config = load_ae(local_path=os.path.join(MODEL_PATH, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True, visual_und=True,
        llm_config=llm_config, vit_config=vit_config, vae_config=vae_config,
        vit_max_num_patch_per_side=70, connector_act='gelu_pytorch_tanh',
        latent_patch_size=2, max_latent_size=64,
    )
    language_model = Qwen2ForCausalLM(llm_config)
    vit_model = SiglipVisionModel(vit_config)
    model = Bagel(language_model, vit_model, config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    tokenizer = Qwen2Tokenizer.from_pretrained(MODEL_PATH)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    # ThinkMorph ships model.safetensors; the base BAGEL-7B-MoT repo only has ema.safetensors.
    weights = os.path.join(MODEL_PATH, "model.safetensors")
    if not os.path.exists(weights):
        weights = os.path.join(MODEL_PATH, "ema.safetensors")
    print(f"weights: {weights}", flush=True)
    sd = load_file(weights)
    miss, unex = model.load_state_dict(sd, strict=False)
    print(f"load_state_dict: miss={len(miss)} unex={len(unex)}", flush=True)
    del sd; gc.collect()

    model = model.to(device="cuda:0", dtype=torch.bfloat16).eval()
    vae_model = vae_model.to(device="cuda:0", dtype=torch.bfloat16).eval()

    return TaylorSeerInferencer(
        model=model, vae_model=vae_model, tokenizer=tokenizer,
        vae_transform=ImageTransform(1024, 512, 16),
        vit_transform=ImageTransform(980, 224, 14),
        new_token_ids=new_token_ids,
    )


# ---------------------------------------------------------------------------
# Dataset loading (LMUData TSV format)
# ---------------------------------------------------------------------------
def load_dataset(name: str) -> pd.DataFrame:
    path = os.path.join(LMUDATA_ROOT, f"{name}.tsv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, sep="\t")
    print(f"Loaded {name}: {len(df)} samples from {path}", flush=True)
    return df


def decode_image(b64: str) -> Image.Image:
    if b64.startswith("/") and len(b64) < 1024 and os.path.isfile(b64):  # extended benchmarks: an absolute path
        return Image.open(b64).convert("RGB")                             # (base64 JPEG also starts with "/9j/")
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def save_generated_images(output_list, sample_dir, idx):
    """Write every generated image of one item and return how many were written."""
    k = 0
    for x in output_list:
        if isinstance(x, Image.Image):
            sample_dir.mkdir(parents=True, exist_ok=True)
            x.save(sample_dir / f"{idx:05d}_think{k}.png")
            k += 1
    return k


def build_inputs(row, prompt):
    """input_lists for interleave_inference. With MULTI_IMAGE, Bagel takes interleaved
    inputs natively: all images in order, then the prompt. VSP_maze marks its last (test)
    image with a literal <TEST-IMAGE> at the end of the question; inline that image there."""
    if "<IMG>" in prompt:  # extended benchmarks (build_bench_tsv.py): images interleaved where the official prompt puts them
        imgs, parts = load_row_images(row), prompt.split("<IMG>")
        assert len(parts) - 1 == len(imgs), f"{len(parts) - 1} <IMG> slots, {len(imgs)} images"
        out = []
        for k, t in enumerate(parts):
            if t.strip():
                out.append(t)
            if k < len(imgs):
                out.append(imgs[k])
        return out
    # VSP_maze (original prompt) needs all of its images even in first-image runs: its first image is the
    # legend, the maze to solve is the last one. Feeding only the first one scored 1.5 (2026-12-08).
    if not MULTI_IMAGE and "<TEST-IMAGE>" not in prompt:
        return [decode_image(row["image"]), prompt]
    imgs = load_row_images(row)
    if "<TEST-IMAGE>" in prompt and len(imgs) > 1:
        pre, post = prompt.split("<TEST-IMAGE>", 1)
        return imgs[:-1] + [pre, imgs[-1], post]
    return imgs + [prompt]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_mc_prompt(row, text_cot=False) -> str:
    q = row["question"]
    option_letters = [L for L in ["A", "B", "C", "D", "E", "F"] if pd.notna(row.get(L, None))]
    options = "\n".join(f"{L}. {row[L]}" for L in option_letters)
    letter_list = ", ".join(option_letters[:-1]) + f", or {option_letters[-1]}"
    if text_cot:
        instr = (
            f"First reason step by step inside <think> </think> tags, then output ONLY the "
            f"answer letter ({letter_list}) inside <answer></answer> tags, "
            f"e.g. <think> your reasoning here </think> <answer>C</answer>."
        )
    else:
        instr = (
            f"Think step by step. At the end output ONLY the answer letter "
            f"({letter_list}) inside <answer></answer> tags, e.g. <answer>C</answer>."
        )
    return f"{q}\n{options}\n\n{instr}"


def build_open_prompt(row, text_cot=False) -> str:
    q = row["question"]
    if text_cot:
        instr = ("First reason step by step inside <think> </think> tags, then provide a concise "
                 "final answer inside <answer></answer> tags.")
    else:
        instr = ("Think step by step. Provide a concise final answer inside "
                 "<answer></answer> tags.")
    return f"{q}\n\n{instr}"


def build_prompt(row, text_cot=False) -> str:
    q = str(row["question"])
    if is_ext(row):
        return ext_prompt(row, text_cot)
    if q.startswith("You are a maze solver.") and "<TEST-IMAGE>" not in q:
        return q  # VSP_maze_trainfmt: ThinkMorph's training instruction, verbatim (scripts/tm_maze_trainfmt.py)
    if any(pd.notna(row.get(L, None)) for L in ["A", "B", "C", "D"]):
        return build_mc_prompt(row, text_cot)
    return build_open_prompt(row, text_cot)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------
_ANS_RE = re.compile(r"<answer>\s*([A-Za-z0-9]+)\s*</answer>", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{\s*([A-Za-z0-9]+)\s*\}")


def extract_answer(text: str) -> str:
    for rx in (_ANS_RE, _BOXED_RE):
        m = rx.search(text or "")
        if m:
            return m.group(1).strip().upper()
    lines = (text or "").strip().split("\n")
    if lines:
        cands = re.findall(r"\b([A-D])\b", lines[-1])
        if cands:
            return cands[-1].upper()
    return ""


def join_output(output_list):
    parts = []
    for o in output_list:
        if isinstance(o, str):
            parts.append(o)
        elif isinstance(o, Image.Image):
            parts.append(f"[Image {o.size}]")
        elif isinstance(o, tuple) and o and o[0] == "RAW_LATENT":
            parts.append(f"[RAW_LATENT shape={o[1]}]")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------
def run_eval(args):
    inferencer = build_inferencer()
    print("Inferencer ready.", flush=True)

    understanding = args.direct or args.text_cot
    if args.text_cot:
        # Bagel-style text-only CoT: understanding path, NO visual system prompt
        # (think=False avoids the <image_start>-mandating prompt); the <think></think>
        # instruction is injected via the user prompt instead.
        think_mode = False
    elif understanding:
        think_mode = not args.no_think
    else:
        think_mode = True

    hyper = dict(
        max_think_token_n=args.max_think_tokens,
        do_sample=True,
        text_temperature=0.3,
        cfg_text_scale=4.0,
        cfg_img_scale=2.0,
        cfg_interval=[0.0, 1.0],
        timestep_shift=3.0,
        num_timesteps=args.num_timesteps,
        cfg_renorm_min=0.0,
        cfg_renorm_type="text_channel",
        enable_taylorseer=args.enable_taylorseer,
        max_rounds=3,
        latent_mode=args.latent and not understanding,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in args.datasets:
        df = load_dataset(ds_name)

        indices = list(range(len(df)))
        if args.sample_n:  # smoke runs: N evenly spaced items
            indices = sample_indices(len(df), args.sample_n)
        if args.num_workers > 1:
            indices = indices[args.worker_id::args.num_workers]
            print(f"Worker {args.worker_id}/{args.num_workers}: "
                  f"{len(indices)} samples (of {len(df)} total)", flush=True)

        results = []
        out_file = out_dir / f"{ds_name}_worker{args.worker_id}.jsonl"

        # all worker files, OOM rows retried (worker count may change between resumes)
        done_idxs = load_done_idxs(out_file)

        t0 = time.time()

        for step, idx in enumerate(indices):
            if idx in done_idxs:
                continue
            row = df.iloc[idx]
            prompt = build_prompt(row, text_cot=args.text_cot)
            try:
                inputs = build_inputs(row, prompt)
                if args.hint:  # readability check: oracle image as an extra input (scripts/demystify/gt_images.py)
                    himg, htxt = G.hint_for(args.hint, ds_name, row, idx, [x for x in inputs if not isinstance(x, str)])
                    if himg is None:
                        continue
                    inputs = G.add_hint_tm(inputs, himg, htxt)
            except Exception:
                print(f"  [{ds_name} #{idx}] Failed to decode image, skipping", flush=True)
                results.append({"idx": idx, "pred": "", "gold": "", "ok": False, "error": "image_decode"})
                continue

            gold = str(row.get("answer", "")).strip().upper()
            print(f"\n[{ds_name} {step+1}/{len(indices)} (idx={idx})] gold={gold} | "
                  f"Q={str(row.get('question',''))[:60]}", flush=True)

            try:
                reset_taylorseer(inferencer.model)
                t_s = time.time()
                output_list = inferencer.interleave_inference(
                    input_lists=inputs,
                    think=think_mode,
                    understanding_output=understanding,
                    **hyper,
                )
                dt = time.time() - t_s
                output = join_output(output_list)
                pred = extract_answer(output)
                ok = pred == gold if gold else None
                if is_ext(row):  # free-form answers: scored offline from the (longer) output tail
                    pred, ok = ext_answer(output), None
                status = "ok" if ok else ("WRONG" if ok is False else "?")
                print(f"  pred={pred} ({status}) in {dt:.1f}s | rounds={len(output_list)}")
                # Keep every model output (user 2026-12-08): full text in the jsonl, every generated image
                # as <output_dir>/samples/<dataset>/<idx>_think<k>.png
                n_saved = inferencer.save_thinking_images(output_list, out_dir / "samples" / ds_name, idx)
                results.append({
                    "idx": idx, "pred": pred, "gold": gold,
                    "ok": ok, "dt": dt, "output_tail": output[-(4000 if is_ext(row) else 500):],
                    "output": output,
                    "images_generated": sum(not isinstance(x, str) for x in output_list),  # issue #8
                    "images_saved": n_saved,
                })
            except Exception as e:
                import traceback; traceback.print_exc()
                results.append({
                    "idx": idx, "pred": "", "gold": gold,
                    "ok": False, "dt": 0.0, "error": str(e)[:300],
                })
            finally:
                reset_taylorseer(inferencer.model)

            with open(out_file, "a") as f:
                f.write(json.dumps(results[-1], ensure_ascii=False) + "\n")

        total = time.time() - t0
        n_ok = sum(1 for r in results if r.get("ok") is True)
        n_eval = sum(1 for r in results if r.get("ok") is not None)
        acc = n_ok / n_eval * 100 if n_eval else 0
        print(f"\n[{ds_name}] worker={args.worker_id} acc={acc:.1f}% "
              f"({n_ok}/{n_eval}) total={total:.1f}s", flush=True)

        summary = {
            "dataset": ds_name, "worker_id": args.worker_id,
            "num_workers": args.num_workers, "n_samples": len(indices),
            "n_ok": n_ok, "n_eval": n_eval, "acc": acc,
            "total_time": total, "avg_time": total / max(len(indices), 1),
            "num_timesteps": args.num_timesteps,
            "enable_taylorseer": args.enable_taylorseer,
            "latent_mode": args.latent and not understanding,
            "understanding_output": understanding,
            "think": think_mode,
            "text_cot": args.text_cot,
        }
        summary_file = out_dir / f"{ds_name}_worker{args.worker_id}_summary.json"
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Summary -> {summary_file}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Fast ThinkMorph evaluation")
    ap.add_argument("--datasets", nargs="+", required=True,
                    help="Dataset names (must exist as ~/LMUData/<name>.tsv)")
    ap.add_argument("--output-dir", default=None,
                    help="Output directory (default: results/eval_fast_<timestamp>)")
    ap.add_argument("--sample-n", type=int, default=0, help="only N evenly spaced items per dataset (smoke test)")
    ap.add_argument("--num-workers", type=int, default=1,
                    help="Total number of parallel workers")
    ap.add_argument("--worker-id", type=int, default=0,
                    help="This worker's ID (0-indexed)")
    ap.add_argument("--num-timesteps", type=int, default=25,
                    help="Diffusion steps (default 25, paper uses 50)")
    ap.add_argument("--max-think-tokens", type=int, default=4096,
                    help="Max tokens for thinking")
    ap.add_argument("--enable-taylorseer", action="store_true",
                    help="Enable TaylorSeer diffusion cache acceleration")
    ap.add_argument("--hint", default=None, choices=("gt", "gt_wrong", "gt_crop", "gt_randcrop"),
                    help="readability check: add the oracle image of scripts/demystify/gt_images.py as an extra "
                         "input (maze / BLINK_Jigsaw / VStarBench; other items are skipped)")
    ap.add_argument("--latent", action="store_true",
                    help="Use latent-feed flow (gen_raw_latent + _feed_raw_latent, "
                         "no VAE decode/re-encode between rounds)")
    ap.add_argument("--direct", action="store_true",
                    help="Understanding mode: image->text directly, no thinking-image (Bagel-style VQA)")
    ap.add_argument("--no-think", action="store_true",
                    help="With --direct: also drop the text <think> CoT (pure direct answer)")
    ap.add_argument("--text-cot", action="store_true",
                    help="Understanding mode with Bagel-style text-only <think> CoT (no thinking-image, "
                         "no visual system prompt); the <think></think> instruction is in the user prompt")
    args = ap.parse_args()

    if (args.direct or args.text_cot) and args.latent:
        ap.error("--direct/--text-cot (understanding) and --latent (generation path) are mutually exclusive")

    if args.output_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        mode = ("textcot" if args.text_cot else "direct" if args.direct
                else "latent" if args.latent else "standard")
        args.output_dir = f"{PROJECT_ROOT}/results/eval_fast_{mode}_{ts}"

    print(f"Config: datasets={args.datasets} workers={args.num_workers} "
          f"worker_id={args.worker_id} timesteps={args.num_timesteps} "
          f"taylorseer={args.enable_taylorseer} latent={args.latent} "
          f"direct={args.direct} no_think={args.no_think} text_cot={args.text_cot}", flush=True)
    run_eval(args)


if __name__ == "__main__":
    main()
