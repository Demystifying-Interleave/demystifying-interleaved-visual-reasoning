"""SenseNova-U1 / U1.5 (NEO-unify, encoder-free) zero-shot interleaved-CoT eval.

No SFT: the released checkpoints natively do think-mode visual CoT (their system
protocol generates <image1>.. inside <think></think>). We evaluate our LMUData
benchmarks in four modes:

  --mode direct    think_mode off, no thinking images (text-only VQA baseline)
  --mode think     think_mode on, max_images=0 (text-only CoT baseline)
  --mode standard  think-mode visual CoT, STRICT pixel round-trip feedback (uint8)
  --mode native    think-mode visual CoT, upstream float-pixel feedback
  --mode latent    think-mode visual CoT, generation-branch feature feedback
                   (no pixel rendering / und re-encode)

Same JSONL schema and resume semantics as eval_{vilau,showo2}_fast.py.
Run on the server inside the `sensenova` env, e.g.:
  ./run.sh h200 sn_smoke --env sensenova --gpus 3 -- python3 scripts/eval_sensenova_fast.py \
      --model-path $LUMM_MODELS/SenseNova-U1-8B-MoT-SFT --datasets VStarBench \
      --output-dir results/eval_fast_sensenova_u1sft_standard --mode standard --limit 5
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eval_common import (  # noqa: E402
    load_dataset, decode_image, load_row_images, MULTI_IMAGE, build_prompt, extract_answer_with_options,
    load_done_idxs, append_result, is_ext, ext_prompt, ext_answer, sample_indices,
)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demystify"))
import gt_images as G  # noqa: E402  (--hint readability check)

# Same protocol prompt as examples/interleave/inference.py (DEFAULT_SYSTEM_MESSAGE).
SYSTEM_MESSAGE = (
    "You are a multimodal assistant capable of reasoning with both text and images. "
    "You support two modes:\n\nThink Mode: When reasoning is needed, you MUST start with a "
    "<think></think> block and place all reasoning inside it. You MUST interleave text with "
    "generated images using tags like <image1>, <image2>. Images can ONLY be generated between "
    "<think> and </think>, and may be referenced in the final answer.\n\nNon-Think Mode: When no "
    "reasoning is needed, directly provide the answer without reasoning. Do not use tags like "
    "<image1>, <image2>; present any images naturally alongside the text.\n\nAfter the think "
    "block, always provide a concise, user-facing final answer. The answer may include text, "
    "images, or both. Match the user's language in both reasoning and the final answer."
)

MODES = ("direct", "think", "standard", "native", "latent")
MODE_TO_FEEDBACK = {"standard": "pixel", "native": "native", "latent": "latent",
                    "direct": "native", "think": "native"}


def to_pil(img_tensor):
    from PIL import Image
    import numpy as np
    arr = ((img_tensor[0].float().clamp(-1, 1) + 1) / 2 * 255).round().clamp(0, 255)
    return Image.fromarray(arr.permute(1, 2, 0).to(torch.uint8).cpu().numpy())


def extract_pred(text: str, row) -> str:
    """Their protocol puts the final answer after </think>; fall back to full text."""
    tail = text.split("</think>")[-1] if "</think>" in text else text
    pred = extract_answer_with_options(tail, row)
    if not pred:
        pred = extract_answer_with_options(text, row)
    return pred


def chunk_eager_attention(query_chunk):
    """For long multimodal prefill, evaluate eager attention in query slices."""
    from sensenova_u1.models.neo_unify import modeling_qwen3

    eager = modeling_qwen3.eager_attention_forward

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # Short contexts keep the existing kernel. Use the full key/value
        # sequence and the corresponding rows of the original additive mask.
        if (query.shape[-2] <= query_chunk or query.numel() // query.shape[-1] * key.shape[-2] < 2**29
                or module.training or kwargs.get("output_attentions")):
            return eager(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        outputs = []
        for start in range(0, query.shape[-2], query_chunk):
            end = start + query_chunk
            mask = attention_mask
            if mask is not None and mask.shape[-2] > 1:
                mask = mask[..., start:end, :]
            output, _ = eager(module, query[..., start:end, :], key, value, mask, scaling, dropout, **kwargs)
            outputs.append(output)
        return torch.cat(outputs, dim=1), None

    modeling_qwen3.eager_attention_forward = forward


def run_eval(args):
    import sensenova_u1  # noqa: F401  (registers the model classes)
    from sensenova_u1.utils import load_model_and_tokenizer
    from sensenova_interleave_patched import interleave_gen_patched
    if query_chunk := int(os.environ.get("LUMM_SN_QUERY_CHUNK", "0")):
        chunk_eager_attention(query_chunk)

    model, tokenizer = load_model_and_tokenizer(
        args.model_path, dtype=torch.bfloat16, device="cuda:0")
    model.eval()
    print(f"Model ready: {args.model_path} | mode={args.mode}", flush=True)

    think_mode = args.mode != "direct"
    max_images = 0 if args.mode in ("direct", "think") else args.max_images
    feedback = MODE_TO_FEEDBACK[args.mode]
    img_wh = (args.think_img_size, args.think_img_size)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in args.datasets:
        df = load_dataset(ds_name)
        indices = list(range(len(df)))
        if args.limit:
            indices = indices[: args.limit]
        if args.sample_n:  # smoke runs: N evenly spaced items
            indices = sample_indices(len(df), args.sample_n)
        if args.idx_file:
            keep = set(json.load(open(args.idx_file)).get(ds_name, []))
            indices = [i for i in indices if i in keep]
        if args.num_workers > 1:
            indices = indices[args.worker_id::args.num_workers]
            print(f"Worker {args.worker_id}/{args.num_workers}: {len(indices)} samples", flush=True)

        out_file = out_dir / f"{ds_name}_worker{args.worker_id}.jsonl"
        done_idxs = load_done_idxs(out_file)
        sample_dir = out_dir / "samples" / ds_name
        results = []
        t0 = time.time()

        for step, idx in enumerate(indices):
            if idx in done_idxs:
                continue
            row = df.iloc[idx]
            ext = is_ext(row)
            # extended benchmarks: images go where the official prompt puts them (<IMG> slots -> <image> tokens)
            prompt = ext_prompt(row).replace("<IMG>", "<image>") if ext else build_prompt(row)
            if MULTI_IMAGE and not ext:
                # VSP_maze's question ends with a literal <TEST-IMAGE> marker for its
                # 3rd image (legend/example/test). Inline the test maze right there so
                # the model knows which image to solve; the other images still get
                # prepended in order by interleave_gen_patched. No-op elsewhere.
                prompt = prompt.replace("<TEST-IMAGE>", "<image>")
            try:
                imgs = load_row_images(row) if (MULTI_IMAGE or ext) else [decode_image(row["image"])]
                if args.hint:  # readability check: oracle image as an extra input (scripts/demystify/gt_images.py)
                    himg, htxt = G.hint_for(args.hint, ds_name, row, idx, imgs)
                    if himg is None:
                        continue
                    prompt, imgs = G.add_hint_sn(prompt, imgs, himg, htxt)
            except Exception:
                rec = {"idx": idx, "pred": "", "gold": "", "ok": False, "error": "image_decode"}
                results.append(rec); append_result(out_file, rec)
                continue

            gold = str(row.get("answer", "")).strip().upper()
            print(f"\n[{ds_name} {step + 1}/{len(indices)} (idx={idx})] gold={gold} | "
                  f"Q={str(row.get('question', ''))[:60]}", flush=True)
            try:
                t_s = time.time()
                with torch.inference_mode():
                    text, gen_images, meta = interleave_gen_patched(
                        model, tokenizer, prompt, images=imgs,
                        cfg_scale=args.cfg, img_cfg_scale=1.0,
                        max_images=max_images,
                        enable_timestep_shift=True, timestep_shift=args.timestep_shift,
                        image_size=img_wh, num_steps=args.num_steps,
                        system_message=SYSTEM_MESSAGE, think_mode=think_mode,
                        seed=args.seed, feedback_mode=feedback,
                        max_new_tokens=args.max_new_tokens,
                        img_cap_policy=args.img_cap_policy,
                    )
                dt = time.time() - t_s
                pred = extract_pred(text, row)
                ok = pred == gold if gold else None
                if ext:  # free-form answers: scored offline (score_ext_bench.py) from the longer output tail
                    pred, ok = ext_answer(text.split("</think>")[-1]) or ext_answer(text), None
                status = "ok" if ok else ("WRONG" if ok is False else "?")
                print(f"  pred={pred} ({status}) in {dt:.1f}s | imgs={meta['n_images']} "
                      f"({meta['image_seconds']}s) hit_cap={meta['hit_max_tokens']}", flush=True)
                rec = {"idx": idx, "pred": pred, "gold": gold, "ok": ok, "dt": dt,
                       "output_tail": text[-(4000 if ext else 800):], "output": text, "images_generated": meta["n_images"],
                       "hit_token_cap": meta["hit_max_tokens"],
                       "image_seconds": meta["image_seconds"],
                       "img_suppressed": meta["n_img_suppressed"], "concluded": meta["concluded"]}
                # user 2026-12-08: keep every model output -> every generated image of every item is saved;
                # inputs and the text file only for the first --save-samples items (inputs are in the TSV)
                if gen_images:
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    for k, g in enumerate(gen_images):
                        to_pil(g).save(sample_dir / f"{idx:05d}_think{k}.png")
                if step < args.save_samples and (gen_images or step < 2):
                    sample_dir.mkdir(parents=True, exist_ok=True)
                    for k, im in enumerate(imgs):
                        im.save(sample_dir / f"{idx:05d}_input{k}.png")
                    (sample_dir / f"{idx:05d}_text.txt").write_text(text)
            except Exception as e:
                import traceback; traceback.print_exc()
                rec = {"idx": idx, "pred": "", "gold": gold, "ok": False, "dt": 0.0,
                       "error": str(e)[:300]}
            results.append(rec)
            append_result(out_file, rec)

        total = time.time() - t0
        n_ok = sum(1 for r in results if r.get("ok") is True)
        n_eval = sum(1 for r in results if r.get("ok") is not None)
        acc = n_ok / n_eval * 100 if n_eval else 0
        print(f"\n[{ds_name}] worker={args.worker_id} acc={acc:.1f}% ({n_ok}/{n_eval})", flush=True)

        summary = {
            "dataset": ds_name, "worker_id": args.worker_id, "num_workers": args.num_workers,
            "n_samples": len(indices), "n_ok": n_ok, "n_eval": n_eval, "acc": acc,
            "total_time": total, "model_path": args.model_path, "mode": args.mode,
            "cfg": args.cfg, "num_steps": args.num_steps, "think_img_size": args.think_img_size,
        }
        with open(out_dir / f"{ds_name}_worker{args.worker_id}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="SenseNova-U1 interleaved-CoT eval (zero-shot)")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--num-steps", type=int, default=30)
    ap.add_argument("--timestep-shift", type=float, default=3.0)
    ap.add_argument("--think-img-size", type=int, default=1024,
                    help="square size of generated thinking images")
    ap.add_argument("--max-images", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--save-samples", type=int, default=8,
                    help="save input+thinking images for the first N items per dataset")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N items")
    ap.add_argument("--sample-n", type=int, default=0, help="only N evenly spaced items per dataset (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img-cap-policy", choices=("stop", "mask", "conclude"), default="stop",
                    help="image request after the budget is used: stop = upstream (ends the output, "
                         "empty answers in direct/think), mask = forbid <img> and continue, "
                         "conclude = force a closing cue then answer (see sensenova_interleave_patched)")
    ap.add_argument("--idx-file", default=None,
                    help='JSON {dataset: [idx, ...]}: evaluate only these items (sn_capped_rerun.sh)')
    ap.add_argument("--hint", default=None, choices=("gt", "gt_wrong", "gt_crop", "gt_randcrop"),
                    help="readability check: add the oracle image of scripts/demystify/gt_images.py as an extra "
                         "input (maze / BLINK_Jigsaw / VStarBench; other items are skipped)")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--worker-id", type=int, default=0)
    args = ap.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
