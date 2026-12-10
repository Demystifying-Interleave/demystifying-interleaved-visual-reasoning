"""Benchmark eval driver for the ThinkMorph-SFT'd Show-o2 checkpoint.

Interleaved inference (mirrors the SFT data format and reuses the exact loop
structure of show-o2's own inference_mixed_modality.py):
  round 1: [input-image latents + question] -> mm_generate text; the SFT'd
           model emits thought_0 then <|vision_start|>
  image  : flow-matching sampling (sampler.sample_ode + model.t2i_generate,
           only_denoise_last_image=True) conditioned on the full interleaved
           context; input-image latents ride along as "given" images
  feedback:
           - latent mode:   append the generated latents DIRECTLY to
             image_latents_history (Show-o2's native path -- no pixel
             round-trip; this is what inference_mixed_modality.py itself does)
           - standard mode: decode the generated latents to pixels via WanVAE,
             re-encode with vae.sample, append the re-encoded latents
             (explicit pixel round-trip)
  round 2: continue mm_generate -> thought_1 + <answer>...</answer>

Output: same JSONL schema / worker sharding / resume semantics as
eval_thinkmorph_fast.py.

Run from anywhere; show-o2 repo path is inserted into sys.path (note this
shadows HF `datasets`, which this script does not use).
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

LUMM_ROOT = os.environ.get("LUMM_ROOT", str(Path(__file__).resolve().parents[2]))

SHOWO2_ROOT = os.environ.get(
    "SHOWO2_ROOT", f"{LUMM_ROOT}/third_party/Show-o/show-o2")
sys.path.insert(0, SHOWO2_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image

import feedback_source as fbsrc

from eval_common import (
    load_dataset, decode_image, load_input_image, build_prompt, extract_answer_with_options,
    load_done_idxs, append_result, ext_answer, ext_image_inputs, is_ext, sample_indices,
)

from models import Showo2Qwen2_5, WanVAE, omni_attn_mask_naive
from models.misc import get_text_tokenizer, prepare_mixed_modal_gen_input
from datasets.utils import image_transform, image_transform_pad
from utils import path_to_llm_name, denorm
from transport import Sampler, create_transport

LLM_PATH = "Qwen/Qwen2.5-1.5B-Instruct"
VAE_PATH = os.environ.get(
    "WAN_VAE_PATH", f"{LUMM_ROOT}/models/wan2.1_vae/Wan2.1_VAE.pth")
IMAGE_SIZE = 432
LATENT_H = LATENT_W = 27
PATCH_SIZE = 2
IMAGE_LATENT_DIM = 16
NUM_IMG_TOKENS = 729 + 1  # +1 time embed (add_time_embeds=True, matches training)
# 4096: with 2 image blocks (2x729+2) plus a >=1024-token thought, 2048 overflows
MAX_SEQ_LEN = 4096


class Showo2InterleavedInferencer:
    def __init__(self, model_path, latent_mode=False, guidance_scale=5.0,
                 num_inference_steps=50, max_new_tokens=1024, temperature=0.3,
                 force_image=True, direct=False, base_mmu=False, direct_force_answer=True, und_t=1.0,
                 pad_images=False, feedback_source=None, fb_boxes=None):
        # B0 oracle-feedback intervention (feedback_source.py): standard pathway only
        assert not (feedback_source and (latent_mode or direct or base_mmu)), \
            "--feedback-source substitutes the standard pixel feedback"
        self.feedback_source = feedback_source
        self.fb_boxes = fb_boxes
        self.direct = direct
        # pad_images: aspect-preserving pad to square, as the v3 SFT data (pad_to_square)
        self.transform = image_transform_pad if pad_images else image_transform
        self.und_t = und_t
        self.direct_force_answer = direct_force_answer
        self.base_mmu = base_mmu
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.latent_mode = latent_mode
        self.guidance_scale = guidance_scale
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.force_image = force_image

        self.vae = WanVAE(vae_pth=VAE_PATH, dtype=self.dtype, device=self.device)
        self.tokenizer, tok_ids = get_text_tokenizer(
            LLM_PATH, add_showo_tokens=True, return_showo_token_ids=True,
            llm_name=path_to_llm_name[LLM_PATH])
        self.bos_id = tok_ids["bos_id"]
        self.eos_id = tok_ids["eos_id"]
        self.boi_id = tok_ids["boi_id"]
        self.eoi_id = tok_ids["eoi_id"]
        self.img_pad_id = tok_ids["img_pad_id"]
        self.pad_id = self.tokenizer.pad_token_id
        self._image_token_ids = [self.boi_id, self.eoi_id, self.img_pad_id]

        self.model = Showo2Qwen2_5.from_pretrained(model_path, use_safetensors=False).to(self.device)
        self.model.to(self.dtype)
        self.model.eval()

        transport = create_transport(
            path_type="Linear", prediction="velocity", loss_weight=None,
            train_eps=None, sample_eps=None, snr_type="lognorm", do_shift=True,
            seq_len=NUM_IMG_TOKENS,
        )
        self.sampler = Sampler(transport)
        self.num_inference_steps = num_inference_steps

    def _encode_pixels(self, pil_img):
        x = self.transform(pil_img.convert("RGB"), resolution=IMAGE_SIZE)
        x = x.unsqueeze(0).unsqueeze(2).to(self.device, self.dtype)  # [1,3,1,H,W]
        z = self.vae.sample(x).squeeze(2)                            # [1,16,54,54]
        return z

    @torch.no_grad()
    def _text_only_forward(self, *args, **kwargs):
        logits = type(self.model).forward_und_only(self.model, *args, **kwargs)
        logits[..., self._image_token_ids] = float("-inf")
        return logits

    def infer_direct_mmu(self, input_pil, prompt):
        """Direct VQA via Show-o2's OFFICIAL MMU chat format (inference_mmu.py):
        chatml system/user/assistant roles + mmu_generate. This is the fair
        prompt format for the BASE checkpoint -- our ThinkMorph training layout
        makes the base model degenerate into repetition loops."""
        m, tok = self.model, self.tokenizer
        image = self.transform(input_pil.convert("RGB"), resolution=IMAGE_SIZE).to(self.device)
        image_latents = self.vae.sample(image.unsqueeze(0).unsqueeze(2)).squeeze(2).to(self.dtype)

        image_embeds_und = m.image_embedder_und(image_latents)
        image_embeds_gen = m.image_embedder_gen(image_latents)
        image_embeds_und = image_embeds_und + m.position_embedding(m.image_position_ids)
        image_embeds_und = m.und_trans(image_embeds_und)['last_hidden_state']
        image_embeds = m.fusion_proj(torch.cat([image_embeds_und, image_embeds_gen], dim=-1))

        sys_ids = tok("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)['input_ids']
        role_a = tok("\n<|im_start|>user\n", add_special_tokens=False)['input_ids']
        role_b = tok("\n<|im_start|>assistant\n", add_special_tokens=False)['input_ids']
        q_ids = tok(prompt, add_special_tokens=False).input_ids

        ta = torch.tensor([self.bos_id] + sys_ids + role_a).to(self.device)[None, :]
        tb = torch.tensor([self.boi_id, self.eoi_id] + q_ids + role_b).to(self.device)[None, :]
        ea = m.showo.model.embed_tokens(ta)
        eb = m.showo.model.embed_tokens(tb)
        time_embeds = m.time_embed(torch.Tensor([[1.0]]).to(self.device), ea.dtype)
        if hasattr(m, 'time_embed_proj'):
            time_embeds = m.time_embed_proj(time_embeds)
        input_embeds = torch.cat([ea, eb[:, :1], time_embeds, image_embeds, eb[:, 1:]], dim=1).to(self.dtype)
        mp = torch.tensor([ta.shape[1] + 2, NUM_IMG_TOKENS])[None, None, :].to(self.device)

        attn = omni_attn_mask_naive(B=1, LEN=input_embeds.size(1), modalities=mp,
                                    device=self.device, inverted=True).to(input_embeds.dtype)
        out_tokens = m.mmu_generate(input_embeds=input_embeds, attention_mask=attn,
                                    max_new_tokens=self.max_new_tokens,
                                    eos_token=self.tokenizer.eos_token_id)
        out_tokens = torch.stack(out_tokens).squeeze()[None]
        text = tok.batch_decode(out_tokens, skip_special_tokens=True)[0]
        return text, {"rounds": 1, "images_generated": 0}

    @torch.no_grad()
    def infer(self, input_pil, prompt, save_prefix=None, row_idx=None):
        if self.direct and self.base_mmu:
            return self.infer_direct_mmu(input_pil, prompt)
        if self.feedback_source:
            # per-row seed: round-1 think text becomes identical across feedback conditions,
            # so B0's arms are paired (McNemar) and differ only in the fed-back image
            torch.manual_seed(fbsrc.SEED_ROUND1 + int(row_idx or 0))
        input_pils = input_pil if isinstance(input_pil, list) else [input_pil]
        input_pil = input_pils[0]
        image_latents_history = [self._encode_pixels(image) for image in input_pils]

        # The core prompt places its single image after the question. Extended
        # prompts specify the positions of all input images in the conversation.
        (text_tokens, text_tokens_null,
         modality_positions, _) = prepare_mixed_modal_gen_input(
            ["" if "<IMG>" in prompt else prompt], [""], self.tokenizer, NUM_IMG_TOKENS,
            self.bos_id, self.boi_id, self.eoi_id, self.pad_id, self.img_pad_id, self.device)
        if "<IMG>" in prompt:
            parts = prompt.split("<IMG>")
            ids = [self.bos_id]
            positions = []
            for i, part in enumerate(parts):
                if i:
                    positions.append([len(ids) + 1, NUM_IMG_TOKENS])
                    ids.extend([self.boi_id, *([self.img_pad_id] * NUM_IMG_TOKENS), self.eoi_id])
                ids.extend(self.tokenizer(part, add_special_tokens=False).input_ids)
            text_tokens = torch.tensor([ids], device=self.device)
            modality_positions = torch.tensor([positions], device=self.device)
        text_history = self.tokenizer.batch_decode(text_tokens)[0].replace("[PAD]", "")
        text_history_null = self.tokenizer.batch_decode(text_tokens_null)[0].replace("[PAD]", "")

        modality_positions_history = modality_positions
        responses = []
        n_images_generated = 0
        hit_token_cap = False

        for round_i in range(3):  # question->thought0, [image], thought1->answer (+1 spare)
            input_ids = self.tokenizer(text_history, add_special_tokens=False).input_ids
            attn = omni_attn_mask_naive(1, len(input_ids), modality_positions_history,
                                        self.device).to(self.dtype)
            forced_round = self.direct and round_i == 1
            if forced_round:
                # forced answer: text only (the model otherwise sometimes writes <|image_pad|> runs)
                self.model.forward_und_only = self._text_only_forward
            if self.feedback_source and round_i > 0:
                # re-align the post-feedback rounds' RNG across conditions: the gen arm
                # consumed draws for the ODE sampling that the substitute arms skip
                torch.manual_seed(fbsrc.SEED_ROUND2 + int(row_idx or 0) + round_i)
            try:
                response = self.model.mm_generate(
                    input_ids=input_ids,
                    image_latents=torch.cat(image_latents_history, dim=0).to(self.dtype),
                    attention_mask=attn,
                    # timestep of the context images: 1.0 = clean, as in training (given images
                    # t=1.0) and in Show-o2's MMU path. Upstream inference_mixed_modality.py
                    # passes zeros (= pure noise); our runs before 2026-11-22 inherited that.
                    t=torch.full((len(image_latents_history),), self.und_t).to(self.device),
                    modality_positions=modality_positions_history,
                    tokenizer=self.tokenizer,
                    max_new_tokens=64 if forced_round else self.max_new_tokens,
                    boi_token=self.boi_id,
                    temperature=self.temperature,
                    device=self.device,
                )
            finally:
                if forced_round:
                    del self.model.forward_und_only  # back to the class method
            responses.append(response)
            text_history += response
            # Log cap hits explicitly (the 2026-07 run's 500-token cap silently turned
            # long thoughts into empty predictions -- docs/sft_diagnostic_vilau_showo2.md §2)
            if len(self.tokenizer(response, add_special_tokens=False).input_ids) >= self.max_new_tokens:
                hit_token_cap = True

            if self.direct:
                # direct-VQA baseline: never enter the image branch. If the model
                # emitted <|vision_start|>, replace it with "<answer>" and let it finish
                # (forced answer, as in the SN direct runs). Before 2026-11-21 the text so far
                # was taken as the answer, which left 7-69% of predictions empty.
                if (round_i == 0 and self.direct_force_answer
                        and text_history.endswith("<|vision_start|>")):
                    cue = "\n<answer>"
                    text_history = text_history[: -len("<|vision_start|>")] + cue
                    responses[-1] = response[: -len("<|vision_start|>")] + cue
                    continue
                break

            if round_i == 0 and self.force_image and not text_history.endswith("<|vision_start|>"):
                # The 1.5B model emits <|vision_start|> unreliably under the
                # eval prompt (options + answer-format instruction shift it off
                # the training distribution). Force the image branch so that
                # 100% of samples exercise the thinking-image path -- this is
                # what makes the standard-vs-latent feedback comparison clean
                # (both modes inject the image at the identical position).
                clean = response.split("<answer>")[0].replace("<|im_end|>", "").rstrip()
                text_history = text_history[: len(text_history) - len(response)] + clean + "<|vision_start|>"
                responses[-1] = clean + "<|vision_start|>"

            if not text_history.endswith("<|vision_start|>"):
                break  # finished (answer emitted) or ran out of tokens

            # ---- generate the thinking image conditioned on the full context ----
            strip = lambda s: s[len("<|im_start|>"):] if s.startswith("<|im_start|>") else s
            text_history = strip(text_history)[: -len("<|vision_start|>")]
            text_history_null = strip(text_history_null)
            if text_history_null.endswith("<|vision_start|>"):
                text_history_null = text_history_null[: -len("<|vision_start|>")]

            (bt, bt_null, bmp, bmp_null) = prepare_mixed_modal_gen_input(
                [text_history], [text_history_null], self.tokenizer, NUM_IMG_TOKENS,
                self.bos_id, self.boi_id, self.eoi_id, self.pad_id, self.img_pad_id, self.device)
            text_history = self.tokenizer.batch_decode(bt)[0].replace("[PAD]", "")
            text_history_null = self.tokenizer.batch_decode(bt_null)[0].replace("[PAD]", "")

            bmp = torch.cat([modality_positions_history, bmp], dim=1)
            modality_positions_history = copy.deepcopy(bmp)
            image_suffix = "" if n_images_generated == 0 else str(n_images_generated)

            if self.feedback_source and self.feedback_source != "gen":
                # B0 substitution: z_gen's only consumer is the fed-back latent, so the
                # ODE sampling is skipped outright (text bookkeeping above already put the
                # image slot into the context). The oracle image goes through
                # _encode_pixels, i.e. the same pad/center-crop transform as the input.
                synth = fbsrc.make_feedback(input_pil, self.fb_boxes[row_idx], row_idx,
                                            self.feedback_source, res=IMAGE_SIZE)
                if save_prefix:
                    synth.save(f"{save_prefix}_think{image_suffix}.png")
                image_latents_history.append(self._encode_pixels(synth))
                n_images_generated += 1
                continue

            z = torch.randn((1, IMAGE_LATENT_DIM, LATENT_H * PATCH_SIZE,
                             LATENT_W * PATCH_SIZE)).to(self.dtype).to(self.device)
            z_null = z.clone().repeat(len(image_latents_history) + 1, 1, 1, 1)
            z = torch.cat([*image_latents_history, z], dim=0)
            bmp_null_full = torch.zeros_like(bmp).long()
            bmp_null_full[:] = torch.tensor([2, NUM_IMG_TOKENS]).to(self.device)

            z_all = torch.cat([z, z_null], dim=0)
            tt = torch.cat([bt, bt_null], dim=0)
            mp = torch.cat([bmp, bmp_null_full], dim=0)
            block_mask = omni_attn_mask_naive(tt.shape[0], tt.shape[1], mp,
                                              self.device).to(self.dtype)
            model_kwargs = dict(
                text_tokens=tt, attention_mask=block_mask, modality_positions=mp,
                output_hidden_states=True, max_seq_len=max(MAX_SEQ_LEN, tt.shape[1]),
                guidance_scale=self.guidance_scale, only_denoise_last_image=True,
            )
            sample_fn = self.sampler.sample_ode(
                sampling_method="euler", num_steps=self.num_inference_steps,
                atol=1e-6, rtol=1e-3, reverse=False, time_shifting_factor=3.0)
            samples = sample_fn(z_all, self.model.t2i_generate, **model_kwargs)[-1]
            samples = torch.chunk(samples, 2)[0]
            z_gen = samples[-1:]
            n_images_generated += 1

            pix = None
            if not self.latent_mode or save_prefix:
                pix = self.vae.batch_decode(z_gen.unsqueeze(2))          # [1,3,1,H,W]
            if save_prefix:
                import numpy as np
                from PIL import Image as PILImage
                arr = (pix[0, :, 0].float().add(1).mul(127.5).clamp(0, 255)
                       .permute(1, 2, 0).cpu().numpy().astype(np.uint8))
                PILImage.fromarray(arr).save(f"{save_prefix}_think{image_suffix}.png")
            if self.latent_mode:
                image_latents_history.append(z_gen)          # native: no pixel round-trip
            else:
                z_re = self.vae.sample(pix.to(self.dtype)).squeeze(2)    # re-encode
                image_latents_history.append(z_re)

        # direct: a forced answer continues the same text ("...<answer>" + "B</answer>")
        full = ("" if self.direct else "\n").join(responses)
        return full, {"rounds": len(responses), "images_generated": n_images_generated,
                      "hit_token_cap": hit_token_cap}


def run_eval(args):
    fb_boxes = None
    if args.feedback_source and fbsrc.needs_boxes(args.feedback_source):
        fb_boxes = fbsrc.load_boxes(args.box_file)
        print(f"Feedback source {args.feedback_source}: {len(fb_boxes)} GT boxes "
              f"from {args.box_file}", flush=True)
    inferencer = Showo2InterleavedInferencer(
        args.model_path, latent_mode=args.latent, guidance_scale=args.cfg,
        num_inference_steps=args.num_timesteps, max_new_tokens=args.max_new_tokens,
        direct=args.direct, base_mmu=args.base_mmu,
        direct_force_answer=not args.no_force_answer, und_t=args.und_t,
        pad_images=args.pad_images or os.environ.get("LUMM_PAD_IMAGES", "0") == "1",
        feedback_source=args.feedback_source, fb_boxes=fb_boxes)
    print("Inferencer ready.", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = out_dir / "samples"
    if not args.direct:
        sample_dir.mkdir(exist_ok=True)

    for ds_name in args.datasets:
        df = load_dataset(ds_name)
        if fb_boxes is not None:
            # fail loudly up front: a partially covered benchmark would silently mix
            # oracle and error rows (B0 ships boxes for VStarBench only, 191/191)
            missing = [i for i in range(len(df)) if i not in fb_boxes]
            if missing:
                raise SystemExit(
                    f"--feedback-source {args.feedback_source}: {args.box_file} misses "
                    f"{len(missing)}/{len(df)} idxs of {ds_name} (first: {missing[:5]})")
        indices = list(range(len(df)))
        if args.sample_n:
            indices = sample_indices(len(df), args.sample_n)
        if args.num_workers > 1:
            indices = indices[args.worker_id::args.num_workers]
            print(f"Worker {args.worker_id}/{args.num_workers}: {len(indices)} samples", flush=True)
        if args.max_items:
            indices = indices[:args.max_items]

        out_file = out_dir / f"{ds_name}_worker{args.worker_id}.jsonl"
        done_idxs = load_done_idxs(out_file)
        results = []
        t0 = time.time()

        for step, idx in enumerate(indices):
            if idx in done_idxs:
                continue
            row = df.iloc[idx]
            extended = is_ext(row)
            try:
                if extended:
                    img, prompt = ext_image_inputs(row)
                else:
                    img, prompt = load_input_image(row), build_prompt(row)
            except Exception:
                rec = {"idx": idx, "pred": "", "gold": "", "ok": False, "error": "image_decode"}
                results.append(rec); append_result(out_file, rec)
                continue

            gold = str(row.get("answer", "")).strip().upper()
            print(f"\n[{ds_name} {step+1}/{len(indices)} (idx={idx})] gold={gold} | "
                  f"Q={str(row.get('question',''))[:60]}", flush=True)
            try:
                t_s = time.time()
                sp = None if args.direct else str(sample_dir / f"{ds_name}_{idx}")
                output, meta = inferencer.infer(img, prompt, save_prefix=sp, row_idx=idx)
                dt = time.time() - t_s
                if meta["images_generated"] and step < args.save_images_n:
                    input_dir = Path(args.save_images_dir) if args.save_images_dir else sample_dir
                    input_dir.mkdir(parents=True, exist_ok=True)
                    first_image = img[0] if isinstance(img, list) else img
                    first_image.save(input_dir / f"{ds_name}_{idx}_input.png")
                if extended:
                    pred, ok = ext_answer(output), None
                else:
                    pred = extract_answer_with_options(output, row)
                    ok = pred == gold if gold else None
                status = "ok" if ok else ("WRONG" if ok is False else "?")
                print(f"  pred={pred} ({status}) in {dt:.1f}s | rounds={meta['rounds']} "
                      f"imgs={meta['images_generated']}", flush=True)
                rec = {"idx": idx, "pred": pred, "gold": gold, "ok": ok, "dt": dt,
                       "output_tail": output[-(4000 if extended else 500):], "output": output, "images_generated": meta["images_generated"],
                       "hit_token_cap": meta.get("hit_token_cap", False)}
                if args.feedback_source:
                    rec["feedback_source"] = args.feedback_source
            except Exception as e:
                import traceback; traceback.print_exc()
                if "OutOfMemoryError" in type(e).__name__:
                    # Infrastructure failure, not a wrong answer: leave the row unwritten so a
                    # resume pass retries it. Recording pred="" scored 9 maze items wrong in
                    # v2fix_vilausft3p_standard before this (2026-11-26), and resume-by-idx meant
                    # they were never retried.
                    torch.cuda.empty_cache()
                    print(f"  OOM on idx={idx}: row left unwritten for a resume pass", flush=True)
                    continue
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
            "total_time": total, "model_path": args.model_path,
            "latent_mode": args.latent, "cfg": args.cfg,
            # self-documenting protocol: on 2026-11-26 a finished results dir gave no way to
            # tell whether --pad-images had been passed (v2 checkpoints must be evaluated
            # without it, v3 with it -- see scripts/queue_full_eval.sh)
            "pad_images": bool(args.pad_images or os.environ.get("LUMM_PAD_IMAGES", "0") == "1"),
            "direct": args.direct, "force_answer": not args.no_force_answer,
            "prompt": os.environ.get("LUMM_PROMPT", ""),
            "multi_image": os.environ.get("LUMM_MULTI_IMAGE", ""),
            "und_t": args.und_t,
            "feedback_source": args.feedback_source or "",
            "box_file": args.box_file if args.feedback_source else "",
        }
        with open(out_dir / f"{ds_name}_worker{args.worker_id}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Show-o2 interleaved-CoT eval")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--model-path",
                    default=f"{LUMM_ROOT}/unified_latent_x/runs/showo2_sft_v2/"
                            "ckpt/checkpoint-final/unwrapped_model")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--direct", action="store_true",
                    help="direct-VQA baseline: no thinking-image generation at all")
    ap.add_argument("--no-force-answer", action="store_true",
                    help="with --direct: old behaviour, stop at <|vision_start|> without an answer")
    ap.add_argument("--base-mmu", action="store_true",
                    help="with --direct: use Show-o2's official MMU chat format "
                         "(required for the BASE checkpoint)")
    ap.add_argument("--latent", action="store_true",
                    help="direct latent feedback (native path); default is decode->re-encode")
    ap.add_argument("--pad-images", action="store_true",
                    help="pad inputs to square instead of center-cropping (v3 checkpoints; or LUMM_PAD_IMAGES=1)")
    ap.add_argument("--und-t", type=float, default=1.0,
                    help="timestep tag of context images when generating text (0.0 = pre-2026-11-22 runs)")
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--num-timesteps", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=1024,
                    help=">=1024: jigsaw-style thoughts reach ~900 tokens; 500 silently "
                         "cut them off before <answer> (see diagnostic doc)")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--sample-n", type=int, default=0, help="evaluate N evenly spaced items per dataset")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--max-items", type=int, default=0,
                    help="cap items per dataset for this worker (0 = all)")
    ap.add_argument("--save-images-dir", default="",
                    help="where to save optional input images (default <output-dir>/samples)")
    ap.add_argument("--save-images-n", type=int, default=10**9,
                    help="save input images for the first N items per dataset; generated images are always saved")
    ap.add_argument("--feedback-source", choices=list(fbsrc.SOURCES), default=None,
                    help="B0 oracle-feedback intervention: per-row seeded standard run with "
                         "the fed-back thinking image substituted (annot/crop/randannot/"
                         "randcrop read --box-file; 'gen' is the seeded paired baseline)")
    ap.add_argument("--box-file",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "vstar_boxes.json"),
                    help="GT boxes JSON keyed by row idx (B0: covers VStarBench only)")
    args = ap.parse_args()
    if args.feedback_source and (args.latent or args.direct or args.base_mmu):
        ap.error("--feedback-source substitutes the standard pixel feedback; "
                 "drop --latent/--direct/--base-mmu")
    run_eval(args)


if __name__ == "__main__":
    main()
