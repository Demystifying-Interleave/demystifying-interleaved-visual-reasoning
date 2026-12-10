"""Benchmark eval driver for the ThinkMorph-SFT'd VILA-U checkpoint.

Interleaved inference (mirrors the SFT data format):
  round 1: [input_image, prompt] -> generate text, stopping at <im_start> (the
           model was trained to emit <think>...</think><im_start> then an image)
  image  : generate 256 RQ codes conditioned on the FULL multimodal context
           (input image features + prompt + think text + <im_start>), CFG
           against an unconditional sequence -- uses VILA-U's patched
           transformers image-generation path with inputs_embeds
  round 2: [input_image, thinking_image, rebuilt conversation] -> answer text
           - standard mode: thinking image decoded to pixels then re-encoded
             through the normal encode_images path (pixel round-trip)
           - latent mode:   thinking image's generation embeddings fed directly
             via the encode_images monkeypatch (no pixel round-trip; the
             pattern validated in vilau_interleave.py)

Output: same JSONL schema / worker sharding / resume semantics as
eval_thinkmorph_fast.py, so the big-table aggregation scripts work unchanged.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

LUMM_ROOT = os.environ.get("LUMM_ROOT", str(Path(__file__).resolve().parents[2]))

sys.path.insert(0, f"{LUMM_ROOT}/third_party/vila-u")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from PIL import Image

from eval_common import (
    load_dataset, decode_image, load_input_image, build_prompt, extract_answer_with_options,
    load_done_idxs, append_result, ext_answer, ext_image_inputs, is_ext, sample_indices,
)
from vilau_text import direct_text_plan, force_answer_prefix, think_core as _think_core
import feedback_source as fbsrc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demystify"))
import gt_images as G  # noqa: E402  (--hint readability check, issue #5 D3)

import vila_u
from vila_u import conversation as conversation_lib
from vila_u.constants import IMAGE_TOKEN_INDEX
from vila_u.mm_utils import process_images, tokenizer_image_token
from vila_u.utils.tokenizer import tokenize_conversation
from transformers import StoppingCriteria, StoppingCriteriaList


class StopOnToken(StoppingCriteria):
    def __init__(self, token_id):
        self.token_id = token_id

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids[0, -1].item() == self.token_id


class VilaUInterleavedInferencer:
    def __init__(self, model_path, latent_mode=False, cfg=3.0,
                 max_think_tokens=1024, max_answer_tokens=1024, temperature=0.3,
                 direct=False, force_image=True, direct_force_answer=False,
                 direct_stop_at_image=False, force_answer_tokens=64,
                 feedback_source=None, fb_boxes=None):
        # B0 oracle-feedback intervention (feedback_source.py): standard pathway only
        assert not (feedback_source and (latent_mode or direct)), \
            "--feedback-source substitutes the standard pixel feedback"
        self.feedback_source = feedback_source
        self.fb_boxes = fb_boxes
        # --hint (issue #5 D3, direct only): (tensor, sentence) of an oracle image fed as a 2nd INPUT image,
        # set per row by infer(); None = the usual single-image prompt
        self._hint = None
        self.direct = direct
        self.force_image = force_image
        # direct-mode answer protocol (both off by default: a run without these flags is
        # byte-identical to the pre-2026-11-26 driver, which the queued sweeps rely on)
        self.direct_force_answer = direct_force_answer
        self.direct_stop_at_image = direct_stop_at_image
        self.force_answer_tokens = force_answer_tokens
        self.model = vila_u.load(model_path)
        self.latent_mode = latent_mode
        self.cfg = cfg
        self.max_think_tokens = max_think_tokens
        self.max_answer_tokens = max_answer_tokens
        self.temperature = temperature

        m = self.model
        self.vocab_size = m.llm.vocab_size
        self.im_start_id = self.vocab_size - 4   # <im_start>
        self.im_end_id = self.vocab_size - 3     # <im_end>
        self.n_img_tokens = m.vision_tower.image_tokens
        self.dtype = m.dtype

    def _user_turn(self, input_imgs, prompt):
        """(user message, image batch) of the question turn: the input image, plus the --hint image and its
        sentence right after it when a hint is set (same layout as _round2's two-image prompt)."""
        image_token = "<im_start><image><im_end>"
        if "<IMG>" in prompt:
            return prompt.replace("<IMG>", image_token), input_imgs
        if self._hint is None:
            return f"{image_token}\n{prompt}", input_imgs
        ht, txt = self._hint
        return f"{image_token}\n{image_token}\n{txt}\n{prompt}", torch.cat([input_imgs, ht.unsqueeze(0)])

    # ---------------- round 1: text until <im_start> ----------------
    def _round1(self, input_img_tensor, prompt):
        m = self.model
        conv = conversation_lib.default_conversation.copy()
        msg, imgs = self._user_turn(input_img_tensor, prompt)
        conv.append_message(conv.roles[0], msg)
        conv.append_message(conv.roles[1], None)
        text = conv.get_prompt()
        input_ids = tokenizer_image_token(text, m.tokenizer, return_tensors="pt").unsqueeze(0).cuda()

        (_, _, attn, _, inputs_embeds, _) = m.prepare_inputs_labels_for_multimodal(
            input_ids, None, torch.ones_like(input_ids, dtype=torch.bool), None, None,
            imgs.to(self.dtype).cuda(),
        )
        # In direct mode the image token is normally NOT a stop point: generation runs on past
        # it and whatever follows is kept, which is the pre-2026-11-26 behaviour. With
        # --direct-stop-at-image the thought ends there instead, matching eval_showo2_fast.py
        # (Show-o2's mm_generate always stops at <|vision_start|>).
        stop = (None if (self.direct and not self.direct_stop_at_image)
                else StoppingCriteriaList([StopOnToken(self.im_start_id)]))
        out = m.llm.generate(
            inputs_embeds=inputs_embeds.to(self.dtype),
            attention_mask=attn,
            do_sample=True, temperature=self.temperature,
            max_new_tokens=self.max_think_tokens,
            stopping_criteria=stop,
            pad_token_id=m.tokenizer.pad_token_id or m.tokenizer.eos_token_id,
        )
        new_ids = out[0]
        stopped_at_image = new_ids[-1].item() == self.im_start_id
        # emitted anywhere, not just at the end: in direct mode without a stopping criterion
        # the model reaches for an image mid-stream and keeps going. Recorded per row so the
        # "direct is out of distribution" rate is a measured column, not an inference.
        image_token_emitted = self.im_start_id in new_ids.tolist()
        think_text = m.tokenizer.decode(
            [t for t in new_ids.tolist() if t < self.vocab_size - 4], skip_special_tokens=True
        ).strip()
        return think_text, stopped_at_image, inputs_embeds, new_ids, image_token_emitted

    # -------- image generation conditioned on the full context --------
    def _gen_image(self, ctx_embeds, gen_ids):
        """Hand-rolled version of VILA-U's patched image-token generation loop
        (transformers generation/utils.py + modeling_llama.py) -- the patched
        HF generate() requires input_ids at every step and crashes when started
        from inputs_embeds, which we need for full-multimodal-context
        conditioning. cond = round-1 context embeds + generated think-token
        embeds (ending in <im_start>); uncond = ' ' + <vi_start> (same CFG
        trick as generate_image_content)."""
        m = self.model
        vt = m.vision_tower.vision_tower
        vt.rqtransformer.eval()
        tok_embed = m.llm.get_input_embeddings()
        cond = torch.cat([ctx_embeds[0], tok_embed(gen_ids.cuda())], dim=0)

        uncond_ids = tokenize_conversation(
            [{"from": "human", "value": " "}], m.tokenizer,
            add_generation_prompt=True, image_generation=True,
        ).cuda()
        uncond = tok_embed(uncond_ids)

        L = max(cond.shape[0], uncond.shape[0])
        d = cond.shape[-1]
        embeds = torch.zeros((2, L, d), dtype=self.dtype).cuda()
        attn = torch.zeros((2, L), dtype=torch.bool).cuda()
        embeds[0, -cond.shape[0]:] = cond
        attn[0, -cond.shape[0]:] = True
        embeds[1, -uncond.shape[0]:] = uncond
        attn[1, -uncond.shape[0]:] = True

        image_ids = []
        past = None
        step_embeds = embeds
        for _ in range(self.n_img_tokens):
            out = m.llm.model(
                inputs_embeds=step_embeds,
                attention_mask=attn,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            hidden_last = out[0][:, -1:, :]
            _, code = vt.rqtransformer.generate(hidden_last, vt.rqvaesiglip, self.cfg)
            image_ids.append(code)
            # next-step input embedding = projected cumulative code embedding,
            # exactly what patched LlamaModel.forward does with image_ids[-1]
            e = vt.rqtransformer.embed_with_model_aux(code, vt.rqvaesiglip)
            step_embeds = m.mm_projector(torch.cumsum(e, dim=-2)[:, :, -1, :]).to(self.dtype)
            attn = torch.cat([attn, torch.ones((2, 1), dtype=torch.bool).cuda()], dim=1)

        codes = torch.cat(image_ids, dim=1)                      # [2, n, depth]
        emb = torch.cumsum(vt.rqtransformer.embed_with_model_aux(codes, vt.rqvaesiglip), dim=-2)[:, :, -1, :]
        emb_c, codes_c = emb[:1], codes[:1]

        sq = int(self.n_img_tokens ** 0.5)
        pix = vt.rqvaesiglip.decode(emb_c.reshape(1, sq, sq, -1).to(self.dtype))
        pix = pix.to(torch.float32).add_(1).mul_(127.5).clamp_(0, 255)
        pil = Image.fromarray(pix[0].permute(1, 2, 0).to("cpu", torch.uint8).numpy())
        return emb_c, codes_c, pil

    # ------------- direct mode: forced <answer> continuation -------------
    def _direct_answer(self, input_img_tensor, prompt, prefix):
        """Continue generation from `prefix` (the thought plus an opened <answer> tag) with the
        input image only -- no thinking image, so this stays a direct-VQA baseline. Mirrors
        _round2's prompt assembly minus the second image. Returns only the new text."""
        m = self.model
        conv = conversation_lib.default_conversation.copy()
        msg, imgs = self._user_turn(input_img_tensor, prompt)
        conv.append_message(conv.roles[0], msg)
        conv.append_message(conv.roles[1], None)
        input_ids = tokenizer_image_token(conv.get_prompt() + prefix, m.tokenizer,
                                          return_tensors="pt").unsqueeze(0).cuda()
        (_, _, attn, _, inputs_embeds, _) = m.prepare_inputs_labels_for_multimodal(
            input_ids, None, torch.ones_like(input_ids, dtype=torch.bool), None, None,
            imgs.to(self.dtype).cuda(),
        )
        out = m.llm.generate(
            inputs_embeds=inputs_embeds.to(self.dtype),
            attention_mask=attn,
            do_sample=True, temperature=self.temperature,
            max_new_tokens=self.force_answer_tokens,
            pad_token_id=m.tokenizer.pad_token_id or m.tokenizer.eos_token_id,
        )
        # drop the 4 image-vocab ids the way _round1 does: the model can emit <im_start>
        # again here, and it would decode to noise in the middle of the answer
        return m.tokenizer.decode(
            [t for t in out[0].tolist() if t < self.vocab_size - 4], skip_special_tokens=True
        ).strip()

    # ---------------- round 2: continue to the answer ----------------
    def _round2(self, input_img_tensor, prompt, think_text, gen_emb, gen_codes, think_pil):
        m = self.model
        conv = conversation_lib.default_conversation.copy()
        msg, input_imgs = self._user_turn(input_img_tensor, prompt)
        conv.append_message(conv.roles[0], msg)
        conv.append_message(conv.roles[1], None)
        # continue the assistant turn exactly as in the SFT data layout:
        # <think>...</think><im_start><image><im_end>\n  then the model answers
        text = conv.get_prompt() + f"<think>{_think_core(think_text)}</think><im_start><image><im_end>\n"
        input_ids = tokenizer_image_token(text, m.tokenizer, return_tensors="pt").unsqueeze(0).cuda()

        think_tensor = process_images([think_pil], m.vision_tower.image_processor, m.config)[0]
        images = torch.cat([input_imgs, think_tensor.unsqueeze(0)]).to(self.dtype).cuda()

        orig = m.encode_images
        if self.latent_mode:
            lat_feats = m.get_mm_projector()(gen_emb.to(self.dtype))

            def mixed(imgs, image_ids_):
                real, tok = orig(imgs[:-1], image_ids_[:-1])
                return torch.cat([real, lat_feats], 0), torch.cat([tok, gen_codes], 0)
            m.encode_images = mixed
        try:
            (_, _, attn, _, inputs_embeds, _) = m.prepare_inputs_labels_for_multimodal(
                input_ids, None, torch.ones_like(input_ids, dtype=torch.bool), None, None, images,
            )
            out = m.llm.generate(
                inputs_embeds=inputs_embeds.to(self.dtype),
                attention_mask=attn,
                do_sample=True, temperature=self.temperature,
                max_new_tokens=self.max_answer_tokens,
                pad_token_id=m.tokenizer.pad_token_id or m.tokenizer.eos_token_id,
            )
        finally:
            m.encode_images = orig
        answer_text = m.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        return answer_text

    # -------------------------- full pipeline --------------------------
    @torch.inference_mode()
    def infer(self, input_pil, prompt, save_prefix=None, row_idx=None, hint=None):
        m = self.model
        assert hint is None or self.direct, "--hint is a direct-mode readability check"
        self._hint = None if hint is None else (
            process_images([hint[0]], m.vision_tower.image_processor, m.config)[0], hint[1])
        if self.feedback_source:
            # per-row seed: round-1 think text becomes identical across feedback conditions,
            # so B0's arms are paired (McNemar) and differ only in the fed-back image
            torch.manual_seed(fbsrc.SEED_ROUND1 + int(row_idx or 0))
        input_pils = input_pil if isinstance(input_pil, list) else [input_pil]
        input_tensor = process_images(input_pils, m.vision_tower.image_processor, m.config)
        input_pil = input_pils[0]

        think_text, has_image, ctx_embeds, gen_ids, img_tok = self._round1(input_tensor, prompt)
        # Log cap hits explicitly: in the 2026-07 run, thoughts cut off at
        # max_think_tokens=512 silently became "no image, no answer" and were
        # indistinguishable from wrong answers (docs/sft_diagnostic_vilau_showo2.md §2).
        hit_cap = bool(gen_ids.shape[0] >= self.max_think_tokens)
        if self.direct:
            # direct-VQA baseline: never enter the image branch.
            meta = {"rounds": 1, "image_generated": False, "hit_think_cap": hit_cap,
                    "image_token_emitted": img_tok}
            # Without --force-answer this returns here, exactly as before 2026-11-26.
            action, text = direct_text_plan(think_text, self.direct_force_answer)
            meta["answer_action"] = action
            if action != "generate":
                return text, meta
            # 19.5-29.7% of v3 direct rows answer in prose with no <answer> tag and are scored
            # by a bare-letter regex on the last line, while Show-o2's direct runs force the
            # tag (0.5% untagged). Forcing it here makes the two models' direct columns the
            # same protocol -- measured 2026-11-26, see scripts/vilau_text.py.
            meta["rounds"] = 2
            return text + self._direct_answer(input_tensor, prompt, text), meta
        forced = False
        if not has_image and self.force_image:
            # The model often answers without ever emitting <im_start> (37% of v2 standard items).
            # Force the image branch, as eval_showo2_fast.py does, so every item exercises the
            # thinking-image path and standard / latent / direct differ only in the image (2026-11-22).
            think_text = f"<think>{_think_core(think_text)}</think>"
            gen_ids = torch.cat([
                m.tokenizer(think_text, add_special_tokens=False, return_tensors="pt").input_ids[0],
                torch.tensor([self.im_start_id])]).to(gen_ids.device)
            has_image = forced = True
        if not has_image:
            return think_text, {"rounds": 1, "image_generated": False, "hit_think_cap": hit_cap}

        if self.feedback_source and self.feedback_source != "gen":
            # substitute the feedback image; generation's only consumers below are
            # think_pil / the latent emb, so skipping it leaves the text trajectory
            # bit-identical and runs at near-direct speed
            gen_emb = gen_codes = None
            think_pil = fbsrc.make_feedback(input_pil, self.fb_boxes[row_idx], row_idx,
                                            self.feedback_source, res=256)
        else:
            gen_emb, gen_codes, think_pil = self._gen_image(ctx_embeds, gen_ids)
        if save_prefix:
            think_pil.save(f"{save_prefix}_think.png")
        if self.feedback_source:
            # re-align the answer round's RNG: the gen arm consumed draws for image
            # sampling that the substitute arms skip
            torch.manual_seed(fbsrc.SEED_ROUND2 + int(row_idx or 0))
        answer_text = self._round2(input_tensor, prompt, think_text, gen_emb, gen_codes, think_pil)
        full = f"<think>{_think_core(think_text)}</think>\n[thinking image {think_pil.size}]\n{answer_text}"
        return full, {"rounds": 2, "image_generated": True, "image_forced": forced, "hit_think_cap": False}


def run_eval(args):
    fb_boxes = None
    if args.feedback_source and fbsrc.needs_boxes(args.feedback_source):
        fb_boxes = fbsrc.load_boxes(args.box_file)
        print(f"Feedback source {args.feedback_source}: {len(fb_boxes)} GT boxes "
              f"from {args.box_file}", flush=True)
    inferencer = VilaUInterleavedInferencer(
        args.model_path, latent_mode=args.latent, cfg=args.cfg,
        max_think_tokens=args.max_think_tokens, max_answer_tokens=args.max_answer_tokens,
        direct=args.direct, force_image=not args.no_force_image,
        direct_force_answer=args.force_answer, direct_stop_at_image=args.direct_stop_at_image,
        force_answer_tokens=args.force_answer_tokens,
        feedback_source=args.feedback_source, fb_boxes=fb_boxes,
    )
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
                hint = None
                if args.hint:  # issue #5 D3: oracle image as a 2nd input (scripts/demystify/gt_images.py)
                    himg, htxt = G.hint_for(args.hint, ds_name, row, idx, G.load_row_images(row))
                    if himg is None:  # this kind does not exist for this bench (e.g. gt_crop off VStar)
                        continue
                    hint = (himg.convert("RGB"), htxt)
                output, meta = inferencer.infer(img, prompt, save_prefix=sp, row_idx=idx, hint=hint)
                dt = time.time() - t_s
                if meta["image_generated"] and step < args.save_images_n:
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
                      f"img={meta['image_generated']}", flush=True)
                rec = {"idx": idx, "pred": pred, "gold": gold, "ok": ok, "dt": dt,
                       "output_tail": output[-(4000 if extended else 500):], "output": output, "image_generated": meta["image_generated"],
                       "image_forced": meta.get("image_forced", False),
                       "hit_think_cap": meta.get("hit_think_cap", False)}
                for k in ("answer_action", "image_token_emitted"):
                    if k in meta:
                        rec[k] = meta[k]
                if args.feedback_source:
                    rec["feedback_source"] = args.feedback_source
                if args.hint:
                    rec["hint"] = args.hint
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
            # self-documenting protocol: on 2026-11-26 there was no way to tell from a finished
            # results dir which flags produced it (a --pad-images ambiguity on h200)
            "direct": args.direct, "force_answer": args.force_answer,
            "direct_stop_at_image": args.direct_stop_at_image,
            "force_image": not args.no_force_image,
            "prompt": os.environ.get("LUMM_PROMPT", ""),
            "multi_image": os.environ.get("LUMM_MULTI_IMAGE", ""),
            "feedback_source": args.feedback_source or "",
            "box_file": args.box_file if args.feedback_source else "",
            "hint": args.hint or "",
        }
        with open(out_dir / f"{ds_name}_worker{args.worker_id}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="VILA-U interleaved-CoT eval")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--model-path",
                    default=f"{LUMM_ROOT}/unified_latent_x/runs/vilau_sft_v2/ckpt")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--no-force-image", action="store_true",
                    help="pre-2026-11-22 behaviour: no thinking image when the model does not emit <im_start>")
    ap.add_argument("--direct", action="store_true",
                    help="direct-VQA baseline: no thinking-image generation at all")
    ap.add_argument("--force-answer", action="store_true",
                    help="direct mode: when the model writes no <answer> tag, close an open one "
                         "or continue generation from a forced '<answer>' cue. Off by default so "
                         "the finished direct/ dirs stay reproducible; results/*_directfa_* are "
                         "the runs that use it")
    ap.add_argument("--direct-stop-at-image", action="store_true",
                    help="direct mode: end the thought at <im_start> instead of generating past "
                         "it (matches Show-o2, whose generate always stops at the image token)")
    ap.add_argument("--force-answer-tokens", type=int, default=64,
                    help="budget for the forced-answer continuation")
    ap.add_argument("--latent", action="store_true",
                    help="direct latent feedback (no pixel round-trip); default is standard")
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--max-think-tokens", type=int, default=1024,
                    help=">=1024: jigsaw-style thoughts reach ~900 tokens; 512 silently "
                         "cut 45%% of them off before the image/answer (see diagnostic doc)")
    ap.add_argument("--max-answer-tokens", type=int, default=1024)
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
    ap.add_argument("--hint", default=None, choices=G.KINDS,
                    help="issue #5 D3 readability check (direct only): add the oracle image of "
                         "scripts/demystify/gt_images.py as a second INPUT image, with its one-line description")
    args = ap.parse_args()
    if args.hint and not args.direct:
        ap.error("--hint needs --direct")
    if args.feedback_source and (args.latent or args.direct):
        ap.error("--feedback-source substitutes the standard pixel feedback; "
                 "drop --latent/--direct")
    run_eval(args)


if __name__ == "__main__":
    main()
