"""PixelUMM zero-shot grounded-generation probe (no fine-tuning).

PixelUMM only releases VLM (image->text) and T2I (text->image) surfaces; it was
never trained to generate an image conditioned on an *input image* in context.
This probe hand-rolls the Bagel-style interleaved orchestration its KV-cache
API allows: prefill [ChatML prefix, <soi> input-image pixels <eoi>, question,
assistant text], then force <soi> + prepare_pixel_noise + generate_image on the
full cache. Question: is the generated image grounded in the input image at
all? Only if yes is a ThinkMorph-style SFT worth doing.

Per sample, three variants:
  reconstruct  instruction asks to reproduce the input image (strongest test)
  forced       benchmark question + a forced bridge "zoom into the relevant
               region:", then image
  freegen      model first free-generates reasoning text, then forced image

Each variant saves input/think images + text to <out>/<idx>_<variant>_*.
With --answer-after, the think image is fed back (uint8 round trip, und
branch) and an answer is decoded — a preview of our "standard" mode.

Run on the server (pixelumm env):
  python3 scripts/pixelumm_probe.py --indices 0 1 2 3 4
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(__file__))
PIXELUMM_ROOT = os.environ.get(
    "PIXELUMM_ROOT",
    os.path.join(os.environ.get("LUMM_THIRD_PARTY", ""), "PixelUMM"))
sys.path.insert(0, PIXELUMM_ROOT)

from eval_common import load_dataset, decode_image, build_prompt  # noqa: E402

TARGET_GEN_AREA = 480 * 832  # T2I training ballpark


def to_device(d, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def gen_size_for(img):
    w, h = img.size
    scale = (TARGET_GEN_AREA / (w * h)) ** 0.5
    H = max(64, int(round(h * scale / 16)) * 16)
    W = max(64, int(round(w * scale / 16)) * 16)
    return H, W


def resize_vlm(img, patch_size):
    from data.pixelumm_smart_resize import smart_resize_pixels
    from eval.vlm.release_preprocess_contract import IMAGE_VLM_CONTRACT
    import torchvision.transforms.functional as TF
    th, tw = smart_resize_pixels(
        img.height, img.width, factor=patch_size,
        min_pixels=IMAGE_VLM_CONTRACT.min_image_pixels,
        max_pixels=IMAGE_VLM_CONTRACT.max_image_tokens * patch_size ** 2)
    return TF.resize(img, [th, tw], interpolation=TF.InterpolationMode.BICUBIC,
                     antialias=True)


def pixels_to_pil(pixels, H, W, ps):
    from PIL import Image
    img = pixels.float().cpu().reshape(H // ps, W // ps, ps, ps, 3)
    img = img.permute(0, 2, 1, 3, 4).reshape(H, W, 3)
    img = ((img.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).numpy()
    return Image.fromarray(img)


class Prober:
    def __init__(self, model, tokenizer, new_token_ids, device, args):
        self.m, self.tok, self.nti = model, tokenizer, new_token_ids
        self.dev, self.args = device, args
        from modeling.pixelumm.qwen3_navit import NaiveCache
        self.NaiveCache = NaiveCache
        self.n_layers = model.config.llm_config.num_hidden_layers
        self.ps = model.config.patch_size

    # -- cache-building primitives -------------------------------------------
    def _upd_text_ids(self, st, token_ids):
        if not token_ids:
            return
        kv, kv_lens, ropes = st
        inp, kv_lens, ropes = self.m._prepare_token_ids_as_text_cache_input(
            kv_lens, ropes, [list(token_ids)])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv = self.m.forward_cache_update_text(kv, **to_device(inp, self.dev))
        st[:] = [kv, kv_lens, ropes]

    def _upd_delim(self, st, which):
        kv, kv_lens, ropes = st
        inp, kv_lens, ropes = self.m.prepare_visual_delimiter_tokens(
            kv_lens, ropes, self.nti, delimiter=which)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv = self.m.forward_cache_update_text(kv, **to_device(inp, self.dev))
        st[:] = [kv, kv_lens, ropes]

    def _upd_image_und(self, st, pil_img):
        self._upd_delim(st, "start")
        kv, kv_lens, ropes = st
        inp, kv_lens, ropes = self.m.prepare_pixel_images(
            curr_kvlens=kv_lens, curr_rope=ropes, images=[pil_img])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv = self.m.forward_cache_update_pixel(kv, **to_device(inp, self.dev))
        st[:] = [kv, kv_lens, ropes]
        self._upd_delim(st, "end")

    def _gen_text(self, st, start_token_id, max_new):
        """Greedy-decode from start token; cache is updated in place by the
        model, so advance our kv_lens/ropes bookkeeping by the fed length."""
        kv, kv_lens, ropes = st
        start_inp = self.m.prepare_text_start_tokens(kv_lens, ropes, [start_token_id])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            token_ids, meta = self.m.generate_text(
                past_key_values=kv, max_length=max_new, do_sample=False,
                temperature=1e-5, end_token_id=self.nti["eos_token_id"],
                return_generation_metadata=True, **to_device(start_inp, self.dev))
        ids = token_ids.squeeze(-1).cpu().tolist()
        n_fed = len(ids)  # every returned token was fed through the cache
        st[:] = [kv, [kv_lens[0] + n_fed], [ropes[0] + n_fed]]
        out = [t for t in ids if t != self.nti["eos_token_id"]]
        if out and out[0] == start_token_id:
            out = out[1:]
        if out and out[0] == self.nti["bos_token_id"]:
            out = out[1:]
        return self.tok.decode(out, skip_special_tokens=True), meta["hit_end_token"]

    # -- cfg-text uncond branch: the empty-caption T2I shell (training dropout
    #    target), exactly as train/eval_utils.py::_generate_t2i_one builds it.
    def _uncond_noise_input(self, image_size):
        kv = self.NaiveCache(self.n_layers)
        kv_lens, ropes = [0], [0]
        inp, kv_lens, ropes = self.m.prepare_text_to_visual_chatml_prompts(
            curr_kvlens=kv_lens, curr_rope=ropes, prompts=[""],
            tokenizer=self.tok, new_token_ids=self.nti)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv = self.m.forward_cache_update_text(kv, **to_device(inp, self.dev))
        st = [kv, kv_lens, ropes]
        self._upd_delim(st, "start")
        kv, kv_lens, ropes = st
        noise = self.m.prepare_pixel_noise(
            curr_kvlens=kv_lens, curr_rope=ropes, image_sizes=[image_size],
            visual_start_prefilled=True)
        noise = to_device(noise, self.dev)
        return dict(
            cfg_text_past_key_values=kv,
            cfg_text_packed_position_ids=noise["packed_position_ids"],
            cfg_text_packed_query_indexes=noise["packed_indexes"],
            cfg_text_key_values_lens=noise["key_values_lens"],
            cfg_text_packed_key_value_indexes=noise["packed_key_value_indexes"])

    def _gen_image(self, st, image_size, cfg=None):
        cfg = self.args.cfg if cfg is None else cfg
        # T2I contract: EOS, then one causal <soi>, then bidirectional noise.
        self._upd_text_ids(st, [self.nti["eos_token_id"]])
        self._upd_delim(st, "start")
        kv, kv_lens, ropes = st
        noise = self.m.prepare_pixel_noise(
            curr_kvlens=kv_lens, curr_rope=ropes, image_sizes=[image_size],
            visual_start_prefilled=True)
        noise = to_device(noise, self.dev)
        noise["packed_init_noises"] = noise["packed_init_noises"].float()
        cfg_kwargs = {}
        if cfg > 1.0:
            cfg_kwargs = self._uncond_noise_input(image_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            unpacked = self.m.generate_image(
                past_key_values=kv,
                num_timesteps=self.args.steps, timestep_shift=self.args.shift,
                sampler="dpm-solver", cfg_text_scale=cfg,
                cfg_img_scale=1.0, cfg_interval=(0.0, 1.0),
                cfg_renorm_min=0.0, cfg_renorm_type="none",
                **cfg_kwargs, **noise)
        H, W = image_size
        return pixels_to_pil(unpacked[0], H, W, self.ps)

    # -- one probe variant ---------------------------------------------------
    # Variant suffix "_nocfg" -> cfg_text_scale=1.0 (no CFG extrapolation).
    # Variant prefix "textonly" -> I2T ChatML shell + question but NO input
    # image in the KV: isolates "gen head in I2T shell" from "und-image KV".
    def run(self, pil_in, instruction, variant):
        cfg = 1.0 if variant.endswith("_nocfg") else None
        variant = variant.removesuffix("_nocfg")
        st = [self.NaiveCache(self.n_layers), [0], [0]]
        kv, kv_lens, ropes = st
        inp, kv_lens, ropes = self.m.prepare_image_to_text_chatml_prefixes(
            curr_kvlens=kv_lens, curr_rope=ropes, tokenizer=self.tok)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv = self.m.forward_cache_update_text(kv, **to_device(inp, self.dev))
        st[:] = [kv, kv_lens, ropes]
        if variant != "textonly":
            self._upd_image_und(st, pil_in)

        suffix_ids = self.m._image_to_text_chatml_suffix_ids(self.tok, instruction)
        gen_text = ""
        if variant == "freegen":
            self._upd_text_ids(st, suffix_ids[:-1])
            gen_text, _ = self._gen_text(st, suffix_ids[-1], self.args.max_think_tokens)
            bridge = "\nNow I will generate a zoomed-in view of that region:"
        else:
            self._upd_text_ids(st, suffix_ids)
            bridge = ("Here is an exact reproduction of the given image:"
                      if variant == "reconstruct" else
                      "Let me generate a zoomed-in view of the region of the "
                      "image most relevant to this question:")
        self._upd_text_ids(st, self.m._encode_prompt_text(self.tok, bridge))

        image_size = gen_size_for(pil_in)
        think_img = self._gen_image(st, image_size, cfg=cfg)

        answer = ""
        if self.args.answer_after:
            # uint8 round-trip feedback through the und branch ("standard")
            self._upd_image_und(st, think_img)
            tail = "\nBased on this view, my final answer is:"
            tail_ids = self.m._encode_prompt_text(self.tok, tail)
            self._upd_text_ids(st, tail_ids[:-1])
            answer, _ = self._gen_text(st, tail_ids[-1], 64)
        return think_img, gen_text, answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.path.join(
        os.environ.get("LUMM_MODELS", ""), "PixelUMM"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataset", default="VStarBench")
    ap.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+",
                    default=["reconstruct", "forced", "freegen"])
    ap.add_argument("--out", default="results/pixelumm_probe")
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--max-think-tokens", type=int, default=160)
    ap.add_argument("--answer-after", action="store_true", default=True)
    ap.add_argument("--t2i-sanity", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from train.release_checkpoint import (
        DEFAULT_RELEASE_CONFIG, load_released_model)
    cfg_path = args.config or str(DEFAULT_RELEASE_CONFIG)
    torch.manual_seed(args.seed)
    released = load_released_model(
        args.model_path, config_path=cfg_path, device="cuda:0", dtype="bf16")
    model = released.model
    device = next(model.parameters()).device
    pr = Prober(model, released.tokenizer, released.new_token_ids, device, args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"Model ready: {args.model_path}", flush=True)

    with torch.inference_mode():
        if args.t2i_sanity:
            from train.eval_utils import _generate_t2i_one
            t0 = time.time()
            img = _generate_t2i_one(
                model, released.tokenizer, released.new_token_ids,
                "a red apple on a wooden table, studio lighting",
                (480, 832), device, args.steps, args.shift, "dpm-solver",
                args.cfg, 1.0, (0.0, 1.0), "none")
            img.save(out / "t2i_sanity.png")
            print(f"t2i sanity saved ({time.time()-t0:.0f}s)", flush=True)

        df = load_dataset(args.dataset)
        records = []
        for idx in args.indices:
            row = df.iloc[idx]
            raw = decode_image(row["image"])
            pil_in = resize_vlm(raw.convert("RGB"), pr.ps)
            prompt = build_prompt(row)
            gold = str(row.get("answer", "")).strip().upper()
            pil_in.save(out / f"{idx:05d}_input.png")
            for variant in args.variants:
                instr = ("Please reproduce the given image exactly as it is."
                         if variant == "reconstruct" else prompt)
                t0 = time.time()
                try:
                    think, gen_text, answer = pr.run(pil_in, instr, variant)
                    dt = time.time() - t0
                    think.save(out / f"{idx:05d}_{variant}_think.png")
                    (out / f"{idx:05d}_{variant}_text.txt").write_text(
                        f"INSTR: {instr}\n\nFREEGEN: {gen_text}\n\nANSWER: {answer}\n")
                    rec = {"idx": idx, "variant": variant, "gold": gold,
                           "answer": answer.strip()[:200], "dt": round(dt, 1),
                           "gen_text": gen_text[:300]}
                    print(f"[{idx} {variant}] {dt:.0f}s gold={gold} "
                          f"ans={answer.strip()[:60]!r}", flush=True)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    rec = {"idx": idx, "variant": variant, "error": str(e)[:300]}
                records.append(rec)
        (out / "records.json").write_text(json.dumps(records, indent=2))
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
