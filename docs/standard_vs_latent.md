# Standard vs Latent — code-level annotations

`unified_latent_x` runs ThinkMorph in two interchangeable modes that share the
same diffusion denoiser but differ in **how the denoised thinking-image is
written back into the LLM KV cache**:

- **Standard** (default, `latent_mode=False`): denoised latent → VAE decode →
  pixel image → VAE re-encode + VIT encode → KV cache.
  This is exactly the official ThinkMorph / Bagel pipeline.
- **Latent**   (`latent_mode=True`): denoised latent → `vae2llm` projection →
  KV cache. Skips the VAE decode, VAE re-encode and the VIT branch entirely.

Both modes coexist in **two independent code paths** in this repo:

1. The **Bagel-derived path** used by our fast eval driver
   (`scripts/eval_thinkmorph_fast.py`).
2. The **VLMEvalKit_Thinkmorph path** (the official VLMEvalKit fork shipped
   with the ThinkMorph release) — used by `run.py --model thinkmorph` /
   `--model thinkmorph_latent`.

Below is a line-by-line map of where each mode lives.

---

## 1. Bagel-derived path

Files involved:

- [`bagel_repo/inferencer.py`](../bagel_repo/inferencer.py) — the shared
  `InterleaveInferencer` + the `latent_mode` branch.
- [`scripts/test_interleaved_gen.py`](../scripts/test_interleaved_gen.py) —
  the `DeviceAwareInferencer` subclass which adds the latent-only
  `gen_raw_latent` / `_feed_raw_latent` helpers.
- [`scripts/eval_thinkmorph_fast.py`](../scripts/eval_thinkmorph_fast.py) —
  CLI driver that exposes the `--latent` flag.

### Shared diffusion / text generation (mode-agnostic)

| Function                                  | File                                      | Lines      | Purpose                            |
|-------------------------------------------|-------------------------------------------|------------|------------------------------------|
| `gen_text`                                | `bagel_repo/inferencer.py`                | shared     | sample text autoregressively       |
| `gen_image` (diffusion + VAE decode)      | `bagel_repo/inferencer.py`                | L102–       | Standard image generation          |
| `gen_raw_latent` (diffusion only)         | `scripts/test_interleaved_gen.py`         | **L184–L221** | Latent: same diffusion, returns raw patchified latent (no VAE decode) |

### Standard branch (default)

| Item                                  | File                              | Lines     |
|---------------------------------------|-----------------------------------|-----------|
| `update_context_image` (VAE + VIT)    | `bagel_repo/inferencer.py`        | **L64–L101** |
| `gen_image` (incl. VAE decode)        | `bagel_repo/inferencer.py`        | **L102–L205** |
| Branch body inside `interleave_inference` | `bagel_repo/inferencer.py`    | **L297–L315** |

The Standard branch (L297–L315) calls `gen_image(...)` to denoise + VAE-decode
to a PIL image, then `update_context_image(...)` to re-encode through VAE +
VIT back into the KV cache.

### Latent branch (`latent_mode=True`)

| Item                                  | File                                   | Lines     |
|---------------------------------------|----------------------------------------|-----------|
| `latent_mode` parameter declaration   | `bagel_repo/inferencer.py`             | **L230–L232** |
| Branch body inside `interleave_inference` | `bagel_repo/inferencer.py`         | **L277–L296** |
| `gen_raw_latent` (diffusion-only)     | `scripts/test_interleaved_gen.py`      | **L184–L221** |
| `_feed_raw_latent` (vae2llm → KV cache) | `scripts/test_interleaved_gen.py`    | **L237–L320** |
| `model.vae2llm(...)` projection call  | `scripts/test_interleaved_gen.py`      | **L288**    |

The branch in `interleave_inference` (L279–L296) is:

```python
# bagel_repo/inferencer.py, lines 277-296
if latent_mode:
    # Latent: denoised latent -> vae2llm -> KV cache (no VAE decode, no VIT)
    raw_latent = self.gen_raw_latent(
        image_shapes, gen_context,
        cfg_text_precontext=cfg_text_context, cfg_img_precontext=cfg_img_context,
        ...,
        enable_taylorseer=enable_taylorseer,
    )
    output_list.append(("RAW_LATENT", tuple(raw_latent.shape)))
    gen_context = self._feed_raw_latent(raw_latent, image_shapes, gen_context)
else:
    # Standard: denoised latent -> VAE decode -> pixel -> VAE encode + VIT encode -> KV cache
    img = self.gen_image(...)
    output_list.append(img)
    img_input = self.vae_transform.resize_transform(pil_img2rgb(img))
    gen_context = self.update_context_image(img_input, gen_context, vae=not understanding_output)
```

### CLI wiring

| Item                              | File                                  | Lines     |
|-----------------------------------|---------------------------------------|-----------|
| `--latent` argparse flag          | `scripts/eval_thinkmorph_fast.py`     | **L356–L358** |
| Passed into `interleave_inference`| `scripts/eval_thinkmorph_fast.py`     | **L240** (`latent_mode=args.latent`) |
| Logged to summary JSON            | `scripts/eval_thinkmorph_fast.py`     | **L332**    |

---

## 2. VLMEvalKit_Thinkmorph path

Files involved:

- [`VLMEvalKit_Thinkmorph/vlmeval/vlm/thinkmorph/inferencer.py`](../VLMEvalKit_Thinkmorph/vlmeval/vlm/thinkmorph/inferencer.py)
  — contains both Standard and Latent helpers **in the same file**.
- [`VLMEvalKit_Thinkmorph/vlmeval/vlm/ThinkMorph.py`](../VLMEvalKit_Thinkmorph/vlmeval/vlm/ThinkMorph.py)
  — the VLMEvalKit wrapper class.
- [`VLMEvalKit_Thinkmorph/vlmeval/config.py`](../VLMEvalKit_Thinkmorph/vlmeval/config.py)
  — registers the `thinkmorph` and `thinkmorph_latent` model keys.

### Shared diffusion / text generation (mode-agnostic)

| Function                             | File                                                          | Lines     |
|--------------------------------------|---------------------------------------------------------------|-----------|
| `update_context_text`                | `vlmeval/vlm/thinkmorph/inferencer.py`                        | **L44–L64**  |
| `gen_text` (with KV-cache snapshot fix) | `vlmeval/vlm/thinkmorph/inferencer.py`                     | **L415–L455** |
| `reset_taylorseer_state` (fix)       | `vlmeval/vlm/thinkmorph/inferencer.py`                        | **L337–L353** |

> `gen_text` (L415–L455) contains a non-obvious correctness fix: at L420–L426
> it snapshots each layer's `past_key_values` length before sampling, and at
> L438–L446 it truncates the cache back to that length after sampling. Without
> this, `update_context_text(gen_text, ...)` in `interleave_inference` would
> double-count the freshly sampled tokens (their KV is already in the cache
> from `generate_text`'s autoregressive loop), which used to crash with a KV
> shape-mismatch the moment the next image was rendered.

### Standard branch (default)

| Item                                  | File                                      | Lines     |
|---------------------------------------|-------------------------------------------|-----------|
| `update_context_image` (VAE + VIT)    | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L67–L101** |
| `gen_image` (diffusion + VAE decode)  | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L104–L178** |
| Branch body in `interleave_inference` | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L539–L558** |
| Registry entry `"thinkmorph"`         | `vlmeval/config.py`                       | **L1376–L1388** |

### Latent branch (`latent_mode=True`)

| Item                                       | File                                      | Lines     |
|--------------------------------------------|-------------------------------------------|-----------|
| `gen_raw_latent` (diffusion only)          | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L180–L246** |
| `feed_raw_latent` (vae2llm → KV cache)     | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L248–L335** |
| `model.vae2llm(...)` projection call       | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L305**    |
| `latent_mode` parameter in `interleave_inference` | `vlmeval/vlm/thinkmorph/inferencer.py` | **L473** |
| Branch body in `interleave_inference`      | `vlmeval/vlm/thinkmorph/inferencer.py`    | **L518–L537** |
| Registry entry `"thinkmorph_latent"`       | `vlmeval/config.py`                       | **L1389–L1401** |
| `ThinkMorph.__init__` reads `latent_mode`  | `vlmeval/vlm/ThinkMorph.py`               | **L202**    |
| Pass-through to `interleave_inference`     | `vlmeval/vlm/ThinkMorph.py`               | **L364**    |

The branch in `interleave_inference` (L518–L558 of the VLMEvalKit copy) is:

```python
# VLMEvalKit_Thinkmorph/vlmeval/vlm/thinkmorph/inferencer.py, lines 518-558
if "<image_start>" in gen_text:
    if latent_mode:
        raw_latent = self.gen_raw_latent(
            image_shapes, gen_context,
            cfg_text_precontext=cfg_text_context, cfg_img_precontext=cfg_img_context,
            ...,
            enable_taylorseer=enable_taylorseer,
        )
        if enable_taylorseer:
            self.reset_taylorseer_state()
        output_list.append(("RAW_LATENT", tuple(raw_latent.shape)))
        gen_context = self.feed_raw_latent(raw_latent, image_shapes, gen_context)
    else:
        img = self.gen_image(
            image_shapes, gen_context,
            cfg_text_precontext=cfg_text_context, cfg_img_precontext=cfg_img_context,
            ...,
            enable_taylorseer=enable_taylorseer,
        )
        if enable_taylorseer:
            self.reset_taylorseer_state()
        output_list.append(img)
        img_input = self.vae_transform.resize_transform(pil_img2rgb(img))
        gen_context = self.update_context_image(img_input, gen_context, vae=not understanding_output)
    rounds += 1
```

### CLI / registry wiring

```python
# VLMEvalKit_Thinkmorph/vlmeval/config.py, lines 1376-1401
thinkmorph_series = {
    "thinkmorph": partial(
        ThinkMorph,
        model_path=_THINKMORPH_LOCAL_CKPT,
        think=True, understanding_output=False,
        temperature=0.3, max_think_token_n=4096,
        save_dir="outputs", batch_size=1,
        use_torch_compile=False, enable_taylorseer=True,
    ),                                            # ← Standard
    "thinkmorph_latent": partial(
        ThinkMorph,
        model_path=_THINKMORPH_LOCAL_CKPT,
        think=True, understanding_output=False,
        temperature=0.3, max_think_token_n=4096,
        save_dir="outputs_latent", batch_size=1,
        use_torch_compile=False, enable_taylorseer=True,
        latent_mode=True,                         # ← Latent
    ),
    ...
}
```

Pick the mode at the CLI:

```bash
# Standard (paper setting)
python run.py --model thinkmorph        --data VStarBench --mode infer

# Latent (this repo's contribution)
python run.py --model thinkmorph_latent --data VStarBench --mode infer
```

---

## 3. Why the two paths exist

| Path                | Tradeoff                                                                 |
|---------------------|--------------------------------------------------------------------------|
| Bagel-derived (`eval_thinkmorph_fast.py`) | Lighter, easy to instrument, accepts our `--latent` switch, used for fast iteration on the latent design |
| VLMEvalKit_Thinkmorph (`run.py`)          | The benchmark suite used by the ThinkMorph paper (VSP, VisPuzzle, ChartQA, VStar, BLINK-J, MMVP, SAT, BLINK, CV-Bench), with built-in judges; results are directly comparable to numbers in the paper |

Both paths produce the **same Standard pipeline** (the Bagel reference) and
the **same Latent pipeline** (denoised latent → `vae2llm` → KV cache, skipping
VAE decode + VIT), so any accuracy gap between them is from scorer / sampling
randomness, not from a different inference path.

## 4. Why results differ between Standard and Latent

Standard gives the model **two views** of the thinking image:
1. VAE features from the regenerated pixel image (`forward_cache_update_vae`),
2. VIT features from the same pixel image (`forward_cache_update_vit`).

Latent gives **one view** — the generation-side patchified latent projected
through `vae2llm`. Fine-grained appearance questions (color/material in
VStarBench's `direct_attributes`, low-level perception in MMVP) tend to favour
Standard. Spatial/relative questions (VStarBench `relative_position`,
SAT_circular) come out roughly tied or slightly in Latent's favour.

Latent is also ~20–30 % faster wall-clock because it skips the VAE decoder
and the entire VIT pass.
