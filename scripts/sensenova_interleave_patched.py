"""interleave_gen with a switchable thinking-image feedback path, for the
latent-vs-standard comparison on SenseNova-U1 (NEO-unify, encoder-free).

This is a line-faithful copy of
`sensenova_u1/models/neo_unify/modeling_neo_chat.py::NEOChatModel.interleave_gen`
(OpenSenseNova/SenseNova-U1 @ main, Apache-2.0) with these deliberate diffs:

1. `feedback_mode` controls how a generated thinking image re-enters the
   conversation KV cache (upstream behavior = "native"):
     - "native": float bf16 pixels -> ImageNet-renorm -> understanding-branch
       extract_feature. No quantization, no file round-trip. (Upstream code.)
     - "pixel":  STRICT pixel round-trip: quantize to uint8 (as if the image
       were decoded, saved and reloaded) before the same und-branch re-encode.
       This matches what "standard" means in our Bagel/VILA-U/Show-o2 evals.
     - "latent": skip the pixel rendering + und-branch re-encode entirely and
       feed the GENERATION-branch features of the final denoised prediction
       (exactly what the LM consumed at the last flow step, minus the timestep
       embedding) into the und token positions.
2. `max_images` is respected (upstream re-hardcodes it to 10 after the arg).
3. Returns a third value `meta` (n_images, hit_max_tokens, n_text_tokens,
   per-image seconds).
4. `verbose` default off; no streaming prints.
5. `img_cap_policy`: what happens when the model asks for an image after
   `max_images` are used. Needed for direct/think (max_images=0): with upstream
   "stop" the first image request ends the output before any answer is written.
     - "stop" (upstream): end generation.
     - "mask": mask the image-start token (and "<image" written as text) and let
       the model keep writing. Smoke 2026-11-10: often loops to the token cap.
     - "conclude": on the first request, force a closing cue ("</think>" inside a
       think block, else "Therefore, the final answer is"), keep masking images,
       and stop `conclude_max_tokens` tokens later.

Everything else (CFG caches, denoising loop, attention masks, indexes) is
unchanged -- keep it that way so "native" reproduces upstream exactly.
"""
from __future__ import annotations

import math
import time

import torch

from sensenova_u1.models.neo_unify.conversation import get_conv_template
from sensenova_u1.models.neo_unify.modeling_neo_chat import (
    build_abs_positions_from_grid_hw,
    clear_flash_kv_cache,
    prepare_flash_kv_cache,
)
from sensenova_u1.models.neo_unify.utils import load_image_native

FEEDBACK_MODES = ("native", "pixel", "latent")
IMG_CAP_POLICIES = ("stop", "mask", "conclude")


@torch.no_grad()
def interleave_gen_patched(
        self,
        tokenizer,
        prompt,
        images=None,
        generation_config=None,
        cfg_scale=1.0,
        img_cfg_scale=1.0,
        cfg_norm='none',
        max_images=10,
        enable_timestep_shift=True,
        timestep_shift=1.0,
        image_size=(256, 256),
        num_steps=30,
        IMG_START_TOKEN='<img>',
        IMG_END_TOKEN='</img>',
        IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
        method='euler',
        cfg_interval=(0, 1),
        t_eps=0.02,
        verbose=False,
        system_message='',
        think_mode=False,
        seed=0,
        feedback_mode='native',          # <-- ours
        max_new_tokens=None,             # <-- ours (overrides generation_config)
        img_cap_policy="stop",           # <-- ours (see diff 5)
        conclude_max_tokens=512,         # <-- ours (see diff 5)
):
    assert img_cap_policy in IMG_CAP_POLICIES, img_cap_policy
    assert feedback_mode in FEEDBACK_MODES, feedback_mode
    self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    self.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
    self.config.t_eps = t_eps

    if isinstance(image_size, tuple):
        image_size_list = [image_size] * max(max_images, 1)
    elif isinstance(image_size, list) and isinstance(image_size[0], tuple):
        image_size_list = image_size
        if len(image_size) < max_images:
            image_size_list += [image_size_list[-1]] * (max_images - len(image_size_list))
    else:
        assert False, "image size should be a tuple or a list of tuple"

    if max_new_tokens is None:
        if generation_config and getattr(generation_config, 'max_new_tokens', None) is not None:
            max_new_tokens = generation_config.max_new_tokens
        else:
            max_new_tokens = 8192

    current_generated_tokens = 0

    if images is None:
        images = []

    template = get_conv_template(self.template)
    template.system_message = self.system_message
    eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

    image_token_count = prompt.count('<image>')
    assert len(images) >= image_token_count
    if len(images) > image_token_count:
        prompt = "<image>\n" * (len(images) - image_token_count) + prompt

    pixel_values = []
    grid_hw = []
    for image in images:
        cur_pixel_values, cur_grid_hw = load_image_native(
            image, self.patch_size, self.downsample_ratio, min_pixels=512 * 512,
            max_pixels=min(2048 * 2048, (4096 * 4096) // max(1, len(images))), upscale=False)
        grid_hw.append(cur_grid_hw.to(self.device))
        pixel_values.append(cur_pixel_values.to(self.device).to(torch.bfloat16))

    merge_size = int(1 / self.downsample_ratio)
    pv_tensor = torch.cat(pixel_values) if pixel_values else None
    ghw_tensor = torch.cat(grid_hw) if grid_hw else None

    # Condition
    template_cond = get_conv_template(self.template)
    template_cond.system_message = system_message
    template_cond.append_message(template_cond.roles[0], prompt)
    template_cond.append_message(template_cond.roles[1], None)
    query_cond = template_cond.get_prompt()

    if not think_mode:
        query_cond = query_cond + '<think>\n\n</think>\n\n'

    def replace_image_tokens(query, grid_hw_list):
        for i in range(len(grid_hw_list)):
            num_patch_token = int(grid_hw_list[i][0, 0] * grid_hw_list[i][0, 1] * self.downsample_ratio ** 2)
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_patch_token + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)
        return query

    query_cond = replace_image_tokens(query_cond, grid_hw)
    input_embeds_cond, indexes_cond, attention_mask_cond = self._build_it2i_inputs(
        tokenizer, query_cond, pv_tensor, ghw_tensor)

    outputs_cond = self.language_model(
        inputs_embeds=input_embeds_cond, indexes=indexes_cond,
        attention_mask=attention_mask_cond, use_cache=True)
    past_key_values_cond = outputs_cond.past_key_values
    t_index_cond = indexes_cond[0].max().item()

    # Initialize Text Uncondition Cache
    question_text_uncondition = '<image>' * len(images)
    template_tu = get_conv_template(self.template)
    template_tu.system_message = self.system_message
    template_tu.append_message(template_tu.roles[0], question_text_uncondition)
    template_tu.append_message(template_tu.roles[1], None)
    query_text_uncond = template_tu.get_prompt()
    query_text_uncond = replace_image_tokens(query_text_uncond, grid_hw)

    input_embeds_tu, indexes_tu, attention_mask_tu = self._build_it2i_inputs(
        tokenizer, query_text_uncond, pv_tensor, ghw_tensor)
    outputs_tu = self.language_model(
        inputs_embeds=input_embeds_tu, indexes=indexes_tu,
        attention_mask=attention_mask_tu, use_cache=True)
    past_key_values_tu = outputs_tu.past_key_values
    t_index_tu = indexes_tu[0].max().item()

    # Initialize Img (ALL) Uncondition Cache
    query_img_uncond = self._build_t2i_query("", append_text=IMG_START_TOKEN)
    input_embeds_iu, indexes_iu, attention_mask_iu = self._build_it2i_inputs(tokenizer, query_img_uncond)
    outputs_iu = self.language_model(
        inputs_embeds=input_embeds_iu, indexes=indexes_iu,
        attention_mask=attention_mask_iu, use_cache=True)
    past_key_values_iu = outputs_iu.past_key_values

    generated_text = ""
    generated_images = []
    img_count = 0
    image_seconds = []
    hit_max_tokens = False
    n_img_suppressed = 0
    # img_cap_policy state (diff 5). Direct mode prefills an empty think block, so it starts closed.
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    lt_id = tokenizer.encode("<", add_special_tokens=False)[0]
    image_word_id = tokenizer.encode("<image", add_special_tokens=False)[-1]
    think_closed = not think_mode
    last_tok = None
    forced = []
    concluded_at = None

    def pick(logits):
        nonlocal n_img_suppressed, think_closed, last_tok, concluded_at
        if forced:
            tok = forced.pop(0)
        else:
            tok = torch.argmax(logits, dim=-1)
            if img_cap_policy != "stop" and img_count >= max_images:
                if tok.item() == self.img_start_token_id:
                    n_img_suppressed += 1
                    if img_cap_policy == "conclude" and concluded_at is None:
                        concluded_at = current_generated_tokens
                        cue = "\n</think>\n\n" if not think_closed else "\n\nTherefore, the final answer is"
                        forced.extend(torch.tensor([i], device=logits.device)
                                      for i in tokenizer.encode(cue, add_special_tokens=False))
                        tok = forced.pop(0)
                if not forced and tok.item() in (self.img_start_token_id, image_word_id):
                    # mask the image-start token, and "<image" written out as text (`<image555>` loops)
                    logits = logits.clone()
                    logits[:, self.img_start_token_id] = float("-inf")
                    if last_tok == lt_id:
                        logits[:, image_word_id] = float("-inf")
                    tok = torch.argmax(logits, dim=-1)
        last_tok = tok.item()
        think_closed = think_closed or last_tok == think_end_id
        return tok

    next_token = pick(outputs_cond.logits[:, -1, :])

    generator = torch.Generator(self.device).manual_seed(seed)
    while True:
        # text generation
        gen_tokens = []
        while True:
            token_item = next_token.item()
            if token_item == eos_token_id or token_item == self.img_start_token_id:
                break
            gen_tokens.append(token_item)
            current_generated_tokens += 1

            self.language_model.model.current_index = t_index_cond
            outputs_cond = self.language_model(
                input_ids=next_token.unsqueeze(0),
                past_key_values=past_key_values_cond,
                use_cache=True
            )
            past_key_values_cond = outputs_cond.past_key_values
            t_index_cond += 1
            next_token = pick(outputs_cond.logits[:, -1, :])

            if current_generated_tokens >= max_new_tokens or (
                    concluded_at is not None and current_generated_tokens - concluded_at >= conclude_max_tokens):
                hit_max_tokens = True
                break

        if len(gen_tokens) > 0:
            generated_text += tokenizer.decode(gen_tokens, skip_special_tokens=True)

        if next_token.item() == eos_token_id or hit_max_tokens:
            break

        if next_token.item() == self.img_start_token_id:
            if img_count >= max_images:
                break
            t_img_start = time.time()

            generated_text += "<image>"
            if verbose:
                print(f"\n[image {img_count + 1}] diffusing ({feedback_mode})...", flush=True)

            # Add the img_start_token for condition and text_uncondition branch
            self.language_model.model.current_index = t_index_cond
            outputs_cond = self.language_model(
                input_ids=next_token.unsqueeze(0), past_key_values=past_key_values_cond, use_cache=True)
            past_key_values_cond = outputs_cond.past_key_values
            t_index_cond += 1

            self.language_model.model.current_index = t_index_tu
            outputs_tu = self.language_model(
                input_ids=next_token.unsqueeze(0), past_key_values=past_key_values_tu, use_cache=True)
            past_key_values_tu = outputs_tu.past_key_values
            t_index_tu += 1

            image_size = image_size_list[img_count]
            # Image Generation
            token_h = image_size[1] // (self.patch_size * merge_size)
            token_w = image_size[0] // (self.patch_size * merge_size)
            device = self.device

            indexes_image_condition = self._build_t2i_image_indexes(token_h, token_w, t_index_cond + 1, device=device)
            indexes_image_text_uncondition = self._build_t2i_image_indexes(token_h, token_w, t_index_tu + 1, device=device)
            indexes_image_img_uncondition = self._build_t2i_image_indexes(token_h, token_w, indexes_iu[0].max() + 1, device=device)

            grid_h = image_size[1] // self.patch_size
            grid_w = image_size[0] // self.patch_size
            gen_grid_hw = torch.tensor([[grid_h, grid_w]], device=device)

            noise_scale = self.noise_scale
            if self.noise_scale_mode in ("resolution", "dynamic", 'dynamic_sqrt'):
                base = float(self.noise_scale_base_image_seq_len)
                noise_scale = math.sqrt((grid_h * grid_w) / (merge_size ** 2) / base) * float(self.noise_scale)
                if self.noise_scale_mode == 'dynamic_sqrt':
                    noise_scale = math.sqrt(noise_scale)
            noise_scale = min(noise_scale, self.noise_scale_max_value)
            image_prediction = noise_scale * torch.randn(
                (1, 3, image_size[1], image_size[0]), device=device,
                dtype=outputs_cond.logits.dtype, generator=generator)

            past_key_values_cond_cfg = past_key_values_cond
            past_key_values_tu_cfg = past_key_values_tu
            past_key_values_iu_cfg = past_key_values_iu

            attention_mask_condition = {"full_attention": None}
            attention_mask_text_uncondition = {"full_attention": None}
            attention_mask_img_uncondition = {"full_attention": None}

            prepare_flash_kv_cache(past_key_values_cond_cfg, current_len=token_h * token_w, batch_size=1)
            prepare_flash_kv_cache(past_key_values_tu_cfg, current_len=token_h * token_w, batch_size=1)
            prepare_flash_kv_cache(past_key_values_iu_cfg, current_len=token_h * token_w, batch_size=1)

            timesteps = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
            if enable_timestep_shift:
                timesteps = self._apply_time_schedule(timesteps, token_h * token_w, timestep_shift)

            for step_i in range(num_steps):
                t = timesteps[step_i]
                t_next = timesteps[step_i + 1]

                z = self.patchify(image_prediction, self.patch_size * merge_size)
                image_input = self.patchify(image_prediction, self.patch_size, channel_first=True)
                image_embeds = self.extract_feature(
                    image_input.view(1 * grid_h * grid_w, -1), gen_model=True, grid_hw=gen_grid_hw
                ).view(1, token_h * token_w, -1)
                t_expanded = t.expand(token_h * token_w)
                timestep_embeddings = self.fm_modules['timestep_embedder'](t_expanded).view(1, token_h * token_w, -1)
                if self.add_noise_scale_embedding:
                    noise_scale_tensor = torch.full_like(t_expanded, noise_scale / self.noise_scale_max_value)
                    noise_embeddings = self.fm_modules['noise_scale_embedder'](noise_scale_tensor).view(1, token_h * token_w, -1)
                    timestep_embeddings += noise_embeddings
                image_embeds = image_embeds + timestep_embeddings

                use_cfg = (t > cfg_interval[0] and t < cfg_interval[1]) or cfg_interval[0] == 0
                out_cond = self._t2i_predict_v(
                    image_embeds, indexes_image_condition, attention_mask_condition,
                    past_key_values_cond_cfg, t, z, image_token_num=token_h * token_w,
                    timestep_embeddings=timestep_embeddings, image_size=image_size)
                if not use_cfg:
                    v_pred = out_cond
                elif cfg_scale == 1 and img_cfg_scale == 1:
                    v_pred = out_cond
                elif img_cfg_scale == 1:
                    out_img_cond = self._t2i_predict_v(
                        image_embeds, indexes_image_text_uncondition, attention_mask_text_uncondition,
                        past_key_values_tu_cfg, t, z, image_token_num=token_h * token_w,
                        timestep_embeddings=timestep_embeddings, image_size=image_size)
                    v_pred = out_img_cond + cfg_scale * (out_cond - out_img_cond)
                elif cfg_scale == img_cfg_scale:
                    out_uncond = self._t2i_predict_v(
                        image_embeds, indexes_image_img_uncondition, attention_mask_img_uncondition,
                        past_key_values_iu_cfg, t, z, image_token_num=token_h * token_w,
                        timestep_embeddings=timestep_embeddings, image_size=image_size)
                    v_pred = out_uncond + cfg_scale * (out_cond - out_uncond)
                else:
                    out_img_cond = self._t2i_predict_v(
                        image_embeds, indexes_image_text_uncondition, attention_mask_text_uncondition,
                        past_key_values_tu_cfg, t, z, image_token_num=token_h * token_w,
                        timestep_embeddings=timestep_embeddings, image_size=image_size)
                    out_uncond = self._t2i_predict_v(
                        image_embeds, indexes_image_img_uncondition, attention_mask_img_uncondition,
                        past_key_values_iu_cfg, t, z, image_token_num=token_h * token_w,
                        timestep_embeddings=timestep_embeddings, image_size=image_size)
                    v_pred = (
                        out_uncond
                        + cfg_scale * (out_cond - out_img_cond)
                        + img_cfg_scale * (out_img_cond - out_uncond)
                    )
                if (cfg_scale > 1 or img_cfg_scale > 1 and use_cfg):
                    if cfg_norm == 'global':
                        norm_v_condition = torch.norm(out_cond, dim=(1, 2), keepdim=True)
                        norm_v_cfg = torch.norm(v_pred, dim=(1, 2), keepdim=True)
                        scale = (norm_v_condition / (norm_v_cfg + 1e-8)).clamp(min=0, max=1.0)
                        v_pred = v_pred * scale
                    elif cfg_norm == 'channel':
                        norm_v_condition = torch.norm(out_cond, dim=-1, keepdim=True)
                        norm_v_cfg = torch.norm(v_pred, dim=-1, keepdim=True)
                        scale = (norm_v_condition / (norm_v_cfg + 1e-8)).clamp(min=0, max=1.0)
                        v_pred = v_pred * scale

                z = z + (t_next - t) * v_pred
                image_prediction = self.unpatchify(z, self.patch_size * merge_size, image_size[1], image_size[0])

            generated_images.append(image_prediction)

            clear_flash_kv_cache(past_key_values_cond_cfg)
            clear_flash_kv_cache(past_key_values_tu_cfg)
            clear_flash_kv_cache(past_key_values_iu_cfg)

            img_count += 1

            # ---------------- feedback into the conversation cache ----------------
            # (the only block that differs across feedback modes)
            ps = self.patch_size
            if feedback_mode == 'latent':
                # Generation-branch features of the final denoised prediction: the
                # same featurization the LM consumed at the last flow step (without
                # the timestep embedding). No pixel rendering, no und re-encode.
                gen_input = self.patchify(image_prediction.to(torch.bfloat16), ps, channel_first=True)
                vit_embeds = self.extract_feature(
                    gen_input.view(grid_h * grid_w, -1), gen_model=True, grid_hw=gen_grid_hw
                ).view(1, token_h * token_w, -1)
            else:
                if feedback_mode == 'pixel':
                    # strict pixel round-trip: quantize exactly as _to_pil/PNG would
                    arr = ((image_prediction[0].float().clamp(-1, 1) + 1) / 2 * 255).round().clamp(0, 255).to(torch.uint8)
                    pred_img = ((arr.to(torch.float32) / 255.0) * 2 - 1).to(torch.bfloat16).unsqueeze(0)
                else:  # native (upstream): float pixels straight through
                    pred_img = image_prediction[0].unsqueeze(0).to(torch.bfloat16)
                # re-encode via the understanding branch (upstream code)
                raw_img = pred_img * 0.5 + 0.5
                img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=raw_img.dtype, device=device).view(1, 3, 1, 1)
                img_std = torch.tensor([0.229, 0.224, 0.225], dtype=raw_img.dtype, device=device).view(1, 3, 1, 1)
                und_img = (raw_img - img_mean) / img_std
                c, h, w = und_img[0].shape
                p_grid_h = h // ps
                p_grid_w = w // ps
                flatten_pixel_values = (
                    und_img[0].view(c, p_grid_h, ps, p_grid_w, ps)
                    .permute(1, 3, 0, 2, 4)
                    .reshape(p_grid_h * p_grid_w, c * ps ** 2)
                )
                vit_embeds = self.extract_feature(flatten_pixel_values, grid_hw=gen_grid_hw[:1]).unsqueeze(0)
            # -----------------------------------------------------------------------

            img_end_id = tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
            img_end_embed = self.language_model.get_input_embeddings()(torch.tensor([[img_end_id]], device=device))
            inputs_embeds_img = torch.cat([vit_embeds, img_end_embed], dim=1)  # (1, N + 1, C)

            N_img_tokens = vit_embeds.shape[1]
            abs_pos_w, abs_pos_h = build_abs_positions_from_grid_hw(
                gen_grid_hw[:1] // int(1 / self.downsample_ratio), device=device)

            def append_image_to_cache(cache, t_idx):
                past_len = cache.get_seq_length()
                tgt_len = N_img_tokens + 1

                t_indexes = torch.zeros(tgt_len, dtype=torch.long, device=device)
                t_indexes[:N_img_tokens] = t_idx + 1
                t_indexes[N_img_tokens] = t_idx + 2

                h_indexes = torch.zeros(tgt_len, dtype=torch.long, device=device)
                w_indexes = torch.zeros(tgt_len, dtype=torch.long, device=device)
                h_indexes[:N_img_tokens] = abs_pos_h
                w_indexes[:N_img_tokens] = abs_pos_w

                indexes = torch.stack([t_indexes, h_indexes, w_indexes], dim=0)

                mask = torch.zeros(1, 1, tgt_len, past_len + tgt_len, device=device)
                mask[0, 0, :N_img_tokens, past_len + N_img_tokens] = float('-inf')
                attention_mask_dict = {"full_attention": mask}

                outputs = self.language_model(
                    inputs_embeds=inputs_embeds_img,
                    indexes=indexes,
                    attention_mask=attention_mask_dict,
                    past_key_values=cache,
                    use_cache=True
                )
                return outputs, t_idx + 2

            outputs_cond, t_index_cond = append_image_to_cache(past_key_values_cond, t_index_cond)
            outputs_tu, t_index_tu = append_image_to_cache(past_key_values_tu, t_index_tu)

            next_token = pick(outputs_cond.logits[:, -1, :])
            image_seconds.append(time.time() - t_img_start)

    meta = {
        "n_images": img_count,
        "hit_max_tokens": hit_max_tokens,
        "n_text_tokens": current_generated_tokens,
        "image_seconds": [round(s, 1) for s in image_seconds],
        "feedback_mode": feedback_mode,
        "n_img_suppressed": n_img_suppressed,
        "concluded": concluded_at is not None,
    }
    return generated_text, generated_images, meta
