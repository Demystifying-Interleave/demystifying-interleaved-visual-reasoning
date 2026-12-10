"""SenseNova-U1 interleaved generation, decomposed into steps so the intervention driver can stop
at the first thinking image, swap it, and continue (docs/sn_intervene_port_plan.md).

`run_interleave` composes the steps and must reproduce `sensenova_interleave_patched.
interleave_gen_patched` bit-exactly (test_sn_intervene_gpu.py G1); that Stage-1 file is NOT
edited. Code blocks below are copied from it; the comments name the block they come from.

Step API (state `st` is a dict, see `prefill`):
    st = prefill(model, tokenizer, prompt, images, ...)        system + inputs -> cond / tu / iu caches
    reason = gen_text(model, tokenizer, st)                     "img" | "eos" | "max"
    feed_img_start(model, st)                                   <img> into cond and tu
    pred = diffuse(model, st, image_size, num_steps, generator) one thinking image (no cache change)
    st["img_count"] += 1
    feed_pixels / feed_latent / feed_skip / feed_knockout(...)  image (or not) + </img>, next token picked
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from PIL import Image

IMG_START_TOKEN = '<img>'
IMG_END_TOKEN = '</img>'
IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
IMG_CAP_POLICIES = ("stop", "mask", "conclude")


# =============================================================================================
# Pure helpers (CPU-testable)
# =============================================================================================
def quantize_pred(pred):
    """[1,3,H,W] flow output -> uint8 [3,H,W], exactly as Stage-1 pixel feedback / to_pil."""
    return ((pred[0].float().clamp(-1, 1) + 1) / 2 * 255).round().clamp(0, 255).to(torch.uint8)


def uint8_to_pred(u8):
    """uint8 [3,H,W] -> the bf16 [1,3,H,W] image Stage-1 pixel feedback feeds."""
    return ((u8.to(torch.float32) / 255.0) * 2 - 1).to(torch.bfloat16).unsqueeze(0)


def pred_to_pil(pred):
    return Image.fromarray(quantize_pred(pred).permute(1, 2, 0).cpu().numpy())


def pil_to_pred(img, size):
    """PIL -> bf16 [1,3,H,W] in [-1,1] at size=(W,H) (BICUBIC if it differs); png of pred_to_pil(x)
    gives back exactly uint8_to_pred(quantize_pred(x))."""
    img = img.convert("RGB")
    if img.size != tuple(size):
        img = img.resize(tuple(size), Image.BICUBIC)
    u8 = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).contiguous()
    return uint8_to_pred(u8)


def resize_input_for_feed(img, size):
    """C7 input copy: stretched to the thinking-image size (same token count as gen; decision D2)."""
    img = img.convert("RGB")
    return img if img.size == tuple(size) else img.resize(tuple(size), Image.BICUBIC)


def und_patches(pred_img, ps):
    # from sensenova_interleave_patched.py: "re-encode via the understanding branch (upstream code)"
    device = pred_img.device
    raw_img = pred_img * 0.5 + 0.5
    img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=raw_img.dtype, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225], dtype=raw_img.dtype, device=device).view(1, 3, 1, 1)
    und_img = (raw_img - img_mean) / img_std
    c, h, w = und_img[0].shape
    p_grid_h = h // ps
    p_grid_w = w // ps
    return (und_img[0].view(c, p_grid_h, ps, p_grid_w, ps).permute(1, 3, 0, 2, 4)
            .reshape(p_grid_h * p_grid_w, c * ps ** 2))


def image_append_inputs(t_idx, abs_pos_h, abs_pos_w, past_len, device="cpu"):
    # from sensenova_interleave_patched.py append_image_to_cache (minus the forward)
    N_img_tokens = len(abs_pos_h)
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
    return indexes, mask, t_idx + 2


def end_token_inputs(t_pos, past_len, device="cpu"):
    """A lone </img> at temporal position t_pos that attends to the whole cache."""
    return (torch.tensor([[t_pos], [0], [0]], dtype=torch.long, device=device),
            torch.zeros(1, 1, 1, past_len + 1, device=device))


def _check_no_flash(cache):
    if any(hasattr(L, "flash_k_cache") for L in cache.layers):
        raise RuntimeError("cache still holds flash buffers (inside the denoising loop)")


def crop_cache(cache, keep_len):
    """Keep the first keep_len positions of every layer (transformers-5 DynamicCache)."""
    _check_no_flash(cache)
    cur = cache.get_seq_length()
    if keep_len > cur:
        raise ValueError(f"crop to {keep_len} > current length {cur}")
    for L in cache.layers:
        L.keys = L.keys[:, :, :keep_len].contiguous()
        L.values = L.values[:, :, :keep_len].contiguous()


def drop_rows(cache, start, end):
    """Remove positions [start, end) of every layer (knockout_keepend)."""
    _check_no_flash(cache)
    for L in cache.layers:
        L.keys = torch.cat([L.keys[:, :, :start], L.keys[:, :, end:]], dim=2).contiguous()
        L.values = torch.cat([L.values[:, :, :start], L.values[:, :, end:]], dim=2).contiguous()


def snapshot(st):
    """Deep copy of a generation state (caches and picker state included)."""
    return {k: copy.deepcopy(v) for k, v in st.items()}


def restore_generator(path, device):
    g = torch.Generator(device)
    g.set_state(torch.load(path))
    return g


class CapPicker:
    """The pick() closure of sensenova_interleave_patched.py (diff 5) as an object; img_count and
    the generated-token count are passed in instead of read from enclosing locals."""

    def __init__(self, tokenizer, img_start_token_id, policy, max_images, think_mode):
        assert policy in IMG_CAP_POLICIES, policy
        self.tokenizer = tokenizer
        self.img_start_token_id = img_start_token_id
        self.policy = policy
        self.max_images = max_images
        self.think_end_id = tokenizer.convert_tokens_to_ids("</think>")
        self.lt_id = tokenizer.encode("<", add_special_tokens=False)[0]
        self.image_word_id = tokenizer.encode("<image", add_special_tokens=False)[-1]
        self.think_closed = not think_mode
        self.last_tok = None
        self.forced = []
        self.concluded_at = None
        self.n_suppressed = 0

    def __deepcopy__(self, memo):
        new = copy.copy(self)  # shares the tokenizer; state below is immutable or copied
        new.forced = list(self.forced)
        return new

    def pick(self, logits, img_count, current_generated_tokens):
        if self.forced:
            tok = self.forced.pop(0)
        else:
            tok = torch.argmax(logits, dim=-1)
            if self.policy != "stop" and img_count >= self.max_images:
                if tok.item() == self.img_start_token_id:
                    self.n_suppressed += 1
                    if self.policy == "conclude" and self.concluded_at is None:
                        self.concluded_at = current_generated_tokens
                        cue = "\n</think>\n\n" if not self.think_closed else "\n\nTherefore, the final answer is"
                        self.forced.extend(torch.tensor([i], device=logits.device)
                                           for i in self.tokenizer.encode(cue, add_special_tokens=False))
                        tok = self.forced.pop(0)
                if not self.forced and tok.item() in (self.img_start_token_id, self.image_word_id):
                    logits = logits.clone()
                    logits[:, self.img_start_token_id] = float("-inf")
                    if self.last_tok == self.lt_id:
                        logits[:, self.image_word_id] = float("-inf")
                    tok = torch.argmax(logits, dim=-1)
        self.last_tok = tok.item()
        self.think_closed = self.think_closed or self.last_tok == self.think_end_id
        return tok


# =============================================================================================
# Model steps (copied blocks of interleave_gen_patched)
# =============================================================================================
@torch.no_grad()
def prefill(model, tokenizer, prompt, images=None, system_message='', think_mode=False,
            max_images=10, img_cap_policy="stop", max_new_tokens=8192, conclude_max_tokens=512):
    from sensenova_u1.models.neo_unify.conversation import get_conv_template
    from sensenova_u1.models.neo_unify.utils import load_image_native
    self = model
    self.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    self.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
    images = images or []

    template = get_conv_template(self.template)
    template.system_message = self.system_message
    eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

    image_token_count = prompt.count('<image>')
    assert len(images) >= image_token_count
    if len(images) > image_token_count:
        prompt = "<image>\n" * (len(images) - image_token_count) + prompt

    pixel_values, grid_hw = [], []
    for image in images:
        cur_pixel_values, cur_grid_hw = load_image_native(
            image, self.patch_size, self.downsample_ratio, min_pixels=512 * 512,
            max_pixels=min(2048 * 2048, (4096 * 4096) // max(1, len(images))), upscale=False)
        grid_hw.append(cur_grid_hw.to(self.device))
        pixel_values.append(cur_pixel_values.to(self.device).to(torch.bfloat16))
    pv_tensor = torch.cat(pixel_values) if pixel_values else None
    ghw_tensor = torch.cat(grid_hw) if grid_hw else None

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

    template_tu = get_conv_template(self.template)
    template_tu.system_message = self.system_message
    template_tu.append_message(template_tu.roles[0], '<image>' * len(images))
    template_tu.append_message(template_tu.roles[1], None)
    query_text_uncond = replace_image_tokens(template_tu.get_prompt(), grid_hw)
    input_embeds_tu, indexes_tu, attention_mask_tu = self._build_it2i_inputs(
        tokenizer, query_text_uncond, pv_tensor, ghw_tensor)
    outputs_tu = self.language_model(
        inputs_embeds=input_embeds_tu, indexes=indexes_tu,
        attention_mask=attention_mask_tu, use_cache=True)

    query_img_uncond = self._build_t2i_query("", append_text=IMG_START_TOKEN)
    input_embeds_iu, indexes_iu, attention_mask_iu = self._build_it2i_inputs(tokenizer, query_img_uncond)
    outputs_iu = self.language_model(
        inputs_embeds=input_embeds_iu, indexes=indexes_iu,
        attention_mask=attention_mask_iu, use_cache=True)

    picker = CapPicker(tokenizer, self.img_start_token_id, img_cap_policy, max_images, think_mode)
    st = {
        "cache_cond": outputs_cond.past_key_values, "t_cond": indexes_cond[0].max().item(),
        "cache_tu": outputs_tu.past_key_values, "t_tu": indexes_tu[0].max().item(),
        "cache_iu": outputs_iu.past_key_values, "iu_max": indexes_iu[0].max(),
        "dtype": outputs_cond.logits.dtype, "eos": eos_token_id,
        "img_end_id": tokenizer.convert_tokens_to_ids(IMG_END_TOKEN),
        "text": "", "gen_ids": [], "n_tokens": 0, "img_count": 0, "hit_max": False,
        "max_new_tokens": max_new_tokens, "conclude_max_tokens": conclude_max_tokens,
        "max_images": max_images, "image_seconds": [], "picker": picker,
    }
    st["next_token"] = picker.pick(outputs_cond.logits[:, -1, :], 0, 0)
    return st


@torch.no_grad()
def gen_text(model, tokenizer, st, forced_ids=None):
    """Greedy text until <img> / EOS / token cap. forced_ids (replay of a trace prefix): feed exactly
    these ids, still running the picker; st['forced_mismatch'] counts picks that differed."""
    self = model
    gen_tokens = []
    if forced_ids is not None:
        st["forced_mismatch"] = 0
        forced_ids = list(forced_ids)
        if not forced_ids:  # the image was requested right away
            return "forced"
        st["forced_mismatch"] += int(st["next_token"].item() != forced_ids[0])
        st["next_token"] = torch.tensor([forced_ids.pop(0)], device=st["next_token"].device)
    while True:
        token_item = st["next_token"].item()
        if token_item == st["eos"] or token_item == self.img_start_token_id:
            break
        gen_tokens.append(token_item)
        st["n_tokens"] += 1
        self.language_model.model.current_index = st["t_cond"]
        out = self.language_model(input_ids=st["next_token"].unsqueeze(0),
                                  past_key_values=st["cache_cond"], use_cache=True)
        st["cache_cond"] = out.past_key_values
        st["t_cond"] += 1
        st["next_token"] = st["picker"].pick(out.logits[:, -1, :], st["img_count"], st["n_tokens"])
        if forced_ids is not None:
            if not forced_ids:
                break
            st["forced_mismatch"] += int(st["next_token"].item() != forced_ids[0])
            st["next_token"] = torch.tensor([forced_ids.pop(0)], device=st["next_token"].device)
        p = st["picker"]
        if st["n_tokens"] >= st["max_new_tokens"] or (
                p.concluded_at is not None and st["n_tokens"] - p.concluded_at >= st["conclude_max_tokens"]):
            st["hit_max"] = True
            break
    if gen_tokens:
        st["text"] += tokenizer.decode(gen_tokens, skip_special_tokens=True)
        st["gen_ids"] += gen_tokens
    if forced_ids is not None:
        return "forced"
    if st["hit_max"]:
        return "max"
    return "eos" if st["next_token"].item() == st["eos"] else "img"


@torch.no_grad()
def feed_img_start(model, st):
    self = model
    st["text"] += "<image>"
    tok = torch.tensor([self.img_start_token_id], device=self.device)
    self.language_model.model.current_index = st["t_cond"]
    out = self.language_model(input_ids=tok.unsqueeze(0), past_key_values=st["cache_cond"], use_cache=True)
    st["cache_cond"] = out.past_key_values
    st["t_cond"] += 1
    st["last_logits_dtype"] = out.logits.dtype
    self.language_model.model.current_index = st["t_tu"]
    out = self.language_model(input_ids=tok.unsqueeze(0), past_key_values=st["cache_tu"], use_cache=True)
    st["cache_tu"] = out.past_key_values
    st["t_tu"] += 1


def image_grid(model, image_size):
    merge_size = int(1 / model.downsample_ratio)
    token_h = image_size[1] // (model.patch_size * merge_size)
    token_w = image_size[0] // (model.patch_size * merge_size)
    grid_h, grid_w = image_size[1] // model.patch_size, image_size[0] // model.patch_size
    return merge_size, token_h, token_w, grid_h, grid_w


@torch.no_grad()
def diffuse(model, st, image_size, num_steps, generator, cfg_scale=1.0, img_cfg_scale=1.0, cfg_norm='none',
            enable_timestep_shift=True, timestep_shift=1.0, cfg_interval=(0, 1), t_eps=0.02):
    """One thinking image from the current cond/tu/iu caches (copied 'Image Generation' block).
    Caches get temporary flash buffers, cleared before returning; their contents are unchanged."""
    from sensenova_u1.models.neo_unify.modeling_neo_chat import clear_flash_kv_cache, prepare_flash_kv_cache
    self = model
    self.config.t_eps = t_eps
    merge_size, token_h, token_w, grid_h, grid_w = image_grid(model, image_size)
    device = self.device
    t_index_cond, t_index_tu = st["t_cond"], st["t_tu"]

    indexes_image_condition = self._build_t2i_image_indexes(token_h, token_w, t_index_cond + 1, device=device)
    indexes_image_text_uncondition = self._build_t2i_image_indexes(token_h, token_w, t_index_tu + 1, device=device)
    indexes_image_img_uncondition = self._build_t2i_image_indexes(token_h, token_w, st["iu_max"] + 1, device=device)
    gen_grid_hw = torch.tensor([[grid_h, grid_w]], device=device)

    noise_scale = self.noise_scale
    if self.noise_scale_mode in ("resolution", "dynamic", 'dynamic_sqrt'):
        base = float(self.noise_scale_base_image_seq_len)
        noise_scale = math.sqrt((grid_h * grid_w) / (merge_size ** 2) / base) * float(self.noise_scale)
        if self.noise_scale_mode == 'dynamic_sqrt':
            noise_scale = math.sqrt(noise_scale)
    noise_scale = min(noise_scale, self.noise_scale_max_value)
    image_prediction = noise_scale * torch.randn(
        (1, 3, image_size[1], image_size[0]), device=device, dtype=st["dtype"], generator=generator)

    past_key_values_cond_cfg = st["cache_cond"]
    past_key_values_tu_cfg = st["cache_tu"]
    past_key_values_iu_cfg = st["cache_iu"]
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
            v_pred = (out_uncond + cfg_scale * (out_cond - out_img_cond)
                      + img_cfg_scale * (out_img_cond - out_uncond))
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

    clear_flash_kv_cache(past_key_values_cond_cfg)
    clear_flash_kv_cache(past_key_values_tu_cfg)
    clear_flash_kv_cache(past_key_values_iu_cfg)
    return image_prediction


def _pixel_embeds(model, pred_img, image_size):
    _, token_h, token_w, grid_h, grid_w = image_grid(model, image_size)
    gen_grid_hw = torch.tensor([[grid_h, grid_w]], device=model.device)
    return model.extract_feature(und_patches(pred_img, model.patch_size), grid_hw=gen_grid_hw[:1]).unsqueeze(0)


def _latent_embeds(model, image_prediction, image_size):
    _, token_h, token_w, grid_h, grid_w = image_grid(model, image_size)
    gen_grid_hw = torch.tensor([[grid_h, grid_w]], device=model.device)
    gen_input = model.patchify(image_prediction.to(torch.bfloat16), model.patch_size, channel_first=True)
    return model.extract_feature(gen_input.view(grid_h * grid_w, -1), gen_model=True,
                                 grid_hw=gen_grid_hw).view(1, token_h * token_w, -1)


def _end_embed(model, st):
    return model.language_model.get_input_embeddings()(torch.tensor([[st["img_end_id"]]], device=model.device))


@torch.no_grad()
def _append_image(model, st, vit_embeds, image_size):
    """vit_embeds + </img> into cond and tu (copied append_image_to_cache); returns cond logits."""
    from sensenova_u1.models.neo_unify.modeling_neo_chat import build_abs_positions_from_grid_hw
    self = model
    _, _, _, grid_h, grid_w = image_grid(model, image_size)
    gen_grid_hw = torch.tensor([[grid_h, grid_w]], device=self.device)
    inputs_embeds_img = torch.cat([vit_embeds, _end_embed(model, st)], dim=1)
    abs_pos_w, abs_pos_h = build_abs_positions_from_grid_hw(
        gen_grid_hw[:1] // int(1 / self.downsample_ratio), device=self.device)
    logits = None
    for key, tkey in (("cache_cond", "t_cond"), ("cache_tu", "t_tu")):
        cache = st[key]
        indexes, mask, t_new = image_append_inputs(st[tkey], abs_pos_h, abs_pos_w, cache.get_seq_length(), self.device)
        out = self.language_model(inputs_embeds=inputs_embeds_img, indexes=indexes,
                                  attention_mask={"full_attention": mask}, past_key_values=cache, use_cache=True)
        st[key], st[tkey] = out.past_key_values, t_new
        if key == "cache_cond":
            logits = out.logits[:, -1, :]
    return logits


@torch.no_grad()
def _append_end_only(model, st, t_offset):
    """A lone </img> at t+t_offset into cond and tu; returns cond logits."""
    logits = None
    for key, tkey in (("cache_cond", "t_cond"), ("cache_tu", "t_tu")):
        cache = st[key]
        t_pos = st[tkey] + t_offset
        indexes, mask = end_token_inputs(t_pos, cache.get_seq_length(), model.device)
        out = model.language_model(inputs_embeds=_end_embed(model, st), indexes=indexes,
                                   attention_mask={"full_attention": mask}, past_key_values=cache, use_cache=True)
        st[key], st[tkey] = out.past_key_values, t_pos
        if key == "cache_cond":
            logits = out.logits[:, -1, :]
    return logits


def _pick_after_image(st, logits):
    st["next_token"] = st["picker"].pick(logits, st["img_count"], st["n_tokens"])


def feed_pixels(model, st, pred_img, image_size):
    """pred_img: bf16 [1,3,H,W] in [-1,1] (uint8_to_pred / pil_to_pred, or the raw float for native)."""
    _pick_after_image(st, _append_image(model, st, _pixel_embeds(model, pred_img, image_size), image_size))


def feed_latent(model, st, image_prediction, image_size):
    _pick_after_image(st, _append_image(model, st, _latent_embeds(model, image_prediction, image_size), image_size))


def feed_skip(model, st):
    """D1(a): <img></img> -- empty image, </img> at t+1."""
    _pick_after_image(st, _append_end_only(model, st, 1))


def feed_knockout(model, st, pred_img, image_size, keep_end=False):
    """Feed the image, then remove it. keep_end=False: drop image rows and </img>, re-feed </img> alone
    at its original position t+2 (nothing downstream ever saw the image). keep_end=True: drop only the
    image rows, keep the </img> row computed WITH the image and its logits."""
    lens = {k: st[k].get_seq_length() for k in ("cache_cond", "cache_tu")}
    t0 = {k: st[k] for k in ("t_cond", "t_tu")}
    logits = _append_image(model, st, _pixel_embeds(model, pred_img, image_size), image_size)
    if keep_end:
        for k in ("cache_cond", "cache_tu"):
            drop_rows(st[k], lens[k], st[k].get_seq_length() - 1)
    else:
        for k in ("cache_cond", "cache_tu"):
            crop_cache(st[k], lens[k])
        st["t_cond"], st["t_tu"] = t0["t_cond"], t0["t_tu"]
        logits = _append_end_only(model, st, 2)
    _pick_after_image(st, logits)


def feed_generated(model, st, image_prediction, image_size, feedback_mode):
    """Stage-1 feedback of a just-generated image (copied feedback block)."""
    if feedback_mode == "latent":
        feed_latent(model, st, image_prediction, image_size)
    elif feedback_mode == "pixel":
        feed_pixels(model, st, uint8_to_pred(quantize_pred(image_prediction)), image_size)
    else:  # native
        feed_pixels(model, st, image_prediction[0].unsqueeze(0).to(torch.bfloat16), image_size)


def continue_generation(model, tokenizer, st, image_size, num_steps, generator, feedback_mode="pixel",
                        images_out=None, **gen_kw):
    """The rest of interleave_gen: text, and further images (fed with feedback_mode) until EOS/cap."""
    while True:
        reason = gen_text(model, tokenizer, st)
        if reason != "img" or st["img_count"] >= st["max_images"]:
            return reason
        t0 = time.time()
        feed_img_start(model, st)
        pred = diffuse(model, st, image_size, num_steps, generator, **gen_kw)
        if images_out is not None:
            images_out.append(pred)
        st["img_count"] += 1
        feed_generated(model, st, pred, image_size, feedback_mode)
        st["image_seconds"].append(time.time() - t0)


def run_interleave(model, tokenizer, prompt, images=None, cfg_scale=1.0, img_cfg_scale=1.0, cfg_norm='none',
                   max_images=10, enable_timestep_shift=True, timestep_shift=1.0, image_size=(256, 256),
                   num_steps=30, cfg_interval=(0, 1), t_eps=0.02, system_message='', think_mode=False, seed=0,
                   feedback_mode='native', max_new_tokens=8192, img_cap_policy="stop", conclude_max_tokens=512):
    """Same signature subset and outputs as interleave_gen_patched (square image_size tuple only)."""
    assert isinstance(image_size, tuple)
    st = prefill(model, tokenizer, prompt, images, system_message, think_mode, max_images, img_cap_policy,
                 max_new_tokens, conclude_max_tokens)
    generator = torch.Generator(model.device).manual_seed(seed)
    images_out = []
    continue_generation(model, tokenizer, st, image_size, num_steps, generator, feedback_mode, images_out,
                        cfg_scale=cfg_scale, img_cfg_scale=img_cfg_scale, cfg_norm=cfg_norm,
                        enable_timestep_shift=enable_timestep_shift, timestep_shift=timestep_shift,
                        cfg_interval=cfg_interval, t_eps=t_eps)
    p = st["picker"]
    meta = {"n_images": st["img_count"], "hit_max_tokens": st["hit_max"], "n_text_tokens": st["n_tokens"],
            "image_seconds": [round(s, 1) for s in st["image_seconds"]], "feedback_mode": feedback_mode,
            "n_img_suppressed": p.n_suppressed, "concluded": p.concluded_at is not None}
    return st["text"], images_out, meta
