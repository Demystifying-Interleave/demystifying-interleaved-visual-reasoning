# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import List, Dict, Optional, Union, Any

from PIL import Image
import torch

from .data.data_utils import pil_img2rgb
from .modeling.bagel.qwen2_navit import NaiveCache



VLM_THINK_SYSTEM_PROMPT = '''
Let's think step by step to answer the question. For text-based thinking, enclose the process within <think> </think>, e.g. <think> thinking process here </think>. For visual thinking, enclose the content within <image_start> </image_end>, e.g. <image_start> thinking image here </image_end>. Finally conclude with the final answer wrapped in <answer></answer> tags, i.e.<answer> answer here </answer>.
'''

GEN_THINK_SYSTEM_PROMPT = '''
Let's think step by step to answer the question. For text-based thinking, enclose the process within <think> </think>, e.g. <think> thinking process here </think>. For visual thinking, enclose the content within <image_start> </image_end>, e.g. <image_start> thinking image here </image_end>. Finally conclude with the final answer wrapped in <answer></answer> tags, i.e.<answer> answer here </answer>.
'''


class InterleaveInferencer:
    def __init__(self, model, vae_model, tokenizer, vae_transform, vit_transform, new_token_ids):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.vae_transform = vae_transform
        self.vit_transform = vit_transform
        self.new_token_ids = new_token_ids
        vae_param = next(self.vae_model.parameters())
        self.vae_device = vae_param.device
        self.vae_dtype = vae_param.dtype
        
    def init_gen_context(self): 
        gen_context = {
            'kv_lens': [0],
            'ropes': [0],
            'past_key_values': NaiveCache(self.model.config.llm_config.num_hidden_layers),
        }
        return gen_context

    @torch.no_grad()
    def update_context_text(self, text, gen_context):
        # used for interleave data, currently only support 1 data inference, 

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes, 
            prompts=[text],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )

        past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)        
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=True, vit=True):
        # used for interleave data, currently only support 1 data inference, 

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes =  gen_context['ropes']

        if vae:
            ## update vae
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes, 
                images=[image],
                transforms=self.vae_transform, 
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, **generation_input)
        
        if vit:
            ## update vit
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes, 
                images=[image],
                transforms=self.vit_transform, 
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values
        
        return gen_context

    @torch.no_grad()
    def gen_image(
        self, 
        image_shape, 
        gen_context, 
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,

        cfg_text_precontext=None, 
        cfg_img_precontext=None, 
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        
        num_timesteps=50, 
        timestep_shift=3.0,
        enable_taylorseer=False,
        noise_seed=None,
    ):
        # print(cfg_renorm_type)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes, 
            image_sizes=[image_shape], 
            new_token_ids=self.new_token_ids,
            noise_seed=noise_seed,
        ) 
        
        # text cfg
        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        kv_lens_cfg = cfg_text_precontext['kv_lens']
        ropes_cfg = cfg_text_precontext['ropes']
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg, 
            image_sizes=[image_shape], 
        )

        # img cfg
        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        kv_lens_cfg = cfg_img_precontext['kv_lens']
        ropes_cfg = cfg_img_precontext['ropes']
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg, 
            image_sizes=[image_shape], 
        )

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            enable_taylorseer=enable_taylorseer,
        )

        image = self.decode_image(unpacked_latent[0], image_shape)
        return image

    @torch.no_grad()
    def gen_raw_latent(
        self,
        image_shape,
        gen_context,
        cfg_text_scale=4.0,
        cfg_img_scale=1.5,
        cfg_text_precontext=None,
        cfg_img_precontext=None,
        cfg_interval=(0.4, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        num_timesteps=50,
        timestep_shift=3.0,
        enable_taylorseer=False,
        noise_seed=None,
    ):
        """Same diffusion as gen_image but returns the raw patchified latent
        (no VAE decode). Used by latent_mode=True in interleave_inference."""
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            image_sizes=[image_shape],
            new_token_ids=self.new_token_ids,
            noise_seed=noise_seed,
        )

        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_text_precontext['kv_lens'],
            curr_rope=cfg_text_precontext['ropes'],
            image_sizes=[image_shape],
        )

        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_precontext['kv_lens'],
            curr_rope=cfg_img_precontext['ropes'],
            image_sizes=[image_shape],
        )

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            enable_taylorseer=enable_taylorseer,
        )
        return unpacked_latent[0]

    @torch.no_grad()
    def feed_raw_latent(self, raw_latent, image_shape, gen_context):
        """Feed denoised latent directly into KV cache (skip VAE decode/encode).
        Mirrors forward_cache_update_vae but uses raw_latent instead of
        vae_model.encode(image)."""
        model = self.model
        dev = next(model.parameters()).device

        def _t(x, dtype):
            if isinstance(x, torch.Tensor):
                return x.to(device=dev, dtype=dtype)
            return torch.tensor(x, dtype=dtype, device=dev)

        dev_ids = {k: (_t(v, torch.long) if isinstance(v, torch.Tensor) or isinstance(v, int) else v)
                   for k, v in self.new_token_ids.items()}

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        H, W = image_shape
        ds = model.latent_downsample
        h, w = H // ds, W // ds
        n_latent = h * w
        curr_kvlen = kv_lens[0]
        curr_pos = ropes[0]

        curr = 0
        packed_kv_idx = list(range(curr_kvlen)); curr = curr_kvlen
        text_ids = [dev_ids['start_of_image']]
        text_indexes = [0]
        packed_indexes = [curr]; curr += 1
        _curr = 1
        vae_token_indexes = list(range(_curr, _curr + n_latent))
        packed_indexes.extend(range(curr, curr + n_latent)); curr += n_latent
        _curr += n_latent
        text_ids.append(dev_ids['end_of_image'])
        text_indexes.append(_curr)
        packed_indexes.append(curr); curr += 1
        _curr += 1
        seqlen = n_latent + 2
        position_ids = [curr_pos] * seqlen
        vae_pos_ids = model.get_flattened_position_ids(
            H, W, ds, max_num_patches_per_side=model.max_latent_size)

        text_ids_t = torch.tensor(
            [t if isinstance(t, int) else t.item() for t in text_ids],
            dtype=torch.long, device=dev,
        )
        text_embedding = model.language_model.model.embed_tokens(text_ids_t)
        packed_sequence = text_embedding.new_zeros((seqlen, model.hidden_size)).clone()
        packed_sequence[torch.tensor(text_indexes, device=dev)] = text_embedding.clone()

        packed_latent = raw_latent.to(dev)
        packed_pos_embed = model.latent_pos_embed(vae_pos_ids.to(dev))
        t_zero = torch.tensor([0.0], device=dev)
        packed_timestep_embed = model.time_embedder(t_zero)
        packed_latent = model.vae2llm(packed_latent) + packed_timestep_embed + packed_pos_embed
        packed_latent = packed_latent.to(packed_sequence.dtype)
        packed_sequence = packed_sequence.clone()
        packed_sequence[torch.tensor(vae_token_indexes, device=dev)] = packed_latent

        extra_inputs = {}
        if model.use_moe:
            extra_inputs = {
                "mode": "gen",
                "packed_vae_token_indexes": torch.tensor(vae_token_indexes, dtype=torch.long, device=dev),
                "packed_text_indexes": torch.tensor(text_indexes, dtype=torch.long, device=dev),
            }

        output = model.language_model.forward_inference(
            packed_query_sequence=packed_sequence,
            query_lens=torch.tensor([seqlen], dtype=torch.int, device=dev),
            packed_query_position_ids=torch.tensor(position_ids, dtype=torch.long, device=dev),
            packed_query_indexes=torch.tensor(packed_indexes, dtype=torch.long, device=dev),
            past_key_values=past_key_values,
            key_values_lens=torch.tensor([curr_kvlen], dtype=torch.int, device=dev),
            packed_key_value_indexes=torch.tensor(packed_kv_idx, dtype=torch.long, device=dev),
            update_past_key_values=True,
            is_causal=False,
            **extra_inputs,
        )

        return {
            'past_key_values': output.past_key_values,
            'kv_lens': [curr_kvlen + seqlen],
            'ropes': [curr_pos + 1],
        }

    def reset_taylorseer_state(self):
        """Clear taylorseer flags AND cached approximation state on model + every
        decoder layer. Must be called after every gen_image / gen_raw_latent when
        taylorseer is on, otherwise the next forward_inference (gen_text or
        feed_raw_latent) will pick up a stale Taylor approximation cache and
        crash with a shape mismatch."""
        lm = self.model.language_model.model
        lm.enable_taylorseer = False
        for attr in ("cache_dic", "current"):
            if hasattr(lm, attr):
                setattr(lm, attr, None)
        for layer in lm.layers:
            layer.enable_taylorseer = False
            for attr in ("cache_dic", "current"):
                if hasattr(layer, attr):
                    setattr(layer, attr, None)

    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample

        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size, self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size, w * self.model.latent_patch_size)
        latent = latent.to(
            device=self.vae_device,
            dtype=self.vae_dtype,
            non_blocking=True,
        )
        image = self.vae_model.decode(latent)
        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())

        return image

    def batch_decode_images(self, latents, image_shapes):
        Hs, Ws = [s[0] for s in image_shapes], [s[1] for s in image_shapes]
        hs, ws = [H // self.model.latent_downsample for H in Hs], [W // self.model.latent_downsample for W in Ws]
        
        grouped_latents = {}
        for idx, (latent, h, w) in enumerate(zip(latents, hs, ws)):
            key = (h, w)
            if key not in grouped_latents:
                grouped_latents[key] = []
            grouped_latents[key].append((idx, latent))
        
        results = [None] * len(latents)
        
        for (h, w), items in grouped_latents.items():
            indices = [idx for idx, _ in items]
            batch_latents = [latent for _, latent in items]
            
            batch_tensor = []
            for latent in batch_latents:
                tensor = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size, self.model.latent_channel)
                tensor = torch.einsum("nhwpqc->nchpwq", tensor)
                tensor = tensor.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size, w * self.model.latent_patch_size)
                batch_tensor.append(tensor)
            
            batch_tensor = torch.cat(batch_tensor, dim=0)
            batch_tensor = batch_tensor.to(
                device=self.vae_device,
                dtype=self.vae_dtype,
                non_blocking=True,
            )
            
            batch_images = self.vae_model.decode(batch_tensor)
            batch_images = (batch_images * 0.5 + 0.5).clamp(0, 1)
            batch_images = batch_images.permute(0, 2, 3, 1) * 255
            batch_images = batch_images.to(torch.uint8).cpu()
            
            for i, idx in enumerate(indices):
                img_array = batch_images[i].numpy()
                results[idx] = Image.fromarray(img_array)
        
        return results

    @torch.no_grad()
    def gen_text(self, gen_context, max_length: int = 500, do_sample: bool = True, temperature: float = 1.0):
        past_key_values = gen_context['past_key_values']
        kv_lens = list(gen_context['kv_lens'])
        ropes = list(gen_context['ropes'])

        # generate_text mutates `past_key_values` (each sampled token appends KV).
        # But interleave_inference re-encodes the decoded text via update_context_text,
        # which would then double-count. Snapshot cache lengths so we can truncate
        # the generated KVs after sampling and keep the cache aligned with kv_lens.
        original_seq_lens = {}
        for layer_idx, k in past_key_values.key_cache.items():
            original_seq_lens[layer_idx] = k.shape[0] if k is not None else 0

        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            end_token_id=self.new_token_ids['eos_token_id'],
            **generation_input,
        )

        # Roll back KV cache to pre-sampling length; update_context_text(gen_text)
        # in interleave_inference will re-add the decoded text properly.
        for layer_idx, orig_len in original_seq_lens.items():
            k = past_key_values.key_cache[layer_idx]
            v = past_key_values.value_cache[layer_idx]
            if k is not None and k.shape[0] > orig_len:
                past_key_values.key_cache[layer_idx] = k[:orig_len].contiguous()
                past_key_values.value_cache[layer_idx] = v[:orig_len].contiguous()

        output = self.tokenizer.decode(unpacked_latent[:,0])
        output = output.split('<|im_end|>')[0].split('<|im_start|>')[1]
        return output
        
    @torch.no_grad()
    def interleave_inference(
        self,
        input_lists: List[Union[str, Image.Image]],
        think=False,
        understanding_output=False,

        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(1024, 1024),
        enable_taylorseer=False,
        noise_seed=None,
        use_cfg_parallel=False,
        max_rounds:int=3,
        latent_mode: bool=False,
    ) -> List[Union[str, Image.Image]]:

        output_list = []
        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context)
        cfg_img_context = deepcopy(gen_context)

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if think:
                if understanding_output:
                    system_prompt = VLM_THINK_SYSTEM_PROMPT 
                else:
                    system_prompt = GEN_THINK_SYSTEM_PROMPT
                gen_context = self.update_context_text(system_prompt, gen_context)
                cfg_img_context = self.update_context_text(system_prompt, cfg_img_context)

            for input_term in input_lists:
                if isinstance(input_term, str):
                    cfg_text_context = deepcopy(gen_context)
                    gen_context = self.update_context_text(input_term, gen_context)
                    cfg_img_context = self.update_context_text(input_term, cfg_img_context)

                elif isinstance(input_term, Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context = self.update_context_image(input_term, gen_context, vae=not understanding_output)

                    image_shapes = input_term.size[::-1]
                    cfg_text_context = deepcopy(gen_context)

                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")

            if understanding_output:
                gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)
                output_list.append(gen_text)

            else:
                rounds = 0
                while rounds < max_rounds:
                    gen_text = self.gen_text(gen_context, do_sample=do_sample, temperature=text_temperature, max_length=max_think_token_n)
                    output_list.append(gen_text)
                    gen_context = self.update_context_text(gen_text, gen_context)
                    
                    if "<image_start>" in gen_text:
                        if latent_mode:
                            raw_latent = self.gen_raw_latent(
                                image_shapes,
                                gen_context,
                                cfg_text_precontext=cfg_text_context,
                                cfg_img_precontext=cfg_img_context,
                                cfg_text_scale=cfg_text_scale,
                                cfg_img_scale=cfg_img_scale,
                                cfg_interval=cfg_interval,
                                timestep_shift=timestep_shift,
                                num_timesteps=num_timesteps,
                                cfg_renorm_min=cfg_renorm_min,
                                cfg_renorm_type=cfg_renorm_type,
                                enable_taylorseer=enable_taylorseer,
                                noise_seed=noise_seed,
                            )
                            if enable_taylorseer:
                                self.reset_taylorseer_state()
                            output_list.append(("RAW_LATENT", tuple(raw_latent.shape)))
                            gen_context = self.feed_raw_latent(raw_latent, image_shapes, gen_context)
                        else:
                            img = self.gen_image(
                                image_shapes,
                                gen_context,
                                cfg_text_precontext=cfg_text_context,
                                cfg_img_precontext=cfg_img_context,
                                cfg_text_scale=cfg_text_scale,
                                cfg_img_scale=cfg_img_scale,
                                cfg_interval=cfg_interval,
                                timestep_shift=timestep_shift,
                                num_timesteps=num_timesteps,
                                cfg_renorm_min=cfg_renorm_min,
                                cfg_renorm_type=cfg_renorm_type,
                                enable_taylorseer=enable_taylorseer,
                                noise_seed=noise_seed,
                            )
                            if enable_taylorseer:
                                self.reset_taylorseer_state()
                            output_list.append(img)
                            img_input = self.vae_transform.resize_transform(pil_img2rgb(img))
                            gen_context = self.update_context_image(img_input, gen_context, vae=not understanding_output)
                        rounds += 1
                    else:
                        break

        return output_list
    
    def __call__(
        self, 
        image: Optional[Image.Image] = None, 
        text: Optional[str] = None, 
        input_list = None, 
        **kargs
    ) -> Dict[str, Any]:
    
        if input_list is None:
            output_dict = {'image': None, 'text': None}

            if image is None and text is None:
                print('Please provide at least one input: either an image or text.')
                return output_dict

            input_list = []
            if image is not None:
                input_list.append(image)
            if text is not None:
                input_list.append(text)

        output_list = self.interleave_inference(input_list, **kargs)

        return output_list
