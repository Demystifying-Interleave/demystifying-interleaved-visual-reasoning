"""Show-o2: direct-latent vs decode->encode thinking-image feedback probe.
Generate an image (t2i, flow-matching) -> z_gen. Feed back for understanding two ways:
  (A) DIRECT  : z_gen straight into image_embedder_und  (native, no pixel round-trip)
  (B) DEC->ENC: z_gen -> Wan VAE decode to pixel -> Wan VAE encode -> z_re -> understanding
Compare answers + cosine(z_gen,z_re) + cosine of the fused understanding features.
Run:  python showo2_latent_probe.py config=configs/showo2_1.5b_demo_432x432.yaml \
        model.showo.pretrained_model_path=$LUMM_ROOT/models/show-o2-1.5B
"""
import os
os.environ["TOKENIZERS_PARALLELISM"]="true"; os.environ["WANDB_MODE"]="disabled"
import torch, torch.nn.functional as F
from models import Showo2Qwen2_5, omni_attn_mask_naive, WanVAE
from models.misc import get_text_tokenizer, prepare_gen_input
from utils import get_config, get_hyper_params, path_to_llm_name
from transport import Sampler, create_transport

config = get_config()
device = torch.device("cuda"); wt = torch.float32
vae = WanVAE(vae_pth=config.model.vae_model.pretrained_model_path, dtype=wt, device=device)
tok, tid = get_text_tokenizer(config.model.showo.llm_model_path, add_showo_tokens=True,
                              return_showo_token_ids=True, llm_name=path_to_llm_name[config.model.showo.llm_model_path])
config.model.showo.llm_vocab_size = len(tok)
model = Showo2Qwen2_5.from_pretrained(config.model.showo.pretrained_model_path, use_safetensors=False).to(device).to(wt).eval()
if config.model.showo.add_time_embeds:
    config.dataset.preprocessing.num_t2i_image_tokens += 1
    config.dataset.preprocessing.num_mmu_image_tokens += 1
    config.dataset.preprocessing.num_video_tokens += 1
(num_t2i, num_mmu, num_vid, max_seq_len, max_text_len, img_dim, patch, lw, lh,
 pad_id, bos_id, eos_id, boi_id, eoi_id, bov_id, eov_id, img_pad_id, vid_pad_id, gscale) = get_hyper_params(config, tok, tid)

GEN_GUID=5.0; STEPS=20
transport = create_transport(path_type="Linear", prediction="velocity", loss_weight=None,
                             train_eps=None, sample_eps=None, snr_type="lognorm", do_shift=True, seq_len=num_t2i)
sampler = Sampler(transport)

@torch.no_grad()
def t2i(prompt):
    bt, btn, bmp, bmpn = prepare_gen_input([prompt], tok, num_t2i, bos_id, eos_id, boi_id, eoi_id, pad_id, img_pad_id, max_text_len, device)
    z = torch.randn((1, img_dim, lh*patch, lw*patch)).to(wt).to(device)
    z = torch.cat([z, z], 0)
    text_tokens = torch.cat([bt, btn], 0); mpos = torch.cat([bmp, bmpn], 0)
    bmask = omni_attn_mask_naive(text_tokens.size(0), max_seq_len, mpos, device).to(wt)
    mk = dict(text_tokens=text_tokens, attention_mask=bmask, modality_positions=mpos,
              output_hidden_states=True, max_seq_len=max_seq_len, guidance_scale=GEN_GUID)
    sfn = sampler.sample_ode(sampling_method="euler", num_steps=STEPS, atol=1e-6, rtol=1e-3, reverse=False, time_shifting_factor=3.0)
    s = sfn(z, model.t2i_generate, **mk)[-1]
    return torch.chunk(s, 2)[0]     # z_gen [1,16,54,54]

@torch.no_grad()
def understand(image_latents, question):
    ie_und = model.image_embedder_und(image_latents)
    ie_gen = model.image_embedder_gen(image_latents)
    ie_und = ie_und + model.position_embedding(model.image_position_ids)
    ie_und = model.und_trans(ie_und)['last_hidden_state']
    image_embeds = model.fusion_proj(torch.cat([ie_und, ie_gen], dim=-1))
    sysp = tok("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)['input_ids']
    ra = tok("\n<|im_start|>user\n", add_special_tokens=False)['input_ids']
    rb = tok("\n<|im_start|>assistant\n", add_special_tokens=False)['input_ids']
    iid = tok(question, add_special_tokens=False).input_ids
    ta = torch.tensor([tid['bos_id']] + sysp + ra).to(device)[None, :]
    tb = torch.tensor([tid['boi_id'], tid['eoi_id']] + iid + rb).to(device)[None, :]
    ea = model.showo.model.embed_tokens(ta); eb = model.showo.model.embed_tokens(tb)
    te = model.time_embed(torch.Tensor([[1.0]]).to(device), ea.dtype)
    if hasattr(model, 'time_embed_proj'): te = model.time_embed_proj(te)
    inp = torch.cat([ea, eb[:, :1], te, image_embeds, eb[:, 1:]], dim=1).to(wt)
    mpos = torch.tensor([ta.shape[1]+2, num_mmu])[None, None, :].to(device)
    am = omni_attn_mask_naive(B=inp.size(0), LEN=inp.size(1), modalities=mpos, device=device, inverted=True).to(inp.dtype)
    ot = model.mmu_generate(input_embeds=inp, attention_mask=am, top_k=1, max_new_tokens=80, eos_token=tok.eos_token_id)
    ot = torch.stack(ot).squeeze()[None]
    return tok.batch_decode(ot, skip_special_tokens=True)[0].strip(), image_embeds

PROMPTS = ["A single red apple on a wooden table.",
           "A black cat sitting on a green sofa.",
           "A blue car parked next to a red bicycle."]
Q = "Describe the main object and its color in one short sentence."
print("="*60, flush=True)
for p in PROMPTS:
    zg = t2i(p)
    txtA, embA = understand(zg, Q)
    pixel = vae.batch_decode(zg.unsqueeze(2)).squeeze(2)          # decode to pixel
    zre = vae.sample(pixel.unsqueeze(2)).squeeze(2).to(wt)        # re-encode
    txtB, embB = understand(zre, Q)
    cos_z = F.cosine_similarity(zg.reshape(-1).float(), zre.reshape(-1).float(), dim=0).item()
    cos_e = F.cosine_similarity(embA.reshape(-1, embA.shape[-1]).float(),
                                embB.reshape(-1, embB.shape[-1]).float(), dim=-1).mean().item()
    print(f"\nPROMPT: {p}\n  [A direct-latent] {txtA}\n  [B dec->enc     ] {txtB}\n  cos(z_gen,z_re)={cos_z:.3f}  cos(und_feats)={cos_e:.3f}", flush=True)
print("\nDONE")
