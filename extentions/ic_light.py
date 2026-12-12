# extentions/ic_light.py
# IC-Light (lllyasviel, Apache-2.0) relighting tool for Fooocus_extend.
# Foreground-conditioned model (iclight_sd15_fc): text prompt + light direction.
# The BriaRMBG segmentation of the original demo is replaced with rembg
# (isnet-general-use), which already ships with Fooocus_extend.

import os
import math
import numpy as np
import torch
import gradio as gr
import safetensors.torch as sf
from PIL import Image
from enum import Enum

import modules.config
import modules.util

from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from diffusers import AutoencoderKL, UNet2DConditionModel, DPMSolverMultistepScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer
from rembg import remove, new_session
from modules.model_loader import load_file_from_url
import ldm_patched.modules.model_management as mm
from extentions.tutorial import tutorial
import modules.core as core
import gc
# ----------------------------- config -----------------------------
IC_LIGHT_DIR = os.path.abspath(os.path.join(modules.config.paths_checkpoints[0], '..', 'ic_light'))
os.makedirs(IC_LIGHT_DIR, exist_ok=True)

SD15_REPO = 'stablediffusionapi/realistic-vision-v51'   # official IC-Light demo default
# SD15_REPO = 'stable-diffusion-v1-5/stable-diffusion-v1-5'  # lighter alternative

FC_URL = 'https://huggingface.co/lllyasviel/ic-light/resolve/main/iclight_sd15_fc.safetensors'
FC_FILE = 'iclight_sd15_fc.safetensors'

QUICK_PROMPTS = [
    'sunshine from window', 'neon light, city', 'sunset over sea', 'golden time',
    'sci-fi RGB glowing, cyberpunk', 'natural lighting', 'warm atmosphere, at home, bedroom',
    'magic lit', 'evil, gothic, Yharnam', 'light and shadow', 'shadow from window',
    'soft studio lighting', 'home atmosphere, cozy bedroom illumination',
    'neon, Wong Kar-wai, warm',
]

PIPES = None
_RMBG_SESSION = None


class BGSource(Enum):
    NONE = "None (prompt only)"
    LEFT = "Left Light"
    RIGHT = "Right Light"
    TOP = "Top Light"
    BOTTOM = "Bottom Light"


# ----------------------------- models -----------------------------
def _fc_path():
    return os.path.join(IC_LIGHT_DIR, FC_FILE)


def _build_pipes():
    """Load SD1.5 components + patch UNet to 8ch input (official IC-Light recipe)."""
    global PIPES
    if PIPES is not None:
        return
    if not os.path.exists(_fc_path()):
        load_file_from_url(url=FC_URL, model_dir=IC_LIGHT_DIR, file_name=FC_FILE)

    tokenizer = CLIPTokenizer.from_pretrained(SD15_REPO, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(SD15_REPO, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(SD15_REPO, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(SD15_REPO, subfolder="unet")

    # 4ch -> 8ch conv_in, zero-init the extra 4 channels (official recipe)
    with torch.no_grad():
        new_conv_in = torch.nn.Conv2d(8, unet.conv_in.out_channels, unet.conv_in.kernel_size,
                                      unet.conv_in.stride, unet.conv_in.padding)
        new_conv_in.weight.zero_()
        new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
        new_conv_in.bias = unet.conv_in.bias
        unet.conv_in = new_conv_in

    unet_original_forward = unet.forward

    def hooked_unet_forward(sample, timestep, encoder_hidden_states, **kwargs):
        c_concat = kwargs['cross_attention_kwargs']['concat_conds'].to(sample)
        c_concat = torch.cat([c_concat] * (sample.shape[0] // c_concat.shape[0]), dim=0)
        new_sample = torch.cat([sample, c_concat], dim=1)
        kwargs['cross_attention_kwargs'] = {}
        return unet_original_forward(new_sample, timestep, encoder_hidden_states, **kwargs)

    unet.forward = hooked_unet_forward

    # IC-Light weights are a DELTA over the base UNet
    sd_offset = sf.load_file(_fc_path())
    sd_origin = unet.state_dict()
    sd_merged = {k: sd_origin[k] + sd_offset[k].to(sd_origin[k].dtype) for k in sd_origin.keys()}
    unet.load_state_dict(sd_merged, strict=True)
    del sd_offset, sd_origin, sd_merged

    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
        algorithm_type="sde-dpmsolver++", use_karras_sigmas=True, steps_offset=1)

    common = dict(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                  scheduler=scheduler, safety_checker=None, requires_safety_checker=False,
                  feature_extractor=None, image_encoder=None)
    PIPES = {'t2i': StableDiffusionPipeline(**common),
             'i2i': StableDiffusionImg2ImgPipeline(**common)}


def _to_gpu():
    _build_pipes()
    device = torch.device('cuda')
    vae_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    PIPES['t2i'].text_encoder.to(device=device, dtype=torch.float16)
    PIPES['t2i'].vae.to(device=device, dtype=vae_dtype)
    PIPES['t2i'].unet.to(device=device, dtype=torch.float16)
    PIPES['t2i'].unet.set_attn_processor(AttnProcessor2_0())
    PIPES['t2i'].vae.set_attn_processor(AttnProcessor2_0())
    torch.cuda.empty_cache()
    return PIPES['t2i'].vae


def _to_cpu():
    if PIPES is not None:
        for p in PIPES.values():
            p.unet.to('cpu')
            p.vae.to('cpu')
            p.text_encoder.to('cpu')
    torch.cuda.empty_cache()


# ----------------------------- helpers ----------------------------
def _run_rmbg(img):
    """Foreground extraction via rembg (replaces BriaRMBG / CC BY-NC weights)."""
    global _RMBG_SESSION
    if _RMBG_SESSION is None:
        _RMBG_SESSION = new_session('isnet-general-use')
    rgba = np.asarray(remove(Image.fromarray(img), session=_RMBG_SESSION))
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    result = 127 + (img.astype(np.float32) - 127) * alpha[..., None]
    return result.clip(0, 255).astype(np.uint8)


@torch.inference_mode()
def _encode_prompt_inner(txt, tokenizer, text_encoder, device):
    max_length = tokenizer.model_max_length
    chunk_length = tokenizer.model_max_length - 2
    id_start, id_end = tokenizer.bos_token_id, tokenizer.eos_token_id
    id_pad = id_end

    def pad(x, p, i):
        return x[:i] if len(x) >= i else x + [p] * (i - len(x))

    tokens = tokenizer(txt, truncation=False, add_special_tokens=False)["input_ids"]
    chunks = [[id_start] + tokens[i:i + chunk_length] + [id_end] for i in range(0, len(tokens), chunk_length)]
    chunks = [pad(ck, id_pad, max_length) for ck in chunks]

    token_ids = torch.tensor(chunks).to(device=device, dtype=torch.int64)
    return text_encoder(token_ids).last_hidden_state


@torch.inference_mode()
def _encode_prompt_pair(tokenizer, text_encoder, device, positive_prompt, negative_prompt):
    def pad_to_max(x, max_count):
        reps = int(math.ceil(max_count / x.shape[0]))
        return torch.cat([x] * reps, dim=0)[:max_count]

    c = _encode_prompt_inner(positive_prompt, tokenizer, text_encoder, device)
    uc = _encode_prompt_inner(negative_prompt, tokenizer, text_encoder, device)

    max_chunk = max(c.shape[0], uc.shape[0])
    c, uc = pad_to_max(c, max_chunk), pad_to_max(uc, max_chunk)

    c = torch.cat([p[None, ...] for p in c], dim=1)
    uc = torch.cat([p[None, ...] for p in uc], dim=1)
    return c, uc


@torch.inference_mode()
def _numpy2pytorch(imgs):
    h = torch.from_numpy(np.stack(imgs, axis=0)).float() / 127.0 - 1.0
    return h.movedim(-1, 1)


@torch.inference_mode()
def _pytorch2numpy(imgs):
    results = []
    for x in imgs:
        y = x.movedim(0, -1) * 127.5 + 127.5
        y = y.detach().float().cpu().numpy().clip(0, 255).astype(np.uint8)
        results.append(y)
    return results


def _resize_and_center_crop(image, target_width, target_height):
    pil = Image.fromarray(image)
    ow, oh = pil.size
    scale = max(target_width / ow, target_height / oh)
    resized = pil.resize((int(round(ow * scale)), int(round(oh * scale))), Image.LANCZOS)
    left = (resized.width - target_width) / 2
    top = (resized.height - target_height) / 2
    return np.array(resized.crop((left, top, left + target_width, top + target_height)))


def _resize_without_crop(image, target_width, target_height):
    return np.array(Image.fromarray(image).resize((target_width, target_height), Image.LANCZOS))


# ----------------------------- core -------------------------------
@torch.inference_mode()
def process(input_fg, prompt, image_width, image_height, seed, steps,
            a_prompt, n_prompt, cfg, highres_scale, highres_denoise, bg_source):
    device = torch.device('cuda')
    vae = _to_gpu()

    bg_source = BGSource(bg_source)
    input_bg = None
    if bg_source == BGSource.LEFT:
        g = np.linspace(255, 0, image_width)
        input_bg = np.stack((np.tile(g, (image_height, 1)),) * 3, axis=-1).astype(np.uint8)
    elif bg_source == BGSource.RIGHT:
        g = np.linspace(0, 255, image_width)
        input_bg = np.stack((np.tile(g, (image_height, 1)),) * 3, axis=-1).astype(np.uint8)
    elif bg_source == BGSource.TOP:
        g = np.linspace(255, 0, image_height)[:, None]
        input_bg = np.stack((np.tile(g, (1, image_width)),) * 3, axis=-1).astype(np.uint8)
    elif bg_source == BGSource.BOTTOM:
        g = np.linspace(0, 255, image_height)[:, None]
        input_bg = np.stack((np.tile(g, (1, image_width)),) * 3, axis=-1).astype(np.uint8)

    rng = torch.Generator(device=device).manual_seed(int(seed))

    fg = _resize_and_center_crop(input_fg, image_width, image_height)
    concat_conds = _numpy2pytorch([fg]).to(device=vae.device, dtype=vae.dtype)
    concat_conds = vae.encode(concat_conds).latent_dist.mode() * vae.config.scaling_factor

    conds, unconds = _encode_prompt_pair(
        PIPES['t2i'].tokenizer, PIPES['t2i'].text_encoder, device,
        prompt + ', ' + a_prompt, n_prompt)

    if input_bg is None:
        latents = PIPES['t2i'](
            prompt_embeds=conds, negative_prompt_embeds=unconds,
            width=image_width, height=image_height,
            num_inference_steps=steps, num_images_per_prompt=1,
            generator=rng, output_type='latent', guidance_scale=cfg,
            cross_attention_kwargs={'concat_conds': concat_conds},
        ).images.to(vae.dtype) / vae.config.scaling_factor
    else:
        bg = _resize_and_center_crop(input_bg, image_width, image_height)
        bg_latent = _numpy2pytorch([bg]).to(device=vae.device, dtype=vae.dtype)
        bg_latent = vae.encode(bg_latent).latent_dist.mode() * vae.config.scaling_factor
        lowres_denoise = 0.9
        latents = PIPES['i2i'](
            image=bg_latent, strength=lowres_denoise,
            prompt_embeds=conds, negative_prompt_embeds=unconds,
            width=image_width, height=image_height,
            num_inference_steps=int(round(steps / lowres_denoise)),
            num_images_per_prompt=1, generator=rng, output_type='latent',
            guidance_scale=cfg,
            cross_attention_kwargs={'concat_conds': concat_conds},
        ).images.to(vae.dtype) / vae.config.scaling_factor

    pixels = vae.decode(latents).sample
    pixels = _pytorch2numpy(pixels)

    # ---- highres refinement pass (official two-pass scheme) ----
    target_width = int(round(image_width * highres_scale / 64.0) * 64)
    target_height = int(round(image_height * highres_scale / 64.0) * 64)
    pixels = [_resize_without_crop(p, target_width, target_height) for p in pixels]

    pixels_t = _numpy2pytorch(pixels).to(device=vae.device, dtype=vae.dtype)
    latents = vae.encode(pixels_t).latent_dist.mode() * vae.config.scaling_factor
    latents = latents.to(device=PIPES['t2i'].unet.device, dtype=PIPES['t2i'].unet.dtype)

    image_height, image_width = latents.shape[2] * 8, latents.shape[3] * 8
    fg = _resize_and_center_crop(input_fg, image_width, image_height)
    concat_conds = _numpy2pytorch([fg]).to(device=vae.device, dtype=vae.dtype)
    concat_conds = vae.encode(concat_conds).latent_dist.mode() * vae.config.scaling_factor

    latents = PIPES['i2i'](
        image=latents, strength=highres_denoise,
        prompt_embeds=conds, negative_prompt_embeds=unconds,
        width=image_width, height=image_height,
        num_inference_steps=int(round(steps / highres_denoise)),
        num_images_per_prompt=1, generator=rng, output_type='latent',
        guidance_scale=cfg,
        cross_attention_kwargs={'concat_conds': concat_conds},
    ).images.to(vae.dtype) / vae.config.scaling_factor

    pixels = vae.decode(latents).sample
    results = _pytorch2numpy(pixels)

    _to_cpu()
    return results
def defragment_vram():
    if not torch.cuda.is_available():
        return    
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    except Exception as e:
        print(f"[Omost] Warning during VRAM defragmentation: {e}")

def unload_fooocus_completely():
    import modules.default_pipeline as pipeline
    print(f"\n[Omost] === Unloading ALL Fooocus models ===")

    try:
        mm.unload_all_models()
        print(f"[Omost] ✓ Models properly unloaded from GPU")
    except Exception as e:
        print(f"[Omost] Warning during unload_all_models: {e}")

    if len(mm.current_loaded_models) > 0:
        for i in range(len(mm.current_loaded_models) - 1, -1, -1):
            try:
                m = mm.current_loaded_models.pop(i)
                m.model_unload()
                del m
            except Exception as e:
                print(f"[Omost] Warning: {e}")
    try:
        pipeline.final_unet = None
        pipeline.final_clip = None
        pipeline.final_vae = None
        pipeline.final_refiner_unet = None
        pipeline.final_refiner_vae = None
        pipeline.final_expansion = None
        pipeline.loaded_ControlNets = {}
    except Exception as e:
        print(f"[Omost] Warning: {e}")

    try:
        pipeline.model_base = core.StableDiffusionModel()
        pipeline.model_refiner = core.StableDiffusionModel()
    except Exception as e:
        print(f"[Omost] Warning: {e}")

    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()
        torch.cuda.synchronize()

    defragment_vram()

# ----------------------------- UI ---------------------------------
def ic_light_ui():
    with gr.Row():
        tutorial('ic_light.md')
    with gr.Row():
        with gr.Column():
            input_fg = gr.Image(source='upload', type="numpy", label="Image", height=420)
            prompt = gr.Textbox(label="Lighting prompt",
                                value='warm atmosphere, at home, bedroom')
            bg_source = gr.Radio(choices=[e.value for e in BGSource],
                                 value=BGSource.NONE.value,
                                 label="Lighting Preference (Initial Latent)", type='value')
            quick = gr.Dataset(samples=[[x] for x in QUICK_PROMPTS],
                               label='Lighting Quick List', components=[prompt])
            relight_button = gr.Button(value="Relight", variant='primary')
            with gr.Accordion("Advanced options", open=False):
                with gr.Row():
                    image_width = gr.Slider(label="Image Width", minimum=256, maximum=1024, value=512, step=64)
                    image_height = gr.Slider(label="Image Height", minimum=256, maximum=1024, value=512, step=64)
                with gr.Row():
                    seed = gr.Number(label="Seed", value=12345, precision=0)
                    steps = gr.Slider(label="Steps", minimum=1, maximum=100, value=25, step=1)
                cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=32.0, value=2, step=0.01)
                highres_scale = gr.Slider(label="Highres Scale", minimum=1.0, maximum=3.0, value=1.5, step=0.01)
                highres_denoise = gr.Slider(label="Highres Denoise", minimum=0.1, maximum=1.0, value=0.5, step=0.01)
                a_prompt = gr.Textbox(label="Added Prompt", value='best quality')
                n_prompt = gr.Textbox(label="Negative Prompt",
                                      value='lowres, bad anatomy, bad hands, cropped, worst quality')
        with gr.Column():
            output_gallery = gr.Gallery(height=640, object_fit='contain', label='Outputs')

    def on_upload(image):
        if image is None:
            return gr.update(), gr.update()
        h, w = image.shape[:2]
        k = min(768 / max(h, w), 1.0)
        return (gr.update(value=max(256, min(1024, int(round(w * k / 64)) * 64))),
                gr.update(value=max(256, min(1024, int(round(h * k / 64)) * 64))))

    def quick_fill(x, y):
        return ', '.join(y.split(', ')[:2] + [x[0]])

    def run_relight(input_fg, prompt, image_width, image_height, seed, steps,
                    a_prompt, n_prompt, cfg, highres_scale, highres_denoise, bg_source):
        if input_fg is None:
            gr.Warning('IC-Light: upload an image first.')
            return None
        unload_fooocus_completely()
        results = process(input_fg, prompt, int(image_width), int(image_height),
                          int(seed), int(steps), a_prompt, n_prompt, float(cfg),
                          float(highres_scale), float(highres_denoise), bg_source)
        for img in results:
            _, filename, _ = modules.util.generate_temp_filename(
                folder=modules.config.path_outputs, extension='png', name_prefix='iclight')
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            Image.fromarray(img).save(filename)
        return results

    input_fg.upload(on_upload, inputs=input_fg, outputs=[image_width, image_height],
                    show_progress=False, queue=False)
    quick.click(quick_fill, inputs=[quick, prompt], outputs=prompt,
                show_progress=False, queue=False)

    relight_button.click(lambda: gr.update(interactive=False), outputs=relight_button, queue=False) \
        .then(run_relight,
              inputs=[input_fg, prompt, image_width, image_height, seed, steps,
                      a_prompt, n_prompt, cfg, highres_scale, highres_denoise, bg_source],
              outputs=output_gallery) \
        .then(lambda: gr.update(interactive=True), outputs=relight_button, queue=False)