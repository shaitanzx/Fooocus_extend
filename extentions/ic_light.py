# extentions/ic_light.py
# IC-Light (lllyasviel, Apache-2.0) relighting tool for Fooocus_extend.
# All three official models are supported:
#   fc   - foreground conditioned, text prompt + light direction (official gradio_demo.py)
#   fbc  - foreground + background conditioned (official gradio_demo_bg.py)
#   fcon - shipped in the official HF repo but undocumented; runs exactly like fc
#          with different weights (try it when fc relighting feels too subtle).
# The BriaRMBG segmentation of the original demos is replaced with rembg
# (isnet-general-use), which already ships with Fooocus_extend.
#
# MEMORY FIX (the only change vs the previous version):
#   - _free_pipes() tears the pipelines apart explicitly (restores the UNet
#     forward hook closure, nulls every component attribute, detaches the
#     shared components, double gc.collect()) -> switching modes actually
#     frees the previous model's ~2.2 GB instead of leaking it;
#   - same-model runs REUSE the RAM copy: no reload, no re-merge;
#   - SD1.5 components load in fp16 with low_cpu_mem_usage=True and the
#     IC-Light delta is merged IN PLACE (peak RAM at load ~2 GB instead of ~8 GB);
#   - psutil RAM logging so the behavior is visible in the console.

import gc
import math
import os
import random
import threading
import queue as queue_module

import numpy as np
import torch
import gradio as gr
import safetensors.torch as sf
from PIL import Image
from enum import Enum

import modules.config
import modules.util
import modules.private_logger
import modules.constants as constants

from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from diffusers import AutoencoderKL, UNet2DConditionModel, DPMSolverMultistepScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer
from rembg import remove, new_session
from modules.model_loader import load_file_from_url
import ldm_patched.modules.model_management as mm
from extentions.tutorial import tutorial
import modules.core as core
import modules.html
import modules.gradio_hijack as grh


try:
    import psutil
    def _ram_gb():
        try:
            return psutil.virtual_memory().used / 2**30
        except Exception:
            return -1.0
except Exception:
    def _ram_gb():
        return -1.0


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
        print(f"[IC-Light] Warning during VRAM defragmentation: {e}")


def unload_fooocus_completely():
    if PIPES is None:
        import modules.default_pipeline as pipeline
        print(f"\n[IC-Light] === Unloading ALL Fooocus models ===")

        try:
            mm.unload_all_models()
            print(f"[IC-Light] ✓ Models properly unloaded from GPU")
        except Exception as e:
            print(f"[IC-Light] Warning during unload_all_models: {e}")

        if len(mm.current_loaded_models) > 0:
            for i in range(len(mm.current_loaded_models) - 1, -1, -1):
                try:
                    m = mm.current_loaded_models.pop(i)
                    m.model_unload()
                    del m
                except Exception as e:
                    print(f"[IC-Light] Warning: {e}")
        try:
            pipeline.final_unet = None
            pipeline.final_clip = None
            pipeline.final_vae = None
            pipeline.final_refiner_unet = None
            pipeline.final_refiner_vae = None
            pipeline.final_expansion = None
            pipeline.loaded_ControlNets = {}
        except Exception as e:
            print(f"[IC-Light] Warning: {e}")

        try:
            pipeline.model_base = core.StableDiffusionModel()
            pipeline.model_refiner = core.StableDiffusionModel()
        except Exception as e:
            print(f"[IC-Light] Warning: {e}")

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.reset_peak_memory_stats()
            gc.collect()
            torch.cuda.synchronize()

        defragment_vram()


# ----------------------------- config -----------------------------
IC_LIGHT_DIR = modules.config.path_ic_light
#os.makedirs(IC_LIGHT_DIR, exist_ok=True)

SD15_REPO = 'stablediffusionapi/realistic-vision-v51'   # official IC-Light demo default
# SD15_REPO = 'stable-diffusion-v1-5/stable-diffusion-v1-5'  # lighter alternative

MODEL_FILES = {
    'fc':   'iclight_sd15_fc.safetensors',
    'fbc':  'iclight_sd15_fbc.safetensors',
    'fcon': 'iclight_sd15_fcon.safetensors',
}
MODEL_URLS = {k: f'https://huggingface.co/lllyasviel/ic-light/resolve/main/{v}'
              for k, v in MODEL_FILES.items()}

# conv_in input channels: fc/fcon = 4 latent + 4 fg condition; fbc = 4 + 4 fg + 4 bg
MODEL_CONV_IN = {'fc': 8, 'fcon': 8, 'fbc': 12}

QUICK_PROMPTS = [
    'sunshine from window', 'neon light, city', 'sunset over sea', 'golden time',
    'sci-fi RGB glowing, cyberpunk', 'natural lighting', 'warm atmosphere, at home, bedroom',
    'magic lit', 'evil, gothic, Yharnam', 'light and shadow', 'shadow from window',
    'soft studio lighting', 'home atmosphere, cozy bedroom illumination',
    'neon, Wong Kar-wai, warm',
]

QUICK_PROMPTS_FBC = [
    'beautiful woman', 'handsome man',
    'beautiful woman, cinematic lighting', 'handsome man, cinematic lighting',
    'beautiful woman, natural lighting', 'handsome man, natural lighting',
    'beautiful woman, neo punk lighting, cyberpunk', 'handsome man, neo punk lighting, cyberpunk',
]

MODE_LABELS = {
    'fc': 'fc — Text + Light Direction',
    'fbc': 'fbc — Foreground + Background',
    'fcon': 'fcon — fc variant (alt weights)',
}

PIPES = None          # active pipeline set (one mode at a time)
_ACTIVE_MODE = None
_RMBG_SESSION = None
_VAEAPP = None        # Fooocus preview decoder (shared with the main preview infra)


class BGSource(Enum):
    NONE = "None (prompt only)"
    UPLOAD = "Use Background Image"
    UPLOAD_FLIP = "Use Flipped Background Image"
    AMBIENT = "Ambient (grey)"
    LEFT = "Left Light"
    RIGHT = "Right Light"
    TOP = "Top Light"
    BOTTOM = "Bottom Light"

# Отдельный список режимов освещения для каждой модели.
# У каждого списка свой порядок, поскольку Radio использует type='index'.
MODE_KEYS = ('fc', 'fbc', 'fcon')
MODE_BG_SOURCES = {
    'fc': (
        BGSource.NONE,
        BGSource.LEFT,
        BGSource.RIGHT,
        BGSource.TOP,
        BGSource.BOTTOM,
    ),
    'fbc': (
        BGSource.UPLOAD,
        BGSource.UPLOAD_FLIP,
        BGSource.AMBIENT,
        BGSource.LEFT,
        BGSource.RIGHT,
        BGSource.TOP,
        BGSource.BOTTOM,
    ),
    'fcon': (
        BGSource.NONE,
        BGSource.LEFT,
        BGSource.RIGHT,
        BGSource.TOP,
        BGSource.BOTTOM,
    ),
}


def resolve_bg_source(mode, bg_source_index, input_bg):
    """Получить режим освещения из списка выбранной модели."""
    if mode not in MODE_BG_SOURCES:
        raise ValueError(f'Unknown IC-Light model: {mode}')

    sources = MODE_BG_SOURCES[mode]
    idx = int(bg_source_index) if bg_source_index is not None else 0
    src = sources[max(0, min(idx, len(sources) - 1))]

    if mode == 'fbc' and src in (BGSource.UPLOAD, BGSource.UPLOAD_FLIP) \
            and input_bg is None:
        gr.Warning('IC-Light fbc: no background uploaded -> '
                   'using "Ambient (grey)".')
        src = BGSource.AMBIENT

    return src
# ----------------------------- models -----------------------------
def _model_path(mode):
    return os.path.join(IC_LIGHT_DIR, MODEL_FILES[mode])


def _count_live_components():
    """Diagnostic: how many IC-Light component modules are still alive after
    freeing. Zeros = Python released everything (a high RAM reading then means
    allocator retention, cured by malloc_trim). Non-zero = something still
    holds references and we must hunt them."""
    counts = {}
    targets = {UNet2DConditionModel: 'unet',
               AutoencoderKL: 'vae',
               CLIPTextModel: 'text_encoder'}
    for obj in gc.get_objects():
        cls = type(obj)
        if cls in targets:
            name = targets[cls]
            counts[name] = counts.get(name, 0) + 1
    return counts


def _malloc_trim():
    """Ask glibc to return free arenas to the OS. Without this the Colab RAM
    indicator keeps showing memory that Python has already released."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
        return True
    except Exception:
        return False


def _free_pipes():
    """Fully discard the loaded pipelines (~2.2 GB fp16 per mode).
    t2i and i2i share the same components, and diffusers/nn.Module keep
    back-references (schedulers, attention processors, the UNet forward-hook
    closure), so each pipeline is torn apart attribute-by-attribute before
    deletion. A single 'del PIPES' only drops the outer binding and leaks the
    previous model's RAM."""
    global PIPES, _ACTIVE_MODE
    had_pipes = PIPES is not None
    if PIPES is not None:
        t2i = PIPES.get('t2i')
        components = [t2i.unet, t2i.vae, t2i.text_encoder] if t2i is not None else []
        # restore the original UNet forward: breaks the hook closure that
        # keeps unet_original_forward (and thus the unet) alive
        try:
            if t2i is not None and t2i.unet is not None:
                t2i.unet.forward = torch.nn.Module.__dict__['forward'].__get__(t2i.unet)
        except Exception as e:
            print(f"[IC-Light] Warning: could not restore UNet forward: {e}")
        # tear both pipelines apart attribute-by-attribute
        for p in PIPES.values():
            for attr in ('unet', 'vae', 'text_encoder', 'tokenizer', 'scheduler',
                         'feature_extractor', 'image_encoder', 'safety_checker'):
                if hasattr(p, attr):
                    try:
                        setattr(p, attr, None)
                    except Exception:
                        pass
            # both diffusers internals: _internals AND _internal_dict may hold
            # component references depending on the diffusers version
            for attr in ('_internals', '_internal_dict'):
                container = getattr(p, attr, None)
                if isinstance(container, dict):
                    container.clear()
                elif isinstance(container, list):
                    container.clear()
        # null the shared components (they were referenced by both pipelines)
        for c in components:
            if c is None:
                continue
            try:
                c.to('cpu')
            except Exception:
                pass
            for attr in ('_modules', '_parameters', '_buffers', '_backward_hooks',
                         '_forward_hooks', '_forward_pre_hooks'):
                if hasattr(c, attr) and isinstance(getattr(c, attr), dict):
                    getattr(c, attr).clear()
        components = None   # release our own references BEFORE counting,
        t2i = None          # otherwise the diagnostic sees itself
        del PIPES
    PIPES = None
    _ACTIVE_MODE = None
    gc.collect()
    gc.collect()  # second pass: reference cycles created during the last inference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if had_pipes:
        counts = _count_live_components()
        print(f'[IC-Light] Pipelines freed (RAM: {_ram_gb():.1f} GB, '
              f'live components: {counts}).')
        if any(counts.values()):
            print('[IC-Light] WARNING: some components are still referenced '
                  'somewhere — send this log line to the developer.')
        if _malloc_trim():
            print(f'[IC-Light] malloc_trim done (RAM: {_ram_gb():.1f} GB).')
def unload_if_loaded():
    """Public hook for the main generation worker (async_worker.worker).

    Called right after a generation task is popped off the queue, BEFORE any
    SDXL model is loaded: if an IC-Light pipeline is still resident from a
    previous Relight run, this frees its ~2.2 GB of RAM/VRAM so the main
    generation has the full memory budget. No-op (and silent) when nothing is
    loaded, so it is cheap to call unconditionally on every task."""
    if PIPES is not None:
        print('[IC-Light] Main generation started — releasing IC-Light models.')
        _free_pipes()
    _free_rmbg_session()

def _free_rmbg_session():
    """Release the rembg foreground-extraction session (~170 MB CPU RAM held
    by the global _RMBG_SESSION as an onnxruntime InferenceSession for the
    isnet-general-use model).

    Called when IC-Light is fully unloaded (returning to main generation),
    NOT on mode switch inside _build_pipes — so switching fc->fbc->fcon does
    not force a rembg reload on the next Relight. onnxruntime closes its
    InferenceSession via __del__ on garbage collection, so nulling the global
    and gc.collect()-ing is enough; no explicit .close() is required."""
    global _RMBG_SESSION
    if _RMBG_SESSION is not None:
        had = _RMBG_SESSION
        _RMBG_SESSION = None
        del had
        gc.collect()  # let onnxruntime's __del__ release the InferenceSession
        print(f'[IC-Light] rembg session freed (RAM: {_ram_gb():.1f} GB).')


def _merge_delta_inplace(model_sd, sd_offset):
    """Add the IC-Light delta directly into the parameter storages (zero-copy).
    state_dict() returns references to the parameter storages, so in-place add_
    updates the weights without allocating a merged copy (~3.4 GB saved at load
    for a fp32 UNet). Returns False if aliased storages are detected (the caller
    then falls back to the official dict-merge path)."""
    seen = {}
    for k, p in model_sd.items():
        if k not in sd_offset:
            continue
        ptr = p.data_ptr()
        if ptr in seen:
            return False  # aliased storage: in-place would double-apply the delta
        seen[ptr] = k
    for k, p in model_sd.items():
        if k in sd_offset:
            p.add_(sd_offset[k].to(device=p.device, dtype=p.dtype))
    return True


def _build_pipes(mode):
    """Load SD1.5 components (fp16), patch conv_in (8ch for fc/fcon, 12ch for fbc)
    and merge the IC-Light delta weights IN PLACE (official recipes of
    gradio_demo.py / gradio_demo_bg.py). Only one mode stays loaded; switching
    modes frees the previous model first."""
    global PIPES, _ACTIVE_MODE
    if PIPES is not None and _ACTIVE_MODE == mode:
        # Same model as the previous run: reuse the RAM copy as-is.
        # No reload, no re-merge — the merged weights are already in the tensors.
        print(f"[IC-Light] Reusing {MODEL_FILES[mode]} already in RAM "
              f"(RAM: {_ram_gb():.1f} GB) — no reload needed.")
        return
    _free_pipes()

    model_file = _model_path(mode)
    if not os.path.exists(model_file):
        load_file_from_url(url=MODEL_URLS[mode], model_dir=IC_LIGHT_DIR,
                           file_name=MODEL_FILES[mode])

    print(f"[IC-Light] Loading {MODEL_FILES[mode]} (RAM before: {_ram_gb():.1f} GB) ...")

    tokenizer = CLIPTokenizer.from_pretrained(SD15_REPO, subfolder="tokenizer",cache_dir=IC_LIGHT_DIR)
    text_encoder = CLIPTextModel.from_pretrained(SD15_REPO, subfolder="text_encoder",
                                                 torch_dtype=torch.float16,
                                                 low_cpu_mem_usage=True,
                                                 cache_dir=IC_LIGHT_DIR)
    vae = AutoencoderKL.from_pretrained(SD15_REPO, subfolder="vae",
                                        torch_dtype=torch.float16,
                                        low_cpu_mem_usage=True,
                                        cache_dir=IC_LIGHT_DIR)
    unet = UNet2DConditionModel.from_pretrained(SD15_REPO, subfolder="unet",
                                                torch_dtype=torch.float16,
                                                low_cpu_mem_usage=True,
                                                cache_dir=IC_LIGHT_DIR)

    conv_in_ch = MODEL_CONV_IN[mode]
    with torch.no_grad():
        new_conv_in = torch.nn.Conv2d(conv_in_ch, unet.conv_in.out_channels,
                                      unet.conv_in.kernel_size,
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

    # IC-Light weights are a DELTA over the base UNet. Merge in place (fp16,
    # zero extra RAM); the official fp32 dict-merge path is the fallback.
    sd_offset = sf.load_file(model_file)
    model_sd = unet.state_dict()
    merged = False
    try:
        merged = _merge_delta_inplace(model_sd, sd_offset)
    except Exception as e:
        print(f"[IC-Light] In-place merge failed ({e}); using the official dict merge.")
        merged = False
    if not merged:
        print("[IC-Light] Falling back to the official sd_merged merge (more RAM).")
        sd_origin = unet.state_dict()
        sd_merged = {k: sd_origin[k] + sd_offset[k].to(sd_origin[k].dtype)
                     for k in sd_origin.keys()}
        unet.load_state_dict(sd_merged, strict=True)
        del sd_origin, sd_merged
    del model_sd, sd_offset
    gc.collect()
    print(f"[IC-Light] Weights merged (RAM after: {_ram_gb():.1f} GB).")

    scheduler = DPMSolverMultistepScheduler(
        num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
        algorithm_type="sde-dpmsolver++", use_karras_sigmas=True, steps_offset=1)

    common = dict(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                  scheduler=scheduler, safety_checker=None, requires_safety_checker=False,
                  feature_extractor=None, image_encoder=None)
    PIPES = {'t2i': StableDiffusionPipeline(**common),
             'i2i': StableDiffusionImg2ImgPipeline(**common)}
    _ACTIVE_MODE = mode


def _to_gpu(mode):
    _build_pipes(mode)
    device = torch.device('cuda')
    vae_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    PIPES['t2i'].text_encoder.to(device=device, dtype=torch.float16)
    PIPES['t2i'].vae.to(device=device, dtype=vae_dtype)
    PIPES['t2i'].unet.to(device=device, dtype=torch.float16)
    PIPES['t2i'].unet.set_attn_processor(AttnProcessor2_0())
    PIPES['t2i'].vae.set_attn_processor(AttnProcessor2_0())
    # VRAM note: AttnProcessor2_0 (SDPA) is memory-efficient and does NOT honor
    # enable_attention_slicing; enable_vae_slicing slices the batch dimension
    # only, so it is a no-op for single-image runs. The ~13 GB readings on T4
    # are mostly the CUDA caching allocator's RESERVED pool, not live tensors —
    # torch.cuda.empty_cache() between passes releases it (see process_*).
    # try:
    #     PIPES['t2i'].enable_attention_slicing()
    #     PIPES['t2i'].enable_vae_slicing()
    #     PIPES['i2i'].enable_attention_slicing()
    #     PIPES['i2i'].enable_vae_slicing()
    # except Exception as e:
    #     print(f'[IC-Light] Warning: could not enable memory-efficient slicing: {e}')
    torch.cuda.empty_cache()
    return PIPES['t2i'].vae


def _to_cpu():
    if PIPES is not None:
        for p in PIPES.values():
            p.unet.to('cpu')
            p.vae.to('cpu')
            p.text_encoder.to('cpu')
    gc.collect()
    torch.cuda.empty_cache()
# ----------------------------- preview ----------------------------
def _get_vaeapp():
    """Fooocus's own preview decoder (vaeapp_sd15.pth) — the same one the main
    generation preview uses. Zero download, ~0.1 MB fp16 in VRAM, ~1-3 ms per
    decode at 2x latent resolution. Reuses the main pipeline's cache
    (modules.core.VAE_approx_models) — never freed by IC-Light, it belongs to
    the main preview infrastructure."""
    global _VAEAPP
    if _VAEAPP is not None:
        return _VAEAPP
    try:
        filename = os.path.join(modules.config.path_vae_approx, 'vaeapp_sd15.pth')
        if filename in core.VAE_approx_models:
            _VAEAPP = core.VAE_approx_models[filename]
        else:
            sd = torch.load(filename, map_location='cpu', weights_only=True)
            model = core.VAEApprox()
            model.load_state_dict(sd)
            del sd
            model.eval()
            if mm.should_use_fp16():
                model.half()
            model.to('cuda')
            _VAEAPP = model
            core.VAE_approx_models[filename] = model   # shared cache
        print('[IC-Light] vaeapp preview decoder ready.')
    except Exception as e:
        print(f'[IC-Light] vaeapp unavailable ({e}) — previews will be skipped.')
        _VAEAPP = None
    return _VAEAPP

# ----------------------------- helpers ----------------------------
def _run_rmbg(img):
    """Foreground extraction via rembg (replaces BriaRMBG / CC BY-NC weights).
    The IC-Light models are trained on cut-out foregrounds: this step is required."""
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
    chunks = [[id_start] + tokens[i:i + chunk_length] + [id_end]
              for i in range(0, len(tokens), chunk_length)]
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


def _parse_hex_color(color, default=(64, 64, 64)):
    """'#RRGGBB' (ColorPicker) -> (r, g, b). Invalid input falls back to the
    official IC-Light grey 64 (the value the old hard-coded Ambient used)."""
    if not isinstance(color, str) or not color.strip():
        return default
    s = color.strip().lstrip('#')
    if len(s) == 3:  # '#fff' shorthand -> '#ffffff'
        s = ''.join(ch * 2 for ch in s)
    if len(s) != 6 or any(ch not in '0123456789abcdefABCDEF' for ch in s):
        return default
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _gradient_bg(source, image_width, image_height, lo=32, hi=224, bg_color='#404040'):
    """Directional gradient backgrounds (official values differ per demo:
    fc/fcon use 255/0, fbc uses 224/32). Both the Ambient plane and the
    directional gradients are tinted with bg_color: the gradient endpoints
    are color * lo/64 and color * hi/64, so the default #404040 (grey 64)
    reproduces the official values exactly (32..224 for fbc, 0..255 for fc)."""
    r, g, b = _parse_hex_color(bg_color)
    color = np.array([r, g, b], dtype=np.float32) / 64.0   # scale vs official grey
    if source in (BGSource.LEFT, BGSource.RIGHT, BGSource.TOP, BGSource.BOTTOM):
        a, b = (hi, lo) if source in (BGSource.LEFT, BGSource.TOP) else (lo, hi)
        if source in (BGSource.LEFT, BGSource.RIGHT):
            ramp = np.tile(np.linspace(a, b, image_width), (image_height, 1))
        else:
            ramp = np.tile(np.linspace(a, b, image_height)[:, None], (1, image_width))
        image = ramp[..., None] * color[None, None, :]     # (H, W) -> (H, W, 3)
        return image.clip(0, 255).astype(np.uint8)
    if source == BGSource.AMBIENT:
        plane = np.zeros(shape=(image_height, image_width, 3), dtype=np.uint8)
        plane[..., 0], plane[..., 1], plane[..., 2] = r, g, b
        return plane
    return None


def _concat_single(fg, vae):
    conds = _numpy2pytorch([fg]).to(device=vae.device, dtype=vae.dtype)
    return vae.encode(conds).latent_dist.mode() * vae.config.scaling_factor


def _concat_pair(fg, bg, vae):
    conds = _numpy2pytorch([fg, bg]).to(device=vae.device, dtype=vae.dtype)
    conds = vae.encode(conds).latent_dist.mode() * vae.config.scaling_factor
    return torch.cat([c[None, ...] for c in conds], dim=1)


# ----------------------------- core -------------------------------
@torch.inference_mode()
def process_fc(mode, input_fg, prompt, image_width, image_height, seed, steps,
               a_prompt, n_prompt, cfg, highres_scale, highres_denoise,
               lowres_denoise, bg_source, preview_cb=None, progress_cb=None):
    """fc / fcon pipeline: official gradio_demo.py recipe."""
    device = torch.device('cuda')
    vae = _to_gpu(mode)

    input_bg = _gradient_bg(bg_source, image_width, image_height, lo=0, hi=255)

    rng = torch.Generator(device=device).manual_seed(int(seed))

    def _make_cb(base, span, total, with_preview):
        def _cb(pipe, i, t, cb_kwargs):
            if progress_cb is not None:
                progress_cb(base + span * (i + 1) / total, f'step {i + 1}/{total}')
            if with_preview and preview_cb is not None:
                dec = _get_vaeapp()
                if dec is not None:
                    x = cb_kwargs['latents'][0:1].to(next(dec.parameters()).dtype)
                    img = dec(x) * 127.5 + 127.5
                    img = img.movedim(1, -1)[0].float().cpu().numpy() \
                           .clip(0, 255).astype(np.uint8)
                    preview_cb(img)
            return cb_kwargs
        return _cb

    fg = _resize_and_center_crop(input_fg, image_width, image_height)
    concat_conds = _concat_single(fg, vae)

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
            callback_on_step_end=_make_cb(0.05, 0.45, steps, True),
        ).images.to(vae.dtype) / vae.config.scaling_factor
    else:
        bg = _resize_and_center_crop(input_bg, image_width, image_height)
        bg_latent = _concat_single(bg, vae)
        steps_i2i = max(1, int(round(steps / lowres_denoise)))
        # img2img executes only int(n * strength) steps of the schedule
        executed_i2i = max(1, int(steps_i2i * lowres_denoise))
        latents = PIPES['i2i'](
            image=bg_latent, strength=lowres_denoise,
            prompt_embeds=conds, negative_prompt_embeds=unconds,
            width=image_width, height=image_height,
            num_inference_steps=steps_i2i, num_images_per_prompt=1,
            generator=rng, output_type='latent', guidance_scale=cfg,
            cross_attention_kwargs={'concat_conds': concat_conds},
            callback_on_step_end=_make_cb(0.05, 0.40, executed_i2i, True),
        ).images.to(vae.dtype) / vae.config.scaling_factor

    pixels = vae.decode(latents).sample
    del latents
    pixels = _pytorch2numpy(pixels)
    if progress_cb is not None:
        progress_cb(0.50, 'decoding lowres ...')

    # release the lowres pass's reserved VRAM before the highres pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- highres refinement pass (official two-pass scheme) ----
    target_width = int(round(image_width * highres_scale / 64.0) * 64)
    target_height = int(round(image_height * highres_scale / 64.0) * 64)
    pixels = [_resize_without_crop(p, target_width, target_height) for p in pixels]

    pixels_t = _numpy2pytorch(pixels).to(device=vae.device, dtype=vae.dtype)
    latents = vae.encode(pixels_t).latent_dist.mode() * vae.config.scaling_factor
    del pixels, pixels_t
    latents = latents.to(device=PIPES['t2i'].unet.device, dtype=PIPES['t2i'].unet.dtype)

    image_height, image_width = latents.shape[2] * 8, latents.shape[3] * 8
    fg = _resize_and_center_crop(input_fg, image_width, image_height)
    concat_conds = _concat_single(fg, vae)

    steps_hr = max(1, int(round(steps / highres_denoise)))
    # img2img executes only int(n * strength) steps of the schedule
    executed_hr = max(1, int(steps_hr * highres_denoise))
    latents = PIPES['i2i'](
        image=latents, strength=highres_denoise,
        prompt_embeds=conds, negative_prompt_embeds=unconds,
        width=image_width, height=image_height,
        num_inference_steps=steps_hr, num_images_per_prompt=1,
        generator=rng, output_type='latent', guidance_scale=cfg,
        cross_attention_kwargs={'concat_conds': concat_conds},
        callback_on_step_end=_make_cb(0.50, 0.48, executed_hr, True),
    ).images.to(vae.dtype) / vae.config.scaling_factor

    pixels = vae.decode(latents).sample
    results = _pytorch2numpy(pixels)
    del pixels, latents, concat_conds, conds, unconds, fg
    if progress_cb is not None:
        progress_cb(1.0, 'saving ...')

    _to_cpu()
    return results


@torch.inference_mode()
def process_fbc(input_fg, input_bg, prompt, image_width, image_height, seed, steps,
                a_prompt, n_prompt, cfg, highres_scale, highres_denoise, bg_source,
                bg_color='#404040',preview_cb=None, progress_cb=None):
    """fbc pipeline: official gradio_demo_bg.py recipe.
    The background is a CONDITION (not an initial latent): the main pass is t2i."""
    device = torch.device('cuda')
    vae = _to_gpu('fbc')

    bg_source = BGSource(bg_source)
    if bg_source == BGSource.UPLOAD_FLIP and input_bg is not None:
        input_bg = np.fliplr(input_bg)
    elif bg_source in (BGSource.UPLOAD, BGSource.UPLOAD_FLIP):
        if input_bg is None:
            gr.Warning('IC-Light fbc: upload a background image or pick another '
                       'Background Source.')
            return None
    else:
        input_bg = _gradient_bg(bg_source, image_width, image_height, lo=32, hi=224, bg_color=bg_color)

    rng = torch.Generator(device=device).manual_seed(int(seed))

    def _make_cb(base, span, total, with_preview):
        def _cb(pipe, i, t, cb_kwargs):
            if progress_cb is not None:
                progress_cb(base + span * (i + 1) / total, f'step {i + 1}/{total}')
            if with_preview and preview_cb is not None:
                dec = _get_vaeapp()
                if dec is not None:
                    x = cb_kwargs['latents'][0:1].to(next(dec.parameters()).dtype)
                    img = dec(x) * 127.5 + 127.5
                    img = img.movedim(1, -1)[0].float().cpu().numpy() \
                           .clip(0, 255).astype(np.uint8)
                    preview_cb(img)
            return cb_kwargs
        return _cb

    fg = _resize_and_center_crop(input_fg, image_width, image_height)
    bg = _resize_and_center_crop(input_bg, image_width, image_height)
    concat_conds = _concat_pair(fg, bg, vae)

    conds, unconds = _encode_prompt_pair(
        PIPES['t2i'].tokenizer, PIPES['t2i'].text_encoder, device,
        prompt + ', ' + a_prompt, n_prompt)

    latents = PIPES['t2i'](
        prompt_embeds=conds, negative_prompt_embeds=unconds,
        width=image_width, height=image_height,
        num_inference_steps=steps, num_images_per_prompt=1,
        generator=rng, output_type='latent', guidance_scale=cfg,
        cross_attention_kwargs={'concat_conds': concat_conds},
        callback_on_step_end=_make_cb(0.05, 0.80, steps, True),
    ).images.to(vae.dtype) / vae.config.scaling_factor

    pixels = vae.decode(latents).sample
    del latents
    pixels = _pytorch2numpy(pixels)
    if progress_cb is not None:
        progress_cb(0.85, 'decoding ...')

    # release the main pass's reserved VRAM before the highres pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- highres refinement pass ----
    target_width = int(round(image_width * highres_scale / 64.0) * 64)
    target_height = int(round(image_height * highres_scale / 64.0) * 64)
    pixels = [_resize_without_crop(p, target_width, target_height) for p in pixels]

    pixels_t = _numpy2pytorch(pixels).to(device=vae.device, dtype=vae.dtype)
    latents = vae.encode(pixels_t).latent_dist.mode() * vae.config.scaling_factor
    del pixels, pixels_t
    latents = latents.to(device=PIPES['t2i'].unet.device, dtype=PIPES['t2i'].unet.dtype)

    image_height, image_width = latents.shape[2] * 8, latents.shape[3] * 8
    fg = _resize_and_center_crop(input_fg, image_width, image_height)
    bg = _resize_and_center_crop(input_bg, image_width, image_height)
    concat_conds = _concat_pair(fg, bg, vae)

    steps_hr = max(1, int(round(steps / highres_denoise)))
    # img2img executes only int(n * strength) steps of the schedule
    executed_hr = max(1, int(steps_hr * highres_denoise))
    latents = PIPES['i2i'](
        image=latents, strength=highres_denoise,
        prompt_embeds=conds, negative_prompt_embeds=unconds,
        width=image_width, height=image_height,
        num_inference_steps=steps_hr, num_images_per_prompt=1,
        generator=rng, output_type='latent', guidance_scale=cfg,
        cross_attention_kwargs={'concat_conds': concat_conds},
        callback_on_step_end=_make_cb(0.85, 0.13, executed_hr, True),
    ).images.to(vae.dtype) / vae.config.scaling_factor

    pixels = vae.decode(latents).sample
    results = _pytorch2numpy(pixels)
    del pixels, latents, concat_conds, conds, unconds, fg, bg
    if progress_cb is not None:
        progress_cb(1.0, 'saving ...')

    _to_cpu()
    return results

# ----------------------------- UI ---------------------------------
def ic_light_ui():
    with gr.Row():
        tutorial('ic_light.md')
    with gr.Row():
        with gr.Column(scale=2):
            with gr.Row():
                progress_window = grh.Image(
                    label='Preview', show_label=False, visible=True, height=380,
                    elem_classes=['main_view'],
                    value=f'css/ic_light.png')
                progress_gallery = gr.Gallery(
                    label='Finished Images', show_label=True, object_fit='contain',
                    height=380, visible=False,
                    elem_classes=['main_view', 'image_gallery'])
            progress_html = gr.HTML(
                value=modules.html.make_progress_html(0, 'IC-Light is ready'),
                visible=False, elem_id='ic-light-progress-bar',
                elem_classes='progress-bar')
            output_gallery = gr.Gallery(
                height=380, object_fit='contain', label='Outputs', visible=False,
                elem_classes=['resizable_area', 'main_view', 'final_gallery',
                              'image_gallery'])

    with gr.Row():
        with gr.Column(scale=17):
            with gr.Row():
                prompt = gr.Textbox(label="Lighting prompt",value='warm atmosphere, at home, bedroom')
        with gr.Column(scale=3, min_width=0):
            relight_button = gr.Button(label="Relight",value="Relight",elem_classes='type_row',visible=True)
    with gr.Row():
        with gr.Column():
            input_fg = gr.Image(source='upload', type="numpy", label="Foreground", height=380)
        with gr.Column():
            input_bg = gr.Image(source='upload', type="numpy", label="Background (fbc)",
                                    height=380, visible=False)
    with gr.Row():
        mode = gr.Radio(choices=list(MODE_LABELS.values()),
                            value=MODE_LABELS['fc'], label='IC-Light model', type='index')

    with gr.Row():
        bg_source_fc = gr.Radio(
            choices=[source.value for source in MODE_BG_SOURCES['fc']],
            value=BGSource.NONE.value,
            label='Lighting Preference — fc',
            type='index',
            visible=True,
        )
        bg_source_fbc = gr.Radio(
            choices=[source.value for source in MODE_BG_SOURCES['fbc']],
            value=BGSource.UPLOAD.value,
            label='Lighting Preference — fbc',
            type='index',
            visible=False,
        )
        bg_source_fcon = gr.Radio(
            choices=[source.value for source in MODE_BG_SOURCES['fcon']],
            value=BGSource.NONE.value,
            label='Lighting Preference — fcon',
            type='index',
            visible=False,
        )
    with gr.Row():
        quick = gr.Dataset(samples=[[x] for x in QUICK_PROMPTS],
                               label='Lighting Quick List', components=[prompt])



    # with gr.Row():
    #     relight_button = gr.Button(value="Relight", variant='primary')
    # with gr.Row():
    #     with gr.Column():
    #         with gr.Row():
    #             input_fg = gr.Image(source='upload', type="numpy", label="Foreground", height=380)
    #             input_bg = gr.Image(source='upload', type="numpy", label="Background (fbc)",
    #                                 height=380, visible=False)

            # prompt = gr.Textbox(label="Lighting prompt",
            #                     value='warm atmosphere, at home, bedroom')



    with gr.Accordion("Advanced options", open=False):
        with gr.Row():
            image_width = gr.Slider(label="Image Width", minimum=256, maximum=1024,
                                    value=512, step=64)
            image_height = gr.Slider(label="Image Height", minimum=256, maximum=1024,
                                        value=512, step=64)
        with gr.Row():
            with gr.Group():
                seed_random = gr.Checkbox(label='Random', value=False)
                seed = gr.Number(label="Seed", value=12345, precision=0)
            image_number = gr.Slider(label="Image Number",
                                     minimum=1, maximum=8, value=1, step=1)
            steps = gr.Slider(label="Steps", minimum=1, maximum=100, value=25, step=1)
        cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=32.0, value=2, step=0.01)
        lowres_denoise = gr.Slider(label="Lowres Denoise (for initial latent)",
                                    minimum=0.1, maximum=1.0, value=0.9, step=0.01)
        highres_scale = gr.Slider(label="Highres Scale", minimum=1.0, maximum=3.0,
                                    value=1.5, step=0.01)
        highres_denoise = gr.Slider(label="Highres Denoise", minimum=0.1, maximum=0.9,
                                    value=0.5, step=0.01)
        a_prompt = gr.Textbox(label="Added Prompt", value='best quality')
        n_prompt = gr.Textbox(label="Negative Prompt",
                                value='lowres, bad anatomy, bad hands, cropped, worst quality')
        bg_color = gr.ColorPicker(
            label='Background Color (fbc)', value='#404040',
            info='Tint for the Ambient plane and the directional gradients; '
                '#404040 is the official grey. Applies to fbc only.')

    # FC_BG_SOURCES = [BGSource.NONE, BGSource.LEFT, BGSource.RIGHT, BGSource.TOP, BGSource.BOTTOM]
    # FBC_BG_SOURCES = [BGSource.UPLOAD, BGSource.UPLOAD_FLIP, BGSource.AMBIENT,
    #                   BGSource.LEFT, BGSource.RIGHT, BGSource.TOP, BGSource.BOTTOM]

    def on_mode_change(index):
        mode = MODE_KEYS[int(index)]
        is_fbc = mode == 'fbc'

        return [
            gr.update(visible=is_fbc),
            gr.update(value=20 if is_fbc else 25),
            gr.update(value=7.0 if is_fbc else 2.0),
            gr.update(visible=not is_fbc),
            gr.update(samples=[[x] for x in (
                QUICK_PROMPTS_FBC if is_fbc else QUICK_PROMPTS
            )]),
            gr.update(visible=mode == 'fc'),
            gr.update(visible=mode == 'fbc'),
            gr.update(visible=mode == 'fcon'),
        ]

    def on_upload(image):
        if image is None:
            return gr.update(), gr.update()
        h, w = image.shape[:2]
        k = min(768 / max(h, w), 1.0)
        return (gr.update(value=max(256, min(1024, int(round(w * k / 64)) * 64))),
                gr.update(value=max(256, min(1024, int(round(h * k / 64)) * 64))))

    def quick_fill(y, evt: gr.SelectData):
        selected = evt.value
        if isinstance(selected, (list, tuple)):
            selected = selected[0]

        return f'{y}, {selected}' if y.strip() else selected

    def run_relight(
        mode, input_fg, input_bg, prompt, image_width, image_height,
        seed, image_number, steps, a_prompt, n_prompt, cfg,
        lowres_denoise, highres_scale, highres_denoise,
        bg_source_fc_index, bg_source_fbc_index, bg_source_fcon_index,bg_color
    ):
        # start (main-style): показать бар, очистить окно предпросмотра
        yield gr.update(
            visible=True,
            value=modules.html.make_progress_html(
                1, 'Waiting for IC-Light task to start ...'
            ),
        ), \
            gr.update(visible=True, value=None), \
            gr.update(visible=False, value=None), \
            gr.update(visible=False, value=None)

        unload_fooocus_completely()

        mode = MODE_KEYS[int(mode)]

        bg_source_index = {
            'fc': bg_source_fc_index,
            'fbc': bg_source_fbc_index,
            'fcon': bg_source_fcon_index,
        }[mode]

        bg_source = resolve_bg_source(mode, bg_source_index, input_bg)

        yield gr.update(visible=True, value=modules.html.make_progress_html(2, 'Extracting foreground ...')), \
            gr.update(), \
            gr.update(), \
            gr.update()

        input_fg = _run_rmbg(input_fg)  # IC-Light expects a cut-out foreground

        events = queue_module.Queue()

        def _log_results(imgs, task_seed, img_tag):
            # per-image entries in the shared per-day log (outputs/<date>/log.html),
            # same mechanism as the main generation; the file is created on the
            # first write if it does not exist yet
            for img in imgs:
                d = [('', 'ic_light', 'IC_Light')]
                d.append(('Prompt', 'prompt', prompt + ', ' + a_prompt))
                d.append(('Negative Prompt', 'negative_prompt', n_prompt))
                d.append(('IC-Light Model', 'iclight_model', mode))
                d.append(('Background Source', 'bg_source', bg_source.value))
                d.append(('Seed', 'seed', task_seed))
                d.append(('Image Number', 'image_number', img_tag))
                d.append(('Steps', 'steps', steps))
                d.append(('Guidance Scale', 'guidance_scale', cfg))
                if mode == 'fbc':
                    d.append(('Background Image', 'background_image',
                              'uploaded' if input_bg is not None
                              else 'generated (ambient/gradient)'))
                else:
                    d.append(('Lowres Denoise', 'lowres_denoise', lowres_denoise))
                d.append(('Highres Scale', 'highres_scale', highres_scale))
                d.append(('Highres Denoise', 'highres_denoise', highres_denoise))
                d.append(('Resolution', 'resolution', f'{img.shape[1]} x {img.shape[0]}'))
                modules.private_logger.log(img, metadata=d, name_prefix=f'iclight_{mode}')

        def worker():
            all_results = []
            n = max(1, int(image_number))
            try:
                for i in range(n):
                    # main-generation seeding: seed + i (wrapped at MAX_SEED)
                    task_seed = (int(seed) + i) % (constants.MAX_SEED + 1)

                    def progress_cb(frac, desc, _i=i, _n=n):
                        events.put(('progress', (_i + frac) / _n,
                                    f'image {_i + 1}/{_n}: {desc}'))

                    def preview_cb(img):
                        events.put(('preview', img))

                    if mode == 'fbc':
                        res = process_fbc(input_fg, input_bg, prompt, int(image_width),
                                          int(image_height), task_seed, int(steps),
                                          a_prompt, n_prompt, float(cfg),
                                          float(highres_scale), float(highres_denoise),
                                          bg_source, bg_color, preview_cb=preview_cb,
                                          progress_cb=progress_cb,)
                    else:
                        res = process_fc(mode, input_fg, prompt, int(image_width),
                                         int(image_height), task_seed, int(steps),
                                         a_prompt, n_prompt, float(cfg),
                                         float(highres_scale), float(highres_denoise),
                                         float(lowres_denoise), bg_source,
                                         preview_cb=preview_cb, progress_cb=progress_cb)

                    if res is None:  # fbc: no background uploaded (warning already shown)
                        break

                    _log_results(res, task_seed, f'{i + 1} of {n}')
                    all_results += res
                    events.put(('results', list(all_results)))
                events.put(('done', all_results))
            except torch.cuda.OutOfMemoryError:
                events.put(('oom', None))
            except Exception as e:
                events.put(('error', str(e)))

        threading.Thread(target=worker, daemon=True).start()

        results = None
        finished = False
        while not finished:
            event = events.get()
            flag = event[0]
            if flag == 'progress':
                _, frac, desc = event
                yield gr.update(
                    visible=True,
                    value=modules.html.make_progress_html(
                        frac * 100, f'IC-Light: {desc}'
                    ),
                ), \
                    gr.update(), \
                    gr.update(), \
                    gr.update(visible=False)

            elif flag == 'preview':
                _, img = event
                yield gr.update(), \
                    gr.update(visible=True, value=img), \
                    gr.update(), \
                    gr.update(visible=False)
            elif flag == 'results':
                _, images = event
                yield gr.update(visible=True), \
                    gr.update(visible=True), \
                    gr.update(visible=True, value=images), \
                    gr.update(visible=False)
            elif flag == 'done':
                results = event[1]
                finished = True
            elif flag == 'oom':
                _free_pipes()
                unload_fooocus_completely()
                gr.Warning('IC-Light: out of VRAM. Reduce Image Width/Height '
                           'or Highres Scale.')
                yield gr.update(visible=True, value=modules.html.make_progress_html(100, 'IC-Light: out of VRAM')), \
                    gr.update(), \
                    gr.update(), \
                    gr.update()
                finished = True
            elif flag == 'error':
                gr.Warning(f'IC-Light error: {event[1]}')
                yield gr.update(visible=True, value=modules.html.make_progress_html(100, f'IC-Light error: {event[1]}')), \
                    gr.update(), \
                    gr.update(), \
                    gr.update()
                finished = True

        if results is not None:
            # finish (main-style): спрятать бар и окно, показать галерею
            yield gr.update(visible=False), \
                gr.update(visible=False), \
                gr.update(visible=False), \
                gr.update(visible=True, value=results)

    input_fg.upload(on_upload, inputs=input_fg, outputs=[image_width, image_height],
                    show_progress=False, queue=False)
    quick.select(quick_fill, inputs=prompt, outputs=prompt,
                 show_progress=False, queue=False)

    mode.change(
        on_mode_change,
        inputs=mode,
        outputs=[
            input_bg, steps, cfg, lowres_denoise, quick,
            bg_source_fc, bg_source_fbc, bg_source_fcon,
        ],
        queue=False,
        show_progress=False,
    )

    # relight_button.click(lambda: gr.update(interactive=False), outputs=relight_button,
    #                      queue=False) \
    #     .then(run_relight,
    #           inputs=[mode, input_fg, input_bg, prompt, image_width, image_height,
    #                   seed, steps, a_prompt, n_prompt, cfg, lowres_denoise,
    #                   highres_scale, highres_denoise, bg_source],
    #           outputs=[progress_html, progress_window, output_gallery]) \
    #     .then(lambda: gr.update(interactive=True), outputs=relight_button, queue=False)
    def random_checked(r):
        return gr.update(visible=not r)  # main-gen behavior: Random hides the field

    def refresh_seed(r, seed_string):
        # main-generation behavior: with Random a fresh seed is picked per run
        # and written back into the field (visible, reproducible, logged)
        if r:
            return random.randint(constants.MIN_SEED, constants.MAX_SEED)
        try:
            seed_value = int(seed_string)
            if constants.MIN_SEED <= seed_value <= constants.MAX_SEED:
                return seed_value
        except ValueError:
            pass
        return random.randint(constants.MIN_SEED, constants.MAX_SEED)

    seed_random.change(random_checked, inputs=[seed_random], outputs=[seed],
                       queue=False, show_progress=False)
    relight_button.click(lambda: (gr.update(interactive=False),[]),outputs=[relight_button,output_gallery]) \
        .then(refresh_seed, inputs=[seed_random, seed], outputs=seed) \
        .then(run_relight,
                inputs=[
                    mode, input_fg, input_bg, prompt, image_width, image_height,
                    seed, image_number, steps, a_prompt, n_prompt, cfg,
                    lowres_denoise, highres_scale, highres_denoise,
                    bg_source_fc, bg_source_fbc, bg_source_fcon,bg_color
                ],
              outputs=[
                  progress_html,
                  progress_window,
                  progress_gallery,
                  output_gallery,
              ]) \
        .then(lambda: (gr.update(interactive=True),gr.update(visible=True)),outputs=[relight_button,output_gallery])
