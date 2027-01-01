"""Fooocus glue + StableDiffusion wrapper for stable-diffusion.cpp.

Stylistic copy of william-murray1204/stable-diffusion-cpp-python (class
`StableDiffusion`, simple keyword-argument generation calls), adapted to the
migrated opaque C API of leejet/stable-diffusion.cpp. The ctypes layer lives
in modules/sdcpp_bridge.py (policy-free); engine install/update in
modules/sdcpp_manager.py.

Parameter policy (29.12, после первой успешной генерации):
- ALL Fooocus UI parameters (async_task) are forwarded to the engine;
- engine parameters WITHOUT a Fooocus UI counterpart are still present in the
  pipeline with their engine-default values (documented at each parameter);
- a parameter set to None is NOT sent to the engine ("Unset keys retain
  existing model-loading and generation defaults" — docs/guides/c_api.md);
  this is what keeps model-specific defaults (e.g. Ideogram CFG 1.0) intact.

Scope: PLAIN GENERATION ONLY (txt2img) — no extensions; unsupported features
produce explicit notices via async_task.model_fallback_notices. Pixel
post-processing mirrors the native flow: NSFW blackout + save_and_log +
yield_result.
"""

import os
import re
import inspect
import random

import numpy as np

from modules import config, model_family
from modules.constants import MAX_SEED
from modules.model_loader import load_file_from_url
from modules.sdcpp_manager import ensure_engine
from modules.sdcpp_bridge import load_library_cache, get_version, get_commit, SdCppContext

from modules.util import (apply_wildcards, get_file_from_folder_list,
                          remove_empty_str)
from modules.sdxl_styles import apply_style, apply_arrays, get_random_style, random_style_name
from extras.censor import default_censor

try:
    from extentions.module_translate import translate
except Exception:
    translate = None


# ===========================================================================
# ТЕСТОВЫЙ РЕЖИМ (отладка движка 28-29.12): захардкоженные параметры — зеркало
# рабочей CLI-команды (Ideogram 4.6). После успешной генерации ВЫКЛЮЧЕН.
# TEST_MODE = True → UI игнорируется, генерация идёт по константам _TEST_*.
# ===========================================================================
TEST_MODE = False

_TEST_MODEL = 'Ideogram-4.6-dev-Q6_K.gguf'
_TEST_VAE = 'diffusion_pytorch_model.safetensors'
_TEST_LLM = 'qwen3-vl-8b-instruct-q4_k_m.gguf'
_TEST_PROMPT = '''In a photorealistic, lifelike rendering with natural lighting and true-to-life textures, the image captures a strikingly modernized interpretation of Alice from Wonderland. The central subject is a woman with short, platinum blonde hair styled in a blunt bob, her face framed by soft, slightly tousled strands that catch the light. Her makeup is subtle yet deliberate: defined, dark eyeliner accentuates her intense gaze, and her lips are painted a muted red, contrasting with her pale complexion. Her expression is direct and unflinching — she stares straight into the camera with wide, piercing eyes that convey a mix of defiance, boredom, and quiet menace. She holds a lit cigarette between her fingers, the smoke curling upwards in delicate, wispy tendrils against the dark backdrop. Her attire is a deliberate fusion of Victorian innocence and contemporary rebellion: a blue and white dress reminiscent of Alice’s iconic outfit from Lewis Carroll’s novel, complete with puffy sleeves, ruffled trim, and a frilly hem. The fabric appears to be a heavy cotton or linen blend, detailed with fine lace edging along the cuffs and collar. However, this classic aesthetic is subverted by her heavily tattooed arms — intricate floral designs in black ink cover her forearms and wrists, culminating in vivid, realistic depictions of roses rendered in vibrant reds and deep greens on her right forearm. Her footwear is a stark contrast to the dress: a pair of worn, high-top Converse sneakers with white laces, grounding the otherwise theatrical ensemble in a distinctly modern, rebellious context. The setting is an intimate, slightly cluttered interior that evokes a vintage tea room or study — painted green wood paneling forms the background, beneath which rests a small wooden table laden with teacups and saucers, a white porcelain teapot, and a stack of newspapers. Behind her, a large chalkboard is propped against the wall, its surface inscribed with the word “Сумасшедшая” in elegant cursive script, flanked by delicate floral motifs drawn with chalk. The lighting is soft yet directional, illuminating her face, hands, and clothing while casting gentle shadows that add depth to the scene — particularly around the edges of the cigarette smoke and the intricate details of her tattoos. The color palette is richly saturated yet balanced: deep blues and stark whites dominate her attire, contrasted by the warm browns of the wooden furniture and the muted greens of the walls. The reds in her tattoos serve as a focal point, drawing the eye without overwhelming the composition. Compositionally, she occupies the center of the frame, seated on an old, slightly crooked chair that adds to the scene’s lived-in, nostalgic atmosphere. The camera angle is level and direct — a head-on perspective that forces the viewer into her gaze, creating an intimate, almost confrontational connection. The overall mood is one of quiet rebellion and surreal elegance. It blends the innocence of a classic literary character with the grit of modern street culture, suggesting a world where fantasy and reality are not separate but intertwined in a complex, sometimes unsettling way. The image feels like a staged portrait — carefully composed to evoke both nostalgia and dissonance, inviting the viewer to question what is real and what has been imagined, all while being drawn into the subject’s unwavering gaze.'''
_TEST_NEGATIVE = ''
_TEST_STEPS = 8
_TEST_CFG = 1.0
_TEST_WIDTH = 768
_TEST_HEIGHT = 1024
_TEST_SEED = 42          # дефолт seed нового CLI
_TEST_IMAGE_NUMBER = 1


# ===========================================
# Engine key whitelists (docs/guides/c_api.md, "Keys" table).
# Everything the wrapper sets must be listed here; extend to enable new
# engine features. extra_options bypasses the whitelist (escape hatch).
# ===========================================

# Context keys (model loading; sd_ctx_create / set_model_options).
ENGINE_CTX_KEYS = frozenset((
    # model/component files
    'model_path', 'diffusion_model_path', 'high_noise_diffusion_model_path',
    'uncond_diffusion_model_path', 'vae_path', 'taesd_path',
    'clip_l_path', 'clip_g_path', 'clip_vision_path', 't5xxl_path',
    'llm_path', 'llm_vision_path', 'control_net_path',
    'embeddings_connectors_path', 'audio_encoder_path', 'audio_vae_path',
    'tokenizer',
    # types / prediction / formats
    'wtype', 'prediction', 'vae_format', 'lora_apply_mode', 'rng_type',
    'sampler_rng_type', 'tensor_type_rules', 'model_args',
    # performance / placement
    'n_threads', 'flash_attn', 'diffusion_flash_attn', 'flash_attn_mode',
    'sage_attn', 'attn_type', 'attn_scale', 'linear_type', 'linear_scale',
    'segmented_compute', 'split_mode', 'batched_cfg',
    'conditioning_cache_size', 'auto_fit', 'enable_mmap', 'eager_load',
    'run_once', 'disable_prefetch', 'force_sdxl_vae_conv_scale',
    'backend', 'params_backend', 'max_ram', 'max_vram',
))

# Image generation keys (sd_generate_image).
ENGINE_IMG_KEYS = frozenset((
    # core
    'prompt', 'negative_prompt', 'width', 'height', 'seed', 'batch_count',
    'clip_skip', 'qwen_image_layers', 'strength',
    # sampling
    'sample.steps', 'sample.method', 'sample.scheduler', 'sample.eta',
    'sample.flow_shift', 'sample.sigmas', 'sample.args',
    'sample.guidance.txt_cfg', 'sample.guidance.img_cfg',
    'sample.guidance.distilled_guidance',
    # conditioning extras
    'loras', 'init_image', 'mask_image', 'ref_images',
    'control_image', 'control_strength', 'control_type',
    'circular_x', 'circular_y',
    # vae tiling
    'vae_tiling.enabled', 'vae_tiling.tile_size_w', 'vae_tiling.tile_size_h',
    'vae_tiling.target_overlap', 'vae_tiling.rel_size_w', 'vae_tiling.rel_size_h',
    'vae_tiling.temporal_tiling', 'vae_tiling.extra_tiling_args',
    # inference cache
    'cache.mode', 'cache.reuse_threshold', 'cache.start_percent',
    'cache.end_percent', 'cache.error_decay_rate',
    'cache.use_relative_threshold', 'cache.reset_error_on_compute',
    'cache.fn_compute_blocks', 'cache.bn_compute_blocks',
    'cache.residual_diff_threshold', 'cache.max_warmup_steps',
    'cache.max_cached_steps', 'cache.max_continuous_cached_steps',
    'cache.taylorseer_n_derivatives', 'cache.taylorseer_skip_interval',
    'cache.scm_mask', 'cache.scm_policy_dynamic',
    'cache.spectrum_w', 'cache.spectrum_m', 'cache.spectrum_lam',
    'cache.spectrum_window_size', 'cache.spectrum_flex_window',
    'cache.spectrum_warmup_steps', 'cache.spectrum_stop_percent',
    # hires fix
    'hires.enabled', 'hires.upscaler', 'hires.model_path', 'hires.scale',
    'hires.target_width', 'hires.target_height', 'hires.steps',
    'hires.denoising_strength', 'hires.upscale_tile_size', 'hires.sigmas',
))


def _filter_engine_keys(options, allowed, label):
    """Keep only whitelisted engine keys; log the ignored ones."""
    kept = {}
    ignored = []
    for key, value in options.items():
        if key in allowed:
            kept[key] = value
        else:
            ignored.append(key)
    if ignored:
        print(f'[SDCPP] ignoring non-engine {label}: {", ".join(sorted(ignored))}')
    return kept


# ===========================================
# High-level wrapper (stable-diffusion-cpp-python style)
# ===========================================

class StableDiffusion:
    """High-level wrapper for a stable-diffusion.cpp model (opaque C API).

    Accepts ALL parameters (binding-style keyword arguments). Set (non-None)
    values are forwarded to the engine; None keeps the engine/model default.
    `extra_options` is an explicit escape hatch that passes through unfiltered.

    Example (mirrors the stable-diffusion-cpp-python README):

        >>> sd = StableDiffusion(dll_path, diffusion_model_path="model.gguf",
        ...                      llm_path="qwen3-vl.gguf", vae_path="vae.safetensors")
        >>> images = sd.txt2img(prompt="a lovely cat", width=768, height=1024)
    """

    def __init__(
        self,
        dll_path,
        # --- model files ---
        model_path=None,
        diffusion_model_path=None,
        high_noise_diffusion_model_path=None,
        uncond_diffusion_model_path=None,
        vae_path=None,
        taesd_path=None,
        clip_l_path=None,
        clip_g_path=None,
        clip_vision_path=None,
        t5xxl_path=None,
        llm_path=None,
        llm_vision_path=None,
        control_net_path=None,
        embeddings_connectors_path=None,
        audio_encoder_path=None,
        audio_vae_path=None,
        tokenizer=None,
        # --- types / prediction / formats (strings) ---
        wtype=None,
        prediction=None,
        vae_format=None,
        lora_apply_mode=None,
        rng_type=None,
        sampler_rng_type=None,
        tensor_type_rules=None,
        model_args=None,
        # --- performance / placement ---
        n_threads=None,
        flash_attn=None,
        diffusion_flash_attn=None,
        flash_attn_mode=None,
        sage_attn=None,
        attn_type=None,
        attn_scale=None,
        linear_type=None,
        linear_scale=None,
        segmented_compute=None,
        split_mode=None,
        batched_cfg=None,
        conditioning_cache_size=None,
        auto_fit=None,
        enable_mmap=None,
        eager_load=None,
        run_once=None,
        disable_prefetch=None,
        force_sdxl_vae_conv_scale=None,
        backend=None,
        params_backend=None,
        max_ram=None,
        max_vram=None,
        # --- escape hatch for keys added after this wrapper was written ---
        extra_options=None,
    ):
        """Load a stable-diffusion.cpp model.

        Args:
            dll_path: Path to the engine shared library (from sdcpp_manager).
            model_path: Path to the full model (all components in one file;
                SD1.5/SDXL checkpoints, BFL single-file FLUX exports).
            diffusion_model_path: Standalone diffusion model (GGUF/Comfy exports;
                FLUX/SD3.5/Qwen/Ideogram GGUF quants).
            high_noise_diffusion_model_path: High-noise expert (Wan 2.2 MoE).
            uncond_diffusion_model_path: Unconditional transformer (Ideogram 4;
                4.6 runs at CFG 1 and does not need it).
            vae_path: Standalone VAE (Ideogram 4.6 → flux2_ae / its own
                diffusion_pytorch_model.safetensors; FLUX.1 → ae.safetensors).
            taesd_path: Tiny AutoEncoder for fast preview/decoding (low quality).
            clip_l_path: CLIP-L text encoder (FLUX.1, SD3.5).
            clip_g_path: CLIP-G text encoder (SD3.5).
            clip_vision_path: CLIP-Vision encoder (IP-Adapter/PhotoMaker paths).
            t5xxl_path: T5-XXL text encoder (FLUX.1, SD3.5).
            llm_path: LLM text encoder (Qwen3-VL-8B for Ideogram 4.6,
                Qwen2.5-VL for Qwen-Image).
            llm_vision_path: LLM vision tower.
            control_net_path: ControlNet model.
            embeddings_connectors_path: Embeddings connectors.
            audio_encoder_path / audio_vae_path: Audio components (video models).
            tokenizer: Tokenizer override.
            wtype: Weight type override ('auto' or names from sd_type_name:
                f32, f16, bf16, q8_0, q6_K, q5_K_M, q4_K_M, ...).
            prediction: Prediction mode: 'auto', 'eps' (SD1.x), 'v' (SD2),
                'edm_v', 'flow' (SD3.x), 'flux_flow'.
            vae_format: VAE format: 'auto', 'flux', 'sd3', 'flux2', 'wan'.
            lora_apply_mode: 'auto' | 'merge' (immediately) | 'forward'
                (at runtime; safer with quantized weights).
            rng_type / sampler_rng_type: 'std_default', 'cuda', 'cpu', 'auto'.
            tensor_type_rules: Weight type per tensor pattern
                (example: "^vae\\.=f16,model\\.=q8_0").
            model_args: Extra model args string.
            n_threads: CPU threads (None = engine default = physical cores).
            flash_attn / diffusion_flash_attn / flash_attn_mode / sage_attn:
                Attention options (reduce memory usage significantly).
            attn_type / attn_scale: Attention override ('auto','flash','sage',
                'sage1'..'sage3','int8','sol','spark','off').
            linear_type / linear_scale: Linear quantization ('auto','i8','raw'
                or module assignments like 'dit=i8,te=raw').
            segmented_compute / split_mode: Segmented (graph-cut) execution:
                'auto'/'on'/'off'; split_mode 'layer'/'row'.
            batched_cfg: Batch CFG (single UNet pass for CFG — VRAM savings).
            conditioning_cache_size: Conditioning cache size.
            auto_fit: Auto-fit model to memory budgets.
            enable_mmap: Memory-map model weights.
            eager_load: Read weights up to memory budgets at load.
            run_once: Release each component after its last use per run.
            disable_prefetch: Disable weight prefetch.
            force_sdxl_vae_conv_scale: Apply SDXL conv scale to an explicit VAE.
            backend / params_backend: ggml backend selection ('auto', 'cpu',
                'cuda0', 'cuda', ...; params_backend also 'disk').
            max_ram / max_vram: Memory budgets (e.g. "8GiB", 0 disables).
            extra_options: Raw {key: value} dict for anything else (passes
                through unfiltered — explicit escape hatch).
        """
        options = {}
        for key, value in locals().items():
            if key in ('self', 'dll_path', 'extra_options', 'options') or value is None:
                continue
            options[key] = value
        if extra_options:
            options.update(extra_options)

        # Whitelist first; extra_options is the explicit escape hatch
        # (passes through unfiltered — documented contract).
        self.ctx_options = _filter_engine_keys(options, ENGINE_CTX_KEYS, 'context options')
        if extra_options:
            self.ctx_options.update(extra_options)

        lib = load_library_cache.get(dll_path)
        self.dll_path = dll_path
        self._ctx = SdCppContext(lib, self.ctx_options)

    # -------------------------------------------
    # txt2img
    # -------------------------------------------

    def txt2img(
        self,
        prompt,
        negative_prompt="",
        width=512,
        height=512,
        sample_steps=20,
        sample_method=None,
        scheduler=None,
        seed=-1,
        batch_count=1,
        # --- guidance ---
        cfg_scale=None,
        image_cfg=None,
        guidance=None,
        # --- sampling extras (engine defaults when None) ---
        eta=None,
        flow_shift=None,
        sigmas=None,
        sample_args=None,
        # --- model conditioning ---
        clip_skip=None,
        loras=None,
        init_image=None,
        mask_image=None,
        ref_images=None,
        control_image=None,
        control_type=None,
        control_strength=None,
        strength=None,
        qwen_image_layers=None,
        circular_x=False,
        circular_y=False,
        # --- vae tiling (large resolutions / low VRAM) ---
        vae_tiling=False,
        vae_tiling_tile_size_w=None,
        vae_tiling_tile_size_h=None,
        vae_tiling_target_overlap=None,
        vae_tiling_rel_size_w=None,
        vae_tiling_rel_size_h=None,
        vae_tiling_temporal=None,
        vae_tiling_extra_tiling_args=None,
        # --- inference cache (speed-up on many steps) ---
        cache_mode=None,
        cache_reuse_threshold=None,
        cache_start_percent=None,
        cache_end_percent=None,
        cache_error_decay_rate=None,
        cache_use_relative_threshold=None,
        cache_reset_error_on_compute=None,
        cache_fn_compute_blocks=None,
        cache_bn_compute_blocks=None,
        cache_residual_diff_threshold=None,
        cache_max_warmup_steps=None,
        cache_max_cached_steps=None,
        cache_max_continuous_cached_steps=None,
        cache_taylorseer_n_derivatives=None,
        cache_taylorseer_skip_interval=None,
        cache_scm_mask=None,
        cache_scm_policy_dynamic=None,
        # --- hires fix (two-pass: upscale + refine) ---
        hires=False,
        hires_upscaler=None,
        hires_model_path=None,
        hires_scale=2.0,
        hires_target_width=0,
        hires_target_height=0,
        hires_steps=0,
        hires_denoising_strength=0.7,
        hires_upscale_tile_size=128,
        hires_sigmas=None,
        # --- engine-side and always active ---
        progress_callback=None,
        preview_mode='proj',
        preview_interval=1,
        preview_denoised=True,
        cancel_check=None,
        extra_options=None,
    ):
        """Generate images from a text prompt (plain generation).

        Every parameter below is an engine option from docs/guides/c_api.md.
        None / False / "" defaults mean "engine/model default" (the key is not
        sent), which preserves model-specific presets (e.g. Ideogram 4.6 runs
        euler + logit_normal + CFG 1 by itself).

        Args:
            prompt: The prompt to render.
            negative_prompt: The negative prompt (empty → not sent; SD1.5/SDXL
                use it; FLUX/Ideogram 4.6 mostly ignore it — CFG 1).
            width / height: Image size, in pixel space. Must be multiple of 8
                (SD) / 16 (FLUX, SD3, Qwen, Ideogram; sides 256–8192,
                Ideogram max area 4096×4096).
            sample_steps: Number of sample steps — официальные дефолты: Turbo
                (SD/SDXL-Turbo, SDXS) 1, дистиллированные (FLUX.2 klein,
                Qwen-2.1-Turbo, Krea2-Turbo, Lens-Turbo, LLaDA-Turbo,
                Mage-Flow-Turbo) 4–8, PiD 4, Z-Image-Turbo 9, Ideogram 4.6 12,
                Ming 12, P-H3 8, MiniMax-H3-Image 6, стандартные модели 20,
                Anima официально 30–50 (в движке капается до 20).
            sample_method: 'euler' (FLUX/SD3/Ideogram/Qwen default), 'euler_a'
                (SD1.5 default), 'heun', 'dpm2', 'dpm++2s_a', 'dpm++2m'
                (SDXL universal), 'dpm++2mv2', 'ipndm', 'ipndm_v', 'lcm'
                (LCM models), 'ddim_trailing' (Lightning), 'tcd',
                'res_multistep', 'res_2s', 'er_sde', 'euler_cfg_pp',
                'euler_a_cfg_pp', 'euler_ge', 'dpm++2m_sde', 'dpm++2m_sde_bt',
                'lms'. None → model default.
            scheduler: 'discrete' (SD1.5), 'karras' (SD1.5/SDXL general best),
                'exponential', 'ays' (SD1.x/SDXL/SVD), 'gits', 'sgm_uniform',
                'simple' (FLUX schnell), 'smoothstep', 'kl_optimal', 'lcm',
                'bong_tangent', 'ltx2', 'logit_normal' (Ideogram 4.6),
                'flux2', 'flux' (FLUX.1 dev), 'beta' (SD3.x), 'llada_image'.
                None → model default.
            seed: RNG seed (< 0 → random).
            batch_count: Number of images per call.
            cfg_scale: Text CFG (sample.guidance.txt_cfg) — официальные дефолты
                моделей: SD1.5/SD2 7.5, SDXL 5, SD3 medium 7, SD3.5 3.5–4.5,
                Qwen-Image 4, Anima/MOSS/ERNIE/SeFi/SenseNova 4, PixArt 4.5,
                Krea2 3.5, Chroma 3–3.5, Ovis/LLaDA/Lens/Mage-Flow 5, LongCat 4,
                MiniT2I 2.5, guidance-distilled модели (FLUX.*, Ideogram 4.6,
                Turbo-варианты, Qwen-Image-2.1) = 1.0. None → engine default.
            image_cfg: Image CFG (instruct-pix2pix-style models). None → auto.
            guidance: Distilled guidance (sample.guidance.distilled_guidance):
                FLUX.1-dev 3.5, Chroma 2.0–4.0; не используется другими.
                None → auto.
            eta: Noise multiplier for ancestral samplers (0.0–1.0; auto per
                sampler when None).
            flow_shift: Shift for flow-matching models: SD3.x 3.0,
                Qwen-Image 3.0, Wan 5.0, FLUX/Kleur 1.0. None → auto.
            sigmas: Custom sigma schedule, list of floats (strictly
                decreasing, ends with 0.0, ≥ 2 entries) — replaces scheduler.
            sample_args: Extra sampler args string (e.g.
                'strength_as_noise_level=true').
            clip_skip: Ignore last CLIP layers: SD1.5 typically 1–2, SDXL 1–2;
                meaningless for FLUX/SD3/Qwen/Ideogram (T5/LLM encoders).
                None/≤1 → model default.
            loras: [(full_path, multiplier), ...]. GGUF base models do not
                support LoRA (engine limitation).
            init_image: numpy HWC uint8 — img2img starting point.
            mask_image: numpy HWC uint8 — inpaint mask (needs init_image).
            ref_images: [numpy HWC uint8, ...] — reference images (FLUX
                Kontext, Qwen-Image-Edit, Ideogram 4.6 editing).
            control_image: numpy HWC uint8 — ControlNet condition image.
            control_type: 'none', 'openpose', 'depth', 'scribble', 'canny',
                'normal', 'segment', 'tile', 'repaint' (aliases: 'hed',
                'lineart').
            control_strength: ControlNet strength 0.0–1.0 (typical 0.6–1.0).
            strength: img2img denoising strength 0.0–1.0 (default 0.75);
                share of steps to run (img2img only).
            qwen_image_layers: Qwen-Image stacked layers count (rare).
            circular_x / circular_y: Circular RoPE wrapping on x/y axis
                (seamless/tileable images).
            vae_tiling: Decode VAE in tiles — big resolutions / low VRAM
                (e.g. ≥ 1536×1536). Slight seams possible.
            vae_tiling_tile_size_w / _h: Tile size in pixels (default 0 =
                auto from model).
            vae_tiling_target_overlap: Tile overlap, fraction of tile size
                (0.0–1.0, default 0.5).
            vae_tiling_rel_size_w / _h: Relative tile size — fraction of the
                image if < 1, tiles per dimension if ≥ 1 (overrides tile_size).
            vae_tiling_temporal: Temporal tiling for video VAEs.
            vae_tiling_extra_tiling_args: Extra tiling args string.
            cache_mode: Inference cache: 'disabled' (default), 'easycache'
                (universal, ~1.2–2× faster), 'ucache' (UNet models only),
                'dbcache'/'cache_dit' (DiT models only: FLUX/SD3/Qwen),
                'taylorseer', 'spectrum'. Can change output slightly.
            cache_reuse_threshold: Similarity threshold to reuse a cached
                block (0–1; easycache default 0.2).
            cache_start_percent / cache_end_percent: Cache active range of
                the step schedule (defaults 0.15 / 0.95).
            cache_error_decay_rate: Error accumulation decay (default 1.0).
            cache_use_relative_threshold: Interpret threshold relatively.
            cache_reset_error_on_compute: Reset error counter on compute.
            cache_fn_compute_blocks / cache_bn_compute_blocks: Force compute
                every N Fn/Bn blocks (default 8 / 0).
            cache_residual_diff_threshold: DBCache residual diff threshold
                (default 0.08).
            cache_max_warmup_steps: Always-compute warmup steps (default 8).
            cache_max_cached_steps / cache_max_continuous_cached_steps:
                Safety caps (-1 = unlimited).
            cache_taylorseer_n_derivatives / cache_taylorseer_skip_interval:
                TaylorSeer settings (1 / 1).
            cache_scm_mask: Cache-DIT steps mask '1,1,0,0,1...' (1=compute).
            cache_scm_policy_dynamic: SCM policy dynamic (True) / static.
            hires: Two-pass highres fix: upscale, then refine with the same
                model. Default latent bilinear ×2.
            hires_upscaler: 'latent' (default), 'latent_nearest',
                'latent_nearest_exact', 'latent_antialiased', 'latent_bicubic',
                'latent_bicubic_antialiased', 'lanczos', 'nearest', 'model'
                (needs hires_model_path), 'none'.
            hires_model_path: Model upscaler path (hires_upscaler='model').
            hires_scale: Upscale factor when target size is not set (default 2).
            hires_target_width / hires_target_height: Target size (0 = use
                hires_scale; only one set → square).
            hires_steps: Refinement steps (0 = inherit sample_steps).
            hires_denoising_strength: Refinement denoising (0.0001–1, 0.7).
            hires_upscale_tile_size: Tile size for model upscaler (128).
            hires_sigmas: Full refinement sigma schedule (overrides steps).
            progress_callback: Called as progress_callback(stage, completed,
                total, sample_pass, image_or_None); 'sampling' carries a
                preview frame (numpy HWC) when previews are enabled.
            preview_mode: 'proj' (instant, all families), 'tae' (needs
                taesd_path), 'vae' (slow, exact).
            preview_interval: Preview every Nth logical step.
            preview_denoised: Preview denoised (True) or noisy (False) frames.
            cancel_check: Polled while generating; True → cooperative cancel,
                txt2img returns [].
            extra_options: Raw {key: value} dict (passes through unfiltered).

        Returns:
            List of numpy HWC uint8 RGB images (empty if cancelled).
        """
        if width < 1 or height < 1:
            raise ValueError('width and height must be positive')
        if sample_steps < 1:
            raise ValueError('sample_steps must be at least 1')
        if batch_count < 1:
            raise ValueError('batch_count must be at least 1')

        if seed is None or seed < 0:
            seed = random.randint(0, 2 ** 63 - 1)

        img_opts = {
            'prompt': prompt,
            'width': int(width),
            'height': int(height),
            'sample.steps': int(sample_steps),
            'seed': int(seed),
            'batch_count': int(batch_count),
        }
        # Empty string is an explicit value for the engine — skip it (mirrors CLI).
        if negative_prompt:
            img_opts['negative_prompt'] = negative_prompt
        for key, value in (
                ('sample.method', sample_method),
                ('sample.scheduler', scheduler),
                ('sample.guidance.txt_cfg', cfg_scale),
                ('sample.guidance.img_cfg', image_cfg),
                ('sample.guidance.distilled_guidance', guidance),
                ('sample.eta', eta),
                ('sample.flow_shift', flow_shift),
                ('sample.args', sample_args),
                ('clip_skip', clip_skip),
                ('strength', strength),
                ('qwen_image_layers', qwen_image_layers)):
            if value is not None:
                img_opts[key] = value
        if sigmas:
            img_opts['sample.sigmas'] = [float(s) for s in sigmas]
        if loras:
            img_opts['loras'] = list(loras)
        if init_image is not None:
            img_opts['init_image'] = init_image
        if mask_image is not None:
            img_opts['mask_image'] = mask_image
        if ref_images:
            img_opts['ref_images'] = list(ref_images)
        if control_image is not None:
            img_opts['control_image'] = control_image
        if control_type:
            img_opts['control_type'] = control_type
        if control_strength is not None:
            img_opts['control_strength'] = float(control_strength)
        if circular_x:
            img_opts['circular_x'] = True
        if circular_y:
            img_opts['circular_y'] = True
        if vae_tiling:
            img_opts['vae_tiling.enabled'] = True
            for key, value in (
                    ('vae_tiling.tile_size_w', vae_tiling_tile_size_w),
                    ('vae_tiling.tile_size_h', vae_tiling_tile_size_h),
                    ('vae_tiling.target_overlap', vae_tiling_target_overlap),
                    ('vae_tiling.rel_size_w', vae_tiling_rel_size_w),
                    ('vae_tiling.rel_size_h', vae_tiling_rel_size_h),
                    ('vae_tiling.temporal_tiling', vae_tiling_temporal),
                    ('vae_tiling.extra_tiling_args', vae_tiling_extra_tiling_args)):
                if value is not None:
                    img_opts[key] = value
        if cache_mode:
            img_opts['cache.mode'] = cache_mode
            for key, value in (
                    ('cache.reuse_threshold', cache_reuse_threshold),
                    ('cache.start_percent', cache_start_percent),
                    ('cache.end_percent', cache_end_percent),
                    ('cache.error_decay_rate', cache_error_decay_rate),
                    ('cache.use_relative_threshold', cache_use_relative_threshold),
                    ('cache.reset_error_on_compute', cache_reset_error_on_compute),
                    ('cache.fn_compute_blocks', cache_fn_compute_blocks),
                    ('cache.bn_compute_blocks', cache_bn_compute_blocks),
                    ('cache.residual_diff_threshold', cache_residual_diff_threshold),
                    ('cache.max_warmup_steps', cache_max_warmup_steps),
                    ('cache.max_cached_steps', cache_max_cached_steps),
                    ('cache.max_continuous_cached_steps', cache_max_continuous_cached_steps),
                    ('cache.taylorseer_n_derivatives', cache_taylorseer_n_derivatives),
                    ('cache.taylorseer_skip_interval', cache_taylorseer_skip_interval),
                    ('cache.scm_mask', cache_scm_mask),
                    ('cache.scm_policy_dynamic', cache_scm_policy_dynamic)):
                if value is not None:
                    img_opts[key] = value
        if hires:
            img_opts['hires.enabled'] = True
            if hires_upscaler:
                img_opts['hires.upscaler'] = hires_upscaler
            if hires_model_path:
                img_opts['hires.model_path'] = hires_model_path
            img_opts['hires.scale'] = float(hires_scale)
            img_opts['hires.target_width'] = int(hires_target_width)
            img_opts['hires.target_height'] = int(hires_target_height)
            img_opts['hires.steps'] = int(hires_steps)
            img_opts['hires.denoising_strength'] = float(hires_denoising_strength)
            img_opts['hires.upscale_tile_size'] = int(hires_upscale_tile_size)
            if hires_sigmas:
                img_opts['hires.sigmas'] = [float(s) for s in hires_sigmas]

        # Whitelist first; extra_options is the explicit escape hatch
        # (passes through unfiltered — documented contract).
        img_opts = _filter_engine_keys(img_opts, ENGINE_IMG_KEYS, 'generation options')
        if extra_options:
            img_opts.update(extra_options)

        # (Re)register the progress callback while the context is idle.
        self._ctx.set_progress_callback(progress_callback, preview_mode,
                                        preview_interval, preview_denoised)
        print('[SDCPP] generate: ' + ', '.join(
            f'{k}={v}' for k, v in sorted(img_opts.items())
            if k not in ('prompt', 'negative_prompt')))
        images, infos = self._ctx.generate_image(img_opts, cancel_check=cancel_check)
        self.last_generation_info = infos[0] if infos else None
        return images

    # -------------------------------------------
    # Management
    # -------------------------------------------

    def engine_family(self):
        """Семейство модели ОТ ДВИЖКА (sd_get_model_version_name — тот же
        family-probe, что печатает 'Detected model family: Flux' в логе).
        Читает метаданные файла модели (без загрузки весов)."""
        return self._ctx.model_name()

    @property
    def model(self):
        """Underlying SdCppContext (low-level generate_image etc.)."""
        return self._ctx

    def set_model_options(self, **ctx_options):
        """Replace the model configuration while idle (None values are skipped)."""
        opts = {k: v for k, v in ctx_options.items() if v is not None}
        if opts:
            self._ctx.set_model_options(opts)

    def close(self):
        self._ctx.free()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ===========================================
# Fooocus glue: aux files, prompt assembly, plain txt2img path
# ===========================================

# --- Fooocus sampler/scheduler → EXACT engine strings (docs/guides/sampling.md;
# case-sensitive, e.g. 'dpm++2m_sde' with ++; unmapped Fooocus names → model default) ---
SAMPLER_MAP = {
    'euler': 'euler',
    'euler_ancestral': 'euler_a',
    'euler_ancestral_eta': 'euler_a',
    'heun': 'heun',
    'dpm_2': 'dpm2',
    'dpmpp_2s_ancestral': 'dpm++2s_a',
    'dpmpp_2s_ancestral_eta': 'dpm++2s_a',
    'dpmpp_2m': 'dpm++2m',
    'dpmpp_2m_sde': 'dpm++2m_sde',
    'dpmpp_2m_sde_gpu': 'dpm++2m_sde',
    'ipndm': 'ipndm',
    'ipndm_v': 'ipndm_v',
    'lcm': 'lcm',
    'tcd': 'tcd',
    'ddim': 'ddim_trailing',
    'res_multistep': 'res_multistep',
    'res_2s': 'res_2s',
    'er_sde': 'er_sde',
    'lms': 'lms',
}
SCHEDULER_MAP = {
    'normal': 'discrete',
    'discrete': 'discrete',
    'karras': 'karras',
    'exponential': 'exponential',
    'sgm_uniform': 'sgm_uniform',
    'simple': 'simple',
    'align_your_steps': 'ays',
    'lcm': 'lcm',
    'beta57': 'beta',
}

# Preview: proj — instant, works for all families (latent resolution, upscaled
# by the browser). tae/vae need extra files/decoding cost (phase 2).
_PREVIEW_MODE = 'proj'
_PREVIEW_INTERVAL = 1


# ---------------------------------------------------------------------------
# СПРАВОЧНИК МОДЕЛЕЙ ДВИЖКА (docs/models/ + examples/server/recipes/defaults.md,
# сводка от 2026-10-20; движок применяет эти дефолты САМ при None-параметрах).
# Формат: модель → (CFG, шаги, размер, заметки).
# «Guidance-distilled» модели имеют встроенный guidance → CFG внешнего CFG=1.
# ---------------------------------------------------------------------------
MODEL_REFERENCE = {
    # --- FLUX-семейство (BFL; CFG 1 + distilled guidance отдельно) ---
    'FLUX.1 dev/schnell':      (1.0,  '20/4',   '1024×1024', 'distilled_guidance 3.5; schnell — 4 шага, guidance не нужен'),
    'FLUX.1 Canny/Depth/Fill': (1.0,  '20',     '1024×1024', 'структурные варианты dev (ControlNet-стиль)'),
    'FLUX.1 Kontext':          (1.0,  '20',     'по референсу', 'edit-модель: размер следует входному изображению'),
    'FLUX.2 dev':              (1.0,  '20',     '1024×1024', 'llm-энкодер (mistral-small); VAE flux2'),
    'FLUX.2 klein 4B/9B':      (1.0,  '4',      '1024×1024', 'дистиллированные, 4 шага'),
    'FLUX.2 klein base':       (4.0,  '20',     '1024×1024', 'базовые (не дистиллированные)'),
    'FLUX.3 klein':            (1.0,  '16',     '1024×1024', 'дистиллированная'),
    'FLUX.3 klein base':       (4.0,  '20',     '1024×1024', 'базовая'),
    'Chroma':                  (3.0,  '20',     '1024×1024', 'FLUX-совместимая; distilled_guidance 2.0–4.0'),
    'Chroma1-Radiance':        (3.5,  '20',     '1024×1024', 'вариант Chroma'),
    # --- Qwen (Alibaba) ---
    'Qwen-Image':              (4.0,  '20',     '1024×1024', 'true_cfg_scale=4; llm=Qwen2.5-VL'),
    'Qwen-Image 2.1':          (1.0,  '20',     '1024×1024', 'TAEQI2.1 вместо VAE'),
    'Qwen-Image 2.1 Turbo':    (1.0,  '8',      '1024×1024', 'фиксированная 8-шаговая сигма-сетка'),
    # --- Ideogram ---
    'Ideogram 4':              (7.0,  '20',     '1024×1024', 'нужен uncond-трансформер; per-step guidance'),
    'Ideogram 4.6':            (1.0,  '12',     '1024×1024', 'TURBO_12: euler+logit_normal; llm=Qwen3-VL-8B; VAE flux2_ae; ≤4096×4096'),
    # --- Z / Tongyi ---
    'Z-Image':                 (4.0,  '20',     '720×1280',  'вертикальный дефолт'),
    'Z-Image Turbo':           (1.0,  '9',      '1024×1024', ''),
    'Z-Image L2P':             (None, None,     None,        'нет официальных дефолтов'),
    # --- H3-семейство (Hyper-3) ---
    'MiniMax-H3-Image':        (1.0,  '6',      '2048×2048', 'минимальный холст 2048²; PDD-сигмы; свой image-VAE'),
    'P-H3-Image':              (1.0,  '8',      '1024×1024', 'фиксированная P-H3 сигма-сетка'),
    # --- прочие DiT ---
    'Krea2 Raw':               (3.5,  '20',     '1024×1024', ''),
    'Krea2 Turbo':             (1.0,  '8',      '1024×1024', ''),
    'MOSS-Image (base/sft)':   (3.0,  '20',     '1024×1024', ''),
    'Anima':                   (4.0,  '20 (30-50)', '1024×1024', 'официально 30–50 шагов / CFG 4–5'),
    'HiDream-O1 dev':          (1.0,  '20',     '1024×1024', ''),
    'LongCat Image':           (4.0,  '20',     '1344×768',  'широкий дефолт; edit — 4.5'),
    'Ovis-Image':              (5.0,  '20',     '1024×1024', 'llm-энкодер'),
    'ERNIE-Image':             (4.0,  '20',     '1024×1024', 'Turbo: 1.0/8'),
    'Boogu Image':             (4.0,  '20',     '1024×1024', 'edit: 5.0'),
    'Mage-Flow':               (5.0,  '20',     '1024×1024', 'Turbo: 1.0/4; edit-варианты'),
    'SeFi-Image':              (4.0,  '20',     'по референсу', 'Turbo: 4 шага/CFG 1; фиксированный schedule 0.001'),
    'SenseNova U1.5':          (4.0,  '20',     '1024×1024', 'flow, minit2i_flow prediction'),
    'MiniT2I':                 (2.5,  '20',     '512×512',   'B/16; L/16 → CFG 6'),
    'LLaDA-Image':             (5.0,  '20',     '1024×1024', 'диффузия языка; llada_image scheduler; Turbo: 1.0/4'),
    'Ming-Image Design':       (1.0,  '12',     '1024×1024', ''),
    'Nucleus-Image':           (None, None,     None,        'см. docs/models движка'),
    'Fibo 2.0':                (None, None,     None,        'dev/edit-turbo — см. docs/models'),
    'Lens':                    (5.0,  '20',     '1024×1024', 'base_resolution 1440; Turbo: 1.0/4'),
    'PiD':                     (1.0,  '4',      '2048×2048', ' standalone-декодер 2K; guidance в генераторе'),
    'Iris-3B':                 (3.0,  '20',     '1024×1024', ''),
    'PixArt-alpha/sigma':      (4.5,  '20',     '512/1024',  'alpha-512 / alpha-1024 / sigma'),
    # --- Distilled SD (турбо-варианты SD1.5/SDXL) ---
    'SD-Turbo':                (1.0,  '1',      '512×512',   '1 шаг!'),
    'SDXL-Turbo':              (1.0,  '1',      '512×512',   '1 шаг!'),
    'SDXS':                    (1.0,  '1',      '512×512',   ''),
    'SD1.5 / SD2 checkpoint':  (7.5,  '20',     '512/768',   'нативный движок Fooocus'),
    'SDXL checkpoint':         (5.0,  '20',     '1024×1024', 'нативный движок Fooocus'),
    'SD3 medium':              (7.0,  '20',     '1024×1024', ''),
    'SD3.5 large / medium':    (3.5 / 4.5, '20', '1024×1024', 'beta-scheduler'),
}


# ---------------------------------------------------------------------------
# Aux files: движку передаётся всё найденное — он сам решает, что нужно.
# Текстовые энкодеры (llm, t5xxl, clip_l, clip_g) — models/clip/,
# VAE — models/vae/ (или явный выбор в дропдауне VAE). Чего не хватает —
# движок сообщит; при первом обращении компонент скачается автоматически.
# ---------------------------------------------------------------------------

# (ctx_key, [name patterns]) — слепой скан, когда архитектура неизвестна
_AUX_PATTERNS = [
    ('t5xxl_path', ('t5xxl',)),
    ('clip_l_path', ('clip_l',)),
    ('clip_g_path', ('clip_g',)),
    ('llm_path', ('qwen2.5', 'qwen_vl', 'qwen')),
]

# ---------------------------------------------------------------------------
# Архитектура → aux-компоненты (llm/vae/энкодеры). Архитектуру определяет
# сам движок (family-probe). Источники паттернов: docs/models/*.md движка.
# Паттерны проверяются по ИМЕНИ файла в models/clip/ (llm,
# t5xxl, clip_l, clip_g) и models/vae/ (vae). Отсутствующий компонент →
# движок сообщит при генерации; явный выбор VAE в дропдауне ВСЕГДА сильнее.
# Расширять по мере надобности — это каркас для per-family подстановки.
# ---------------------------------------------------------------------------
ARCH_COMPONENTS = {
    # Ideogram 4 / 4.6: llm = Qwen3-VL-8B (НЕ Qwen2.5!); VAE = flux2_ae или
    # diffusion_pytorch_model.safetensors из репо 4.6 (docs/models/ideogram4.md)
    'ideogram4': {
        'llm': ('qwen3-vl', 'qwen3', 'qwen'),
        'vae': ('flux2_ae', 'diffusion_pytorch_model', 'ideogram'),
    },
    # FLUX.1 dev/schnell: t5xxl + clip_l; VAE = ae.safetensors
    # (docs/models/flux.md: comfyanonymous/flux_text_encoders, BFL ae)
    'flux1': {
        't5xxl': ('t5xxl',),
        'clip_l': ('clip_l',),
        'vae': ('ae.safetensors', 'ae.sft', 'flux1'),
    },
    # FLUX.2: llm-энкодер (mistral-small), VAE flux2_ae (docs/models/flux2.md)
    'flux2': {
        'llm': ('mistral',),
        'vae': ('flux2_ae', 'diffusion_pytorch_model'),
    },
    # SD3 / SD3.5: t5xxl + clip_l + clip_g (docs/models/sd3.md); VAE встроен
    'sd3': {
        't5xxl': ('t5xxl',),
        'clip_l': ('clip_l',),
        'clip_g': ('clip_g',),
    },
    # Qwen Image / 2.1: llm = Qwen2.5-VL-7B; VAE = qwen_image_vae (docs/models/qwen_image.md)
    'qwen-image': {
        'llm': ('qwen2.5', 'qwen'),
        'vae': ('qwen_image_vae', 'qwen-image-vae'),
    },
    'qwen-image-2.1': {
        'llm': ('qwen2.5', 'qwen'),
        'vae': ('qwen_image_vae', 'qwen-image-vae'),
    },
    # Z-Image (+L2P): llm = Qwen3-4B-Instruct-2507 (docs/models/z_image.md —
    # НЕ Qwen2.5!); VAE = FLUX ae (ae.sft/ae.safetensors)
    'z-image': {
        'llm': ('qwen3-4b', 'qwen3', 'qwen'),
        'vae': ('ae.safetensors', 'ae.sft', 'flux1'),
    },
    'z-image-l2p': {
        'llm': ('qwen3-4b', 'qwen3', 'qwen'),
        'vae': ('ae.safetensors', 'ae.sft', 'flux1'),
    },
    # Chroma / Chroma1-Radiance: FLUX-совместимые — t5xxl + clip_l
    'chroma': {
        't5xxl': ('t5xxl',),
        'clip_l': ('clip_l',),
        'vae': ('ae.safetensors', 'ae.sft', 'flux1'),
    },
    'chroma-radiance': {
        't5xxl': ('t5xxl',),
        'clip_l': ('clip_l',),
        'vae': ('ae.safetensors', 'ae.sft', 'flux1'),
    },
    # FLUX.3 Klein: TODO — уточнить энкодеры по docs/models/flux3.md
    # (пока семейство FLUX-энкодеров t5xxl+clip_l)
    'flux3': {
        't5xxl': ('t5xxl',),
        'clip_l': ('clip_l',),
        'vae': ('ae.safetensors', 'ae.sft', 'flux1'),
    },
}

# ---------------------------------------------------------------------------
# Карта: строка семейства ОТ ДВИЖКА (sd_get_model_version_name — тот же
# family-probe, что печатает "Detected model family: Flux") → архитектура.
# Порядок по специфичности ('flux 2' до 'flux'). Неизвестное семейство →
# None → aux-компоненты подбираются слепым сканом.
# ---------------------------------------------------------------------------
_ENGINE_FAMILY_MAP = (
    ('chroma1-radiance', 'chroma-radiance'),
    ('chroma radiance', 'chroma-radiance'),
    ('chroma-radiance', 'chroma-radiance'),
    ('ideogram', 'ideogram4'),
    ('flux 2', 'flux2'), ('flux.2', 'flux2'), ('flux2', 'flux2'),
    ('flux 3', 'flux3'), ('flux.3', 'flux3'), ('flux3', 'flux3'),
    ('flux', 'flux1'),
    ('qwen image 2.1', 'qwen-image-2.1'), ('qwen-image-2.1', 'qwen-image-2.1'),
    ('qwen image', 'qwen-image'), ('qwen-image', 'qwen-image'),
    ('z image', 'z-image'), ('z-image', 'z-image'),
    ('stable diffusion 3.5', 'sd3'), ('stable diffusion 3', 'sd3'),
    ('sd 3.5', 'sd3'), ('sd 3', 'sd3'), ('sd3', 'sd3'),
    ('minimax', 'minimax-h3-image'),
    ('p h3', 'p-h3-image'), ('p-h3', 'p-h3-image'),
    ('krea', 'krea2'), ('moss', 'moss-image'), ('anima', 'anima'),
    ('hidream', 'hidream-o1'), ('fibo', 'fibo2'), ('lens', 'lens'),
    ('pid', 'pid'), ('longcat', 'longcat-image'), ('minit2i', 'minit2i'),
    ('sensenova', 'sensenova-u15'), ('ovis', 'ovis-image'),
    ('ernie', 'ernie-image'), ('boogu', 'boogu-image'),
    ('mage flow', 'mage-flow'), ('mage-flow', 'mage-flow'),
    ('sefi', 'sefi-image'), ('llada', 'llada-image'), ('ming', 'ming-image'),
    ('pixart', 'pixart'), ('iris', 'iris-3b'), ('nucleus', 'nucleus-image'),
    ('chroma', 'chroma'),
)


def _map_engine_family(family_str):
    """Строка семейства движка → архитектура (или None → слепой скан)."""
    if not family_str:
        return None
    low = family_str.lower()
    for pattern, arch in _ENGINE_FAMILY_MAP:
        if pattern in low:
            return arch
    return None


# ---------------------------------------------------------------------------
# Канонические источники aux-компонентов (docs/models движка). При первом
# обращении файл скачивается через load_file_from_url (тот же механизм, что
# в нативной генерации для controlnet/inpaint: кэш-проверка → download);
# при повторном — просто загрузка с диска.
# ---------------------------------------------------------------------------
SDCPP_COMPONENT_DOWNLOADS = {
    # llm-энкодеры → models/clip/
    'llm:qwen2.5-vl-7b': {
        'url': 'https://huggingface.co/mradermacher/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf',
        'dir': 'clip',
        'name': 'Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf',
    },
    'llm:qwen3-4b': {
        'url': 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
        'dir': 'clip',
        'name': 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
    },
    'llm:qwen3-vl-8b': {
        'url': 'https://huggingface.co/wareef/Qwen3-VL-8B-Instruct-Q4_K_M-GGUF/resolve/main/qwen3-vl-8b-instruct-q4_k_m.gguf',
        'dir': 'clip',
        'name': 'qwen3-vl-8b-instruct-q4_k_m.gguf',
    },
    # t5xxl / clip → models/clip/
    't5xxl:fp16': {
        'url': 'https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors',
        'dir': 'clip',
        'name': 't5xxl_fp16.safetensors',
    },
    'clip_l:flux': {
        'url': 'https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors',
        'dir': 'clip',
        'name': 'clip_l.safetensors',
    },
    'clip_g:sd3': {
        'url': 'https://huggingface.co/Comfy-Org/stable-diffusion-3.5-fp8/resolve/main/text_encoders/clip_g.safetensors',
        'dir': 'clip',
        'name': 'clip_g.safetensors',
    },
    # VAE → models/vae/
    'vae:flux1-ae': {
        'url': 'https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/ae.safetensors',
        'dir': 'vae',
        'name': 'ae.safetensors',
    },
    'vae:flux2-ae': {
        'url': 'https://huggingface.co/black-forest-labs/FLUX.2-dev/resolve/main/vae/flux2_ae.safetensors',
        'dir': 'vae',
        'name': 'flux2_ae.safetensors',
    },
    'vae:qwen-image': {
        'url': 'https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors',
        'dir': 'vae',
        'name': 'qwen_image_vae.safetensors',
    },
    'vae:ideogram': {
        'url': 'https://huggingface.co/gatilin/ideogram-4.6-dev-vae/resolve/main/diffusion_pytorch_model.safetensors',
        'dir': 'vae',
        'name': 'diffusion_pytorch_model.safetensors',
    },
}

# (архитектура, ключ компонента из ARCH_COMPONENTS) → ключ SDCPP_COMPONENT_DOWNLOADS
_ARCH_DOWNLOAD_MAP = {
    'ideogram4': {'llm': 'llm:qwen3-vl-8b', 'vae': 'vae:ideogram'},
    'qwen-image': {'llm': 'llm:qwen2.5-vl-7b', 'vae': 'vae:qwen-image'},
    'qwen-image-2.1': {'llm': 'llm:qwen2.5-vl-7b', 'vae': 'vae:qwen-image'},
    'z-image': {'llm': 'llm:qwen3-4b', 'vae': 'vae:flux1-ae'},
    'z-image-l2p': {'llm': 'llm:qwen3-4b', 'vae': 'vae:flux1-ae'},
    'flux1': {'t5xxl': 't5xxl:fp16', 'clip_l': 'clip_l:flux', 'vae': 'vae:flux1-ae'},
    'flux2': {'vae': 'vae:flux2-ae'},
    'sd3': {'t5xxl': 't5xxl:fp16', 'clip_l': 'clip_l:flux', 'clip_g': 'clip_g:sd3'},
}


def _pick_file(folder_paths, patterns):
    """Первый файл (по алфавиту) с паттерном в имени, или None."""
    try:
        for folder in folder_paths if isinstance(folder_paths, list) else [folder_paths]:
            for name in sorted(os.listdir(folder)):
                low = name.lower()
                if any(p in low for p in patterns) and not name.startswith('.'):
                    return name
    except OSError:
        pass
    return None


def _pick_file_prioritized(folder_paths, patterns):
    """Первый файл под первый подходящий паттерн — ПОРЯДОК паттернов важен.

    В отличие от _pick_file (OR-скан по алфавиту): сначала ищем по первому
    (самому специфичному) паттерну во всей папке, потом по следующему. Так
    ('qwen3-vl', 'qwen3', 'qwen') не схватит qwen2.5, который просто стоит
    раньше по алфавиту."""
    for pattern in patterns:
        picked = _pick_file(folder_paths, (pattern,))
        if picked:
            return picked
    return None


def _validate_model_file(path):
    """Fail fast на файлах-заглушках: LFS-pointer, HTML, пустые/усечённые.

    Типичная ошибка скачивания: wget по странице вместо прямой ссылки — в файле
    оказывается 'version https://git-lfs...' или '<!DOCTYPE html>'. Валидный GGUF
    начинается с магии b'GGUF', валидный safetensors — с '{' (JSON-заголовок)."""
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise ValueError(f'SDCPP: model file not found: {path} ({e})')
    with open(path, 'rb') as f:
        head = f.read(64)
    if size < 1024 * 1024:
        raise ValueError(
            f'SDCPP: model file looks invalid: {path} ({size} bytes, '
            f'starts with {head[:32]!r}). Похоже на LFS-pointer/HTML/усечённую '
            f'закачку — скачайте модель по ПРЯМОЙ ссылке (.../resolve/main/...) '
            f'и сверьте размер с карточкой модели.')
    if str(path).endswith('.gguf') and head[:4] != b'GGUF':
        raise ValueError(f'SDCPP: {path} is not a valid GGUF file (magic={head[:4]!r}, '
                         f'size={size}). Похоже на LFS-pointer/HTML.')
    if not str(path).endswith('.gguf') and head[:1] != b'{':
        raise ValueError(f'SDCPP: {path} is not a valid safetensors file '
                         f'(должен начинаться с JSON-заголовка, got {head[:8]!r})')
    return size


def _download_component(component_key, progress_cb=None):
    """Скачать aux-компонент при первом обращении (механизм Fooocus
    load_file_from_url: кэш-проверка → скачивание; повторно — просто путь).

    component_key — ключ SDCPP_COMPONENT_DOWNLOADS; возвращает полный путь
    или None (нет источника/сеть недоступна — вызывающий код продолжит без
    компонента, движок сообщит при генерации)."""
    spec = SDCPP_COMPONENT_DOWNLOADS.get(component_key)
    if not spec:
        return None
    # Текстовые энкодеры (t5xxl/clip_l/clip_g/llm) → models/clip/,
    # vision-компоненты (llm_vision, mmproj) → models/clip_vision/,
    # VAE → models/vae/ (папки создаются в config.py при старте).
    model_dir = {'clip': config.path_clip,
                 'clip_vision': config.path_clip_vision,
                 'vae': config.path_vae}[spec['dir']]
    try:
        path = load_file_from_url(url=spec['url'], model_dir=model_dir,
                                  file_name=spec['name'])
        print(f'[SDCPP] Component ready: {os.path.basename(path)}')
        return path
    except Exception as e:
        print(f'[SDCPP] Component download failed ({component_key}): {e}')
        return None


def _base_model_opts(async_task, base_path):
    """Опции контекста ТОЛЬКО для файла базовой модели (создание контекста
    ленивое — веса не грузятся). Архитектуру определит сам движок
    (family-probe → sd_get_model_version_name), компоненты докладываются
    после через sd_ctx_set_model_options."""
    if str(base_path).endswith('.gguf') or not model_family.has_embedded_text_encoders(base_path):
        # diffusion-only файл (GGUF по конвенции / comfy-экспорты)
        return {'diffusion_model_path': base_path}
    # одиночный файл с встроенными t5xxl/clip (BFL-формат)
    return {'model_path': base_path}


def _resolve_component_files(async_task, arch):
    """llm/t5xxl/clip/vae по архитектуре ОТ ДВИЖКА. Семейные паттерны
    (ARCH_COMPONENTS — точные, напр. Ideogram → Qwen3-VL) в models/clip/;
    отсутствующий компонент → автозагрузка (_ARCH_DOWNLOAD_MAP, механизм
    load_file_from_url как controlnet/inpaint в нативной генерации);
    неизвестная архитектура → слепой скан (_AUX_PATTERNS). Явный выбор VAE
    в дропдауне всегда сильнее хинта. Возвращает opts для set_model_options."""
    opts = {}
    components = ARCH_COMPONENTS.get(arch) if arch else None

    # --- llm/энкодеры: семейные паттерны (по приоритету) → автозагрузка → слепой скан ---
    if components:
        for key, patterns in components.items():
            if key == 'vae':
                continue
            picked = _pick_file_prioritized(config.path_clip, patterns)
            if picked:
                opts[f'{key}_path'] = get_file_from_folder_list(picked, config.path_clip)
            else:
                dl_key = _ARCH_DOWNLOAD_MAP.get(arch, {}).get(key)
                if dl_key:
                    print(f'[SDCPP] {arch}: {key} not found locally — '
                          f'auto-downloading ({dl_key}).')
                    path = _download_component(dl_key)
                    if path:
                        opts[f'{key}_path'] = path
        missing = [k for k in components
                   if k != 'vae' and f'{k}_path' not in opts]
        if missing:
            async_task.model_fallback_notices.append(
                f'SDCPP [{arch}]: no {"/".join(missing)} found in models/clip/ '
                f'— falling back to the generic scan.')
        # недостающие (или все, если семья не задала) — слепым сканом
        for key, patterns in _AUX_PATTERNS:
            if key in opts:
                continue
            picked = _pick_file(config.path_clip, patterns)
            if picked:
                opts[key] = get_file_from_folder_list(picked, config.path_clip)
    else:
        for key, patterns in _AUX_PATTERNS:
            picked = _pick_file(config.path_clip, patterns)
            if picked:
                opts[key] = get_file_from_folder_list(picked, config.path_clip)

    # --- VAE: дропдаун (явный выбор) → семейный хинт (+автозагрузка) → не задаём ---
    if async_task.vae_name and async_task.vae_name != 'Default (model)':
        opts['vae_path'] = get_file_from_folder_list(async_task.vae_name, config.path_vae)
    elif components and components.get('vae'):
        picked = _pick_file_prioritized(config.path_vae, components['vae'])
        if picked:
            opts['vae_path'] = get_file_from_folder_list(picked, config.path_vae)
            async_task.model_fallback_notices.append(
                f'SDCPP [{arch}]: VAE auto-selected by architecture: {picked}.')
        else:
            dl_key = _ARCH_DOWNLOAD_MAP.get(arch, {}).get('vae')
            if dl_key:
                print(f'[SDCPP] {arch}: vae not found locally — '
                      f'auto-downloading ({dl_key}).')
                path = _download_component(dl_key)
                if path:
                    opts['vae_path'] = path
                    async_task.model_fallback_notices.append(
                        f'SDCPP [{arch}]: VAE auto-downloaded: {os.path.basename(path)}.')
    return opts


# ---------------------------------------------------------------------------
# Engine cache (module-level; worker is single-threaded for generation)
# ---------------------------------------------------------------------------

_sd = None
_sd_key = None
_sd_tag = None


def _get_sd(async_task, base_path, progressbar, force_ctx_opts=None):
    """Cached StableDiffusion instance for the current engine tag + base model.

    Архитектура определяется САМИМ движком: контекст создаётся только с файлом
    базовой модели → family-probe (sd_get_model_version_name) → по строке
    семейства подбираются llm/vae/энкодеры (скан models/clip/ → автозагрузка)
    → sd_ctx_set_model_options докладывает их в простаивающий контекст.

    force_ctx_opts — тест-режим: базовые опции напрямую, минуя скан файлов."""
    global _sd, _sd_key, _sd_tag

    def _dl_progress(msg):
        progressbar(async_task, 0, f'SDCPP: {msg}')

    dll, tag = ensure_engine(progress_cb=_dl_progress)
    load_library_cache.get(dll)  # warm-up: load the engine library once

    if force_ctx_opts is not None:
        ctx_opts = dict(force_ctx_opts)
    else:
        ctx_opts = _base_model_opts(async_task, base_path)

    # VAE-выбор из дропдауна влияет на компоненты → учитываем в ключе кэша
    key = repr(sorted(ctx_opts.items())) + f'|vae:{async_task.vae_name}'
    if _sd is not None and (_sd_key != key or _sd_tag != tag):
        _sd.close()
        _sd = None
    if _sd is None:
        ver, commit = get_version(), get_commit()
        async_task.model_fallback_notices.append(f'SDCPP engine ready: {ver} ({commit}).')
        print(f'[SDCPP] Engine ready: {ver} ({commit})')
        # Log what we pass to sd_ctx_create (component names, not full paths).
        print('[SDCPP] ctx options: ' + ', '.join(
            f'{k}={os.path.basename(str(v))}' for k, v in sorted(ctx_opts.items())))
        # Explicit wrapper params first; unknown/new engine keys → extra_options.
        params = inspect.signature(StableDiffusion.__init__).parameters
        known = {k: v for k, v in ctx_opts.items() if k in params}
        extra = {k: v for k, v in ctx_opts.items() if k not in params}
        _sd = StableDiffusion(dll, extra_options=extra, **known)
        _sd_key = key
        _sd_tag = tag

    # --- архитектура: от САМОГО движка (family-probe, как 'Detected model family') ---
    family = _sd.engine_family()
    arch = _map_engine_family(family)
    async_task.sdcpp_architecture = arch or 'unknown'
    print(f'[SDCPP] Architecture (engine): {family} -> {arch or "unknown"}')

    # --- компоненты по архитектуре → в простаивающий контекст (idempotent) ---
    component_opts = _resolve_component_files(async_task, arch)
    if component_opts:
        print('[SDCPP] component options: ' + ', '.join(
            f'{k}={os.path.basename(str(v))}' for k, v in sorted(component_opts.items())))
        _sd.set_model_options(**component_opts)
    return _sd

    found = ', '.join(k for k in opts if k not in ('model_path', 'diffusion_model_path')) \
        or 'none'
    async_task.model_fallback_notices.append(
        f'SDCPP components (arch={arch or "unknown"}): {found}. If the engine reports '
        f'a missing file, place the components into models/clip/ and models/vae/.')
    return opts


# ---------------------------------------------------------------------------
# Engine cache (module-level; worker is single-threaded for generation)
# ---------------------------------------------------------------------------

_sd = None
_sd_key = None
_sd_tag = None


def _get_sd(async_task, base_path, progressbar, force_ctx_opts=None):
    """Cached StableDiffusion instance for the current engine tag + model files.

    force_ctx_opts — тест-режим: передать контекст напрямую, минуя скан файлов."""
    global _sd, _sd_key, _sd_tag

    def _dl_progress(msg):
        progressbar(async_task, 0, f'SDCPP: {msg}')

    dll, tag = ensure_engine(progress_cb=_dl_progress)
    load_library_cache.get(dll)  # warm-up: load the engine library once

    if force_ctx_opts is not None:
        ctx_opts = dict(force_ctx_opts)
    else:
        ctx_opts = _resolve_model_files(async_task, base_path)

    key = repr(sorted(ctx_opts.items()))
    if _sd is not None and (_sd_key != key or _sd_tag != tag):
        _sd.close()
        _sd = None
    if _sd is None:
        ver, commit = get_version(), get_commit()
        async_task.model_fallback_notices.append(f'SDCPP engine ready: {ver} ({commit}).')
        print(f'[SDCPP] Engine ready: {ver} ({commit})')
        # Log what we pass to sd_ctx_create (component names, not full paths).
        print('[SDCPP] ctx options: ' + ', '.join(
            f'{k}={os.path.basename(str(v))}' for k, v in sorted(ctx_opts.items())))
        # Explicit wrapper params first; unknown/new engine keys → extra_options.
        params = inspect.signature(StableDiffusion.__init__).parameters
        known = {k: v for k, v in ctx_opts.items() if k in params}
        extra = {k: v for k, v in ctx_opts.items() if k not in params}
        _sd = StableDiffusion(dll, extra_options=extra, **known)
        _sd_key = key
        _sd_tag = tag
    return _sd


# ---------------------------------------------------------------------------
# Prompt assembly (engine-independent string pipeline, mirrors process_prompt)
# ---------------------------------------------------------------------------

def _translate_prompts(async_task, prompt, negative_prompt):
    try:
        if async_task.translate_enabled:
            if async_task.translate_offline:
                from modules import translator
                prompt, negative_prompt = translator.translate_prompt_pair(prompt, negative_prompt)
            elif translate is not None:
                prompt, negative_prompt = translate(prompt, prompt_neg=negative_prompt,
                                                    srcTrans=async_task.srcTrans,
                                                    toTrans=async_task.toTrans)
            async_task.negative_prompt = negative_prompt
    except Exception as e:
        print(f'[SDCPP] translation skipped: {e}')
    return prompt, negative_prompt


def _prepare_tasks(async_task, prompt, negative_prompt, use_style):
    """Mirrors process_prompt: split lines, wildcards, arrays, styles → one
    joined prompt string per image (the engine takes a single prompt)."""
    prompts = remove_empty_str([str(p) for p in prompt.splitlines()], default='')
    negative_prompts = remove_empty_str([str(p) for p in negative_prompt.splitlines()], default='')
    prompt = prompts[0] if prompts else ''
    negative_prompt = negative_prompts[0] if negative_prompts else ''
    extra_positive_prompts = prompts[1:] if len(prompts) > 1 else []
    extra_negative_prompts = negative_prompts[1:] if len(negative_prompts) > 1 else []

    tasks = []
    for i in range(async_task.image_number):
        if async_task.disable_seed_increment:
            task_seed = async_task.seed % (MAX_SEED + 1)
        else:
            task_seed = (async_task.seed + i) % (MAX_SEED + 1)

        task_rng = random.Random(task_seed)
        task_prompt = apply_arrays(apply_wildcards(prompt, task_rng, i,
                                                   async_task.read_wildcards_in_order), i)
        task_negative = apply_wildcards(negative_prompt, task_rng, i,
                                        async_task.read_wildcards_in_order)

        positive_workloads = [task_prompt]
        negative_workloads = [task_negative]
        task_styles = async_task.style_selections.copy()
        if use_style:
            placeholder_replaced = False
            for j, s in enumerate(task_styles):
                if s == random_style_name:
                    s = get_random_style(task_rng)
                    task_styles[j] = s
                p, n, has_placeholder = apply_style(s, positive=task_prompt)
                if has_placeholder:
                    placeholder_replaced = True
                positive_workloads += p
                negative_workloads += n
            if not placeholder_replaced:
                positive_workloads = [task_prompt] + positive_workloads
        positive_workloads = remove_empty_str(positive_workloads, default=task_prompt)
        negative_workloads = remove_empty_str(negative_workloads, default=task_negative)

        tasks.append(dict(
            task_seed=task_seed,
            task_prompt=task_prompt,
            task_negative_prompt=task_negative,
            positive=positive_workloads,
            negative=negative_workloads,
            expansion='',
            c=None,
            uc=None,
            positive_top_k=len(positive_workloads),
            negative_top_k=len(negative_workloads),
            log_positive_prompt='\n'.join([task_prompt]),
            log_negative_prompt='\n'.join([task_negative]),
            styles=task_styles,
            sdcpp_prompt=', '.join(positive_workloads),
            sdcpp_negative=', '.join(negative_workloads),
        ))
    return tasks


def _map_sampler(async_task, notices):
    name = async_task.sampler_name
    if name in (None, 'default'):
        return None
    mapped = SAMPLER_MAP.get(name)
    if mapped is None:
        notices.append(f'SDCPP: sampler "{name}" is not supported — using the model default.')
    return mapped


def _map_scheduler(async_task, notices):
    name = async_task.scheduler_name
    if name in (None, 'default'):
        return None
    mapped = SCHEDULER_MAP.get(name)
    if mapped is None:
        notices.append(f'SDCPP: scheduler "{name}" is not supported — using the model default.')
    return mapped


# ---------------------------------------------------------------------------
# TEST MODE (off after the first successful generation; kept for debugging)
# ---------------------------------------------------------------------------

def _find_exact(folder_paths, filename):
    """Точное имя файла в списке папок (тест-режим), или None."""
    for folder in folder_paths if isinstance(folder_paths, list) else [folder_paths]:
        p = os.path.join(folder, filename)
        if os.path.isfile(p):
            return p
    return None


def _process_with_sdcpp_test(async_task, steps, switch, width, height, current_progress,
                             progressbar, save_and_log, yield_result):
    """ТЕСТ движка (TEST_MODE=True): захардкоженные параметры — зеркало рабочей
    CLI-команды. UI игнорируется. Выключено — TEST_MODE = False."""
    notices = getattr(async_task, 'model_fallback_notices', [])
    notices.append('SDCPP TEST MODE: hardcoded parameters are in effect (sdcpp_pipeline.py).')

    base_path = _find_exact(config.paths_checkpoints, _TEST_MODEL)
    if base_path is None:
        raise RuntimeError(f'SDCPP TEST: model not found: models/checkpoints/{_TEST_MODEL}')
    print(f'[SDCPP TEST] Model: {base_path}')
    _validate_model_file(base_path)

    llm_path = _find_exact(config.path_clip, _TEST_LLM)
    vae_path = _find_exact(config.path_vae, _TEST_VAE)
    if llm_path is None:
        raise RuntimeError(f'SDCPP TEST: llm not found: models/clip/{_TEST_LLM}')
    if vae_path is None:
        raise RuntimeError(f'SDCPP TEST: vae not found: models/vae/{_TEST_VAE}')

    progressbar(async_task, current_progress, 'Checking stable-diffusion.cpp engine ...')
    sd = _get_sd(async_task, base_path, progressbar, force_ctx_opts={
        'diffusion_model_path': base_path,
        'llm_path': llm_path,
        'vae_path': vae_path,
    })

    task = dict(
        task_seed=_TEST_SEED,
        task_prompt=_TEST_PROMPT,
        task_negative_prompt=_TEST_NEGATIVE,
        positive=[_TEST_PROMPT],
        negative=[_TEST_NEGATIVE],
        expansion='',
        c=None,
        uc=None,
        positive_top_k=1,
        negative_top_k=1,
        log_positive_prompt=_TEST_PROMPT,
        log_negative_prompt=_TEST_NEGATIVE,
        styles=[],
        sdcpp_prompt=_TEST_PROMPT,
        sdcpp_negative=_TEST_NEGATIVE,
    )

    all_steps = max(_TEST_STEPS * _TEST_IMAGE_NUMBER, 1)
    step_share = (100.0 - current_progress) / float(all_steps)

    def _progress(stage, completed, total, sample_pass, img):
        if stage == 'sampling':
            done_share = (float(min(completed, total)) / float(total or 1)) * _TEST_STEPS
            pct = current_progress + step_share * done_share
            async_task.yields.append(['preview', (int(pct), f'Sampling step {completed}/{total} ...', img)])
        elif stage == 'loading':
            mb = completed // (1024 * 1024) if completed else 0
            async_task.yields.append(['preview', (
                int(current_progress), f'SDCPP loading weights: {mb} MB ...', None)])
        else:
            async_task.yields.append(['preview', (int(current_progress), f'SDCPP {stage} ...', None)])

    images = sd.txt2img(
        prompt=_TEST_PROMPT,
        width=_TEST_WIDTH,
        height=_TEST_HEIGHT,
        sample_steps=_TEST_STEPS,
        seed=_TEST_SEED,
        cfg_scale=_TEST_CFG,
        progress_callback=_progress,
        preview_mode=_PREVIEW_MODE,
        preview_interval=_PREVIEW_INTERVAL,
        cancel_check=lambda: async_task.last_stop is not False,
    )

    if not images:
        async_task.last_stop = False
        return

    current_progress = int(current_progress + step_share * _TEST_STEPS)
    if config.default_black_out_nsfw or async_task.black_out_nsfw:
        progressbar(async_task, current_progress, 'Checking for NSFW content ...')
        images = [default_censor([im])[0] for im in images]

    progressbar(async_task, current_progress, 'Saving test image to system ...')
    img_paths = save_and_log(async_task, _TEST_HEIGHT, images, task, False,
                             _TEST_WIDTH, [], True)
    yield_result(async_task, img_paths, current_progress, async_task.black_out_nsfw,
                 False, do_not_show_finished_images=async_task.disable_intermediate_results)
    return


# ---------------------------------------------------------------------------
# Main entry (async_worker calls this for every use_sdcpp task)
# ---------------------------------------------------------------------------

def process_with_sdcpp(async_task, steps, switch, width, height, current_progress,
                       progressbar, save_and_log, yield_result):
    """Plain txt2img path for non-SD/SDXL models. Mirrors the native event
    protocol: task.yields ('preview'/'results') + task.results; `switch`
    (refiner step) is unused — the refiner is not supported by this engine."""
    if TEST_MODE:
        return _process_with_sdcpp_test(async_task, steps, switch, width, height,
                                        current_progress, progressbar, save_and_log,
                                        yield_result)
    notices = getattr(async_task, 'model_fallback_notices', [])
    base_path = get_file_from_folder_list(async_task.base_model_name, config.paths_checkpoints)
    model_size = _validate_model_file(base_path)
    arch = getattr(async_task, 'sdcpp_architecture', None)
    print(f'[SDCPP] Model: {base_path} ({model_size // (1024 * 1024)} MB) '
          f'[architecture: {arch or "unknown"}]')

    # --- unsupported features: explicit notices, plain generation only ---
    unsupported = [
        (async_task.refiner_model_name != 'None', 'SDCPP: refiner is not supported — disabled.'),
        (async_task.input_image_checkbox,
         'SDCPP: image input (Vary/Upscale/Inpaint/ImagePrompt) is not supported — txt2img only.'),
        (async_task.enhance_checkbox or async_task.adetailer_checkbox,
         'SDCPP: Enhance/ADetailer is not supported for this model type.'),
        (async_task.enable_instant, 'SDCPP: InstantID is not supported for this model type.'),
        (async_task.enable_pm, 'SDCPP: PhotoMaker is not supported for this model type.'),
        (getattr(async_task, 'omost_canvas', None) is not None,
         'SDCPP: omost canvas conditioning is not supported for this model type.'),
        (getattr(async_task, 'performance_loras', None),
         'SDCPP: performance LoRA (LCM/Lightning/Hyper-SD) is SDXL-only — skipped.'),
        (async_task.face_en_enabled, 'SDCPP: FaceEnhancer is not supported for this model type.'),
        (any(async_task.cn_tasks.get(f) for f in ('cn', 'cp', 'ip')),
         'SDCPP: ControlNet is not supported for this model type yet.'),
    ]
    for condition, text in unsupported:
        if condition:
            notices.append(text)

    # --- translate prompts (engine-independent) ---
    prompt, negative_prompt = _translate_prompts(
        async_task, async_task.prompt, async_task.negative_prompt)

    # --- engine + model ---
    progressbar(async_task, current_progress, 'Checking stable-diffusion.cpp engine ...')
    sd = _get_sd(async_task, base_path, progressbar)

    # --- per-image tasks (styles, wildcards, seeds) ---
    tasks = _prepare_tasks(async_task, prompt, negative_prompt,
                           len(async_task.style_selections) > 0)
    total_count = len(tasks)
    all_steps = max(steps * total_count, 1)
    show_intermediate_results = total_count > 1
    step_share = (100.0 - current_progress) / float(all_steps)

    # --- LoRA: [(full_path, multiplier)]. Теги <lora:...> вырезаем из промпта.
    loras_for_log = []
    lora_list = []
    for item in async_task.loras:
        enabled, name, weight = item[0], item[1], item[2]
        if enabled and name and name != 'None':
            lora_list.append((get_file_from_folder_list(name, config.paths_loras), float(weight)))
            loras_for_log.append((name, weight))
    if lora_list and str(base_path).endswith('.gguf'):
        notices.append('SDCPP: LoRA with GGUF models is not supported by the engine — LoRAs skipped.')
        lora_list = []
    if lora_list:
        for t in tasks:
            t['sdcpp_prompt'] = re.sub(r'<lora:[^>]*>\s*', '', t['sdcpp_prompt']).strip()

    sampler = _map_sampler(async_task, notices)
    scheduler = _map_scheduler(async_task, notices)
    fast_guidance = getattr(async_task, 'fast_guidance', None)

    for image_id, task in enumerate(tasks):
        if async_task.last_stop == 'stop':
            break
        base_progress = current_progress
        progressbar(async_task, base_progress,
                    f'Preparing task {image_id + 1}/{total_count} ...')

        def _progress(stage, completed, total, sample_pass, img,
                      _image_id=image_id, _base=base_progress):
            if stage == 'sampling':
                done_share = (float(min(completed, total)) / float(total or 1)) * steps
                pct = _base + step_share * done_share
                text = (f'Sampling step {completed}/{total}, '
                        f'image {_image_id + 1}/{total_count} ...')
                async_task.yields.append(['preview', (int(pct), text, img)])
            elif stage == 'loading':
                mb = completed // (1024 * 1024) if completed else 0
                async_task.yields.append(['preview', (
                    int(_base), f'SDCPP loading weights: {mb} MB ...', None)])
            else:
                async_task.yields.append(['preview', (int(_base), f'SDCPP {stage} ...', None)])

        # ===================================================================
        # Все параметры движка в одном вызове (см. MODEL_REFERENCE выше —
        # дефолты всех поддерживаемых моделей; движок применяет их сам при
        # None). Источники: из Fooocus UI (async_task) — что настроил
        # пользователь; без UI-аналога — дефолт движка (None = ключ НЕ
        # отправляется → модель берёт свой пресет из recipes).
        # ===================================================================
        images = sd.txt2img(
            # --- промпты: text conditioning модели ---
            prompt=task['sdcpp_prompt'],                 # позитивный промпт (все модели; для llm-энкодерных (Qwen/Ideogram/FLUX.2/Ovis) — естественный язык)
            negative_prompt=task['sdcpp_negative'],      # негатив: работает у SD1.5/SDXL/SD3.5/Qwen/Anima/MOSS/PixArt; у FLUX/Ideogram 4.6 (CFG 1) игнорируется

            # --- размер/шаги/seed/batch (типичные дефолты — MODEL_REFERENCE) ---
            width=int(width),                            # ширина, px: SD1.5 512, SDXL/FLUX/DiT 1024, LongCat 1344, MiniMax-H3/PiD 2048; кратность 8 (SD) / 16 (FLUX/SD3/Qwen/Ideogram)
            height=int(height),                          # высота, px: Z-Image дефолт 720×1280 (вертикаль); Ideogram ≤ 4096×4096
            sample_steps=int(steps),                     # шаги: Turbo/Lightning 1-4, FLUX.2 klein/Qwen-Turbo 4-8, Ideogram 4.6 12, стандарт 20, Anima 30-50 (в движке капится до 20)
            seed=int(task['task_seed']),                 # seed (seed+i на изображение партии; <0 → случайный)
            batch_count=1,                               # 1 изображение на вызов — Fooocus сам итерирует партию

            # --- сэмплер/шедулер (из UI; None → модельный дефолт) ---
            sample_method=sampler,                       # 'euler' (дефолт DiT: FLUX/SD3/Qwen/Ideogram/Z-Image), 'euler_a' (SD1.5), 'dpm++2m' (SDXL), 'lcm' (LCM), 'ddim_trailing' (Lightning), 'dpm++2m_sde', 'heun', 'er_sde', ...
            scheduler=scheduler,                         # 'karras' (SD/SDXL), 'beta' (SD3.5), 'logit_normal' (Ideogram 4.6), 'simple' (FLUX.1-schnell), 'flux' (FLUX.1-dev), 'flux2' (FLUX.2), 'llada_image' (LLaDA), 'llada'... полный список SCHEDULER_MAP выше

            # --- guidance ---
            cfg_scale=float(async_task.cfg_scale),       # текстовый CFG: SD1.5 7.5, SDXL 5, SD3.5 3.5-4.5, Qwen-Image 4, Anima/MOSS/SeFi 4, Ovis/LLaDA/Lens/Mage-Flow 5, PixArt/Krea2 4.5/3.5, FLUX/Ideogram 4.6/Turbo-модели = 1.0
            guidance=float(fast_guidance) if fast_guidance else None,  # distilled_guidance: FLUX.1-dev 3.5, Chroma 2.0-4.0; None → авто (у остальных моделей не используется)
            image_cfg=None,                              # image CFG (instruct-pix2pix); в Fooocus UI нет — авто

            # --- sampling-экстры (без UI-аналога → дефолт движка) ---
            eta=None,                                    # шум ancestral-сэмплеров 0-1 (euler_a, dpm++2s_a); авто по сэмплеру
            flow_shift=None,                             # сдвиг flow-моделей: SD3 3.0, Qwen-Image 3.0, Wan 5.0, FLUX 1.0; авто
            sigmas=None,                                 # кастомная сигма-сетка (Qwen-2.1-Turbo/SeFi/P-H3 имеют фиксированные пресеты движка; строго убывающая, конец 0.0)
            sample_args=None,                            # доп. аргументы сэмплера строкой ('strength_as_noise_level=true,force_first_sigma=true' и т.п.)

            # --- conditioning ---
            clip_skip=int(async_task.clip_skip) if async_task.clip_skip and async_task.clip_skip > 1 else None,  # слои CLIP: SD1.5/SDXL 1-2; бессмыслен для FLUX/SD3 (T5) и Qwen/Ideogram (LLM)
            loras=lora_list or None,                     # [(путь, вес)]; GGUF-базы не поддерживают LoRA
            qwen_image_layers=None,                      # слои Qwen-Image-Layered (640×640, RGBA-VAE); в UI нет

            # --- img2img/inpaint/control/edit (фаза 2; сейчас запрещены notice'ами) ---
            init_image=None,                             # входное изображение (numpy HWC) — img2img; размер следует входу у Kontext/edit-моделей
            mask_image=None,                             # маска инпейнта (нужен init_image)
            ref_images=None,                             # референсы (FLUX.1-Kontext, FLUX.2/3, Qwen-Edit, Ideogram 4.6 edit, LongCat/Krea2/Mage-Flow edit)
            control_image=None,                          # ControlNet-условие (numpy HWC); control_net_path в контексте
            control_type=None,                           # 'openpose'/'depth'/'canny'/'scribble'/'normal'/'segment'/'tile'/'repaint'
            control_strength=None,                       # сила ControlNet 0-1
            strength=None,                               # сила denoise img2img 0-1 (дефолт 0.75); MiniT2I/SenseNova считаю от шум-уровня (sample_args)

            # --- circular/tileable ---
            circular_x=False,                            # бесшовность по X (тороидальный RoPE) — тайлы/паттерны
            circular_y=False,                            # бесшовность по Y

            # --- vae tiling: Decode VAE тайлами (большое разрешение / мало VRAM) ---
            vae_tiling=width * height >= 1536 * 1536,    # авто на больших разрешениях (MiniMax-H3 2048², PiD 2048², hires)
            vae_tiling_tile_size_w=None,                 # размер тайла px (0 = авто по модели)
            vae_tiling_tile_size_h=None,                 # размер тайла px
            vae_tiling_target_overlap=None,              # перекрытие тайлов, доля (0-1, дефолт 0.5)
            vae_tiling_rel_size_w=None,                  # относительный размер тайла (доля <1 / число тайлов ≥1)
            vae_tiling_rel_size_h=None,
            vae_tiling_temporal=None,                    # временные тайлы (видео-VAE Wan/Hunyuan)
            vae_tiling_extra_tiling_args=None,           # доп. аргументы тайлинга строкой

            # --- inference cache: ускорение на многих шагах (без UI-аналога → выкл) ---
            cache_mode=None,                             # 'disabled' | 'easycache' (универсально, ~1.2-2×) | 'ucache' (только UNet: SD1.5/SDXL) | 'dbcache'/'cache_dit' (только DiT: FLUX/SD3/Qwen/Z-Image) | 'taylorseer' | 'spectrum'
            cache_reuse_threshold=None,                  # порог реюза блока 0-1 (easycache дефолт 0.2)
            cache_start_percent=None,                    # начало окна кэша (0.15)
            cache_end_percent=None,                      # конец окна кэша (0.95)
            cache_error_decay_rate=None,                 # затухание ошибки (1.0)
            cache_use_relative_threshold=None,           # относительный порог
            cache_reset_error_on_compute=None,           # сброс ошибки при вычислении
            cache_fn_compute_blocks=None,                # считать каждый N-й Fn-блок (8)
            cache_bn_compute_blocks=None,                # считать каждый N-й Bn-блок (0)
            cache_residual_diff_threshold=None,          # порог residual для dbcache (0.08)
            cache_max_warmup_steps=None,                 # всегда вычислять первые N шагов (8)
            cache_max_cached_steps=None,                 # лимит кэшированных шагов (-1 ∞)
            cache_max_continuous_cached_steps=None,      # лимит подряд кэшированных (-1 ∞)
            cache_taylorseer_n_derivatives=None,         # TaylorSeer: число производных (1)
            cache_taylorseer_skip_interval=None,         # TaylorSeer: интервал пропуска (1)
            cache_scm_mask=None,                         # cache_dit: маска шагов '1,1,0,0,...'
            cache_scm_policy_dynamic=None,               # SCM-политика dynamic/static

            # --- hires fix: двойной проход (upscale + refine); в UI нет → выкл ---
            hires=False,                                 # вкл/выкл второй проход
            hires_upscaler=None,                         # 'latent'|'latent_nearest'|'latent_bicubic'|'lanczos'|'nearest'|'model'|... (дефолт latent ×2)
            hires_model_path=None,                       # апскейлер-модель (для 'model')
            hires_scale=2.0,                             # множитель (если target 0)
            hires_target_width=0,                        # целевая ширина (0 = hires_scale)
            hires_target_height=0,                       # целевая высота (0 = hires_scale)
            hires_steps=0,                               # шаги refine (0 = как базовые)
            hires_denoising_strength=0.7,                # denoise refine 0.0001-1
            hires_upscale_tile_size=128,                 # тайл model-апскейлера
            hires_sigmas=None,                           # своя сигма-сетка refine

            # --- служебное (не параметры движка) ---
            progress_callback=_progress,                 # прогресс+превью → yields Fooocus
            preview_mode=_PREVIEW_MODE,                  # 'proj' — мгновенный превью всех семейств
            preview_interval=_PREVIEW_INTERVAL,          # превью каждый шаг
            cancel_check=lambda: async_task.last_stop is not False,  # Stop → кооперативная отмена
        )

        if not images:
            was_stop = async_task.last_stop == 'stop'
            async_task.last_stop = False  # consume the skip/stop request (native semantics)
            if was_stop:
                break
            continue  # skip request: move to the next image

        current_progress = int(base_progress + step_share * steps)

        if config.default_black_out_nsfw or async_task.black_out_nsfw:
            progressbar(async_task, current_progress, 'Checking for NSFW content ...')
            images = [default_censor([im])[0] for im in images]

        progressbar(async_task, current_progress,
                    f'Saving image {image_id + 1}/{total_count} to system ...')
        img_paths = save_and_log(async_task, height, images, task, False, width,
                                 loras_for_log, True)
        yield_result(async_task, img_paths, current_progress, async_task.black_out_nsfw,
                     False, do_not_show_finished_images=not show_intermediate_results
                     or async_task.disable_intermediate_results)

    return
