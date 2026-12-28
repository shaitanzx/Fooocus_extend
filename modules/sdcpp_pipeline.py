"""Fooocus glue + StableDiffusion wrapper for stable-diffusion.cpp.

Stylistic copy of william-murray1204/stable-diffusion-cpp-python (class
`StableDiffusion`, simple keyword-argument generation calls), adapted to the
migrated opaque C API of leejet/stable-diffusion.cpp. The ctypes layer lives
in modules/sdcpp_bridge.py — it is policy-free and forwards exactly the dict
it receives; engine install/update in modules/sdcpp_manager.py.

TEST_PHASE contract (28.12): the wrapper ACCEPTS all parameters (binding-style
keyword arguments — this file receives a lot from async_task), but forwards
ONLY the minimal set to the engine (MINIMAL_CTX_KEYS / MINIMAL_IMG_KEYS).
Everything else is accepted and ignored with a one-line log note. To enable
more engine features later, extend the two minimal-key tuples — call sites
do not change.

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
# ТЕСТОВАЯ КОНФИГУРАЦИЯ (28.12): все параметры захардкожены — зеркало рабочей
# CLI-команды пользователя (ideogram + vae + llm, cfg 1.0, steps 8, 768x1024).
# TEST_MODE = False → вернуть обычный путь (параметры из async_task/UI).
# Ожидаемые файлы: models/checkpoints/<_TEST_MODEL>, models/embeddings/<_TEST_LLM>,
# models/vae/<_TEST_VAE>. Отсутствие файла → понятная RuntimeError.
# ===========================================================================
TEST_MODE = True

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
# TEST_PHASE minimal set (28.12): only these keys reach the engine.
# The wrapper accepts everything; extend these tuples to enable more
# engine features — call sites do not change.
# ===========================================

# Context (model loading): the model file + its text encoders + VAE.
MINIMAL_CTX_KEYS = frozenset((
    'model_path',
    'diffusion_model_path',
    'high_noise_diffusion_model_path',
    'uncond_diffusion_model_path',
    'clip_l_path',
    'clip_g_path',
    't5xxl_path',
    'llm_path',
    'vae_path',
))

# Image generation: prompt, size, steps, seed, batch, text CFG.
MINIMAL_IMG_KEYS = frozenset((
    'prompt',
    'negative_prompt',
    'width',
    'height',
    'sample.steps',
    'seed',
    'batch_count',
    'sample.guidance.txt_cfg',
))


def _filter_minimal(options, allowed, label):
    """Keep only the minimal-set keys; log the ignored ones."""
    kept = {}
    ignored = []
    for key, value in options.items():
        if key in allowed:
            kept[key] = value
        else:
            ignored.append(key)
    if ignored:
        print(f'[SDCPP] minimal mode: ignoring {label}: {", ".join(sorted(ignored))}')
    return kept


# ===========================================
# High-level wrapper (stable-diffusion-cpp-python style)
# ===========================================

class StableDiffusion:
    """High-level wrapper for a stable-diffusion.cpp model (opaque C API).

    Accepts ALL parameters (binding-style keyword arguments), but forwards ONLY
    the minimal set to the engine (MINIMAL_CTX_KEYS / MINIMAL_IMG_KEYS — the
    TEST_PHASE contract). Ignored options are logged once per call. To enable
    more engine features, extend those two tuples — call sites do not change.
    `extra_options` is an explicit escape hatch that passes through unfiltered.

    Example (mirrors the stable-diffusion-cpp-python README):

        >>> sd = StableDiffusion(dll_path, diffusion_model_path="model.gguf",
        ...                      llm_path="qwen3-vl.gguf", vae_path="vae.safetensors")
        >>> images = sd.txt2img(prompt="a lovely cat", width=768, height=1024)

    Unset (None) options keep the engine default.

    Complete engine key reference (key — setter type — operation):

    Context keys (__init__ / set_model_options / extra_options):
        model_path, diffusion_model_path, high_noise_diffusion_model_path,
        uncond_diffusion_model_path — string — context;
        vae_path, taesd_path, clip_l_path, clip_g_path, clip_vision_path,
        t5xxl_path, llm_path, llm_vision_path, control_net_path,
        embeddings_connectors_path, audio_encoder_path, audio_vae_path,
        tokenizer, tensor_type_rules, model_args, backend, params_backend,
        rpc_servers — string — context;
        wtype, prediction, vae_format, lora_apply_mode, rng_type,
        sampler_rng_type, flash_attn_mode, attn_type, linear_type,
        segmented_compute, split_mode — string — context;
        n_threads, conditioning_cache_size — int — context;
        flash_attn, diffusion_flash_attn, sage_attn, batched_cfg, auto_fit,
        enable_mmap, eager_load, run_once, disable_prefetch,
        force_sdxl_vae_conv_scale, dry_run — bool — context;
        attn_scale, linear_scale, max_ram, max_vram — float/string — context.

    Image keys (txt2img / extra_options):
        prompt, negative_prompt — string; width, height, seed (int64),
        batch_count, clip_skip, qwen_image_layers — int;
        strength — float [0..1];
        sample.steps — int; sample.method / sample.scheduler — string
        (SAMPLE_METHODS / SCHEDULERS in sdcpp_bridge);
        sample.guidance.txt_cfg, sample.guidance.img_cfg,
        sample.guidance.distilled_guidance, sample.eta, sample.flow_shift —
        float; sample.sigmas — floats (strictly decreasing, ends with 0.0);
        sample.args — string;
        loras — list of (path, multiplier);
        init_image, mask_image, control_image — tensor (HWC uint8 numpy);
        ref_images — tensors; control_type, control_strength;
        circular_x, circular_y — bool;
        vae_tiling.enabled, vae_tiling.tile_size_w, vae_tiling.tile_size_h,
        vae_tiling.target_overlap, vae_tiling.rel_size_w, vae_tiling.rel_size_h,
        vae_tiling.temporal_tiling, vae_tiling.extra_tiling_args;
        cache.mode + cache.reuse_threshold, cache.start_percent,
        cache.end_percent, cache.error_decay_rate,
        cache.use_relative_threshold, cache.reset_error_on_compute,
        cache.fn_compute_blocks, cache.bn_compute_blocks,
        cache.residual_diff_threshold, cache.max_warmup_steps,
        cache.max_cached_steps, cache.max_continuous_cached_steps,
        cache.taylorseer_n_derivatives, cache.taylorseer_skip_interval,
        cache.scm_mask, cache.scm_policy_dynamic, cache.spectrum_*;
        hires.enabled, hires.upscaler, hires.model_path, hires.scale,
        hires.target_width, hires.target_height, hires.steps,
        hires.denoising_strength, hires.upscale_tile_size, hires.sigmas.

    Preview modes: none / proj / tae / vae.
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
            model_path: Path to the full model (all components in one file).
            diffusion_model_path: Standalone diffusion model (GGUF/Comfy exports).
            high_noise_diffusion_model_path: High-noise expert (Wan 2.2 MoE).
            uncond_diffusion_model_path: Unconditional transformer (Ideogram 4).
            vae_path: Standalone VAE.
            taesd_path: Tiny AutoEncoder for fast preview/decoding (low quality).
            clip_l_path: CLIP-L text encoder (FLUX.1, SD3.5).
            clip_g_path: CLIP-G text encoder (SD3.5).
            clip_vision_path: CLIP-Vision encoder.
            t5xxl_path: T5-XXL text encoder (FLUX.1, SD3.5).
            llm_path: LLM text encoder (Qwen3-VL-8B for Ideogram 4.6,
                Qwen2.5-VL for Qwen-Image).
            llm_vision_path: LLM vision tower.
            control_net_path: ControlNet model.
            embeddings_connectors_path: Embeddings connectors.
            audio_encoder_path / audio_vae_path: Audio components (video models).
            tokenizer: Tokenizer override.
            wtype: Weight type (sd_type_name + 'auto').
            prediction: Prediction mode (PREDICTIONS in sdcpp_bridge).
            vae_format: VAE format ('auto', 'flux', 'sd3', 'flux2', 'wan').
            lora_apply_mode: 'auto', 'merge' or 'forward'.
            rng_type / sampler_rng_type: 'std_default', 'cuda', 'cpu', 'auto'.
            tensor_type_rules: Weight type per tensor pattern
                (example: "^vae\\.=f16,model\\.=q8_0").
            model_args: Extra model args string.
            n_threads: Threads (None = engine default = physical cores).
            flash_attn / diffusion_flash_attn / flash_attn_mode / sage_attn:
                Attention options (can reduce memory usage significantly).
            attn_type / attn_scale: Attention override.
            linear_type / linear_scale: Linear quantization override.
            segmented_compute / split_mode: Segmented (graph-cut) execution.
            batched_cfg: Batch CFG.
            conditioning_cache_size: Conditioning cache.
            auto_fit: Auto-fit model to memory budgets.
            enable_mmap: Memory-map model weights.
            eager_load: Read weights up to memory budgets at load.
            run_once: Release each component after its last use per run.
            disable_prefetch: Disable weight prefetch.
            force_sdxl_vae_conv_scale: Apply SDXL conv scale to an explicit VAE.
            backend / params_backend: ggml backend selection.
            max_ram / max_vram: Memory budgets (e.g. "8GiB", 0 disables).
            extra_options: Raw {key: value} dict for anything else (passes
                through unfiltered — explicit escape hatch).

        Returns:
            A StableDiffusion instance (context creation is lazy; model errors
            surface on the first generation call).
        """
        options = {}
        for key, value in locals().items():
            if key in ('self', 'dll_path', 'extra_options', 'options') or value is None:
                continue
            options[key] = value
        if extra_options:
            options.update(extra_options)

        # TEST_PHASE: only the minimal model-file set reaches the engine;
        # extra_options is the explicit escape hatch (passes through unfiltered).
        self.ctx_options = _filter_minimal(options, MINIMAL_CTX_KEYS, 'context options')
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
        batch_count=1,
        image_cfg=None,
        guidance=None,
        flow_shift=None,
        eta=None,
        sigmas=None,
        clip_skip=None,
        strength=None,
        loras=None,
        init_image=None,
        mask_image=None,
        ref_images=None,
        control_image=None,
        control_type=None,
        control_strength=None,
        vae_tiling=False,
        vae_tiling_target_overlap=None,
        vae_tiling_tile_size_w=None,
        vae_tiling_tile_size_h=None,
        qwen_image_layers=None,
        circular_x=False,
        circular_y=False,
        # --- engine-side and always active ---
        seed=-1,
        cfg_scale=None,
        progress_callback=None,
        preview_mode='proj',
        preview_interval=1,
        preview_denoised=True,
        cancel_check=None,
        extra_options=None,
    ):
        """Generate images from a text prompt (plain generation).

        Args:
            prompt: The prompt to render.
            negative_prompt: The negative prompt (empty → not sent to the engine).
            width / height: Image size, in pixel space.
            sample_steps: Number of sample steps.
            sample_method: Sampling method (SAMPLE_METHODS; minimal mode: ignored).
            scheduler: Sigma scheduler (SCHEDULERS; minimal mode: ignored).
            seed: RNG seed (< 0 → random).
            batch_count: Number of images per call.
            cfg_scale: Text CFG (sample.guidance.txt_cfg) — active.
            image_cfg / guidance / flow_shift / eta / sigmas / clip_skip /
                strength / loras / init_image / mask_image / ref_images /
                control_image / control_type / control_strength / vae_tiling /
                vae_tiling_* / qwen_image_layers / circular_x / circular_y:
                accepted but IGNORED in minimal mode (one log line per call).
            progress_callback: Called as progress_callback(stage, completed, total,
                sample_pass, image_or_None); 'sampling' carries a preview frame
                (numpy HWC) when previews are enabled.
            preview_mode: 'proj' (instant, all families), 'tae' or 'vae'.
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
        if cfg_scale is not None:
            img_opts['sample.guidance.txt_cfg'] = float(cfg_scale)
        for key, value in (
                ('sample.method', sample_method),
                ('sample.scheduler', scheduler),
                ('sample.guidance.img_cfg', image_cfg),
                ('sample.guidance.distilled_guidance', guidance),
                ('sample.flow_shift', flow_shift),
                ('sample.eta', eta),
                ('clip_skip', clip_skip),
                ('strength', strength)):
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
            if control_strength is not None:
                img_opts['control_strength'] = float(control_strength)
        if control_type:
            img_opts['control_type'] = control_type
        if vae_tiling:
            img_opts['vae_tiling.enabled'] = True
            if vae_tiling_target_overlap is not None:
                img_opts['vae_tiling.target_overlap'] = float(vae_tiling_target_overlap)
            if vae_tiling_tile_size_w is not None:
                img_opts['vae_tiling.tile_size_w'] = int(vae_tiling_tile_size_w)
            if vae_tiling_tile_size_h is not None:
                img_opts['vae_tiling.tile_size_h'] = int(vae_tiling_tile_size_h)
        if qwen_image_layers is not None:
            img_opts['qwen_image_layers'] = int(qwen_image_layers)
        if circular_x:
            img_opts['circular_x'] = True
        if circular_y:
            img_opts['circular_y'] = True
        if extra_options:
            img_opts.update(extra_options)

        # TEST_PHASE: only the minimal generation set reaches the engine;
        # extra_options is the explicit escape hatch (passes through unfiltered).
        img_opts = _filter_minimal(img_opts, MINIMAL_IMG_KEYS, 'generation options')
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
# Aux files: движку передаётся всё найденное — он сам решает, что нужно.
# Сканирование models/embeddings/ по паттернам имени (t5xxl*, clip_l*,
# clip_g*, qwen2.5*) и дропдаун VAE. Чего не хватает — движок сообщит.
# ---------------------------------------------------------------------------

# (ctx_key, [name patterns])
_AUX_PATTERNS = [
    ('t5xxl_path', ('t5xxl',)),
    ('clip_l_path', ('clip_l',)),
    ('clip_g_path', ('clip_g',)),
    ('llm_path', ('qwen2.5', 'qwen_vl', 'qwen')),
]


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


def _resolve_model_files(async_task, base_path):
    """Context options for the chosen checkpoint (+ aux encoders/VAE)."""
    opts = {}
    if str(base_path).endswith('.gguf') or not model_family.has_embedded_text_encoders(base_path):
        # diffusion-only файл (GGUF по конвенции / comfy-экспорты)
        opts['diffusion_model_path'] = base_path
    else:
        # одиночный файл с встроенными t5xxl/clip (BFL-формат)
        opts['model_path'] = base_path

    for key, patterns in _AUX_PATTERNS:
        picked = _pick_file(config.path_embeddings, patterns)
        if picked:
            opts[key] = get_file_from_folder_list(picked, config.path_embeddings)

    if async_task.vae_name and async_task.vae_name != 'Default (model)':
        opts['vae_path'] = get_file_from_folder_list(async_task.vae_name, config.path_vae)

    found = ', '.join(k for k in opts if k not in ('model_path', 'diffusion_model_path')) \
        or 'none'
    async_task.model_fallback_notices.append(
        f'SDCPP components: {found}. If the engine reports a missing file, place '
        f't5xxl*/clip_l*/clip_g*/qwen2.5* into models/embeddings/ '
        f'(VAE — models/vae/ или дропдаун VAE).')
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
    # Класс StableDiffusion фильтрует до минимального набора (MINIMAL_CTX_KEYS).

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
# TEST MODE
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
    CLI-команды пользователя. UI-настройки (модель, VAE, промпт, cfg, steps,
    размеры, seed, стили, wildcards, перевод) игнорируются. Выключить —
    TEST_MODE = False в начале sdcpp_pipeline.py."""
    notices = getattr(async_task, 'model_fallback_notices', [])
    notices.append('SDCPP TEST MODE: hardcoded parameters are in effect (sdcpp_pipeline.py).')

    base_path = _find_exact(config.paths_checkpoints, _TEST_MODEL)
    if base_path is None:
        raise RuntimeError(f'SDCPP TEST: model not found: models/checkpoints/{_TEST_MODEL} '
                           f'(проверьте curl-закачку на Colab)')
    print(f'[SDCPP TEST] Model: {base_path}')
    _validate_model_file(base_path)

    llm_path = _find_exact(config.path_embeddings, _TEST_LLM)
    vae_path = _find_exact(config.path_vae, _TEST_VAE)
    if llm_path is None:
        raise RuntimeError(f'SDCPP TEST: llm not found: models/embeddings/{_TEST_LLM}')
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

    # --- зеркальный вызов: sd-cli --diffusion-model ... --vae ... --llm ...
    #     -p "..." --cfg-scale 1.0 --steps 8 -H 1024 -W 768 ---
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
    print(f'[SDCPP] Model: {base_path} ({model_size // (1024 * 1024)} MB)')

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

        # --- все параметры из async_task уходят в обёртку; обёртка сама
        # передаёт движку только минимальный набор (MINIMAL_IMG_KEYS) ---
        images = sd.txt2img(
            prompt=task['sdcpp_prompt'],
            negative_prompt=task['sdcpp_negative'],
            width=int(width),
            height=int(height),
            sample_steps=int(steps),
            sample_method=sampler,
            scheduler=scheduler,
            seed=int(task['task_seed']),
            batch_count=1,
            cfg_scale=float(async_task.cfg_scale),
            guidance=float(fast_guidance) if fast_guidance else None,
            clip_skip=int(async_task.clip_skip) if async_task.clip_skip and async_task.clip_skip > 1 else None,
            loras=lora_list or None,
            vae_tiling=width * height >= 1536 * 1536,
            progress_callback=_progress,
            preview_mode=_PREVIEW_MODE,
            preview_interval=_PREVIEW_INTERVAL,
            cancel_check=lambda: async_task.last_stop is not False,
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
