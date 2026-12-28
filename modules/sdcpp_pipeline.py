"""Generation path for non-native architectures (Flux, SD3, Qwen, ...) via
stable-diffusion.cpp (engine binaries in `sdcpp/`, own ctypes bridge).

Фаза 1 (28.12): txt2img (prompt/negative/steps/cfg/sampler/scheduler/seed/batch/
размер/LoRA-теги) с полным прогрессом, preview и Stop. Vary/Upscale, Fooocus-
inpaint, ControlNet, Enhance/ADetailer, InstantID/PhotoMaker, refiner — не
поддерживаются движком в этом виде; пользователь получает явные notice'ы через
async_task.model_fallback_notices (webui показывает как gr.Info). Пиксельная
пост-обработка (NSFW-цензура, FaceEnhancer, сохранение с метаданными)
зеркалит нативный поток через переданные замыкания async_worker.

Aux-файлы (решение пользователя 28.12): t5xxl/clip_l/clip_g/llm — в
models/embeddings/, VAE — в models/vae/. Поиск по паттернам имени файла.
"""

import os
import re
import random

import numpy as np

from modules import config, model_family
from modules.constants import MAX_SEED
from modules.sdcpp_manager import ensure_engine
from modules.sdcpp_bridge import SdCppEngine, SdCppContext

from modules.util import (apply_wildcards, get_file_from_folder_list,
                          remove_empty_str)
from modules.sdxl_styles import apply_style, apply_arrays, get_random_style, random_style_name
from extras.censor import default_censor

try:
    from extentions.module_translate import translate
except Exception:
    translate = None

# --- Engine/context cache (module-level; worker is single-threaded for generation) ---
_engine = None
_engine_tag = None
_context = None
_context_key = None
_generation_cb = {'cb': None}   # per-generation progress handler (see trampoline)

# --- Пресеты по архитектуре — ПОЗЖЕ (решение пользователя 28.12): будут
# переключаться в интерфейсе, параметры придут через async_task. Сейчас движку
# передаются значения из async_task; незаданные ключи движок берёт из своих
# дефолтов (для Flux/SD3/Qwen они архитектурно-корректны). Референс будущих
# пресетов: FLUX cfg 1.0 + distilled guidance 3.5; SD3.5 cfg 4.5; QWEN cfg 2.5
# + flow_shift 3 (см. docs/models/*.md движка).

# --- Fooocus sampler/scheduler → engine names (docs/guides/sampling.md) ---
SAMPLER_MAP = {
    'euler': 'euler',
    'euler_ancestral': 'euler_a',
    'euler_ancestral_eta': 'euler_a',
    'heun': 'heun',
    'dpm_2': 'dpm2',
    'dpmpp_2s_ancestral': 'dpm++2s_a',
    'dpmpp_2s_ancestral_eta': 'dpm++2s_a',
    'dpmpp_2m': 'dpm++2m',
    'dpmpp_2m_sde': 'dpm++2m_sde',        # master-only; set silently rejections handled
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
_UNSUPPORTED_SAMPLERS = {
    'dpm_2_ancestral', 'dpmpp_sde', 'dpmpp_sde_gpu', 'dpmpp_3m_sde', 'dpmpp_3m_sde_gpu',
    'dpm_fast', 'dpm_adaptive', 'ddpm', 'restart', 'heunpp2', 'uni_pc', 'uni_pc_bh2',
    'cyberdelia_ralston',
}
_UNSUPPORTED_SCHEDULERS = {'ddim_uniform', 'turbo', 'tcd', 'edm_playground_v2.5'}

# Preview: proj — instant, works for all families (latent resolution, upscaled
# by the browser). tae/vae need extra files/decoding cost (phase 2).
_PREVIEW_METHOD = 'proj'
_PREVIEW_INTERVAL = 1


# ---------------------------------------------------------------------------
# Aux files: движку передаётся всё найденное — он сам решает, что нужно
# (решение пользователя 28.12: «всю работу на себя берёт новый движок»).
# Сканирование по паттернам имени в models/embeddings/ (t5xxl*, clip_l*,
# clip_g*, qwen2.5*) и models/vae/. VAE передаётся только если выбран в
# дропдауне VAE (SD3.5 имеет встроенный VAE — дропдаун оставляют Default).
# Чего не хватает — движок сообщит при генерации; список найденного виден
# в notice.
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


def _resolve_model_files(async_task, base_path):
    opts = {}
    if str(base_path).endswith('.gguf') or not model_family.has_embedded_text_encoders(base_path):
        # diffusion-only файл (GGUF по конвенции / comfy-экспорты) — движку нужен
        # ключ diffusion_model_path + отдельные компоненты.
        opts['diffusion_model_path'] = base_path
    else:
        # одиночный файл с встроенными t5xxl/clip (BFL-формат) — model_path.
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
        extra_pos = [apply_wildcards(p, task_rng, i, async_task.read_wildcards_in_order)
                     for p in extra_positive_prompts]
        extra_neg = [apply_wildcards(p, task_rng, i, async_task.read_wildcards_in_order)
                     for p in extra_negative_prompts]

        positive_workloads = []
        negative_workloads = []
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
        else:
            positive_workloads.append(task_prompt)
        negative_workloads.append(task_negative)
        positive_workloads += extra_pos
        negative_workloads += extra_neg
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
            log_positive_prompt='\n'.join([task_prompt] + extra_pos),
            log_negative_prompt='\n'.join([task_negative] + extra_neg),
            styles=task_styles,
            sdcpp_prompt=', '.join(positive_workloads),
            sdcpp_negative=', '.join(negative_workloads),
        ))
    return tasks


# ---------------------------------------------------------------------------
# Engine/context cache
# ---------------------------------------------------------------------------

def _get_context(async_task, base_path, progressbar):
    global _engine, _engine_tag, _context, _context_key

    def _dl_progress(msg):
        progressbar(async_task, 0, f'SDCPP: {msg}')

    dll, tag = ensure_engine(progress_cb=_dl_progress)

    if _engine is None or _engine_tag != tag:
        if _context is not None:
            _context.free()
            _context = None
        _engine = SdCppEngine(dll)
        ver, commit = _engine.version_info()
        _engine_tag = tag
        async_task.model_fallback_notices.append(f'SDCPP engine ready: {ver} ({commit}).')

    ctx_opts = _resolve_model_files(async_task, base_path)
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False
    ctx_opts.setdefault('rng_type', 'cuda' if has_cuda else 'cpu')
    ctx_opts.setdefault('sampler_rng_type', ctx_opts['rng_type'])
    key = repr(sorted(ctx_opts.items()))
    if _context is None or _context_key != key:
        if _context is not None:
            _context.free()
        _context = _engine.create_context(
            ctx_opts,
            progress_cb=_engine_progress_trampoline,
            preview_mode=_PREVIEW_METHOD,
            preview_interval=_PREVIEW_INTERVAL,
        )
        _context_key = key
    return _context


def _engine_progress_trampoline(stage, completed, total, sample_pass, img):
    cb = _generation_cb.get('cb')
    if cb is not None:
        try:
            cb(stage, completed, total, sample_pass, img)
        except Exception as e:
            print(f'[SDCPP] progress dispatch error: {e}')


# ---------------------------------------------------------------------------
# Sampler/scheduler mapping with graceful fallbacks
# ---------------------------------------------------------------------------

def _map_sampler(async_task, notices):
    name = async_task.sampler_name
    if name in _UNSUPPORTED_SAMPLERS:
        notices.append(f'SDCPP: sampler "{name}" is not supported by the engine '
                       f'— using the model default.')
        return None
    mapped = SAMPLER_MAP.get(name)
    if mapped is None and name not in (None, 'default'):
        notices.append(f'SDCPP: unknown sampler "{name}" — using the model default.')
        return None
    return mapped


def _map_scheduler(async_task, notices):
    name = async_task.scheduler_name
    if name in _UNSUPPORTED_SCHEDULERS:
        notices.append(f'SDCPP: scheduler "{name}" is not supported by the engine '
                       f'— using the model default.')
        return None
    mapped = SCHEDULER_MAP.get(name)
    if mapped is None and name not in (None, 'default'):
        notices.append(f'SDCPP: unknown scheduler "{name}" — using the model default.')
        return None
    return mapped


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def process_with_sdcpp(async_task, steps, switch, width, height, current_progress,
                       progressbar, save_and_log, yield_result):
    """Полный txt2img-путь для не-SD/SDXL моделей. Зеркалит native event-протокол:
    task.yields ('preview'/'results') + task.results; завершение добавит worker loop.

    Параметры — из async_task (решение пользователя 28.12: пресеты по архитектуре
    будут позже через UI). Незаданные ключи движок берёт из своих дефолтов."""
    global _engine, _engine_tag, _context, _context_key

    notices = getattr(async_task, 'model_fallback_notices', [])
    base_path = get_file_from_folder_list(async_task.base_model_name, config.paths_checkpoints)

    # --- Feature notices (phase 1 scope) ---
    if async_task.refiner_model_name != 'None':
        notices.append('SDCPP: refiner is not supported for this engine — disabled.')
    if async_task.input_image_checkbox:
        notices.append('SDCPP: image input (Vary/Upscale/Inpaint/ImagePrompt) '
                       'is not supported for this model type yet — txt2img only.')
    if async_task.enhance_checkbox or async_task.adetailer_checkbox:
        notices.append('SDCPP: Enhance/ADetailer is not supported for this model type yet.')
    if async_task.enable_instant:
        notices.append('SDCPP: InstantID is not supported for this model type.')
    if async_task.enable_pm:
        notices.append('SDCPP: PhotoMaker is not supported for this model type.')
    if getattr(async_task, 'omost_canvas', None) is not None:
        notices.append('SDCPP: omost canvas conditioning is not supported for this model type.')
    if getattr(async_task, 'performance_loras', None):
        notices.append('SDCPP: performance LoRA (LCM/Lightning/Hyper-SD) is SDXL-only — skipped.')
    if async_task.cn_tasks:
        if any(async_task.cn_tasks.get(f) for f in ('cn', 'cp', 'ip')):
            notices.append('SDCPP: ControlNet is not supported for this model type yet.')

    # --- Translate prompts (engine-independent) ---
    prompt, negative_prompt = _translate_prompts(
        async_task, async_task.prompt, async_task.negative_prompt)

    # --- Engine + context ---
    preparation_steps = current_progress
    progressbar(async_task, current_progress, 'Checking stable-diffusion.cpp engine ...')
    ctx = _get_context(async_task, base_path, progressbar)

    # --- Per-image tasks (styles, wildcards, seeds) ---
    use_style = len(async_task.style_selections) > 0
    tasks = _prepare_tasks(async_task, prompt, negative_prompt, use_style)
    total_count = len(tasks)
    all_steps = max(steps * total_count, 1)
    show_intermediate_results = total_count > 1

    # --- LoRA: через ключ 'loras' (sd_lora_t, полный путь). Теги <lora:...>
    # вырезаем из промпта, чтобы движок не применил LoRA дважды.
    # GGUF-модели LoRA не поддерживают (движок сообщит при генерации).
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
    # distilled guidance (Flux-подобные): только из async_task (fast_guidance).
    fast_guidance = getattr(async_task, 'fast_guidance', None)

    base_progress = current_progress
    step_share = (100.0 - preparation_steps) / float(all_steps)

    for image_id, task in enumerate(tasks):
        if async_task.last_stop == 'stop':
            break
        progressbar(async_task, base_progress,
                    f'Preparing task {image_id + 1}/{total_count} ...')

        img_opts = {
            'prompt': task['sdcpp_prompt'],
            'negative_prompt': task['sdcpp_negative'],
            'width': int(width),
            'height': int(height),
            'seed': int(task['task_seed']),
            'sample.steps': int(steps),
            'batch_count': 1,
        }
        if sampler is not None:
            img_opts['sample.method'] = sampler
        if scheduler is not None:
            img_opts['sample.scheduler'] = scheduler
        img_opts['sample.guidance.txt_cfg'] = float(async_task.cfg_scale)
        if fast_guidance:
            img_opts['sample.guidance.distilled_guidance'] = float(fast_guidance)
        if async_task.clip_skip and async_task.clip_skip > 1:
            img_opts['clip_skip'] = int(async_task.clip_skip)
        if lora_list:
            img_opts['loras'] = lora_list
        if width * height >= 1536 * 1536:
            img_opts['vae_tiling.enabled'] = True

        # Per-image progress handler wired into the engine trampoline.
        def _gen_progress(stage, completed, total, sample_pass, img,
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

        _generation_cb['cb'] = _gen_progress
        try:
            images, infos = ctx.generate(img_opts, cancel_check=lambda: async_task.last_stop is not False)
        finally:
            _generation_cb['cb'] = None

        if not images:
            was_stop = async_task.last_stop == 'stop'
            async_task.last_stop = False  # consume the skip/stop request (mirrors native semantics)
            if was_stop:
                break
            continue  # skip request: move to the next image

        imgs = images
        current_progress = int(base_progress + step_share * steps)

        if config.default_black_out_nsfw or async_task.black_out_nsfw:
            progressbar(async_task, current_progress, 'Checking for NSFW content ...')
            imgs = [default_censor([im])[0] for im in imgs]

        if async_task.face_en_enabled:
            try:
                from extentions import FaceEnhancer
                progressbar(async_task, current_progress, 'FaceEnhancer in progress ...')
                temp_imgs = FaceEnhancer.upscale.inference(
                    imgs, async_task.face_model, async_task.upscale_model,
                    async_task.upscale_scale, async_task.face_detection,
                    async_task.face_detection_threshold,
                    async_task.face_detection_only_center,
                    async_task.enable_swap, async_task.image_generetor_face,
                    async_task.source_index, async_task.target_index)
                imgs[-1 if not async_task.face_temp else len(imgs):] = temp_imgs
            except Exception as e:
                print(f'[SDCPP] FaceEnhancer failed: {e}')

        progressbar(async_task, current_progress,
                    f'Saving image {image_id + 1}/{total_count} to system ...')
        img_paths = save_and_log(async_task, height, imgs, task, False, width,
                                 loras_for_log, True)
        yield_result(async_task, img_paths, current_progress, async_task.black_out_nsfw,
                     False, do_not_show_finished_images=not show_intermediate_results
                     or async_task.disable_intermediate_results)

    return
