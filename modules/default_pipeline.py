import modules.core as core
import os
import torch
import modules.patch
import modules.config
import modules.flags
import ldm_patched.modules.model_management



from ldm_patched.modules.utils import mem_log


import ldm_patched.modules.latent_formats
import modules.inpaint_worker
import extras.vae_interpose as vae_interpose
from extras.expansion import FooocusExpansion

from ldm_patched.modules.model_base import SDXL, SDXLRefiner
from modules.sample_hijack import clip_separate
from modules.util import get_file_from_folder_list, get_enabled_loras, apply_lbw_patches

import copy
from typing import Optional
from torch import Tensor
from torch.nn import Conv2d
from torch.nn import functional as F
from torch.nn.modules.utils import _pair

from modules.model_loader import load_file_from_url
import ldm_patched.modules.utils
from extentions.transper.models import TransparentVAEDecoder
import extentions.instantid.instantid as instantid
import gc
import modules.model_family as model_family
import gradio as gr


from modules.companion_files import COMPANIONS, FamilyCompanions
from modules.model_family import Z_IMAGE
from modules.model_family import get_family
import modules.qwen3_text_encoder
from ldm_patched.modules.model_base import ZImage as ZImageDiffusionModel

from dataclasses import dataclass
from typing import Callable

@dataclass
class FamilyAssembly:
    companions: FamilyCompanions
    diffusion_model_type: type
    display_name: str
    text_encoder_name: str
    load_text_encoder: Callable[[], object]

_z_image_text_encoder = None
def _load_z_image_text_encoder():
    global _z_image_text_encoder
    if _z_image_text_encoder is None:
        _z_image_text_encoder = modules.qwen3_text_encoder.load_qwen3_text_encoder(
            tokenizer_path=os.path.join(modules.config.path_text_encoders, 'qwen3'),
            weights_path=os.path.join(
                modules.config.path_text_encoders, 'qwen3',
                modules.qwen3_text_encoder.QWEN3_WEIGHTS_FILENAME),
        )
    return _z_image_text_encoder

_Z_IMAGE_ASSEMBLY = FamilyAssembly(
    companions=COMPANIONS['z_image'], # строка, не Enum
    diffusion_model_type=ZImageDiffusionModel,
    display_name='Z-Image',
    text_encoder_name='Qwen3-4B',
    load_text_encoder=_load_z_image_text_encoder,
)

_FAMILY_ASSEMBLY = {'z_image': _Z_IMAGE_ASSEMBLY}


model_base = core.StableDiffusionModel()
model_refiner = core.StableDiffusionModel()

final_expansion = None
final_unet = None
final_clip = None
final_vae = None
final_refiner_unet = None
final_refiner_vae = None
current_family = None
loaded_ControlNets = {}


@torch.no_grad()
@torch.inference_mode()
def refresh_controlnets(model_paths):
    global loaded_ControlNets
    cache = {}
    for p in model_paths:
        if p is not None:
            if p in loaded_ControlNets:
                cache[p] = loaded_ControlNets[p]
            else:
                cache[p] = core.load_controlnet(p)
    loaded_ControlNets = cache
    return


@torch.no_grad()
@torch.inference_mode()
def assert_model_integrity():
    global current_family
    fam = model_family.detect_family_from_model(model_base.unet_with_lora)
    current_family = fam
    if fam not in (model_family.SDXL, model_family.SD15, model_family.Z_IMAGE):
        raise NotImplementedError(
            f"Unsupported base model family: {fam}. Supported: SDXL and SD1.5.")
    if fam == model_family.SD15 and model_refiner.unet is not None:
        rfam = model_family.detect_family_from_model(model_refiner.unet)
        if rfam != model_family.SD15:
            raise NotImplementedError('With an SD1.5 base the refiner must also be SD1.5.')
    return True
def _release_model(model):
    """Evicts every patcher owned by `model` (base UNet, LoRA-patched UNet
    clone, CLIP, CLIP vision, VAE) from ldm_patched's resident-model cache.

    unload_model_clones/free_memory/cleanup_models
    (ldm_patched/modules/model_management.py) have no other call sites in this
    fork, so without this, an outgoing checkpoint's sampling clones stay
    pinned in current_loaded_models: eviction only happens lazily, at the
    incoming checkpoint's first load, meaning both checkpoints' weights are
    resident in RAM/VRAM at once during a swap -- causing the swap thrash and
    multi-minute stall this releases (FWDF-187).

    Call BEFORE loading the replacement checkpoint. This only unloads; the
    caller must immediately rebind its global to a fresh StableDiffusionModel(),
    then call gc.collect() followed by soft_empty_cache(), in that order --
    soft_empty_cache()/torch's empty_cache() only frees blocks with no live
    references, so clearing the cache before the rebind (and before gc drops
    any remaining cyclic references) leaves the old weights resident.
    """
    clip = model.clip
    clip_with_lora = model.clip_with_lora
    clip_vision = model.clip_vision
    vae = model.vae

    patchers = (
        model.unet,
        model.unet_with_lora,
        clip.patcher if clip is not None else None,
        clip_with_lora.patcher if clip_with_lora is not None else None,
        clip_vision.patcher if clip_vision is not None else None,
        vae.patcher if vae is not None else None,
    )
    for patcher in patchers:
        if patcher is not None:
            ldm_patched.modules.model_management.unload_model_clones(patcher)

@torch.no_grad()
@torch.inference_mode()
def refresh_base_model(name, vae_name=None):
    global model_base
    ldm_patched.modules.utils.mem_log(f"refresh_base_model ENTER: name={name}, cur_filename={model_base.filename}")
    filename = get_file_from_folder_list(name, modules.config.paths_checkpoints) # как у extend
    family = get_family(name) # из шага 6
    assembly = _FAMILY_ASSEMBLY.get(family) # None для SDXL/SD15
    if assembly is not None:
        # DiT-only checkpoint: VAE — отдельный companion-файл (не из дропдауна)
        vae_filename = assembly.companions.vae_path()
    elif vae_name is not None and vae_name != modules.flags.default_vae:
        vae_filename = get_file_from_folder_list(vae_name, modules.config.path_vae) # существующая логика extend
    else:
        vae_filename = None
    if model_base.filename == filename and model_base.vae_filename == vae_filename:
        return # no-op reload
    if assembly is not None:
        assembly.companions.ensure_vae() # скачать ae.safetensors если нет
    _release_model(model_base) # существующий хелпер extend
    model_base = core.StableDiffusionModel()
    import gc
    gc.collect()
    ldm_patched.modules.model_management.soft_empty_cache()
    model_base = core.load_model(filename, vae_filename) # грузит ZImage через ldm_patched


    
    mem_log("PIPE: core.load_model done — checkpoint stage complete")
    model_base.family = family
    if assembly is not None and model_base.clip is None:
        # checkpoint несёт clip_target()=None → wire standalone Qwen3-encoder
        assembly.companions.ensure_text_encoder() # скачать qwen_3_4b.safetensors
        mem_log("PIPE: entering load_text_encoder — Qwen3-4B ~8GB (prime OOM suspect)")
        model_base.clip = assembly.load_text_encoder() # Qwen3-4B
        mem_log("PIPE: load_text_encoder done — Qwen3 placed")
        model_base.clip = assembly.load_text_encoder() # Qwen3-4B
    print(f'Base model loaded: {model_base.filename} (family={family})')
    print(f'VAE loaded: {model_base.vae_filename}')
    return



@torch.no_grad()
@torch.inference_mode()
def refresh_refiner_model(name):
    global model_refiner

    filename = get_file_from_folder_list(name, modules.config.paths_checkpoints)

    if model_refiner.filename == filename:
        return

    model_refiner = core.StableDiffusionModel()

    if name == 'None':
        print(f'Refiner unloaded.')
        return

    model_refiner = core.load_model(filename)
    print(f'Refiner model loaded: {model_refiner.filename}')

    if isinstance(model_refiner.unet.model, SDXL):
        model_refiner.clip = None
        model_refiner.vae = None
    elif isinstance(model_refiner.unet.model, SDXLRefiner):
        model_refiner.clip = None
        model_refiner.vae = None
    else:
        model_refiner.clip = None

    return


@torch.no_grad()
@torch.inference_mode()
def synthesize_refiner_model():
    global model_base, model_refiner

    print('Synthetic Refiner Activated')
    model_refiner = core.StableDiffusionModel(
        unet=model_base.unet,
        vae=model_base.vae,
        clip=model_base.clip,
        clip_vision=model_base.clip_vision,
        filename=model_base.filename
    )
    model_refiner.vae = None
    model_refiner.clip = None
    model_refiner.clip_vision = None

    return


@torch.no_grad()
@torch.inference_mode()
def refresh_loras(loras, base_model_additional_loras=None):
    global model_base, model_refiner

    if not isinstance(base_model_additional_loras, list):
        base_model_additional_loras = []

    applied_loras = model_base.refresh_loras(loras + base_model_additional_loras)
    model_refiner.refresh_loras(loras)
    return applied_loras


@torch.no_grad()
@torch.inference_mode()
def clip_encode_single(clip, text, verbose=False):
    cached = clip.fcs_cond_cache.get(text, None)
    if cached is not None:
        if verbose:
            print(f'[CLIP Cached] {text}')
        return cached
    tokens = clip.tokenize(text)
    result = clip.encode_from_tokens(tokens, return_pooled=True)
    clip.fcs_cond_cache[text] = result
    if verbose:
        print(f'[CLIP Encoded] {text}')
    return result

@torch.no_grad()
@torch.inference_mode()
def clone_cond(conds):
    results = []

    for c, p in conds:
        p = p["pooled_output"]

        if isinstance(c, torch.Tensor):
            c = c.clone()

        if isinstance(p, torch.Tensor):
            p = p.clone()

        results.append([c, {"pooled_output": p}])

    return results
@torch.no_grad()
@torch.inference_mode()
def refiner_cond(cond, target_model, target_clip):
    # SD1.5 -> SD1.5: тот же CLIP-L, преобразование не нужно (иначе final_layer_norm применится дважды)
    if current_family == model_family.SD15 and not isinstance(target_model, (SDXL, SDXLRefiner)):
        return clone_cond(cond)
    return clip_separate(cond, target_model=target_model, target_clip=target_clip)

@torch.no_grad()
@torch.inference_mode()
def clip_encode(texts, pool_top_k=1):
    global final_clip

    if final_clip is None:
        return None
    if not isinstance(texts, list):
        return None
    if len(texts) == 0:
        return None

    cond_list = []
    pooled_acc = 0

    for i, text in enumerate(texts):
        cond, pooled = clip_encode_single(final_clip, text)
        cond_list.append(cond)
#        if i < pool_top_k:
#            pooled_acc += pooled
        if i < pool_top_k and pooled is not None:
            pooled_acc += pooled
    return [[torch.cat(cond_list, dim=1), {"pooled_output": pooled_acc}]]


@torch.no_grad()
@torch.inference_mode()
def set_clip_skip(clip_skip: int):
    global final_clip

    if final_clip is None:
        return

    final_clip.clip_layer(-abs(clip_skip))
    return

@torch.no_grad()
@torch.inference_mode()
def clear_all_caches():
    final_clip.fcs_cond_cache = {}


@torch.no_grad()
@torch.inference_mode()
def prepare_text_encoder(async_call=True):
    if async_call:
        # TODO: make sure that this is always called in an async way so that users cannot feel it.
        pass
    assert_model_integrity()
    ldm_patched.modules.model_management.load_models_gpu([final_clip.patcher, final_expansion.patcher])
    return


@torch.no_grad()
@torch.inference_mode()
def refresh_everything(refiner_model_name, base_model_name, loras,
                       base_model_additional_loras=None, use_synthetic_refiner=False, vae_name=None):
    global final_unet, final_clip, final_vae, final_refiner_unet, final_refiner_vae, final_expansion

    base_path = get_file_from_folder_list(base_model_name, modules.config.paths_checkpoints)
    if model_family.detect_family_from_file(base_path) == model_family.SD15:
        if refiner_model_name != 'None':
            ref_path = get_file_from_folder_list(refiner_model_name, modules.config.paths_checkpoints)
            ref_fam = model_family.detect_family_from_file(ref_path)
            if ref_fam not in (model_family.SD15, model_family.UNKNOWN):
                print(f'[SD1.5] Refiner is {ref_fam}; with an SD1.5 base only an SD1.5 refiner is supported. Refiner disabled.')
                refiner_model_name = 'None'
        use_synthetic_refiner = False



    final_unet = None
    final_clip = None
    final_vae = None
    final_refiner_unet = None
    final_refiner_vae = None

    if use_synthetic_refiner and refiner_model_name == 'None':
        print('Synthetic Refiner Activated')
        refresh_base_model(base_model_name, vae_name)
        synthesize_refiner_model()
    else:
        refresh_refiner_model(refiner_model_name)
        refresh_base_model(base_model_name, vae_name)

    applied_loras = refresh_loras(loras, base_model_additional_loras=base_model_additional_loras)
    assert_model_integrity()

    final_unet = model_base.unet_with_lora
    final_clip = model_base.clip_with_lora
    final_vae = model_base.vae

    final_refiner_unet = model_refiner.unet_with_lora
    final_refiner_vae = model_refiner.vae

    if final_expansion is None:
        final_expansion = FooocusExpansion()

    prepare_text_encoder(async_call=True)
    clear_all_caches()
    return applied_loras


refresh_everything(
    refiner_model_name=modules.config.default_refiner_model_name,
    base_model_name=modules.config.default_base_model_name,
    loras=get_enabled_loras(modules.config.default_loras),
    vae_name=modules.config.default_vae,
)


@torch.no_grad()
@torch.inference_mode()
def vae_parse(latent):
    if final_refiner_vae is None:
        return latent

    result = vae_interpose.parse(latent["samples"])
    return {'samples': result}


@torch.no_grad()
@torch.inference_mode()
def calculate_sigmas_all(sampler, model, scheduler, steps):
    from ldm_patched.modules.samplers import calculate_sigmas_scheduler

    discard_penultimate_sigma = False
    if sampler in ['dpm_2', 'dpm_2_ancestral']:
        steps += 1
        discard_penultimate_sigma = True

    sigmas = calculate_sigmas_scheduler(model, scheduler, steps)

    if discard_penultimate_sigma:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    return sigmas


@torch.no_grad()
@torch.inference_mode()
def calculate_sigmas(sampler, model, scheduler, steps, denoise):
    if denoise is None or denoise > 0.9999:
        sigmas = calculate_sigmas_all(sampler, model, scheduler, steps)
    else:
        new_steps = int(steps / denoise)
        sigmas = calculate_sigmas_all(sampler, model, scheduler, new_steps)
        sigmas = sigmas[-(steps + 1):]
    return sigmas


@torch.no_grad()
@torch.inference_mode()
def get_candidate_vae(steps, switch, denoise=1.0, refiner_swap_method='joint'):
    assert refiner_swap_method in ['joint', 'separate', 'vae']
    if current_family == model_family.SD15:
        return final_vae, None
        
    if final_refiner_vae is not None and final_refiner_unet is not None:
        if denoise > 0.9:
            return final_vae, final_refiner_vae
        else:
            if denoise > (float(steps - switch) / float(steps)) ** 0.834:  # karras 0.834
                return final_vae, None
            else:
                return final_refiner_vae, None

    return final_vae, final_refiner_vae

def move_tensors_to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_tensors_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [move_tensors_to_device(v, device) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(move_tensors_to_device(v, device) for v in obj)
    else:
        return obj
@torch.no_grad()
@torch.inference_mode()
def process_diffusion(p, positive_cond, negative_cond, steps, switch, width, height, image_seed, callback, sampler_name, 
        scheduler_name, latent=None, denoise=1.0, tiled=False, cfg_scale=7.0, refiner_swap_method='joint', 
        disable_preview=False,tile_x=False,tile_y=False,transper='None'):

    target_unet, target_vae, target_refiner_unet, target_refiner_vae, target_clip \
        = final_unet, final_vae, final_refiner_unet, final_refiner_vae, final_clip

    assert refiner_swap_method in ['joint', 'separate', 'vae']

    sd15_pair = (current_family == model_family.SD15 and final_refiner_unet is not None)

    if sd15_pair:
        # SD1.5 base + SD1.5 refiner: общее латентное пространство, VAE-конвертация не нужна
        target_refiner_vae = None  # финальное декодирование VAE базовой модели
        if denoise > 0.9:
            refiner_swap_method = 'separate'
        else:
            refiner_swap_method = 'joint'
            if denoise > (float(steps - switch) / float(steps)) ** 0.834:
                target_refiner_unet = None
                print(f'[Sampler] only use Base because of partial denoise.')
            else:
                positive_cond = refiner_cond(positive_cond, final_refiner_unet.model, final_clip)
                negative_cond = refiner_cond(negative_cond, final_refiner_unet.model, final_clip)
                target_unet, target_refiner_unet = final_refiner_unet, None
                print(f'[Sampler] only use Refiner because of partial denoise.')
        print(f'[Sampler] SD1.5 refiner, swap method = {refiner_swap_method}')
    elif final_refiner_vae is not None and final_refiner_unet is not None:
        # Refiner Use Different VAE (then it is SD15)
        if denoise > 0.9:
            refiner_swap_method = 'vae'
        else:
            refiner_swap_method = 'joint'
            if denoise > (float(steps - switch) / float(steps)) ** 0.834:  # karras 0.834
                target_unet, target_vae, target_refiner_unet, target_refiner_vae \
                    = final_unet, final_vae, None, None
                print(f'[Sampler] only use Base because of partial denoise.')
            else:
                positive_cond = refiner_cond(positive_cond, target_model=final_refiner_unet.model, target_clip=final_clip)
                negative_cond = refiner_cond(negative_cond, target_model=final_refiner_unet.model, target_clip=final_clip)
                target_unet, target_vae, target_refiner_unet, target_refiner_vae \
                    = final_refiner_unet, final_refiner_vae, None, None
                print(f'[Sampler] only use Refiner because of partial denoise.')

    print(f'[Sampler] refiner_swap_method = {refiner_swap_method}')

    if latent is None:
        initial_latent = core.generate_empty_latent(width=width, height=height, batch_size=1)
    else:
        initial_latent = latent

    minmax_sigmas = calculate_sigmas(sampler=sampler_name, scheduler=scheduler_name, model=final_unet.model, steps=steps, denoise=denoise)
    sigma_min, sigma_max = minmax_sigmas[minmax_sigmas > 0].min(), minmax_sigmas.max()
    sigma_min = float(sigma_min.cpu().numpy())
    sigma_max = float(sigma_max.cpu().numpy())
    print(f'[Sampler] sigma_min = {sigma_min}, sigma_max = {sigma_max}')

    modules.patch.BrownianTreeNoiseSamplerPatched.global_init(
        initial_latent['samples'].to(ldm_patched.modules.model_management.get_torch_device()),
        sigma_min, sigma_max, seed=image_seed, cpu=False)

    decoded_latent = None

    target_unet.model_options['conditioning_modifiers'] = []
    
    main_device = next(target_unet.model.parameters()).device
    
    original_patches = move_tensors_to_device(copy.deepcopy(target_unet.patches), 'cpu')
    original_model_options = move_tensors_to_device(copy.deepcopy(target_unet.model_options), 'cpu')
    original_object_patches = copy.copy(target_unet.object_patches)

    if p.enable_instant:
        instantid_model, control_net = None, None
        original_pcond = copy.deepcopy(positive_cond)
        original_ncond = copy.deepcopy(negative_cond)
        
        target_unet, positive_cond, negative_cond = instantid.apply(
            p.face_file_id,
            p.pose_file_id,
            p.identitynet_strength_ratio,
            p.adapter_strength_ratio, 
            target_unet, 
            positive_cond, 
            negative_cond, 
            sigma_min, 
            sigma_max,
            width,
            height,
            p.start_instant,
            p.end_instant
        )



    _lbw_state = {
        "active_names": set(),
        "logged_steps": set()
    }

    def lbw_conditioning_modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
        tensor_cache = model_options.get("_lbw_tensor_cache", {})
        step_ranges  = model_options.get("_lbw_step_ranges", {})
        slot_map     = model_options.get("_lbw_slot_map", {})

        patcher = model if hasattr(model, 'add_patches') else target_unet

        current_sigma = timestep[0].item() if hasattr(timestep, '__getitem__') else timestep.item()
        current_step = next((i for i, s in enumerate(minmax_sigmas) if s.item() <= current_sigma + 1e-5), 0)

        desired_names = set()
        desired_loras = []
        for cfg in step_ranges.values():
            start, stop = cfg[5], cfg[6]
            if current_step >= start and (stop is None or current_step <= stop):
                desired_names.add(cfg[0])
                desired_loras.append(cfg)

        if desired_names != _lbw_state["active_names"]:
            _lbw_state["active_names"] = desired_names

            if hasattr(patcher, 'unpatch_model'):
                patcher.unpatch_model()

            patcher.patches = move_tensors_to_device(copy.deepcopy(original_patches), main_device)

            for cfg in desired_loras:
                filename = cfg[0]
                te_weight = cfg[1]
                unet_weight = cfg[2]
                lbw_preset  = cfg[3]
                lbwe_preset = cfg[4]

                u_patch, c_patch = tensor_cache.get(filename, (None, None))

                if u_patch:
                    apply_lbw_patches(patcher, u_patch, unet_weight, lbw_preset, slot_map, lbwe_preset)

                if c_patch:
                    patcher.add_patches(c_patch, te_weight)

            try:
                patcher.patch_model(device_to=getattr(patcher, 'current_device', None))
            except Exception as e:
                action = f"PATCH_ERR: {str(e)[:30]}"

        return model, x, timestep, uncond, cond, cond_scale, model_options, seed
    target_unet.add_conditioning_modifier(lbw_conditioning_modifier)
    if transper != "None":

        print(f'[Transparency] {transper}')

        if transper == 'Attention Injection':
            if p.is_sd15:
                model_path = load_file_from_url(
                    url='https://huggingface.co/shaitanzx/FooocusExtend/resolve/main/transparency/layer_sd15_transparent_attn.safetensors',
                    model_dir=modules.config.path_transperent,
                    file_name='layer_sd15_transparent_attn.safetensors'
                )
            else:
                model_path = load_file_from_url(
                    url='https://huggingface.co/LayerDiffusion/layerdiffusion-v1/resolve/main/layer_xl_transparent_attn.safetensors',
                    model_dir=modules.config.path_transperent,
                    file_name='layer_xl_transparent_attn.safetensors'
                )
        else:
            if p.is_sd15:
                print(f"[Transparency] Conv Injection not support for SD1.5. Switching to Attention Injection mode.")
        
                model_path = load_file_from_url(
                    url='https://huggingface.co/shaitanzx/FooocusExtend/resolve/main/transparency/layer_sd15_transparent_attn.safetensors',
                    model_dir=modules.config.path_transperent,
                    file_name='layer_sd15_transparent_attn.safetensors'
                )
            else:
                model_path = load_file_from_url(
                    url='https://huggingface.co/LayerDiffusion/layerdiffusion-v1/resolve/main/layer_xl_transparent_conv.safetensors',
                    model_dir=modules.config.path_transperent,
                    file_name='layer_xl_transparent_conv.safetensors'
                )
        layer_lora_model = ldm_patched.modules.utils.load_torch_file(model_path, safe_load=True)

        if p.is_sd15:
            from extentions.transper.transparent_attention_sd15 import (apply_sd15_transparent_attention)

            apply_sd15_transparent_attention(
                target_unet,
                layer_lora_model,
            )
        else:

            target_unet.load_frozen_patcher(
                os.path.basename(model_path),
                layer_lora_model,
                1,
            )

        step_index = int((len(minmax_sigmas) - 1))
        sigma_end = minmax_sigmas[step_index].item()
        def remove_concat(cond):
            cond = copy.deepcopy(cond)
            for i in range(len(cond)):
                try:
                    del cond[i]['model_conds']['c_concat']
                except:
                    pass
            return cond

        def conditioning_modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
            if timestep[0].item() < sigma_end:
                target_model = original_unet.model
                cond = remove_concat(cond)
                uncond = remove_concat(uncond)
            else:
                target_model = model

            return target_model, x, timestep, uncond, cond, cond_scale, model_options, seed

        target_unet.add_conditioning_modifier(conditioning_modifier)

    def make_circular_asymm(model, tileX: bool, tileY: bool):
        
        for layer in [layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)]:
            layer.padding_modeX = 'circular' if tileX else 'constant'
            layer.padding_modeY = 'circular' if tileY else 'constant'
            layer.paddingX = (layer._reversed_padding_repeated_twice[0], layer._reversed_padding_repeated_twice[1], 0, 0)
            layer.paddingY = (0, 0, layer._reversed_padding_repeated_twice[2], layer._reversed_padding_repeated_twice[3])
            layer._conv_forward = __replacementConv2DConvForward.__get__(layer, Conv2d)
        return model
    def __replacementConv2DConvForward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]):
        working = F.pad(input, self.paddingX, mode=self.padding_modeX)
        working = F.pad(working, self.paddingY, mode=self.padding_modeY)
        return F.conv2d(working, weight, bias, self.stride, _pair(0), self.dilation, self.groups)
    
    if tile_x or tile_y:
        make_circular_asymm(target_unet.model, tile_x, tile_y)
        make_circular_asymm(target_vae.first_stage_model, tile_x, tile_y)

    if refiner_swap_method == 'joint':
        sampled_latent = core.ksampler(
            model=target_unet,
            refiner=target_refiner_unet,
            positive=positive_cond,
            negative=negative_cond,
            latent=initial_latent,
            steps=steps, start_step=0, last_step=steps, disable_noise=False, force_full_denoise=True,
            seed=image_seed,
            denoise=denoise,
            callback_function=callback,
            cfg=cfg_scale,
            sampler_name=sampler_name,
            scheduler=scheduler_name,
            refiner_switch=switch,
            previewer_start=0,
            previewer_end=steps,
            disable_preview=disable_preview
        )
        decoded_latent = core.decode_vae(vae=target_vae, latent_image=sampled_latent, tiled=tiled)

    if refiner_swap_method == 'separate':
        sampled_latent = core.ksampler(
            model=target_unet,
            positive=positive_cond,
            negative=negative_cond,
            latent=initial_latent,
            steps=steps, start_step=0, last_step=switch, disable_noise=False, force_full_denoise=False,
            seed=image_seed,
            denoise=denoise,
            callback_function=callback,
            cfg=cfg_scale,
            sampler_name=sampler_name,
            scheduler=scheduler_name,
            previewer_start=0,
            previewer_end=steps,
            disable_preview=disable_preview
        )
        print('Refiner swapped by changing ksampler. Noise preserved.')

        target_model = target_refiner_unet
        if target_model is None:
            target_model = target_unet
            print('Use base model to refine itself - this may because of developer mode.')

        sampled_latent = core.ksampler(
            model=target_model,
            positive=clip_separate(positive_cond, target_model=target_model.model, target_clip=target_clip),
            negative=clip_separate(negative_cond, target_model=target_model.model, target_clip=target_clip),
            latent=sampled_latent,
            steps=steps, start_step=switch, last_step=steps, disable_noise=True, force_full_denoise=True,
            seed=image_seed,
            denoise=denoise,
            callback_function=callback,
            cfg=cfg_scale,
            sampler_name=sampler_name,
            scheduler=scheduler_name,
            previewer_start=switch,
            previewer_end=steps,
            disable_preview=disable_preview
        )

        target_model = target_refiner_vae
        if target_model is None:
            target_model = target_vae
        decoded_latent = core.decode_vae(vae=target_model, latent_image=sampled_latent, tiled=tiled)

    if refiner_swap_method == 'vae':
        modules.patch.patch_settings[os.getpid()].eps_record = 'vae'

        if modules.inpaint_worker.current_task is not None:
            modules.inpaint_worker.current_task.unswap()

        sampled_latent = core.ksampler(
            model=target_unet,
            positive=positive_cond,
            negative=negative_cond,
            latent=initial_latent,
            steps=steps, start_step=0, last_step=switch, disable_noise=False, force_full_denoise=True,
            seed=image_seed,
            denoise=denoise,
            callback_function=callback,
            cfg=cfg_scale,
            sampler_name=sampler_name,
            scheduler=scheduler_name,
            previewer_start=0,
            previewer_end=steps,
            disable_preview=disable_preview
        )
        print('Fooocus VAE-based swap.')

        target_model = target_refiner_unet
        if target_model is None:
            target_model = target_unet
            print('Use base model to refine itself - this may because of developer mode.')

        sampled_latent = vae_parse(sampled_latent)

        k_sigmas = 1.4
        sigmas = calculate_sigmas(sampler=sampler_name,
                                  scheduler=scheduler_name,
                                  model=target_model.model,
                                  steps=steps,
                                  denoise=denoise)[switch:] * k_sigmas
        len_sigmas = len(sigmas) - 1

        noise_mean = torch.mean(modules.patch.patch_settings[os.getpid()].eps_record, dim=1, keepdim=True)

        if modules.inpaint_worker.current_task is not None:
            modules.inpaint_worker.current_task.swap()

        sampled_latent = core.ksampler(
            model=target_model,
            positive=clip_separate(positive_cond, target_model=target_model.model, target_clip=target_clip),
            negative=clip_separate(negative_cond, target_model=target_model.model, target_clip=target_clip),
            latent=sampled_latent,
            steps=len_sigmas, start_step=0, last_step=len_sigmas, disable_noise=False, force_full_denoise=True,
            seed=image_seed+1,
            denoise=denoise,
            callback_function=callback,
            cfg=cfg_scale,
            sampler_name=sampler_name,
            scheduler=scheduler_name,
            previewer_start=switch,
            previewer_end=steps,
            sigmas=sigmas,
            noise_mean=noise_mean,
            disable_preview=disable_preview
        )

        target_model = target_refiner_vae
        if target_model is None:
            target_model = target_vae
        decoded_latent = core.decode_vae(vae=target_model, latent_image=sampled_latent, tiled=tiled)

    images = core.pytorch_to_numpy(decoded_latent)
    modules.patch.patch_settings[os.getpid()].eps_record = None
    if tile_x or tile_y:
        for layer in [l for l in target_unet.model.modules() if isinstance(l, torch.nn.Conv2d)]:
            layer._conv_forward = torch.nn.Conv2d._conv_forward.__get__(layer, Conv2d)
        for layer in [l for l in target_vae.first_stage_model.modules() if isinstance(l, torch.nn.Conv2d)]:
            layer._conv_forward = torch.nn.Conv2d._conv_forward.__get__(layer, Conv2d)
    
    if transper != "None":
        mod_number = 1
        if p.is_sd15:
            decoder_url = "https://huggingface.co/shaitanzx/FooocusExtend/resolve/main/transparency/layer_sd15_vae_transparent_decoder.safetensors"
            decoder_filename = "layer_sd15_vae_transparent_decoder.safetensors"
        else:
            decoder_url = "https://huggingface.co/LayerDiffusion/layerdiffusion-v1/resolve/main/vae_transparent_decoder.safetensors"
            decoder_filename = "vae_transparent_decoder.safetensors"

        model_path = load_file_from_url(
            url=decoder_url,
            model_dir=modules.config.path_transperent,
            file_name=decoder_filename,
        )

        vae_transparent_decoder = TransparentVAEDecoder(
            ldm_patched.modules.utils.load_torch_file(
                model_path,
                safe_load=True,
            )
        )

        latent = sampled_latent['samples'][0]
        pixel = images[0]

        lC, lH, lW = latent.shape
        if lH != pixel.shape[0] // 8 or lW != pixel.shape[1] // 8:
            latent = torch.zeros((lC, pixel.shape[0] // 8, pixel.shape[1] // 8)).to(latent)

        png, maska = vae_transparent_decoder.decode(latent, pixel)
        images[0] = png

        images.append(maska)

    target_unet.patches = move_tensors_to_device(original_patches, main_device)
    target_unet.model_options = move_tensors_to_device(original_model_options, main_device)
    target_unet.object_patches = original_object_patches
    del original_object_patches
    del original_patches, original_model_options

    if p.enable_instant:
        for cond in [positive_cond, negative_cond]:
            for item in cond:
                d = item[1]
                d.pop('control', None)
                d.pop('cross_attn_controlnet', None)
        positive_cond = copy.deepcopy(original_pcond)
        negative_cond = copy.deepcopy(original_ncond)
        del original_pcond, original_ncond
        del instantid_model, control_net

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    return images
