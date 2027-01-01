import threading

from extras.inpaint_mask import generate_mask_from_image, SAMOptions
import modules.config
from modules.patch import PatchSettings, patch_settings, patch_all
import modules.config
import sys
import os
import random
import numpy as np
from PIL import Image

patch_all()


class AsyncTask:
    def __init__(self, args):
        from modules.flags import Performance, MetadataScheme, ip_list, disabled
        from modules.util import get_enabled_loras, get_file_from_folder_list
        from modules.config import default_max_lora_number, default_adetail_tab
        import args_manager

        self.args = args.copy()
        self.yields = []
        self.results = []
        self.model_fallback_notices = []

        self.last_stop = False
        self.processing = False

        self.performance_loras = []

        if len(args) == 0:
            return

        args.reverse()
        self.generate_image_grid = args.pop()
        self.prompt = args.pop()
        self.negative_prompt = args.pop()
        self.style_selections = args.pop()

        self.performance_selection = Performance(args.pop())
        self.steps = args.pop()
        self.original_steps = self.steps

        self.aspect_ratios_selection = args.pop()
        if self.aspect_ratios_selection=='Random':
            self.aspect_ratios_selection = random.choice(modules.config.available_aspect_ratios_labels[:-1])
            self.aspect_random=True
        else:
            self.aspect_random=False

        self.image_number = args.pop()
        self.output_format = args.pop()
        self.seed = int(args.pop())
        self.read_wildcards_in_order = args.pop()
        self.sharpness = args.pop()
        self.cfg_scale = args.pop()
        self.base_model_name = args.pop()
        self.refiner_model_name = args.pop()
        self.refiner_switch = args.pop()

        checkpoint_folders = modules.config.paths_checkpoints

        if self.refiner_model_name != 'None':
            refiner_path = get_file_from_folder_list(self.refiner_model_name,checkpoint_folders)
            if not os.path.isfile(refiner_path):
                message = (
                    f'Refiner [{self.refiner_model_name}] not found; '
                    'refiner disabled..'
                )
                print(f'[AsyncTask] {message}')
                self.model_fallback_notices.append(message)
                self.refiner_model_name = 'None'


        base_model_path = get_file_from_folder_list(self.base_model_name,checkpoint_folders)

        if not os.path.isfile(base_model_path):
            preset_model_name = modules.config.default_preset_model
            preset_model_path = get_file_from_folder_list(
                preset_model_name,
                checkpoint_folders
            )

            if os.path.isfile(preset_model_path):
                message = (
                    f'Base model [{self.base_model_name}] not found; '
                    f'using the model from the current preset'
                    f'[{preset_model_name}].'
                )
                print(f'[AsyncTask] {message}')
                self.model_fallback_notices.append(message)
                self.base_model_name = preset_model_name
            else:
                available_models = [
                    name for name in modules.config.model_filenames
                    if os.path.isfile(
                        get_file_from_folder_list(name, checkpoint_folders)
                    )
                ]

                replacement_model = random.choice(available_models)

                message = (
                    f'The base model [{self.base_model_name}]'
                    'and the model for the current preset'
                    f'[{preset_model_name}] were not found;; '
                    f'[{replacement_model}] has been selected.'
                )
                print(f'[AsyncTask] {message}')
                self.model_fallback_notices.append(message)
                self.base_model_name = replacement_model


        self.lora_list = []
        for _ in range(default_max_lora_number):
            lora_tuple = (bool(args.pop()),str(args.pop()),float(args.pop()))
            self.lora_list.append(lora_tuple)
        self.loras = get_enabled_loras(self.lora_list)
        self.input_image_checkbox = args.pop()
        self.current_tab = args.pop()
        self.uov_method = args.pop()
        self.uov_input_image = args.pop()
        self.outpaint_selections = args.pop()

        self.outpaint_width = args.pop()
        self.outpaint_shift_width = args.pop()
        self.outpaint_heighth = args.pop()
        self.outpaint_shift_heighth = args.pop()

        self.inpaint_input_image = args.pop()
        self.inpaint_additional_prompt = args.pop()
        self.inpaint_mask_image_upload = args.pop()

        if isinstance(self.inpaint_mask_image_upload, dict):
            generated_mask = self.inpaint_mask_image_upload['mask']

            if generated_mask is not None:
                self.inpaint_mask_image_upload['image'] = generated_mask        

        self.disable_preview = args.pop()
        self.disable_intermediate_results = args.pop()
        self.disable_seed_increment = args.pop()
        self.black_out_nsfw = args.pop()
        self.adm_scaler_positive = args.pop()
        self.adm_scaler_negative = args.pop()
        self.adm_scaler_end = args.pop()
        self.type_cfg = args.pop()
        self.rescale_cfg = args.pop()
        self.adaptive_cfg = args.pop()
        self.clip_skip = args.pop()
        self.sampler_name = args.pop()
        self.scheduler_name = args.pop()
        self.vae_name = args.pop()
        self.overwrite_step = args.pop()
        self.overwrite_switch = args.pop()
        self.overwrite_width = args.pop()
        self.overwrite_height = args.pop()
        self.overwrite_vary_strength = args.pop()
        self.overwrite_upscale_strength = args.pop()
        self.mixing_image_prompt_and_vary_upscale = args.pop()
        self.mixing_image_prompt_and_inpaint = args.pop()
        self.debugging_cn_preprocessor = args.pop()
        self.skipping_cn_preprocessor = args.pop()
        self.canny_low_threshold = args.pop()
        self.canny_high_threshold = args.pop()
        self.refiner_swap_method = args.pop()
        self.controlnet_softness = args.pop()
        self.freeu_enabled = args.pop()
        self.freeu_b1 = args.pop()
        self.freeu_b2 = args.pop()
        self.freeu_s1 = args.pop()
        self.freeu_s2 = args.pop()
        self.debugging_inpaint_preprocessor = args.pop()
        self.inpaint_disable_initial_latent = args.pop()
        self.inpaint_engine = args.pop()
        self.inpaint_strength = args.pop()
        self.inpaint_respective_field = args.pop()
        self.inpaint_advanced_masking_checkbox = args.pop()
        self.invert_mask_checkbox = args.pop()
        self.inpaint_erode_or_dilate = args.pop()
        self.save_final_enhanced_image_only = args.pop() if not args_manager.args.disable_image_log else False
        self.save_metadata_to_images = args.pop() if not args_manager.args.disable_metadata else False
        self.metadata_scheme = MetadataScheme(
            args.pop()) if not args_manager.args.disable_metadata else MetadataScheme.FOOOCUS

        self.cn_tasks = {x: [] for x in ip_list}
        for _ in range(modules.config.default_controlnet_image_count):
            cn_img = args.pop()
            cn_stop = args.pop()
            cn_weight = args.pop()
            cn_type = args.pop()
            if cn_img is not None:
                self.cn_tasks[cn_type].append([cn_img, cn_stop, cn_weight])
        self.debugging_dino = args.pop()
        self.dino_erode_or_dilate = args.pop()
        self.debugging_enhance_masks_checkbox = args.pop()

        self.adetailer_checkbox = args.pop() 
        self.enhance_checkbox = args.pop()
        self.adetail_input_image = args.pop()
        self.adetail_uov_method = args.pop()
        self.adetail_uov_processing_order = args.pop()
        self.adetail_uov_prompt_type = args.pop()
        self.ad_component = [args.pop() for _ in range(default_adetail_tab)]
        if self.adetailer_checkbox:
            self.enhance_input_image = self.adetail_input_image
            self.enhance_uov_method = self.adetail_uov_method
            self.enhance_uov_processing_order = self.adetail_uov_processing_order
            self.enhance_uov_prompt_type = self.adetail_uov_prompt_type
            self.enhance_ctrls = self.ad_component
            args.pop()
            args.pop()
            args.pop()
            args.pop()
            for _ in range(modules.config.default_enhance_tabs*16):
                args.pop()
            self.enhance_checkbox = self.adetailer_checkbox
            self.should_enhance = self.adetailer_checkbox and (self.enhance_uov_method != disabled.casefold() or len(self.enhance_ctrls) > 0)
        else:
            self.enhance_input_image = args.pop()
            self.enhance_uov_method = args.pop()
            self.enhance_uov_processing_order = args.pop()
            self.enhance_uov_prompt_type = args.pop()
            self.enhance_ctrls = []
            for _ in range(modules.config.default_enhance_tabs):
                enhance_enabled = args.pop()
                enhance_mask_dino_prompt_text = args.pop()
                enhance_prompt = args.pop()
                enhance_negative_prompt = args.pop()
                enhance_mask_model = args.pop()
                enhance_mask_cloth_category = args.pop()
                enhance_mask_sam_model = args.pop()
                enhance_mask_text_threshold = args.pop()
                enhance_mask_box_threshold = args.pop()
                enhance_mask_sam_max_detections = args.pop()
                enhance_inpaint_disable_initial_latent = args.pop()
                enhance_inpaint_engine = args.pop()
                enhance_inpaint_strength = args.pop()
                enhance_inpaint_respective_field = args.pop()
                enhance_inpaint_erode_or_dilate = args.pop()
                enhance_mask_invert = args.pop()
                if enhance_enabled:
                    self.enhance_ctrls.append([
                        enhance_mask_dino_prompt_text,
                        enhance_prompt,
                        enhance_negative_prompt,
                        enhance_mask_model,
                        enhance_mask_cloth_category,
                        enhance_mask_sam_model,
                        enhance_mask_text_threshold,
                        enhance_mask_box_threshold,
                        enhance_mask_sam_max_detections,
                        enhance_inpaint_disable_initial_latent,
                        enhance_inpaint_engine,
                        enhance_inpaint_strength,
                        enhance_inpaint_respective_field,
                        enhance_inpaint_erode_or_dilate,
                        enhance_mask_invert
                    ])
            self.should_enhance = self.enhance_checkbox and (self.enhance_uov_method != disabled.casefold() or len(self.enhance_ctrls) > 0)

        self.images_to_enhance_count = 0
        self.enhance_stats = {}
        self.only_detect = args.pop()
        if self.adetailer_checkbox and self.only_detect:
            self.enhance_uov_method = disabled.casefold()
        self.debugging_adetailer_masks_checkbox=args.pop()
        self.save_final_adetail_image_only = self.save_final_enhanced_image_only 
        #!self.x_type = args.pop()
        #!self.x_values = args.pop()
        #!self.x_values_dropdown = args.pop()
        #!self.y_type = args.pop()
        #!self.y_values = args.pop()
        #!self.y_values_dropdown = args.pop()
        #!self.z_type = args.pop()
        #!self.z_values = args.pop()
        #!self.z_values_dropdown = args.pop()
        #!self.draw_legend = args.pop()
        #!self.include_lone_images = args.pop()
        #!self.include_sub_grids = args.pop()
        #!self.no_fixed_seeds = args.pop()
        #!self.vary_seeds_x = args.pop()
        #!self.vary_seeds_y = args.pop()
        #!self.vary_seeds_z = args.pop()
        #!self.margin_size = args.pop()
        #!self.csv_mode = args.pop()
        #!self.grid_theme = args.pop()
        #!self.always_random = args.pop()

        self.translate_enabled = args.pop()
        self.srcTrans = args.pop()
        self.toTrans = args.pop()
        self.translate_offline = args.pop()
        self.original_prompt = args.pop()
        self.original_negative = args.pop()
        self.name_prefix = args.pop().strip().replace(" ", "_")

        self.face_en_enabled = args.pop()
        self.face_model = args.pop()
        self.upscale_model = args.pop()
        self.face_detection_only_center = args.pop()
        self.face_detection_threshold = args.pop()
        self.face_temp = args.pop()
        self.face_detection = args.pop()
        self.upscale_scale = args.pop()
        self.image_generetor_face = args.pop()
        self.enable_swap = args.pop()
        self.source_index = args.pop()
        self.target_index = args.pop()
       
        self.enable_instant = args.pop()

        self.face_file_id = args.pop()
        self.pose_file_id = args.pop()
        if self.enable_instant and self.pose_file_id is None:
            self.pose_file_id = np.array(Image.open(self.face_file_id))
        self.identitynet_strength_ratio = args.pop()
        self.adapter_strength_ratio = args.pop()        
        self.start_instant = args.pop()
        self.end_instant = args.pop()
        self.canny_instant = args.pop()
        self.canny_stop = args.pop()
        self.canny_weight = args.pop()
        self.cpds_instant = args.pop()
        self.cdps_stop = args.pop()
        self.cpds_weight = args.pop()
        
        if self.enable_instant:
            if self.pose_file_id is not None:
                if self.canny_instant:
                    self.cn_tasks['PyraCanny'].append([self.pose_file_id, self.canny_stop, self.canny_weight])
                if self.cpds_instant:
                    self.cn_tasks['CPDS'].append([self.pose_file_id, self.cdps_stop, self.cpds_weight])
        self.enable_pm = args.pop()
        self.files_pm = args.pop()
        self.style_strength_ratio = args.pop()
        self.use_doodle = args.pop()
        self.sketch_image = args.pop()
        self.adapter_conditioning_scale = args.pop()
        self.adapter_conditioning_factor = args.pop()

        self.enable_obp = args.pop()
        self.insanitylevel = args.pop()
        self.subject = args.pop()
        self.artist = args.pop()
        self.imagetype = args.pop()
        self.prefixprompt = args.pop()
        self.suffixprompt = args.pop()
        self.promptcompounderlevel = args.pop()
        self.ANDtoggle = args.pop()
        self.silentmode = args.pop()
        self.antistring = args.pop()
        self.seperator = args.pop()
        self.givensubject = args.pop()
        self.smartsubject = args.pop()
        self.giventypeofimage = args.pop()
        self.imagemodechance = args.pop()
        self.chosengender = args.pop()
        self.chosensubjectsubtypeobject = args.pop()
        self.chosensubjectsubtypehumanoid = args.pop()
        self.chosensubjectsubtypeconcept = args.pop()
        self.promptvariantinsanitylevel = args.pop()
        self.givenoutfit = args.pop()
        self.autonegativeprompt = args.pop()
        self.autonegativepromptstrength = args.pop()
        self.autonegativepromptenhance = args.pop()
        self.base_model_obp = args.pop()
        self.OBP_preset = args.pop()
        self.amountoffluff = args.pop()
        self.promptenhancer = args.pop()
        self.presetprefix = args.pop()
        self.presetsuffix = args.pop()
        self.iteration_number = int(args.pop())
        self.rnd_iteration = args.pop()
        self.seed_random = args.pop()
        self.tile_x = args.pop()
        self.tile_y = args.pop()
        self.poKeepPnm = args.pop()
        self.poThreshold = args.pop()
        self.poTransPNG = args.pop()
        self.poTransPNGEps = args.pop()
        self.poDoVector = args.pop()
        self.poTransPNGQuant = args.pop()
        self.transper = args.pop()
        self.uov_model = args.pop()

        self.filters_enabled = args.pop()
        self.filters_chain = args.pop()
        self.filters_save_intermediate = args.pop()
        self.filters_settings_filter = args.pop()

        self.filters_controls = [
            args.pop()
            for _ in range(43)
        ]
        self.fast_guidance = min(max(float(args.pop()), 1.0), 3.0)

async_tasks = []


class EarlyReturnException(BaseException):
    pass


def worker():
    global async_tasks

    import os
    import traceback
    import math
    import numpy as np
    import torch
    import time
    import shared
    import random
    import copy
    import cv2
    import modules.default_pipeline as pipeline
    import modules.core as core
    import modules.flags as flags
    import modules.patch
    import ldm_patched.modules.model_management
    import extras.preprocessors as preprocessors
    import modules.inpaint_worker as inpaint_worker
    import modules.constants as constants
    import extras.ip_adapter as ip_adapter
    import extras.face_crop
    import fooocus_version

    from extras.censor import default_censor
    from modules.sdxl_styles import apply_style, get_random_style, fooocus_expansion, apply_arrays, random_style_name
    from modules.private_logger import log
    from extras.expansion import safe_str
    from modules.util import (remove_empty_str, HWC3, resize_image, get_image_shape_ceil, set_image_shape_ceil,
                              get_shape_ceil, resample_image, erode_or_dilate, parse_lora_references_from_prompt,
                              apply_wildcards, parse_extend_loras, get_file_from_folder_list)
    from modules.upscaler import perform_upscale
    from modules.flags import Performance
    from modules.meta_parser import get_metadata_parser
    from PIL import Image
    
    import extentions.photomaker.app as photomaker
    from extentions.obp.scripts import onebuttonprompt as ob_prompt
    from extentions.vector import vector as vector
    import extentions.adetailer.scripts.adetailer as adetailer
    from types import SimpleNamespace
    from pathlib import Path
    import re
    from extentions.module_translate import translate
    from extentions import FaceEnhancer
    from extentions.filters.main import apply_filters_to_images
    from extentions.filters.chain_ui import collect_chain

    pid = os.getpid()
    print(f'Started worker with PID {pid}')

    try:
        async_gradio_app = shared.gradio_root
        flag = f'''App started successful. Use the app with {str(async_gradio_app.local_url)} or {str(async_gradio_app.server_name)}:{str(async_gradio_app.server_port)}'''
        if async_gradio_app.share:
            flag += f''' or {async_gradio_app.share_url}'''
        print(flag)
    except Exception as e:
        print(e)

    def progressbar(async_task, number, text):
        print(f'[Fooocus] {text}')
        async_task.yields.append(['preview', (number, text, None)])

    def yield_result(async_task, imgs, progressbar_index, black_out_nsfw, censor=True, do_not_show_finished_images=False):
        if not isinstance(imgs, list):
            imgs = [imgs]

        if censor and (modules.config.default_black_out_nsfw or black_out_nsfw):
            progressbar(async_task, progressbar_index, 'Checking for NSFW content ...')
            imgs = default_censor(imgs)

        async_task.results = async_task.results + imgs

        if do_not_show_finished_images:
            return

        async_task.yields.append(['results', async_task.results])
        return
    def format_lora_params(n, w, te, unet, lbw, lbwe, start, stop):
        parts = [n]

        if w is not None: parts.append(f"w={w}")
        if te is not None: parts.append(f"te={te}")
        if unet is not None: parts.append(f"unet={unet}")

        if lbw: parts.append(f"lbw={lbw}")
        if lbwe: parts.append(f"lbwe={lbwe}")

        if start is not None: parts.append(f"start={start}")
        if stop is not None: parts.append(f"stop={stop}")

        return " | ".join(parts)
    def build_image_wall(async_task):
        results = []

        if len(async_task.results) < 2:
            return

        for img in async_task.results:
            if isinstance(img, str) and os.path.exists(img):
                img = cv2.imread(img)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if not isinstance(img, np.ndarray):
                return
            if img.ndim != 3:
                return
            results.append(img)

        H, W, C = results[0].shape

        for img in results:
            Hn, Wn, Cn = img.shape
            if H != Hn:
                return
            if W != Wn:
                return
            if C != Cn:
                return

        cols = float(len(results)) ** 0.5
        cols = int(math.ceil(cols))
        rows = float(len(results)) / float(cols)
        rows = int(math.ceil(rows))

        wall = np.zeros(shape=(H * rows, W * cols, C), dtype=np.uint8)

        for y in range(rows):
            for x in range(cols):
                if y * cols + x < len(results):
                    img = results[y * cols + x]
                    wall[y * H:y * H + H, x * W:x * W + W, :] = img

        # must use deep copy otherwise gradio is super laggy. Do not use list.append() .
        async_task.results = async_task.results + [wall]
        d = [('', 'grid', 'GRID')]
        if getattr(async_task, 'omost_canvas', None) is not None:
            d.append(('Omost Last Input', 'omost_last_input', async_task.omost_last_input))
            d.append(('Omost model', 'omost_model', async_task.omost_last_input))
            d.append(('Omost Temperature', 'omost_temperature', async_task.omost_temperature))
            d.append(('Omost Top P', 'omost_top_p', async_task.omost_top_p))
            d.append(('Omost Max New Tokens', 'omost_max_new_tokens', async_task.omost_max_new_tokens))
            d.append(('Omost seed', 'omost_seed', async_task.omost_seed))
        else: 
            d.append(('Prompt', 'prompt', async_task.prompt))
        d.append(('Negative Prompt', 'negative_prompt', async_task.negative_prompt))
        d.append(('Styles', 'styles',async_task.style_selections))
        d.append(('Performance', 'performance', async_task.performance_selection.value))
        d.append(('Steps', 'steps', async_task.steps))
        d.append(('Resolution', 'resolution', async_task.aspect_ratios_selection))
        d.append(('Guidance Scale', 'guidance_scale', async_task.cfg_scale))
        d.append(('Sharpness', 'sharpness', async_task.sharpness))
        d.append(('ADM Guidance', 'adm_guidance', str((
                     async_task.adm_scaler_positive,
                     async_task.adm_scaler_negative,
                     async_task.adm_scaler_end))))
        d.append(('Base Model', 'base_model', async_task.base_model_name))
        d.append(('VAE', 'vae', async_task.vae_name))
        d.append(('Refiner Model', 'refiner_model', async_task.refiner_model_name))
        d.append(('Refiner Switch', 'refiner_switch', async_task.refiner_switch))

        if async_task.refiner_model_name != 'None':
                if async_task.overwrite_switch > 0:
                    d.append(('Overwrite Switch', 'overwrite_switch', async_task.overwrite_switch))
                if async_task.refiner_swap_method != flags.refiner_swap_method:
                    d.append(('Refiner Swap Method', 'refiner_swap_method', async_task.refiner_swap_method))
        if async_task.clip_skip > 1:
            d.append(('CLIP Skip', 'clip_skip', async_task.clip_skip))
            d.append(('Sampler', 'sampler', async_task.sampler_name))
            d.append(('Scheduler', 'scheduler', async_task.scheduler_name))
            d.append(('VAE', 'vae', async_task.vae_name))

        if async_task.freeu_enabled:
                d.append(('FreeU', 'freeu',
                          str((async_task.freeu_b1, async_task.freeu_b2, async_task.freeu_s1, async_task.freeu_s2))))

        lora_index=0
        for li, item in enumerate(loras):
            if len(item) == 2:
                n, w = item
                if n != 'None':
                    d.append((f'LoRA {lora_index + 1}', f'lora_combined_{lora_index + 1}', f'{n} : {w}'))
                    lora_index +=1
        lora_index = 0
        for li, item in enumerate(loras):
            if len(item) == 8:
                n, w, te, unet, lbw, lbwe, start, stop = item
                if n != 'None':
                    params_str = format_lora_params(n, w, te, unet, lbw, lbwe, start, stop)
                    d.append((f'Dynamic LoRA {lora_index + 1}', f'lora_dynamic_{lora_index + 1}', params_str))
                    lora_index +=1
        if async_task.face_en_enabled:
            d.append(('FaceEnhancer face model', 'face_model', async_task.face_model))
            d.append(('FaceEnhancer upscale model', 'upscale_model', async_task.upscale_model))
            d.append(('FaceEnhancer upscale scale', 'upscale_scale', async_task.upscale_scale))
            d.append(('FaceEnhancer face detection', 'face_detection', async_task.face_detection))
            d.append(('FaceEnhancer face detection only center', 'face_detection_only_center', async_task.face_detection_only_center))
            d.append(('FaceEnhancer face detection threshold', 'face_detection_threshold', async_task.face_detection_threshold))
        if async_task.filters_enabled:
            _fc = collect_chain([
                async_task.filters_chain,
                async_task.filters_save_intermediate,
                async_task.filters_settings_filter,
                *async_task.filters_controls,
            ])
            _f_ops = _fc["operations"]
            _f_params = _fc["params"]
            if _f_ops:
                _f_lines = [" -> ".join(_f_ops)]
                _f_lines += [
                    f"{_op}; settings: {_f_params.get(_op, {})}"
                    for _op in _f_ops
                ]
                d.append(("Filters chain", "filters_chain", "\n".join(_f_lines)))

        log(wall, metadata=d, metadata_parser=None, output_format=None, task=None, persist_image=True, name_prefix=async_task.name_prefix)
        return

    def process_task(all_steps, async_task, callback, controlnet_canny_path, controlnet_cpds_path, controlnet_pose_path,
                     controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path, current_task_id,
                     denoising_strength, final_scheduler_name, goals, initial_latent, steps, switch, positive_cond,
                     negative_cond, task, loras, tiled, use_expansion, width, height, base_progress, preparation_steps,
                     total_count, show_intermediate_results, persist_image=True):
        
        if async_task.last_stop is not False:
            ldm_patched.modules.model_management.interrupt_current_processing()
        if 'cn' in goals:
            for cn_flag, cn_path in [
                (flags.cn_canny, controlnet_canny_path),
                (flags.cn_cpds, controlnet_cpds_path),
                (flags.cn_pose, controlnet_pose_path),
                (flags.cn_recolor, controlnet_recolor_path),
                (flags.cn_scribble, controlnet_scribble_path),
                (flags.cn_manga, controlnet_manga_path)
            ]:
                for cn_img, cn_stop, cn_weight in async_task.cn_tasks[cn_flag]:
                    positive_cond, negative_cond = core.apply_controlnet(
                        positive_cond, negative_cond,
                        pipeline.loaded_ControlNets[cn_path], cn_img, cn_weight, 0, cn_stop)

        if async_task.enable_pm ==True:
            if async_task.is_sd15:
                print ("[Photomaker] Basemodel is not SDXL. Process skipped.")
            else:
                imgs=photomaker.generate_image(async_task.files_pm,task,width,height,steps,
                        async_task.style_strength_ratio,async_task.cfg_scale,async_task.use_doodle,
                        async_task.sketch_image,async_task.adapter_conditioning_scale,
                        async_task.adapter_conditioning_factor,
                        modules.config.paths_checkpoints[0]+os.sep+async_task.base_model_name,
                        loras,modules.config.paths_loras[0],async_task)
        else:
            imgs = pipeline.process_diffusion(
                    p=async_task,
                    positive_cond=positive_cond,
                    negative_cond=negative_cond,
                    steps=steps,
                    switch=switch,
                    width=width,
                    height=height,
                    image_seed=task['task_seed'],
                    callback=callback,
                    sampler_name=async_task.sampler_name,
                    scheduler_name=final_scheduler_name,
                    latent=initial_latent,
                    denoise=denoising_strength,
                    tiled=tiled,
                    cfg_scale=async_task.cfg_scale,
                    refiner_swap_method=async_task.refiner_swap_method,
                    disable_preview=async_task.disable_preview,
                    tile_x=async_task.tile_x,
                    tile_y=async_task.tile_y,
                    transper=async_task.transper
                )
        
        del positive_cond, negative_cond  # Save memory
        if inpaint_worker.current_task is not None:
            imgs = [inpaint_worker.current_task.post_process(x) for x in imgs]

        current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) * steps)
        if async_task.face_en_enabled:
            progressbar(async_task, current_progress, 'FaceEnhancer in progress ...')
            temp_imgs = FaceEnhancer.upscale.inference(imgs,async_task.face_model,async_task.upscale_model,
                    async_task.upscale_scale,async_task.face_detection,
                    async_task.face_detection_threshold,async_task.face_detection_only_center,
                    async_task.enable_swap,async_task.image_generetor_face,async_task.source_index,
                    async_task.target_index)
            imgs[-1 if not async_task.face_temp else len(imgs):] = temp_imgs
        if async_task.filters_enabled:
            filters_config = collect_chain(
                [
                    async_task.filters_chain,
                    async_task.filters_save_intermediate,
                    async_task.filters_settings_filter,
                    *async_task.filters_controls,
                ]
            )
            operations = filters_config["operations"]
            params_by_operation = filters_config["params"]
            if operations:
                progressbar(async_task,current_progress,"Filters in progress ...")
                print(
                    f"[Filters GENERATION] chain: "
                    f"{' -> '.join(operations)}"
                )
                temp_imgs = apply_filters_to_images(
                    imgs,
                    operations,
                    params_by_operation,
                    async_task.filters_save_intermediate
                )
                imgs[-1 if not async_task.filters_save_intermediate else len(imgs):] = temp_imgs

        if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
            progressbar(async_task, current_progress, 'Checking for NSFW content ...')
            imgs = default_censor(imgs)

        if async_task.poDoVector:
            image = Image.fromarray(imgs[-1])
            if async_task.poTransPNG:
                progressbar(async_task, current_progress, f'Transparenting image ...')
                image = vector.trans(image,async_task.poTransPNGQuant,async_task.poTransPNGEps)

                _, filename, _ = modules.util.generate_temp_filename(folder=modules.config.path_outputs)
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                if async_task.poKeepPnm:
                    image_png = np.array(image)
                    imgs.append(image_png)
            progressbar(async_task, current_progress, f'Vectorization image ...')
            _, filename, _ = modules.util.generate_temp_filename(folder=modules.config.path_outputs)
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            vector.save_svg(image,async_task.poThreshold,filename)

        progressbar(async_task, current_progress, f'Saving image {current_task_id + 1}/{total_count} to system ...')
        img_paths = save_and_log(async_task, height, imgs, task, use_expansion, width, loras, persist_image)
        yield_result(async_task, img_paths, current_progress, async_task.black_out_nsfw, False,
                     do_not_show_finished_images=not show_intermediate_results or async_task.disable_intermediate_results)

        return imgs, img_paths, current_progress

    def apply_sd15_overrides(async_task):
        import modules.model_family as mf

        base_path = get_file_from_folder_list(async_task.base_model_name, modules.config.paths_checkpoints)
        fam = mf.detect_family_from_file(base_path)
        async_task.native_sd15_inpaint = mf.is_sd15_inpaint_file(base_path)

        if async_task.native_sd15_inpaint:
            async_task.refiner_model_name = 'None'

        if fam == mf.UNSUPPORTED:
            raise NotImplementedError(f'Unsupported checkpoint architecture: {fam}')

        # ЕДИНСТВЕННАЯ проверка маршрута: нативный движок (ldm_patched) умеет
        # SD15/SDXL/SD2/SDXL-refiner; всё остальное (Flux, SD3, Qwen, unknown,
        # GGUF) уходит в stable-diffusion.cpp (modules/sdcpp_pipeline.py),
        # которому передаются все параметры из async_task. Архитектуру модели
        # определяет САМ sdcpp-движок (family-probe → sd_get_model_version_name) —
        # по ней пайплайн подключает нужные llm/vae/энкодеры.
        async_task.use_sdcpp = fam not in (mf.SD15, mf.SDXL, mf.SD2, mf.SDXL_REFINER)
        if async_task.use_sdcpp:
            async_task.refiner_model_name = 'None'   # движок не поддерживает base+refiner

        if fam != mf.SD15:
            return False

        print('[SD1.5] Compatibility overrides applied.')


        if async_task.refiner_model_name != 'None':
            ref_path = get_file_from_folder_list(async_task.refiner_model_name, modules.config.paths_checkpoints)
            ref_fam = mf.detect_family_from_file(ref_path)
            if ref_fam not in (mf.SD15, mf.UNKNOWN):
                print(f'[SD1.5] Refiner is {ref_fam}; only an SD1.5 refiner works with an SD1.5 base. Refiner disabled.')
                async_task.refiner_model_name = 'None'
            else:
                print('[SD1.5] SD1.5 refiner enabled.')

        return True


    def apply_patch_settings(async_task):
        patch_settings[pid] = PatchSettings(
            async_task.sharpness,
            async_task.adm_scaler_end,
            async_task.adm_scaler_positive,
            async_task.adm_scaler_negative,
            async_task.controlnet_softness,
            async_task.adaptive_cfg,
            async_task.type_cfg,
            async_task.rescale_cfg
        )

    def save_and_log(async_task, height, imgs, task, use_expansion, width, loras, persist_image=True) -> list:
        img_paths = []
        for x in imgs:

            d=[]
            if getattr(async_task, 'omost_canvas', None) is not None:
                d.append(('Omost Last Input', 'omost_last_input', async_task.omost_last_input))
                d.append(('Omost Temperature', 'omost_temperature', async_task.omost_temperature))
                d.append(('Omost Top P', 'omost_top_p', async_task.omost_top_p))
                d.append(('Omost Max New Tokens', 'omost_max_new_tokens', async_task.omost_max_new_tokens))
                d.append(('Omost seed', 'omost_seed', async_task.omost_seed))
            else: 
                d.append(('Prompt', 'prompt', task['log_positive_prompt']))


            d.append(('Negative Prompt', 'negative_prompt', task['log_negative_prompt']))
            d.append(('Fooocus V2 Expansion', 'prompt_expansion', task['expansion']))
            d.append(('Styles', 'styles',
                  str(task['styles'] if not use_expansion else [fooocus_expansion] + task['styles'])))
            d.append(('Performance', 'performance', async_task.performance_selection.value))
            d.append(('Steps', 'steps', async_task.steps))
            d.append(('Resolution', 'resolution', str((width, height))))
            d.append(('Guidance Scale', 'guidance_scale', async_task.cfg_scale))
            if async_task.performance_selection.value in ('Extreme Speed', 'Lightning', 'Hyper-SD'):
                d.append(('Fast Guidance', 'fast_guidance', async_task.fast_guidance))            
            d.append(('Sharpness', 'sharpness', async_task.sharpness))
            d.append(('ADM Guidance', 'adm_guidance', str((
                     modules.patch.patch_settings[pid].positive_adm_scale,
                     modules.patch.patch_settings[pid].negative_adm_scale,
                     modules.patch.patch_settings[pid].adm_scaler_end))))
            d.append(('Base Model', 'base_model', async_task.base_model_name))
            d.append(('Refiner Model', 'refiner_model', async_task.refiner_model_name))
            d.append(('Refiner Switch', 'refiner_switch', async_task.refiner_switch))

            if async_task.refiner_model_name != 'None':
                if async_task.overwrite_switch > 0:
                    d.append(('Overwrite Switch', 'overwrite_switch', async_task.overwrite_switch))
                if async_task.refiner_swap_method != flags.refiner_swap_method:
                    d.append(('Refiner Swap Method', 'refiner_swap_method', async_task.refiner_swap_method))
            d.append(('CFG control type', 'type_cfg', modules.patch.patch_settings[pid].type_cfg))

            if modules.patch.patch_settings[pid].type_cfg == 'CFG Mimicking from TSNR':
                d.append(('CFG Mimicking from TSNR', 'adaptive_cfg', modules.patch.patch_settings[pid].adaptive_cfg))
            if modules.patch.patch_settings[pid].type_cfg == 'CFG rescale':
                d.append(('CFG rescale', 'rescale_cfg', modules.patch.patch_settings[pid].rescale_cfg))

            if async_task.clip_skip > 1:
                d.append(('CLIP Skip', 'clip_skip', async_task.clip_skip))
            d.append(('Sampler', 'sampler', async_task.sampler_name))
            d.append(('Scheduler', 'scheduler', async_task.scheduler_name))
            d.append(('VAE', 'vae', async_task.vae_name))
            d.append(('Seed', 'seed', str(task['task_seed'])))

            if async_task.freeu_enabled:
                d.append(('FreeU', 'freeu',
                          str((async_task.freeu_b1, async_task.freeu_b2, async_task.freeu_s1, async_task.freeu_s2))))
            lora_index=0
            for li, item in enumerate(loras):
                if len(item) == 2:
                    n, w = item
                    if n != 'None':
                        d.append((f'LoRA {lora_index + 1}', f'lora_combined_{lora_index + 1}', f'{n} : {w}'))
                        lora_index +=1
            lora_index = 0
            for li, item in enumerate(loras):
                if len(item) == 8:
                    n, w, te, unet, lbw, lbwe, start, stop = item
                    if n != 'None':
                        params_str = format_lora_params(n, w, te, unet, lbw, lbwe, start, stop)
                        d.append((f'Dynamic LoRA {lora_index + 1}', f'lora_dynamic_{lora_index + 1}', params_str))
                        lora_index +=1
            if async_task.face_en_enabled:
                d.append(('FaceEnhancer face model', 'face_model', async_task.face_model))
                d.append(('FaceEnhancer upscale model', 'upscale_model', async_task.upscale_model))
                d.append(('FaceEnhancer upscale scale', 'upscale_scale', async_task.upscale_scale))
                d.append(('FaceEnhancer face detection', 'face_detection', async_task.face_detection))
                d.append(('FaceEnhancer face detection only center', 'face_detection_only_center', async_task.face_detection_only_center))
                d.append(('FaceEnhancer face detection threshold', 'face_detection_threshold', async_task.face_detection_threshold))
            if async_task.filters_enabled:
                _fc = collect_chain([
                    async_task.filters_chain,
                    async_task.filters_save_intermediate,
                    async_task.filters_settings_filter,
                    *async_task.filters_controls,
                ])
                _f_ops = _fc["operations"]
                _f_params = _fc["params"]
                if _f_ops:
                    _f_lines = [" -> ".join(_f_ops)]
                    _f_lines += [
                        f"{_op}; settings: {_f_params.get(_op, {})}"
                        for _op in _f_ops
                    ]
                    d.append(("Filters chain", "filters_chain", "\n".join(_f_lines)))                
                
            metadata_parser = None
            if async_task.save_metadata_to_images:
                metadata_parser = modules.meta_parser.get_metadata_parser(async_task.metadata_scheme)
                metadata_parser.set_data(task['log_positive_prompt'], task['positive'],
                                         task['log_negative_prompt'], task['negative'],
                                         async_task.steps, async_task.base_model_name, async_task.refiner_model_name,
                                         loras, async_task.vae_name)
            d.append(('Metadata Scheme', 'metadata_scheme',
                      async_task.metadata_scheme.value if async_task.save_metadata_to_images else async_task.save_metadata_to_images))
            d.append(('Version', 'version', 'Fooocus ' + fooocus_version.version))
            img_paths.append(log(x, d, metadata_parser, async_task.output_format, task, persist_image,name_prefix=async_task.name_prefix))

        return img_paths
    def apply_sd15_control_hints(async_task, height, width, current_progress):
        for task in async_task.cn_tasks[flags.cn_canny]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.canny_pyramid(cn_img, async_task.canny_low_threshold,
                                                     async_task.canny_high_threshold)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        for task in async_task.cn_tasks[flags.cn_cpds]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.cpds(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        for task in async_task.cn_tasks[flags.cn_pose]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)
            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.pose(cn_img)
                
            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        for task in async_task.cn_tasks[flags.cn_scribble]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.scribble_hed(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)

        for task in async_task.cn_tasks[flags.cn_recolor]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.recolor_intensity(cn_img)
                
            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)


        for task in async_task.cn_tasks[flags.cn_manga]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.lineart_anime(cn_img)
                
            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)

    def apply_control_nets(
        async_task,
        height,
        ip_adapter_face_path,
        ip_adapter_path,
        width,
        current_progress,
    ):
        def apply_ip_adapter_tasks():
            for task in async_task.cn_tasks[flags.cn_ip]:
                cn_img, cn_stop, cn_weight = task
                cn_img = HWC3(cn_img)

                cn_img = resize_image(cn_img,width=224,height=224,resize_mode=0)

                task[0] = ip_adapter.preprocess(
                    cn_img,
                    ip_adapter_path=ip_adapter_path,
                )

                if async_task.debugging_cn_preprocessor:
                    yield_result(
                        async_task,
                        cn_img,
                        current_progress,
                        async_task.black_out_nsfw,
                        do_not_show_finished_images=True,
                    )

            for task in async_task.cn_tasks[flags.cn_ip_face]:
                cn_img, cn_stop, cn_weight = task
                cn_img = HWC3(cn_img)

                if not async_task.skipping_cn_preprocessor:
                    cn_img = extras.face_crop.crop_image(cn_img)

                cn_img = resize_image(cn_img,width=224,height=224,resize_mode=0)

                task[0] = ip_adapter.preprocess(
                    cn_img,
                    ip_adapter_path=ip_adapter_face_path,
                )

                if async_task.debugging_cn_preprocessor:
                    yield_result(
                        async_task,
                        cn_img,
                        current_progress,
                        async_task.black_out_nsfw,
                        do_not_show_finished_images=True,
                    )

            all_ip_tasks = (
                async_task.cn_tasks[flags.cn_ip]
                + async_task.cn_tasks[flags.cn_ip_face]
            )

            if all_ip_tasks:
                pipeline.final_unet = ip_adapter.patch_model(
                    pipeline.final_unet,
                    all_ip_tasks,
                )

        if async_task.is_sd15:
            apply_sd15_control_hints(async_task,height,width,current_progress)
            apply_ip_adapter_tasks()
            return

        for task in async_task.cn_tasks[flags.cn_canny]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(
                HWC3(cn_img),
                width=width,
                height=height,
            )

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.canny_pyramid(
                    cn_img,
                    async_task.canny_low_threshold,
                    async_task.canny_high_threshold,
                )

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)

            if async_task.debugging_cn_preprocessor:
                yield_result(
                    async_task,
                    cn_img,
                    current_progress,
                    async_task.black_out_nsfw,
                    do_not_show_finished_images=True,
                )

        for task in async_task.cn_tasks[flags.cn_pose]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(
                HWC3(cn_img),
                width=width,
                height=height,
            )

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.pose(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)

            if async_task.debugging_cn_preprocessor:
                yield_result(
                    async_task,
                    cn_img,
                    current_progress,
                    async_task.black_out_nsfw,
                    do_not_show_finished_images=True,
                )

        for task in async_task.cn_tasks[flags.cn_manga]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(
                HWC3(cn_img),
                width=width,
                height=height,
            )

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.cpds(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)

            if async_task.debugging_cn_preprocessor:
                yield_result(
                    async_task,
                    cn_img,
                    current_progress,
                    async_task.black_out_nsfw,
                    do_not_show_finished_images=True,
                )

        for task in async_task.cn_tasks[flags.cn_recolor]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(
                HWC3(cn_img),
                width=width,
                height=height,
            )

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.recolor_intensity(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)

            if async_task.debugging_cn_preprocessor:
                yield_result(
                    async_task,
                    cn_img,
                    current_progress,
                    async_task.black_out_nsfw,
                    do_not_show_finished_images=True,
                )

        for task in async_task.cn_tasks[flags.cn_scribble]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(
                HWC3(cn_img),
                width=width,
                height=height,
            )

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.scribble_hed(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)

            if async_task.debugging_cn_preprocessor:
                yield_result(
                    async_task,
                    cn_img,
                    current_progress,
                    async_task.black_out_nsfw,
                    do_not_show_finished_images=True,
                )

        for task in async_task.cn_tasks[flags.cn_cpds]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(
                HWC3(cn_img),
                width=width,
                height=height,
            )

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.cpds(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)

            if async_task.debugging_cn_preprocessor:
                yield_result(
                    async_task,
                    cn_img,
                    current_progress,
                    async_task.black_out_nsfw,
                    do_not_show_finished_images=True,
                )
        apply_ip_adapter_tasks()


    def apply_vary(async_task, uov_method, denoising_strength, uov_input_image, switch, current_progress, advance_progress=False):
        if 'subtle' in uov_method:
            denoising_strength = 0.5
        if 'strong' in uov_method:
            denoising_strength = 0.85
        if async_task.overwrite_vary_strength > 0:
            denoising_strength = async_task.overwrite_vary_strength
        shape_ceil = get_image_shape_ceil(uov_input_image)
        if shape_ceil < 1024:
            print(f'[Vary] Image is resized because it is too small.')
            shape_ceil = 1024
        elif shape_ceil > 2048:
            print(f'[Vary] Image is resized because it is too big.')
            shape_ceil = 2048
        uov_input_image = set_image_shape_ceil(uov_input_image, shape_ceil)
        initial_pixels = core.numpy_to_pytorch(uov_input_image)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE encoding ...')
        candidate_vae, _ = pipeline.get_candidate_vae(
            steps=async_task.steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )
        initial_latent = core.encode_vae(vae=candidate_vae, pixels=initial_pixels)
        B, C, H, W = initial_latent['samples'].shape
        width = W * 8
        height = H * 8
        print(f'Final resolution is {str((width, height))}.')
        return uov_input_image, denoising_strength, initial_latent, width, height, current_progress

    def apply_inpaint(async_task, initial_latent, inpaint_head_model_path, inpaint_image,
                      inpaint_mask, inpaint_parameterized, denoising_strength, inpaint_respective_field, switch,
                      inpaint_disable_initial_latent, current_progress, skip_apply_outpaint=False,
                      advance_progress=False):
        if not skip_apply_outpaint:
            inpaint_image, inpaint_mask = apply_outpaint(async_task, inpaint_image, inpaint_mask)

        inpaint_worker.current_task = inpaint_worker.InpaintWorker(
            image=inpaint_image,
            mask=inpaint_mask,
            use_fill=denoising_strength > 0.99,
            k=inpaint_respective_field,
            uov=async_task.uov_model
        )
        if async_task.debugging_inpaint_preprocessor:
            yield_result(async_task, inpaint_worker.current_task.visualize_mask_processing(), 100,
                         async_task.black_out_nsfw, do_not_show_finished_images=True)
            raise EarlyReturnException

        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE Inpaint encoding ...')
        inpaint_pixel_fill = core.numpy_to_pytorch(inpaint_worker.current_task.interested_fill)
        inpaint_pixel_image = core.numpy_to_pytorch(inpaint_worker.current_task.interested_image)
        inpaint_pixel_mask = core.numpy_to_pytorch(inpaint_worker.current_task.interested_mask)
        candidate_vae, candidate_vae_swap = pipeline.get_candidate_vae(
            steps=async_task.steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )
        latent_inpaint, latent_mask = core.encode_vae_inpaint(
            mask=inpaint_pixel_mask,
            vae=candidate_vae,
            pixels=inpaint_pixel_image)
        latent_swap = None
        if candidate_vae_swap is not None:
            if advance_progress:
                current_progress += 1
            progressbar(async_task, current_progress, 'VAE SD15 encoding ...')
            latent_swap = core.encode_vae(
                vae=candidate_vae_swap,
                pixels=inpaint_pixel_fill)['samples']
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE encoding ...')
        latent_fill = core.encode_vae(
            vae=candidate_vae,
            pixels=inpaint_pixel_fill)['samples']
        inpaint_worker.current_task.load_latent(
            latent_fill=latent_fill,
            latent_mask=latent_mask,
            latent_swap=latent_swap
        )

        if inpaint_parameterized:
            pipeline.final_unet = inpaint_worker.current_task.patch(
                inpaint_head_model_path=inpaint_head_model_path,
                inpaint_latent=latent_inpaint,
                inpaint_latent_mask=latent_mask,
                model=pipeline.final_unet
            )

        if getattr(async_task, 'native_sd15_inpaint', False):
            samples_for_sampling = (
                torch.zeros_like(latent_fill)
                if inpaint_disable_initial_latent
                else latent_fill
            )
            initial_latent = {
                'samples': samples_for_sampling,
                'noise_mask': latent_mask,
                'concat_latent_image': latent_inpaint,
            }
        elif not inpaint_disable_initial_latent:
            initial_latent = {'samples': latent_fill}
        B, C, H, W = latent_fill.shape
        height, width = H * 8, W * 8
        final_height, final_width = inpaint_worker.current_task.image.shape[:2]
        print(f'Final resolution is {str((final_width, final_height))}, latent is {str((width, height))}.')

        return denoising_strength, initial_latent, width, height, current_progress

    def apply_outpaint(async_task, inpaint_image, inpaint_mask):
        if len(async_task.outpaint_selections) > 0:
            H, W, C = inpaint_image.shape
            if 'resolution' in async_task.outpaint_selections:

                new_W = async_task.outpaint_width
                new_H = async_task.outpaint_heighth
                shift_x = async_task.outpaint_shift_width
                shift_y = async_task.outpaint_shift_heighth
                
                pad_left = shift_x
                pad_right = new_W - W - shift_x
                pad_top = shift_y
                pad_bottom = new_H - H - shift_y
                
                inpaint_image = np.pad(inpaint_image,[[pad_top, pad_bottom], [pad_left, pad_right], [0, 0]],mode='edge')

                inpaint_mask = np.pad(inpaint_mask,[[pad_top, pad_bottom], [pad_left, pad_right]],mode='constant',constant_values=255) 

            else:                   
                if 'top' in async_task.outpaint_selections:
                    inpaint_image = np.pad(inpaint_image, [[int(H * 0.3), 0], [0, 0], [0, 0]], mode='edge')
                    inpaint_mask = np.pad(inpaint_mask, [[int(H * 0.3), 0], [0, 0]], mode='constant',
                                        constant_values=255)
                if 'bottom' in async_task.outpaint_selections:
                    inpaint_image = np.pad(inpaint_image, [[0, int(H * 0.3)], [0, 0], [0, 0]], mode='edge')
                    inpaint_mask = np.pad(inpaint_mask, [[0, int(H * 0.3)], [0, 0]], mode='constant',
                                        constant_values=255)

                H, W, C = inpaint_image.shape
                if 'left' in async_task.outpaint_selections:
                    inpaint_image = np.pad(inpaint_image, [[0, 0], [int(W * 0.3), 0], [0, 0]], mode='edge')
                    inpaint_mask = np.pad(inpaint_mask, [[0, 0], [int(W * 0.3), 0]], mode='constant',
                                        constant_values=255)
                if 'right' in async_task.outpaint_selections:
                    inpaint_image = np.pad(inpaint_image, [[0, 0], [0, int(W * 0.3)], [0, 0]], mode='edge')
                    inpaint_mask = np.pad(inpaint_mask, [[0, 0], [0, int(W * 0.3)]], mode='constant',
                                        constant_values=255)

            inpaint_image = np.ascontiguousarray(inpaint_image.copy())
            inpaint_mask = np.ascontiguousarray(inpaint_mask.copy())
            async_task.inpaint_strength = 1.0
            async_task.inpaint_respective_field = 1.0
        return inpaint_image, inpaint_mask

    def apply_upscale(async_task, uov_input_image, uov_method, switch, current_progress, advance_progress=False):
        H, W, C = uov_input_image.shape
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, f'Upscaling image from {str((W, H))} ...')
        uov_input_image = perform_upscale(uov_input_image,async_task.uov_model)
        print(f'Image upscaled.')
        if 'final' in uov_method:
            return True, uov_input_image, None, None, None, None, None, current_progress
        if '1.5x' in uov_method:
            f = 1.5
        elif '2x' in uov_method:
            f = 2.0
        else:
            f = 1.0
        shape_ceil = get_shape_ceil(H * f, W * f)
        if shape_ceil < 1024:
            print(f'[Upscale] Image is resized because it is too small.')
            uov_input_image = set_image_shape_ceil(uov_input_image, 1024)
            shape_ceil = 1024
        else:
            uov_input_image = resample_image(uov_input_image, width=W * f, height=H * f)
        image_is_super_large = shape_ceil > 2800
        if 'fast' in uov_method:
            direct_return = True
        elif image_is_super_large:
            print('Image is too large. Directly returned the SR image. '
                  'Usually directly return SR image at 4K resolution '
                  'yields better results than SDXL diffusion.')
            direct_return = True
        else:
            direct_return = False
        if direct_return:
            return direct_return, uov_input_image, None, None, None, None, None, current_progress

        tiled = True
        denoising_strength = 0.382
        if async_task.overwrite_upscale_strength > 0:
            denoising_strength = async_task.overwrite_upscale_strength
        initial_pixels = core.numpy_to_pytorch(uov_input_image)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE encoding ...')
        candidate_vae, _ = pipeline.get_candidate_vae(
            steps=async_task.steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )
        initial_latent = core.encode_vae(
            vae=candidate_vae,
            pixels=initial_pixels, tiled=True)
        B, C, H, W = initial_latent['samples'].shape
        width = W * 8
        height = H * 8
        print(f'Final resolution is {str((width, height))}.')
        return direct_return, uov_input_image, denoising_strength, initial_latent, tiled, width, height, current_progress

    def apply_overrides(async_task, steps, height, width):
        if async_task.overwrite_step > 0:
            steps = async_task.overwrite_step
        switch = int(round(async_task.steps * async_task.refiner_switch))
        if async_task.overwrite_switch > 0:
            switch = async_task.overwrite_switch
        if async_task.overwrite_width > 0:
            width = async_task.overwrite_width
        if async_task.overwrite_height > 0:
            height = async_task.overwrite_height
        return steps, switch, width, height

    def process_prompt(async_task, prompt, negative_prompt, base_model_additional_loras, image_number, disable_seed_increment, use_expansion, use_style,
                       use_synthetic_refiner, current_progress, advance_progress=False):
        
        if async_task.translate_enabled:
            if async_task.translate_offline:
                # Offline MarianMT translation (modules/translator.py): translates only non-English
                # parts, keeps <lora:>, __wildcards__ and (word:1.2) weights intact. Models are
                # downloaded once into models/translator/ and work without internet afterwards.
                from modules import translator
                progressbar(async_task, current_progress, 'Translating prompts ...')
                prompt, negative_prompt = translator.translate_prompt_pair(prompt, negative_prompt)
            else:
                # Online Google translator (extentions/module_translate.py).
                prompt, negative_prompt = translate(prompt, prompt_neg=negative_prompt, srcTrans=async_task.srcTrans, toTrans=async_task.toTrans)
            async_task.negative_prompt = negative_prompt
            async_task.positive_en = prompt
        
        prompts = remove_empty_str([safe_str(p) for p in prompt.splitlines()], default='')
        negative_prompts = remove_empty_str([safe_str(p) for p in negative_prompt.splitlines()], default='')
        prompt = prompts[0]
        negative_prompt = negative_prompts[0]
        if prompt == '':
            # disable expansion when empty since it is not meaningful and influences image prompt
            use_expansion = False
        extra_positive_prompts = prompts[1:] if len(prompts) > 1 else []
        extra_negative_prompts = negative_prompts[1:] if len(negative_prompts) > 1 else []
        
        
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'Loading models ...')
        lora_filenames = modules.util.remove_performance_lora(modules.config.lora_filenames,
                                                              async_task.performance_selection)
        loras, prompt = parse_lora_references_from_prompt(prompt, async_task.loras,
                                                          modules.config.default_max_lora_number,
                                                          lora_filenames=lora_filenames)

        _extra_positive_prompts = []

        for extra_prompt in extra_positive_prompts:
            loras, extra_prompt = parse_lora_references_from_prompt(
                extra_prompt,
                loras,
                modules.config.default_max_lora_number,
                lora_filenames=lora_filenames,
            )

            if extra_prompt.strip():
                _extra_positive_prompts.append(extra_prompt)

        extra_positive_prompts = _extra_positive_prompts        
        loras += async_task.performance_loras
        loras, ploras, dloras, prompt = parse_extend_loras(prompt, loras, lora_filenames=lora_filenames)
        loras=loras + ploras + dloras
        applied_loras = pipeline.refresh_everything(
            refiner_model_name=async_task.refiner_model_name,
            base_model_name=async_task.base_model_name,
            loras=loras,
            base_model_additional_loras=base_model_additional_loras,
            use_synthetic_refiner=use_synthetic_refiner,
            vae_name=async_task.vae_name
        )
        applied_lora_keys = {str(item) for item in applied_loras}
        loras = [
            item for item in loras
            if str(item) in applied_lora_keys
        ]
        pipeline.set_clip_skip(async_task.clip_skip)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'Processing prompts ...')
        tasks = []
        for i in range(image_number):
            if disable_seed_increment:
                task_seed = async_task.seed % (constants.MAX_SEED + 1)
            else:
                task_seed = (async_task.seed + i) % (constants.MAX_SEED + 1)  # randint is inclusive, % is not

            task_rng = random.Random(task_seed)  # may bind to inpaint noise in the future
            task_prompt = apply_wildcards(prompt, task_rng, i, async_task.read_wildcards_in_order)
            task_prompt = apply_arrays(task_prompt, i)
            task_negative_prompt = apply_wildcards(negative_prompt, task_rng, i, async_task.read_wildcards_in_order)
            task_extra_positive_prompts = [apply_wildcards(pmt, task_rng, i, async_task.read_wildcards_in_order) for pmt
                                           in
                                           extra_positive_prompts]
            task_extra_negative_prompts = [apply_wildcards(pmt, task_rng, i, async_task.read_wildcards_in_order) for pmt
                                           in
                                           extra_negative_prompts]

            positive_basic_workloads = []
            negative_basic_workloads = []

            task_styles = async_task.style_selections.copy()
            if use_style:
                placeholder_replaced = False

                for j, s in enumerate(task_styles):
                    if s == random_style_name:
                        s = get_random_style(task_rng)
                        task_styles[j] = s
                    p, n, style_has_placeholder = apply_style(s, positive=task_prompt)
                    if style_has_placeholder:
                        placeholder_replaced = True
                    positive_basic_workloads = positive_basic_workloads + p
                    negative_basic_workloads = negative_basic_workloads + n

                if not placeholder_replaced:
                    positive_basic_workloads = [task_prompt] + positive_basic_workloads
            else:
                positive_basic_workloads.append(task_prompt)

            negative_basic_workloads.append(task_negative_prompt)  # Always use independent workload for negative.

            positive_basic_workloads = positive_basic_workloads + task_extra_positive_prompts
            negative_basic_workloads = negative_basic_workloads + task_extra_negative_prompts

            positive_basic_workloads = remove_empty_str(positive_basic_workloads, default=task_prompt)
            negative_basic_workloads = remove_empty_str(negative_basic_workloads, default=task_negative_prompt)

            tasks.append(dict(
                task_seed=task_seed,
                task_prompt=task_prompt,
                task_negative_prompt=task_negative_prompt,
                positive=positive_basic_workloads,
                negative=negative_basic_workloads,
                expansion='',
                c=None,
                uc=None,
                positive_top_k=len(positive_basic_workloads),
                negative_top_k=len(negative_basic_workloads),
                log_positive_prompt='\n'.join([task_prompt] + task_extra_positive_prompts),
                log_negative_prompt='\n'.join([task_negative_prompt] + task_extra_negative_prompts),
                styles=task_styles
            ))
        if use_expansion:
            if advance_progress:
                current_progress += 1
            for i, t in enumerate(tasks):

                progressbar(async_task, current_progress, f'Preparing Fooocus text #{i + 1} ...')
                expansion = pipeline.final_expansion(t['task_prompt'], t['task_seed'])
                print(f'[Prompt Expansion] {expansion}')
                t['expansion'] = expansion
                t['positive'] = copy.deepcopy(t['positive']) + [expansion]  # Deep copy.
        if advance_progress:
            current_progress += 1
        for i, t in enumerate(tasks):
            progressbar(async_task, current_progress, f'Encoding positive #{i + 1} ...')
            t['c'] = pipeline.clip_encode(texts=t['positive'], pool_top_k=t['positive_top_k'])
        if advance_progress:
            current_progress += 1
        for i, t in enumerate(tasks):
            if abs(float(async_task.cfg_scale) - 1.0) < 1e-4:
                t['uc'] = pipeline.clone_cond(t['c'])
            else:
                progressbar(async_task, current_progress, f'Encoding negative #{i + 1} ...')
                t['uc'] = pipeline.clip_encode(texts=t['negative'], pool_top_k=t['negative_top_k'])
        return tasks, use_expansion, loras, current_progress

    def apply_freeu(async_task):
        print(f'FreeU is enabled!')
        pipeline.final_unet = core.apply_freeu(
            pipeline.final_unet,
            async_task.freeu_b1,
            async_task.freeu_b2,
            async_task.freeu_s1,
            async_task.freeu_s2
        )

    def patch_discrete(unet, scheduler_name):
        return core.opModelSamplingDiscrete.patch(unet, scheduler_name, False)[0]

    def patch_edm(unet, scheduler_name):
        return core.opModelSamplingContinuousEDM.patch(unet, scheduler_name, 120.0, 0.002)[0]

    def patch_samplers(async_task):
        final_scheduler_name = async_task.scheduler_name

        if async_task.scheduler_name in ['lcm', 'tcd']:
            final_scheduler_name = 'sgm_uniform'
            if pipeline.final_unet is not None:
                pipeline.final_unet = patch_discrete(pipeline.final_unet, async_task.scheduler_name)
            if pipeline.final_refiner_unet is not None:
                pipeline.final_refiner_unet = patch_discrete(pipeline.final_refiner_unet, async_task.scheduler_name)

        elif async_task.scheduler_name == 'edm_playground_v2.5':
            final_scheduler_name = 'karras'
            if pipeline.final_unet is not None:
                pipeline.final_unet = patch_edm(pipeline.final_unet, async_task.scheduler_name)
            if pipeline.final_refiner_unet is not None:
                pipeline.final_refiner_unet = patch_edm(pipeline.final_refiner_unet, async_task.scheduler_name)

        return final_scheduler_name

    def set_hyper_sd_defaults(async_task, current_progress, advance_progress=False):
        print('Enter Hyper-SD mode.')
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'Downloading Hyper-SD components ...')
        if async_task.is_sd15:
            async_task.sampler_name = 'ddim'
            async_task.scheduler_name = 'ddim_uniform'
            async_task.cfg_scale = 0.0
        else:
            hyper_lora_path = modules.config.downloading_sdxl_hyper_sd_lora()
            hyper_lora_weight = 0.8
            async_task.sampler_name = 'dpmpp_sde_gpu'
            async_task.scheduler_name = 'karras'
            async_task.cfg_scale = async_task.fast_guidance
            async_task.performance_loras += [
                (hyper_lora_path, hyper_lora_weight)
            ]

        if async_task.refiner_model_name != 'None':
            print(f'Refiner disabled in Hyper-SD mode.')
        async_task.refiner_model_name = 'None'

        async_task.sharpness = 0.0

        async_task.adaptive_cfg = async_task.fast_guidance if not async_task.is_sd15 else 1.0
        async_task.type_cfg='CFG Mimicking from TSNR'
        async_task.rescale_cfg=0.3
        async_task.refiner_switch = 1.0
        async_task.adm_scaler_positive = 1.0
        async_task.adm_scaler_negative = 1.0
        async_task.adm_scaler_end = 0.0
        return current_progress

    def set_lightning_defaults(async_task, current_progress, advance_progress=False):
        print('Enter Lightning mode.')

        if advance_progress:
            current_progress += 1

        progressbar(async_task, 1, 'Downloading Lightning components ...')

        if async_task.is_sd15:
            async_task.sampler_name = 'tcd'
            async_task.scheduler_name = 'tcd'
            async_task.cfg_scale = 0.0


            async_task.type_cfg = 'Off'
            async_task.adaptive_cfg = 1.0
            async_task.rescale_cfg = 0.0


        else:
            lora_path = modules.config.downloading_sdxl_lightning_lora()
            async_task.sampler_name = 'euler'
            async_task.scheduler_name = 'sgm_uniform'
            async_task.cfg_scale = async_task.fast_guidance
            async_task.adaptive_cfg = async_task.fast_guidance
            async_task.type_cfg = 'CFG Mimicking from TSNR'
            async_task.rescale_cfg = 0.3


            async_task.performance_loras += [(lora_path, 1.0)]
        if async_task.refiner_model_name != 'None':
            print('Refiner disabled in Lightning mode.')

        async_task.refiner_model_name = 'None'
        async_task.sharpness = 0.0
        async_task.refiner_switch = 1.0
        async_task.adm_scaler_positive = 1.0
        async_task.adm_scaler_negative = 1.0
        async_task.adm_scaler_end = 0.0

        return current_progress


    def set_lcm_defaults(async_task, current_progress, advance_progress=False):
        print('Enter LCM mode.')
        if advance_progress:
            current_progress += 1
        progressbar(async_task, 1, 'Downloading LCM components ...')
        if not async_task.is_sd15:
            lcm_lora_path = modules.config.downloading_sdxl_lcm_lora()
            async_task.performance_loras += [(lcm_lora_path, 1.0)]

        if async_task.refiner_model_name != 'None':
            print(f'Refiner disabled in LCM mode.')
        async_task.refiner_model_name = 'None'
        async_task.sampler_name = 'lcm'
        async_task.scheduler_name = 'lcm'
        async_task.sharpness = 0.0
        async_task.cfg_scale = async_task.fast_guidance
        async_task.adaptive_cfg = async_task.fast_guidance
        async_task.type_cfg='CFG Mimicking from TSNR'
        async_task.rescale_cfg=0.3
        async_task.refiner_switch = 1.0
        async_task.adm_scaler_positive = 1.0
        async_task.adm_scaler_negative = 1.0
        async_task.adm_scaler_end = 0.0
        return current_progress
    def apply_image_input(async_task, base_model_additional_loras, clip_vision_path, controlnet_canny_path,
                          controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, 
                          controlnet_manga_path, goals, inpaint_head_model_path, inpaint_image, inpaint_mask,
                          inpaint_parameterized,  ip_adapter_face_path, ip_adapter_path, ip_negative_path,
                          skip_prompt_processing, use_synthetic_refiner):
        if (async_task.current_tab == 'uov' or (
                async_task.current_tab == 'ip' and async_task.mixing_image_prompt_and_vary_upscale)) \
                and async_task.uov_method != flags.disabled.casefold() and async_task.uov_input_image is not None:
            async_task.uov_input_image, skip_prompt_processing, async_task.steps = prepare_upscale(
                async_task, goals, async_task.uov_input_image, async_task.uov_method, async_task.performance_selection,
                async_task.steps, 1, skip_prompt_processing=skip_prompt_processing)
        if (async_task.current_tab == 'inpaint' or (
                async_task.current_tab == 'ip' and async_task.mixing_image_prompt_and_inpaint)) \
                and isinstance(async_task.inpaint_input_image, dict):
            inpaint_image = async_task.inpaint_input_image['image']
            inpaint_mask = async_task.inpaint_input_image['mask'][:, :, 0]

            if async_task.inpaint_advanced_masking_checkbox:
                if isinstance(async_task.inpaint_mask_image_upload, dict):
                    if (isinstance(async_task.inpaint_mask_image_upload['image'], np.ndarray)
                            and isinstance(async_task.inpaint_mask_image_upload['mask'], np.ndarray)
                            and async_task.inpaint_mask_image_upload['image'].ndim == 3):
                        async_task.inpaint_mask_image_upload = np.maximum(
                            async_task.inpaint_mask_image_upload['image'],
                            async_task.inpaint_mask_image_upload['mask'])
                if isinstance(async_task.inpaint_mask_image_upload,
                              np.ndarray) and async_task.inpaint_mask_image_upload.ndim == 3:
                    H, W, C = inpaint_image.shape
                    async_task.inpaint_mask_image_upload = resample_image(async_task.inpaint_mask_image_upload,
                                                                          width=W, height=H)
                    async_task.inpaint_mask_image_upload = np.mean(async_task.inpaint_mask_image_upload, axis=2)
                    async_task.inpaint_mask_image_upload = (async_task.inpaint_mask_image_upload > 127).astype(
                        np.uint8) * 255
                    inpaint_mask = np.maximum(inpaint_mask, async_task.inpaint_mask_image_upload)

            if int(async_task.inpaint_erode_or_dilate) != 0:
                inpaint_mask = erode_or_dilate(inpaint_mask, async_task.inpaint_erode_or_dilate)

            if async_task.invert_mask_checkbox:
                inpaint_mask = 255 - inpaint_mask

            inpaint_image = HWC3(inpaint_image)
            if isinstance(inpaint_image, np.ndarray) and isinstance(inpaint_mask, np.ndarray) \
                    and (np.any(inpaint_mask > 127) or len(async_task.outpaint_selections) > 0):
                modules.config.downloading_upscale_model2(async_task.uov_model)
                if inpaint_parameterized:
                    progressbar(async_task, 1, 'Downloading inpainter ...')
                    inpaint_head_model_path, inpaint_patch_model_path = modules.config.downloading_inpaint_models(
                        async_task.inpaint_engine)
                    base_model_additional_loras += [(inpaint_patch_model_path, 1.0)]
                    print(f'[Inpaint] Current inpaint model is {inpaint_patch_model_path}')
                    if async_task.refiner_model_name == 'None':
                        use_synthetic_refiner = True
                        async_task.refiner_switch = 0.8
                else:
                    inpaint_head_model_path, inpaint_patch_model_path = None, None
                    print(f'[Inpaint] Parameterized inpaint is disabled.')
                if async_task.inpaint_additional_prompt != '':
                    if async_task.prompt == '':
                        async_task.prompt = async_task.inpaint_additional_prompt
                    else:
                        async_task.prompt = async_task.inpaint_additional_prompt + '\n' + async_task.prompt
                goals.append('inpaint')
        if async_task.current_tab == 'ip' or \
                async_task.mixing_image_prompt_and_vary_upscale or \
                async_task.mixing_image_prompt_and_inpaint:
            goals.append('cn')
            progressbar(async_task, 1, 'Downloading control models ...')
            if len(async_task.cn_tasks[flags.cn_canny]) > 0:
                controlnet_canny_path = (
                    modules.config.downloading_controlnet_sd15("canny")
                    if async_task.is_sd15
                    else modules.config.downloading_controlnet_canny()
                )

            if len(async_task.cn_tasks[flags.cn_pose]) > 0:
                controlnet_pose_path = (
                    modules.config.downloading_controlnet_sd15("pose")
                    if async_task.is_sd15
                    else modules.config.downloading_controlnet_pose()
                )

            if len(async_task.cn_tasks[flags.cn_scribble]) > 0:
                controlnet_scribble_path = (
                    modules.config.downloading_controlnet_sd15("scribble")
                    if async_task.is_sd15
                    else modules.config.downloading_controlnet_scribble()
                )
            if len(async_task.cn_tasks[flags.cn_cpds]) > 0:
                controlnet_cpds_path = (
                    modules.config.downloading_controlnet_sd15("cpds")
                    if async_task.is_sd15
                    else modules.config.downloading_controlnet_cpds()
                )
            if len(async_task.cn_tasks[flags.cn_recolor]) > 0:
                controlnet_recolor_path = (
                    modules.config.downloading_controlnet_sd15("recolor")
                    if async_task.is_sd15
                    else modules.config.downloading_controlnet_recolor()
                )

            if len(async_task.cn_tasks[flags.cn_manga]) > 0:
                controlnet_manga_path = (
                    modules.config.downloading_controlnet_sd15("manga")
                    if async_task.is_sd15
                    else modules.config.downloading_controlnet_manga()
                )

            if len(async_task.cn_tasks[flags.cn_ip]) > 0:
                clip_vision_path, ip_negative_path, ip_adapter_path = (
                    modules.config.downloading_ip_adapters(
                        "ip",
                        is_sd15=async_task.is_sd15,
                    )
                )

            if len(async_task.cn_tasks[flags.cn_ip_face]) > 0:
                clip_vision_path, ip_negative_path, ip_adapter_face_path = (
                    modules.config.downloading_ip_adapters(
                        "face",
                        is_sd15=async_task.is_sd15,
                    )
                )

        if async_task.current_tab == 'enhance' and async_task.enhance_input_image is not None:
            goals.append('enhance')
            skip_prompt_processing = True
            async_task.enhance_input_image = HWC3(async_task.enhance_input_image)
        if async_task.current_tab == 'adetail' and async_task.enhance_input_image is not None:
            goals.append('enhance')
            skip_prompt_processing = True

        return base_model_additional_loras, clip_vision_path, controlnet_canny_path, controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path, inpaint_head_model_path, inpaint_image, inpaint_mask, ip_adapter_face_path, ip_adapter_path, ip_negative_path, skip_prompt_processing, use_synthetic_refiner
    def apply_instant_cn(async_task,controlnet_canny_path,controlnet_cpds_path,goals):
        goals.append('cn')
        progressbar(async_task, 1, 'Downloading control models ...')
        if len(async_task.cn_tasks[flags.cn_canny]) > 0:
            controlnet_canny_path = modules.config.downloading_controlnet_canny()
        if len(async_task.cn_tasks[flags.cn_cpds]) > 0:
            controlnet_cpds_path = modules.config.downloading_controlnet_cpds()
        modules.config.download_instantid()

        return controlnet_canny_path, controlnet_cpds_path

    def prepare_upscale(async_task, goals, uov_input_image, uov_method, performance, steps, current_progress,
                        advance_progress=False, skip_prompt_processing=False):
        uov_input_image = HWC3(uov_input_image)
        if 'vary' in uov_method:
            goals.append('vary')
        elif 'upscale' in uov_method:
            goals.append('upscale')
            if 'final' in uov_method:
                skip_prompt_processing = True
                steps = 0
            else:
                steps = performance.steps_uov()

            if advance_progress:
                current_progress += 1
            modules.config.downloading_upscale_model2(async_task.uov_model)
        return uov_input_image, skip_prompt_processing, steps

    def prepare_enhance_prompt(prompt: str, fallback_prompt: str):
        if safe_str(prompt) == '' or len(remove_empty_str([safe_str(p) for p in prompt.splitlines()], default='')) == 0:
            prompt = fallback_prompt

        return prompt

    def stop_processing(async_task, processing_start_time):
        async_task.processing = False
        processing_time = time.perf_counter() - processing_start_time
        print(f'Processing time (total): {processing_time:.2f} seconds')

    def process_enhance(all_steps, async_task, callback, controlnet_canny_path, controlnet_cpds_path, 
                        controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path,
                        controlnet_manga_path,
                        current_progress, current_task_id, denoising_strength, inpaint_disable_initial_latent,
                        inpaint_engine, inpaint_respective_field, inpaint_strength,
                        prompt, negative_prompt, final_scheduler_name, goals, height, img, mask,
                        preparation_steps, steps, switch, tiled, total_count, use_expansion, use_style,
                        use_synthetic_refiner, width, show_intermediate_results=True, persist_image=True):
        base_model_additional_loras = []
        inpaint_head_model_path = None
        inpaint_parameterized = (
            inpaint_engine != 'None'
            and not getattr(async_task, 'native_sd15_inpaint', False)
        )
        initial_latent = None
        prompt = prepare_enhance_prompt(prompt, async_task.prompt)
        negative_prompt = prepare_enhance_prompt(negative_prompt, async_task.negative_prompt)

        if 'vary' in goals:
            img, denoising_strength, initial_latent, width, height, current_progress = apply_vary(
                async_task, async_task.enhance_uov_method, denoising_strength, img, switch, current_progress)
        if 'upscale' in goals:
            direct_return, img, denoising_strength, initial_latent, tiled, width, height, current_progress = apply_upscale(
                async_task, img, async_task.enhance_uov_method, switch, current_progress)
            if direct_return:
                d = [('Final Upscale', 'upscale_fast', async_task.uov_model)]
                if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
                    progressbar(async_task, current_progress, 'Checking for NSFW content ...')
                    img = default_censor(img)
                progressbar(async_task, current_progress, f'Saving image {current_task_id + 1}/{total_count} to system ...')
                uov_image_path = log(img, d, output_format=async_task.output_format, persist_image=persist_image,name_prefix=async_task.name_prefix)
                yield_result(async_task, uov_image_path, current_progress, async_task.black_out_nsfw, False,
                             do_not_show_finished_images=not show_intermediate_results or async_task.disable_intermediate_results)
                return current_progress, img, prompt, negative_prompt

        if 'inpaint' in goals and inpaint_parameterized:
            progressbar(async_task, current_progress, 'Downloading inpainter ...')
            inpaint_head_model_path, inpaint_patch_model_path = modules.config.downloading_inpaint_models(
                inpaint_engine)
            if inpaint_patch_model_path not in base_model_additional_loras:
                base_model_additional_loras += [(inpaint_patch_model_path, 1.0)]
        progressbar(async_task, current_progress, 'Preparing enhance prompts ...')
        # positive and negative conditioning aren't available here anymore, process prompt again
        tasks_enhance, use_expansion, loras, current_progress = process_prompt(
            async_task, prompt, negative_prompt, base_model_additional_loras, 1, True,
            use_expansion, use_style, use_synthetic_refiner, current_progress)
        task_enhance = tasks_enhance[0]
        # TODO could support vary, upscale and CN in the future
        # if 'cn' in goals:
        #     apply_control_nets(async_task, height, ip_adapter_face_path, ip_adapter_path, width)
        if async_task.freeu_enabled:
            apply_freeu(async_task)
        patch_samplers(async_task)
        if 'inpaint' in goals:
            
            denoising_strength, initial_latent, width, height, current_progress = apply_inpaint(
                async_task, None, inpaint_head_model_path, img, mask,
                inpaint_parameterized, inpaint_strength,
                inpaint_respective_field, switch, inpaint_disable_initial_latent,
                current_progress, True)
        imgs, img_paths, current_progress = process_task(all_steps, async_task, callback, controlnet_canny_path,
                                                         controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, 
                                                         controlnet_scribble_path, controlnet_manga_path, current_task_id, denoising_strength,
                                                         final_scheduler_name, goals, initial_latent, steps, switch,
                                                         task_enhance['c'], task_enhance['uc'], task_enhance, loras,
                                                         tiled, use_expansion, width, height, current_progress,
                                                         preparation_steps, total_count, show_intermediate_results,
                                                         persist_image)

        del task_enhance['c'], task_enhance['uc']  # Save memory
        return current_progress, imgs[0], prompt, negative_prompt

    def enhance_upscale(all_steps, async_task, base_progress, callback, controlnet_canny_path, controlnet_cpds_path, 
                        controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path,
                        current_task_id, denoising_strength, done_steps_inpainting, done_steps_upscaling, enhance_steps,
                        prompt, negative_prompt, final_scheduler_name, height, img, preparation_steps, switch, tiled,
                        total_count, use_expansion, use_style, use_synthetic_refiner, width, persist_image=True):
        # reset inpaint worker to prevent tensor size issues and not mix upscale and inpainting
        inpaint_worker.current_task = None

        current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) * (done_steps_upscaling + done_steps_inpainting))
        goals_enhance = []
        img, skip_prompt_processing, steps = prepare_upscale(
            async_task, goals_enhance, img, async_task.enhance_uov_method, async_task.performance_selection,
            enhance_steps, current_progress)
        steps, _, _, _ = apply_overrides(async_task, steps, height, width)
        exception_result = ''
        if len(goals_enhance) > 0:
            try:
                current_progress, img, prompt, negative_prompt = process_enhance(
                    all_steps, async_task, callback, controlnet_canny_path,
                    controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path,
                    controlnet_manga_path,
                    current_progress, current_task_id, denoising_strength, False,
                    'None', 0.0, 0.0, prompt, negative_prompt, final_scheduler_name,
                    goals_enhance, height, img, None, preparation_steps, steps, switch, tiled, total_count,
                    use_expansion, use_style, use_synthetic_refiner, width, persist_image=persist_image)

            except ldm_patched.modules.model_management.InterruptProcessingException:
                if async_task.last_stop == 'skip':
                    print('User skipped')
                    async_task.last_stop = False
                    # also skip all enhance steps for this image, but add the steps to the progress bar
                    if async_task.enhance_uov_processing_order == flags.enhancement_uov_before:
                        done_steps_inpainting += len(async_task.enhance_ctrls) * enhance_steps
                    exception_result = 'continue'
                else:
                    print('User stopped')
                    exception_result = 'break'
            finally:
                done_steps_upscaling += steps
        return current_task_id, done_steps_inpainting, done_steps_upscaling, img, exception_result


    @torch.no_grad()
    @torch.inference_mode()
    def handler(async_task: AsyncTask):
        preparation_start_time = time.perf_counter()
        
        async_task.processing = True

        async_task.outpaint_selections = [o.lower() for o in async_task.outpaint_selections]
        base_model_additional_loras = []
        async_task.uov_method = async_task.uov_method.casefold()
        async_task.enhance_uov_method = async_task.enhance_uov_method.casefold()

        if fooocus_expansion in async_task.style_selections:
            use_expansion = True
            async_task.style_selections.remove(fooocus_expansion)
        else:
            use_expansion = False

        use_style = len(async_task.style_selections) > 0

        if async_task.base_model_name == async_task.refiner_model_name:
            print(f'Refiner disabled because base model and refiner are same.')
            async_task.refiner_model_name = 'None'

        async_task.is_sd15 = apply_sd15_overrides(async_task)

        current_progress = 0
        if async_task.performance_selection == Performance.EXTREME_SPEED:
            set_lcm_defaults(async_task, current_progress, advance_progress=True)
        elif async_task.performance_selection == Performance.LIGHTNING:
            set_lightning_defaults(async_task, current_progress, advance_progress=True)
        elif async_task.performance_selection == Performance.HYPER_SD:
            set_hyper_sd_defaults(async_task, current_progress, advance_progress=True)
        if async_task.type_cfg != 'Off':
            if async_task.type_cfg == 'CFG Mimicking from TSNR':
                print(f'[Parameters] Adaptive CFG = {async_task.adaptive_cfg}')
            else:
                print(f'[Parameters] CFG rescale= {async_task.rescale_cfg}')
        else:
            print(f'[Parameters] CFG control = Disable')        
        print(f'[Parameters] CLIP Skip = {async_task.clip_skip}')
        print(f'[Parameters] Sharpness = {async_task.sharpness}')
        print(f'[Parameters] ControlNet Softness = {async_task.controlnet_softness}')
        print(f'[Parameters] ADM Scale = '
              f'{async_task.adm_scaler_positive} : '
              f'{async_task.adm_scaler_negative} : '
              f'{async_task.adm_scaler_end}')
        print(f'[Parameters] Seed = {async_task.seed}')

        apply_patch_settings(async_task)

        print(f'[Parameters] CFG = {async_task.cfg_scale}')

        initial_latent = None
        denoising_strength = 1.0
        tiled = False

        width, height = async_task.aspect_ratios_selection.replace('×', ' ').split(' ')[:2]
        width, height = int(width), int(height)

        # stable-diffusion.cpp path: для не-SD/SDXL моделей ниже не выполняется ни
        # одной строки нативного движка — полный переход на новый движок сразу
        # после единственной проверки маршрута. Параметры финализируются здесь же
        # (apply_overrides) и передаются в sdcpp_pipeline целиком из async_task.
        if async_task.use_sdcpp:
            from modules import sdcpp_pipeline as _sdcpp_pipeline
            steps, switch, width, height = apply_overrides(async_task, async_task.steps, height, width)
            _sdcpp_pipeline.process_with_sdcpp(
                async_task, steps, switch, width, height, current_progress,
                progressbar=progressbar, save_and_log=save_and_log, yield_result=yield_result)
            return

        skip_prompt_processing = False

        inpaint_worker.current_task = None
        inpaint_parameterized = (
            async_task.inpaint_engine != 'None'
            and not async_task.native_sd15_inpaint
        )
        inpaint_image = None
        inpaint_mask = None
        inpaint_head_model_path = None

        use_synthetic_refiner = False

        controlnet_canny_path = None
        controlnet_cpds_path = None
        controlnet_pose_path = None
        controlnet_recolor_path = None
        controlnet_scribble_path = None
        controlnet_manga_path = None
        clip_vision_path, ip_negative_path, ip_adapter_path, ip_adapter_face_path = None, None, None, None

        goals = []
        tasks = []
        current_progress = 1


        if async_task.input_image_checkbox:
            base_model_additional_loras, clip_vision_path, controlnet_canny_path, controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path, inpaint_head_model_path, inpaint_image, inpaint_mask, ip_adapter_face_path, ip_adapter_path, ip_negative_path, skip_prompt_processing, use_synthetic_refiner = apply_image_input(
                async_task, base_model_additional_loras, clip_vision_path, controlnet_canny_path, controlnet_cpds_path,
                controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path, 
                goals, inpaint_head_model_path, inpaint_image, inpaint_mask, inpaint_parameterized, ip_adapter_face_path,
                ip_adapter_path, ip_negative_path, skip_prompt_processing, use_synthetic_refiner)
        if async_task.enable_instant:
            if not async_task.is_sd15:
                controlnet_canny_path, controlnet_cpds_path = apply_instant_cn(
                    async_task, controlnet_canny_path, controlnet_cpds_path,goals)
            else:
                print ("[InstantID] Basemodel is not SDXL. Process skipped.")
                async_task.enable_instant = False
        # Load or unload CNs
        progressbar(async_task, current_progress, 'Loading control models ...')
        pipeline.refresh_controlnets([controlnet_canny_path, controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path])
        ip_adapter.load_ip_adapter(clip_vision_path, ip_negative_path, ip_adapter_path)
        ip_adapter.load_ip_adapter(clip_vision_path, ip_negative_path, ip_adapter_face_path)

        async_task.steps, switch, width, height = apply_overrides(async_task, async_task.steps, height, width)


        print(f'[Parameters] Sampler = {async_task.sampler_name} - {async_task.scheduler_name}')
        print(f'[Parameters] Steps = {async_task.steps} - {switch}')

        progressbar(async_task, current_progress, 'Initializing ...')

        if (
            getattr(async_task, 'native_sd15_inpaint', False)
            and 'inpaint' not in goals
        ):
            raise ValueError(
                'SD1.5 Inpaint checkpoint requires an input image and mask. '
                'Use Inpaint/Modify mode.'
            )

        loras = async_task.loras
        if not skip_prompt_processing:
            if async_task.enable_obp:
                async_task.prompt,async_task.negative_prompt = ob_prompt.run(async_task.insanitylevel, async_task.subject, async_task.artist, 
                        async_task.imagetype, async_task.prefixprompt,async_task.suffixprompt,async_task.negative_prompt, 
                        async_task.promptcompounderlevel, async_task.ANDtoggle, async_task.silentmode, async_task.prompt, 
                        async_task.antistring,async_task.seperator, async_task.givensubject, async_task.smartsubject, 
                        async_task.giventypeofimage, async_task.imagemodechance, async_task.chosengender, 
                        async_task.chosensubjectsubtypeobject, async_task.chosensubjectsubtypehumanoid, 
                        async_task.chosensubjectsubtypeconcept, async_task.promptvariantinsanitylevel, async_task.givenoutfit, 
                        async_task.autonegativeprompt, async_task.autonegativepromptstrength, async_task.autonegativepromptenhance, 
                        async_task.base_model_obp, async_task.OBP_preset, async_task.amountoffluff, async_task.promptenhancer, 
                        async_task.presetprefix, async_task.presetsuffix)

            tasks, use_expansion, loras, current_progress = process_prompt(async_task, async_task.prompt, async_task.negative_prompt,
                                                         base_model_additional_loras, async_task.image_number,
                                                         async_task.disable_seed_increment, use_expansion, use_style,
                                                         use_synthetic_refiner, current_progress, advance_progress=True)
        if getattr(async_task, 'omost_canvas', None) is not None and not skip_prompt_processing and tasks:
            print(f"\033[92m[Omost] Canvas detected! Overriding standard conditioning...\033[0m")
            try:
                from extentions.omost.cond_builder import all_conds_from_canvas
                
                clip = pipeline.final_clip
                
                pos_results, neg_results, pos_pooler, neg_pooler = all_conds_from_canvas(
                    clip, async_task.omost_canvas, async_task.negative_prompt
                )
                
                for t in tasks:
                    t['c'] = []
                    for cond, mask in pos_results:
                        t['c'].append([cond, {
                            "pooled_output": pos_pooler,
                            "mask": mask,
                            "width": width,
                            "height": height,
                            "crop_w": 0, "crop_h": 0,
                            "target_width": width, "target_height": height,
                        }])
                    
                    t['uc'] = []
                    for cond, mask in neg_results:
                        t['uc'].append([cond, {
                            "pooled_output": neg_pooler,
                            "mask": mask,
                            "width": width,
                            "height": height,
                            "crop_w": 0, "crop_h": 0,
                            "target_width": width, "target_height": height,
                        }])
                    
                    print(f"[Omost] Task conditioned. Positive regions: {len(t['c'])}, Negative regions: {len(t['uc'])}")
            
            except Exception as e: 
                print(f"\033[91m[Omost] ERROR during conditioning: {e}\033[0m")
                import traceback
                traceback.print_exc()
                print("\033[91m[Omost] Falling back to standard prompt conditioning.\033[0m")



        if len(goals) > 0:
            current_progress += 1
            progressbar(async_task, current_progress, 'Image processing ...')
        if async_task.adetailer_checkbox:
            async_task.enhance_ctrls = adetailer.enabler(async_task.enhance_ctrls)            
        should_enhance = async_task.enhance_checkbox and (async_task.enhance_uov_method != flags.disabled.casefold() or len(async_task.enhance_ctrls) > 0)

        if 'vary' in goals:
            async_task.uov_input_image, denoising_strength, initial_latent, width, height, current_progress = apply_vary(
                async_task, async_task.uov_method, denoising_strength, async_task.uov_input_image, switch,
                current_progress)

        if 'upscale' in goals:
            direct_return, async_task.uov_input_image, denoising_strength, initial_latent, tiled, width, height, current_progress = apply_upscale(
                async_task, async_task.uov_input_image, async_task.uov_method, switch, current_progress,
                advance_progress=True)
            if direct_return:
                d = [('Final Upscale', 'upscale_fast', async_task.uov_model)]
                if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
                    progressbar(async_task, 100, 'Checking for NSFW content ...')
                    async_task.uov_input_image = default_censor(async_task.uov_input_image)
                progressbar(async_task, 100, 'Saving image to system ...')
                uov_input_image_path = log(async_task.uov_input_image, d, output_format=async_task.output_format,name_prefix=async_task.name_prefix)
                yield_result(async_task, uov_input_image_path, 100, async_task.black_out_nsfw, False,
                             do_not_show_finished_images=True)
                return

        if 'inpaint' in goals:
            try:
                denoising_strength, initial_latent, width, height, current_progress = apply_inpaint(async_task,
                                                                                                    initial_latent,
                                                                                                    inpaint_head_model_path,
                                                                                                    inpaint_image,
                                                                                                    inpaint_mask,
                                                                                                    inpaint_parameterized,
                                                                                                    async_task.inpaint_strength,
                                                                                                    async_task.inpaint_respective_field,
                                                                                                    switch,
                                                                                                    async_task.inpaint_disable_initial_latent,
                                                                                                    current_progress,
                                                                                                    advance_progress=True)
            except EarlyReturnException:
                return

        if 'cn' in goals:
            apply_control_nets(async_task, height, ip_adapter_face_path, ip_adapter_path, width, current_progress)
            if async_task.debugging_cn_preprocessor:
                return

        if async_task.freeu_enabled:
            apply_freeu(async_task)

        # async_task.steps can have value of uov steps here when upscale has been applied
        steps, _, _, _ = apply_overrides(async_task, async_task.steps, height, width)
 
        images_to_enhance = []

        if 'enhance' in goals:
            async_task.image_number = 1
            images_to_enhance += [async_task.enhance_input_image]
            height, width, _ = async_task.enhance_input_image.shape
            # input image already provided, processing is skipped
            steps = 0
            yield_result(async_task, async_task.enhance_input_image, current_progress, async_task.black_out_nsfw, False,
                         async_task.disable_intermediate_results)

        all_steps = steps * async_task.image_number

        if async_task.enhance_checkbox and async_task.enhance_uov_method != flags.disabled.casefold():
            enhance_upscale_steps = async_task.performance_selection.steps()
            if 'upscale' in async_task.enhance_uov_method:
                if 'final' in async_task.enhance_uov_method:
                    enhance_upscale_steps = 0
                else:
                    enhance_upscale_steps = async_task.performance_selection.steps_uov()
            enhance_upscale_steps, _, _, _ = apply_overrides(async_task, enhance_upscale_steps, height, width)
            enhance_upscale_steps_total = async_task.image_number * enhance_upscale_steps
            all_steps += enhance_upscale_steps_total

        if async_task.enhance_checkbox and len(async_task.enhance_ctrls) != 0:
            enhance_steps, _, _, _ = apply_overrides(async_task, async_task.original_steps, height, width)
            all_steps += async_task.image_number * len(async_task.enhance_ctrls) * enhance_steps

        all_steps = max(all_steps, 1)

        print(f'[Parameters] Denoising Strength = {denoising_strength}')

        if isinstance(initial_latent, dict) and 'samples' in initial_latent:
            log_shape = initial_latent['samples'].shape
        else:
            log_shape = f'Image Space {(height, width)}'

        print(f'[Parameters] Initial Latent shape: {log_shape}')

        preparation_time = time.perf_counter() - preparation_start_time
        print(f'Preparation time: {preparation_time:.2f} seconds')

        final_scheduler_name = patch_samplers(async_task)
        print(f'Using {final_scheduler_name} scheduler.')

        async_task.yields.append(['preview', (current_progress, 'Moving model to GPU ...', None)])

        processing_start_time = time.perf_counter()

        preparation_steps = current_progress
        total_count = async_task.image_number

        def callback(step, x0, x, total_steps, y):
            if step == 0:
                async_task.callback_steps = 0
            async_task.callback_steps += (100 - preparation_steps) / float(all_steps)
            async_task.yields.append(['preview', (
                int(current_progress + async_task.callback_steps),
                f'Sampling step {step + 1}/{total_steps}, image {current_task_id + 1}/{total_count} ...', y)])

        show_intermediate_results = len(tasks) > 1 or async_task.should_enhance
        
        persist_image = not async_task.should_enhance or not async_task.save_final_enhanced_image_only

        for current_task_id, task in enumerate(tasks):
            if async_task.aspect_random==True:
                async_task.aspect_ratios_selection = random.choice(modules.config.available_aspect_ratios_labels[:-1])
                width, height = async_task.aspect_ratios_selection.replace('×', ' ').split(' ')[:2]
                width, height = int(width), int(height)
            progressbar(async_task, current_progress, f'Preparing task {current_task_id + 1}/{async_task.image_number} ...')
            execution_start_time = time.perf_counter()

            try:
                imgs, img_paths, current_progress = process_task(all_steps, async_task, callback, controlnet_canny_path,
                                                                 controlnet_cpds_path, controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path,
                                                                 controlnet_manga_path, current_task_id,
                                                                 denoising_strength, final_scheduler_name, goals,
                                                                 initial_latent, async_task.steps, switch, task['c'],
                                                                 task['uc'], task, loras, tiled, use_expansion, width,
                                                                 height, current_progress, preparation_steps,
                                                                 async_task.image_number, show_intermediate_results,
                                                                 persist_image)

                current_progress = int(preparation_steps + (100 - preparation_steps) / float(all_steps) * async_task.steps * (current_task_id + 1))
                images_to_enhance += imgs

            except ldm_patched.modules.model_management.InterruptProcessingException:
                if async_task.last_stop == 'skip':
                    print('User skipped')
                    async_task.last_stop = False
                    continue
                else:
                    print('User stopped')
                    break

            del task['c'], task['uc']  # Save memory
            execution_time = time.perf_counter() - execution_start_time
            print(f'Generating and saving time: {execution_time:.2f} seconds')

        if not async_task.should_enhance:

            stop_processing(async_task, processing_start_time)
            return
        if async_task.adetailer_checkbox:
            progressbar(async_task, current_progress, 'Processing ADetailer ...')
        else:
            progressbar(async_task, current_progress, 'Processing enhance ...')


        active_enhance_tabs = len(async_task.enhance_ctrls)

        should_process_enhance_uov = async_task.enhance_uov_method != flags.disabled.casefold()
        enhance_uov_before = False
        enhance_uov_after = False
        if should_process_enhance_uov:
            active_enhance_tabs += 1
            enhance_uov_before = async_task.enhance_uov_processing_order == flags.enhancement_uov_before
            enhance_uov_after = async_task.enhance_uov_processing_order == flags.enhancement_uov_after
        total_count = len(images_to_enhance) * active_enhance_tabs
        async_task.images_to_enhance_count = len(images_to_enhance)
        base_progress = current_progress
        current_task_id = -1
        done_steps_upscaling = 0
        done_steps_inpainting = 0
        enhance_steps, _, _, _ = apply_overrides(async_task, async_task.original_steps, height, width)
        exception_result = None
            
        for index, img in enumerate(images_to_enhance):
            async_task.enhance_stats[index] = 0
            enhancement_image_start_time = time.perf_counter()

            last_enhance_prompt = async_task.prompt
            last_enhance_negative_prompt = async_task.negative_prompt

            if enhance_uov_before:
                current_task_id += 1
                persist_image = not async_task.save_final_enhanced_image_only or active_enhance_tabs == 0
                current_task_id, done_steps_inpainting, done_steps_upscaling, img, exception_result = enhance_upscale(
                    all_steps, async_task, base_progress, callback, controlnet_canny_path, controlnet_cpds_path,
                    controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path, controlnet_manga_path,
                    current_task_id, denoising_strength, done_steps_inpainting, done_steps_upscaling, enhance_steps,
                    async_task.prompt, async_task.negative_prompt, final_scheduler_name, height, img, preparation_steps,
                    switch, tiled, total_count, use_expansion, use_style, use_synthetic_refiner, width, persist_image)
                async_task.enhance_stats[index] += 1

                if exception_result == 'continue':
                    continue
                elif exception_result == 'break':
                    break
            if async_task.adetailer_checkbox:
                    from extentions.adetailer.aaaaaa.helper import disable_safe_unpickle
                    adetailer_image_start_time = time.perf_counter()

                # inpaint for all other tabs
                    for n, arg_s in enumerate(async_task.enhance_ctrls):
                        current_task_id += 1
                        current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) * (done_steps_inpainting))
                        progressbar(async_task, current_progress, f'Preparing ADetailer {current_task_id + 1}/{total_count} ...')
                        adetailer_task_start_time = time.perf_counter()
                        is_last_adetailer_for_image = (current_task_id + 1) % active_enhance_tabs == 0
                        persist_image = not async_task.save_final_adetail_image_only or is_last_adetailer_for_image  
                        args = SimpleNamespace(**arg_s)

                        def is_mediapipe_model(args):
                            return args.ad_model.lower().removesuffix('.pt').startswith('mediapipe')
                        is_mediapipe = is_mediapipe_model(args)
                        if is_mediapipe:
                            pred = adetailer.mediapipe_predict(args.ad_model.removesuffix('.pt'), img if isinstance(img, Image.Image) else Image.fromarray(img), args.ad_confidence)
                        else:
                            ad_model = adetailer.download_yola(args.ad_model)
                            with disable_safe_unpickle():
                                pred = adetailer.ultralytics_predict(
                                    ad_model,
                                    image=img if isinstance(img, Image.Image) else Image.fromarray(img),
                                    confidence=args.ad_confidence,
                                    classes=args.ad_model_classes,
                                    device='cpu')

                        masks = adetailer.pred_preprocessing(pred, args, image=img)
                        if len(masks) == 0:
                            print(f'[ADetailer] No detected, skipping')
                            continue
                        aditail_copy = (
                            async_task.base_model_name,
                            async_task.sampler_name,
                            async_task.scheduler_name,
                            async_task.inpaint_strength,
                            async_task.inpaint_respective_field,
                            async_task.inpaint_engine,
                            async_task.cfg_scale,
                            async_task.clip_skip,
                            async_task.inpaint_disable_initial_latent 
                            )
                        if args.ad_use_checkpoint and args.ad_checkpoint != "Use same checkpoint":
                            async_task.base_model_name = args.ad_checkpoint
                        if args.ad_use_sampler:
                            if args.ad_sampler != "Use same sampler":
                                async_task.sampler_name = args.ad_sampler
                            if args.ad_scheduler != "Use same scheduler":
                                async_task.scheduler_name = args.ad_scheduler
                        async_task.inpaint_strength  = args.ad_denoising_strength
                        async_task.inpaint_respective_field  = args.ad_resp_field
                        async_task.inpaint_engine  = args.ad_inpaint_engine
                        if args.ad_use_cfg_scale :
                            async_task.cfg_scale  = args.ad_cfg_scale
                        async_task.inpaint_disable_initial_latent = args.ad_disable_latent
                        if async_task.debugging_adetailer_masks_checkbox or async_task.only_detect:
                            async_task.yields.append(['preview', (current_progress, 'Loading ...', pred.preview)])
                            yield_result(async_task, np.array(pred.preview), current_progress, async_task.black_out_nsfw, False,
                                         async_task.disable_intermediate_results)
                            async_task.enhance_stats[index] += 1

                        if not async_task.only_detect:                    
                            goals_adetail = ['inpaint']
                    
                            adetail_prompt, adetail_negative_prompt = adetailer.prompt_cut(args.ad_prompt,args.ad_negative_prompt,len(masks))
                            for n in range(len(masks)):
                                prompt=adetail_prompt[n]
                                negative=adetail_negative_prompt[n]
                                if re.match(r"^\s*\[SKIP\]\s*$", prompt):
                                    continue
                                prompt = prompt.replace("[PROMPT]", async_task.prompt)
                                negative = negative.replace("[PROMPT]", async_task.negative_prompt+' ')
                                mask_binary = np.array(masks[n])
                                mask_binary = (mask_binary > 0.5).astype(np.uint8) * 255

                                try:
                                    current_progress, img, aadetail_prompt_processed, adetail_negative_prompt_processed = process_enhance(
                                        all_steps, async_task, callback, controlnet_canny_path, controlnet_cpds_path, 
                                        controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path,controlnet_manga_path,
                                        current_progress, current_task_id, denoising_strength, async_task.inpaint_disable_initial_latent,
                                        async_task.inpaint_engine, async_task.inpaint_respective_field, async_task.inpaint_strength,
                                        prompt, negative, final_scheduler_name, goals_adetail, height, np.array(img), mask_binary,
                                        preparation_steps, enhance_steps, switch, tiled, total_count, use_expansion, use_style,
                                        use_synthetic_refiner, width, persist_image=persist_image)
                                    async_task.enhance_stats[index] += 1
                                except ldm_patched.modules.model_management.InterruptProcessingException:
                                    if async_task.last_stop == 'skip':
                                        print('User skipped')
                                        async_task.last_stop = False
                                        continue
                                    else:
                                        print('User stopped')
                                        exception_result = 'break'
                                        break
                                finally:
                                    done_steps_inpainting += enhance_steps

                        async_task.base_model_name, async_task.sampler_name, async_task.scheduler_name,async_task.inpaint_strength,async_task.inpaint_respective_field,async_task.inpaint_engine,async_task.cfg_scale,async_task.clip_skip,async_task.inpaint_disable_initial_latent = aditail_copy
                        adetail_task_time = time.perf_counter() - adetailer_task_start_time
                        print(f'ADetailer time: {adetail_task_time:.2f} seconds')
                    del pred

                    adetail_image_time = time.perf_counter() - adetailer_image_start_time
                    print(f'Adetailer image time: {adetail_image_time:.2f} seconds')

                    if exception_result == 'break':
                        break

            else:
                # inpaint for all other tabs
                for enhance_mask_dino_prompt_text, enhance_prompt, enhance_negative_prompt, enhance_mask_model, enhance_mask_cloth_category, enhance_mask_sam_model, enhance_mask_text_threshold, enhance_mask_box_threshold, enhance_mask_sam_max_detections, enhance_inpaint_disable_initial_latent, enhance_inpaint_engine, enhance_inpaint_strength, enhance_inpaint_respective_field, enhance_inpaint_erode_or_dilate, enhance_mask_invert in async_task.enhance_ctrls:
                    current_task_id += 1
                    current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) * (done_steps_upscaling + done_steps_inpainting))
                    progressbar(async_task, current_progress, f'Preparing enhancement {current_task_id + 1}/{total_count} ...')
                    enhancement_task_start_time = time.perf_counter()
                    is_last_enhance_for_image = (current_task_id + 1) % active_enhance_tabs == 0 and not enhance_uov_after
                    persist_image = not async_task.save_final_enhanced_image_only or is_last_enhance_for_image

                    extras = {}
                    if enhance_mask_model == 'sam':
                        print(f'[Enhance] Searching for "{enhance_mask_dino_prompt_text}"')
                    elif enhance_mask_model == 'u2net_cloth_seg':
                        extras['cloth_category'] = enhance_mask_cloth_category

                    mask, dino_detection_count, sam_detection_count, sam_detection_on_mask_count = generate_mask_from_image(
                        img, mask_model=enhance_mask_model, extras=extras, sam_options=SAMOptions(
                            dino_prompt=enhance_mask_dino_prompt_text,
                            dino_box_threshold=enhance_mask_box_threshold,
                            dino_text_threshold=enhance_mask_text_threshold,
                            dino_erode_or_dilate=async_task.dino_erode_or_dilate,
                            dino_debug=async_task.debugging_dino,
                            max_detections=enhance_mask_sam_max_detections,
                            model_type=enhance_mask_sam_model,
                        ))
                    if len(mask.shape) == 3:
                        mask = mask[:, :, 0]

                    if int(enhance_inpaint_erode_or_dilate) != 0:
                        mask = erode_or_dilate(mask, enhance_inpaint_erode_or_dilate)

                    if enhance_mask_invert:
                        mask = 255 - mask

                    if async_task.debugging_enhance_masks_checkbox:
                        async_task.yields.append(['preview', (current_progress, 'Loading ...', mask)])
                        yield_result(async_task, mask, current_progress, async_task.black_out_nsfw, False,
                                     async_task.disable_intermediate_results)
                        async_task.enhance_stats[index] += 1

                    print(f'[Enhance] {dino_detection_count} boxes detected')
                    print(f'[Enhance] {sam_detection_count} segments detected in boxes')
                    print(f'[Enhance] {sam_detection_on_mask_count} segments applied to mask')

                    if enhance_mask_model == 'sam' and (dino_detection_count == 0 or not async_task.debugging_dino and sam_detection_on_mask_count == 0):
                        print(f'[Enhance] No "{enhance_mask_dino_prompt_text}" detected, skipping')
                        continue

                    goals_enhance = ['inpaint']

                    try:
                        current_progress, img, enhance_prompt_processed, enhance_negative_prompt_processed = process_enhance(
                            all_steps, async_task, callback, controlnet_canny_path, controlnet_cpds_path, 
                            controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path,controlnet_manga_path,
                            current_progress, current_task_id, denoising_strength, enhance_inpaint_disable_initial_latent,
                            enhance_inpaint_engine, enhance_inpaint_respective_field, enhance_inpaint_strength,
                            enhance_prompt, enhance_negative_prompt, final_scheduler_name, goals_enhance, height, img, mask,
                            preparation_steps, enhance_steps, switch, tiled, total_count, use_expansion, use_style,
                            use_synthetic_refiner, width, persist_image=persist_image)
                        async_task.enhance_stats[index] += 1

                        if (should_process_enhance_uov and async_task.enhance_uov_processing_order == flags.enhancement_uov_after
                                and async_task.enhance_uov_prompt_type == flags.enhancement_uov_prompt_type_last_filled):
                            if enhance_prompt_processed != '':
                                last_enhance_prompt = enhance_prompt_processed
                            if enhance_negative_prompt_processed != '':
                                last_enhance_negative_prompt = enhance_negative_prompt_processed

                    except ldm_patched.modules.model_management.InterruptProcessingException:
                        if async_task.last_stop == 'skip':
                            print('User skipped')
                            async_task.last_stop = False
                            continue
                        else:
                            print('User stopped')
                            exception_result = 'break'
                            break
                    finally:
                        done_steps_inpainting += enhance_steps

                    enhancement_task_time = time.perf_counter() - enhancement_task_start_time
                    print(f'Enhancement time: {enhancement_task_time:.2f} seconds')

                if exception_result == 'break':
                    break

            if enhance_uov_after:
                current_task_id += 1
                # last step in enhance, always save
                persist_image = True
                current_task_id, done_steps_inpainting, done_steps_upscaling, img, exception_result = enhance_upscale(
                    all_steps, async_task, base_progress, callback, controlnet_canny_path, controlnet_cpds_path, 
                    controlnet_pose_path, controlnet_recolor_path, controlnet_scribble_path,controlnet_manga_path,
                    current_task_id, denoising_strength, done_steps_inpainting, done_steps_upscaling, enhance_steps,
                    last_enhance_prompt, last_enhance_negative_prompt, final_scheduler_name, height, img,
                    preparation_steps, switch, tiled, total_count, use_expansion, use_style, use_synthetic_refiner,
                    width, persist_image)
                async_task.enhance_stats[index] += 1
                
                if exception_result == 'continue':
                    continue
                elif exception_result == 'break':
                    break

            enhancement_image_time = time.perf_counter() - enhancement_image_start_time
            print(f'Enhancement image time: {enhancement_image_time:.2f} seconds')

        stop_processing(async_task, processing_start_time)
        
        return

    while True:
        time.sleep(0.01)
        
        if len(async_tasks) > 0:
            task = async_tasks.pop(0)

            # Release any IC-Light pipeline still resident from a previous Relight
            # run BEFORE the main generation loads its SDXL models: IC-Light keeps
            # ~2.2 GB of fp16 SD1.5 weights in RAM/VRAM between runs (for fast
            # reuse of the same mode), and the main pipeline needs that budget.
            # Lazy import so the diffusers/rembg deps are only pulled in if the
            # user actually opened the IC-Light tab; no-op when nothing is loaded.
            try:
                from extentions import ic_light
                ic_light.unload_if_loaded()
            except Exception as e:
                print(f'[Fooocus] IC-Light unload hook skipped: {e}')
            try:
                from extentions.caption import gui as caption_gui
                caption_gui.unload_if_loaded()
            except Exception as e:
                print(f'[Fooocus] Caption unload hook skipped: {e}')        
            try:
                handler(task)
                if task.enable_obp:
                    task.iteration_number-=1
                    if task.iteration_number != 0:
                        if task.rnd_iteration:
                            task.seed=random.randint(constants.MIN_SEED, constants.MAX_SEED)
                        async_tasks.insert(0, task)
                        time.sleep(0.01)
                        continue

                if task.generate_image_grid:
                    build_image_wall(task)
                task.yields.append(['finish', task.results])
                pipeline.prepare_text_encoder(async_call=True)
            except:
                traceback.print_exc()
                task.yields.append(['finish', task.results])
            finally:
                if pid in modules.patch.patch_settings:
                    del modules.patch.patch_settings[pid]
    pass


threading.Thread(target=worker, daemon=True).start()

