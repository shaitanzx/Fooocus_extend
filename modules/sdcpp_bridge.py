"""Thin ctypes bindings for libstable-diffusion — the new opaque C API.

Stylistic copy of the ctypes layer of william-murray1204/stable-diffusion-cpp-python,
adapted to the migrated API of leejet/stable-diffusion.cpp (docs/guides/c_api.md,
section "Migration"): opaque `sd_opt_t` with typed setters, `sd_ctx_create` /
`sd_generate_image` / opaque `sd_result_t`, mode enums became strings.

This module has NO parameter policy: `SdCppContext.generate_image(dict)` forwards
exactly the dict it receives. The parameter surface (all engine keys accepted,
minimal set forwarded) lives in modules/sdcpp_pipeline.py.

Conventions:
- Images: numpy HWC uint8 RGB on the Python side, U8 [C, W, H] on the C side.
- A failed setter raises RuntimeError with sd_get_last_error text.
- Callbacks run synchronously on the executing thread and must not raise.
- Cancellation is cooperative: sd_cancel_generation may be called from any thread.
"""

import os
import ctypes
import threading

import numpy as np

from ctypes import (CDLL, POINTER, Structure, byref, c_bool, c_char_p, c_double,
                    c_float, c_int, c_int64, c_size_t, c_uint64, c_void_p)


# ===========================================
# Status codes (sd_status_t) and cancellation
# ===========================================

SD_STATUS_OK = 0
SD_STATUS_INVALID_ARGUMENT = 1
SD_STATUS_UNKNOWN_KEY = 2
SD_STATUS_TYPE_MISMATCH = 3
SD_STATUS_OUT_OF_RANGE = 4
SD_STATUS_UNSUPPORTED = 5
SD_STATUS_OUT_OF_MEMORY = 6
SD_STATUS_LOAD_FAILED = 7
SD_STATUS_GENERATION_FAILED = 8
SD_STATUS_BUSY = 9
SD_STATUS_CANCELLED = 10

SD_STATUS_NAMES = {
    SD_STATUS_INVALID_ARGUMENT: 'INVALID_ARGUMENT',
    SD_STATUS_UNKNOWN_KEY: 'UNKNOWN_KEY',
    SD_STATUS_TYPE_MISMATCH: 'TYPE_MISMATCH',
    SD_STATUS_OUT_OF_RANGE: 'OUT_OF_RANGE',
    SD_STATUS_UNSUPPORTED: 'UNSUPPORTED',
    SD_STATUS_OUT_OF_MEMORY: 'OUT_OF_MEMORY',
    SD_STATUS_LOAD_FAILED: 'LOAD_FAILED',
    SD_STATUS_GENERATION_FAILED: 'GENERATION_FAILED',
    SD_STATUS_BUSY: 'BUSY',
    SD_STATUS_CANCELLED: 'CANCELLED',
}

# enum sd_tensor_type_t
SD_TENSOR_U8 = 1

# enum sd_cancel_mode_t
SD_CANCEL_ALL = 0            # stop as soon as possible
SD_CANCEL_NEW_LATENTS = 1    # finish the current image, skip the rest of the batch
SD_CANCEL_RESET = 2          # clear a pending cancellation request


# ===========================================
# Exact engine string values (docs/guides/sampling.md — case-sensitive)
# ===========================================

SAMPLE_METHODS = (
    'euler', 'euler_a', 'heun', 'dpm2', 'dpm++2s_a', 'dpm++2m', 'dpm++2mv2',
    'ipndm', 'ipndm_v', 'lcm', 'ddim_trailing', 'tcd', 'res_multistep', 'res_2s',
    'er_sde', 'euler_cfg_pp', 'euler_a_cfg_pp', 'euler_ge', 'dpm++2m_sde',
    'dpm++2m_sde_bt', 'lms',
)
SCHEDULERS = (
    'discrete', 'karras', 'exponential', 'ays', 'gits', 'sgm_uniform', 'simple',
    'smoothstep', 'kl_optimal', 'lcm', 'bong_tangent', 'ltx2', 'logit_normal',
    'flux2', 'flux', 'beta', 'llada_image',
)
PREVIEW_MODES = ('none', 'proj', 'tae', 'vae')
RNG_TYPES = ('std_default', 'cuda', 'cpu', 'auto')
PREDICTIONS = ('auto', 'eps', 'v', 'edm_v', 'flow', 'flux_flow')
LORA_APPLY_MODES = ('auto', 'merge', 'forward')
CACHE_MODES = ('disabled', 'easycache', 'ucache', 'dbcache', 'taylorseer',
               'cache_dit', 'spectrum')


# ===========================================
# Structures (mirror of include/stable-diffusion.h)
# ===========================================

class SdProgressFrames(Structure):
    # typedef struct { int frame_count; const sd_tensor_t* const* frames; } sd_progress_frames_t;
    _fields_ = [("frame_count", c_int),
                ("frames", POINTER(c_void_p))]


class SdSamplingProgress(Structure):
    # typedef struct { int sample_pass; float step_seconds;
    #                  sd_progress_frames_t denoised; sd_progress_frames_t noisy; } sd_sampling_progress_t;
    _fields_ = [("sample_pass", c_int),
                ("step_seconds", c_float),
                ("denoised", SdProgressFrames),
                ("noisy", SdProgressFrames)]


class SdGenerationProgress(Structure):
    # typedef struct { const char* stage; const char* detail; const char* unit;
    #                  int64_t completed; int64_t total; const void* stage_data; } sd_generation_progress_t;
    _fields_ = [("stage", c_char_p),
                ("detail", c_char_p),
                ("unit", c_char_p),
                ("completed", c_int64),
                ("total", c_int64),
                ("stage_data", c_void_p)]


class SdPreviewOptions(Structure):
    # typedef struct { const char* mode; int interval; bool denoised; bool noisy; } sd_preview_options_t;
    _fields_ = [("mode", c_char_p),
                ("interval", c_int),
                ("denoised", c_bool),
                ("noisy", c_bool)]


class SdProgressOptions(Structure):
    # typedef struct { bool console_progress; sd_preview_options_t preview; } sd_progress_options_t;
    _fields_ = [("console_progress", c_bool),
                ("preview", SdPreviewOptions)]


class SdLora(Structure):
    # typedef struct { bool is_high_noise; float multiplier; const char* path; } sd_lora_t;
    # The engine copies the path on sd_opt_set_loras, so a temporary c_char_p is safe.
    _fields_ = [("is_high_noise", c_bool),
                ("multiplier", c_float),
                ("path", c_char_p)]


# enum sd_log_level_t
SD_LOG_DEBUG = 0
SD_LOG_VERBOSE = 1
SD_LOG_INFO = 2
SD_LOG_WARN = 3
SD_LOG_ERROR = 4

_LOG_LEVEL_NAMES = {0: 'DEBUG', 1: 'VERBOSE', 2: 'INFO', 3: 'WARN', 4: 'ERROR'}
_MIN_LOG_LEVEL = int(os.environ.get('SDCPP_LOG_LEVEL', SD_LOG_INFO))

# typedef void (*sd_log_cb_t)(enum sd_log_level_t level, const char* text, void* data);
LogCallbackType = ctypes.CFUNCTYPE(None, ctypes.c_int, c_char_p, c_void_p)

# typedef void (*sd_generation_progress_cb_t)(const sd_generation_progress_t* progress, void* data);
ProgressCallbackType = ctypes.CFUNCTYPE(None, POINTER(SdGenerationProgress), c_void_p)


def _engine_log_trampoline(level, text_ptr, _userdata):
    try:
        if level < _MIN_LOG_LEVEL:
            return
        text = text_ptr.decode('utf-8', 'replace') if text_ptr else ''
        print(f'[SDCPP] {_LOG_LEVEL_NAMES.get(level, level)}: {text}')
    except Exception:
        pass  # callbacks must not throw


# ===========================================
# Tensor conversion helpers
# ===========================================

def _np_to_tensor(lib, arr, label='tensor'):
    """numpy HWC uint8 RGB → sd_tensor_t U8 [C, W, H].

    Engine memory layout is pixel-interleaved HWC (docs/guides/c_api.md:
    'Channels are interleaved', 'NumPy shape is the reverse of sd_tensor
    shape' — [C, W, H] reversed is [H, W, C])."""
    arr = np.ascontiguousarray(arr)
    c, w, h = arr.shape[2], arr.shape[1], arr.shape[0]
    shape = (c_int64 * 3)(c, w, h)
    ptr = arr.ctypes.data_as(c_void_p)
    t = lib.sd_tensor_create(SD_TENSOR_U8, 3, shape, ptr, c_size_t(arr.size))
    print(f'[SDCPP] {label} np->tensor: np(HWC)={arr.shape} -> '
          f'sd_dims=[C={c},W={w},H={h}] bytes={arr.nbytes}')
    return t


def _tensor_to_np(lib, tensor, label='tensor'):
    """sd_tensor_t U8 [C, W, H] → numpy HWC uint8 RGB (copy).

    Dims: 0 = channels, 1 = width, 2 = height; memory is pixel-interleaved
    HWC (channels fastest) — so the buffer reshapes DIRECTLY to (h, w, c)."""
    c = lib.sd_tensor_dim(tensor, 0)
    w = lib.sd_tensor_dim(tensor, 1)
    h = lib.sd_tensor_dim(tensor, 2)
    size = lib.sd_tensor_byte_size(tensor)
    data = lib.sd_tensor_data(tensor)
    raw = ctypes.string_at(data, size)
    out = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, c).copy()
    expected = c * w * h
    print(f'[SDCPP] {label} tensor->np: sd_dims=[C={c},W={w},H={h}] bytes={size} '
          f'(expected {expected}) head=[{raw[:12].hex(" ")}] -> np(HWC)={out.shape}')
    if size != expected:
        print(f'[SDCPP] {label} tensor->np: WARNING byte size mismatch '
              f'({size} != {expected}) — layout/padding issue?')
    return out


# ===========================================
# Library loader
# ===========================================

def load_library(dll_path):
    """CDLL the engine library (backend registration is done separately —
    see _LibraryCache._register_engine_backends)."""
    dll_dir = os.path.abspath(os.path.dirname(dll_path))
    if os.name == 'nt':
        try:
            os.add_dll_directory(dll_dir)
        except Exception:
            pass
        return CDLL(dll_path, winmode=0)
    return CDLL(dll_path)


def _cpu_variant_score(path):
    """ggml CPU ISA variants export ggml_backend_score; higher wins."""
    try:
        handle = CDLL(path)
        score_fn = handle.ggml_backend_score
        score_fn.restype = c_size_t
        score_fn.argtypes = []
        return int(score_fn())
    except (OSError, AttributeError):
        return -1


def _register_engine_backends(dll_dir):
    """Explicitly register ggml backend modules via ggml_backend_load(path).

    sd-cli finds the backend .so/.dll files because they sit next to the
    EXECUTABLE; inside Python ggml's default scan (executable dir + CWD +
    GGML_BACKEND_PATH as a single FILE — a directory there gives
    'cannot read file data: Is a directory') finds nothing, so the engine
    reports 'No devices found!' and dies on the CPU fallback (Colab,
    build 400a530, while sd-cli on the same build worked). We register the
    backends ourselves the same way ggml does; CPU ISA variants are scored
    by the exported ggml_backend_score symbol and only the best one loads."""
    prefix = 'libggml-' if os.name != 'nt' else 'ggml-'
    ext = '.so' if os.name != 'nt' else '.dll'

    core = None
    for core_name in (('libggml.so', 'libggml-base.so') if os.name != 'nt'
                      else ('ggml.dll', 'ggml-base.dll')):
        try:
            core = CDLL(os.path.join(dll_dir, core_name))
            break
        except OSError:
            continue
    if core is None:
        print('[SDCPP] WARN: ggml core library not found — backend registration skipped.')
        return
    try:
        ggml_backend_load = core.ggml_backend_load
    except AttributeError:
        print('[SDCPP] WARN: ggml_backend_load is not exported — backend registration skipped.')
        return
    ggml_backend_load.argtypes = [c_char_p]
    ggml_backend_load.restype = c_void_p

    backends, cpu_variants = [], []
    try:
        names = sorted(os.listdir(dll_dir))
    except OSError as e:
        print(f'[SDCPP] WARN: cannot list {dll_dir}: {e}')
        return
    for name in names:
        if not (name.startswith(prefix) and name.endswith(ext)):
            continue
        stem = name[len(prefix):-len(ext)]
        if stem.startswith('base'):
            continue  # core library, not a backend
        path = os.path.join(dll_dir, name)
        if stem.startswith('cpu-'):
            cpu_variants.append((path, _cpu_variant_score(path)))
        else:
            backends.append(path)
    if cpu_variants:
        best = max(cpu_variants, key=lambda item: item[1])
        backends.append(best[0])
        for path, score in cpu_variants:
            if path != best[0]:
                print(f'[SDCPP] INFO: CPU variant {os.path.basename(path)} '
                      f'score={score} — skipped (best: {os.path.basename(best[0])}).')

    for path in backends:
        reg = ggml_backend_load(path.encode())
        if not reg:
            print(f'[SDCPP] WARN: ggml backend failed to load: {path}')


def _declare_prototypes(lib):
    """argtypes/restype for every function we call (C prototypes in comments)."""

    # SD_API const char* sd_version(void);
    lib.sd_version.restype = c_char_p
    # SD_API const char* sd_commit(void);
    lib.sd_commit.restype = c_char_p
    # SD_API const char* sd_get_last_error(void);
    lib.sd_get_last_error.restype = c_char_p
    # SD_API const char* sd_get_system_info(void);
    lib.sd_get_system_info.restype = c_char_p
    # SD_API const char* sd_get_model_version_name(const sd_ctx_t* sd_ctx);
    lib.sd_get_model_version_name.argtypes = [c_void_p]
    lib.sd_get_model_version_name.restype = c_char_p

    # SD_API sd_ctx_opt_t* sd_ctx_opt_create(void);
    lib.sd_ctx_opt_create.restype = c_void_p
    # SD_API sd_img_gen_opt_t* sd_img_gen_opt_create(void);
    lib.sd_img_gen_opt_create.restype = c_void_p
    # SD_API void sd_opt_free(sd_opt_t* params);
    lib.sd_opt_free.argtypes = [c_void_p]
    lib.sd_opt_free.restype = None

    for name, value_type in (
            ('sd_opt_set_bool', c_bool),
            ('sd_opt_set_int', c_int64),
            ('sd_opt_set_float', c_double),
            ('sd_opt_set_string', c_char_p)):
        fn = getattr(lib, name)
        fn.argtypes = [c_void_p, c_char_p, value_type]
        fn.restype = c_int

    # SD_API sd_status_t sd_opt_set_tensor(sd_opt_t*, const char*, const sd_tensor_t*);
    lib.sd_opt_set_tensor.argtypes = [c_void_p, c_char_p, c_void_p]
    lib.sd_opt_set_tensor.restype = c_int
    # SD_API sd_status_t sd_opt_set_tensors(sd_opt_t*, const char*, const sd_tensor_t* const*, size_t);
    lib.sd_opt_set_tensors.argtypes = [c_void_p, c_char_p, POINTER(c_void_p), c_size_t]
    lib.sd_opt_set_tensors.restype = c_int
    # SD_API sd_status_t sd_opt_set_floats(sd_opt_t*, const char*, const float*, size_t);
    lib.sd_opt_set_floats.argtypes = [c_void_p, c_char_p, POINTER(c_float), c_size_t]
    lib.sd_opt_set_floats.restype = c_int
    # SD_API sd_status_t sd_opt_set_loras(sd_opt_t*, const char*, const sd_lora_t*, size_t);
    lib.sd_opt_set_loras.argtypes = [c_void_p, c_char_p, POINTER(SdLora), c_size_t]
    lib.sd_opt_set_loras.restype = c_int
    # SD_API sd_status_t sd_opt_unset(sd_opt_t* params, const char* key);
    lib.sd_opt_unset.argtypes = [c_void_p, c_char_p]
    lib.sd_opt_unset.restype = c_int

    # SD_API sd_status_t sd_ctx_create(const sd_ctx_opt_t* params, sd_ctx_t** ctx_out);
    lib.sd_ctx_create.argtypes = [c_void_p, POINTER(c_void_p)]
    lib.sd_ctx_create.restype = c_int
    # SD_API void sd_ctx_free(sd_ctx_t* ctx);
    lib.sd_ctx_free.argtypes = [c_void_p]
    lib.sd_ctx_free.restype = None
    # SD_API sd_status_t sd_ctx_set_model_options(sd_ctx_t* ctx, const sd_ctx_opt_t* params);
    lib.sd_ctx_set_model_options.argtypes = [c_void_p, c_void_p]
    lib.sd_ctx_set_model_options.restype = c_int
    # SD_API sd_status_t sd_ctx_preload_models(sd_ctx_t* ctx);
    lib.sd_ctx_preload_models.argtypes = [c_void_p]
    lib.sd_ctx_preload_models.restype = c_int
    # SD_API bool sd_ctx_supports_image_generation(const sd_ctx_t* sd_ctx);
    lib.sd_ctx_supports_image_generation.argtypes = [c_void_p]
    lib.sd_ctx_supports_image_generation.restype = c_bool

    # SD_API sd_status_t sd_generate_image(sd_ctx_t*, const sd_img_gen_opt_t*, sd_result_t**);
    lib.sd_generate_image.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
    lib.sd_generate_image.restype = c_int
    # SD_API void sd_cancel_generation(sd_ctx_t* sd_ctx, enum sd_cancel_mode_t mode);
    lib.sd_cancel_generation.argtypes = [c_void_p, c_int]
    lib.sd_cancel_generation.restype = None

    # SD_API sd_status_t sd_ctx_set_progress_callback(sd_ctx_t*, sd_generation_progress_cb_t,
    #                                                 void* userdata, const sd_progress_options_t*);
    lib.sd_ctx_set_progress_callback.argtypes = [c_void_p, ProgressCallbackType,
                                                 c_void_p, POINTER(SdProgressOptions)]
    lib.sd_ctx_set_progress_callback.restype = c_int

    # SD_API void sd_set_log_callback(sd_log_cb_t sd_log_cb, void* data, bool use_output_thread);
    lib.sd_set_log_callback.argtypes = [LogCallbackType, c_void_p, c_bool]
    lib.sd_set_log_callback.restype = None

    # Results
    # SD_API size_t sd_result_get_image_count(const sd_result_t* result);
    lib.sd_result_get_image_count.argtypes = [c_void_p]
    lib.sd_result_get_image_count.restype = c_size_t
    # SD_API const sd_tensor_t* sd_result_get_image(const sd_result_t* result, size_t index);
    lib.sd_result_get_image.argtypes = [c_void_p, c_size_t]
    lib.sd_result_get_image.restype = c_void_p
    # SD_API const char* sd_result_get_generation_info(const sd_result_t* result, size_t index);
    lib.sd_result_get_generation_info.argtypes = [c_void_p, c_size_t]
    lib.sd_result_get_generation_info.restype = c_char_p
    # SD_API void sd_result_free(sd_result_t* result);
    lib.sd_result_free.argtypes = [c_void_p]
    lib.sd_result_free.restype = None

    # Tensors
    # SD_API sd_tensor_t* sd_tensor_create(sd_tensor_type_t, size_t, const int64_t*, const void*, size_t);
    lib.sd_tensor_create.argtypes = [c_int, c_size_t, POINTER(c_int64), c_void_p, c_size_t]
    lib.sd_tensor_create.restype = c_void_p
    # SD_API void sd_tensor_free(sd_tensor_t* tensor);
    lib.sd_tensor_free.argtypes = [c_void_p]
    lib.sd_tensor_free.restype = None
    # SD_API sd_tensor_t* sd_tensor_retain(const sd_tensor_t* tensor);
    lib.sd_tensor_retain.argtypes = [c_void_p]
    lib.sd_tensor_retain.restype = c_void_p
    # SD_API int64_t sd_tensor_dim(const sd_tensor_t* tensor, size_t axis);
    lib.sd_tensor_dim.argtypes = [c_void_p, c_size_t]
    lib.sd_tensor_dim.restype = c_int64
    # SD_API size_t sd_tensor_byte_size(const sd_tensor_t* tensor);
    lib.sd_tensor_byte_size.argtypes = [c_void_p]
    lib.sd_tensor_byte_size.restype = c_size_t
    # SD_API const void* sd_tensor_data(const sd_tensor_t* tensor);
    lib.sd_tensor_data.argtypes = [c_void_p]
    lib.sd_tensor_data.restype = c_void_p


# ===========================================
# Options (opaque sd_opt_t)
# ===========================================

class SdOptions:
    """Opaque sd_opt_t with typed setters. Chainable; raises on status errors."""

    def __init__(self, lib, create_function):
        self.lib = lib
        self.ptr = create_function()

    def _check(self, status):
        if status != SD_STATUS_OK:
            name = SD_STATUS_NAMES.get(status, str(status))
            raise RuntimeError(f'sd_opt_set failed ({name}): {self.lib.sd_get_last_error()}')
        return self

    def set_bool(self, key, value):
        return self._check(self.lib.sd_opt_set_bool(self.ptr, key.encode(), c_bool(value)))

    def set_int(self, key, value):
        return self._check(self.lib.sd_opt_set_int(self.ptr, key.encode(), c_int64(int(value))))

    def set_float(self, key, value):
        return self._check(self.lib.sd_opt_set_float(self.ptr, key.encode(), c_double(float(value))))

    def set_string(self, key, value):
        return self._check(self.lib.sd_opt_set_string(self.ptr, key.encode(), str(value).encode()))

    def set_tensor(self, key, np_array):
        t = _np_to_tensor(self.lib, np_array)
        try:
            # The option retains the tensor after a successful setter; free ours regardless.
            return self._check(self.lib.sd_opt_set_tensor(self.ptr, key.encode(), t))
        finally:
            self.lib.sd_tensor_free(t)

    def set_tensors(self, key, np_arrays):
        tensors = []
        for arr in np_arrays:
            arr = np.ascontiguousarray(arr.transpose(2, 1, 0))
            c, w, h = arr.shape
            shape = (c_int64 * 3)(c, w, h)
            tensors.append(self.lib.sd_tensor_create(
                SD_TENSOR_U8, 3, shape, arr.ctypes.data_as(c_void_p), c_size_t(arr.size)))
        try:
            arr_t = (c_void_p * len(tensors))(*tensors)
            return self._check(self.lib.sd_opt_set_tensors(self.ptr, key.encode(), arr_t, len(tensors)))
        finally:
            for t in tensors:
                self.lib.sd_tensor_free(t)

    def set_floats(self, key, values):
        """list of floats → sd_opt_set_floats (sample.sigmas, hires.sigmas)."""
        arr = (c_float * len(values))(*[float(v) for v in values])
        return self._check(self.lib.sd_opt_set_floats(self.ptr, key.encode(), arr, len(values)))

    def set_loras(self, key, items):
        """items: [(full_path, multiplier), ...] → sd_lora_t (is_high_noise=False)."""
        structs = [SdLora(c_bool(False), c_float(float(mult)), str(path).encode())
                   for path, mult in items]
        arr = (SdLora * len(structs))(*structs)
        return self._check(self.lib.sd_opt_set_loras(self.ptr, key.encode(), arr, len(structs)))

    def free(self):
        if self.ptr:
            self.lib.sd_opt_free(self.ptr)
            self.ptr = None


def set_option(opt, key, value):
    """Dispatch one key/value pair to the typed setter by the Python type.

    bool → bool, int → int, float → float, numpy array → tensor,
    list of (path, multiplier) → loras ('loras' key), list of numbers → floats
    (sample.sigmas / hires.sigmas), everything else → string.
    None means "leave the engine default" (the key is not set)."""
    if value is None:
        return
    if isinstance(value, bool):
        opt.set_bool(key, value)
    elif isinstance(value, int):
        opt.set_int(key, value)
    elif isinstance(value, float):
        opt.set_float(key, value)
    elif isinstance(value, np.ndarray):
        opt.set_tensor(key, value)
    elif isinstance(value, (list, tuple)):
        if key == 'loras':
            opt.set_loras(key, list(value))
        elif value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            opt.set_floats(key, value)
        else:
            raise ValueError(f'Cannot convert {key!r} value {value!r} to an engine option '
                             '(expected a list of numbers or lora (path, multiplier) pairs)')
    else:
        opt.set_string(key, str(value))


# ===========================================
# Context (opaque sd_ctx_t)
# ===========================================

class SdCppContext:
    """One loaded model. Recreate (or set_model_options) to switch models."""

    def __init__(self, lib, ctx_options):
        self.lib = lib
        self.ctx = None
        self._progress_ref = None
        opt = SdOptions(lib, lib.sd_ctx_opt_create)
        try:
            for key, value in ctx_options.items():
                set_option(opt, key, value)
            ctx = c_void_p()
            status = self.lib.sd_ctx_create(opt.ptr, byref(ctx))
            if status != SD_STATUS_OK:
                name = SD_STATUS_NAMES.get(status, str(status))
                raise RuntimeError(f'sd_ctx_create failed ({name}): {self.lib.sd_get_last_error()}')
            self.ctx = ctx
        finally:
            opt.free()

    # --- progress / preview ---

    def set_progress_callback(self, progress_cb, preview_mode='proj', preview_interval=1,
                              preview_denoised=True):
        """Register (or replace) the progress callback while idle.

        progress_cb(stage, completed, total, sample_pass, image_or_None).
        Pass progress_cb=None to clear the registration (restores console progress)."""

        def trampoline(prog_ptr, _userdata):
            try:
                p = prog_ptr.contents
                stage = p.stage.decode('utf-8', 'replace') if p.stage else ''
                img = None
                sample_pass = 0
                if stage == 'sampling' and p.stage_data:
                    sp = ctypes.cast(p.stage_data, POINTER(SdSamplingProgress)).contents
                    sample_pass = int(sp.sample_pass)
                    frames = sp.denoised if sp.denoised.frame_count > 0 else sp.noisy
                    if frames.frame_count > 0:
                        img = _tensor_to_np(self.lib, frames.frames[0], label='preview')
                progress_cb(stage, int(p.completed), int(p.total), sample_pass, img)
            except Exception as e:  # callbacks must not throw
                print(f'[SDCPP] progress callback error: {e}')

        if progress_cb is None:
            self._progress_ref = None
            status = self.lib.sd_ctx_set_progress_callback(self.ctx, ProgressCallbackType(), None, None)
        else:
            self._progress_ref = ProgressCallbackType(trampoline)
            opts = SdProgressOptions()
            opts.console_progress = False
            opts.preview.mode = None if preview_mode in (None, 'none') else preview_mode.encode()
            opts.preview.interval = int(preview_interval)
            opts.preview.denoised = bool(preview_denoised)
            opts.preview.noisy = False
            status = self.lib.sd_ctx_set_progress_callback(self.ctx, self._progress_ref,
                                                           None, byref(opts))
        if status != SD_STATUS_OK:
            name = SD_STATUS_NAMES.get(status, str(status))
            print(f'[SDCPP] progress registration failed ({name}): {self.lib.sd_get_last_error()}')

    # --- generation ---

    def generate_image(self, img_options, cancel_check=None):
        """Run one generation. Returns (images: list[np HWC], infos: list[str|None]).

        `cancel_check` is polled by a watchdog thread; when it returns True the
        generation is cancelled cooperatively (SD_CANCEL_ALL) and ([], []) returns."""
        opt = SdOptions(self.lib, self.lib.sd_img_gen_opt_create)
        try:
            for key, value in img_options.items():
                set_option(opt, key, value)
        except Exception:
            opt.free()
            raise

        stop_event = threading.Event()
        watchdog = None
        if cancel_check is not None:
            def _watchdog():
                while not stop_event.wait(0.2):
                    try:
                        if cancel_check():
                            self.lib.sd_cancel_generation(self.ctx, SD_CANCEL_ALL)
                            return
                    except Exception:
                        return
            watchdog = threading.Thread(target=_watchdog, daemon=True)
            watchdog.start()

        result = c_void_p()
        try:
            status = self.lib.sd_generate_image(self.ctx, opt.ptr, byref(result))
        finally:
            if watchdog is not None:
                stop_event.set()
                watchdog.join(timeout=2)
            opt.free()

        if status == SD_STATUS_CANCELLED:
            return [], []
        if status != SD_STATUS_OK:
            name = SD_STATUS_NAMES.get(status, str(status))
            last = self.lib.sd_get_last_error()
            last = last.decode('utf-8', 'replace') if last else '?'
            raise RuntimeError(f'sd_generate_image failed ({name}): {last} '
                               f'[engine {get_version()} ({get_commit()})]')
        if not result.value:
            return [], []

        images, infos = [], []
        try:
            for i in range(self.lib.sd_result_get_image_count(result)):
                images.append(_tensor_to_np(self.lib, self.lib.sd_result_get_image(result, i),
                                            label='result'))
                info = self.lib.sd_result_get_generation_info(result, i)
                infos.append(info.decode('utf-8', 'replace') if info else None)
        finally:
            self.lib.sd_result_free(result)
        return images, infos

    # --- management ---

    def cancel(self, mode=SD_CANCEL_ALL):
        if self.ctx:
            self.lib.sd_cancel_generation(self.ctx, int(mode))

    def set_model_options(self, ctx_options):
        """Replace the model configuration while idle (sd_ctx_set_model_options)."""
        opt = SdOptions(self.lib, self.lib.sd_ctx_opt_create)
        try:
            for key, value in ctx_options.items():
                set_option(opt, key, value)
            status = self.lib.sd_ctx_set_model_options(self.ctx, opt.ptr)
            if status != SD_STATUS_OK:
                name = SD_STATUS_NAMES.get(status, str(status))
                raise RuntimeError(f'sd_ctx_set_model_options failed ({name}): '
                                   f'{self.lib.sd_get_last_error()}')
        finally:
            opt.free()

    def preload_models(self):
        status = self.lib.sd_ctx_preload_models(self.ctx)
        if status != SD_STATUS_OK:
            name = SD_STATUS_NAMES.get(status, str(status))
            raise RuntimeError(f'preload failed ({name}): {self.lib.sd_get_last_error()}')

    def supports_image_generation(self):
        return bool(self.lib.sd_ctx_supports_image_generation(self.ctx))

    def model_name(self):
        s = self.lib.sd_get_model_version_name(self.ctx)
        return s.decode('utf-8', 'replace') if s else 'Unknown'

    def free(self):
        if self.ctx:
            try:
                self.lib.sd_ctx_free(self.ctx)
            finally:
                self.ctx = None
            self._progress_ref = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


# ===========================================
# Library cache (one engine instance per process)
# ===========================================

class _LibraryCache:
    """Single loaded engine library with cached version info and logging."""

    def __init__(self):
        self.lib = None
        self.dll_path = None
        self.version = '?'
        self.commit = '?'
        self._log_cb = None  # keep the C callback alive

    def get(self, dll_path):
        if self.lib is None or self.dll_path != os.path.abspath(dll_path):
            self.lib = load_library(dll_path)
            # Register ggml backends (CUDA/CPU) BEFORE the engine touches them:
            # inside Python ggml's own scan does not see the sdcpp/ directory.
            _register_engine_backends(os.path.dirname(os.path.abspath(dll_path)))
            _declare_prototypes(self.lib)
            # Route engine logs (stderr by default, invisible in Fooocus console)
            # through Python print so diagnostics reach the Colab/Windows console.
            self._log_cb = LogCallbackType(_engine_log_trampoline)
            self.lib.sd_set_log_callback(self._log_cb, None, c_bool(False))
            self.dll_path = os.path.abspath(dll_path)
            self.version = self.lib.sd_version().decode('utf-8', 'replace')
            self.commit = self.lib.sd_commit().decode('utf-8', 'replace')
        return self.lib


load_library_cache = _LibraryCache()


def get_version():
    """Cached sd_version() string of the loaded engine."""
    return load_library_cache.version


def get_commit():
    """Cached sd_commit() string of the loaded engine."""
    return load_library_cache.commit
