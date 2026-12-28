"""Thin ctypes bridge to libstable-diffusion (new opaque API, engine master-1352+).

Loads the engine DLL from `sdcpp/` (manager-provided), declares prototypes for the
new C API (options are key/value opaque objects, results are opaque handles with
tensor accessors), and exposes:

- `SdCppEngine`  — library handle (version/commit, context factory)
- `SdCppContext` — model context: create, generate_image with progress/preview
  callbacks, cooperative cancel, model option replacement, free

Conventions:
- Images are numpy arrays HWC uint8 RGB on the Python side and U8 [C,W,H]
  tensors on the C side (channels first!).
- Preview frames are converted inside the callback (borrowed buffers) with an
  explicit copy.
- Cancellation: `sd_cancel_generation` is a cooperative flag safe to call from
  any thread; `SdCppContext.generate(cancel_check=...)` spawns a watchdog thread.
- All callbacks must not raise; internal exceptions are swallowed and logged.
"""

import os
import ctypes
import threading

import numpy as np

from ctypes import (CDLL, POINTER, Structure, byref, c_bool, c_char_p, c_double,
                    c_float, c_int, c_int64, c_size_t, c_uint8, c_uint64, c_void_p)

# --- Status codes (sd_status_t) ---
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

SD_TENSOR_U8 = 1

# --- Cancel modes (sd_cancel_mode_t) ---
SD_CANCEL_ALL = 0
SD_CANCEL_NEW_LATENTS = 1
SD_CANCEL_RESET = 2


# --- Structures (mirror of stable-diffusion.h) ---

class SdProgressFrames(Structure):
    _fields_ = [("frame_count", c_int),
                ("frames", POINTER(c_void_p))]


class SdSamplingProgress(Structure):
    _fields_ = [("sample_pass", c_int),
                ("step_seconds", c_float),
                ("denoised", SdProgressFrames),
                ("noisy", SdProgressFrames)]


class SdLoadingProgress(Structure):
    _fields_ = [("bytes_processed", c_uint64),
                ("elapsed_seconds", c_float)]


class SdGenerationProgress(Structure):
    _fields_ = [("stage", c_char_p),
                ("detail", c_char_p),
                ("unit", c_char_p),
                ("completed", c_int64),
                ("total", c_int64),
                ("stage_data", c_void_p)]


class SdPreviewOptions(Structure):
    _fields_ = [("mode", c_char_p),
                ("interval", c_int),
                ("denoised", c_bool),
                ("noisy", c_bool)]


class SdProgressOptions(Structure):
    _fields_ = [("console_progress", c_bool),
                ("preview", SdPreviewOptions)]


class SdLora(Structure):
    # const char* path копируется движком при sd_opt_set_loras — временный
    # c_char_p безопасен на время вызова.
    _fields_ = [("is_high_noise", c_bool),
                ("multiplier", c_float),
                ("path", c_char_p)]


ProgressCallbackType = ctypes.CFUNCTYPE(None, POINTER(SdGenerationProgress), c_void_p)


# --- Tensor conversion helpers ---

def _np_to_tensor(lib, arr):
    """numpy HWC uint8 RGB → sd_tensor_t U8 [C,W,H]."""
    arr = np.ascontiguousarray(arr.transpose(2, 1, 0))
    c, w, h = arr.shape
    shape = (c_int64 * 3)(c, w, h)
    ptr = arr.ctypes.data_as(c_void_p)
    return lib.sd_tensor_create(SD_TENSOR_U8, 3, shape, ptr, c_size_t(arr.size))


def _tensor_to_np(lib, tensor):
    """sd_tensor_t U8 [C,W,H] → numpy HWC uint8 RGB (copy)."""
    c = lib.sd_tensor_dim(tensor, 0)
    w = lib.sd_tensor_dim(tensor, 1)
    h = lib.sd_tensor_dim(tensor, 2)
    size = lib.sd_tensor_byte_size(tensor)
    data = lib.sd_tensor_data(tensor)
    raw = ctypes.string_at(data, size)
    return np.frombuffer(raw, dtype=np.uint8).reshape(c, w, h).transpose(2, 1, 0).copy()


# --- Library loader ---

def load_library(dll_path):
    """CDLL with dependency directories registered (Windows) / preloaded (Linux)."""
    dll_dir = os.path.dirname(os.path.abspath(dll_path))
    if os.name == 'nt':
        try:
            os.add_dll_directory(dll_dir)
        except Exception:
            pass
        return CDLL(dll_path, winmode=0)
    # Linux: preload ggml dependency libraries in order, then the engine library.
    for name in sorted(os.listdir(dll_dir)):
        if name.startswith('libggml') and name.endswith('.so') and 'stable-diffusion' not in name:
            try:
                CDLL(os.path.join(dll_dir, name))
            except OSError:
                pass
    return CDLL(dll_path)


# --- Option wrapper ---

class SdOptions:
    """Opaque sd_opt_t with key/value setters. Chainable; raises on status errors."""

    def __init__(self, lib, ptr):
        self.lib = lib
        self.ptr = ptr

    def _check(self, status):
        if status != SD_STATUS_OK:
            raise RuntimeError(f'sd_opt_set failed ({status}): {self.lib.sd_get_last_error()}')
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
            return self._check(self.lib.sd_opt_set_tensor(self.ptr, key.encode(), t))
        finally:
            # Options retain the tensor after a successful setter; free ours regardless.
            self.lib.sd_tensor_free(t)

    def set_tensors(self, key, np_arrays):
        arrs = [np.ascontiguousarray(a.transpose(2, 1, 0)) for a in np_arrays]
        tensors = []
        for arr in arrs:
            c, w, h = arr.shape
            shape = (c_int64 * 3)(c, w, h)
            tensors.append(self.lib.sd_tensor_create(SD_TENSOR_U8, 3, shape,
                                                     arr.ctypes.data_as(c_void_p), c_size_t(arr.size)))
        try:
            arr_t = (c_void_p * len(tensors))(*tensors)
            return self._check(self.lib.sd_opt_set_tensors(self.ptr, key.encode(), arr_t, len(tensors)))
        finally:
            for t in tensors:
                self.lib.sd_tensor_free(t)

    def set_loras(self, key, items):
        """items: [(full_path, multiplier), ...] → sd_lora_t (is_high_noise=False).

        Движок копирует пути при вызове — временные структуры безопасны."""
        structs = [SdLora(c_bool(False), c_float(float(mult)), str(path).encode())
                   for path, mult in items]
        arr = (SdLora * len(structs))(*structs)
        return self._check(self.lib.sd_opt_set_loras(self.ptr, key.encode(), arr, len(structs)))

    def free(self):
        if self.ptr:
            self.lib.sd_opt_free(self.ptr)
            self.ptr = None


# --- High-level API ---

class SdCppEngine:
    """Loaded library + version info + context factory."""

    def __init__(self, dll_path):
        self.dll_path = dll_path
        self.lib = load_library(dll_path)
        self._declare()

    def _declare(self):
        lib = self.lib
        lib.sd_version.restype = c_char_p
        lib.sd_commit.restype = c_char_p
        lib.sd_get_last_error.restype = c_char_p
        lib.sd_get_system_info.restype = c_char_p
        lib.sd_get_model_version_name.restype = c_char_p
        lib.sd_ctx_opt_create.restype = c_void_p
        lib.sd_img_gen_opt_create.restype = c_void_p
        lib.sd_opt_set_bool.argtypes = [c_void_p, c_char_p, c_bool]
        lib.sd_opt_set_bool.restype = c_int
        lib.sd_opt_set_int.argtypes = [c_void_p, c_char_p, c_int64]
        lib.sd_opt_set_int.restype = c_int
        lib.sd_opt_set_float.argtypes = [c_void_p, c_char_p, c_double]
        lib.sd_opt_set_float.restype = c_int
        lib.sd_opt_set_string.argtypes = [c_void_p, c_char_p, c_char_p]
        lib.sd_opt_set_string.restype = c_int
        lib.sd_opt_set_tensor.argtypes = [c_void_p, c_char_p, c_void_p]
        lib.sd_opt_set_tensor.restype = c_int
        lib.sd_opt_set_tensors.argtypes = [c_void_p, c_char_p, POINTER(c_void_p), c_size_t]
        lib.sd_opt_set_tensors.restype = c_int
        lib.sd_opt_set_loras.argtypes = [c_void_p, c_char_p, POINTER(SdLora), c_size_t]
        lib.sd_opt_set_loras.restype = c_int
        lib.sd_opt_set_floats.argtypes = [c_void_p, c_char_p, POINTER(c_float), c_size_t]
        lib.sd_opt_set_floats.restype = c_int
        lib.sd_opt_unset.argtypes = [c_void_p, c_char_p]
        lib.sd_opt_unset.restype = c_int
        lib.sd_opt_free.argtypes = [c_void_p]
        lib.sd_opt_free.restype = None
        lib.sd_ctx_create.argtypes = [c_void_p, POINTER(c_void_p)]
        lib.sd_ctx_create.restype = c_int
        lib.sd_ctx_free.argtypes = [c_void_p]
        lib.sd_ctx_free.restype = None
        lib.sd_ctx_set_model_options.argtypes = [c_void_p, c_void_p]
        lib.sd_ctx_set_model_options.restype = c_int
        lib.sd_ctx_preload_models.argtypes = [c_void_p]
        lib.sd_ctx_preload_models.restype = c_int
        lib.sd_generate_image.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
        lib.sd_generate_image.restype = c_int
        lib.sd_ctx_supports_image_generation.argtypes = [c_void_p]
        lib.sd_ctx_supports_image_generation.restype = c_bool
        lib.sd_cancel_generation.argtypes = [c_void_p, c_int]
        lib.sd_cancel_generation.restype = None
        lib.sd_result_get_image_count.argtypes = [c_void_p]
        lib.sd_result_get_image_count.restype = c_size_t
        lib.sd_result_get_image.argtypes = [c_void_p, c_size_t]
        lib.sd_result_get_image.restype = c_void_p
        lib.sd_result_get_generation_info.argtypes = [c_void_p, c_size_t]
        lib.sd_result_get_generation_info.restype = c_char_p
        lib.sd_result_free.argtypes = [c_void_p]
        lib.sd_result_free.restype = None
        lib.sd_ctx_set_progress_callback.argtypes = [c_void_p, ProgressCallbackType,
                                                     c_void_p, POINTER(SdProgressOptions)]
        lib.sd_ctx_set_progress_callback.restype = c_int
        lib.sd_tensor_create.argtypes = [c_int, c_size_t, POINTER(c_int64), c_void_p, c_size_t]
        lib.sd_tensor_create.restype = c_void_p
        lib.sd_tensor_free.argtypes = [c_void_p]
        lib.sd_tensor_free.restype = None
        lib.sd_tensor_retain.argtypes = [c_void_p]
        lib.sd_tensor_retain.restype = c_void_p
        lib.sd_tensor_dim.argtypes = [c_void_p, c_size_t]
        lib.sd_tensor_dim.restype = c_int64
        lib.sd_tensor_byte_size.argtypes = [c_void_p]
        lib.sd_tensor_byte_size.restype = c_size_t
        lib.sd_tensor_data.argtypes = [c_void_p]
        lib.sd_tensor_data.restype = c_void_p

    def version_info(self):
        v = self.lib.sd_version()
        c = self.lib.sd_commit()
        return (v.decode('utf-8', 'replace') if v else '?',
                c.decode('utf-8', 'replace') if c else '?')

    def create_context(self, ctx_options: dict, progress_cb=None, preview_mode='none',
                       preview_interval=1, preview_denoised=True):
        return SdCppContext(self, ctx_options, progress_cb, preview_mode,
                            preview_interval, preview_denoised)


class SdCppContext:
    """One loaded model. Recreate (or set_model_options) to switch models."""

    def __init__(self, engine: SdCppEngine, ctx_options: dict, progress_cb=None,
                 preview_mode='none', preview_interval=1, preview_denoised=True):
        self.engine = engine
        self.lib = engine.lib
        self.ctx = None
        self._progress_ref = None
        opt = SdOptions(self.lib, self.lib.sd_ctx_opt_create())
        try:
            for k, v in ctx_options.items():
                self._set_key(opt, k, v)
            ctx = c_void_p()
            status = self.lib.sd_ctx_create(opt.ptr, byref(ctx))
            if status != SD_STATUS_OK:
                raise RuntimeError(
                    f'sd_ctx_create failed ({status}): {self.lib.sd_get_last_error()}')
            self.ctx = ctx
        finally:
            opt.free()
        if progress_cb is not None:
            self._register_progress(progress_cb, preview_mode, preview_interval,
                                    preview_denoised)

    @staticmethod
    def _set_key(opt, key, value):
        if value is None:
            return
        if key == 'loras' and isinstance(value, list):
            opt.set_loras(key, value)   # [(full_path, multiplier)] → sd_lora_t
            return
        if isinstance(value, bool):
            opt.set_bool(key, value)
        elif isinstance(value, int):
            opt.set_int(key, value)
        elif isinstance(value, float):
            opt.set_float(key, value)
        elif isinstance(value, np.ndarray):
            opt.set_tensor(key, value)
        else:
            opt.set_string(key, str(value))

    def _register_progress(self, progress_cb, preview_mode, preview_interval, preview_denoised):
        """progress_cb(stage, completed, total, sample_pass, image_or_None)."""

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
                        img = _tensor_to_np(self.lib, frames.frames[0])
                progress_cb(stage, int(p.completed), int(p.total), sample_pass, img)
            except Exception as e:  # callbacks must not throw
                print(f'[SDCPP] progress callback error: {e}')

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
            print(f'[SDCPP] progress registration failed ({status}): {self.lib.sd_get_last_error()}')
            self._progress_ref = None

    def generate(self, img_options: dict, cancel_check=None):
        """Run one generation. Returns (images: list[np HWC], infos: list[str|None]).

        `cancel_check` is polled by a watchdog thread; when it returns True the
        generation is cancelled cooperatively (SD_CANCEL_ALL).
        """
        opt = SdOptions(self.lib, self.lib.sd_img_gen_opt_create())
        try:
            for k, v in img_options.items():
                self._set_key(opt, k, v)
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
            raise RuntimeError(f'sd_generate_image failed ({status}): {self.lib.sd_get_last_error()}')
        if not result.value:
            return [], []

        images, infos = [], []
        try:
            count = self.lib.sd_result_get_image_count(result)
            for i in range(count):
                tensor = self.lib.sd_result_get_image(result, i)
                images.append(_tensor_to_np(self.lib, tensor))
                info = self.lib.sd_result_get_generation_info(result, i)
                infos.append(info.decode('utf-8', 'replace') if info else None)
        finally:
            self.lib.sd_result_free(result)
        return images, infos

    def cancel(self, mode=SD_CANCEL_ALL):
        if self.ctx:
            self.lib.sd_cancel_generation(self.ctx, int(mode))

    def set_model_options(self, ctx_options: dict):
        """Replace the model configuration while idle (sd_ctx_set_model_options)."""
        opt = SdOptions(self.lib, self.lib.sd_ctx_opt_create())
        try:
            for k, v in ctx_options.items():
                self._set_key(opt, k, v)
            status = self.lib.sd_ctx_set_model_options(self.ctx, opt.ptr)
            if status != SD_STATUS_OK:
                raise RuntimeError(
                    f'sd_ctx_set_model_options failed ({status}): {self.lib.sd_get_last_error()}')
        finally:
            opt.free()

    def preload_models(self):
        status = self.lib.sd_ctx_preload_models(self.ctx)
        if status != SD_STATUS_OK:
            raise RuntimeError(f'preload failed ({status}): {self.lib.sd_get_last_error()}')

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
