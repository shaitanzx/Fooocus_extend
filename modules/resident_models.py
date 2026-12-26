"""Central registry of extension-held models ("resident models").

Extensions (IC-Light, Caption, Omost, ...) intentionally keep their diffusers /
transformers / onnxruntime weights in RAM (and sometimes VRAM) between runs
for fast reuse. That residency is invisible to ldm_patched model management
(`mm.current_loaded_models`), so heavy models can collide: the SDXL pipeline
loading for a main generation has to compete with a resident caption LLM, an
IC-Light pipeline can co-exist with a resident caption LLM, etc.

This module solves it with a single registry: every heavy holder registers a
release callback; anything that is about to load something heavy calls
`release_all()` (which clears every other holder), and the main generation
worker calls it too. `release_one(name)` and `keep_only(name)` give finer
control. The Fooocus SDXL pipeline itself is ALSO a holder ('fooocus_main')
so extensions can wipe it through the same entry point.

Why not just use model_management for everything: mm only tracks models
loaded through its ModelPatcher protocol (load_model_gpu). Diffusers
pipelines, transformers LLMs, bnb-quantized weights, onnxruntime and rembg
sessions are foreign objects it can neither see nor unload — hence this
registry, which delegates the SDXL part back to mm (release_fooocus).

Contract for release callbacks:
  - fully release the holder's RAM/VRAM when called;
  - idempotent (safe to call when nothing is loaded);
  - never raise (log internally if needed);
  - return True when something was actually released, False/None otherwise
    (release_all uses this to stay silent when there is nothing to do).

Typical usage (inside an extension):
    import modules.resident_models as resident_models
    resident_models.register('my_ext', my_release_fn)      # at module import
    # ... and when the extension itself is about to load a heavy model:
    resident_models.release_all(keep='my_ext')
"""

import threading

# name -> callable() that fully releases the holder's RAM/VRAM.
_HOLDERS = {}
_LOCK = threading.Lock()


def register(name, release_fn):
    """Register (or replace) a holder. See module docstring for the contract."""
    with _LOCK:
        _HOLDERS[name] = release_fn


def unregister(name):
    with _LOCK:
        _HOLDERS.pop(name, None)


def get_holders():
    """Snapshot of registered holder names (registration order)."""
    with _LOCK:
        return list(_HOLDERS.keys())


def release_all(keep=None):
    """Release every registered holder except `keep`.

    Returns the list of holder names that actually released something
    (callbacks reporting False/None are not listed). After at least one
    holder released, a consolidated gc + CUDA cache sweep runs here, so
    individual callbacks do not each need their own empty_cache()."""
    released = []
    with _LOCK:
        holders = list(_HOLDERS.items())
    for name, release_fn in holders:
        if keep is not None and name == keep:
            continue
        try:
            if release_fn():
                released.append(name)
        except Exception as e:
            print(f"[ResidentModels] Failed to release '{name}': {e}")
    if released:
        # One consolidated pass AFTER all callbacks: gc breaks reference
        # cycles first, then the CUDA allocator sweep returns freed VRAM
        # to the driver regardless of per-holder cleanup details.
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
    return released


def release_one(name):
    """Release a single registered holder by name. Returns True if it
    actually released something; prints a warning for unknown names."""
    with _LOCK:
        release_fn = _HOLDERS.get(name)
    if release_fn is None:
        print(f"[ResidentModels] Unknown holder '{name}'.")
        return False
    try:
        return bool(release_fn())
    except Exception as e:
        print(f"[ResidentModels] Failed to release '{name}': {e}")
        return False


def keep_only(name):
    """Release everyone except `name`. Returns the list of released holders."""
    return release_all(keep=name)


# ---------------------------------------------------------------------------
# Fooocus SDXL pipeline as a registry holder
# ---------------------------------------------------------------------------

def release_fooocus():
    """Fully release the Fooocus SDXL pipeline (RAM + VRAM).

    Centralized replacement for the `unload_fooocus_completely()` copy-paste
    that existed in extentions/ic_light.py, extentions/omost/main.py and
    extentions/caption/gui.py. Uses ldm_patched model_management for the
    models IT loaded (mm.current_loaded_models) and resets the cached refs in
    modules.default_pipeline, so the next generation re-loads SDXL from disk.

    Returns True when something was resident and got released."""
    import gc
    import torch
    import ldm_patched.modules.model_management as mm
    import modules.default_pipeline as pipeline
    import modules.core as core

    # Fast path: nothing resident in either layer (mm models or pipeline refs).
    if (not getattr(mm, 'current_loaded_models', None)
            and getattr(pipeline, 'final_unet', None) is None
            and getattr(pipeline, 'final_refiner_unet', None) is None):
        return False

    print(f"[ResidentModels] === Unloading ALL Fooocus models ===")

    try:
        mm.unload_all_models()
        print(f"[ResidentModels] ✓ Fooocus models properly unloaded from GPU")
    except Exception as e:
        print(f"[ResidentModels] Warning during unload_all_models: {e}")

    if len(mm.current_loaded_models) > 0:
        for i in range(len(mm.current_loaded_models) - 1, -1, -1):
            try:
                m = mm.current_loaded_models.pop(i)
                m.model_unload()
                del m
            except Exception as e:
                print(f"[ResidentModels] Warning: {e}")

    try:
        pipeline.final_unet = None
        pipeline.final_clip = None
        pipeline.final_vae = None
        pipeline.final_refiner_unet = None
        pipeline.final_refiner_vae = None
        pipeline.final_expansion = None
        pipeline.loaded_ControlNets = {}
    except Exception as e:
        print(f"[ResidentModels] Warning: {e}")

    try:
        pipeline.model_base = core.StableDiffusionModel()
        pipeline.model_refiner = core.StableDiffusionModel()
    except Exception as e:
        print(f"[ResidentModels] Warning: {e}")

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()
        torch.cuda.synchronize()

    return True


register('fooocus_main', release_fooocus)
