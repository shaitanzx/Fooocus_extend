import json
import struct

SDXL, SD15, SD2, SDXL_REFINER, UNSUPPORTED, UNKNOWN = (
    'sdxl', 'sd15', 'sd2', 'sdxl_refiner', 'unsupported', 'unknown')

_cache = {}

# ---------------------------------------------------------------------------
# Архитектуры альтернативного движка (stable-diffusion.cpp). Определяются по
# файлу модели и передаются в sdcpp-пайплайн (async_task.sdcpp_architecture),
# чтобы по архитектуре подключать нужные llm/vae/энкодеры.
# Список поддерживаемых (docs/models движка):
#   SD3/SD3.5, FLUX.1/2/3-Klein, Qwen Image/2.1, Z-Image (+L2P/Turbo),
#   MiniMax-H3-Image, Krea2, MOSS-Image, Anima, Ideogram 4/4.6, Chroma
#   (+Radiance), HiDream-O1, Distilled SD, Fibo 2.0, Lens, PiD, LongCat,
#   MiniT2I, P-H3-Image, SenseNova U1.5, Ovis-Image, ERNIE-Image, Boogu,
#   Mage-Flow, SeFi-Image, LLaDA-Image, Ming-Image, PixArt, Iris-3B, Nucleus.
# 'unknown' — архитектура не распознана: движок определит сам (family-probe),
# aux-компоненты подбираются слепым сканом.
# ---------------------------------------------------------------------------
SDCPP_ARCHITECTURES = (
    'sd3', 'flux1', 'flux2', 'flux3', 'qwen-image', 'qwen-image-2.1',
    'z-image', 'z-image-l2p', 'minimax-h3-image', 'krea2', 'moss-image',
    'anima', 'ideogram4', 'chroma', 'chroma-radiance', 'hidream-o1',
    'distilled-sd', 'fibo2', 'lens', 'pid', 'longcat-image', 'minit2i',
    'p-h3-image', 'sensenova-u15', 'ovis-image', 'ernie-image', 'boogu-image',
    'mage-flow', 'sefi-image', 'llada-image', 'ming-image', 'pixart',
    'iris-3b', 'nucleus-image', 'unknown',
)

# Паттерны ИМЕНИ ФАЙЛА → архитектура; порядок по специфичности (сначала
# частные: chroma-radiance до chroma, qwen-2.1 до qwen, flux3 до flux1...).
_FILE_ARCH_PATTERNS = (
    ('chroma-radiance', ('chroma1-radiance', 'chroma-radiance', 'radiance')),
    ('chroma', ('chroma',)),
    ('ideogram4', ('ideogram',)),
    ('flux3', ('flux3', 'flux.3', 'flux-3')),
    ('flux2', ('flux2', 'flux.2', 'flux-2')),
    ('flux1', ('flux1', 'flux.1', 'flux-1', 'flux-dev', 'flux-schnell',
               'flux-kontext', 'flux-fill', 'flux-canny', 'flux-depth')),
    ('qwen-image-2.1', ('qwen-image-2.1', 'qwen-image-21', 'qwen-image-2-1')),
    ('qwen-image', ('qwen-image', 'qwen_image')),
    ('z-image-l2p', ('l2p',)),
    ('z-image', ('z-image', 'z_image')),
    ('minimax-h3-image', ('minimax',)),
    ('krea2', ('krea',)),
    ('moss-image', ('moss',)),
    ('anima', ('anima',)),
    ('hidream-o1', ('hidream',)),
    ('fibo2', ('fibo',)),
    ('lens', ('lens',)),
    ('pid', ('pid',)),
    ('longcat-image', ('longcat',)),
    ('minit2i', ('minit2i', 'mini-t2i')),
    ('p-h3-image', ('p-h3', 'p_h3')),
    ('sensenova-u15', ('sensenova',)),
    ('ovis-image', ('ovis',)),
    ('ernie-image', ('ernie',)),
    ('boogu-image', ('boogu',)),
    ('mage-flow', ('mage-flow', 'mageflow', 'mage_flow')),
    ('sefi-image', ('sefi',)),
    ('llada-image', ('llada',)),
    ('ming-image', ('ming-image', 'ming_image', 'ming-image-design')),
    ('pixart', ('pixart',)),
    ('iris-3b', ('iris',)),
    ('nucleus-image', ('nucleus',)),
    ('sd3', ('sd3', 'stable-diffusion-3', 'sd3.5')),
    ('distilled-sd', ('sd-turbo', 'sdxl-turbo', 'sdxs', 'sd-lcm')),
)

# Паттерны ИМЁН ТЕНЗОРОВ safetensors → архитектура (когда имя файла ничего
# не говорит; движок сам делает так же — family-probe по структуре).
_TENSOR_ARCH_PATTERNS = (
    ('flux1', ('double_blocks.', 'transformer.double_blocks.')),
    ('sd3', ('joint_blocks.', 'transformer.joint_blocks.')),
    ('pixart', ('blocks.0.attn1.to_q.', 'transformer_blocks.0.attn1.to_q.')),
)

_sdcpp_cache = {}


def _read_gguf_metadata(path):
    """GGUF v2/v3 header → dict KV-метаданных (general.architecture,
    general.name, ...). Ошибки/старый формат → {}."""
    try:
        with open(path, 'rb') as f:
            if f.read(4) != b'GGUF':
                return {}
            version = struct.unpack('<I', f.read(4))[0]
            if version < 2:
                return {}
            struct.unpack('<Q', f.read(8))[0]          # tensor_count
            kv_count = struct.unpack('<Q', f.read(8))[0]

            def read_str():
                n = struct.unpack('<Q', f.read(8))[0]
                return f.read(n).decode('utf-8', 'replace')

            def read_val(vtype):
                if vtype == 0: return struct.unpack('<B', f.read(1))[0]
                if vtype == 1: return struct.unpack('<b', f.read(1))[0]
                if vtype == 2: return struct.unpack('<H', f.read(2))[0]
                if vtype == 3: return struct.unpack('<h', f.read(2))[0]
                if vtype == 4: return struct.unpack('<I', f.read(4))[0]
                if vtype == 5: return struct.unpack('<i', f.read(4))[0]
                if vtype == 6: return struct.unpack('<f', f.read(4))[0]
                if vtype == 7: return bool(struct.unpack('<B', f.read(1))[0])
                if vtype == 8: return read_str()
                if vtype == 9:
                    atype = struct.unpack('<I', f.read(4))[0]
                    acount = struct.unpack('<Q', f.read(8))[0]
                    return [read_val(atype) for _ in range(acount)]
                if vtype == 10: return struct.unpack('<Q', f.read(8))[0]
                if vtype == 11: return struct.unpack('<q', f.read(8))[0]
                if vtype == 12: return struct.unpack('<d', f.read(8))[0]
                raise ValueError(f'unknown gguf value type {vtype}')

            meta = {}
            for _ in range(kv_count):
                key = read_str()
                vtype = struct.unpack('<I', f.read(4))[0]
                meta[key] = read_val(vtype)
            return meta
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f'[model_family] gguf metadata read failed: {e}')
        return {}


def _match_arch_patterns(text, patterns=_FILE_ARCH_PATTERNS):
    """Нижний регистр → первая архитектура с совпадением паттерна."""
    if not text:
        return None
    low = text.lower()
    for arch, pats in patterns:
        if any(p in low for p in pats):
            return arch
    return None


def detect_sdcpp_architecture(path):
    """Архитектура модели для альтернативного движка (stable-diffusion.cpp).

    Порядок определения:
    1. GGUF general.architecture / general.name (метаданные файла);
    2. имя файла (паттерны _FILE_ARCH_PATTERNS);
    3. паттерны имён тензоров в safetensors-заголовке;
    4. 'unknown' — движок определит семейство сам (family-probe), а
       aux-компоненты подберутся слепым сканом папок.

    Возвращает строку из SDCPP_ARCHITECTURES; результат кэшируется."""
    if path in _sdcpp_cache:
        return _sdcpp_cache[path]
    arch = 'unknown'
    try:
        # 1. GGUF metadata
        if str(path).endswith('.gguf'):
            meta = _read_gguf_metadata(path)
            for key in ('general.architecture', 'general.name', 'sd.architecture'):
                arch = _match_arch_patterns(meta.get(key)) or arch
                if arch != 'unknown':
                    break
        # 2. имя файла
        if arch == 'unknown':
            arch = _match_arch_patterns(str(path)) or arch
        # 3. тензоры safetensors
        if arch == 'unknown' and str(path).endswith('.safetensors'):
            header = _read_safetensors_header(path)
            keys = ' '.join(list(header)[:2000])
            for arch_id, pats in _TENSOR_ARCH_PATTERNS:
                if any(p in keys for p in pats):
                    arch = arch_id
                    break
    except Exception as e:
        print(f'[model_family] sdcpp architecture detect failed: {e}')
    if arch not in SDCPP_ARCHITECTURES:
        arch = 'unknown'
    _sdcpp_cache[path] = arch
    return arch


def _read_safetensors_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n))


def has_embedded_text_encoders(path):
    """False → the file contains only the diffusion model, and the engine needs
    separate t5xxl/clip/vae files; True → text encoders are embedded (single-file).

    Используется только sdcpp-путём (native engine определяет всё сам)."""
    try:
        if str(path).endswith('.safetensors'):
            header = _read_safetensors_header(path)
            return any(('t5xxl' in k or 'clip.' in k or k.startswith('text_encoders.')
                        or 'text_model' in k) for k in header)
        # GGUF exports are diffusion-only by convention (city96-style).
        return False
    except Exception as e:
        print(f'[model_family] embedded-encoder detect failed: {e}')
        return False


def detect_family_from_file(path):
    if path in _cache:
        return _cache[path]
    family = UNKNOWN
    try:
        if str(path).endswith('.safetensors'):
            header = _read_safetensors_header(path)
            in_ch = header.get('model.diffusion_model.input_blocks.0.0.weight', {}).get('shape', [0, 4])[1]
            ctx = None
            for k, v in header.items():
                if k.startswith('model.diffusion_model.') and k.endswith('attn2.to_k.weight'):
                    ctx = v['shape'][1]
                    break
            family = {768: SD15, 1024: SD2, 2048: SDXL, 1280: SDXL_REFINER}.get(ctx, UNKNOWN)

            # SD 1.5 может иметь 4 входных канала (обычный UNet)
            # или 9 входных каналов (native inpaint UNet).
            if family == SD15 and in_ch not in (4, 9):
                family = UNSUPPORTED
    except Exception as e:
        print(f'[model_family] header detect failed: {e}')
    _cache[path] = family
    return family

def detect_family_from_model(unet_patcher):
    from ldm_patched.modules.model_base import SDXL as _SDXL, SDXLRefiner as _Ref

    m = unet_patcher.model
    if isinstance(m, _SDXL):
        return SDXL
    if isinstance(m, _Ref):
        return SDXL_REFINER

    ucfg = getattr(
        getattr(m, "model_config", None),
        "unet_config",
        None
    ) or {}

    if (
        ucfg.get("context_dim") == 768
        and ucfg.get("in_channels", 4) in (4, 9)
    ):
        return SD15
    return UNSUPPORTED

def is_sd15_inpaint_file(path):
    try:
        if not str(path).endswith(".safetensors"):
            return False

        header = _read_safetensors_header(path)

        in_channels = header.get(
            "model.diffusion_model.input_blocks.0.0.weight", {}
        ).get("shape", [0, 4])[1]

        return in_channels == 9 and detect_family_from_file(path) == SD15
    except Exception as e:
        print(f"[model_family] SD1.5 inpaint detect failed: {e}")
        return False
