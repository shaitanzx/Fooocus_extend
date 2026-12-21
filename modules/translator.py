"""Offline prompt translation to English (SDXL only understands English prompts).

The language of each prompt is detected with langdetect, then a MarianMT model from
Helsinki-NLP (OPUS-MT) translates it. The first model that exists is used:
  1. a big, more accurate model for the language or its family (opus-mt-tc-big-<lang>-en, ~500 MB),
  2. a standard model for the language (opus-mt-<lang>-en, ~300 MB),
  3. a language-group model (Slavic / Germanic / Romance),
  4. the general multilingual model.
Models are downloaded on first use into models/translator/ and work offline afterwards.

Only the parts that contain non-Latin or accented letters are translated, so English words,
<lora:...> tags, __wildcards__, [[arrays]] and (word:1.2) weights stay as they are.

This module is a port of the translator from Rogala/fooocus-nogradio, adapted to the
Fooocus_extend layout (modules.config.path_translator).
"""
import os
import re
import threading

import modules.config

path_translator = os.path.abspath(modules.config.path_translator)

GROUPS = {
    'sla': ['uk', 'ru', 'be', 'pl', 'cs', 'sk', 'bg', 'mk', 'sr', 'hr', 'bs', 'sl'],
    'gem': ['de', 'nl', 'sv', 'da', 'no', 'is', 'af', 'fy', 'lb'],
    'roa': ['fr', 'es', 'it', 'pt', 'ro', 'ca', 'gl', 'oc'],
}
# language families that have a big ("tc-big") model; checked before the per-language models
BIG_GROUPS = {
    'zle': ['uk', 'ru', 'be', 'sla'],             # East Slavic (also short Cyrillic text of unknown language)
    'zlw': ['pl', 'cs', 'sk'],                    # West Slavic
    'zls': ['bg', 'mk', 'sr', 'hr', 'bs', 'sl'],  # South Slavic
}
CYRILLIC = re.compile('[Ѐ-ӿ]')
# pieces that must never be translated: <lora:...>, __wildcard__, embedding:name, weights like ":1.2)", brackets and separators
PROTECTED = re.compile(r'(<[^>]*>|__[\w\-/.]+__|embedding:[\w\-.]+|:\s*-?[\d.]+\s*\)|[()\[\]{}|,;\n])')

_lock = threading.Lock()
_loaded = {}          # model name -> (tokenizer, model); at most one is kept in memory
_unavailable = set()  # model names that do not exist / could not be downloaded


def has_foreign_letters(text):
    """Letters of a non-Latin script (Cyrillic, Greek, CJK, ...). Accented Latin letters (café, Pokémon, ü, ł)
    do not count: Latin-script languages are recognised by _latin_language instead."""
    return any(ch.isalpha() and ord(ch) > 0x24F for ch in text or '')


def _latin_language(text):
    """Language of a text written only in plain Latin letters (German, Polish, ...), or 'en'."""
    if len(re.findall(r'[^\W\d_]{2,}', text)) < 3:
        return 'en'
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(text)[0]
        return best.lang if best.prob >= 0.8 else 'en'
    except Exception:
        return 'en'


def needs_translation(text):
    return has_foreign_letters(text) or _latin_language(text) != 'en'


def detect_language(text):
    letters = ''.join(ch for ch in text if ch.isalpha() and (ord(ch) > 127 or not CYRILLIC.search(text)))
    if CYRILLIC.search(text):
        if re.search('[іїєґІЇЄҐ]', text):
            return 'uk'
        if re.search('[ыэъёЫЭЪЁ]', text):
            return 'ru'
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(text)[0]
        lang = best.lang.split('-')[0]
        # a short Cyrillic phrase without distinctive letters: let the Slavic group model handle it
        if CYRILLIC.search(text) and (best.prob < 0.95 or len(letters) < 12):
            return 'sla'
        return lang
    except Exception:
        return 'sla' if CYRILLIC.search(text) else 'mul'


def candidates(lang):
    names = []
    if lang not in GROUPS and lang != 'mul':
        names.append(f'opus-mt-tc-big-{lang}-en')
    for group, members in BIG_GROUPS.items():
        if lang in members:
            names.append(f'opus-mt-tc-big-{group}-en')
    if lang not in GROUPS and lang != 'mul':
        names.append(f'opus-mt-{lang}-en')
    for group, members in GROUPS.items():
        if lang == group or lang in members:
            names.append(f'opus-mt-{group}-en')
    names.append('opus-mt-mul-en')
    return names


def _load(name):
    if name in _loaded:
        return _loaded[name]
    local_dir = os.path.join(path_translator, name)
    if not os.path.exists(os.path.join(local_dir, 'config.json')):
        if name in _unavailable:
            return None
        try:
            from huggingface_hub import snapshot_download
            print(f'[Translator] Looking for {name} (300-500 MB, downloaded only once) ...')
            snapshot_download('Helsinki-NLP/' + name, local_dir=local_dir,
                              allow_patterns=['*.json', '*.spm', 'vocab*', 'pytorch_model.bin', '*.txt'])
        except Exception as e:
            print(f'[Translator] {name} is not available: {type(e).__name__}')
            _unavailable.add(name)
            return None
    import warnings
    from transformers import MarianMTModel, MarianTokenizer
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*sacremoses.*')
        tokenizer = MarianTokenizer.from_pretrained(local_dir)
    model = MarianMTModel.from_pretrained(local_dir).eval()
    _loaded.clear()  # keep RAM free for the image models
    _loaded[name] = (tokenizer, model)
    return _loaded[name]


def _translate_pieces(pieces, name):
    import torch
    tokenizer, model = _loaded[name]
    with torch.inference_mode():
        batch = tokenizer(pieces, return_tensors='pt', padding=True, truncation=True, max_length=256)
        out = model.generate(**batch, max_new_tokens=256, max_length=None, num_beams=4)
    result = []
    for text in tokenizer.batch_decode(out, skip_special_tokens=True):
        text = text.strip().rstrip('.。').strip()
        result.append(text)
    return result


def translate(text):
    """Return (translated_text, language) or (text, None) when nothing had to be translated."""
    if not needs_translation(text):
        return text, None
    with _lock:
        parts = PROTECTED.split(text)
        if has_foreign_letters(text):
            todo = [i for i, p in enumerate(parts) if has_foreign_letters(p)]
        else:
            # plain Latin letters: translate the pieces in the foreign language, keep English ones
            todo = [i for i, p in enumerate(parts) if re.search(r'[^\W\d_]{2,}', p)
                    and (len(p.split()) < 3 or _latin_language(p) != 'en')]
        if not todo:
            return text, None
        lang = detect_language(' '.join(parts[i] for i in todo))
        for name in candidates(lang):
            if _load(name) is None:
                continue
            pieces = [parts[i].strip() for i in todo]
            for i, translated in zip(todo, _translate_pieces(pieces, name)):
                lead = ' ' if parts[i][:1].isspace() else ''
                tail = ' ' if parts[i][-1:].isspace() else ''
                parts[i] = lead + translated + tail
            result = ''.join(parts)
            print(f'[Translator] ({lang}, {name}) {text!r} -> {result!r}')
            return result, lang
        print('[Translator] No translation model available (offline?), using the prompt as it is.')
        return text, None


def translate_prompt_pair(prompt, negative_prompt=''):
    """Convenience wrapper used by async_worker / webui: translate a (prompt, negative) pair,
    return [translated_prompt, translated_negative] (same shape as extentions.module_translate.translate)."""
    if not needs_translation(prompt) and not needs_translation(negative_prompt):
        return [prompt, negative_prompt]
    try:
        p, _ = translate(prompt)
    except Exception as e:
        print(f'[Translator] Translation failed, using the prompt as it is: {e}')
        p = prompt
    try:
        n = translate(negative_prompt)[0] if negative_prompt else ''
    except Exception as e:
        print(f'[Translator] Negative translation failed: {e}')
        n = negative_prompt
    return [p, n]