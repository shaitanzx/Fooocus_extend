"""stable-diffusion.cpp engine manager (download / update / verify).

Движок живёт в `sdcpp/` в корне Fooocus_extend. На каждый запуск проверяется
GitHub releases/latest (релизы непрерывные, тег `master-{N}-{sha7}`); если тег
сменился — скачивается и заменяется бинарник под текущую ОС/GPU:

- Windows + CUDA: `sd-master-{sha}-bin-win-cuda12-x64.zip` + отдельный
  `cudart-sd-bin-win-cu12-x64.zip` (CUDA 12.8 runtime DLL).
- Windows без CUDA: `sd-master-{sha}-bin-win-cpu-x64.zip`.
- Linux/Colab + CUDA: `sd-master-{sha}-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip`.
- Linux без CUDA: `...-Ubuntu-24.04-x86_64.zip` (CPU).

MinGW (`mingw/`) — запасной путь CPU-сборки из исходников; в текущей архитектуре
(собственный ctypes-мост + пребилд-DLL) он не нужен автоматически, ensure_mingw()
вызывается только из fallback-пути. Источник — WinLibs (GitHub releases, zip).
"""

import os
import json
import shutil
import zipfile
import traceback

import requests

REPO = 'leejet/stable-diffusion.cpp'
API_LATEST = f'https://api.github.com/repos/{REPO}/releases/latest'
DOWNLOAD_BASE = f'https://github.com/{REPO}/releases/download'
MINGW_REPO = 'brechtsanders/winlibs_mingw'
MINGW_API_LATEST = f'https://api.github.com/repos/{MINGW_REPO}/releases/latest'
CUDART_ASSET = 'cudart-sd-bin-win-cu12-x64.zip'

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SDCPP_DIR = os.path.join(ROOT, 'sdcpp')
MINGW_DIR = os.path.join(ROOT, 'mingw')
VERSION_FILE = os.path.join(SDCPP_DIR, 'version.txt')
MANIFEST_FILE = os.path.join(SDCPP_DIR, 'manifest.json')

DOWNLOAD_TIMEOUT = 10
CHUNK = 1024 * 256


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _is_windows():
    return os.name == 'nt'


def _engine_dll_name():
    return 'stable-diffusion.dll' if _is_windows() else 'libstable-diffusion.so'


def _get_dll_path():
    return os.path.join(SDCPP_DIR, _engine_dll_name())


def _read_version_file():
    try:
        with open(VERSION_FILE, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except OSError:
        return None


def _write_version_file(tag):
    try:
        os.makedirs(SDCPP_DIR, exist_ok=True)
        with open(VERSION_FILE, 'w', encoding='utf-8') as f:
            f.write(tag)
    except OSError as e:
        print(f'[SDCPP] Cannot write {VERSION_FILE}: {e}')


def _github_json(url):
    r = requests.get(url, timeout=DOWNLOAD_TIMEOUT,
                     headers={'Accept': 'application/vnd.github+json'})
    r.raise_for_status()
    return r.json()


def fetch_latest_tag():
    """Latest engine release tag, e.g. 'master-1352-400a530'. Raises on network error."""
    data = _github_json(API_LATEST)
    return data.get('tag_name')


def _assets_for(tag):
    """(url, filename) tuples to download for the current OS/GPU."""
    # Tag format: master-1352-400a530 → sha is the last segment.
    sha = tag.rsplit('-', 1)[-1]
    if _is_windows():
        engine = f'sd-master-{sha}-bin-win-cuda12-x64.zip' if _has_cuda() \
            else f'sd-master-{sha}-bin-win-cpu-x64.zip'
        items = [(f'{DOWNLOAD_BASE}/{tag}/{engine}', engine)]
        if _has_cuda():
            # Runtime DLLs ship separately; downloaded once and reused afterwards.
            if not os.path.isfile(os.path.join(SDCPP_DIR, 'cudart64_12.dll')) and \
               not os.path.isfile(os.path.join(SDCPP_DIR, 'cudart64_12*.dll')) and \
               len([f for f in os.listdir(SDCPP_DIR) if f.startswith('cudart64_')]) == 0:
                items.append((f'{DOWNLOAD_BASE}/{tag}/{CUDART_ASSET}', CUDART_ASSET))
    else:
        if _has_cuda():
            engine = f'sd-master-{sha}-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip'
        else:
            engine = f'sd-master-{sha}-bin-Linux-Ubuntu-24.04-x86_64.zip'
        items = [(f'{DOWNLOAD_BASE}/{tag}/{engine}', engine)]
    return items


def _download(url, dest, progress_cb=None, label=''):
    """Stream a file to dest with byte progress (MB printed every ~64MB)."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + '.part'
    with requests.get(url, stream=True, timeout=(DOWNLOAD_TIMEOUT, 60)) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        done = 0
        next_report = 0
        with open(tmp, 'wb') as f:
            for chunk in r.iter_content(chunk_size=CHUNK):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if progress_cb and done >= next_report:
                    if total:
                        progress_cb(f'{label}: {done // (1024 * 1024)} / {total // (1024 * 1024)} MB')
                    else:
                        progress_cb(f'{label}: {done // (1024 * 1024)} MB')
                    next_report = done + 64 * 1024 * 1024
    if total and done != total:
        raise RuntimeError(f'Download truncated: {done} of {total} bytes ({url})')
    shutil.move(tmp, dest)


def _unzip(zip_path, dest_dir):
    """Symlink-aware extraction.

    Linux CI пакует версионные симлинки (libggml.so → libggml.so.1 → базовый):
    python zipfile.extractall не восстанавливает их — создаёт обычные файлы,
    внутри которых записано имя цели. dlopen такой «библиотеки» падает с
    'file too short'. Два прохода: сначала реальные файлы, затем симлинки
    (os.symlink на записанную цель — цели лежат в том же каталоге)."""
    with zipfile.ZipFile(zip_path, 'r') as z:
        infos = [i for i in z.infolist() if not i.filename.endswith('/')]
        # S_IFMT(S_IFLNK) = 0o170000 / 0o120000 — признак симлинка в external_attr
        regular = [i for i in infos if (i.external_attr >> 16) & 0o170000 != 0o120000]
        links = [i for i in infos if (i.external_attr >> 16) & 0o170000 == 0o120000]
        for info in regular:
            target = os.path.join(dest_dir, info.filename)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, 'wb') as dst:
                shutil.copyfileobj(src, dst)
        for info in links:
            target = os.path.join(dest_dir, info.filename)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            link_target = z.read(info).decode('utf-8', 'replace')
            try:
                if os.path.lexists(target):
                    os.remove(target)
                os.symlink(link_target, target)
            except OSError as e:
                print(f'[SDCPP] symlink {info.filename} -> {link_target}: {e}')


def _verify_engine_file(path):
    """Проверка магии файла: ELF (Linux) / MZ (Windows).

    Ловит усечённые/битые файлы: сломанные симлинки, оборванные скачивания."""
    try:
        with open(path, 'rb') as f:
            head = f.read(4)
        if os.name == 'nt':
            return head[:2] == b'MZ'
        return head[:4] == b'\x7fELF'
    except OSError:
        return False


def _manifest():
    try:
        with open(MANIFEST_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_manifest(files):
    try:
        with open(MANIFEST_FILE, 'w', encoding='utf-8') as f:
            json.dump({'files': files}, f, indent=2)
    except OSError as e:
        print(f'[SDCPP] Cannot write manifest: {e}')


def _remove_tracked_files():
    manifest = _manifest().get('files', [])
    for name in manifest:
        p = os.path.join(SDCPP_DIR, name)
        try:
            if os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass


def _installed_ok():
    dll = _get_dll_path()
    return os.path.isfile(dll) and _read_version_file() is not None


def ensure_engine(progress_cb=None, force_update=False):
    """Проверяет/устанавливает/обновляет движок. Возвращает (dll_path, tag).

    Сеть недоступна → используем установленную версию (если есть); иначе исключение.
    Ошибка обновления при существующем движке → продолжаем со старой версией.
    Установленный файл с битой магией (усечён/сломанный симлинк) → пере-скачивание."""
    os.makedirs(SDCPP_DIR, exist_ok=True)
    current_tag = None
    if _installed_ok():
        if _verify_engine_file(_get_dll_path()):
            current_tag = _read_version_file()
        else:
            print('[SDCPP] Installed engine file is corrupted/truncated — will re-download.')
    latest_tag = None
    try:
        latest_tag = fetch_latest_tag()
    except Exception as e:
        print(f'[SDCPP] Cannot check latest release ({e}).')
        if current_tag:
            return _get_dll_path(), current_tag
        raise RuntimeError(
            'stable-diffusion.cpp engine is not installed and GitHub is unreachable. '
            f'Place engine binaries manually into {SDCPP_DIR} (version.txt with the release tag).')

    if current_tag and current_tag == latest_tag and not force_update:
        return _get_dll_path(), current_tag

    # New release available (or nothing installed): download and replace.
    try:
        if current_tag:
            print(f'[SDCPP] Updating engine: {current_tag} -> {latest_tag}')
        else:
            print(f'[SDCPP] Installing engine: {latest_tag}')
        assets = _assets_for(latest_tag)
        tracked = list(_manifest().get('files', []))
        for url, filename in assets:
            dest_zip = os.path.join(SDCPP_DIR, filename)
            _download(url, dest_zip, progress_cb, label=filename)
        # Extract and track every file for clean future updates.
        extracted = []
        for _, filename in assets:
            _unzip(os.path.join(SDCPP_DIR, filename), SDCPP_DIR)
            extracted.append(filename)
            with zipfile.ZipFile(os.path.join(SDCPP_DIR, filename), 'r') as z:
                extracted += z.namelist()
        # Remove previous engine files that are not part of the new set (dedup by basename).
        old_set = {os.path.basename(f) for f in tracked}
        new_set = {os.path.basename(f) for f in extracted}
        for name in sorted(old_set - new_set):
            p = os.path.join(SDCPP_DIR, name)
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass
        _write_manifest(extracted)
        # Clean downloaded zips to save disk (they are large).
        for _, filename in assets:
            try:
                os.remove(os.path.join(SDCPP_DIR, filename))
            except OSError:
                pass
        _write_version_file(latest_tag)
        dll = _get_dll_path()
        if not os.path.isfile(dll):
            raise RuntimeError(f'Engine archive did not contain {_engine_dll_name()}')
        if not _verify_engine_file(dll):
            raise RuntimeError(f'Engine file failed magic check ({dll}) — archive corrupted?')
        return dll, latest_tag
    except Exception as e:
        traceback.print_exc()
        if current_tag and _installed_ok():
            print(f'[SDCPP] Update failed ({e}); keeping installed version {current_tag}.')
            return _get_dll_path(), current_tag
        raise


def engine_status():
    """(tag, dll_path, exists) for UI notices."""
    tag = _read_version_file()
    dll = _get_dll_path()
    return tag, dll, os.path.isfile(dll)


# ---------------------------------------------------------------------------
# MinGW fallback (dormant: used only for source builds, which option C avoids)
# ---------------------------------------------------------------------------

def ensure_mingw(progress_cb=None):
    """Скачать портативный MinGW (WinLibs) в mingw/ — только если он отсутствует.

    Возвращается путь к директории с bin/ или None при ошибке. Вызывается только
    из fallback-пути (сборка движка из исходников), не на каждом старте.
    """
    bin_dirs = []
    if os.path.isdir(MINGW_DIR):
        for root_dir, _dirs, files in os.walk(MINGW_DIR):
            if any(f in files for f in ('gcc.exe', 'x86_64-w64-mingw32-gcc.exe', 'gcc')):
                bin_dirs.append(root_dir)
        if bin_dirs:
            return bin_dirs[0]
    try:
        data = _github_json(MINGW_API_LATEST)
        assets = [a for a in data.get('assets', [])
                  if a.get('name', '').endswith('.zip') and 'x86_64' in a.get('name', '')]
        if not assets:
            raise RuntimeError('No mingw zip asset found in latest WinLibs release.')
        asset = min(assets, key=lambda a: a.get('size', 1 << 62))
        url = asset['browser_download_url']
        dest_zip = os.path.join(MINGW_DIR, asset['name'])
        _download(url, dest_zip, progress_cb, label=asset['name'])
        _unzip(dest_zip, MINGW_DIR)
        try:
            os.remove(dest_zip)
        except OSError:
            pass
        for root_dir, _dirs, files in os.walk(MINGW_DIR):
            if any(f in files for f in ('gcc.exe', 'x86_64-w64-mingw32-gcc.exe')):
                return root_dir
        return MINGW_DIR
    except Exception as e:
        print(f'[SDCPP] MinGW download failed: {e}')
        return None
