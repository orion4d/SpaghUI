"""Persistent, read-only search paths for local and shared model libraries."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from app_paths import PROJECT_ROOT

MODEL_ROOT = PROJECT_ROOT / 'models'
SETTINGS = PROJECT_ROOT / 'data' / 'model_paths.json'
LOCK = RLock()
# Canonical folders plus existing ComfyUI/SpaghUI spellings.
FOLDERS = {
    'diffusion_models': ('Diffusion models', ('diffusion_models', 'unet')),
    'text_encoders': ('Text encoders', ('text_encoders', 'clip')),
    'vae': ('VAE', ('vae',)),
    'loras': ('LoRA', ('loras',)),
    'upscale_models': ('Image upscalers', ('upscale_models', 'upscale')),
    'latent_upscale_models': ('Latent upscalers', ('latent_upscale_models',)),
    'BiRefNet': ('BiRefNet / background removal', ('BiRefNet', 'RMBG/BiRefNet')),
}


def canonical(folder):
    for key, (_, aliases) in FOLDERS.items():
        if folder in aliases:
            return key
    if not isinstance(folder, str) or not folder or Path(folder).name != folder or folder in {'.', '..'} or '\\' in folder or ':' in folder:
        raise ValueError('Invalid model folder.')
    return folder


def categories(extra=()):
    result = {key: label for key, (label, _) in FOLDERS.items()}
    for folder in extra:
        key = canonical(folder)
        result.setdefault(key, key.replace('_', ' ').capitalize())
    return result


def read_settings():
    with LOCK:
        try:
            data = json.loads(SETTINGS.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {'root': '', 'folders': {}}
        if not isinstance(data, dict) or not isinstance(data.get('root'), str) or not isinstance(data.get('folders'), dict):
            raise ValueError('Invalid model paths settings. Repair or reset data/model_paths.json.')
        for value in [data['root'], *data['folders'].values()]:
            if not isinstance(value, str) or (value and not Path(value).is_absolute()):
                raise ValueError('Invalid saved model directory path.')
        return data


def _directory(value):
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError('Invalid model directory path.')
    value = value.strip().strip('"')
    if not value:
        return ''
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f'Choose an existing absolute directory: {value}')
    return str(path.resolve())


def save_settings(data, extra=()):
    if not isinstance(data, dict) or set(data) != {'root', 'folders'} or not isinstance(data['folders'], dict):
        raise ValueError('Invalid model paths settings.')
    allowed = categories(extra)
    if not set(data['folders']) <= set(allowed):
        raise ValueError('Unknown model directory category.')
    clean = {'root': _directory(data['root']), 'folders': {}}
    for key, value in data['folders'].items():
        if directory := _directory(value):
            clean['folders'][key] = directory
    with LOCK:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=SETTINGS.parent, prefix='.model-paths-', delete=False) as pending:
            temp = Path(pending.name)
        try:
            with temp.open('w', encoding='utf-8') as stream:
                json.dump(clean, stream, indent=2, ensure_ascii=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(SETTINGS)
        finally:
            temp.unlink(missing_ok=True)
    return status(extra)


def roots(folder, data=None):
    key = canonical(folder)
    aliases = FOLDERS.get(key, (key, (key,)))[1]
    names = (folder, *(name for name in aliases if name != folder))
    if data is None:
        data = read_settings()
    # Local files keep precedence so existing relative workflows stay stable.
    candidates = [MODEL_ROOT / name for name in names]
    override = data['folders'].get(key)
    if override:
        candidates.append(Path(override))
    elif data['root']:
        candidates.extend(Path(data['root']) / name for name in names)
    result = []
    for path in candidates:
        try:
            path = path.resolve()
        except (OSError, RuntimeError):
            continue
        if path not in result:
            result.append(path)
    return result


def status(extra=()):
    data = read_settings()
    return {**data, 'localRoot': str(MODEL_ROOT), 'categories': [
        {'key': key, 'label': label, 'directories': [
            {'path': str(path), 'available': path.is_dir()} for path in roots(key, data)]}
        for key, label in categories(extra).items()]}


def _relative(value):
    # Workflows can be shared between Windows and Linux.
    path = Path(str(value).replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts or any(':' in part for part in path.parts):
        raise ValueError('Use a relative model path without parent traversal, or Browse for an absolute file.')
    return path


# These three bundled examples used different paths before the depth library
# was split by family. Prefer an explicit selection over either fallback.
_DEPTH_MOVES = {
    "controlnet_aux/depth_anything_v2_small.safetensors": "depth_anything/v2/depth_anything_v2_small.safetensors",
    "depth_anything/da3-small.safetensors": "depth_anything/v3/da3-small.safetensors",
    "depth_anything/video_depth_anything_vits.safetensors": "depth_anything/video/video_depth_anything_vits.safetensors",
}
_DEPTH_ALIASES = {**_DEPTH_MOVES, **{v: k for k, v in _DEPTH_MOVES.items()}}


def resolve_model(folder, value, *, data=None):
    path = Path(str(value).strip()).expanduser()
    if path.is_absolute():
        return path.resolve()
    relative = _relative(value)
    directories = roots(folder, data)
    fallback = None
    for root in directories:
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root):
            continue
        if fallback is None:
            fallback = candidate
        if candidate.is_file():
            return candidate
    if fallback is None:
        raise ValueError('Relative model path escapes the configured directories. Use Browse for an absolute file.')
    if folder == "diffusion_models":
        alias = _DEPTH_ALIASES.get(relative.as_posix().casefold())
        if alias:
            for root in directories:
                candidate = (root / alias).resolve()
                if candidate.is_relative_to(root) and candidate.is_file():
                    return candidate
    # Keep the loader's useful missing-file error with its conventional path.
    return fallback


def resolve_project_model(value, *, data=None):
    path = Path(str(value).strip()).expanduser()
    if path.is_absolute():
        return path.resolve()
    relative = _relative(value)
    for key, (_, aliases) in FOLDERS.items():
        for alias in aliases:
            prefix = Path(alias)
            if relative.is_relative_to(prefix):
                return resolve_model(alias, relative.relative_to(prefix), data=data)
    candidate = (MODEL_ROOT / relative).resolve()
    if not candidate.is_relative_to(MODEL_ROOT.resolve()):
        raise ValueError('Invalid relative model path.')
    return candidate


def preferred_directory(folder):
    data = read_settings()
    available = roots(folder, data)
    key = canonical(folder)
    if data['folders'].get(key):
        preferred = Path(data['folders'][key])
    elif data['root']:
        preferred = Path(data['root']) / folder
        for path in available:
            if path.is_relative_to(Path(data['root']).resolve()) and path.is_dir():
                preferred = path
                break
    else:
        preferred = available[0]
    if preferred.is_dir():
        return preferred
    return next((path for path in available if path.is_dir()), MODEL_ROOT)


def relative_choice(folder, file, *, data=None):
    file = Path(file).resolve()
    for root in roots(folder, data):
        if file.is_relative_to(root):
            relative = file.relative_to(root).as_posix()
            if resolve_model(folder, relative, data=data) == file:
                return relative
    # A same-name local model wins; keep absolute selection in that case.
    return str(file)


def list_models(folder, extensions=('.safetensors',), *, data=None):
    found = {}
    for root in roots(folder, data):
        if not root.is_dir():
            continue
        for directory, subdirs, files in os.walk(root, followlinks=False):
            directory = Path(directory)
            subdirs[:] = [name for name in subdirs if not (directory / name).is_symlink()
                          and not getattr(directory / name, 'is_junction', lambda: False)()]
            for name in files:
                file = directory / name
                try:
                    if file.suffix.lower() not in extensions or not file.is_file() or not file.resolve().is_relative_to(root):
                        continue
                    relative = file.relative_to(root).as_posix()
                    # No duplicate menu entry when the identical relative name exists in both libraries.
                    found.setdefault(os.path.normcase(relative), relative)
                except (OSError, RuntimeError):
                    continue
    return sorted(found.values(), key=str.casefold)
