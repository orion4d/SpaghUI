"""Depth weight selection and strict, local state-dictionary loading."""
from model_paths import roots, relative_choice

FOLDERS = {
    "depth_anything_v2": ("depthanything", "depth_anything_v2"),
    "depth_anything_3": ("depthanything3", "depth_anything_3"),
    "video_depth_anything": ("video_depth_anything", "videodepthanything"),
}
SUFFIXES = (".safetensors", ".pth", ".pt")


def directories(kind):
    diffusion = roots("diffusion_models")
    family = {"depth_anything_v2": "v2", "depth_anything_3": "v3", "video_depth_anything": "video"}[kind]
    for root in diffusion:
        yield root / "depth_anything" / family
    for name in FOLDERS[kind]:
        yield from roots(name)
    for root in diffusion:
        yield root / "depth_anything"
        if kind == "depth_anything_v2":
            yield root / "controlnet_aux"


def selection(file):
    return relative_choice("diffusion_models", file)


def listing(kind, saved):
    # Only scan dedicated folders and the last folder chosen by this user.
    files = {}
    for folder in dict.fromkeys([saved, *directories(kind)]):
        if not folder:
            continue
        try:
            for file in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
                if file.suffix.lower() not in SUFFIXES or not file.is_file():
                    continue
                name = file.stem.lower()
                if folder != saved:
                    if folder.name == "controlnet_aux" and "depth_anything" not in name:
                        continue
                    if folder.name == "depth_anything":
                        video = "video" in name
                        da3 = "da3" in name or "anything_3" in name
                        if video != (kind == "video_depth_anything") or da3 != (kind == "depth_anything_3"):
                            continue
                files.setdefault(selection(file), file.name)
        except (OSError, ValueError, RuntimeError):
            continue
    return [{"path": path, "name": label} for path, label in files.items()]


def read_state(path):
    import torch
    from safetensors.torch import load_file

    if path.suffix.lower() == ".safetensors":
        return load_file(str(path), device="cpu")
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError("Choose .safetensors, .pth or .pt weights.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model", state))
    if not isinstance(state, dict) or not state or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError("Expected a PyTorch tensor state dictionary.")
    return {k.removeprefix("module."): v for k, v in state.items()}


def width_of(state, key, family, sizes=(384, 768, 1024, 1536)):
    tensor = state.get(key)
    if tensor is None or tensor.ndim != 3 or tensor.shape[-1] not in sizes:
        raise ValueError(f"Incompatible {family} weights. Check the model family and variant.")
    return tensor.shape[-1]
