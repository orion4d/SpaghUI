"""Workflow values for the Qwen Image 2.1 text-to-image nodes."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app_paths import PROJECT_ROOT
from model_paths import resolve_model
from .extensions import detect_family


CHECKPOINTS = (
    ("diffusion_models", "qwen_image_2.1_turbo_int8_convrot.safetensors"),
    ("text_encoders", "qwen3vl_8b_int8_convrot.safetensors"),
    ("vae", "qwen_image_2.1_vae_bf16.safetensors"),
)
COMPONENT_FOLDERS = dict(zip(("diffusion_model", "text_encoder", "vae"), (item[0] for item in CHECKPOINTS)))
MODEL_ROOT = PROJECT_ROOT / "models"


@lru_cache(maxsize=32)
def checkpoint_family(path, signature, kind):
    from contextlib import ExitStack
    from safetensors import safe_open, SafetensorError

    with ExitStack() as stack:
        try:
            checkpoint = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        except SafetensorError:
            # Keep strict behavior for every existing image backend. Only H3's
            # validated read-only fallback may recognize a trailing-byte file.
            if kind != "text_encoder":
                raise
            from .extensions import get_backend
            backend = get_backend("minimax_h3")
            if backend is None:
                raise
            from .minimax_h3.safetensors_io import open_h3_checkpoint
            with open_h3_checkpoint(path) as reader:
                if backend.matches(reader, set(reader.keys()), kind):
                    return "minimax_h3"
            raise
        keys = set(checkpoint.keys())
        if family := detect_family(checkpoint, keys, kind):
            return family
        if kind == "diffusion_model" and {"positive_conditioning", "negative_conditioning", "vid_in.proj.weight"} <= keys:
            return "seedvr2"
        if kind == "vae" and "decoder.up_blocks.2.upsamplers.0.upscale_conv.weight" in keys:
            return "seedvr2"
        if kind == "diffusion_model" and "txtfusion.projector.weight" in keys:
            return "krea2"
        if kind == "text_encoder" and "model.embed_tokens.weight" in keys:
            if checkpoint.get_slice("model.embed_tokens.weight").get_shape()[1] == 2560:
                return "krea2"
        if kind == "text_encoder" and "model.language_model.embed_tokens.weight" in keys:
            if checkpoint.get_slice("model.language_model.embed_tokens.weight").get_shape() == [151936, 2560]:
                return "krea2"
        if kind == "vae" and "decoder.conv1.weight" in keys:
            if checkpoint.get_slice("decoder.conv1.weight").get_shape()[1] == 16:
                return "krea2"
    return "qwen21"


@dataclass(frozen=True)
class LoraAdapter:
    path: Path
    signature: tuple[int, int, int]
    strength: float


@dataclass(frozen=True)
class QwenCheckpoint:
    kind: str
    path: Path
    signature: tuple[int, int]
    vram_gib: float
    ram_gib: float
    loras: tuple[LoraAdapter, ...] = ()
    memory_mode: str = "dynamic"

    @classmethod
    def from_path(cls, kind, filename, vram, ram, memory_mode="dynamic"):
        if not filename.strip():
            raise ValueError("Choose a checkpoint file.")
        path = Path(filename.strip()).expanduser()
        if not path.is_absolute():
            path = resolve_model(COMPONENT_FOLDERS[kind], path)
        if path.suffix.lower() != ".safetensors" or not path.is_file():
            raise ValueError(f"Checkpoint file not found · {path}")
        stamp = path.stat()
        if memory_mode not in {"dynamic", "resident"}:
            raise ValueError("Choose a valid memory mode.")
        return cls(kind, path, (stamp.st_mtime_ns, stamp.st_size), vram, ram, memory_mode=memory_mode)

    @property
    def identity(self):
        return self.path, self.signature

    @property
    def family(self):
        return checkpoint_family(self.path, self.signature, self.kind)


@dataclass(frozen=True)
class QwenModels:
    paths: tuple[Path, ...]
    signatures: tuple[tuple[int, int], ...]
    vram_gib: float
    ram_gib: float

    def component(self, kind):
        index = tuple(COMPONENT_FOLDERS).index(kind)
        return QwenCheckpoint(kind, self.paths[index], self.signatures[index], self.vram_gib, self.ram_gib)

    @classmethod
    def from_directory(cls, directory, vram_gib, ram_gib):
        root = Path(directory).expanduser() if directory else MODEL_ROOT
        if not root.is_absolute():
            root = MODEL_ROOT.parent / root
        paths = (tuple(root.joinpath(*checkpoint).absolute() for checkpoint in CHECKPOINTS) if directory
                 else tuple(resolve_model(folder, name) for folder, name in CHECKPOINTS))
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing checkpoint: {path}")
        stamps = tuple(path.stat() for path in paths)
        return cls(paths, tuple((stat.st_mtime_ns, stat.st_size) for stat in stamps), vram_gib, ram_gib)


def component(value, kind):
    if isinstance(value, QwenModels):
        return value.component(kind)
    if not isinstance(value, QwenCheckpoint) or value.kind != kind:
        raise ValueError(f"Connect a compatible {kind.replace('_', ' ')}.")
    return value


@dataclass(frozen=True)
class QwenConditioning:
    signature: tuple[Path, tuple[int, int]]
    embeddings: object
    family: str = "qwen21"


@dataclass(frozen=True)
class QwenLatent:
    width: int
    height: int
    samples: object = None
    family: str | None = None
