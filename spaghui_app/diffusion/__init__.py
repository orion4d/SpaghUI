"""Inference components shared by diffusion nodes."""


def qwen_runtime():
    try:
        from .qwen21 import runtime
    except (ImportError, OSError) as exc:
        raise ValueError(f"Qwen runtime is unavailable. Check the diffusion setup in README.md ({exc}).") from exc
    return runtime
