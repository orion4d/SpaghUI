"""Strict CPU loading for the optional preprocessor weights."""


def load(path, factory, label):
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    with torch.device("meta"):
        model = factory()
    try:
        state = load_file(str(path), device="cpu")
        for key, tensor in state.items():
            if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16) and not (
                key.endswith(".num_batches_tracked") and tensor.dtype == torch.int64
            ):
                raise ValueError(f"{label} · unsupported weight type at {key}.")
        model.load_state_dict(state, strict=True, assign=True)
    except (OSError, RuntimeError, SafetensorError) as exc:
        raise ValueError(f"{path.name} · Select {label} from Models → ControlNet.") from exc
    return model.eval().requires_grad_(False).float()
