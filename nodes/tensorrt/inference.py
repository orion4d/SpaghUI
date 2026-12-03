"""Run a TensorRT image engine with PyTorch CUDA buffers."""

from functools import lru_cache
from pathlib import Path

from PIL import Image


@lru_cache(maxsize=2)
def load_engine(path: Path, fingerprint):
    try:
        import tensorrt as trt
        import torch
    except (ImportError, OSError) as exc:
        raise ValueError("Installe TensorRT et PyTorch avec CUDA. Voir README.md.") from exc
    if not torch.cuda.is_available():
        raise ValueError("PyTorch could not find a CUDA GPU.")
    torch.cuda.init()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise ValueError("Moteur TensorRT incompatible. Reconstruis-le avec le runtime local.")
    context = engine.create_execution_context()
    if context is None:
        raise ValueError("TensorRT could not create a CUDA context.")
    names = [engine.get_tensor_name(index) for index in range(engine.num_io_tensors)]
    inputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    outputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("This node requires exactly one image input and one image output.")
    return trt, torch, logger, runtime, engine, context, inputs[0], outputs[0]


def upscale(image, path, fingerprint):
    trt, torch, _, _, engine, context, input_name, output_name = load_engine(path, fingerprint)
    dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
    input_dtype = dtypes.get(engine.get_tensor_dtype(input_name))
    output_dtype = dtypes.get(engine.get_tensor_dtype(output_name))
    if input_dtype is None or output_dtype is None:
        raise ValueError("Model tensors must use FP32 or FP16.")
    for name in (input_name, output_name):
        if (engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
            raise ValueError("TensorRT requires linear CUDA image tensors.")

    fixed = tuple(engine.get_tensor_shape(input_name))
    if len(fixed) != 4 or fixed[0] not in (1, -1) or fixed[1] not in (3, -1):
        raise ValueError("The input must be NCHW RGB with a batch size of 1.")
    shape = (1, 3, image.height, image.width)
    if any(expected != -1 and expected != actual for expected, actual in zip(fixed, shape)):
        raise ValueError(f"The model expects {fixed}. Resize the image before this node.")
    if not context.set_input_shape(input_name, shape):
        raise ValueError(f"Dimensions {image.width} × {image.height} hors du profil TensorRT 0.")

    out_shape = tuple(context.get_tensor_shape(output_name))
    if len(out_shape) != 4 or out_shape[:2] != (1, 3) or min(out_shape) <= 0:
        raise ValueError("The output must be an NCHW RGB image tensor with known dimensions.")
    if out_shape[2] * out_shape[3] > 24_000_000:
        raise ValueError("TensorRT output exceeds 24 megapixels.")
    with torch.inference_mode():
        packed = bytearray(image.convert("RGB").tobytes())
        source = torch.frombuffer(packed, dtype=torch.uint8).reshape(image.height, image.width, 3)
        source = source.permute(2, 0, 1).unsqueeze(0).contiguous()
        source = source.to(device="cuda", dtype=input_dtype).div_(255)
        result = torch.empty(out_shape, device="cuda", dtype=output_dtype)
        stream = torch.cuda.current_stream()
        if not (context.set_tensor_address(input_name, source.data_ptr())
                and context.set_tensor_address(output_name, result.data_ptr())):
            raise ValueError("Could not connect GPU buffers to TensorRT.")
        if not context.execute_async_v3(stream_handle=stream.cuda_stream):
            raise ValueError("TensorRT inference failed.")
        # Transfer once, after conversion to 8-bit RGB on the GPU.
        result = result[0].float().nan_to_num().clamp_(0, 1).mul_(255).round_()
        result = result.to(torch.uint8).permute(1, 2, 0).contiguous().cpu()
    output = Image.frombytes("RGB", (out_shape[3], out_shape[2]), result.numpy().tobytes())
    output.putalpha(image.getchannel("A").resize(output.size, Image.Resampling.BILINEAR))
    return output
