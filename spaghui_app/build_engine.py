"""Build a TensorRT engine from an ONNX image model."""
import argparse
from pathlib import Path


def make_demo(path):
    from onnx import TensorProto, checker, helper, save
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 256, 256])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 512, 512])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [4], [1., 1., 2., 2.])
    resize = helper.make_node("Resize", ["image", "", "scales"], ["output"], mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor")
    graph = helper.make_graph([resize], "resize_demo", [image], [output], [scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(model, path)


def build(source, target, sizes):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source.resolve())):
        details = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise ValueError(f"Could not read the ONNX model.\n{details}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024 * 1024)
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise ValueError("This node requires one image input and one image output.")
    tensor = network.get_input(0)
    if -1 in tensor.shape:
        if sizes is None:
            raise ValueError("The model has dynamic dimensions. Use --sizes to specify them.")
        profile = builder.create_optimization_profile()
        shapes = [(1, 3, size, size) for size in sizes]
        if not profile.set_shape(tensor.name, *shapes) or config.add_optimization_profile(profile) < 0:
            raise ValueError("The profile is incompatible with the model dimensions.")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise ValueError("TensorRT did not produce an engine.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(plan))
    print(f"Created engine at {target}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="ONNX model")
    cli.add_argument("target", type=Path, help="Output .engine file in models/")
    cli.add_argument("--demo", action="store_true", help="Create the demo ONNX model")
    cli.add_argument("--sizes", nargs=3, type=int, metavar=("MIN", "OPT", "MAX"))
    args = cli.parse_args()
    try:
        if args.sizes and (min(args.sizes) < 1 or args.sizes != sorted(args.sizes)):
            raise ValueError("Le profil requiert 0 < MIN ≤ OPT ≤ MAX.")
        if args.demo:
            if args.source.exists():
                raise ValueError("The ONNX file already exists. Choose another name or omit --demo.")
            make_demo(args.source)
        build(args.source, args.target, args.sizes)
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        cli.exit(1, f"{exc}\n")
