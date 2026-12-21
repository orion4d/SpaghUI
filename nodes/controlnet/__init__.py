"""Backend-neutral graph nodes. No changes to the prompt cache or KSampler."""
from dataclasses import dataclass, fields, replace
from weakref import ReferenceType, ref

from PIL import Image

from color_models import display_image
from diffusion.extensions import get_backend
from diffusion.values import COMPONENT_FOLDERS, QwenCheckpoint, component
from graph_values import DeferredOutput, Series
from utility_fields import choice, number, slot, text, utility

from .paths import resolve_weights
from .preprocessors import MODE_KEY, NODES as PREPROCESSORS

# The checkpoint picker looks up the node's output kind in this registry.
COMPONENT_FOLDERS.setdefault("controlnet", "diffusion_models")

MODES = (
    ("auto", "Auto · from preprocessor"), ("canny", "Canny"), ("depth", "Depth"),
    ("openpose", "OpenPose"), ("lineart", "Lineart"), ("segmentation", "Segmentation"),
    ("softedge", "Soft edge / Scribble"), ("normal", "Normal map"),
)


@dataclass(frozen=True)
class Guide:
    network: QwenCheckpoint
    image: Image.Image | ReferenceType
    mode: str
    strength: float
    start: float
    end: float

    def pixels(self):
        image = self.image() if isinstance(self.image, ReferenceType) else self.image
        if image is None:
            raise ValueError("This guide has expired. Run Apply ControlNet again.")
        return image


@dataclass(frozen=True)
class GuidedModel(QwenCheckpoint):
    controls: tuple[Guide, ...] = ()
    guides_aligned: bool = False

    def for_full_frame(self):
        # Tiled samplers need their own crop for each guide.
        return replace(self, guides_aligned=True)


def load(path):
    # Residency follows the diffusion model used for sampling.
    network = QwenCheckpoint.from_path("controlnet", str(resolve_weights(path)), 0, 0)
    if not getattr(get_backend(network.family), "control_modes", None):
        raise ValueError(f"{network.path.name} is not a supported ControlNet. Choose a ControlNet Union file.")
    return network


def apply(model, controlnet, image, mode, strength, start, end, *, node_context=None):
    model = component(model, "diffusion_model")
    if strength == 0:
        return model
    if start >= end:
        raise ValueError("Apply ControlNet needs Start below End. Set Strength to 0 to disable the guide.")
    network = component(controlnet(), "controlnet")
    backend = get_backend(network.family)
    if model.family != network.family or not getattr(backend, "control_modes", None):
        raise ValueError(f"ControlNet {network.path.name} is incompatible with {model.path.name}.")
    if not isinstance(model, GuidedModel):
        model = GuidedModel(**{f.name: getattr(model, f.name) for f in fields(QwenCheckpoint)})

    def attach(hint, *, borrow=False):
        if not isinstance(hint, Image.Image):
            raise ValueError("Connect a control image or a preprocessor.")
        # A lazy series bypasses the evaluator's per-image color conversion.
        hint = display_image(hint)
        selected = hint.info.get(MODE_KEY) if mode == "auto" else mode
        if not selected:
            raise ValueError("Connect a ControlNet preprocessor directly or choose a mode for an external map.")
        if selected not in backend.control_modes:
            raise ValueError(f"ControlNet {network.path.name} does not support {selected}.")
        guide = Guide(network, hint, selected, strength, start, end)
        if borrow:
            # The volatile output owns the pixels until the graph finishes.
            # A cached cluster relay only retains the lightweight descriptor.
            return DeferredOutput(lambda: replace(model, controls=(
                *model.controls, replace(guide, image=ref(guide.image)))))
        return replace(model, controls=(*model.controls, guide))

    # Lazy ports only receive a single item when another input already drives the batch.
    hints = image()
    if isinstance(hints, Series):
        return Series(hints.length, lambda index: attach(hints.item(index)))
    # Series items can outlive their producer's single-item cache.
    sequence = any(not isinstance(g.image, ReferenceType) for g in model.controls)
    return attach(hints, borrow=node_context is not None and not sequence)


NODES = {
    "load_controlnet": utility(
        "Load ControlNet", "ControlNet", load,
        (text("path", "ControlNet", socket=False, maximum=4096),),
        (("out", "ControlNet", "controlnet"),), editor="checkpoint",
        category="Diffusion", icon="▰", volatile=True,
        description="Select Xinsir Union or ProMax from diffusion_models/controlnet or Browse to a ControlNet file."),
    "apply_controlnet": utility(
        "Apply ControlNet", "ControlNet", apply, (
            slot("model", "Model", "diffusion_model", accepts=("diffusion_model", "diffusion_models")),
            slot("controlnet", "ControlNet", "controlnet", lazy=True),
            slot("image", "Control image", "image", lazy=True),
            choice("mode", "Mode", "auto", MODES),
            number("strength", "Strength", 0.8, minimum=0, maximum=3, step=.05),
            number("start", "Start", 0., minimum=0, maximum=1, step=.01),
            number("end", "End", 1., minimum=0, maximum=1, step=.01),
        ), (("out", "Model", "diffusion_model"),), category="Diffusion", icon="◎", volatile=True,
        description="Insert between the model loader and KSampler. Auto reads the preprocessor type. "
                    "For external maps select a mode. Start and End are fractions of the sampling steps. "
                    "Chain multiple guides from the same Union file or use zero strength to bypass."),
    **PREPROCESSORS,
}


# The two lazy inputs are missing from the initial graph key. Include the
# qualified node ID so parallel guides stay distinct even inside clusters.
NODES["apply_controlnet"] = replace(NODES["apply_controlnet"], uses_node_context=True)
