"""Standalone local image generation and editing pack."""
from node_extensions import Routes, web

from diffusion.extensions import register
from .modular import backend as zimage_backend
from .moss_modular import backend as moss_backend
from .qwen_edit import backend as qwen_edit_backend, definition as qwen_edit_definition
from .klein import KleinBackend, Flux2VAEBackend, definitions as klein_definitions

register("zimage", zimage_backend)
register("klein4", KleinBackend("klein4"))
register("klein9", KleinBackend("klein9"))
register("flux2", Flux2VAEBackend())
register("moss", moss_backend)
register("qwen21_edit", qwen_edit_backend)

ROUTES=Routes()
WEB_MODULES = {"klein_text_encode": "native.js", "flux2_empty_latent": "native.js", "qwen21_text_encode": "native.js"}



NODES={
 **klein_definitions(),
 "qwen21_text_encode":qwen_edit_definition(),
}


@ROUTES.post("/api/image-models/files")
async def listing(request):
    from .files import listing
    data=await request.json()
    return web.json_response(listing(data["kind"],data["variant"]))


@ROUTES.post("/api/image-models/pick")
async def pick(request):
    from .files import pick
    return web.json_response(pick((await request.json()).get("path","")))


@ROUTES.post("/api/image-models/release")
async def release(request):
    from .runtime import release
    release()
    return web.json_response({"released":True})
