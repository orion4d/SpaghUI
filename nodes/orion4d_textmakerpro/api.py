from pathlib import Path
from node_extensions import Routes, web
ROUTES = Routes()


@ROUTES.get("/textmakerpro/storage")
async def storage(request):
    from .textmakerpro import CREATIONS_DIR, RENDERED_DIR
    return web.json_response({"creationsDirectory": str(Path(CREATIONS_DIR).resolve()),
                              "renderedDirectory": str(Path(RENDERED_DIR).resolve())})
