"""Run from a clean checkout with the usual CPU dependencies.

Development only: python -m pip install playwright==1.56.0
python -m playwright install chromium
python -B scripts/test_editor.py
Set SPAGHUI_TEST_BROWSER=chrome to use installed Chrome instead.
"""
import json
import os
import re
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def examples(page):
    files = sorted(f for f in (ROOT / "workflow").rglob("*.json") if "_perso" not in f.parts)
    assert files, "No example workflows"
    for file in files:
        graph = json.loads(file.read_text("utf-8-sig"))
        try:
            page.evaluate("""graph => {
                showWorkflow(graph, "Example", null, "", true);
                if (!nodes.length || !document.querySelector(".node")) throw Error("Empty graph");
                const saved = workflow();
                for (const {node} of graphNodes(saved)) {
                    if (missingNode(node)) throw Error("Missing node: " + node.type);
                }
                restoreWorkflow(saved);
                closeTab(activeTab);
            }""", graph)
        except Exception as exc:
            raise RuntimeError(f"Cannot open {file.relative_to(ROOT)}") from exc
    print(f"Opened and serialized {len(files)} workflows")


def library_search(page):
    field = page.locator("#library-search")
    controls = page.locator("#library-content")
    source = page.locator('#palette .catalog-entry[data-type="source"]')
    field.fill("image load")
    source.wait_for()
    controls.locator('[data-node-search-mode="prefix"]').click()
    source.wait_for(state="detached")
    field.fill("Load Im")
    source.wait_for()
    controls.locator('[data-node-search-mode="regex"]').click()
    field.fill("[")
    page.wait_for_selector('#library-search[aria-invalid="true"]')
    field.fill("^Load Image$")
    source.wait_for()
    assert field.get_attribute("aria-invalid") == "false"
    controls.locator('[data-node-search-mode="contains"]').click()
    field.fill("")
    page.click("#add-node")
    page.fill("#node-search", "image comparer")
    page.locator("#node-matches .node-match").first.wait_for()
    page.keyboard.press("Escape")
    page.locator("#node-menu").wait_for(state="hidden")
    print("Library and add-node search OK")


def compare_images(page):
    page.evaluate("""() => {
        const input = newNode("source", 0, 0, "demo");
        input.params.asset = "demo";
        const compare = newNode("image_comparer", 480, 0);
        compare.inputs = {image_a:"demo", image_b:"demo"};
        showWorkflow({version:1, nodes:[input, compare]}, "Compare");
    }""")
    page.click("#run")
    page.wait_for_function("""() => {
        const images = [...document.querySelectorAll(".comparer-layer img")];
        return images.length === 2 && images.every(img => img.naturalWidth > 0);
    }""")
    page.get_by_role("button", name="Swap A and B").click()
    status = page.locator(".comparer-controls .asset-hint")
    assert status.inner_text() == "B / A"
    page.get_by_role("button", name="Switch to toggle mode").click()
    assert status.inner_text() == "Image B"
    page.locator(".comparer-toggle").click()
    assert status.inner_text() == "Image A"
    print("Image comparison OK")


def graph_connections(page):
    page.evaluate("""() => {
        const source = newNode("source", 0, 0, "src");
        source.params.asset = "demo";
        const a = newNode("output", 500, 0, "left");
        const b = newNode("output", 980, 0, "right");
        showWorkflow({version: 1, nodes: [source, a, b]}, "Connections");
        const output = nodeById("left");
        if (link({node: "src", port: "width"}, output, "image") || output.inputs.image)
            throw Error("Incompatible connection accepted");
        const legacy = {version: 1, nodes: [{type: "kandinsky_imagesr", id: "sr", x: 0, y: 0,
            params: {model: "model.safetensors", vae: "vae.safetensors"}}]};
        const upgraded = restoreWorkflow(legacy);
        if (legacy.nodes.length !== 1 || upgraded.nodes.length !== 3 ||
            !upgraded.nodes[0].inputs.model || !upgraded.nodes[0].inputs.vae)
            throw Error("ImageSR loader migration");
        const missing = restoreWorkflow({version: 1, nodes: [
            {type: "offline_fixture", id: "unknown", x: 0, y: 0, params: {token: "private"}},
            {...a, inputs: {image: {node: "unknown", port: "result"}}}
        ]});
        if (Object.keys(missing.nodes[0].params).length || missing.nodes[1].inputs.image.port !== "result")
            throw Error("Missing port restoration");
        fit();
    }""")
    source = page.locator('.port[data-node="src"][data-port="out"]')
    left = page.locator('.port[data-node="left"][data-port="image"]')
    right = page.locator('.port[data-node="right"][data-port="image"]')
    source.drag_to(left)
    page.wait_for_function('nodeById("left").inputs.image === "src"')
    left.drag_to(right)
    page.wait_for_function('!nodeById("left").inputs.image && nodeById("right").inputs.image === "src"')
    page.evaluate("""() => {
        const paths = wires.querySelectorAll("path:not(.pending)");
        if (paths.length !== 1) throw Error("Wire count");
        const path = paths[0];
        const start = path.getPointAtLength(0);
        const end = path.getPointAtLength(path.getTotalLength());
        const a = pinPosition("src", "out", "out");
        const b = pinPosition("right", "image", "in");
        if (Math.hypot(start.x - a.x, start.y - a.y) > 1 || Math.hypot(end.x - b.x, end.y - b.y) > 1)
            throw Error("Misaligned wire");
    }""")
    right.click(button="right")
    page.wait_for_function('!nodeById("right").inputs.image && !wires.querySelector("path")')
    page.evaluate("""async () => {
        await applyHistory(true);
        if (nodeById("right").inputs.image !== "src") throw Error("Undo disconnect");
        closeTab(activeTab);
    }""")
    print("Port types, wire drag, reconnect, alignment, undo and workflow migration OK")


def canvas_interactions(page):
    page.evaluate("""() => {
        const input = newNode("source", 90, 90, "a");
        input.params.asset = "demo";
        const output = newNode("output", 540, 144, "b");
        output.inputs.image = "a";
        addTab("Canvas", {version: 1, nodes: [input, output], groups: []});
    }""")
    zoom = page.locator("#zoom")
    zoom.fill("125,5%")
    zoom.press("Enter")
    assert zoom.input_value() == "125.5%"
    zoom.fill("200")
    zoom.press("Escape")
    assert zoom.input_value() == "125.5%"
    zoom.fill("300")
    zoom.press("Enter")
    assert zoom.input_value() == "225%"
    page.click("#fit")
    assert page.evaluate("view.scale <= 1")
    board = page.locator("#board").bounding_box()
    x, y = int(board["x"]) + 10, int(board["y"]) + 10
    page.mouse.move(x, y)
    anchor = page.evaluate("([x,y]) => position(x,y)", [x, y])
    scale = page.evaluate("view.scale")
    page.mouse.wheel(0, -100)
    page.wait_for_function("previous => view.scale > previous", arg=scale)
    after = page.evaluate("([x,y]) => position(x,y)", [x, y])
    assert all(abs(anchor[k] - after[k]) < 0.01 for k in ("x", "y"))

    zoom.fill("100")
    zoom.press("Enter")
    page.evaluate("() => { view.x = view.y = 0; setTransform(); }")

    def drag(x, y, dx, dy, modifier=None):
        page.mouse.move(x, y)
        if modifier:
            page.keyboard.down(modifier)
        page.mouse.down()
        page.mouse.move(x + dx, y + dy, steps=4)
        page.mouse.up()
        if modifier:
            page.keyboard.up(modifier)

    drag(x, y, 560, 160, "Control")
    assert page.evaluate("selection.has('a') && selection.has('b') && marquee.hidden")
    title = page.locator('.node[data-id="a"] .node-caption').bounding_box()
    left, top = int(title["x"]) + 6, int(title["y"]) + 6
    drag(left, top, 24, 15, "Space")
    assert page.evaluate("view.x === 24 && view.y === 15 && !spaceDown && !drag")
    page.evaluate('byId("setting-snap-grid").checked = true')
    drag(left + 24, top + 15, 37, 17)
    page.evaluate('byId("setting-snap-grid").checked = false')
    assert page.evaluate("nodes.map(n => [n.x,n.y])") == [[126, 108], [576, 162]]
    assert page.evaluate("activeTab.undo.length === 1")
    page.keyboard.press("Control+z")
    assert page.evaluate("nodes.map(n => [n.x,n.y])") == [[90, 90], [540, 144]]
    page.keyboard.press("Control+y")
    assert page.evaluate("nodeById('b').x === 576 && selection.size === 2")
    page.locator('#alignment button').first.click()
    assert page.evaluate("nodeById('a').x === nodeById('b').x")
    page.keyboard.press("Control+z")
    page.keyboard.press("Control+g")
    assert page.evaluate("groups.length === 1 && selectedGroup === groups[0].id")
    page.keyboard.press("Control+z")
    assert page.evaluate("!groups.length && selection.size === 2 && activeTab.redo.length === 1")
    zoom.focus()
    zoom.press("Delete")
    zoom.press("Escape")
    assert page.evaluate("nodes.length === 2")
    page.keyboard.press("Control+a")
    # Keep the system clipboard untouched while exercising both document handlers.
    page.evaluate("""() => {
        const clipboardData = new DataTransfer();
        for (const type of ["copy", "paste"]) {
            const event = new ClipboardEvent(type, {clipboardData, cancelable: true, bubbles: true});
            if (document.body.dispatchEvent(event)) throw Error("Unhandled " + type);
        }
    }""")
    assert page.evaluate("""nodes.length === 4 && selection.size === 2 &&
        nodes[3].inputs.image === nodes[2].id && nodes[2].id !== "a" && !activeTab.redo.length""")
    page.keyboard.press("Delete")
    assert page.evaluate("nodes.length === 2 && nodeById('b').inputs.image === 'a'")
    page.evaluate("""() => {
        const dataTransfer = new DataTransfer();
        dataTransfer.setData(nodeMime, "output");
        const rect = board.getBoundingClientRect();
        const drop = new DragEvent("drop", {dataTransfer, bubbles: true, cancelable: true,
            clientX: rect.left + view.x + 450, clientY: rect.top + view.y + 180});
        board.dispatchEvent(drop);
    }""")
    assert page.evaluate("nodes.length === 3 && selectedNode().x === 450 && selectedNode().y === 180")
    page.keyboard.press("Control+z")
    assert page.evaluate("nodes.length === 2 && !drag")
    page.evaluate("closeTab(activeTab)")
    print("Canvas zoom, pan, marquee, snap, history, alignment, grouping, clipboard and drop OK")


def graph_editing(page):
    page.evaluate("""async () => {
        const input = newNode("source", 0, 0, "sample");
        input.params.asset = "demo";
        const preview = newNode("output", 480, 0, "preview");
        showWorkflow({version: 1, nodes: [input, preview]}, "Test");
        const before = snapshot();
        if (!link({node:"sample", port:"out"}, nodeById("preview"), "image")) throw Error("Link");
        recordChange(before);
        redraw();
        select("sample");
        removeSelected();
        if (nodeById("sample") || nodeById("preview").inputs.image) throw Error("Delete");
        await applyHistory(true);
        if (connection(nodeById("preview").inputs.image)?.node !== "sample") throw Error("Undo");
        await applyHistory(false);
        if (nodeById("sample")) throw Error("Redo");
        await applyHistory(true);
        selectNodes(["sample", "preview"]);
        encapsulateSelection();
        const cluster = nodes.find(n => n.type === "cluster");
        if (!cluster || cluster.graph.nodes.length < 2) throw Error("Cluster");
        dissolveCluster(cluster);
        if (connection(nodeById("preview").inputs.image)?.node !== "sample") throw Error("Dissolve");

        const dynamic = newNode("ideogram46_generate", 0, 0);
        dynamic.inputs.image2 = "sample";
        compactDynamicInputs({nodes:[dynamic]}, null);
        if (dynamic.inputs.image1 !== "sample" || dynamic.inputs.image2) throw Error("Dynamic ports");
    }""")
    page.click("#save")
    page.fill("#workflow-name", "Regression")
    page.click("#save-confirm")
    page.wait_for_function('activeTab.saved?.name === "Regression"')
    page.evaluate("""async () => {
        closeTab(activeTab);
        await openSavedWorkflow("Regression", "");
        if (connection(nodeById("preview").inputs.image)?.node !== "sample") throw Error("Reopen");
    }""")
    page.click("#run")
    frame = page.locator('.node[data-id="preview"] .asset-panel')
    frame.locator("img").wait_for()
    frame.locator('[aria-label="Zoom in"]').click()
    assert frame.locator(".image-zoom-scale").inner_text() == "125%"
    frame.get_by_text("Fit", exact=True).click()
    assert frame.locator(".image-zoom-scale").inner_text() == "100%"
    frame.locator(".inline-preview").dblclick()
    page.locator(".preview-fullscreen img").wait_for()
    page.keyboard.press("Escape")
    page.locator(".preview-fullscreen").wait_for(state="detached")
    print("Graph editing, save, reopen, CPU preview and zoom OK")


def job_queue(page):
    page.wait_for_function("!activeRun && !queuedJobs.size && latestQueue?.history.length > 0")
    page.click("#queue-toggle")
    page.click("#queue-history-clear")
    page.wait_for_function("latestQueue.history.length === 0")
    page.fill("#queue-batch", "2")
    page.click("#queue-add")
    page.wait_for_function("""() => latestQueue.history.length === 2 && !queuedJobs.size &&
        latestQueue.history.every(job => job.state === "completed" && job.hasResults)""")
    page.click("#queue-completed")
    assert page.locator("#queue-completed").get_attribute("aria-pressed") == "true"
    assert page.locator("#queue-jobs .queue-row").count() == 2
    page.locator("#queue-jobs button").first.click()
    page.wait_for_function('!byId("job-queue").matches(":popover-open") && activeTab.viewer?.image')
    assert page.locator("#queue-count").text_content() == "0"
    page.evaluate("""() => {
        drawStatusProgress({id: "test", state: "running", progress: 40,
            progressNode: {name: "Preview", percent: 80}});
        const panel = byId("run-progress");
        if (panel.hidden || panel.querySelector("progress").value !== 40 ||
            !panel.textContent.includes("Preview 80%")) throw Error("Run progress");
        drawStatusProgress(null);
        if (!panel.hidden) throw Error("Stale run progress");
    }""")
    page.click("#queue-toggle")
    page.fill("#queue-batch", "1")
    page.click("#queue-all")
    page.keyboard.press("Escape")
    print("Queue batch, history, completed jobs, result viewer and progress OK")


def workflow_round_trip(page):
    page.evaluate("""async () => {
        await openSavedWorkflow("Regression", "");
        await manageSavedWorkflow("rename", "Regression", {folder: "", newName: "Renamed"});
        if (activeTab.saved?.name !== "Renamed") throw Error("Workflow rename");
    }""")
    with page.expect_download() as download:
        page.evaluate("exportWorkflow(false)")
    assert download.value.suggested_filename == "Renamed.json"
    graph = json.loads(download.value.path().read_bytes())
    page.evaluate("""async graph => {
        await openWorkflowFile(new File([JSON.stringify(graph)], "Imported.json"));
        if (activeTab.label !== "Imported" || connection(nodeById("preview").inputs.image)?.node !== "sample")
            throw Error("Reload exported JSON");
        const unknown = {nodes: [{type: "missing_fixture", params: {key: "private"}}]};
        const clean = JSON.parse(cleanStoredSession(JSON.stringify({tabs: [{graph: unknown}]})));
        if (!clean.tabs[0].protectedOriginal || Object.keys(clean.tabs[0].graph.nodes[0].params).length)
            throw Error("Session privacy");
        persistSession();
    }""", graph)
    page.reload()
    page.wait_for_selector("#library-search:enabled", state="attached")
    page.wait_for_function('activeTab?.label === "Imported" && connection(nodeById("preview")?.inputs.image)?.node === "sample"')
    print("Workflow rename, JSON export/import, session privacy and restoration OK")


def node_editors(page):
    page.evaluate("""async () => {
        const input = newNode("primitive", 0, 0, "input");
        Object.assign(input.params, {mode: "text", text: "connected"});
        const target = newNode("text", 440, 0, "target");
        target.inputs.value = "input";
        const original = nodeWeb.get("text");
        let api, disposed = 0;
        nodeWeb.set("text", {render(panel, context) {
            api = context;
            panel.textContent = "Fixture";
            context.onDispose(() => disposed++);
        }});
        try {
            showWorkflow({version: 1, nodes: [input, target]}, "Extension");
            if (!api.isConnected("value") || api.getInputSource("value").id !== "input")
                throw Error("Editor source");
            if ((await api.resolveParams(["value"])).value !== "connected")
                throw Error("Connected parameter");
            const before = api.getParams().value;
            api.setParam("value", "ignored");
            if (api.getParams().value !== before) throw Error("Changed a connected field");
            const snapshot = api.getGraphSnapshot();
            snapshot.nodes[0].id = "modified";
            if (!nodeById("input")) throw Error("Mutable graph snapshot");
            const count = disposed;
            renderGraph();
            if (disposed !== count + 1) throw Error("Disposal on redraw");
            if (!api.editGraph({action:"mode", target:"target", mode:"mute"})) throw Error("Mode");
            await Promise.resolve();
            if (nodeById("target").mode !== "mute") throw Error("Mute");
            await applyHistory(true);
            if (nodeById("target").mode) throw Error("Undo mode");
        } finally {
            if (original) nodeWeb.set("text", original);
            else nodeWeb.delete("text");
            closeTab(activeTab);
        }
    }""")
    page.evaluate("""() => {
        const seed = newNode("seed", 0, 0, "seed");
        showWorkflow({version: 1, nodes: [seed]}, "Seed test");
        activeTab.lastSeeds.set("seed", 12345);
        redraw();
    }""")
    card = page.locator('.node[data-id="seed"]')
    card.get_by_role("button", name="Use last queued seed").click()
    assert page.evaluate('nodeById("seed").params.seed === 12345 && nodeById("seed").params.seed_mode === "fixed"')
    card.locator(".node-fold").click()
    assert card.locator(".node-local-actions").count() == 0
    card.locator(".node-fold").click()
    assert page.evaluate('nodeById("seed").params.seed === 12345')
    page.evaluate("closeTab(activeTab)")
    print("Editor inputs, extension lifecycle, graph edits, seed controls and folding OK")


def settings_and_console(page):
    page.click("#panel-settings")
    page.uncheck("#setting-grid")
    page.check("#setting-snap-grid")
    page.uncheck("#setting-resources")
    page.click("#toggle-properties")
    page.reload()
    page.wait_for_selector("#library-search:enabled", state="attached")
    assert page.is_visible("#settings-content")
    assert page.is_checked("#setting-snap-grid")
    assert page.locator("#board.grid-hidden").count() == 1
    assert page.is_hidden(".resource-gauges")
    assert page.is_hidden("#side-content")
    page.click("#toggle-properties")
    page.check("#setting-grid")
    page.uncheck("#setting-snap-grid")
    page.check("#setting-resources")
    assert page.is_visible(".resource-gauges")
    assert page.is_visible("#side-content")

    page.route("**/api/resources", lambda route: route.fulfill(json={"cpu": 27.8, "gpu": None}))
    page.evaluate("updateResources()")
    assert page.inner_text("#usage-cpu b") == "28%"
    assert page.get_attribute("#usage-gpu", "title") == "GPU · unavailable"
    page.unroute("**/api/resources")

    sample = {"reset": True, "cursor": 12, "entries": [{"level": "INFO", "text": "Test message"}]}
    page.route("**/api/logs?*", lambda route: route.fulfill(json=sample))
    page.click("#panel-console")
    page.wait_for_selector("#console-output .console-line.info")
    assert page.inner_text("#console-output") == "Test message"
    page.click("#toggle-library")
    assert page.get_attribute("#panel-console", "aria-expanded") == "false"
    page.unroute("**/api/logs?*")
    page.click("#panel-nodes")
    print("Verified display settings, dock layout, resource gauges and console")


def widgets(page):
    page.evaluate("""() => {
        const note = newNode("note", 480, 0);
        Object.assign(note.params, {note:"# Title\\n- **Text**\\n<img>", markdown:true});
        showWorkflow({version:1, nodes:[newNode("color_picker", 0, 0, "paint"), note]}, "Widgets");
    }""")
    assert page.locator(".note-preview h3").inner_text() == "Title"
    assert page.locator(".note-preview li strong").inner_text() == "Text"
    assert page.locator(".note-preview p").inner_text() == "<img>"
    field = page.locator(".node .color-hex input")
    field.fill("abc123")
    field.press("Enter")
    assert page.evaluate('nodeById("paint").params.hex') == "#ABC123"
    page.click(".node .color-eyedropper")
    assert page.evaluate("eyedropper !== null")
    page.keyboard.press("Escape")
    assert page.evaluate("eyedropper === null")
    page.evaluate("""() => showWorkflow({version:1, nodes:[newNode("load_vae", 0, 0)]},
                                        "Loader", null, "", true)""")
    page.click(".node-get-models")
    page.locator("#model-manager[open] .mm-file").first.wait_for()
    page.keyboard.press("Escape")
    page.locator(".node .checkpoint-picker select").select_option("sample.safetensors")
    assert page.evaluate('nodes[0].params.path') == "sample.safetensors"
    page.evaluate("""() => showWorkflow({version:1, nodes:[newNode("load_diffusion_model", 0, 0)]},
                                        "MOSS", null, "", true)""")
    picker = page.locator(".node .checkpoint-picker select")
    toggle = page.locator(".node").get_by_label("MOSS Fast", exact=True)
    assert toggle.count() == 0
    picker.select_option("moss_image_sft_int8_convrot.safetensors")
    toggle.wait_for()
    assert not toggle.is_checked()
    toggle.check()
    assert page.evaluate("nodes[0].params.moss_fast === true")
    picker.select_option("other.safetensors")
    assert toggle.count() == 0
    picker.select_option("moss_image_sft_int8_convrot.safetensors")
    assert toggle.is_checked()
    toggle.uncheck()
    assert page.evaluate("nodes[0].params.moss_fast === false")
    print("Notes, color picker, model catalogue and MOSS Fast OK")


def image_import(page, root):
    page.evaluate("""() => showWorkflow({version:1, nodes:[newNode("source", 0, 0, "upload")]},
                                        "Import")""")
    with page.expect_file_chooser() as picker:
        page.click(".node .browser-image-picker")
    picker.value.set_files(root / "models" / "loras" / "fixture.png")
    page.wait_for_function("""() => {
        const image = document.querySelector(".node .asset-preview img");
        return nodeById("upload").params.label === "fixture.png" && image?.naturalWidth === 32;
    }""")
    page.click(".node .asset-preview img", button="right")
    page.get_by_role("button", name="Open in MaskPro", exact=True).wait_for()
    page.keyboard.press("Escape")
    page.locator(".image-menu").wait_for(state="detached")
    page.evaluate("applyHistory(true)")
    assert page.evaluate('nodeById("upload").params.asset') is None
    page.evaluate("applyHistory(false)")
    assert page.evaluate('nodeById("upload").params.label') == "fixture.png"
    print("Image import, MaskPro menu and undo OK")


def lora_stack(page):
    page.evaluate("""() => showWorkflow({version:1, nodes:[newNode("model_only_lora_stack", 0, 0)]},
                                        "Adapters", null, "", true)""")
    stack = page.locator(".node .lora-stack")
    stack.get_by_text("+ Add LoRA", exact=True).click()
    stack.locator(".lora-file").click()
    page.locator(".lora-matches").get_by_text("fixture.safetensors", exact=True).click()
    stack.locator(".lora-thumbnail").wait_for()
    assert stack.get_by_label("Trigger words").input_value() == "sun, sky"
    strength = stack.get_by_label("LoRA strength", exact=True)
    strength.fill("0.75")
    strength.press("Tab")
    assert page.evaluate("JSON.parse(nodes[0].params.stack).rows[0].strength") == 0.75
    stack.get_by_label("Bypass stack").check()
    assert not page.evaluate("JSON.parse(nodes[0].params.stack).stack_enabled")
    stack.get_by_label("Remove LoRA").click()
    assert page.evaluate("JSON.parse(nodes[0].params.stack).rows") == []
    print("LoRA selection, companion files and stack controls OK")


def metaprompt(page, root):
    """Round-trip both editors without contacting an Ollama server."""
    from unittest.mock import patch
    from nodes.orion4d_metaprompt import metaprompt as blocks, metaprompt_ollama as ollama

    package = root / "nodes" / "orion4d_metaprompt"
    assert package == Path(blocks.__file__).parent
    (package / "lists").mkdir(exist_ok=True)
    (package / "lists" / "test.csv").write_text("snow,white\nrain,blue\n", encoding="utf-8")
    (package / "lists" / "test.txt").write_text("rose\nété\n", encoding="utf-8")
    state = {"groups": [{"kind": "text", "enabled": True, "text": "Sea & sky", "separator": " / "}]}
    key = "metaprompt_state_json"
    settings = "metaprompt_ollama_settings_json"
    graph = {"version": 1, "nodes": [
        {"id": "plain", "type": "PyCodeMax_MetaPrompt", "x": 0, "y": 0,
         "params": {key: json.dumps(state)}, "inputs": {}},
        {"id": "enrich", "type": "PyCodeMax_MetaPromptOllama", "x": 450, "y": 0, "inputs": {},
         "params": {key: json.dumps({**state, "previewOverride": "Only here"}),
                    settings: json.dumps({"enabled": True, "model": "fixture:1b", "seed": "42",
                                          "apiMode": "chat", "retryIdentical": False})}},
    ]}
    show = 'graph => { showWorkflow(graph, "MetaPrompt test", null, "", true); }'
    page.evaluate(show, graph)
    page.wait_for_function('document.querySelector("#metaprompt-style-app")?.sheet != null')
    assert page.locator('link[href$="/prompt-editor.css"]').count() == 1
    cards = page.locator(".lsm-node-root")
    panel = page.locator(".lsm-app-backdrop:visible")
    cards.nth(0).locator(".lsm-node-open").click()
    assert panel.locator(".lsm-tabs").count() == 0
    assert panel.locator(".lsm-app-preview").input_value() == "Sea & sky"
    panel.locator(".lsm-add-btn").click()
    path = panel.locator(".lsm-path-input")
    path.fill("{PACKAGE}/lists/test.csv")
    path.press("Enter")
    panel.locator(".lsm-line-text").filter(has_text="rain, blue").wait_for()
    panel.locator(".lsm-seed-val").fill("1")
    panel.locator(".lsm-seed-mode").select_option("increment")
    assert panel.locator(".lsm-app-preview").input_value() == "Sea & sky / rain, blue"
    panel.locator(".lsm-close-btn").click()
    saved = page.evaluate("workflow()")
    plain = saved["nodes"][0]["params"]
    assert settings not in plain
    builder = blocks.PyCodeMax_MetaPrompt()
    assert builder.process(**plain)[0] == "Sea & sky / rain, blue"
    queued = blocks.prepare_prompt_queue(plain)
    assert builder.process(**queued)[0] == "Sea & sky / snow, white"
    block = json.loads(plain[key])["groups"][1]
    assert block["seed"] == 1 and block["seed_mode"] == "increment"
    assert block["cached_line"] == "rain, blue" and "lines" not in block
    assert cards.nth(1).locator(".lsm-node-preview").inner_text() == "Only here"
    cards.nth(1).locator(".lsm-node-open").click()
    panel.locator(".lsm-preview-reset").click()
    panel.locator(".lsm-text-block-text").fill("A new subject")
    panel.locator('[data-tab="ollama"]').click()
    assert panel.locator(".lsm-ollama-final-source").inner_text() == "A new subject"
    assert panel.locator(".lsm-ollama-enable-check").is_checked(), "Saved Ollama settings lost on open"
    assert panel.locator(".lsm-ollama-model").input_value() == "fixture:1b"
    panel.locator(".lsm-preset-name").fill("Test preset")
    panel.locator(".lsm-ollama-instruction").fill("Add light")
    panel.locator(".lsm-preset-save").click()
    panel.get_by_text("Preset saved", exact=True).wait_for()
    preset, = (package / "ollama_presets").glob("*.json")
    assert "A new subject" not in preset.read_text("utf-8")
    panel.locator(".lsm-ollama-instruction").fill("Changed")
    panel.locator(".lsm-preset-load").click()
    panel.get_by_text("Preset loaded", exact=True).wait_for()
    assert panel.locator(".lsm-ollama-instruction").input_value() == "Add light"
    panel.locator('[data-tab="blocks"]').click()
    panel.locator(".lsm-add-btn").click()
    path.fill("{PACKAGE}/lists/test.txt")
    path.press("Enter")
    panel.locator(".lsm-line-text").filter(has_text="été").click()
    panel.locator('[data-tab="ollama"]').click()
    source = "A new subject / été"
    assert panel.locator(".lsm-ollama-final-source").inner_text() == source
    panel.locator(".lsm-close-btn").click()
    saved = page.evaluate("workflow()")
    assert saved["nodes"][0]["params"] == plain
    enriched = saved["nodes"][1]["params"]
    assert json.loads(enriched[key])["groups"][0]["text"] == "A new subject"
    options = json.loads(enriched[settings])
    assert options["enabled"] and options["model"] == "fixture:1b"
    assert options["apiMode"] == "chat" and not options["retryIdentical"]
    assert str(options["seed"]) == "42"
    engine = ollama.PyCodeMax_MetaPromptOllama()
    with patch.object(ollama, "_ollama_generate_sync", return_value=("enriched", {})) as generate:
        assert engine.process(**enriched)[0] == "enriched"
        assert generate.call_args.args[1] == source
        assert engine.process(**{**enriched, settings: "{}"})[0] == source
        generate.assert_called_once()
    page.evaluate("closeTab(activeTab)")
    page.evaluate(show, saved)
    assert cards.nth(0).locator(".lsm-node-preview").inner_text() == "Sea & sky / rain, blue"
    assert cards.nth(1).locator(".lsm-node-preview").inner_text() == source
    assert "Ollama ON" in cards.nth(1).locator(".lsm-node-status").inner_text()
    page.evaluate("closeTab(activeTab)")
    print("MetaPrompt TXT/CSV, seed queue, override, Ollama presets and execution OK")


def mask_editor_submission(page):
    # Use a real local project and a demo preview as the only run target.
    # The selection editor needs an image, but the queue test needs no SAM weights.
    page.wait_for_function("!activeRun && !queuedJobs.size")
    page.evaluate("""() => {
        const input = newNode("source", 0, 0, "input");
        input.params.asset = "demo";
        const mask = newNode("orion4d_maskpro", 360, 0, "mask");
        const sam = newNode("sam31_interactive", 740, 0, "sam");
        const preview = newNode("output", 1100, 0, "preview");
        for (const node of [mask, sam, preview]) node.inputs.image = {node: "input", port: "out"};
        showWorkflow({version: 1, nodes: [input, mask, sam, preview]}, "Mask editors");
    }""")
    requests = []

    def queue(route):
        requests.append(route.request.post_data_json)
        if len(requests) in (1, 3):
            route.fulfill(status=400, json={"error": "Test queue rejection"})
        else:
            route.continue_()

    def open_mask():
        with page.expect_popup() as opened:
            page.click('[data-action="edit-mask"]')
        popup = opened.value
        popup.set_default_timeout(12000)
        popup.wait_for_selector("#layerList .layer-row", state="attached")
        return popup

    page.route("**/api/runs", queue)
    try:
        popup = open_mask()
        with popup.expect_event("close"):
            popup.click("#saveClose")
        initial = page.evaluate('nodeById("mask").params.project')
        assert not requests and initial
        page.get_by_label("Run after save", exact=True).check()
        popup = open_mask()
        popup.set_viewport_size({"width": 1080, "height": 780})
        popup.select_option("#language", "fr")
        popup.click("#invert")
        popup.click("#saveClose")
        popup.wait_for_function('document.querySelector("#status").textContent.includes("Test queue rejection")')
        project = page.evaluate('nodeById("mask").params.project')
        assert project and project != initial and len(requests) == 1
        assert popup.locator("#status").evaluate(
            'el => el.textContent.includes("Masque enregistré") && el.scrollWidth <= el.clientWidth && el.clientWidth > 0')
        with popup.expect_event("close"):
            popup.click("#saveClose")
        assert page.evaluate('nodeById("mask").params.project') == project
        page.wait_for_function("!activeRun && !queuedJobs.size")
        assert len(requests) == 2

        page.click(".sam31-panel button")
        page.wait_for_selector(".sam31-editor [data-apply]:enabled")
        page.click(".sam31-editor canvas")
        page.click(".sam31-editor [data-apply]")
        assert len(requests) == 2 and page.evaluate('!!nodeById("sam").params.selection')
        page.click(".sam31-panel button")
        page.wait_for_selector(".sam31-editor [data-run]:enabled")
        canvas = page.locator(".sam31-editor canvas")
        bounds = canvas.bounding_box()
        canvas.click(position={"x": bounds["width"] / 2 + 60, "y": bounds["height"] / 2})
        page.click(".sam31-editor [data-run]")
        page.wait_for_selector('.sam31-editor [role=status]:has-text("Test queue rejection")')
        selection = page.evaluate('nodeById("sam").params.selection')
        assert len(json.loads(selection)["points"]) == 2 and len(requests) == 3
        page.click(".sam31-editor [data-run]")
        page.wait_for_selector(".sam31-editor", state="detached")
        assert page.evaluate('nodeById("sam").params.selection') == selection
        page.wait_for_function("!activeRun && !queuedJobs.size")
        assert len(requests) == 4
        for index, request in enumerate(requests):
            params = {node["id"]: node["params"] for node in request["workflow"]["nodes"]}
            assert params["mask"]["project"] == project
            if index >= 2:
                assert params["sam"]["selection"] == selection
    finally:
        page.unroute("**/api/runs", queue)
    print("MaskPro and SAM 3.1 apply, submission failure and retry OK")


def extension_submission(page):
    page.wait_for_function("!activeRun && !queuedJobs.size")
    page.evaluate("""async () => {
        const input = newNode("source", 0, 0, "input");
        input.params.asset = "demo";
        const preview = newNode("output", 480, 0, "preview");
        preview.inputs.image = {node: "input", port: "out"};
        showWorkflow({version: 1, nodes: [input, preview]}, "Submission test");
        const owner = nodeById("input");
        let api;
        const previous = nodeWeb.get(owner.type);
        nodeWeb.set(owner.type, {render: (_, context) => { api = context; }});
        try {
            renderNodeWeb(owner, {...nodeDefinition(owner), fields: {command: {default: ""}}});
        } finally {
            if (previous) nodeWeb.set(owner.type, previous);
            else nodeWeb.delete(owner.type);
        }
        const original = window.fetch;
        const requests = [];
        window.fetch = (url, options) => url !== "/api/runs" ? original(url, options)
            : new Promise(resolve => requests.push({body: JSON.parse(options.body), reply(data, status = 201) {
                resolve(new Response(JSON.stringify(data), {status}));
            }}));
        async function expectFailure(promise, message) {
            try {
                await promise;
            } catch (error) {
                if (error.message.includes(message)) return;
                throw error;
            }
            throw Error("Expected submission error: " + message);
        }
        try {
            nodes.push({id: "gone", type: "missing_fixture"});
            await expectFailure(api.submitWorkflow(), "missing_fixture");
            nodes.pop();
            if (requests.length) throw Error("Invalid graph was submitted");

            const refused = api.submitWorkflow();
            requests.shift().reply({error: "Rejected by test server"}, 400);
            await expectFailure(refused, "Rejected by test server");
            if (queuedJobs.size) throw Error("Rejected job was registered");
            const invalid = api.submitWorkflow();
            requests.shift().reply({});
            await expectFailure(invalid, "job ID");

            api.setParam("command", "A");
            const first = api.submitWorkflow();
            api.setParam("command", "B");
            const second = api.submitWorkflow();
            const [a, b] = requests.splice(0);
            if (a.body.workflow.nodes[0].params.command !== "A" || b.body.workflow.nodes[0].params.command !== "B")
                throw Error("Wrong submission snapshot");
            a.reply({id: "test-a", queuedParams: {input: {command: "", cursor: 1}}});
            const receipt = await Promise.race([first, new Promise(resolve => setTimeout(resolve, 2000))]);
            if (receipt?.id !== "test-a" || receipt.state !== "queued" || !queuedJobs.has(receipt.id))
                throw Error("Expected receipt before job completion");
            if (api.getParams().command !== "B" || owner.params.cursor !== 1)
                throw Error("Delayed update should only change fields that were not edited");
            b.reply({id: "test-b", state: "running", queuedParams: {input: {command: ""}}});
            if ((await second).state !== "running" || api.getParams().command !== "")
                throw Error("Unchanged command was not consumed");

            api.setParam("command", {items: ["one"]});
            const batch = submitWorkflowRun({batch: {count: 2}});
            owner.params.command.items.push("two");
            requests.shift().reply({jobs: [2, 3].map(cursor => ({
                id: "batch-" + cursor, queuedParams: {input: {command: "", cursor}},
            }))});
            await batch;
            if (owner.params.cursor !== 3 || owner.params.command?.items?.length !== 2)
                throw Error("Batch updates or nested edits were lost");

            if (api.runWorkflow() !== true) throw Error("Legacy dispatch must be synchronous");
            requests.shift().reply({error: "Legacy rejection"}, 400);
            const detached = api.submitWorkflow();
            closeTab(activeTab);
            requests.shift().reply({id: "detached", queuedParams: {input: {cursor: 0}}});
            await detached;
            if (owner.params.cursor !== 3) throw Error("Closed tab was modified");
            if (api.runWorkflow() !== false) throw Error("Legacy dispatch after close");
            await expectFailure(api.submitWorkflow(), "active workflow");
            if (requests.length) throw Error("Closed tab submitted a job");
        } finally {
            window.fetch = original;
            for (const id of ["test-a", "test-b", "batch-2", "batch-3", "detached"]) {
                queuedJobs.get(id)?.resolve({state: "cancelled"});
                queuedJobs.delete(id);
            }
        }
    }""")
    print("Extension submission, HTTP errors, delayed controls and batch updates OK")


def mcp(page, server):
    page.click("#mcp-toggle")
    page.check("#mcp-enabled")
    page.wait_for_function('byId("mcp-toolbar-state").textContent === "Live"')
    endpoint = page.url.rstrip("/") + "/api/mcp/editor/command"
    headers = {"X-SpaghUI-Editor": "1"}
    for _ in range(50):
        if page.request.post(endpoint, headers=headers, data={"action": "list_editors"}).json()["editors"]:
            break
        page.wait_for_timeout(50)
    response = page.request.post(endpoint, headers=headers, data={"action": "list_tabs"})
    assert response.ok, response.text()
    assert response.json()["active_tab_id"] == page.evaluate("activeTab.clipboardId")
    with page.expect_response(lambda r: r.url.endswith("/api/mcp") and r.request.method == "POST") as saved:
        page.uncheck("#mcp-enabled")
    assert saved.value.json()["enabled"] is False
    page.wait_for_function('byId("mcp-toolbar-state").textContent === "Off"')
    assert not server.mcp_enabled()
    print("MCP Live OK")


def community_chat(page, chat):
    # Exercise the real HTTP bridge over a local pair, never the public channel.
    client, peer = socket.socketpair()
    with client, peer, peer.makefile("rb") as lines:
        chat.dial = lambda: client
        peer.settimeout(5)
        page.click("#mcp-toggle + #irc-toggle")
        assert chat.current is None
        page.fill("#irc-nick", "Pixel")
        page.click("#irc-login button")
        assert lines.readline() == b"NICK Pixel\r\n"
        assert lines.readline().startswith(b"USER spaghui ")
        peer.sendall(b":irc 001 Pixel :welcome\r\n")
        assert lines.readline() == b"JOIN #spaghui\r\n"
        peer.sendall(b":Pixel!abc@host JOIN :#spaghui\r\n"
                     b":irc 353 Pixel = #spaghui :@Pixel Alice\r\n"
                     b":irc 332 Pixel #spaghui :SpaghUI community\r\n"
                     b":Alice!abc@host PRIVMSG #spaghui :Welcome <img src=x>\r\n")
        page.wait_for_selector("#irc-log p")
        assert "Welcome <img src=x>" in page.inner_text("#irc-log")
        assert not page.locator("#irc-log img").count()
        page.click("#irc-count")
        assert page.inner_text("#irc-members") == "Alice · Pixel"
        page.fill("#irc-message", "é" * 201)
        assert page.is_disabled("#irc-compose button")
        page.fill("#irc-message", "Salut")
        page.press("#irc-message", "Enter")
        assert lines.readline() == b"PRIVMSG #spaghui :Salut\r\n"
        page.wait_for_selector("#irc-log .irc-own")
        page.press("#irc-message", "Escape")
        assert page.is_hidden("#irc-chat")
        peer.sendall(b":Alice!abc@host PRIVMSG #spaghui :Hi Pixel\r\n")
        page.wait_for_selector("#irc-unread")
        assert page.inner_text("#irc-unread") == "1"
        page.click("#irc-toggle")
        assert page.is_hidden("#irc-unread")
        assert "Hi Pixel" in page.inner_text("#irc-log")
        page.click("#irc-leave")
        page.wait_for_selector("#irc-login")
        assert lines.readline() == b"QUIT :Leaving SpaghUI\r\n"
        assert chat.current is None
        page.click("#irc-hide")
    print("Community chat OK")


def exercise(server, url, chat):
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("SPAGHUI_TEST_BROWSER") or None)
        page = browser.new_page(viewport={"width": 1600, "height": 960})
        page.set_default_timeout(12000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("dialog", lambda dialog: dialog.accept())
        page.route(re.compile(r"^(?!" + re.escape(url) + r"/)https?://"), lambda route: route.abort())
        try:
            page.goto(url)
            page.wait_for_selector("#library-search:enabled", state="attached")
            settings_and_console(page)
            community_chat(page, chat)
            page.evaluate('byId("setting-skip-model-check-on-drop").checked = true')
            missing = page.evaluate("catalog.filter(([id, def]) => def.web && !nodeWeb.has(id)).map(([id]) => id)")
            assert not missing, f"Web editors failed to load: {missing}"
            library_search(page)
            graph_connections(page)
            canvas_interactions(page)
            graph_editing(page)
            job_queue(page)
            compare_images(page)
            node_editors(page)
            widgets(page)
            image_import(page, server.ROOT)
            lora_stack(page)
            metaprompt(page, server.ROOT)
            mcp(page, server)
            examples(page)
            workflow_round_trip(page)
            extension_submission(page)
            mask_editor_submission(page)
        finally:
            browser.close()
            if errors:
                raise AssertionError(errors[:5])


def main():
    # Keep settings, MCP, uploads, previews and saved workflows out of the user's installation.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for folder in ("spaghui_app", "nodes"):
            shutil.copytree(ROOT / folder, root / folder, ignore=shutil.ignore_patterns(
                "__pycache__", "rendered_images", "vision_inputs", "vision_presets", "ollama_presets",
                "text_creations", "presets_gradients", "presets_shadows", "*.safetensors", "*.pth"))
        shutil.copyfile(ROOT / "VERSION", root / "VERSION")
        (root / "workflow").mkdir()
        # Just a directory entry for the loader. No weights or inference needed.
        vae = root / "models" / "vae"
        vae.mkdir(parents=True)
        (vae / "sample.safetensors").touch()
        models = root / "models" / "diffusion_models"
        models.mkdir()
        (models / "moss_image_sft_int8_convrot.safetensors").touch()
        (models / "other.safetensors").touch()
        loras = root / "models" / "loras"
        loras.mkdir()
        (loras / "fixture.safetensors").touch()
        (loras / "fixture.txt").write_text("sun, sky, sun", encoding="utf-8")
        Image.new("RGB", (32, 24), "orange").save(loras / "fixture.png")
        sys.path.insert(0, tmp)
        import spaghui_app
        import server
        assert server.ROOT == root.resolve()
        with server.SpaghUIServer(("127.0.0.1", 0), server.Handler) as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                exercise(server, f"http://127.0.0.1:{http.server_port}", http.chat)
            finally:
                http.shutdown()
                thread.join()
                if server.MODEL_DOWNLOADS.owner:
                    server.MODEL_DOWNLOADS.owner.close()


if __name__ == "__main__":
    main()
