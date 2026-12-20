"use strict";

// Drive the mounted H3 editor. Its controls own mode-specific validation,
// continuity dependencies and cache switching, including Clip 0's disk copy.
const mcpModes = (() => {
  const options = {
    generation_mode: ["ref2va", "fl2va"],
    motion_context: [true, false],
    refine_enabled: [true, false],
    run_mode: ["clip_by_clip", "full_batch"],
    resolution_mode: ["auto_from_ref", "manual"],
    ref_image_size: ["match", "max"],
    clip0_resize: ["original", "auto", "manual"],
    seed_mode: ["randomize", "fixed", "increment", "decrement"],
    first_source: ["manual", "previous_clip"]
  };

  const sleep = () => new Promise(resolve => setTimeout(resolve, 25));

  // H3's onNodeCreated queues Auto even when re-mounting a saved Manual node.
  // Restore that widget in the same native commit, before the bridge flushes.
  async function install() {
    if (!nodeWeb.has("h3_extender")) return;
    try {
      const { app } = await import("/nodes/h3_extender/web/spaghui/app.js");
      app.registerExtension({
        name: "SpaghUI.MCP.H3ManualResolution",
        nodeCreated(host) {
          const state = host.__bridge;
          const ctx = state?.ctx;
          if (ctx?.type !== "h3_extender" || ctx.params.resolution_mode !== "manual" ||
              state.pending?.resolution_mode !== "auto_from_ref" || ctx.isConnected("resolution_mode")) return;
          const field = host.widgets.find(widget => widget.name === "resolution_mode");
          if (field) field.value = "manual";
        }
      });
    } catch (error) {
      console.warn("Could not register H3 manual resolution support.", error);
    }
  }

  function busy(r) {
    return !r?.ready || r.hydrating || r.cacheStateRequestRunning || r.projectOperationBusy ||
      r.refBusy || r.continueVideoProbeBusy || ["preparing", "sampling", "refining", "complete"].includes(r.activePhase);
  }

  function invalidatesClips(r, setting, index, clip0) {
    if (setting === "first_source") {
      const clips = r.state.clips;
      for (let i = index; i < clips.length; ++i) {
        if (i > index && clips[i].first_source !== "previous_clip") break;
        if (clips[i].validated || r.cachedClipIds?.has(String(clips[i].id))) return true;
      }
      return false;
    }
    if (clip0 && ["generation_mode", "motion_context", "clip0_resize"].includes(setting)) return true;
    if (!["refine_enabled", "resolution_mode"].includes(setting)) return false;
    return r.cachedCount > 0 || r.validatedCount > 0 || r.state.clips.some(c => c.validated) ||
      Object.values(r.state.mode_clips || {}).some(list => list.some(c => c.validated));
  }

  function choice(node, setting, index) {
    const field = node.params[setting] ?? definitions[node.type].fields[setting]?.default;
    if (["run_mode", "ref_image_size", "resolution_mode", "refine_enabled"].includes(setting)) return field;
    const state = JSON.parse(node.params.clips_json || "{}");
    const clip = (state.clips ?? state)[index];
    if (setting === "seed_mode") return clip?.seed_mode ?? "randomize";
    if (setting === "first_source") return clip?.first_source ?? "manual";
    if (setting === "clip0_resize") return state.continue_video_resize?.mode ?? "original";
    return state[setting] ?? field;
  }

  function operate(r, node, key, value, index) {
    let control, position;
    if (key === "generation_mode") control = r.modeButton;
    else if (key === "motion_context") control = r.motionButton;
    else if (key === "refine_enabled") control = r.refineButton;
    else if (key === "clip0_resize") {
      control = r.cards.querySelector('select[title^="Resize only the disk working copy"]');
    } else if (key === "seed_mode") {
      const card = r.cards.querySelector('.h3-extender-card[data-clip-index="' + index + '"]');
      control = card?.querySelector('select[title="Seed behavior after a generated candidate"]');
    } else if (key === "first_source") {
      control = r.refsRow.children[index]?.querySelector('button[title*="continuity frame"]');
    } else {
      control = nodeCard(node.id).querySelector('select[data-param="' + key + '"]');
      position = definitions[node.type].fields[key]?.options?.findIndex(([v]) => v === value);
    }
    if (!control?.isConnected || control.disabled) throw new Error("H3 control unavailable: " + key);
    if (control instanceof HTMLButtonElement) {
      control.click();
      return;
    }
    position ??= [...control.options].findIndex(option => option.value === value);
    if (!control.options[position]) throw new Error("Unsupported H3 option: " + key);
    control.selectedIndex = position;
    control.dispatchEvent(new Event("change", { bubbles: true }));
  }

  async function set(item, cmd, guard) {
    const { node, path, id } = item;
    const { setting, value, clip_number: number } = cmd;
    if (node.type !== "h3_extender" || !Object.hasOwn(options, setting) || !options[setting].includes(value)) {
      throw new Error("Use a setting and value from inspect_extender.");
    }
    const perClip = setting === "seed_mode" || setting === "first_source";
    if (perClip ? !Number.isInteger(number) || number < 1 : number != null) {
      throw new Error("Only seed_mode and first_source require a 1-based clip_number.");
    }
    if (node.inputs[setting] != null || node.inputs.clips_json != null) {
      throw new Error("Disconnect the controlling input before changing modes.");
    }
    const tab = activeTab;
    if (path.join("/") !== tab.path.join("/")) {
      guard();
      openCanvas(path, node.id);
    }
    const { app } = await import("/nodes/h3_extender/web/spaghui/app.js");
    const mounted = () => {
      if (tab !== activeTab || nodeById(node.id) !== node || tab.root.cacheId !== app.graph?.cacheId) {
        throw new Error("Active H3 editor changed. Inspect again.");
      }
      return app.graph.nodes.get(id);
    };
    const deadline = Date.now() + 2000;
    let host, r;
    do {
      guard();
      host = mounted();
      r = host?.__h3Extender;
      if (!busy(r) && nodeCard(node.id)?.contains(r.root) && !Object.keys(host.__bridge.pending).length) break;
      if (Date.now() >= deadline) throw new Error("H3 editor is busy or unavailable. Inspect again.");
      await sleep();
    } while (true);
    const index = number - 1;
    const clip0 = Boolean(r.continueVideoSocketConnected || r.state.continue_existing_video || node.inputs.continue_existing_video);
    if (perClip && index >= r.state.clips.length) throw new Error("Clip not found.");
    if (setting === "first_source" && (index === 0 || r.state.generation_mode !== "fl2va")) {
      throw new Error("first_source requires FL2VA and clip 2 or later.");
    }
    if (setting === "motion_context" && r.state.generation_mode !== "ref2va") {
      throw new Error("Motion Context is available in Ref2VA only.");
    }
    if (setting === "clip0_resize" && !clip0) throw new Error("No Clip 0 source video.");
    if (clip0 && (setting === "resolution_mode" || (setting === "refine_enabled" && value))) {
      throw new Error("Clip 0 uses clip0_resize and does not support latent Refine.");
    }
    if (choice(node, setting, index) === value) return { changed: false };
    if (cmd.confirm_invalidation !== true && invalidatesClips(r, setting, index, clip0)) {
      throw new Error("This mode can invalidate generated clips. Use confirm_invalidation=true with approval.");
    }
    guard();
    operate(r, node, setting, value, index);

    // Native controls may await a server round-trip and commit in a later microtask.
    // Never replay a toggle after a timeout.
    const end = Date.now() + 6000;
    do {
      await sleep();
      if (mounted() !== host) break;
      if (!busy(r) && !Object.keys(host.__bridge.pending).length &&
          !(setting === "clip0_resize" && r.statusText?.includes("invalidating")) &&
          choice(node, setting, index) === value) return { changed: true };
    } while (Date.now() < end);
    throw new Error("Could not verify the native H3 mode change. Inspect the tab before retrying.");
  }

  return { options, set, install };
})();
