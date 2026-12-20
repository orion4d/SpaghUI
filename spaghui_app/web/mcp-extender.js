"use strict";

// Adapt the pack's two timelines. Never expose a raw hidden field, file or
// cache path as an editable parameter. All edits below first run on a draft.
const mcpExtender = (() => {
  const maxClips = 512;
  const finalKeys = ["face_refine_enabled", "relayvsr_x2", "autoplay", "auto_save_project", "save_individual_clips"];
  const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const field = (node, key) => node.params[key] ?? definitions[node.type].fields[key]?.default;
  const flag = (node, key) => node.inputs[key] != null;
  const isFinal = node => node.type === "h3_extender_final_decode";
  const values = (node, keys) => Object.fromEntries(keys.map(k => [k, field(node, k)]));
  const blankRefs = () => ({ version: 2, refs: Array(9).fill(null) });

  function requireNode(node) {
    if (node.type !== "h3_extender" || !definitions[node.type]?.fields?.clips_json || flag(node, "clips_json")) {
      throw new Error("Select an installed MiniMax H3 Extender with its own timeline.");
    }
  }

  function read(node) {
    requireNode(node);
    let data;
    try { data = JSON.parse(field(node, "clips_json")); }
    catch { throw new Error("Unreadable Extender timeline."); }
    if (Array.isArray(data)) data = { clips: data };
    if (!record(data) || (data.version != null && ![1, 2].includes(data.version)) ||
        (data.mode_clips != null && !record(data.mode_clips))) throw new Error("Unsupported Extender project format.");
    data.generation_mode ??= field(node, "generation_mode") ?? "ref2va";
    data.motion_context ??= field(node, "motion_context") ?? true;
    data.clips ??= data.mode_clips?.[data.generation_mode];
    const { clips, generation_mode, motion_context } = data;
    if (!["ref2va", "fl2va"].includes(generation_mode) || typeof motion_context !== "boolean" ||
        !Array.isArray(clips) || !clips.length || clips.length > maxClips) throw new Error("Invalid Extender timeline.");
    const seen = new Set();
    for (const [i, clip] of clips.entries()) {
      if (!record(clip) || typeof (clip.prompt ?? "") !== "string") throw new Error("Invalid Extender clip.");
      clip.id = String(clip.id || "clip_" + (i + 1));
      if (seen.has(clip.id)) throw new Error("Duplicate clip ID.");
      seen.add(clip.id);
    }
    return data;
  }

  // Describe configured slots only. "active" means applicable to the selected
  // mode, not proof that a file exists or was used in a render. A live input
  // may supply or replace references on queue. Never return media descriptors.
  function references(node, data) {
    const connected_inputs = Object.keys(node.inputs).filter(k => flag(node, k) &&
      /^(?:continue_existing_video|prompt_pack|refs_json|ref_pack|ref_audio(?:_[1-3])?|ref_video(?:_audio|_fps)?_[1-3])$/.test(k)).sort();
    const dynamic = flag(node, "generation_mode");
    const ref2va = dynamic ? null : data.generation_mode === "ref2va";
    let unknown = dynamic || connected_inputs.length > 0;
    function present(value, media = false) {
      if (value == null) return false;
      const id = value.id || (media ? value.media_id : value.ref_id);
      if (typeof id === "string" && /^[a-f0-9]{64}$/i.test(id.trim())) return true;
      unknown = true;
      return false;
    }
    const clip0 = { stored: present(data.continue_existing_video, true), connected: flag(node, "continue_existing_video") };
    let image_slots = null;
    try {
      const raw = field(node, "refs_json");
      const payload = typeof raw === "string" ? JSON.parse(raw) : raw;
      const refs = Array.isArray(payload) ? payload : payload?.refs;
      if (Array.isArray(refs) && !flag(node, "refs_json")) {
        image_slots = refs.slice(0, 9).flatMap((item, i) => present(item) ? [i + 1] : []);
      }
    } catch { /* Leave an unreadable reference list unknown, not empty. */ }
    const global = { active: ref2va, count: image_slots?.length ?? null, image_slots };
    let local_count = 0, frame_count = 0;
    const clips = data.clips.map((clip, index) => {
      if (clip.local_refs != null && !record(clip.local_refs)) unknown = true;
      const slots = (key, limit) => {
        const rows = clip.local_refs?.[key] ?? [];
        if (!Array.isArray(rows)) { unknown = true; return []; }
        const found = new Set();
        for (const row of rows.slice(0, limit)) {
          const slot = typeof row?.slot === "string" ? Number(row.slot) : row?.slot;
          if (!Number.isInteger(slot) || slot < 1 || slot > limit || found.has(slot)) continue;
          const media = key !== "images";
          if (present(media ? row.media ?? row : row.ref ?? row.image, media)) found.add(slot);
        }
        return [...found].sort((a, b) => a - b);
      };
      const local = { active: ref2va, image_slots: slots("images", 9),
        video_slots: slots("videos", 3), audio_slots: slots("audios", 3) };
      local.count = local.image_slots.length + local.video_slots.length + local.audio_slots.length;
      local_count += local.count;
      const guides = Array.isArray(clip.guides) ? clip.guides : [{ frame: clip.guide_frame }];
      const guide_slots = guides.slice(0, 3).flatMap((row, i) => present(row?.frame ?? row?.guide_frame) ? [i + 1] : []);
      const first_source = index === 0 && (clip0.stored || clip0.connected) ? "clip0" :
        index > 0 && clip.first_source === "previous_clip" ? "previous_clip" : "manual";
      const fl2va = { active: dynamic ? null : !ref2va, first_source, first: present(clip.first_frame),
        last: present(clip.last_frame), guide_slots };
      fl2va.count = Number(fl2va.first) + Number(fl2va.last) + guide_slots.length;
      frame_count += fl2va.count;
      return { local, fl2va };
    });
    return { clips, summary: { scope: "configured", global, clip0, connected_inputs,
      local_count, frame_count, unknown: unknown || image_slots === null } };
  }

  function summary(node, data = null, refs = null) {
    if (isFinal(node)) return { ...values(node, finalKeys), final_decode: true };
    data ??= read(node);
    refs ??= references(node, data).summary;
    const { clips, generation_mode, motion_context } = data;
    const external = flag(node, "prompt_pack");
    return { generation_mode, motion_context, ...values(node, ["run_mode", "refine_enabled", "resolution_mode", "width", "height", "ref_image_size"]),
      clip_count: clips.length, validated_count: clips.filter(c => c.validated).length,
      duration_sum_seconds: clips.reduce((t, c) => t + Number(c.duration ?? 10), 0),
      references: refs, clip0: refs.clip0.stored || refs.clip0.connected,
      clip0_resize: data.continue_video_resize?.mode ?? "original",
      prompt_pack_connected: external,
      ...(external ? { warning: "A connected prompt pack may replace the timeline when queued." } : {}) };
  }

  function inspect(node, cmd, page) {
    if (isFinal(node)) return { ...summary(node),
      options: Object.fromEntries(finalKeys.map(key => [key, [true, false]])) };
    const data = read(node);
    const refs = references(node, data);
    const clips = page(data.clips, cmd).map((clip, index) => ({
      number: (cmd.offset ?? 0) + index + 1, id: clip.id, name: String(clip.name ?? ""),
      references: refs.clips[(cmd.offset ?? 0) + index],
      prompt: clip.prompt ?? "", duration: Number(clip.duration ?? 10), validated: Boolean(clip.validated),
      seed: clip.seed, seed_mode: clip.seed_mode ?? "randomize", first_source: clip.first_source ?? "manual"
    }));
    return { ...summary(node, data, refs.summary), options: mcpModes.options, clips };
  }

  function promptText(value) {
    if (typeof value !== "string" || value.length > 65536 || value.includes("\0")) {
      throw new Error("Expected prompt text up to 65536 characters.");
    }
    return value;
  }

  function clipAt(index, prompt = "", duration = 10) {
    if (!Number.isFinite(duration) || duration < .25 || duration > 150) {
      throw new Error("Clip duration must be from 0.25 to 150 seconds.");
    }
    const [hi, lo] = crypto.getRandomValues(new Uint32Array(2));
    return { id: "clip_" + (index + 1) + "_" + crypto.randomUUID().replaceAll("-", ""),
      name: "", prompt: promptText(prompt), seed: (hi & 0x1fffff) * 4294967296 + lo,
      seed_mode: "randomize", duration, validated: false,
      color_adjustment: { saturation: 100, contrast: 100, brightness: 100 }, loras: [],
      local_refs: { version: 1, images: [], videos: [], audios: [] },
      first_frame: null, last_frame: null, guides: [], first_source: "manual" };
  }

  function write(node, data) {
    if (data.mode_clips) data.mode_clips[data.generation_mode] = data.clips;
    const raw = JSON.stringify(data);
    if (raw.length > Math.min(4194304, definitions[node.type].fields.clips_json.maximumLength ?? Infinity)) {
      throw new Error("The new timeline is too large.");
    }
    node.params.clips_json = raw;
  }

  // The native editor restores its independent manual canvas from the timeline
  // before it reads the number widgets. Stage all three representations together.
  function syncResolution(node) {
    const data = read(node);
    const p = node.params;
    if (data.continue_existing_video || flag(node, "continue_existing_video")) {
      throw new Error("Clip 0 controls the canvas. Use its video resize settings.");
    }
    if (p.resolution_mode !== "manual" || ["width", "height", "resolution_mode"].some(k => flag(node, k))) {
      throw new Error("Set resolution_mode to manual before editing the H3 canvas.");
    }
    const { width, height } = p;
    if (![width, height].every(v => Number.isSafeInteger(v) && v >= 32 && v <= 4096 && v % 32 === 0)) {
      throw new Error("H3 width and height must be multiples of 32 from 32 to 4096.");
    }
    data.manual_resolution = { width, height };
    write(node, data);
    if (p.__comfy_state) {
      let state;
      try { state = JSON.parse(p.__comfy_state); } catch { throw new Error("Unreadable H3 editor state."); }
      if (!record(state) || (state.properties != null && !record(state.properties))) {
        throw new Error("Invalid H3 editor properties.");
      }
      state.properties ??= {};
      state.properties.h3_manual_width = width;
      state.properties.h3_manual_height = height;
      p.__comfy_state = JSON.stringify(state);
    }
    return { resolution_mode: "manual", width, height };
  }

  function edit(node, op, previousInvalidations, ownerId) {
    const data = read(node);
    const { clips, generation_mode: mode } = data;
    if (op.op === "clip_prompts") {
      if (!record(op.prompts) || !Object.keys(op.prompts).length) throw new Error("Specify numbered clip prompts.");
      const retained = [];
      let changed = false;
      for (const [key, text] of Object.entries(op.prompts)) {
        if (!/^[1-9]\d*$/.test(key) || Number(key) > clips.length) throw new Error("Clip not found: " + key);
        const clip = clips[Number(key) - 1];
        if (clip.prompt === promptText(text)) continue;
        clip.prompt = text;
        changed = true;
        if (clip.validated) retained.push(Number(key));
      }
      if (changed) write(node, data);
      return { ...summary(node, data), ...(retained.length ? { uncompute_to_regenerate: retained } : {}) };
    }
    const add = op.action === "add";
    if (!add && op.action !== "remove") throw new Error("Choose add or remove.");
    const number = add ? (op.clip_number ?? clips.length + 1) : op.clip_number;
    if (!Number.isInteger(number) || number < 1 || number > clips.length + Number(add)) {
      throw new Error("Specify an existing clip number starting at 1. Clip 0 is a video source.");
    }
    if (add && clips.length >= maxClips) throw new Error("Maximum 512 clips.");
    if (!add && (clips.length === 1 || op.prompt != null)) throw new Error("Remove needs no prompt and must leave at least one clip.");
    const i = number - 1, next = add ? i : i + 1;
    const invalidated = [];
    if (!add && clips[i].validated) invalidated.push(number);
    for (let j = next; j < clips.length; ++j) {
      const c = clips[j];
      if (mode === "fl2va" ? c.first_source !== "previous_clip" : !data.motion_context) break;
      if (c.validated) invalidated.push(j + 1);
      c.validated = false;
    }
    if (invalidated.length && op.confirm_invalidation !== true) {
      throw new Error("Would remove or invalidate validated clips " + invalidated.join(", ") + ". Use confirm_invalidation=true if intended.");
    }
    // FL2VA restores validation by stable clip ID on remount. Stage the IDs
    // before renumbering and persist only after the whole draft is accepted.
    if (mode === "fl2va" && invalidated.length) {
      const ids = previousInvalidations.get(ownerId) ?? new Set();
      for (const n of invalidated) ids.add(clips[n - 1].id);
      previousInvalidations.set(ownerId, ids);
    }
    if (add) clips.splice(i, 0, clipAt(i, op.prompt ?? "", op.duration));
    else clips.splice(i, 1);
    if (mode === "fl2va" && i === 0) clips[0].first_source = "manual";
    write(node, data);
    return { ...summary(node, data), action: op.action, clip_number: number, invalidated };
  }

  // Persist by stable clip ID, before remounting the editor. Only the exact
  // validations changed by this operation may be restored by its history entry.
  async function changeValidation(change) {
    const response = await fetch("/h3_extender/local_ref_invalidate", { method: "POST",
      headers: { "Content-Type": "application/json" }, redirect: "error", signal: AbortSignal.timeout(8000),
      body: JSON.stringify({ generation_mode: "fl2va", ...change }) });
    const result = await response.json().catch(() => null);
    if (response.status === 409) throw new Error("FL2VA cache changed. Inspect the tab before editing.");
    if (!response.ok || result?.ok !== true || !Array.isArray(result.history_clip_ids) ||
        (result.history_clip_ids.length && !result.history_revision)) {
      throw new Error("Could not update FL2VA cache validation. Inspect the tab before retrying.");
    }
    return { owner_id: change.owner_id, validated: !change.validated,
      history_clip_ids: result.history_clip_ids, history_revision: result.history_revision };
  }

  async function applyValidations(changes, guard) {
    const inverse = [];
    try {
      for (const change of changes) {
        guard();
        const undo = await changeValidation(change);
        if (undo.history_clip_ids.length) inverse.unshift(undo);
      }
      guard();
      return inverse;
    } catch (error) {
      for (const undo of inverse) await changeValidation(undo);
      throw error;
    }
  }

  function fresh(node, cmd) {
    requireNode(node);
    const count = cmd.clip_count ?? cmd.prompts?.length ?? 1;
    if (!Number.isInteger(count) || count < 1 || count > maxClips ||
        (cmd.prompts != null && (!Array.isArray(cmd.prompts) || cmd.prompts.length !== count))) {
      throw new Error("Supply 1 to 512 ordered prompts, or a matching clip_count.");
    }
    const mode = cmd.generation_mode ?? field(node, "generation_mode");
    const motion = cmd.motion_context ?? field(node, "motion_context");
    const run = cmd.run_mode ?? field(node, "run_mode");
    if (!["ref2va", "fl2va"].includes(mode) || typeof motion !== "boolean" ||
        !["full_batch", "clip_by_clip"].includes(run)) throw new Error("Invalid Extender project mode.");
    const clips = Array.from({ length: count }, (_, i) =>
      clipAt(i, cmd.prompts == null ? "" : promptText(cmd.prompts[i]), cmd.duration));
    const other = mode === "fl2va" ? "ref2va" : "fl2va";
    const p = node.params;
    let manual;
    try { manual = JSON.parse(p.clips_json)?.manual_resolution; } catch { /* Discard malformed old timeline. */ }
    const data = { version: 2, generation_mode: mode, motion_context: motion,
      causal_lineage: clips.map(c => c.id), clips, mode_clips: { [mode]: clips, [other]: [clipAt(0)] },
      project_load_token: crypto.randomUUID() };
    if (Number.isInteger(manual?.width) && Number.isInteger(manual?.height)) {
      data.manual_resolution = { width: manual.width, height: manual.height };
    }
    // A linked source could otherwise immediately repopulate the new project.
    const disconnected = [];
    for (const key of Object.keys(node.inputs)) {
      if (/^(continue_existing_video|prompt_pack|ref_pack|ref_audio(?:_\d+)?|ref_video(?:_audio|_fps)?_\d+)$/.test(key)) {
        delete node.inputs[key];
        disconnected.push(key);
      }
    }
    Object.assign(p, { refs_json: JSON.stringify(blankRefs()), generation_mode: mode, motion_context: motion, run_mode: run });
    if (p.__comfy_state) {
      try {
        const state = JSON.parse(p.__comfy_state);
        if (state.properties) delete state.properties.h3_project_name;
        p.__comfy_state = JSON.stringify(state);
      } catch { p.__comfy_state = ""; }
    }
    write(node, data);
    return { ...summary(node, data), disconnected };
  }

  async function reset(id, guard) {
    const queue = await (await request("/api/queue")).json();
    if (queue.active || queue.pending.length || queuedJobs.size) throw new Error("Wait for the render queue to finish.");
    guard();
    const response = await fetch("/h3_extender/project/new", { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ owner_id: id }),
      redirect: "error", signal: AbortSignal.timeout(8000) });
    const data = await response.json().catch(() => null);
    if (!response.ok || data?.ok !== true) throw new Error("Extender reset failed. Check the pack before retrying.");
    return { cache_cleared: true, cleanup_pending: Boolean(data.cleanup_pending) };
  }

  function revealClip(tab, id, number) {
    // Let the pack finish restoring the strip after the graph commit.
    requestAnimationFrame(() => requestAnimationFrame(() => {
      if (activeTab !== tab || selected !== id) return;
      const cards = nodeCard(id)?.querySelectorAll(".h3-extender-card[data-clip-index]");
      if (!cards?.length) return;
      const card = cards[Math.min(number, cards.length) - 1], strip = card.parentElement;
      const scale = strip.getBoundingClientRect().width / strip.offsetWidth;
      if (scale > 0) {
        const bounds = card.getBoundingClientRect(), box = strip.getBoundingClientRect();
        if (bounds.left < box.left || bounds.right > box.right) {
          strip.scrollLeft += (bounds.left - box.left) / scale;
        }
      }
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
        card.animate([{ outline: "2px solid #84efd5" }, { outline: "2px solid transparent" }], 1200);
      }
    }));
  }

  return { isFinal, finalKeys, summary, inspect, edit, applyValidations, fresh, reset, revealClip, syncResolution };
})();
