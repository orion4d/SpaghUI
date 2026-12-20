"""Small offline reference for MCP clients. No network or workflow access."""

import re

_DOCS = {
    "ref2va": "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md",
    "fl2va": "https://github.com/MiniMax-AI/MiniMax-H3/blob/main/.agents/skills/h3-prompt-writing/references/base-en.txt",
}
_AUDIO = ("overall_soundscape", "non_diegetic_music")
_SECTIONS = {
    "ref2va": ("subject_definitions", "summary", "retention_analysis", "detailed_description", *_AUDIO),
    "fl2va": ("integrated_multimodal_description", *_AUDIO),
}
_HEADER = re.compile(r"^[ \t]*(" + "|".join(sorted(set().union(*_SECTIONS.values()))) + r"):", re.MULTILINE)


def guide(mode):
    rules = [
        "Write each clip separately in English. Use literal section names followed by a colon, with blank lines "
        "between sections. No Markdown, JSON, duration labels or clip titles inside a prompt.",
        "With Motion Context, open on the previous final pose, framing, light and ambient sound. Continue the "
        "action without replaying it. Keep identity, hands, props and screen direction consistent. "
        "Respect the clip's own duration. End on a specific visible state.",
        "Start numbering at [Shot 1] in each clip. Describe camera, light, action, contact and sound as they unfold. "
        "Only an actual cut warrants a new marker such as [Shot 2] At 00:04.500, ... using local clip time.",
        "If dialogue is requested, keep the spoken language, e.g. (S1) says <d>[French] On y va.</d> "
        "Keep visible writing verbatim. Put ambient and physical sounds in overall_soundscape. "
        "For no added score use non_diegetic_music: N/A.",
    ]
    if mode == "ref2va":
        rules.extend([
            "Define stable subjects and their visible attributes. Use <Picture 1>, <Video 1> or <Audio 1> "
            "only for actual, verified inputs. Never invent media or label Motion Context as an uploaded source. "
            "Without assets, describe the cast directly and avoid claims about source media.",
            "Begin summary with the appropriate task tag, e.g. [reference generation]. "
            "In retention_analysis specify where each reference appears and what it retains or changes, "
            "e.g. <Subject 1> (appears in [Shot 1]): fully_preserved - the same face and blue jacket. "
            "Open detailed_description with the visual style, then tell the shot in playback order.",
        ])
    else:
        rules.append(
            "Use the official frame-alignment line before the three sections for the actual frame inputs. "
            "For two frames anchor the start at 0.00 seconds and the end at the clip duration with two decimals, "
            "using the final shot number. Open integrated_multimodal_description with [Shot 1] and show "
            "a continuous path between the poses. Never invent an unavailable frame."
        )
    return {"generation_mode": mode, "official_url": _DOCS[mode],
            "sections": list(_SECTIONS[mode]), "offline_notes": rules}


def check_page(result):
    """Report only structural problems in this page, leaving verbatim user prompts intact."""
    mode = result.get("generation_mode")
    if mode not in _SECTIONS or "clips" not in result:
        return result
    expected = _SECTIONS[mode]
    check = []
    for clip in result["clips"]:
        text = clip.get("prompt") or ""
        headers = list(_HEADER.finditer(text))
        if tuple(item[1] for item in headers) != expected or any(
            not text[item.end():headers[i+1].start() if i+1 < len(headers) else None].strip()
            for i, item in enumerate(headers)
        ):
            check.append(clip["number"])
    result["prompt_format"] = {"guide": "get_h3_prompt_guide", "sections": list(expected),
                               "check_sections_on_this_page": check}
    return result
