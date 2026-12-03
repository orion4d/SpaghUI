# Orion4D MetaPrompt for SpaghUI

This autonomous pack contains MetaPrompt, MetaPrompt Ollama and Image To Prompt
Ollama. It adapts the local Orion4D_MetaPrompt suite to SpaghUI.

- Build prompts from ordered text blocks and TXT/CSV lists.
- Select a list item manually, randomly, incrementally or decrementally.
- Override the final prompt and choose separators per block.
- Enrich prompts with Ollama, or caption a connected image / image folder.
- Keep the supplied list library, Ollama presets and vision presets.

Open APP on a node to edit its settings. Ollama must be running separately;
select an installed text or vision model in the corresponding editor. The
default endpoint is http://127.0.0.1:11434.

The package browser starts in {PACKAGE}/lists. {PACKAGE} resolves to this pack,
{COMFY} is a legacy token resolving to the SpaghUI project root, and {CUSTOM}
resolves to the custom root chosen in the editor. External folders can be used
by choosing their root in the editor.

MetaPrompt seeds advance when a workflow is queued. Each queued snapshot keeps
its own selected seed, including when multiple runs are submitted. Re-evaluating
that snapshot uses the same list selection.

The original metaprompt.py could not be decoded as Python source. Its list/text
builder has been reimplemented from the supplied JavaScript state and selection
logic. The readable Ollama implementations and modal interfaces are adapted from
the supplied suite.

All Python, browser code, lists and presets are in this folder. Remove or move
the entire folder outside nodes and restart SpaghUI to disable the three nodes
and their routes. Saved workflows retain the node type identifiers.

Editor input snapshots are disposable files under cache/node-editors at the
project root. Personal vision input images belong in vision_inputs and are not
included in Git.
