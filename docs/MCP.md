# Local MCP server

Start SpaghUI with **lancer_windows.bat**, open **MCP** after **Export** in
the toolbar, then switch on **Enable MCP access**. Access starts disabled.
SpaghUI remembers this setting across restarts. Switching it off blocks
further MCP tool access while jobs already in the queue continue.

**Enable MCP access** also lets connected clients read and edit open tabs,
including unsaved prompts and settings. If access was already enabled before
the update, it stays enabled. Use it only with clients you trust.

Use **Copy client config** to get the configuration for your installation.
Configure your MCP host to start
the Python interpreter from the same SpaghUI installation with **app.py --mcp**.
The host talks to the MCP process over standard input and output, and that
process connects to the running SpaghUI instance on the local loopback address.

For a host using the **mcpServers** JSON format, add this entry and adapt both
paths to your installation. If your virtual environment is called **venv**, use
that directory in the command path.

~~~json
{
  "mcpServers": {
    "spaghui": {
      "command": "C:\\SpaghUI\\.venv\\Scripts\\python.exe",
      "args": ["C:\\SpaghUI\\app.py", "--mcp"]
    }
  }
}
~~~

Restart the MCP host after changing its configuration. The MCP process
discovers the port recorded by SpaghUI, including a port selected
automatically at startup. To select a port explicitly, append **--port** and
the port number to the arguments.

## Saved workflows and jobs

| Tool | Action |
| --- | --- |
| **get_spaghui_status** | Check the connection to the associated SpaghUI installation. |
| **list_nodes** | Search installed nodes by name, type, or category. |
| **list_workflows** | Browse saved workflows and folders. Use an empty folder to start at the root. |
| **inspect_workflow** | List node types and IDs in a saved workflow, including nodes inside clusters. |
| **run_workflow** | Queue a saved workflow. Supply a target node ID to preview a specific result. |
| **get_run_status** | Check progress, result node IDs, and files saved by a job. |
| **get_run_result** | Retrieve an image preview or JSON value. Use the result node ID when a job has several outputs. |
| **stop_run** | Cancel a queued job or request a stop at the next checkpoint of an active job. |

A regular run executes the saved workflow with its configured outputs and writes
the files it normally saves. A targeted preview skips publishing files to
**data/outputs**. Jobs appear in the same queue as runs started from the editor.

Try asking your assistant to list the workflows in a folder, inspect one, and
render its preview node. The MCP host receives the preview image or textual
result returned by the corresponding tool.

The MCP SDK is installed from **requirements.txt** by the regular installer.
[Local MCP host configuration](https://modelcontextprotocol.io/docs/develop/connect-local-servers)

## MCP Live

Keep the editor open for live commands. The **Live** indicator appears when the
editor connects. Each window connects automatically while MCP is enabled.
Restart your MCP client after an update to refresh its tool list.

Use `run_workflow` for the saved version on disk. Use `run_tab` for the
current graph, including unsaved edits. Live edits leave the saved workflow
file untouched. Use **Save** in the editor to keep them. A run can still write
files through its output nodes.

| Tool | Action |
| --- | --- |
| `list_editors` | Find connected windows. Pass the chosen `editor_id` when several are open. |
| `list_tabs` | Find the active tab, open workflows, unsaved changes and revisions. |
| `select_tab` | Switch to a tab by its `tab_id`. |
| `open_workflow` | Open a saved workflow or return to its existing tab with unsaved edits intact. |
| `new_tab` | Create an empty workflow in a new tab. |
| `inspect_tab` | Read nodes, accessible parameters, ports and connections. Use `cluster_path` for nested graphs. |
| `focus_node` | Show a node in the editor using its full ID, including any parent clusters. |
| `describe_node` | Look up editable fields, choices, ports and available models for a node type. |
| `edit_tab` | Apply up to 100 operations to a single canvas as one undoable edit. |
| `undo_edit` | Undo the latest reversible MCP edit on the active tab if nothing has changed since. The MCP menu offers the same action. |
| `run_tab` | Queue the active tab or a target node. Use the job ID to track progress and retrieve results. |

### Try it without a model

Ask the assistant to create a new tab, connect a turquoise 512 × 320 image
to a preview node and run the tab. To do this directly, call `new_tab`, then
`edit_tab` with its `tab_id`, `revision` and this `operations` array.

~~~json
[
  {"op":"add","type":"create_color","as":"src","params":{"in_0":"#22bfa9","in_1":512,"in_2":320}},
  {"op":"add","type":"output","as":"view"},
  {"op":"connect","from":"src","output":"out","to":"view","input":"image"}
]
~~~

Call `run_tab` with the tab ID and the revision returned by `edit_tab`.
The preview appears in the editor. Editing also supports `set`, `move`,
`mode`, `disconnect` and `remove`. Use the latest revision for each change.
While an image, audio or video import is pending, you can still inspect the
workflow or switch tabs. Wait for the import to finish and inspect the tab
again before editing, undoing an MCP edit or starting a run.
If the editor reports a stale revision, inspect the tab again. After a
timeout, check the tab and the queue before repeating a command.

## Optional node packs

The editor tools work without these packs. Commands that act on pack nodes
require the corresponding pack to be installed and enabled.

| Tool | Action |
| --- | --- |
| `inspect_creaprompt` | Inspect categories, choices, presets and current prompt settings. |
| `edit_creaprompt` | Update selected categories or apply a preset. |
| `manage_creaprompt_preset` | Save or delete a preset on disk. Overwriting or deleting requires explicit confirmation. |
| `get_h3_prompt_guide` | Get the prompt structure for Ref2VA or FL2VA before writing clips. |
| `inspect_extender` | Read clips, prompts, references, validation state and available modes. |
| `set_clip_prompts` | Change prompts by clip number. Use the key `"3"` to edit only clip 3. |
| `edit_extender_clip` | Insert or remove a clip. Check which validated clips would be affected. |
| `set_extender_mode` | Set a supported Extender or Final Decode option. |
| `new_extender_project` | Reset the current timeline and cache and start a blank project or a sequence of prompts. |

Use `new_extender_project` only for an explicit fresh start. Workflow undo
cannot recover a cleared project cache or deleted preset. Changing resolution
may invalidate validated clips automatically.

In **Clip by Clip**, check `generation.extenders[].awaiting_validation` in
`get_run_status`. If present, stop and ask the user to review that clip and
tick **Validated** in SpaghUI before continuing. Running again too soon can
replace the candidate. **Full Batch** runs without that pause.

Inspect `generation.videos[].options` and `warnings` even for completed jobs.
The assembled video can be available when an optional export, FaceRefine,
RelayVSR or project backup fails. The report distinguishes generated clips,
manual validations and saved files.

For full H3 support, install the matching MiniMax H3 Extender update separately.
The original 1.2.9 pack lacks the Live queue hooks, per-clip reports of references
actually used and the cache history needed to undo changes to validated
FL2VA chains. Those changes can be refused on an older pack.
