# Local MCP server

Start SpaghUI with **lancer_windows.bat**, open **MCP** after **Export** in
the toolbar, then switch on **Enable MCP access**. Access starts disabled.
SpaghUI remembers this
setting across restarts. Switching it off blocks further MCP tool access
while jobs already in the queue continue.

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

