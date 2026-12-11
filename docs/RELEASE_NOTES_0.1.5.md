# SpaghUI 0.1.5

## Fill / Gradient Generator

- Create an opaque solid fill or a gradient with up to ten individually editable colors.
- Set transparency for each color and see it over the checkerboard preview.
- Drag the stops along the gradient bar or enter their positions as percentages.
  **Distribute evenly** restores regular spacing.
- Move the transparent end point of a single-color fade. The rendered image
  and **Full mask** carry the resulting alpha.
- Custom positions are saved in workflows and presets. Existing presets without
  positions continue to use evenly spaced stops.

## Local MCP server

- An MCP-capable assistant can browse nodes and saved workflows, queue a
  workflow or a targeted preview, track or stop a job, and retrieve a result.
- Open **MCP** after **Export** to enable access and copy the client
  configuration. The setting is remembered. Turning it off blocks further
  MCP tool access while queued or running jobs continue.
- The local MCP process uses the same SpaghUI job queue. The SDK is installed
  from **requirements.txt**. [MCP setup guide](https://github.com/orion4d/SpaghUI/blob/main/docs/MCP.md)

## Windows installation

Clone the repository or extract **SpaghUI-0.1.5-Windows-x64.zip**. Run
**installer_windows.bat**, then **lancer_windows.bat**. The ZIP includes the
public example workflows and MetaPrompt lists. Model weights are obtained
separately. [Installation guide](https://github.com/orion4d/SpaghUI/blob/main/INSTALLATION.md)
