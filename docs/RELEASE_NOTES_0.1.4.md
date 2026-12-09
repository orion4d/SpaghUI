# SpaghUI 0.1.4

SpaghUI now includes a native **Custom Nodes Manager** and connects to the
independent community registry. Thanks to tritant for the contribution.
[Pull request #4](https://github.com/orion4d/SpaghUI/pull/4) ·
[Community Registry](https://github.com/tritant/SpaghUI-Registry)

- Browse and search the catalog, including offline access to the cached catalog.
- Install packs from the registry or from a public GitHub repository with a stable release.
- Enable, disable, uninstall or change the version of a pack. Update installed packs individually or together.
- Find packs that provide missing nodes in a workflow, including nodes inside clusters.
- Recover previous pack files from `data/custom_nodes_backups/` after an update.
- Start with `lancer_windows.bat --safe-mode` to skip community packs. A failed
  pack update can roll back to the previous version.
- Keep workflow connections and known non-sensitive settings when a pack is
  unavailable. If SpaghUI has no schema for a missing node, it protects the
  original from overwrite and offers a sanitized copy.

Restart SpaghUI after changing installed packs. Community packs execute
Python in the SpaghUI process, so install packs from authors you trust.

On Windows, install from a Git clone or extract
**SpaghUI-0.1.4-Windows-x64.zip**. Run **installer_windows.bat**, then
**lancer_windows.bat**. The ZIP includes the public examples and MetaPrompt
lists. Model weights are obtained separately.
[Installation guide](https://github.com/orion4d/SpaghUI/blob/main/INSTALLATION.md)
