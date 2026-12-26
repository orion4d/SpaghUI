# Publishing SpaghUI

Use the Git repository as the source for public builds. Review the diff before
committing, especially changed examples and prompt lists. Keep personal files
in `workflow/_perso/` and `lists/_perso/`. Keep the website outside releases.
A tracked example remains tracked even if a local ignore rule matches it.

## Sync a separate development installation

Run `scripts/sync_sources.py` from the root of a clean Git checkout with
Python 3.13 and Git. The other folder must already contain a separate,
non-Git SpaghUI installation. No packages, network access or GPU are needed.
Close the application and pause edits in both folders during a copy.

In PowerShell, set `$dev` to your installation path. Start with a preview.

~~~powershell
$dev = "D:\LocalApps\SpaghUI"
python -B scripts/sync_sources.py from-git --dev $dev
~~~

- **from-git** copies committed changes to the development installation.
  Pull updates in your Git client first.
- **to-git** copies edits from development into the Git working tree.
  Review the diff, commit and push separately. The tool never stages files.

Check the paths, direction and every listed file. Repeat the same command with
`--apply TOKEN`, replacing `TOKEN` with the code printed by that preview.
Do this once even if the two installations match to record their common
starting point. A changed plan requires another preview. During later syncs,
changes at the destination or on both sides block the entire copy. Resolve
differences by hand and preview again. Exit codes are 0 for success, 1 for
conflicts and 2 for errors.

Only supported application files already tracked in Git are considered.
The tool skips workflows, lists, presets, the website, models, environments
and local data. It ignores CRLF/LF differences. Review new development files
manually before adding them to Git. Files removed from Git are reported and
left in place. Review those separately, especially when renaming a node.

The development installation stores local checksums in
`000-dev/sync-sources/base.json`. Each copy saves replaced files under
`backup-*/originals/` in that directory. A failed copy attempts to roll back.
After a forced shutdown, verify that no sync is running, inspect
`changes.json` in the latest backup and restore the corresponding originals
to the recorded target if necessary. A null previous checksum denotes a new
file. Review it manually. Remove a stale `sync.lock` only after recovery.
Keep this directory private.

## Checks

Pull requests and pushes to `main` run the [CPU workflow](../.github/workflows/tests.yml)
on Ubuntu 24.04 with Python 3.13. It installs and checks SpaghUI, runs the
unit tests, checks editor JavaScript syntax with Node.js and exercises the
editor in headless Chromium.

From the project root, activate the installed virtual environment. Check
the installation with `python -B scripts/check_install.py --mode cpu` or
`python -B scripts/check_install.py --mode cuda --require-cuda` as appropriate.
Then run the offline unit tests.

~~~sh
python -m pip check
python -B -m unittest discover -s spaghui_app/tests -v
~~~

For browser testing, use a disposable checkout and test environment. Install
the extra browser tools once, then run the editor test.

~~~sh
python -m pip install playwright==1.56.0
python -m playwright install chromium
python -B scripts/test_editor.py
~~~

On a CUDA machine, run one [vision check](../scripts/test_vision_gpu.py)
at a time. `ernie-mini` exercises sampling with synthetic weights. It does
not validate a full ERNIE checkpoint.

~~~sh
python -B scripts/test_vision_gpu.py ernie-mini
python -B scripts/test_vision_gpu.py depth-video --models models
~~~

The other render cases are `depth-v2`, `depth-v3`, `birefnet` and `kandinsky`.
These and `depth-video` require local weights. Set `--models` to the models
root, including `vae/` for Kandinsky. Use `--weights` to override the main
checkpoint and `--output` to save samples in a new directory.

Keep the ongoing version such as `0.1.8-dev` on `main` for as many changes as
needed. Users of Git clones can update between releases. No ZIP is needed for
routine fixes or contributions.

## Release a version

1. Set `VERSION` to a stable version such as `0.1.8`. Update the README, third-party
   notices, optional release notes and the single requirements.txt as needed.
2. Commit and push the reviewed changes. Wait for tests to pass.
3. Create and push a tag matching `VERSION` exactly, without a leading `v`.
4. When you want a ZIP, open **Actions → Prepare versioned release → Run workflow**.
   Choose the matching tag. After the tests and Windows build pass, download
   and extract the artifact. Pushing changes, merging pull requests and creating
   tags never trigger a ZIP build or a publication.
5. In **Releases**, choose the matching tag and attach both files from the artifact,
   for example `SpaghUI-0.1.8-Windows-x64.zip` and `SpaghUI-0.1.8-SHA256SUMS.txt`.
   Check the notes and publish when ready. The workflow never publishes a release.

To build locally from clean, committed source, run

~~~sh
python scripts/build_release.py
~~~

The builder writes the files to `dist/` and verifies the ZIP. Each release archive
contains its own generated `MANIFEST.sha256`. Keep that file out of Git.
The builder rejects tracked files matching the project's ignore rules.
Review the tracked workflows and lists manually for private content as well.
Before publishing, check a clean install, an upgrade from the previous release
and a downgrade in disposable directories. Confirm that existing workflows,
user files and model paths survive both changes.
The automatic GitHub source ZIP has no release manifest. Recommend a Git clone
or the packaged Windows ZIP for installations that need in-app updates.
