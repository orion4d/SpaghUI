# Publishing SpaghUI

Use the Git repository as the source for public builds. Review the diff before
committing, especially changed examples and prompt lists. Keep personal files
in `workflow/_perso/` and `lists/_perso/`. Keep the website outside releases.
A tracked example remains tracked even if a local ignore rule matches it.

## Checks

Pull requests and pushes to `main` run the CPU installer, the installation check,
the unit tests and JavaScript syntax checks on Linux with Python 3.13.
To run tests locally in an installed environment, use

~~~sh
python -B scripts/check_install.py --mode cpu
python -B -m unittest discover -s spaghui_app/tests -v
~~~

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
The automatic GitHub source ZIP has no release manifest. Recommend a Git clone
or the packaged Windows ZIP for installations that need in-app updates.
