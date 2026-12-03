# Publishing SpaghUI

Synchronize the SpaghUI source folder with the separate repository orion4d/SpaghUI. The main branch contains the latest
source; each released version also has a permanent ZIP in Releases.

The root licence is MIT; preserve THIRD_PARTY_NOTICES.md and bundled notices.
The .gitignore excludes environments, weights, data, caches and personal creations.
Keep public workflow examples on their neutral demo image/prompt.

## Release a version

1. Set VERSION to the new version, for example 0.1.3.
2. Update the source, the single requirements.txt and optional release notes.
3. Commit and push the source to the main branch.
4. Create and push a matching tag, for example v0.1.3.

The included GitHub Actions workflow builds and publishes:
- SpaghUI-0.1.3-Windows-x64.zip
- SpaghUI-0.1.3-SHA256SUMS.txt

It can also be started manually from Actions. Existing Releases are never overwritten.
The release ZIP contains a freshly generated MANIFEST.sha256. This is the ZIP used
by Settings > Updates; GitHub's automatic source-code ZIP is not its substitute.

To build the archive locally from committed source:

~~~powershell
python scripts/build_release.py
~~~

The files are written to dist/. This command does not publish anything.
You can then attach them manually to the matching GitHub Release.
No interpreter, venv, model weights or personal collections are bundled.
