"""Explicit, asynchronous installs of public native GitHub node packs."""
import json
from importlib import metadata as distributions
import time
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, build_opener
import zipfile

from spaghui_app.registry_browser import NoRedirect, RESERVED, decode
from studio_log import log
from spaghui_app.pack_versions import metadata, pending, queue, check_pack_root, transaction_lock
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO = re.compile(r'https://github\.com/([A-Za-z0-9][A-Za-z0-9-]{0,38})/([A-Za-z0-9_.-]{1,100})/?')
ID = re.compile(r'[a-z0-9][a-z0-9_-]{0,47}')
SHA = re.compile(r'[0-9a-f]{40}')
MAX_DOWNLOAD = 128 * 1024 * 1024
MAX_EXPANDED = 512 * 1024 * 1024
MAX_FILES = 20000


def repo_parts(url):
    m = REPO.fullmatch(url) if isinstance(url, str) else None
    if not m:
        raise ValueError('Enter a public GitHub repository URL (https://github.com/owner/repository).')
    owner, name = m.groups()
    if name.lower().endswith('.git'):
        name = name[:-4]
    if not name or name in ('.', '..'):
        raise ValueError('Invalid repository name.')
    return owner, name


def pack_id(value):
    if not isinstance(value, str) or not ID.fullmatch(value) or value in RESERVED | {"com0", "lpt0"}:
        raise ValueError('Pack ID must use lowercase letters, digits, underscores or hyphens (1–48 characters).')
    return value


def open_url(url):
    return build_opener(NoRedirect()).open(Request(url, headers={
        'User-Agent': 'SpaghUI-Custom-Nodes/1', 'Accept': 'application/vnd.github+json' if 'api.github.com/' in url else '*/*'}), timeout=30)


_rate_lock = threading.Lock()
_rate_until = 0.0


def api(path, *, list_response=False):
    global _rate_until
    with _rate_lock:
        if time.time() < _rate_until:
            raise ValueError('GitHub API rate limit reached. Retry after the limit resets.')
    try:
        with open_url('https://api.github.com/' + path) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
    except HTTPError as exc:
        headers = exc.headers or {}
        if exc.code == 429 or (exc.code == 403 and (headers.get('X-RateLimit-Remaining') == '0' or headers.get('Retry-After'))):
            now = time.time()
            try: reset = float(headers.get('X-RateLimit-Reset', 0))
            except (TypeError, ValueError): reset = 0
            try: retry = float(headers.get('Retry-After', 0))
            except (TypeError, ValueError): retry = 0
            with _rate_lock: _rate_until = max(_rate_until, reset, now + max(retry, 60))
            raise ValueError('GitHub API rate limit reached. Cached releases remain available when present.') from exc
        raise
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError('GitHub API response too large.')
    data = decode(raw)
    if not isinstance(data, list if list_response else dict):
        raise ValueError('Invalid GitHub response.')
    return data


def repository(url):
    owner, name = repo_parts(url)
    base = f'repos/{owner}/{name}'
    repo = api(base)
    if repo.get('private') is not False or str(repo.get('full_name', '')).lower() != f'{owner}/{name}'.lower():
        raise ValueError('Repository is not public or its identity changed.')
    return f'https://github.com/{owner}/{name}', base


def stable_tag(release):
    ref = release.get('tag_name') if isinstance(release, dict) else None
    if (not isinstance(release, dict) or release.get('draft') is not False or release.get('prerelease') is not False
            or not isinstance(ref, str) or not ref or len(ref) > 250
            or any(ord(c) < 32 or ord(c) == 127 for c in ref)):
        return None
    return ref


def list_versions(url):
    # Public release endpoints suffice for browsing; resolve() still validates
    # the repository identity and exact tag before any installation.
    owner, name = repo_parts(url)
    repo, base = f'https://github.com/{owner}/{name}', f'repos/{owner}/{name}'
    try: latest = stable_tag(api(base + '/releases/latest'))
    except HTTPError as exc:
        if exc.code != 404: raise
        latest = None
    tags = []
    # Bounded pagination, with explicit truncation indication.
    for page in range(1, 11):
        releases = api(base + f'/releases?per_page=100&page={page}', list_response=True)
        for release in releases:
            tag = stable_tag(release)
            if tag and tag not in tags: tags.append(tag)
        if len(releases) < 100: break
    if latest and latest not in tags: tags.insert(0, latest)
    return {'repository':repo, 'latest':latest, 'versions':tags, 'truncated':len(releases) == 100 and page == 10}


def resolve(url, version=None):
    repo_url, base = repository(url)
    if version is not None and (not isinstance(version, str) or not version or len(version) > 250 or any(ord(c) < 32 or ord(c) == 127 for c in version)):
        raise ValueError('Invalid release tag.')
    try:
        release = api(base + ('/releases/latest' if version is None else '/releases/tags/' + quote(version, safe='')))
    except HTTPError as exc:
        if exc.code == 404:
            raise ValueError('Stable GitHub release not found.') from exc
        raise
    ref = stable_tag(release)
    if not ref or (version is not None and ref != version): raise ValueError('No matching stable release available.')
    version = ref
    # Resolve the release tag, never a branch of the same name.
    revision = 'tags/' + ref
    gitref = api(base + '/git/ref/' + quote(revision, safe='/'))
    obj = gitref.get('object', {})
    for _ in range(8):
        sha = obj.get('sha', '')
        if not isinstance(sha, str) or not SHA.fullmatch(sha):
            raise ValueError('Invalid GitHub commit identity.')
        if obj.get('type') == 'commit':
            return repo_url, version, sha
        if obj.get('type') != 'tag':
            break
        obj = api(base + '/git/tags/' + sha).get('object', {})
    raise ValueError('Revision does not resolve to a commit.')


def download(repo, sha, dest):
    owner, name = repo_parts(repo)
    if not SHA.fullmatch(sha):
        raise ValueError('Invalid commit.')
    with open_url(f'https://codeload.github.com/{owner}/{name}/zip/{sha}') as response, dest.open('wb') as out:
        total = 0
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise ValueError('Archive exceeds 128 MiB download limit.')
            out.write(chunk)


def safe_component(part):
    stem = part.split('.')[0].lower().rstrip(' ')
    return (part not in ('', '.', '..') and len(part) <= 255 and not part.endswith(('.', ' '))
            and not any(ord(c) < 32 or c in '<>:"\\|?*' or ord(c) == 127 for c in part)
            and stem not in RESERVED | {'com0', 'lpt0', 'com¹', 'com²', 'com³', 'lpt¹', 'lpt²', 'lpt³', 'conin$', 'conout$'})


def extract(archive, dest):
    """GitHub source ZIP: one wrapper directory, root __init__.py; no links or overwrite."""
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if len(entries) > MAX_FILES or sum(x.file_size for x in entries) > MAX_EXPANDED:
            raise ValueError('Archive exceeds extraction limits.')
        roots, paths, files, parents = set(), {}, set(), set()
        for entry in entries:
            raw = entry.orig_filename
            if '\x00' in raw or raw.startswith('/') or '\\' in raw:
                raise ValueError('Unsafe archive path.')
            parts = raw.removesuffix('/').split('/')
            if not all(safe_component(x) for x in parts) or len(raw) > 1024:
                raise ValueError('Unsafe archive path.')
            roots.add(parts[0])
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or (entry.external_attr & 0x400):
                raise ValueError('Archive contains links or special files.')
            if mode == stat.S_IFDIR and not entry.is_dir() or mode == stat.S_IFREG and entry.is_dir():
                raise ValueError('Invalid archive file type.')
            if len(parts) == 1:
                if not entry.is_dir(): raise ValueError('Expected GitHub source wrapper directory.')
                continue
            for i in range(2, len(parts)+1):
                sub = '/'.join(parts[1:i]); key = sub.casefold()
                if key in paths and paths[key] != sub:
                    raise ValueError('Case-colliding archive paths.')
                paths[key] = sub
                if i < len(parts):
                    if key in files: raise ValueError('File/directory collision.')
                    parents.add(key)
            key = '/'.join(parts[1:]).casefold()
            if not entry.is_dir():
                if key in files or key in parents:
                    raise ValueError('Duplicate or colliding archive file.')
                files.add(key)
            elif key in files:
                raise ValueError('File/directory collision.')
            else:
                parents.add(key)
        if len(roots) != 1:
            raise ValueError('Expected a single GitHub source directory.')
        dest.mkdir()
        total = 0
        for entry in entries:
            parts = entry.orig_filename.removesuffix('/').split('/')[1:]
            if not parts: continue
            target = dest.joinpath(*parts)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, target.open('xb') as out:
                    while chunk := src.read(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_EXPANDED: raise ValueError('Archive exceeds extraction limit.')
                        out.write(chunk)
    init = dest / '__init__.py'
    if not init.is_file():
        raise ValueError('Not a native SpaghUI pack: root __init__.py is missing.')
    compile(init.read_bytes(), str(init), 'exec')  # syntax only; never import here


def dependency_constraints():
    # Protect the actual environment, including CUDA/local version suffixes,
    # not just the versions listed in the official requirements file.
    installed = {}
    for dist in distributions.distributions():
        name = canonicalize_name(dist.metadata['Name'])
        version = str(Version(dist.version))
        if name in installed and installed[name] != version:
            raise ValueError(f'Conflicting installed versions of {name}; repair Python environment first.')
        installed[name] = version
    return installed


def checked_requirements(req):
    lines = []
    for line in req.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'): continue
        line = re.split(r'\s+#', line, maxsplit=1)[0].strip()
        try: requirement = Requirement(line)
        except Exception as exc:
            raise ValueError(f'Unsupported requirement: {line[:160]}. Use standard package requirements without pip options or includes.') from exc
        if requirement.url:
            raise ValueError('Direct URL requirements are not supported; use published package versions.')
        lines.append(str(requirement))
    return lines


def install_requirements(folder):
    req = folder / 'requirements.txt'
    if not req.is_file(): return
    lines = checked_requirements(req)
    if not lines: return
    installed = dependency_constraints()
    with tempfile.TemporaryDirectory(prefix='spaghui-dependencies-') as temp, tempfile.TemporaryFile() as output:
        temp = Path(temp)
        constraints, requirements, report = temp/'constraints.txt', temp/'requirements.txt', temp/'report.json'
        constraints.write_text(''.join(f'{name}=={version}\n' for name,version in sorted(installed.items())), encoding='utf-8')
        requirements.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        # Python isolated mode prevents a pack-local pip.py or PYTHONPATH
        # from shadowing the real pip before the trust-controlled import.
        command = [sys.executable, '-I', '-m', 'pip', '--isolated', 'install', '--disable-pip-version-check', '--no-input', '--only-binary=:all:', '-c', str(constraints), '-r', str(requirements)]
        def run(args):
            result = subprocess.run(command+args, cwd=temp, stdout=output, stderr=subprocess.STDOUT, timeout=900)
            if result.returncode:
                output.seek(max(0, output.tell()-6000))
                raise RuntimeError('Dependency installation refused or failed. Existing package versions are protected; only compatible wheels are supported.\n' + output.read().decode('utf-8', 'replace'))
        run(['--dry-run', '--report', str(report)])
        plan = json.loads(report.read_text(encoding='utf-8'))
        new_packages = []
        for entry in plan['install']:
            name = canonicalize_name(entry['metadata']['name'])
            if name in installed or entry.get('is_direct'):
                raise ValueError(f'Dependency plan would replace an installed package or use a direct source: {name}.')
            version = str(Version(entry['metadata']['version']))
            new_packages.append(f'{name}=={version}')
        if new_packages:
            # Install only the new distributions selected by the resolver.
            # Do not resolve the shared environment a second time.
            requirements.write_text('\n'.join(new_packages)+'\n', encoding='utf-8')
            run(['--no-deps'])


class PackInstaller:
    def __init__(self, manager, registry):
        self.manager, self.registry = manager, registry
        self.lock = threading.Lock()
        self.job = {'state': 'idle', 'stage': '', 'name': '', 'error': '', 'history': []}

    def status(self):
        with self.lock: return {**self.job, 'history': list(self.job['history'])}

    def update(self, **kw):
        with self.lock:
            stage = kw.get('stage')
            if stage and stage != self.job['stage']:
                self.job['history'].append(stage)
            self.job.update(kw)

    def check_target(self, name):
        m = self.manager
        cfg = m._read()
        check_pack_root(m)
        m.root.mkdir(parents=True, exist_ok=True)
        taken = {p.name.casefold() for p in m.root.iterdir()} | {x.casefold() for x in set(cfg['enabled']) | set(cfg['pendingUninstall']) | set(m.loaded)}
        if name.casefold() in taken:
            raise ValueError('Pack folder already exists or is pending removal. No files overwritten.')
        return cfg

    def start(self, payload, current_version, catalog):
        if not isinstance(payload, dict) or payload.get('confirmed') is not True:
            raise ValueError('Explicit trust confirmation required.')
        name = pack_id(payload.get('id'))
        mode = payload.get('source')
        if set(payload) not in ({'id','source','confirmed','url'}, {'id','source','confirmed','url','version'}):
            raise ValueError('Invalid installation request.')
        if mode == 'registry':
            repo_parts(payload['url'])
            if not isinstance(current_version, str): current_version = ''
        elif mode in ('url', 'update'):
            repo_parts(payload['url'])
        else:
            raise ValueError('Invalid installation request.')
        with self.manager.lock:
            check_pack_root(self.manager)
            if mode == 'update':
                cfg = self.manager._read()
                expected = metadata(self.manager.root / name)
                if not expected or expected['repository'].lower() != payload['url'].lower() or name in cfg['pendingUninstall'] or pending(self.manager, name):
                    raise ValueError('Pack is not managed, changed, or already pending a change.')
                if not payload.get('version'): raise ValueError('Select a stable release.')
            else:
                self.check_target(name)
                expected = None
            with self.lock:
                if self.job['state'] == 'running': raise ValueError('An installation is already running.')
                self.job = {'state':'running','stage':'Resolving repository…','name':name,'error':'','history':['Resolving repository…']}
            worker = threading.Thread(target=self.run, args=(dict(payload), current_version, set(catalog), expected), daemon=False)
            try: worker.start()
            except Exception:
                self.update(state='failed', stage='Installation failed', error='Could not start installation.'); raise
        return self.status()

    def run(self, payload, current_version, catalog, expected=None):
        name = payload['id']; m = self.manager
        try:
            if payload['source'] == 'registry' or (expected and expected['source'] == 'registry'):
                data = self.registry.status(refresh=True)
                if not data['available'] or data['stale']:
                    raise ValueError('Registry could not be refreshed; installation refused.')
                pack = next((p for p in data['packs'] if p['id'] == name), None)
                if not pack: raise ValueError('Pack is no longer in the registry.')
                if pack['repository'] != payload['url']:
                    raise ValueError('Repository changed since confirmation. Refresh the registry and try again.')
                # A build named x.y.z-anything (0.1.6-dev, 1.0.0-rc1, 1.0.0+local...) counts as x.y.z, as in the manager page.
                release = re.fullmatch(r'(\d+\.\d+\.\d+)(?:[-+].*)?', current_version or '')
                if not release or tuple(map(int,release.group(1).split('.'))) < tuple(map(int,pack['min_spaghui_version'].split('.'))):
                    raise ValueError('SpaghUI version does not meet the minimum requirement or is unknown.')
                if not expected and any(n['id'] in catalog for n in pack['nodes']): raise ValueError('A declared node ID is already registered.')
                url = pack['repository']
            else:
                url = payload['url']
                if not expected and name in catalog: raise ValueError('Pack ID already used by a loaded node.')
            repo, version, sha = resolve(url, payload.get('version'))
            if expected and expected['version'] == version and expected['commit'] == sha:
                raise ValueError('This exact release is already installed.')
            self.update(stage='Downloading source…', version=version)
            check_pack_root(m)
            with tempfile.TemporaryDirectory(prefix='.pack-install-', dir=m.root.parent) as temp:
                temp = Path(temp); archive = temp / 'source.zip'; folder = temp / 'pack'
                download(repo, sha, archive)
                self.update(stage='Checking and extracting archive…')
                extract(archive, folder)
                if (folder / 'requirements.txt').is_file():
                    self.update(stage='Installing Python dependencies…')
                    install_requirements(folder)
                # Record provenance for later updates; no registry identity inferred from folder alone.
                meta = folder / '.spaghui-install.json'
                meta.write_text(json.dumps({'repository':repo,'version':version,'commit':sha,'source':expected['source'] if expected else payload['source']}, indent=2)+'\n', encoding='utf-8')
                self.update(stage='Installing pack…')
                with m.lock, transaction_lock(m):
                    if expected:
                        if name in m._read()['pendingUninstall']: raise ValueError('Pack is pending uninstall.')
                        queue(m, name, folder, expected)
                    else:
                        cfg = self.check_target(name)
                        target = m.root / name
                        folder.rename(target)
                        try:
                            cfg['enabled'] = sorted(set(cfg['enabled']) | {name})
                            m._write(cfg)
                        except Exception:
                            target.rename(folder)
                            raise
            log.info('[Custom Nodes] %s · %s %s; restart required', name, 'Staged' if expected else 'Installed', version)
            self.update(state='done',stage='Version change · Restart required' if expected else 'Installed · Restart required', version=version)
        except Exception as exc:
            log.exception('[Custom Nodes] %s · Installation failed', name)
            message = str(exc)
            if self.status()['stage'] in ('Installing Python dependencies…','Installing pack…'):
                message += '\nPython dependencies, if installed, are not automatically rolled back.'
            self.update(state='failed',stage='Installation failed',error=message[:9000])
