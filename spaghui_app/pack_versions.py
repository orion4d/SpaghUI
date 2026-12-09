"""Local provenance and deferred pack replacement. No network at startup."""
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from uuid import uuid4


def plain(path):
    return not path.is_symlink() and not getattr(path, 'is_junction', lambda: False)()


def check_pack_root(manager):
    for path in (manager.root.parent, manager.root):
        if not plain(path):
            raise ValueError('Unsafe custom nodes directory.')


@contextmanager
def transaction_lock(manager, timeout=120):
    """One OS-owned lock per data directory; never unlink the lock file.

    Cover the whole startup trial, including the import and validation, and
    serialize other processes publishing pack/config changes. The OS releases
    the lock when the owning process exits, including abnormal termination.
    """
    check_pack_root(manager)
    directory = manager.root.parent
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'custom_nodes.lock'
    if not plain(path):
        raise ValueError('Unsafe custom nodes lock path.')
    with path.open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise ValueError('Another process is updating or loading custom nodes; retry startup.') from exc
                time.sleep(0.1)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def safe_root(manager):
    check_pack_root(manager)
    root = manager.root.parent / 'custom_nodes_updates'
    for path in (manager.root.parent, manager.root, root):
        if not plain(path):
            raise ValueError('Unsafe custom nodes update directory.')
    root.mkdir(parents=True, exist_ok=True)
    return root


def metadata(folder):
    if not plain(folder) or not folder.is_dir(): return None
    path = folder / '.spaghui-install.json'
    try:
        if not plain(path) or not path.is_file() or path.stat().st_size > 16384: return None
        data = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or data.get('source') not in ('registry', 'url')
                or not isinstance(data.get('repository'), str)
                or not re.fullmatch(r'https://github\.com/[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}', data['repository'])
                or not isinstance(data.get('version'), str) or not data['version']
                or not isinstance(data.get('commit'), str) or not re.fullmatch('[0-9a-f]{40}', data['commit'])): return None
        return {k: data[k] for k in ('repository','version','commit','source')}
    except (OSError, ValueError): return None


def pending(manager, name):
    root = manager.root.parent / 'custom_nodes_updates'
    item = root / name
    if not all(plain(p) for p in (manager.root.parent, manager.root, root, item, item/'staged')): return None
    return metadata(item / 'staged')


def queue(manager, name, folder, expected):
    root = safe_root(manager)
    target = manager.root / name
    if metadata(target) != expected: raise ValueError('Installed pack changed; retry.')
    item = root / name
    if not plain(item): raise ValueError('Unsafe update path.')
    item.mkdir(exist_ok=True)
    if (item/'staged').exists() or not plain(item/'staged'): raise ValueError('A version change is already pending.')
    if (item/'previous').exists() or not plain(item/'previous'):
        raise ValueError('Previous version change awaits validation; enable the pack and restart first.')
    # Record the current identity before publishing the staged directory.
    expected_path = item/'expected.json'
    if not plain(expected_path): raise ValueError('Unsafe update metadata path.')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=item, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(expected, handle)
    try: temp.replace(expected_path)
    finally: temp.unlink(missing_ok=True)
    folder.rename(item/'staged')


def cleanup_backups(item):
    """Archive previous versions outside the transaction and discovery roots.

    A successful import does not prove that the old directory contains only
    distributed files. Retain the whole directory (including local edits) and
    use an atomic rename, never overwrite a previous recovery copy.
    """
    archived = []
    for backup in [item/'previous', *item.glob('backup-*')]:
        if not plain(backup):
            raise ValueError('Unsafe backup path.')
        if backup.exists():
            if not backup.is_dir(): raise ValueError('Invalid backup directory.')
            root = item.parent.parent / 'custom_nodes_backups'
            destination = root / item.name
            if not all(plain(p) for p in (root, destination)):
                raise ValueError('Unsafe recovery directory.')
            destination.mkdir(parents=True, exist_ok=True)
            recovery = destination / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex)
            backup.rename(recovery)
            archived.append(recovery)
    for marker in ('expected.json', 'loading', 'validated'):
        (item/marker).unlink(missing_ok=True)
    # Do not delete unexpected files in the transaction directory.
    if not any(item.iterdir()): item.rmdir()
    return archived


def trial(manager, name):
    item = manager.root.parent / 'custom_nodes_updates' / name
    if not all(plain(p) for p in (manager.root.parent, manager.root, item.parent, item,
                                  item/'previous', item/'expected.json', item/'loading', item/'validated')):
        return None
    if (item/'previous').is_dir() and (item/'expected.json').is_file() and not (item/'validated').exists():
        expected = json.loads((item/'expected.json').read_text(encoding='utf-8'))
        if metadata(item/'previous') == expected and expected:
            return item
    return None


def begin_trial(manager, name):
    item = trial(manager, name)
    if item is not None:
        (item/'loading').touch(exist_ok=True)
    return item


def finish_trial(item):
    # Record success before removing the rollback copy; cleanup can be retried.
    (item/'validated').touch(exist_ok=True)
    (item/'loading').unlink(missing_ok=True)
    return cleanup_backups(item)


def rollback(manager, name, item):
    target, previous, rejected = manager.root/name, item/'previous', item/'rejected'
    check_pack_root(manager)
    if not all(plain(p) for p in (item.parent, item, target, previous, rejected)):
        raise ValueError('Unsafe rollback path.')
    if not previous.is_dir(): raise ValueError('Rollback copy missing.')
    if rejected.exists(): shutil.rmtree(rejected)
    if target.exists(): target.rename(rejected)
    try: previous.rename(target)
    except BaseException:
        if rejected.exists() and not target.exists(): rejected.rename(target)
        raise
    # The original pack is restored even if cleanup fails.
    for marker in ('loading', 'validated', 'expected.json'):
        (item/marker).unlink(missing_ok=True)
    if rejected.exists(): shutil.rmtree(rejected)
    cleanup_backups(item)


def apply(manager, config, emit):
    check_pack_root(manager)
    root = manager.root.parent / 'custom_nodes_updates'
    if not plain(root): raise ValueError('Unsafe custom nodes update directory.')
    if not root.exists(): return set()
    root = safe_root(manager)
    blocked = set()
    for item in sorted(root.iterdir()):
        name = item.name
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,47}', name) or not plain(item) or not item.is_dir(): continue
        staged, previous, target = item/'staged', item/'previous', manager.root/name
        try:
            if not all(plain(p) for p in (staged, previous, target, item/'expected.json', item/'loading', item/'validated', item/'rejected')):
                raise ValueError('Unsafe version change path.')
            if name in config['pendingUninstall']:
                shutil.rmtree(item)
                continue
            if previous.exists() and not target.exists(): previous.rename(target)
            if (item/'rejected').exists(): shutil.rmtree(item/'rejected')
            if not staged.exists():
                if previous.exists() and not (item/'validated').exists():
                    if not trial(manager, name):
                        raise ValueError('Rollback metadata is invalid; backup retained for manual recovery.')
                    if (item/'loading').exists():
                        rollback(manager, name, item)
                        emit(f'[Custom Nodes] {name} ... [ROLLED BACK] Previous startup interrupted during pack loading.')
                    # Disabled/Safe Mode packs keep a temporary copy until first successful import.
                    continue
                if metadata(target) and (target/'__init__.py').is_file(): cleanup_backups(item)
                continue
            expected = json.loads((item/'expected.json').read_text(encoding='utf-8'))
            new = metadata(staged)
            if not new or metadata(target) != expected or new['repository'].lower() != expected['repository'].lower():
                raise ValueError('Pack identity changed; staged update not applied.')
            if not (staged/'__init__.py').is_file(): raise ValueError('Staged package incomplete.')
            if previous.exists(): raise ValueError('A previous version change awaits validation.')
            target.rename(previous)
            try: staged.rename(target)
            except BaseException:
                previous.rename(target)
                raise
            emit(f'[Custom Nodes] {name} ... [VERSION CHANGED] {expected["version"]} -> {new["version"]} (awaiting load)')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if name in config['pendingUninstall']: blocked.add(name)
            manager.errors[name] = f'Version change failed: {exc}'
            emit(f'[Custom Nodes] {name} ... [FAILED] Version change: {exc}')
    return blocked


class ReleaseCache:
    """Lazy metadata cache. Downloads always resolve the release independently."""
    TTL = 3600
    MAX_BYTES = 16 * 1024 * 1024
    MAX_REPOS = 256

    def __init__(self, project, fetch, canonicalize):
        self.path = Path(project)/'data'/'custom_nodes_releases_cache.json'
        self.fetch = fetch
        self.canonicalize = canonicalize
        self.lock = threading.Lock()
        self.entries = None

    @staticmethod
    def valid_tag(tag):
        return isinstance(tag, str) and 0 < len(tag) <= 250 and not any(ord(c) < 32 or ord(c) == 127 for c in tag)

    def valid_entry(self, key, entry):
        try:
            return (isinstance(entry, dict) and self.canonicalize(entry['repository']).lower() == key
                    and type(entry['fetchedAt']) in (int, float) and 0 <= entry['fetchedAt'] <= time.time()
                    and isinstance(entry['versions'], list) and len(entry['versions']) <= 1001
                    and all(self.valid_tag(tag) for tag in entry['versions'])
                    and len(set(entry['versions'])) == len(entry['versions'])
                    and (entry['latest'] is None or entry['latest'] in entry['versions'])
                    and type(entry['truncated']) is bool)
        except (KeyError, TypeError, ValueError): return False

    def load(self):
        if self.entries is not None: return
        self.entries = {}
        try:
            if not plain(self.path) or not plain(self.path.parent): return
            with self.path.open('rb') as f: raw = f.read(self.MAX_BYTES + 1)
            if len(raw) > self.MAX_BYTES: return
            data = json.loads(raw)
            if data.get('schema_version') != 1 or not isinstance(data.get('repositories'), dict): return
            self.entries = {key: entry for key, entry in data['repositories'].items() if self.valid_entry(key, entry)}
        except (OSError, ValueError, TypeError, AttributeError, RecursionError): pass

    def save(self):
        # Bound disk usage; retain the most recently fetched lists.
        self.entries = dict(sorted(self.entries.items(), key=lambda item: item[1]['fetchedAt'], reverse=True)[:self.MAX_REPOS])
        data = {'schema_version':1, 'repositories':self.entries}
        raw = json.dumps(data, ensure_ascii=True, separators=(',', ':')).encode('utf-8')
        while len(raw) > self.MAX_BYTES and self.entries:
            self.entries.pop(next(reversed(self.entries)))
            raw = json.dumps(data, ensure_ascii=True, separators=(',', ':')).encode('utf-8')
        if not plain(self.path) or not plain(self.path.parent): raise ValueError('Unsafe release cache path.')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix='.releases-', suffix='.tmp', delete=False) as f:
                temp = Path(f.name); f.write(raw)
            temp.replace(self.path)
        finally:
            if temp is not None: temp.unlink(missing_ok=True)

    def status(self, url, refresh=False):
        url = self.canonicalize(url)
        key = url.lower()
        with self.lock:
            self.load()
            cached = self.entries.get(key)
            if cached and not refresh and time.time() - cached['fetchedAt'] < self.TTL:
                return {**cached, 'source':'cache', 'stale':False, 'error':''}
            try:
                entry = {**self.fetch(url), 'fetchedAt':time.time()}
                if not self.valid_entry(key, entry): raise ValueError('Invalid release list.')
            except Exception as exc:
                if cached: return {**cached, 'source':'cache', 'stale':True, 'error':str(exc)[:1000]}
                raise
            self.entries[key] = entry
            warning = ''
            try: self.save()
            except (OSError, ValueError): warning = 'Release list loaded but could not be cached on disk.'
            return {**entry, 'source':'online', 'stale':False, 'error':'', 'warning':warning}
