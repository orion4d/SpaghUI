"""Read-only community registry browser. No community code is downloaded or run."""
from http.client import HTTPException
import json
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.request import Request, build_opener, HTTPRedirectHandler

URL = 'https://raw.githubusercontent.com/tritant/SpaghUI-Registry/catalog/registry.json'
# Stable release tags of every pack, refreshed by the Registry's own workflow (no GitHub API call here).
RELEASES_URL = 'https://raw.githubusercontent.com/tritant/SpaghUI-Registry/catalog/releases.json'
CATEGORIES = ('Image', 'Video', 'Audio', 'Text', '3D', 'Models', 'Utilities', 'Other')
MAX_BYTES = 4 * 1024 * 1024
TTL = 3600
RETRY = 60
RESERVED = {'con', 'prn', 'aux', 'nul'} | {f'{p}{i}' for p in ('com', 'lpt') for i in range(1, 10)}


def unique_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('Duplicate JSON key.')
        out[key] = value
    return out


def invalid_constant(value):
    raise ValueError('Invalid JSON constant.')


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def text(value, limit):
    return (isinstance(value, str) and 0 < len(value) <= limit and value.strip() == value
            and all(32 <= ord(c) != 127 and not 0xD800 <= ord(c) <= 0xDFFF for c in value))


def matches(value, pattern):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def validate(data):
    if (not isinstance(data, dict) or set(data) != {'schema_version', 'packs'}
            or type(data['schema_version']) is not int or data['schema_version'] != 1
            or not isinstance(data['packs'], list)):
        raise ValueError('Unsupported or invalid registry schema.')
    ids, repos, nodes = set(), set(), set()
    for p in data['packs']:
        if not isinstance(p, dict) or set(p) != {'id', 'name', 'author', 'description', 'repository', 'category', 'license', 'min_spaghui_version', 'nodes'}:
            raise ValueError('Invalid registry pack fields.')
        pid, repo = p['id'], p['repository']
        if not matches(pid, r'[a-z0-9][a-z0-9_-]{0,47}') or pid in RESERVED or pid in ids:
            raise ValueError('Invalid or duplicate pack ID.')
        if (not matches(repo, r'https://github\.com/[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}')
                or repo.rsplit('/', 1)[-1] in ('.', '..') or repo.lower().endswith('.git') or repo.lower() in repos):
            raise ValueError('Invalid or duplicate repository URL.')
        ids.add(pid); repos.add(repo.lower())
        if (not all(text(p[k], n) for k, n in [('name', 100), ('author', 100), ('description', 500), ('license', 100)])
                or p['category'] not in CATEGORIES or not text(p['min_spaghui_version'], 32)
                or not matches(p['min_spaghui_version'], r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)')
                or not isinstance(p['nodes'], list) or not 1 <= len(p['nodes']) <= 1000):
            raise ValueError('Invalid registry pack metadata.')
        for n in p['nodes']:
            if (not isinstance(n, dict) or set(n) != {'id', 'name'} or not matches(n['id'], r'[A-Za-z0-9_-]{1,48}')
                    or n['id'] in nodes or not text(n['name'], 100)):
                raise ValueError('Invalid or duplicate registry node.')
            nodes.add(n['id'])
    return data


def release_tag(value):
    return (isinstance(value, str) and 0 < len(value) <= 250
            and not any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF for c in value))


def validate_releases(data, catalog):
    if (not isinstance(data, dict) or type(data.get('schema_version')) is not int or data['schema_version'] != 1
            or not isinstance(data.get('packs'), dict)):
        raise ValueError('Unsupported or invalid releases schema.')
    known = {p['id'] for p in catalog['packs']}
    releases = {}
    for pid, entry in data['packs'].items():
        if pid not in known:
            continue
        # Unknown fields are ignored so the Registry can publish more per-pack data later.
        if not isinstance(entry, dict) or not {'latest', 'versions'} <= set(entry):
            raise ValueError('Invalid releases entry.')
        versions, latest = entry['versions'], entry['latest']
        if (not isinstance(versions, list) or len(versions) > 1000 or not all(release_tag(v) for v in versions)
                or len(set(versions)) != len(versions) or (latest is not None and latest not in versions)):
            raise ValueError('Invalid release tags.')
        releases[pid] = {'latest': latest, 'versions': versions}
    return releases


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def download_catalog():
    req = Request(URL, headers={'User-Agent': 'SpaghUI-Registry/1', 'Accept': 'application/json, text/plain'})
    with build_opener(NoRedirect()).open(req, timeout=8) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError('Registry exceeds the download size limit.')
    return validate(decode(raw))


def download_releases(catalog):
    req = Request(RELEASES_URL, headers={'User-Agent': 'SpaghUI-Registry/1', 'Accept': 'application/json, text/plain'})
    with build_opener(NoRedirect()).open(req, timeout=8) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError('Release list exceeds the download size limit.')
    return validate_releases(decode(raw), catalog)


class RegistryBrowser:
    def __init__(self, project):
        self.path = Path(project) / 'data' / 'custom_nodes_registry_cache.json'
        self.lock = threading.Lock()
        self.catalog = None
        self.releases = {}
        self.fetched_at = None
        self.last_attempt = None
        self.error = ''
        self.cache_warning = ''
        self.checked_disk = False

    def _load_cache(self):
        if self.checked_disk:
            return
        self.checked_disk = True
        try:
            with self.path.open('rb') as f:
                raw = f.read(MAX_BYTES + 1024)
            if len(raw) >= MAX_BYTES + 1024:
                raise ValueError('Cache exceeds size limit.')
            cached = decode(raw)
            stamp = cached['fetchedAt']
            if type(stamp) not in (int, float) or not 0 <= stamp <= time.time():
                raise ValueError('Invalid cache timestamp.')
            catalog = validate(cached['catalog'])
            self.catalog, self.fetched_at = catalog, stamp
            try:
                self.releases = validate_releases(cached.get('releases', {'schema_version': 1, 'packs': {}}), catalog)
            except (ValueError, TypeError, KeyError, RecursionError):
                self.releases = {}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            self.cache_warning = 'Local registry cache could not be read.'

    def _save_cache(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             prefix='.registry-', suffix='.tmp', delete=False) as f:
                temp = Path(f.name)
                json.dump({'fetchedAt': self.fetched_at, 'catalog': self.catalog,
                           'releases': {'schema_version': 1, 'packs': self.releases}},
                          f, ensure_ascii=False, separators=(',', ':'))
            temp.replace(self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def status(self, refresh=False):
        with self.lock:
            self._load_cache()
            now = time.time()
            fresh = self.fetched_at is not None and 0 <= now - self.fetched_at < TTL
            retry_due = self.last_attempt is None or time.monotonic() - self.last_attempt >= RETRY
            source = 'cache' if self.catalog is not None else 'unavailable'
            if refresh or ((not fresh or self.error) and retry_due):
                self.last_attempt = time.monotonic()
                try:
                    catalog = download_catalog()
                except (OSError, ValueError, RecursionError, HTTPException) as exc:
                    self.error = f'Registry refresh failed: {exc}'
                else:
                    self.catalog, self.fetched_at = catalog, time.time()
                    self.error, self.cache_warning = '', ''
                    try:
                        self.releases = download_releases(catalog)
                    except (OSError, ValueError, RecursionError, HTTPException):
                        # Optional: without it, versions are read from GitHub as before.
                        # Never associate old tags with a newly fetched catalog.
                        self.releases = {}
                        self.cache_warning = 'Release list unavailable. Checking versions via GitHub.'
                    source = 'online'
                    try:
                        self._save_cache()
                    except OSError:
                        self.cache_warning = 'Registry loaded but could not be saved to disk.'
            return {'packs': self.catalog['packs'] if self.catalog is not None else [],
                    'releases': self.releases if self.catalog is not None else {},
                    'available': self.catalog is not None, 'source': source, 'fetchedAt': self.fetched_at,
                    'stale': self.catalog is not None and (bool(self.error) or time.time() - self.fetched_at >= TTL),
                    'error': self.error, 'warning': self.cache_warning}
