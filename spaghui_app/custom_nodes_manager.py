"""Local, opt-in discovery of native community node packages.

Changing the configuration affects the next server start only. Community code
runs in the SpaghUI process, not in a sandbox. Never enable untrusted code.
"""
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time

from nodes import ModelFiles, Node
from node_extensions import Routes

from studio_log import history, log
from spaghui_app.pack_versions import metadata, pending as pending_version, apply, check_pack_root, begin_trial, finish_trial, rollback, transaction_lock


def startup_format(message, level=logging.INFO):
    # Use the exact native Studio Console formatter before main() installs
    # its terminal handler. Do not replay or duplicate early messages.
    return history.formatter.format(log.makeRecord(log.name, level, __file__, 0,
                                                    message, (), None))


def startup_message(message, level=logging.INFO):
    print(startup_format(message, level), flush=True)
    log.log(level, message)


def startup_result(prefix, result, level=logging.INFO, *, exc_info=False):
    # The terminal line describes an INFO loading attempt, whose outcome is
    # appended immediately. The Studio history also records the final severity.
    print(result, flush=True)
    log.log(level, prefix + result, exc_info=exc_info)


IDENTIFIER = re.compile(r"[a-zA-Z0-9_-]{1,48}")
PACK_NAME = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}")


def is_junction(path):
    return getattr(path, "is_junction", lambda: False)()


class CustomNodesManager:
    def __init__(self, project):
        self.root = Path(project) / "data" / "custom_nodes"
        self.config = self.root.parent / "custom_nodes_manager.json"
        self.lock = threading.RLock()
        self.loaded = {}
        self.errors = {}
        self.startup_enabled = set()
        self.startup_present = set()
        self.startup_safe = False
        self.forced_safe = os.environ.get("SPAGHUI_SAFE_MODE") == "1"
        self.config_error = ""
        self.schema_path = self.root.parent / "custom_nodes_schemas.json"
        self.known_schemas = {}

    def _read(self):
        try:
            data = json.loads(self.config.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"safeMode": False, "enabled": [], "pendingUninstall": []}
        if (not isinstance(data, dict) or type(data.get("safeMode")) is not bool
                or any(not isinstance(data.get(key, [] if key == "pendingUninstall" else None), list)
                       or any(not isinstance(n, str) or not PACK_NAME.fullmatch(n)
                              for n in data.get(key, []))
                       for key in ("enabled", "pendingUninstall"))):
            raise ValueError("Invalid custom node configuration.")
        # Legacy UI Safe Mode must not silently survive removal of its toggle.
        # Emergency mode is now process-local (CLI or environment), never saved.
        return {"safeMode": False, "enabled": data["enabled"],
                "pendingUninstall": data.get("pendingUninstall", [])}

    def _write(self, config):
        self.config.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.config.parent,
                                         prefix=".manager-", suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            try:
                json.dump(config, handle, indent=2)
                handle.write("\n")
            except BaseException:
                handle.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            temp.replace(self.config)
        finally:
            temp.unlink(missing_ok=True)

    def _read_schemas(self):
        """Only trust locally recorded, validated field declarations, never workflow data."""
        self.known_schemas = {}
        try:
            if self.schema_path.is_symlink() or is_junction(self.schema_path):
                raise ValueError("Unsafe node schema cache path.")
            data = json.loads(self.schema_path.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("version") != 1
                    or not isinstance(data.get("nodes"), dict)):
                raise ValueError("Invalid node schema cache.")
            for kind, fields in data["nodes"].items():
                if (not IDENTIFIER.fullmatch(kind) or not isinstance(fields, dict)
                        or any(type(flag) is not bool for flag in fields.values())):
                    raise ValueError("Invalid cached field declaration.")
            self.known_schemas = data["nodes"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            startup_message(f"[Custom Nodes] Schema cache unavailable: {exc}", logging.WARNING)

    def _remember_schemas(self, schemas):
        """Called under the startup transaction lock, after complete pack validation."""
        updated = {**self.known_schemas, **schemas}
        if updated == self.known_schemas:
            return
        temporary = None
        try:
            if self.schema_path.is_symlink() or is_junction(self.schema_path):
                raise ValueError("Unsafe node schema cache path.")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.schema_path.parent,
                                             prefix=".schemas-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({"version": 1, "nodes": updated}, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self.schema_path)
        except (OSError, ValueError) as exc:
            # Do not keep trusting an older declaration after a schema changes.
            self.known_schemas = {}
            try:
                self.schema_path.unlink(missing_ok=True)
            except OSError:
                pass
            startup_message(f"[Custom Nodes] Could not persist node schemas: {exc}", logging.WARNING)
        else:
            self.known_schemas = updated
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def _folders(self):
        # Do not execute packages, follow symlinks, or recurse through arbitrary directories.
        check_pack_root(self)
        self.root.mkdir(parents=True, exist_ok=True)
        return {p.name: p for p in sorted(self.root.iterdir())
                if PACK_NAME.fullmatch(p.name) and not p.is_symlink() and not is_junction(p) and p.is_dir()
                and p.resolve().parent == self.root.resolve()
                and (p / "__init__.py").is_file()
                and (p / "__init__.py").resolve().parent == p.resolve()}

    def _apply_uninstalls(self, config, blocked=()):
        """Remove explicitly queued local packs before any community import.

        Keep unsuccessful requests pending and never import those packs.
        The configuration is written only after processing the requests.
        """
        pending = set(config["pendingUninstall"])
        if not pending:
            return
        config["enabled"] = sorted(set(config["enabled"]) - pending)
        remaining = set()
        for name in sorted(pending):
            if name in blocked:
                remaining.add(name)
                continue
            folder = self.root / name
            try:
                check_pack_root(self)
                if (not PACK_NAME.fullmatch(name) or folder.is_symlink() or is_junction(folder)
                        or folder.resolve().parent != self.root.resolve()):
                    raise ValueError("Unsafe pack directory; uninstall refused.")
                if folder.exists():
                    if not folder.is_dir():
                        raise ValueError("Pack path is not a directory.")
                    shutil.rmtree(folder)
                startup_message(f"[Custom Nodes] {name} ... [UNINSTALLED]")
            except (OSError, ValueError) as exc:
                remaining.add(name)
                self.errors[name] = f"Uninstall failed: {exc}"
                startup_message(f"[Custom Nodes] {name} ... [FAILED]: {exc}", logging.ERROR)
        config["pendingUninstall"] = sorted(remaining)
        self._write(config)

    def load(self, catalog, packages):
        """Serialize deferred replacement through the end of startup imports."""
        with self.lock:
            try:
                with transaction_lock(self):
                    self._read_schemas()
                    self._load_locked(catalog, packages)
            except (OSError, ValueError) as exc:
                self.known_schemas = {}
                self.config_error = str(exc)
                self.startup_safe = True
                startup_message(f"[Custom Nodes] [FAILED] Startup lock: {exc}", logging.WARNING)

    def _load_locked(self, catalog, packages):
        """Append valid packs after built-ins. Never partially register a pack."""
        with self.lock:
            try:
                config = self._read()
                blocked = apply(self, config, startup_message)
                self._apply_uninstalls(config, blocked)
                folders = self._folders()
            except (OSError, ValueError) as exc:
                self.config_error = str(exc)
                self.startup_safe = True
                startup_message(f"[Custom Nodes] [FAILED] Configuration: {exc}", logging.WARNING)
                return
            self.startup_enabled = set(config["enabled"])
            self.startup_present = set(folders)
            self.startup_safe = self.forced_safe
            startup_message("[Custom Nodes] Loading community packs...")
            if self.startup_safe:
                startup_message("[Custom Nodes] Safe mode: community imports skipped for this start only.")
            disabled = skipped = 0
            for name in sorted(set(folders) | self.startup_enabled):
                if name in config["pendingUninstall"]:
                    continue  # Failed removal is already logged; never import it.
                if name not in self.startup_enabled:
                    disabled += 1
                    startup_message(f"[Custom Nodes] {name} ... [DISABLED]")
                    continue
                if self.startup_safe:
                    skipped += 1
                    startup_message(f"[Custom Nodes] {name} ... [SKIPPED] (safe mode)")
                    continue
                if name not in folders:
                    self.errors[name] = "Pack directory or __init__.py missing."
                    startup_message(f"[Custom Nodes] {name} ... [FAILED]: {self.errors[name]}", logging.ERROR)
                    continue
                folder = folders[name]
                for attempt in range(2):
                    prefix = f"[Custom Nodes] {name} ... "
                    print(startup_format(prefix), end="", flush=True)
                    started = time.perf_counter()
                    module_name = "_spaghui_custom_" + hashlib.sha256(name.encode()).hexdigest()
                    item = None
                    try:
                        item = begin_trial(self, name)
                        spec = importlib.util.spec_from_file_location(module_name, folder / "__init__.py",
                                                                     submodule_search_locations=[str(folder)])
                        if spec is None or spec.loader is None:
                            raise ValueError("Cannot import package.")
                        module = importlib.util.module_from_spec(spec)
                        sys.modules[module_name] = module
                        spec.loader.exec_module(module)
                        definitions = getattr(module, "NODES", None)
                        if definitions is None:
                            definitions = {name: getattr(module, "NODE", None)}
                        if not isinstance(definitions, dict) or not definitions:
                            raise ValueError("Pack must export NODE or a non-empty NODES mapping.")
                        entries = getattr(module, "WEB_MODULES", {})
                        hooks = getattr(module, "EDITOR_INPUTS", {})
                        routes = getattr(module, "ROUTES", None)
                        if not isinstance(entries, dict) or not isinstance(hooks, dict):
                            raise ValueError("Invalid WEB_MODULES or EDITOR_INPUTS mapping.")
                        if routes is not None and not isinstance(routes, Routes):
                            raise ValueError("ROUTES must use native node_extensions.Routes.")
                        web = (folder / "web").resolve()
                        if not web.is_relative_to(folder.resolve()):
                            raise ValueError("Web directory must stay inside the pack.")
                        schemas = {}
                        for kind, node in definitions.items():
                            if not isinstance(kind, str) or not IDENTIFIER.fullmatch(kind) or not isinstance(node, Node):
                                raise ValueError(f"Invalid node definition: {kind!r}.")
                            if kind in catalog:
                                raise ValueError(f"Duplicate node identifier: {kind}.")
                            entry = entries.get(kind, "index.js")
                            if not isinstance(entry, str) or not (web / entry).resolve().is_relative_to(web):
                                raise ValueError(f"Invalid web entry for {kind}.")
                            # Validate descriptions before the server creates its global catalog.
                            description = node.describe()
                            json.dumps(description)
                            schemas[kind] = {key: field.get("password", False) is not False
                                             for key, field in description["fields"].items()}
                            if node.models is not None and not isinstance(node.models, ModelFiles):
                                raise ValueError(f"Invalid model files definition for {kind}.")
                        self._remember_schemas(schemas)
                        catalog.update(definitions)
                        packages.update(dict.fromkeys(definitions, module))
                        self.loaded[name] = sorted(definitions)
                        startup_result(prefix, f"[OK] ({time.perf_counter() - started:.2f}s, {len(definitions)} node(s))")
                        if item is not None:
                            try:
                                for recovery in finish_trial(item):
                                    startup_message(f"[Custom Nodes] {name} ... [BACKUP] {recovery}")
                            except (OSError, ValueError) as exc:
                                startup_message(f"[Custom Nodes] {name} ... [WARNING] Backup cleanup pending: {exc}", logging.WARNING)
                        break
                    except (Exception, SystemExit) as exc:
                        for key in list(sys.modules):
                            if key == module_name or key.startswith(module_name + "."):
                                sys.modules.pop(key, None)
                        self.errors[name] = f"{type(exc).__name__}: {exc}"
                        # Keep multiline exceptions compact in the terminal. The
                        # Manager keeps the original error; Studio keeps the trace.
                        error_line = " ".join(self.errors[name].splitlines())
                        startup_result(prefix, f"[FAILED] ({time.perf_counter() - started:.2f}s): {error_line}",
                                       logging.ERROR, exc_info=True)
                        if item is not None:
                            try:
                                rollback(self, name, item)
                            except (OSError, ValueError) as rollback_error:
                                self.errors[name] += f"; rollback failed: {rollback_error}"
                                startup_message(f"[Custom Nodes] {name} ... [FAILED] Rollback: {rollback_error}", logging.ERROR)
                                break
                            startup_message(f"[Custom Nodes] {name} ... [ROLLED BACK] Loading previous version.", logging.WARNING)
                            self.errors.pop(name, None)
                            importlib.invalidate_caches()
                            continue
                        break
            startup_message(f"[Custom Nodes] {len(self.loaded) + len(self.errors) + disabled + skipped} pack(s): "
                            f"{len(self.loaded)} loaded, {len(self.errors)} failed, {disabled} disabled, {skipped} skipped.")

    def status(self):
        with self.lock:
            error = ""
            try:
                config = self._read()
                folders = self._folders()
            except (OSError, ValueError) as exc:
                config, folders = {"safeMode": True, "enabled": [], "pendingUninstall": []}, {}
                error = str(exc)
            enabled = set(config["enabled"])
            uninstall = set(config["pendingUninstall"])
            desired_safe = config["safeMode"] or self.forced_safe
            packs = []
            for name in sorted(set(folders) | set(self.loaded) | enabled | uninstall):
                is_enabled = name in enabled
                is_loaded = name in self.loaded
                pending = (is_enabled != (name in self.startup_enabled)
                           or desired_safe != self.startup_safe
                           or (is_enabled and name in folders and name not in self.startup_present)
                           or (name not in folders and is_loaded))
                if name in uninstall:
                    state = "uninstall-pending"
                elif name not in folders:
                    state = "missing"
                elif pending:
                    state = "pending"
                elif name in self.errors:
                    state = "error"
                elif is_loaded:
                    state = "loaded"
                elif desired_safe and is_enabled:
                    state = "safe-mode"
                else:
                    state = "disabled"
                version_pending = pending_version(self, name) if name in folders else None
                packs.append({"installation": metadata(folders[name]) if name in folders else None,
                              "versionPending": version_pending, "name": name, "enabled": is_enabled, "loaded": is_loaded,
                              "state": state, "nodes": self.loaded.get(name, []),
                              "error": self.errors.get(name, ""), "present": name in folders,
                              "uninstallPending": name in uninstall})
            return {"packs": packs, "safeMode": config["safeMode"], "forcedSafeMode": self.forced_safe,
                    "startupSafeMode": self.startup_safe, "error": error or self.config_error,
                    "restartRequired": (desired_safe != self.startup_safe
                                        or enabled != self.startup_enabled
                                        or bool(uninstall)
                                        or any(p["state"] == "pending" or p["versionPending"] for p in packs)),
                    "directory": "data/custom_nodes"}

    def configure(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Invalid manager request.")
        with self.lock, transaction_lock(self):
            config = self._read()
            if (set(payload) == {"name", "enabled"} and isinstance(payload["name"], str)
                  and type(payload["enabled"]) is bool):
                name = payload["name"]
                enabled = set(config["enabled"])
                if payload["enabled"]:
                    if name in config["pendingUninstall"]:
                        raise ValueError("Pack is pending uninstall.")
                    if name not in self._folders():
                        raise ValueError("Custom node pack not found.")
                    enabled.add(name)
                else:
                    enabled.discard(name)
                config["enabled"] = sorted(enabled)
            elif (set(payload) == {"name", "uninstall"} and payload["uninstall"] is True
                  and isinstance(payload["name"], str)):
                name = payload["name"]
                if (not PACK_NAME.fullmatch(name) or name not in
                        (set(self._folders()) | set(self.loaded) | set(config["enabled"]) |
                         set(config["pendingUninstall"]))):
                    raise ValueError("Custom node pack not found.")
                check_pack_root(self)
                folder = self.root / name
                if (folder.is_symlink() or is_junction(folder)
                        or folder.resolve().parent != self.root.resolve()):
                    raise ValueError("Unsafe pack directory; uninstall refused.")
                config["enabled"] = sorted(set(config["enabled"]) - {name})
                config["pendingUninstall"] = sorted(set(config["pendingUninstall"]) | {name})
            else:
                raise ValueError("Invalid manager request.")
            self._write(config)
            if payload.get("uninstall") is True:
                log.info("[Custom Nodes] %s · Uninstall scheduled for next start", name)
            return self.status()
