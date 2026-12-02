"""Run lifecycle: validate a spec, preflight, execute the chosen modules in
a worker thread while a sampler thread records telemetry and evaluates
guardrails, then finish with a status. One run at a time.

Everything runs inside this container, so there is no remote service to
stop or restore: a run owns the GPUs it was given for its duration, and if
the app restarts mid-run the children are gone with it (the run is marked
interrupted on the next start).
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import threading
import time
import traceback
from pathlib import Path

from . import engines as engines_mod
from . import hw, procs
from .config import Config
from .db import DB
from .guardrails import Guardrails
from .llserver import probe_external
from .models import ModelStore
from .modules import MODULE_ORDER, MODULES
from .promtel import RemoteSampler
from .telemetry import Sampler

KIT_VERSION = "0.1.0"
_BUILD = os.environ.get("BENCHKIT_BUILD", "").strip()  # the published image's build: sha-<commit> or a tag
if _BUILD:
    KIT_VERSION += "+" + (_BUILD[:11] if _BUILD.startswith("sha-") else _BUILD[:40])


class RunContext:
    """What a module sees. All methods are safe to call from the worker thread."""

    def __init__(self, runner: "Runner", run_id: str, spec: dict, engine: dict, model_path: Path,
                 model_meta: dict | None, snapshot: dict):
        self.runner = runner
        self.cfg = runner.cfg
        self.db = runner.db
        self.run_id = run_id
        self.spec = spec
        self.engine = engine
        self.model_path = model_path
        self.model_meta = model_meta
        self.gpus: list[int] = spec["gpus"]
        self.snapshot = snapshot
        self.abort = threading.Event()
        self.abort_reason = ""
        self.power_restore: dict[int, float] = {}
        self.api_key = ""  # a remote server's key, typed on New Run: memory only, never stored
        self.server_live: dict = {}
        self._log_buf: list[tuple[str, str]] = []
        self._log_lock = threading.Lock()

    def log(self, stream: str, line: str) -> None:
        with self._log_lock:
            self._log_buf.append((stream, line))
        self.runner.emit({"type": "log", "run_id": self.run_id, "stream": stream, "line": line})

    def flush_logs(self) -> None:
        with self._log_lock:
            buf, self._log_buf = self._log_buf, []
        by: dict[str, list[str]] = {}
        for s, l in buf:
            by.setdefault(s, []).append(l)
        for s, lines in by.items():
            self.db.add_log(self.run_id, s, lines)

    def event(self, level: str, kind: str, message: str, payload: dict | None = None) -> None:
        ev = self.db.add_event(self.run_id, level, kind, message, payload)
        self.runner.emit({"type": "event", **ev})

    def result(self, module, rep, variant, metric, value, unit="", extra=None) -> None:
        self.db.add_result(self.run_id, module, rep, variant, metric, value, unit, extra)
        self.runner.emit({"type": "result", "run_id": self.run_id, "module": module, "rep": rep,
                          "variant": variant, "metric": metric, "value": value, "unit": unit})

    def agent_task(self, task, rep, wall_s, exit_code, success, tail) -> None:
        self.db.add_agent_task(self.run_id, task, rep, wall_s, exit_code, success, tail)
        self.runner.emit({"type": "agent_task", "run_id": self.run_id, "task": task, "rep": rep,
                          "wall_s": wall_s, "exit_code": exit_code, "success": success})

    def progress(self, module: str, step: int, steps: int, label: str, log: bool = True) -> None:
        self.runner.progress[self.run_id] = {"module": module, "step": step, "steps": steps,
                                             "label": label, "t": time.time()}
        self.runner.emit({"type": "progress", "run_id": self.run_id, **self.runner.progress[self.run_id]})
        if log:
            self.log("runner", f"[{module}] {step}/{steps} {label}")

    def server_timing(self, ev) -> None:
        if ev.kind == "prompt":
            self.server_live["pp_tps"] = ev.tokens_per_s
        elif ev.kind == "eval":
            self.server_live["tg_tps"] = ev.tokens_per_s
        elif ev.kind == "draft":
            self.server_live["draft_accept"] = ev.acceptance

    def cool_down(self) -> None:
        """Wait until the run's GPUs are at or below the cool-down temperature.

        Skipped with no GPUs ticked, and for a remote server: it keeps its model loaded, so GPUs it runs on here
        never cool down and the wait would only burn the timeout."""
        if not self.gpus or self.engine.get("external"):
            return
        t0 = time.time()
        sampler = Sampler()
        while not self.abort.is_set():
            temp = sampler.max_gpu_temp(self.gpus)
            if temp is None or temp <= self.cfg.cooldown_c:
                if time.time() - t0 > 5:
                    self.log("runner", f"cooled to {temp} °C in {time.time() - t0:.0f}s")
                return
            if time.time() - t0 > self.cfg.cooldown_timeout_s:
                self.event("warn", "cooldown_timeout",
                           f"GPUs still at {temp} °C after {self.cfg.cooldown_timeout_s:.0f}s; continuing")
                return
            time.sleep(5)


class Runner:
    def __init__(self, cfg: Config, db: DB, store: ModelStore):
        self.cfg = cfg
        self.db = db
        self.store = store
        self.engines = engines_mod.discover(cfg.engines_dir)
        self.active: RunContext | None = None
        self.progress: dict[str, dict] = {}
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()
        self.snapshot_cache: dict | None = None
        self._keys: dict[str, str] = {}  # run id -> remote server API key, until the run starts (memory only)

    # ---------------- pub/sub for SSE ----------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self._subs.append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs = [(l, s) for l, s in self._subs if s is not q]

    def emit(self, ev: dict) -> None:
        for loop, q in list(self._subs):
            def put(q=q, ev=ev):
                if not q.full():
                    q.put_nowait(ev)
            try:
                loop.call_soon_threadsafe(put)
            except RuntimeError:
                pass

    # ---------------- system ----------------
    def snapshot(self, refresh: bool = False) -> dict:
        if refresh or self.snapshot_cache is None:
            self.snapshot_cache = hw.snapshot(engines=[
                {k: e.get(k) for k in ("name", "label", "repo", "commit", "cuda_archs", "multi_gpu_split")}
                for e in self.engines])
        return self.snapshot_cache

    def engine(self, name: str) -> dict | None:
        return next((e for e in self.engines if e["name"] == name and e["available"]), None)

    # ---------------- validation / estimate / preflight ----------------
    def validate(self, spec: dict) -> dict:
        """Normalize a run spec from the UI/API. Raises ValueError on bad input."""
        if not isinstance(spec, dict):
            raise ValueError("spec must be an object")
        model_id = str(spec.get("model") or "")
        engine = self.engine(str(spec.get("engine") or ""))
        if not engine:
            raise ValueError("pick an available engine")
        server_url = server_model = launch_cmd = ""
        if engine.get("external"):
            server_url = str(spec.get("server_url") or "").strip().rstrip("/")
            if not server_url.startswith(("http://", "https://")):
                raise ValueError("the remote engine needs a server URL such as http://10.0.0.5:8080/v1")
            ok, server_model, msg = probe_external(server_url, key=str(spec.get("server_key") or ""))
            if not ok:
                raise ValueError(f"server not reachable: {msg}")
            server_model = str(spec.get("server_model") or "").strip()[:200] or server_model
        telemetry_urls, remote_gpus = [], []
        if engine.get("external") and spec.get("telemetry_urls"):
            raw = spec["telemetry_urls"]
            raw = raw.replace(",", " ").split() if isinstance(raw, str) else list(raw)
            telemetry_urls = [str(u).strip() for u in raw if str(u).strip()][:4]
            if any(not u.startswith(("http://", "https://")) for u in telemetry_urls):
                raise ValueError("telemetry URLs must look like http://10.0.0.5:9100/metrics")
            remote_gpus = [g["index"] for g in RemoteSampler(telemetry_urls).snapshot()["gpus"]]
        if engine.get("command"):
            launch_cmd = str(spec.get("launch_cmd") or "").strip()
            if not launch_cmd or "{port}" not in launch_cmd:
                raise ValueError("the custom command engine needs a launch command with {port} in it, "
                                 "e.g. vllm serve {model} --port {port}")
            if len(launch_cmd) > 4000:
                raise ValueError("launch command is too long (4000 characters at most)")
            server_model = str(spec.get("server_model") or "").strip()[:200]
        n_gpus = len(self.snapshot().get("gpus") or [])
        gpus = sorted({int(g) for g in spec.get("gpus") or []})
        if not gpus and not engines_mod.requests_only(engine):
            raise ValueError("pick at least one GPU")
        if n_gpus and any(g < 0 or g >= n_gpus for g in gpus):
            raise ValueError(f"GPU index out of range (0..{n_gpus - 1})")
        mods = spec.get("modules") or {}
        if not isinstance(mods, dict) or not mods:
            raise ValueError("pick at least one module")
        norm = {}
        for name in MODULE_ORDER:
            if name in mods:
                norm[name] = MODULES[name].normalize(mods[name])
        unknown = set(mods) - set(MODULES)
        if unknown:
            raise ValueError(f"unknown modules: {sorted(unknown)}")
        # What identifies the model: its files' fingerprint (hashed at the start of the run, cached), so any
        # model in any format compares with the same files elsewhere. A remote server's files can be picked from
        # the models dir when they are on this machine; without them the model is only "declared" by its name.
        model_source = ""
        if engine.get("external") or (engine.get("command") and not model_id):
            src = str(spec.get("model_files") or "").strip()
            if src:
                p = self.store.model_path(src)[0] if not src.startswith("local:") else self.store.local_path(src)
                rel = str(p.resolve().relative_to(self.store.dir.resolve())) if p is not None else ""
                if not rel or not self.store.model_files(rel):
                    raise ValueError("model files: pick a file or folder under the models dir")
                model_source = rel
            label = server_model or ("named by the command" if engine.get("command") else "unknown model")
            model_id = f"{'external' if engine.get('external') else 'command'}: {label}"
        else:
            path, _ = self.store.model_path(model_id)
            if path is None:
                raise ValueError("model is not present on this machine (download it first"
                                 + (", or pick none)" if engine.get("command") else ")"))
            if path.is_dir() and not engine.get("command"):
                raise ValueError("the bundled llama.cpp loads a .gguf file; a model folder needs the Custom command engine")
            model_source = str(path.resolve().relative_to(self.store.dir.resolve()))
        comparable = bool(model_source)  # settled at the start: standard, fingerprint or declared
        engine_label = " ".join(str(spec.get("engine_label") or "").split())[:120]
        split = str(spec.get("split") or "")
        if split and split not in engines_mod.SPLIT_MODES:
            raise ValueError(f"split must be one of {engines_mod.SPLIT_MODES} (or empty for the engine default)")
        ngl = spec.get("ngl")
        if ngl in (None, ""):
            ngl = None  # not set: launches keep the default -ngl 99 (all layers)
        else:
            msg = "GPU layers (-ngl) must be a whole number from 0 to 999, or empty for all layers"
            try:
                n = int(ngl)
            except (TypeError, ValueError):
                raise ValueError(msg)
            # no truncation of 44.5 / "44.5" and no bool sneaking in as 0/1
            if isinstance(ngl, bool) or (isinstance(ngl, (int, float)) and n != ngl):
                raise ValueError(msg)
            if not 0 <= n <= 999:
                raise ValueError("GPU layers (-ngl) must be between 0 and 999")
            ngl = n
        # both guardrails abort by default; an explicit [] turns them off
        abort_on = [a for a in spec.get("abort_on", ["low_clock", "thermal"]) or [] if a in ("low_clock", "thermal")]
        power_cap = spec.get("power_cap")
        if power_cap not in (None, "") and not gpus:
            raise ValueError("a power cap needs GPUs ticked")
        if power_cap not in (None, "") and "AMD" in hw.by_vendor(self.snapshot().get("gpus") or [], gpus):
            raise ValueError("the power cap can only be changed on NVIDIA GPUs for now")
        if power_cap not in (None, ""):
            try:
                power_cap = int(power_cap)
            except (TypeError, ValueError):
                raise ValueError("power_cap must be a number of watts")
            if not hw.can_set_power():
                raise ValueError("this container can't change the power cap; start it with --cap-add SYS_ADMIN")
            by_index = {g.get("index"): g for g in self.snapshot().get("gpus") or []}
            for gi in gpus:
                g = by_index.get(gi) or {}
                lo, hi = g.get("power_min_limit"), g.get("power_max_limit")
                if lo is not None and hi is not None and not lo <= power_cap <= hi:
                    raise ValueError(f"GPU {gi} accepts a power cap of {lo:g}-{hi:g} W")
        else:
            power_cap = None
        return {"model": model_id, "engine": engine["name"], "gpus": gpus, "modules": norm,
                "split": split or engine.get("multi_gpu_split", "layer"), "abort_on": abort_on,
                "label": str(spec.get("label") or "")[:120], "comparable": comparable, "power_cap": power_cap,
                "ngl": ngl, "model_source": model_source, "model_check": "pending" if model_source else "declared",
                **({"engine_label": engine_label} if engine_label else {}),
                **({"server_url": server_url, "server_model": server_model} if engine.get("external") else {}),
                **({"telemetry_urls": telemetry_urls, "remote_gpus": remote_gpus} if telemetry_urls else {}),
                **({"launch_cmd": launch_cmd, "server_model": server_model} if engine.get("command") else {})}

    def estimate(self, spec: dict) -> int:
        path = self._model_file(spec)
        gb = path.stat().st_size / 1e9 if path else 10
        return sum(MODULES[n].estimate_s(p, gb) for n, p in spec["modules"].items())

    def _model_file(self, spec: dict) -> Path | None:
        """The model file the run loads, or None (remote server, or a custom command that names its own model)."""
        if spec.get("server_url") or str(spec.get("model", "")).startswith("command: "):
            return None
        return self.store.model_path(spec["model"])[0]

    def preflight(self, spec: dict) -> dict:
        """Checks before starting. 'block' items stop the run; 'warn' items are shown."""
        block, warn = [], []
        snap = self.snapshot(refresh=True)
        engine = self.engine(spec["engine"])
        external = bool(engine and engine.get("external"))
        command = bool(engine and engine.get("command"))
        model_meta = None if external or self._model_file(spec) is None else self.store.get(spec["model"])
        status = self.store.status(model_meta) if model_meta else None
        if self.active:
            block.append(f"run {self.active.run_id} is still running")
        if external:
            ok, _, msg = probe_external(spec["server_url"], key=self._keys.get(spec.get("_run_id", ""), ""))
            if not ok:
                block.append(f"server not reachable: {msg}")
            if spec.get("telemetry_urls"):
                rs = RemoteSampler(spec["telemetry_urls"]).snapshot()
                for u, e in rs["errors"].items():
                    warn.append(f"telemetry exporter {u} did not answer: {e}")
                if not rs["gpus"]:
                    warn.append("the exporters list no GPUs: CPU and RAM telemetry only")
            elif spec["gpus"]:
                warn.append("remote server: GPU telemetry and guardrails watch the GPUs ticked here, so tick only "
                            "the ones that server runs on, on this machine")
            else:
                warn.append("remote server with no local GPUs ticked and no exporter URLs: no GPU telemetry or "
                            "guardrails")
        if not spec.get("model_source"):
            warn.append("no model files picked: the model is only named by the server, so other runs can't be matched "
                        "to the same files (pick them under Model files if they are on this machine)")
        elif not self.store.cached_fingerprint(spec["model_source"]):
            warn.append("the model files get hashed at the start of the run (once; a 20 GB model takes a few minutes)")
        if command:
            if not spec["gpus"]:
                warn.append("no GPUs ticked: the command runs with no GPU telemetry or guardrails")
        for name, p in spec["modules"].items():
            for prob in MODULES[name].check(p, model_meta, engine, snap):
                block.append(f"{name}: {prob}")
        ok, out = hw.run_cmd(["nvidia-smi", "--query-compute-apps=pid,process_name,gpu_uuid",
                              "--format=csv,noheader"])
        if ok and out.strip() and not external:  # an external server is expected to hold its GPUs
            uuids = {g["uuid"] for g in snap.get("gpus", []) if g.get("index") in spec["gpus"]}
            busy = [l for l in out.strip().splitlines() if any(u in l for u in uuids)]
            if busy:
                block.append("selected GPUs are in use by other processes: " + "; ".join(busy)[:300])
        if not snap.get("gpus") and spec["gpus"]:
            block.append("no GPUs visible (NVIDIA: start the container with --gpus all; AMD: "
                         "--device /dev/kfd --device /dev/dri)")
        if not external and not command and "AMD" in hw.by_vendor(snap.get("gpus") or [], spec["gpus"]):
            block.append("the bundled llama.cpp builds are CUDA only: pick NVIDIA GPUs, or run a ROCm or Vulkan "
                         "build of your engine with the Custom command engine")
        free = shutil.disk_usage(self.cfg.data_dir).free
        if free < 5e9:
            warn.append(f"only {free / 1e9:.1f} GB free in the data dir")
        vram = sum((g.get("memory_total") or 0) for g in snap.get("gpus", []) if g.get("index") in spec["gpus"]) / 1024
        if model_meta and vram and model_meta["vram_gb"] > vram and set(spec["modules"]) - {"offload"}:
            if spec.get("ngl") is None:
                warn.append(f"model needs about {model_meta['vram_gb']} GB VRAM; selected GPUs have {vram:.0f} GB — "
                            "set GPU layers (-ngl) to keep part of the model in RAM, or pick more GPUs")
        if not external:  # an external server is expected to hold its GPUs
            for gi, used in self._used_vram().items():
                if gi in spec["gpus"] and used > self.cfg.vram_busy_mib:
                    block.append(f"GPU {gi} already has {used:.0f} MiB VRAM in use; nvidia-smi inside a container "
                                 "may not list the process — check nvidia-smi on the host and free the GPU first")
        for g in snap.get("gpus", []):
            if g.get("index") in spec["gpus"] and g.get("pcie_link_width_max") and \
                    g.get("pcie_link_width_current") and g["pcie_link_width_current"] < g["pcie_link_width_max"]:
                warn.append(f"GPU {g['index']} PCIe link is x{g['pcie_link_width_current']} "
                            f"(card supports x{g['pcie_link_width_max']})")
        return {"block": block, "warn": warn}

    # ---------------- run ----------------
    def _used_vram(self) -> dict[int, float]:
        """VRAM used (MiB) per kit GPU index: nvidia-smi, then AMD cards numbered on after the NVIDIA ones."""
        from . import amdgpu
        ok, out = hw.run_cmd(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"])
        used: dict[int, float] = {}
        for k, g in (amdgpu.sample_gpus() if amdgpu.cards() else {}).items():
            if "vram_mb" in g:
                used[int(k)] = float(g["vram_mb"])  # renumbered below once the NVIDIA count is known
        if not ok:
            return used
        amd, used = used, {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            v = hw._num(parts[1]) if len(parts) == 2 else None
            if len(parts) == 2 and isinstance(v, (int, float)):
                try:
                    used[int(parts[0])] = float(v)
                except ValueError:
                    continue
        n = len(used)
        used.update({n + k: v for k, v in amd.items()})
        return used

    def create(self, spec_in: dict) -> dict:
        spec = self.validate(spec_in)
        run_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        key = str(spec_in.get("server_key") or "").strip()
        if key:
            self._keys[run_id] = key
        est = self.estimate(spec)
        self.db.create_run(run_id, spec, est)
        return {"id": run_id, "spec": spec, "estimate_s": est, "preflight": self.preflight({**spec, "_run_id": run_id})}

    def start(self, run_id: str) -> None:
        with self._lock:
            run = self.db.get_run(run_id)
            if not run or run["status"] != "created":
                raise ValueError("run not found or already started")
            if self.active:
                raise ValueError("another run is active")
            spec = run["spec"]
            pf = self.preflight({**spec, "_run_id": run_id})
            if pf["block"]:
                raise ValueError("preflight blocked: " + "; ".join(pf["block"]))
            restore = self._apply_power_cap(spec)
            snap = self.snapshot(refresh=bool(restore))  # so the run records the cap it ran at
            if spec.get("telemetry_urls"):  # the machine that does the work, from its exporters
                snap = {**snap, "remote": RemoteSampler(spec["telemetry_urls"]).snapshot()}
            path = self._model_file(spec)
            ctx = RunContext(self, run_id, spec, self.engine(spec["engine"]), path,
                             self.store.get(spec["model"]) if path else None, snap)
            ctx.power_restore = restore
            ctx.api_key = self._keys.pop(run_id, "")
            self.active = ctx
            self.db.update_run(run_id, status="running", started_at=time.time(),
                               snapshot_json=json.dumps(snap))
        ctx.sampler_thread = threading.Thread(target=self._sample_loop, args=(ctx,), daemon=True, name="sampler")
        ctx.sampler_thread.start()
        threading.Thread(target=self._work, args=(ctx,), daemon=True, name="worker").start()
        self.emit({"type": "status", "run_id": run_id, "status": "running"})

    def _apply_power_cap(self, spec: dict) -> dict[int, float]:
        """Set the run's power cap. Returns the previous cap per GPU, to restore afterwards."""
        cap = spec.get("power_cap")
        if not cap:
            return {}
        before = {g["index"]: g["power_limit"] for g in self.snapshot(refresh=True).get("gpus") or []
                  if g.get("index") in spec["gpus"] and g.get("power_limit")}
        done: dict[int, float] = {}
        for gi, old in before.items():
            ok, out = hw.set_power_limit(gi, cap)
            if not ok:
                self._restore_power_cap(done)
                raise ValueError(f"could not set the power cap on GPU {gi}: {out.strip()[:200]}")
            done[gi] = old
        return done

    def _restore_power_cap(self, restore: dict[int, float], ctx: RunContext | None = None) -> None:
        for gi, old in restore.items():
            ok, out = hw.set_power_limit(gi, old)
            if ctx:
                ctx.log("runner", f"power cap GPU {gi} restored to {old:g} W" if ok
                        else f"could not restore power cap on GPU {gi} to {old:g} W: {out.strip()[:200]}")
                if not ok:
                    ctx.event("error", "power_cap", f"GPU {gi} power cap not restored to {old:g} W")
        if restore:
            self.snapshot(refresh=True)

    def abort(self, run_id: str, reason: str = "aborted by user") -> None:
        ctx = self.active
        if not ctx or ctx.run_id != run_id:
            raise ValueError("run is not active")
        ctx.abort_reason = reason
        ctx.abort.set()
        ctx.event("warn", "abort", reason)

    def _work(self, ctx: RunContext) -> None:
        status, error = "done", None
        try:
            ctx.log("runner", f"run {ctx.run_id}: engine {ctx.engine['name']}, "
                              f"model {ctx.model_path.name if ctx.model_path else ctx.spec['model']}, "
                              f"GPUs {ctx.gpus}, modules {list(ctx.spec['modules'])}"
                              + (f", power cap {ctx.spec['power_cap']} W" if ctx.spec.get("power_cap") else ""))
            self._fingerprint(ctx)
            for name, params in ctx.spec["modules"].items():
                if ctx.abort.is_set():
                    break
                ctx.event("info", "module_start", f"{name} started")
                MODULES[name].run(ctx, params)
                ctx.event("info", "module_done", f"{name} finished")
            if ctx.abort.is_set():
                status, error = "aborted", ctx.abort_reason
        except Exception as e:  # noqa: BLE001
            status, error = ("aborted", ctx.abort_reason) if ctx.abort.is_set() else ("failed", str(e))
            ctx.log("runner", traceback.format_exc())
        finally:
            ctx.abort.set()  # stops the sampler
            try:  # no benchmark process may survive the run; the sweep itself must never fail it
                killed = procs.kill_all()
                if killed:
                    ctx.event("error", "stray_process", "killed leftover benchmark processes: " + "; ".join(killed))
                if not ctx.engine.get("external"):  # that server is expected to hold its GPUs
                    for gi, used in self._used_vram().items():
                        if gi in ctx.gpus and used > self.cfg.vram_busy_mib:
                            ctx.event("warn", "vram_left", f"GPU {gi} still has {used:.0f} MiB in use after the run; "
                                                           "a process outside the kit's view may still hold it")
            except Exception:  # noqa: BLE001
                ctx.log("runner", traceback.format_exc())
            self._restore_power_cap(ctx.power_restore, ctx)
            st = getattr(ctx, "sampler_thread", None)
            if st:  # its last samples are saved before the run counts as finished
                st.join(timeout=15)
            ctx.flush_logs()
            self.db.update_run(ctx.run_id, status=status, finished_at=time.time(), error=error)
            self.active = None
            self.progress.pop(ctx.run_id, None)
            self.emit({"type": "status", "run_id": ctx.run_id, "status": status, "error": error})

    def _fingerprint(self, ctx: RunContext) -> None:
        """Hash the run's model files (cached) and record what was run: a standard model, or a fingerprint."""
        src = ctx.spec.get("model_source")
        if not src:
            return
        last, logged = [0.0], [-1]

        def progress(done, total):
            if time.time() - last[0] > 1 or done == total:  # the live page every second, the log every 10 %
                last[0] = time.time()
                tenth = int(10 * done / max(total, 1))
                ctx.progress("fingerprint", int(done / 2**20), max(1, int(total / 2**20)),
                             f"hashing the model files ({10 * tenth} %)", log=tenth != logged[0])
                logged[0] = tenth
        fp = self.store.fingerprint(src, progress, ctx.abort.is_set)
        std = next((m["id"] for m in self.store.manifest
                    if (self.store.standard_fingerprint(m["id"]) or {}).get("sha256") == fp["sha256"]), None)
        ctx.spec.update({"model_check": "standard" if std else "fingerprint", "model_sha256": fp["sha256"],
                         "model_size": fp["size"], "model_files": fp["files"][:200], "comparable": True,
                         **({"model_standard": std} if std else {})})
        self.db.update_run(ctx.run_id, spec_json=json.dumps(ctx.spec))
        ctx.log("runner", f"model files {src}: {len(fp['files'])} file(s), {fp['size'] / 1e9:.1f} GB, "
                          f"fingerprint {fp['sha256'][:16]}" + (f" = standard model {std}" if std else ""))

    def _sample_loop(self, ctx: RunContext) -> None:
        remote = bool(ctx.spec.get("telemetry_urls"))
        sampler = RemoteSampler(ctx.spec["telemetry_urls"]) if remote else Sampler()
        guard = Guardrails(self.cfg.busy_util_pct, self.cfg.low_clock_mhz, self.cfg.thermal_warn_c,
                           self.cfg.guardrail_sustain_s)
        abort_on = ctx.spec.get("abort_on") or []
        batch: list[dict] = []
        last_flush = time.time()
        while not ctx.abort.is_set():
            t0 = time.time()
            s = sampler.sample()
            if not remote:  # a remote box's exporters already list only its own GPUs
                s["gpus"] = {k: v for k, v in s["gpus"].items() if int(k) in ctx.gpus}
            s["server"] = dict(ctx.server_live)
            batch.append(s)
            self.emit({"type": "telemetry", "run_id": ctx.run_id, "sample": s})
            for a in guard.check(s):
                level = "info" if a.kind == "recovered" else "warn"
                ctx.event(level, a.kind, a.message, {"gpu": a.gpu, "value": a.value})
                if a.kind in abort_on:
                    ctx.abort_reason = f"guardrail: {a.message}"
                    ctx.abort.set()
            if time.time() - last_flush >= 5:
                self.db.add_telemetry(ctx.run_id, batch)
                ctx.flush_logs()
                batch, last_flush = [], time.time()
            time.sleep(max(0.2, self.cfg.sample_interval_s - (time.time() - t0)))
        if batch:
            self.db.add_telemetry(ctx.run_id, batch)
