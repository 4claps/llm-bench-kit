"""Shareable result bundle (one JSON per run) and a Markdown write-up.

Bundle schema 1:
  kit_version, exported_at, run{id, status, label, created/started/finished,
  invalid, invalid_reason, note, tags}, spec, snapshot, results[],
  summary{module: {variant: {metric: {median, min, max, n, unit}}}},
  agent_tasks[], telemetry_summary{}, events[] (warn/error only).
The snapshot is anonymized: GPU UUIDs and PCI bus ids are replaced by slot
labels; no hostnames, IPs or usernames are collected in the first place.
"""

from __future__ import annotations

import re
import statistics
import time
from collections import defaultdict

from .db import DB
from .telemetry import summarize

BUNDLE_SCHEMA = 1


def anonymize_snapshot(snap: dict | None) -> dict | None:
    if not snap:
        return snap
    snap = {**snap, "gpus": [dict(g) for g in snap.get("gpus") or []]}
    for g in snap["gpus"]:
        g.pop("uuid", None)
        g["pci_bus_id"] = f"slot{g.get('index')}"
    mem = dict(snap.get("memory") or {})
    mem["dimms"] = [{k: d.get(k) for k in ("size", "type", "speed", "configured_speed")}
                    for d in mem.get("dimms") or []]
    snap["memory"] = mem
    topo = snap.get("gpu_topology")
    if topo:
        snap["gpu_topology"] = "\n".join(l for l in topo.splitlines() if not l.lstrip().startswith("NIC"))
    return snap


def _hide_host(url: str) -> str:
    """http://10.0.30.172:8080/v1 -> http://<host>:8080/v1: a result file never carries an address."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(str(url))
        port = f":{u.port}" if u.port else ""
    except ValueError:
        return "<url>"
    return f"{u.scheme}://<host>{port}{u.path}" if u.scheme else "<url>"


def anonymize_spec(spec: dict) -> dict:
    spec = dict(spec)
    if spec.get("server_url"):
        spec["server_url"] = _hide_host(spec["server_url"])
    if spec.get("telemetry_urls"):
        spec["telemetry_urls"] = [_hide_host(u) for u in spec["telemetry_urls"]]
    return spec


def _natural(s: str) -> list:
    """Sort key that puts pp@32k before pp@128k and pp512@8192 before pp512@16384."""
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"(\d+)", s)]


def summarize_results(results: list[dict]) -> dict:
    groups: dict = defaultdict(list)
    units = {}
    for r in results:
        if r["value"] is None:
            continue
        key = (r["module"], r["variant"], r["metric"])
        groups[key].append(r["value"])
        units[key] = r["unit"]
    out: dict = {}
    for (mod, var, met), vals in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], _natural(kv[0][2]))):
        out.setdefault(mod, {}).setdefault(var, {})[met] = {
            "median": round(statistics.median(vals), 3), "min": min(vals), "max": max(vals),
            "n": len(vals), "unit": units[(mod, var, met)]}
    return out


def _rate_kind(module: str, metric: str) -> str | None:
    """'prompt' or 'gen' for a tokens/s result, else None."""
    if module in ("speed", "deep"):
        return "prompt" if metric.startswith("pp") else "gen" if metric.startswith("tg") else None
    last = metric.rsplit(".", 1)[-1]
    return "prompt" if last == "pp" else "gen" if last == "tg" else None


def throughput(results: list[dict]) -> dict:
    """Prompt and generation tokens/s per module and variant: average and max.

    The average is total tokens over total time when token counts are known (so a
    10-token reply doesn't count as much as a 500-token one), else the plain mean.
    """
    groups: dict = defaultdict(list)
    for r in results:
        kind = _rate_kind(r["module"], r["metric"]) if r.get("unit") == "t/s" else None
        if kind and r["value"]:
            groups[(r["module"], r["variant"], kind)].append((r["value"], (r.get("extra") or {}).get("tokens")))
    out: dict = {}
    for (mod, var, kind), rows in sorted(groups.items()):
        rates = [v for v, _ in rows]
        if all(t for _, t in rows):
            avg = sum(t for _, t in rows) / sum(t / v for v, t in rows)
        else:
            avg = statistics.fmean(rates)
        out.setdefault(mod, {}).setdefault(var, {})[kind] = {
            "avg": round(avg, 2), "max": round(max(rates), 2), "n": len(rates)}
    return out


def bundle(db: DB, run_id: str, kit_version: str) -> dict:
    run = db.get_run(run_id)
    if not run:
        raise KeyError(run_id)
    if run["status"] == "imported":
        return run["spec"]["bundle"]
    results = db.get_results(run_id)
    return {
        "bundle_schema": BUNDLE_SCHEMA,
        "kit_version": kit_version,
        "exported_at": time.time(),
        "run": {k: run.get(k) for k in ("id", "status", "created_at", "started_at", "finished_at",
                                         "invalid", "invalid_reason", "note", "tags", "error")}
               | {"label": run["spec"].get("label", "")},
        "spec": anonymize_spec(run["spec"]),
        "snapshot": anonymize_snapshot(run["snapshot"]),
        "results": [{k: r[k] for k in ("module", "rep", "variant", "metric", "value", "unit")} for r in results],
        "summary": summarize_results(results),
        "throughput": throughput(results),
        "agent_tasks": [{k: t[k] for k in ("task", "rep", "wall_s", "exit_code", "success")}
                        for t in db.get_agent_tasks(run_id)],
        "telemetry_summary": summarize(db.get_telemetry(run_id, max_points=100000)),
        "events": [e for e in db.get_events(run_id) if e["level"] in ("warn", "error")],
    }


def validate_bundle(b: dict) -> None:
    if not isinstance(b, dict) or b.get("bundle_schema") != BUNDLE_SCHEMA:
        raise ValueError("not a benchkit result bundle (bundle_schema 1)")
    for k in ("run", "spec", "summary"):
        if k not in b:
            raise ValueError(f"bundle is missing {k!r}")


def power_cap_text(snap: dict | None, gpus: list[int] | None = None) -> str:
    """'150 W', or '150/250 W' when the GPUs differ; '' if unknown."""
    caps = sorted({g["power_limit"] for g in (snap or {}).get("gpus") or []
                   if g.get("power_limit") and (gpus is None or g.get("index") in gpus)})
    return "/".join(f"{c:g}" for c in caps) + " W" if caps else ""


def hardware_line(snap: dict | None) -> str:
    if not snap:
        return "unknown hardware"
    if snap.get("remote"):  # a remote server's run: the box that did the work, from its exporters
        return "remote: " + hardware_line({k: v for k, v in snap["remote"].items() if k != "remote"})
    gpus = snap.get("gpus") or []
    names: dict = defaultdict(int)
    for g in gpus:
        names[g.get("name")] += 1
    gtxt = ", ".join(f"{n}x {name}" for name, n in names.items()) or "no GPU"
    mem = snap.get("memory") or {}
    cpu = (snap.get("cpu") or {}).get("model") or "?"
    ram = f"{mem.get('total_gb')} GB {mem.get('type') or ''} {mem.get('configured_speed') or ''}".strip()
    return f"{gtxt}; {cpu}; {ram}"


def markdown_full(b: dict) -> str:
    """The long report: every result, telemetry and warning (export.md?full=1)."""
    run, spec = b["run"], b["spec"]
    lines = [f"# Bench run {run['id']}", "",
             f"- Hardware: {hardware_line(b.get('snapshot'))}",
             f"- Engine: {spec.get('engine')}; model: {spec.get('model')}; GPUs: {spec.get('gpus')}"
             + (f" ({spec.get('split')} split)" if len(spec.get("gpus") or []) > 1 else "")
             + (f"; ngl {spec['ngl']}" if spec.get("ngl") is not None else ""),
             f"- Status: {run.get('status')}" + (" (marked invalid: " + str(run.get('invalid_reason')) + ")"
                                                 if run.get("invalid") else ""),
             f"- Power cap: {power_cap_text(b.get('snapshot'), spec.get('gpus')) or 'unknown'}"
             + (" (set for this run)" if spec.get("power_cap") else ""),
             f"- Model check: {model_check_text(spec)}", ""]
    tp = b.get("throughput") or throughput(b.get("results") or [])
    if tp:
        lines += ["## Tokens per second", "", "| module | variant | prompt avg | prompt max | generation avg | generation max | n |",
                  "|---|---|---|---|---|---|---|"]
        for mod, variants in tp.items():
            for var, k in variants.items():
                pr, ge = k.get("prompt") or {}, k.get("gen") or {}
                lines.append(f"| {mod} | {var} | {pr.get('avg', '')} | {pr.get('max', '')} | {ge.get('avg', '')} | "
                             f"{ge.get('max', '')} | {max(pr.get('n', 0), ge.get('n', 0))} |")
        lines.append("")
    for mod, variants in b["summary"].items():
        lines += [f"## {mod}", "", "| variant | metric | median | min | max | n |", "|---|---|---|---|---|---|"]
        for var, mets in variants.items():
            for met, s in mets.items():
                u = f" {s['unit']}" if s["unit"] else ""
                lines.append(f"| {var} | {met} | {s['median']}{u} | {s['min']:.4g} | {s['max']:.4g} | {s['n']} |")
        lines.append("")
    tel = b.get("telemetry_summary") or {}
    keys = [k for k in tel if k.endswith((".temp_c", ".sm_mhz", ".power_w"))]
    if keys:
        lines += ["## Telemetry", "", "| metric | min | mean | max |", "|---|---|---|---|"]
        lines += [f"| {k} | {tel[k]['min']} | {tel[k]['mean']} | {tel[k]['max']} |" for k in keys]
        lines.append("")
    if b.get("events"):
        lines += ["## Warnings", ""] + [f"- {e['kind']}: {e['message']}" for e in b["events"]] + [""]
    return "\n".join(lines)


# ---------------- the board post (export.md) ----------------

DISCORD_LIMIT = 2000  # characters in one Discord message without Nitro
OEM_JUNK = ("to be filled", "default string", "system product name", "not applicable", "none", "o.e.m", "123456789")


def _real(v) -> str:
    v = str(v or "").strip()
    return "" if not v or any(j in v.lower() for j in OEM_JUNK) else v


def _board(snap: dict) -> str:
    b = snap.get("board") or {}
    prod = " ".join(x for x in (_real(b.get("sys_vendor")), _real(b.get("product_name"))) if x)
    board = " ".join(x for x in (_real(b.get("board_vendor")), _real(b.get("board_name"))) if x)
    if prod and board and _real(b.get("board_name")) not in prod:
        return f"{prod} ({_real(b.get('board_name'))})"
    return prod or board or "board unknown"


def _rig(snap: dict | None, gpus: list[int] | None) -> str:
    snap = snap or {}
    if snap.get("remote"):
        snap, gpus = snap["remote"], None  # the machine that did the work, from its exporters
    names: dict = defaultdict(int)
    for g in snap.get("gpus") or []:
        if gpus is None or g.get("index") in gpus:
            names[g.get("name") or "?"] += 1
    gtxt = " + ".join(f"{n}x {name}" for name, n in names.items()) or "no GPU"
    cpu = snap.get("cpu") or {}
    ctxt = (f"{cpu['sockets']}x " if (cpu.get("sockets") or 1) > 1 else "") + (_cpu_name(cpu.get("model")) or "CPU unknown")
    mem = snap.get("memory") or {}
    gb = _installed_gb(mem)
    ram = " ".join(str(x) for x in (f"{gb:g} GB" if gb else "", mem.get("type"), mem.get("configured_speed")) if x) \
        or "RAM unknown"
    if mem.get("populated_slots"):
        ram += f" ({mem['populated_slots']} sticks)"
    return f"{gtxt} | {_board(snap)} | {ctxt} | {ram}"


def _cpu_name(model: str | None) -> str:
    """'Intel(R) Xeon(R) CPU E5-2620 v3 @ 2.40GHz' -> 'Intel Xeon E5-2620 v3'."""
    m = re.sub(r"\((R|TM|tm)\)", "", str(model or ""))
    m = re.sub(r"\s+@\s*[\d.]+\s*GHz", "", m)
    m = re.sub(r"\b(CPU|Processor|\d+-Core)\b", "", m)
    return " ".join(m.split())


def _installed_gb(mem: dict) -> float | None:
    """The sticks' total (128 GB), not what the kernel reports after reservations (125.7); else the kernel's figure."""
    total = 0.0
    for d in mem.get("dimms") or []:
        m = re.match(r"\s*([\d.]+)\s*(GB|MB|TB)", str(d.get("size") or ""), re.I)
        if m:
            total += float(m.group(1)) * {"gb": 1, "mb": 1 / 1024, "tb": 1024}[m.group(2).lower()]
    kernel = mem.get("total_gb") or 0
    return round(total) if total >= kernel else (round(kernel) if kernel else None)  # sticks missing from dmidecode


def _k(n) -> str:
    n = int(n)
    return f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else str(n)


def _f(v, d: int = 1) -> str:
    return "?" if v is None else f"{v:.{d}f}"


def _headline(b: dict) -> tuple[str, str, str]:
    """(prompt, decode, MTP) lines: the server test's plain requests, else llama-bench at empty context."""
    tp, summ, spec = b.get("throughput") or {}, b.get("summary") or {}, b["spec"]
    srv = tp.get("server") or {}
    if srv:
        off = srv.get("mtp=off") or next((v for k, v in srv.items() if not k.startswith("mtp=")), None)
        on = srv.get("mtp=on")
        src = "server test, real chat requests"
        pp = (off or on or {}).get("prompt", {}).get("avg")
        tg_off, tg_on = (off or {}).get("gen", {}).get("avg"), (on or {}).get("gen", {}).get("avg")
        if off and on:
            acc = [s["median"] for k, s in (summ.get("server", {}).get("mtp=on") or {}).items() if k.endswith("draft_accept")]
            mtp = f"on {_f(tg_on)} t/s decode vs off {_f(tg_off)}" + (
                f" ({round(100 * sum(acc) / len(acc))}% of drafts accepted)" if acc else "")
            return f"{_f(pp)} ({src})", f"{_f(tg_off)} (MTP off; on: {_f(tg_on)})", mtp
        if on:
            return f"{_f(pp)} ({src})", f"{_f(tg_on)} (MTP on)", "on"
        ext = spec.get("engine") in ("external", "command")
        return f"{_f(pp)} ({src})", f"{_f(tg_off)}", "the server's own setting" if ext else "off"
    sp = summ.get("speed") or {}
    if sp:
        var = sorted(sp)[0]
        m = sp[var]
        pp = next((s["median"] for k, s in m.items() if k.startswith("pp") and k.endswith("@0")), None)
        tg = next((s["median"] for k, s in m.items() if k.startswith("tg") and k.endswith("@0")), None)
        return f"{_f(pp)} (llama-bench, empty context, {var})", f"{_f(tg)} (llama-bench, {var})", "not tested"
    return "not tested", "not tested", "not tested"


def _context(spec: dict) -> str:
    mods = spec.get("modules") or {}
    ext = spec.get("engine") in ("external",)
    parts = []
    if "speed" in mods:
        parts.append("llama-bench " + "/".join(_k(d) if d else "0" for d in mods["speed"].get("depths") or [0]))
    if "deep" in mods:
        parts.append("deep to " + _k(max(mods["deep"].get("depths") or [0])))
    if ext:  # a remote server's context and KV cache are its own
        return ", ".join(["set by the server"] + parts)
    if "server" in mods:
        parts.append("server " + _k(mods["server"].get("ctx", 0)))
    if "agent" in mods:
        parts.append("agent " + _k(mods["agent"].get("ctx", 0)))
    kv = {m.get("kv") for m in mods.values() if isinstance(m.get("kv"), str)}
    return ", ".join(parts) + (f" (KV {'/'.join(sorted(kv))})" if kv else "") if parts else "n/a"


def model_name(spec: dict) -> str:
    """The model as people know it: a standard id, the server's model name, or the file / folder name."""
    if spec.get("model_standard"):
        return spec["model_standard"]
    m = str(spec.get("model") or "")
    for pre in ("external: ", "command: "):
        if m.startswith(pre):
            return m[len(pre):]
    return m.removeprefix("custom:").rsplit("/", 1)[-1]


def model_check_text(spec: dict) -> str:
    chk = spec.get("model_check")
    if chk == "standard":
        return "standard model, files checked"
    if chk == "fingerprint":
        gb = f", {spec['model_size'] / 1e9:.1f} GB" if spec.get("model_size") else ""
        return f"files checked, sha256 {str(spec.get('model_sha256'))[:12]}{gb}"
    if chk == "pending":
        return "files not hashed (the run did not get that far)"
    if chk == "declared":
        return "named by the server, files not checked"
    return "standard model" if spec.get("comparable") else "custom model, files not checked"  # runs before checks


def _engine(b: dict) -> str:
    spec, snap = b["spec"], b.get("snapshot") or {}
    name = spec.get("engine")
    label = spec.get("engine_label")
    if name == "external":
        return f"{label} (remote server)" if label else "remote server (OpenAI-compatible API)"
    if name == "command":
        return f"{label} (custom command)" if label else "custom command"
    e = next((e for e in snap.get("engines") or [] if e.get("name") == name), {})
    out = f"{name}" + (f" ({str(e['commit'])[:7]})" if e.get("commit") else "")
    if len(spec.get("gpus") or []) > 1:
        out += f", {spec.get('split')} split"
    if spec.get("ngl") is not None:
        out += f", ngl {spec['ngl']}"
    return out


def _deep(summ: dict) -> str | None:
    deep = summ.get("deep") or {}
    if not deep:
        return None
    var = "mtp=off" if "mtp=off" in deep else sorted(deep)[0]
    m = deep[var]
    labels = [k[3:] for k in m if k.startswith("pp@")]
    cells = [f"{lab}: {_f((m.get('pp@' + lab) or {}).get('median'), 0)} / {_f((m.get('tg@' + lab) or {}).get('median'))}"
             for lab in labels]
    return " | ".join(cells) + (" (MTP on)" if var == "mtp=on" else "")


def _offload(summ: dict) -> str | None:
    off = summ.get("offload") or {}
    if not off:
        return None
    var = sorted(off)[0]
    m = off[var]
    pp = next((s["median"] for k, s in m.items() if k.startswith("pp")), None)
    tg = next((s["median"] for k, s in m.items() if k.startswith("tg")), None)
    return f"pp {_f(pp)} / tg {_f(tg)} ({var})"


def _agent(b: dict) -> str | None:
    tasks = b.get("agent_tasks") or []
    if not tasks:
        return None
    ok = sum(1 for t in tasks if t.get("success"))
    walls = [t["wall_s"] for t in tasks if t.get("wall_s") is not None]
    mean = f", {sum(walls) / len(walls):.0f} s per task" if walls else ""
    return f"{round(100 * ok / len(tasks))}% ({ok}/{len(tasks)} passed){mean}"


def _post_power_cap(b: dict) -> str:
    snap = b.get("snapshot") or {}
    if snap.get("remote"):  # the remote machine's cards, from its exporters
        return power_cap_text(snap["remote"])
    return power_cap_text(snap, b["spec"].get("gpus"))


def markdown(b: dict) -> str:
    """The run as a post for the board: the board's template, filled in, ready to paste into Discord."""
    run, spec, summ = b["run"], b["spec"], b.get("summary") or {}
    prompt, decode, mtp = _headline(b)
    ts = run.get("started_at") or run.get("created_at")
    lines = [f"**Rig:** {_rig(b.get('snapshot'), spec.get('gpus'))}",
             f"**Engine:** {_engine(b)}",
             f"**Model:** {model_name(spec)} ({model_check_text(spec)})",
             f"**Context:** {_context(spec)}",
             f"**Power cap:** {_post_power_cap(b) or 'unknown'}"
             + (" (set for this run)" if spec.get("power_cap") else ""),
             f"**Prompt (pp) t/s:** {prompt}",
             f"**Decode (tg) t/s:** {decode}",
             f"**MTP:** {mtp}"]
    deep = _deep(summ)
    if deep:
        lines.append(f"**Deep context (read / write t/s):** {deep}")
    sp = summ.get("speed") or {}
    if sp and "server" in summ:  # llama-bench as an extra line when the headline came from the server test
        var = sorted(sp)[0]
        cells = []
        for k, s in sp[var].items():
            if k.startswith("pp"):
                tg = next((t["median"] for kk, t in sp[var].items() if kk.startswith("tg") and kk.endswith(k[k.index("@"):])), None)
                depth = k.split("@")[1]
                cells.append(f"{'empty' if depth == '0' else _k(depth)}: {_f(s['median'], 0)} / {_f(tg)}")
        lines.append(f"**llama-bench pp / tg ({var}):** " + " | ".join(cells))
    off = _offload(summ)
    if off:
        lines.append(f"**RAM offload:** {off}")
    agent = _agent(b)
    if agent:
        lines.append(f"**Agent:** {agent}")
    lines.append(f"**Date:** {time.strftime('%Y-%m-%d', time.localtime(ts)) if ts else 'unknown'}")
    notes = []
    if run.get("status") not in ("done", "imported"):
        notes.append(f"run {run.get('status')}")
    if run.get("invalid"):
        notes.append(f"marked invalid: {run.get('invalid_reason')}")
    warns = b.get("events") or []
    if warns:
        notes.append(f"{len(warns)} warning{'s' if len(warns) != 1 else ''} (in the result file)")
    if run.get("note"):
        notes.append(str(run["note"]).strip().replace("\n", " ")[:400])
    lines.append(f"**Notes:** {'; '.join(notes) or 'none'}")
    lines.append(f"📎 result file: `benchkit-{run['id']}.json` (LLM Bench Kit {b.get('kit_version', '')})".replace(" )", ")"))
    out = "\n".join(lines)
    while len(out) > DISCORD_LIMIT and len(lines) > 3:  # keep it one message: drop the extra lines first
        drop = next((i for i, l in enumerate(lines) if l.startswith(("**llama-bench", "**RAM offload", "**Deep"))), None)
        if drop is None:
            out = out[:DISCORD_LIMIT - 1] + "…"
            break
        lines.pop(drop)
        out = "\n".join(lines)
    return out
