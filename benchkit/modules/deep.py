"""Deep context: one conversation grown to each context depth, then a reply written there.

Like the deep-context reads in Megla123's Scream-P100 notes: the same text read to about 32k, 64k, 128k ...
tokens, each read reusing the one before (the server's prompt cache), then a fixed number of tokens written at
that depth. Two numbers per depth: the read speed of the new part ("pp@N", tokens/s over the tokens added) and
the write speed with N tokens in the context ("tg@N").

The text is the pinned hermes-agent checkout that every image carries (its *.md and *.py files in path order),
so every machine reads the same tokens. The first request (discarded) measures the model's characters per token
on that text; each step then adds enough text to reach its depth, corrected by the token counts the server
reports. The model's replies stay in the conversation, as in a real chat (with a fixed stand-in for them the model
learnt to answer in two words); they are a few hundred tokens against the tens of thousands read. Each run starts with a unique first line, so nothing carries over from an
earlier run.

A server that does not reuse its prompt cache re-reads the whole conversation each step; the run says so, and
pp@N is then the speed of a read from token 0.
"""

from __future__ import annotations

import urllib.error
import uuid
from pathlib import Path

from ..engines import requests_only
from ..llserver import open_server, stream_rates
from .base import Module, load_s

# The reply at each depth is an essay on a fixed topic, not about the text read: answers about the text quote it, and
# drafts (MTP, lookup) then guess the quotes, so writing speed would depend on the text rather than the depth.
TOPICS = ["how a steam locomotive works", "why the sky is blue and sunsets are red", "how bread rises",
          "the history of the printing press", "how a refrigerator moves heat", "how bees find flowers and tell the hive",
          "how a suspension bridge carries its load", "why the seasons change"]
INSTRUCTION = "\n\nSet the text above aside for now. Write an original essay of about 600 words on {topic}."
FIRST_CPT = 3.0          # characters per token before the first measurement (code tokenizes at about 3-4)
CALIBRATE_CHARS = 16000  # the discarded first request's text
REQUEST_TIMEOUT = 7200   # one step can read 200k+ tokens on old cards
_CORPUS: dict = {}


def corpus_files(root: Path) -> list[Path]:
    """The checkout's *.md and *.py files in path order, skipping hidden folders and caches."""
    out = []
    for p in root.rglob("*"):
        if p.suffix in (".md", ".py") and p.is_file():
            rel = p.relative_to(root).parts
            if not any(s.startswith(".") or s == "__pycache__" for s in rel):
                out.append(p)
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def corpus(root: Path, chars: int) -> str:
    """At least `chars` characters of the checkout's text (all of it if it has fewer), always the same."""
    have = _CORPUS.get(str(root), "")
    if len(have) >= chars:
        return have
    parts, n = [], 0
    for p in corpus_files(root):
        t = f"### {p.relative_to(root).as_posix()}\n{p.read_text(encoding='utf-8', errors='replace')}\n\n"
        parts.append(t)
        n += len(t)
        if n >= chars:
            break
    _CORPUS[str(root)] = text = "".join(parts)
    return text


def depth_label(n: int) -> str:
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def auto_ctx(depths: list[int], gen: int) -> int:
    """llama-server context for the deepest step: the depth, its reply and some slack, in 1024s."""
    need = int(max(depths) * 1.05) + gen + 2048
    return -(-need // 1024) * 1024


class DeepModule(Module):
    name = "deep"
    label = "Deep context"
    description = ("One conversation grown to each depth (reusing the prompt cache), then a reply written there: "
                   "read and write tokens/s at 32k, 64k, 128k ... tokens.")
    params = {
        "reps": {"type": "int", "default": 1, "min": 1, "max": 5, "label": "Runs"},
        "depths": {"type": "ints", "default": [32768, 65536, 131072], "label": "Context depths (tokens)"},
        "gen": {"type": "int", "default": 512, "min": 32, "max": 2048, "label": "Tokens written at each depth"},
        "kv": {"type": "choice", "default": "q4_0", "choices": ["f16", "q8_0", "q4_0"], "label": "KV cache type"},
        "ctx": {"type": "int", "default": 0, "min": 0, "max": 1048576,
                "label": "Context size (0 = deepest depth + room for the reply)"},
        "mtp": {"type": "bool", "default": False, "label": "Use MTP if available"},
    }

    def check(self, p, model, engine, snapshot):
        from ..config import Config
        probs = []
        if not corpus_files_exist(Config().hermes_source):
            probs.append("needs the hermes-agent checkout bundled in the image for its text (BENCHKIT_HERMES_SOURCE)")
        if min(p["depths"]) < 1024 or len(p["depths"]) > 8:
            probs.append("depths: 1 to 8 values, each at least 1024 tokens")
        if requests_only(engine):
            return probs  # the server's own context and MTP settings apply
        if p["ctx"] and p["ctx"] < max(p["depths"]) + p["gen"] + 512:
            probs.append(f"context size {p['ctx']} is too small for depth {max(p['depths'])} plus the reply "
                         f"(0 picks {auto_ctx(p['depths'], p['gen'])})")
        if p["mtp"] and model is not None and not model.get("mtp"):
            probs.append("MTP needs a model with MTP heads")
        if p["mtp"] and not engine.get("mtp_args"):
            probs.append(f"engine {engine['name']} has no MTP support")
        return probs

    def estimate_s(self, p, model_gb):
        # guesses for old cards: reading slows with depth, about 300 t/s on average, writing about 15 t/s
        steps = len(p["depths"])
        return int(p["reps"] * (load_s(model_gb) + 30 + max(p["depths"]) / 300 + steps * (5 + p["gen"] / 15)))

    def run(self, ctx, p):
        root = ctx.cfg.hermes_source
        depths = sorted(p["depths"])
        text = corpus(root, int(max(depths) * 5) + CALIBRATE_CHARS)
        external = requests_only(ctx.engine)
        variant = ctx.engine["name"] if external else f"mtp={'on' if p['mtp'] else 'off'}"
        n_ctx = p["ctx"] or auto_ctx(depths, p["gen"])
        steps = p["reps"] * len(depths)
        step = 0
        ctx.cool_down()
        with open_server(ctx, ["-ctk", p["kv"], "-ctv", p["kv"]], n_ctx, mtp=p["mtp"] and not external) as srv:
            def ask(body: dict) -> dict:
                if external:
                    m = srv.stream(body, timeout=REQUEST_TIMEOUT)
                    r = stream_rates(m)
                    return {**r, "depth": prompt_depth(r), "text": m.get("text") or ""}
                return local_rates(srv.chat(body, timeout=REQUEST_TIMEOUT))

            # calibration (discarded): characters per token of this model on this text; also warms the server
            sample = text[:CALIBRATE_CHARS]
            r = ask(body_for([{"role": "user", "content": f"[warm-up {uuid.uuid4().hex}]\n" + sample}], 8))
            cpt = len(sample) / r["depth"] if r.get("depth") else FIRST_CPT
            ctx.log("runner", f"deep: {cpt:.2f} characters per token on the corpus; context {n_ctx}")
            for rep in range(p["reps"]):
                if rep:
                    ctx.cool_down()
                msgs = [{"role": "system", "content": f"Run {uuid.uuid4().hex}. You are a careful code reader."}]
                pos, sent_chars, depth, prev_gen, new_chars = 0, len(msgs[0]["content"]), 0, 0, 0
                warned_cache = False
                for d in depths:
                    if ctx.abort.is_set():
                        return
                    step += 1
                    ctx.progress(self.name, step, steps, f"run {rep + 1}, depth {depth_label(d)}")
                    ask_text = INSTRUCTION.format(topic=TOPICS[depths.index(d) % len(TOPICS)])
                    # the last reply is in the context too; 64 tokens for the chat template's own
                    add = max(1000, int((d - depth - prev_gen - 64) * cpt) - len(ask_text))
                    if pos + add > len(text):
                        ctx.event("error", "deep_text", f"the corpus ran out before depth {d}")
                        break
                    chunk = text[pos:pos + add]
                    pos += add
                    msgs.append({"role": "user", "content": chunk + ask_text})
                    try:
                        r = ask(body_for(msgs, p["gen"]))
                    except (urllib.error.URLError, OSError) as e:
                        body = ""
                        if isinstance(e, urllib.error.HTTPError):
                            try:
                                body = e.read().decode("utf-8", "replace")[:300]
                            except OSError:
                                pass
                        ctx.event("error", "deep_request", f"request at depth {d} failed: {e} {body}".strip())
                        break
                    sent_chars += len(chunk) + len(ask_text)
                    new_chars += len(chunk) + len(ask_text)
                    if r.get("depth"):
                        depth = r["depth"]
                        # refine: from this step's new part when the server reused its cache, else from all of it
                        cpt = (new_chars / r["prompt_tokens"] if r.get("cached") and r.get("prompt_tokens")
                               else sent_chars / depth)
                    else:
                        depth = d
                    prev_gen = r.get("gen_tokens") or 0
                    if len(msgs) > 2 and not r.get("cached") and not warned_cache:
                        warned_cache = True
                        ctx.event("warn", "deep_no_cache", "the server re-read the whole conversation (no prompt "
                                  "cache reuse reported): pp@depth is a read from token 0")
                    label = depth_label(d)
                    extra = {"depth": depth, **({"cached": r["cached"]} if r.get("cached") is not None else {}),
                             **({"method": r["method"]} if r.get("method") else {})}
                    ctx.result(self.name, rep, variant, f"pp@{label}", r.get("pp"), "t/s",
                               {"tokens": r.get("prompt_tokens"), **extra})
                    short = bool(r.get("gen_tokens")) and r["gen_tokens"] < min(32, p["gen"] // 4)
                    if not short:  # a handful of tokens says nothing about writing speed
                        ctx.result(self.name, rep, variant, f"tg@{label}", r.get("tg"), "t/s",
                                   {"tokens": r.get("gen_tokens"), **extra})
                    if r.get("draft_n"):
                        ctx.result(self.name, rep, variant, f"draft_accept@{label}",
                                   round(r["draft_accepted"] / r["draft_n"], 4), "",
                                   {"draft_n": r["draft_n"], "accepted": r["draft_accepted"]})
                    if r.get("gen_tokens") and r["gen_tokens"] < p["gen"] // 2:
                        ctx.event("warn", "deep_short_reply", f"depth {label}: the server stopped after "
                                  f"{r['gen_tokens']} of {p['gen']} tokens (ignore_eos not honoured?)"
                                  + ("; no tg recorded there" if short else ""))
                    reply = r.get("text") or "OK."
                    msgs.append({"role": "assistant", "content": reply})
                    sent_chars += len(reply)
                    new_chars = len(reply)  # read again next step only if the server did not keep it


def corpus_files_exist(root: Path) -> bool:
    try:
        return root.is_dir() and any(True for _ in corpus_files(root)[:1])
    except OSError:
        return False


def body_for(msgs: list[dict], gen: int) -> dict:
    return {"messages": [dict(m) for m in msgs], "max_tokens": gen, "temperature": 0, "seed": 42,
            "ignore_eos": True, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}


def local_rates(j: dict) -> dict:
    """Rates from a non-streamed llama-server reply, with depth = cached + new prompt tokens."""
    t, u = j.get("timings") or {}, j.get("usage") or {}
    out = {"method": "server", "prompt_tokens": t.get("prompt_n"), "pp": t.get("prompt_per_second"),
           "gen_tokens": t.get("predicted_n"), "tg": t.get("predicted_per_second")}
    if t.get("cache_n") is not None:
        out["cached"] = t["cache_n"]
    if t.get("draft_n"):
        out["draft_n"], out["draft_accepted"] = t["draft_n"], t.get("draft_n_accepted", 0)
    out["depth"] = prompt_depth(out, u)
    out["text"] = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return out


def prompt_depth(r: dict, usage: dict | None = None) -> int | None:
    """Tokens in the whole prompt: new + cached from server timings, else the usage count (which is the total)."""
    if r.get("method") == "server" and r.get("prompt_tokens") is not None:
        return int(r["prompt_tokens"]) + int(r.get("cached") or 0)
    pt = (usage or {}).get("prompt_tokens") or r.get("prompt_tokens")
    return int(pt) if pt else None
