"""Zero-copy local Ollama model store resolver & automatic draft model matcher.

Reads local Ollama manifests (`/usr/share/ollama/.ollama/models`, `~/.ollama/models`,
or `$OLLAMA_MODELS`) directly, resolving human-readable tags (`qwen2.5-coder:14b-instruct-q4_0`)
to underlying GGUF SHA256 blobs with zero duplication on disk, plus direct `.gguf` file paths.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class LocalModelRecord:
    tag: str
    family: str
    variant: str
    gguf_path: str
    size_bytes: int
    digest: str
    system_prompt: str = ""
    template: str = ""

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024**3)


def discover_ollama_roots() -> List[str]:
    candidates: List[str] = []
    env_dir = os.environ.get("OLLAMA_MODELS")
    if env_dir:
        candidates.append(os.path.abspath(os.path.expanduser(env_dir)))
    candidates.extend(
        [
            os.path.expanduser("~/.ollama/models"),
            "/usr/share/ollama/.ollama/models",
            "/var/lib/ollama/.ollama/models",
        ]
    )
    roots: List[str] = []
    seen = set()
    for path in candidates:
        if path not in seen and os.path.isdir(path):
            seen.add(path)
            roots.append(path)
    return roots


def _digest_to_blob_path(root: str, digest: str) -> str:
    safe = digest.replace(":", "-")
    return os.path.join(root, "blobs", safe)


def _read_small_blob(root: str, digest: str, max_bytes: int = 65536) -> str:
    bpath = _digest_to_blob_path(root, digest)
    if not os.path.isfile(bpath):
        return ""
    try:
        with open(bpath, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(max_bytes)
    except OSError:
        return ""


def list_local_models(extra_gguf_dirs: Optional[List[str]] = None) -> List[LocalModelRecord]:
    records: Dict[str, LocalModelRecord] = {}

    for root in discover_ollama_roots():
        manifests_dir = os.path.join(root, "manifests")
        if not os.path.isdir(manifests_dir):
            continue

        for dirpath, _, filenames in os.walk(manifests_dir):
            for fname in filenames:
                if fname.startswith("."):
                    continue
                mpath = os.path.join(dirpath, fname)
                rel = os.path.relpath(mpath, manifests_dir)
                parts = rel.split(os.sep)

                # Standard layout: registry.ollama.ai/library/<model>/<tag>
                if len(parts) >= 4 and parts[0] == "registry.ollama.ai" and parts[1] == "library":
                    family = parts[2]
                    variant = "/".join(parts[3:])
                    tag = f"{family}:{variant}"
                elif len(parts) >= 3 and parts[0] == "registry.ollama.ai":
                    family = f"{parts[1]}/{parts[2]}"
                    variant = "/".join(parts[3:]) if len(parts) > 3 else "latest"
                    tag = f"{family}:{variant}"
                else:
                    family = parts[-2] if len(parts) >= 2 else "custom"
                    variant = parts[-1]
                    tag = f"{family}:{variant}"

                try:
                    with open(mpath, "r", encoding="utf-8") as fh:
                        manifest = json.load(fh)
                except Exception:
                    continue

                model_digest = ""
                model_size = 0
                sys_prompt = ""
                tmpl = ""

                for layer in manifest.get("layers", []):
                    mtype = layer.get("mediaType", "")
                    dg = layer.get("digest", "")
                    if mtype == "application/vnd.ollama.image.model":
                        model_digest = dg
                        model_size = int(layer.get("size", 0))
                    elif mtype == "application/vnd.ollama.image.system":
                        sys_prompt = _read_small_blob(root, dg)
                    elif mtype == "application/vnd.ollama.image.template":
                        tmpl = _read_small_blob(root, dg)

                if not model_digest:
                    continue
                blob_path = _digest_to_blob_path(root, model_digest)
                if not os.path.isfile(blob_path):
                    continue
                if model_size <= 0:
                    model_size = os.path.getsize(blob_path)

                if tag not in records:
                    records[tag] = LocalModelRecord(
                        tag=tag,
                        family=family,
                        variant=variant,
                        gguf_path=blob_path,
                        size_bytes=model_size,
                        digest=model_digest,
                        system_prompt=sys_prompt,
                        template=tmpl,
                    )

    search_dirs = list(extra_gguf_dirs or [])
    local_models_dir = os.path.abspath("models")
    if os.path.isdir(local_models_dir):
        search_dirs.append(local_models_dir)

    for gdir in search_dirs:
        if not os.path.isdir(gdir):
            continue
        for dirpath, _, filenames in os.walk(gdir):
            for fname in filenames:
                if fname.lower().endswith(".gguf"):
                    full = os.path.abspath(os.path.join(dirpath, fname))
                    stem = fname[:-5]
                    records.setdefault(
                        stem,
                        LocalModelRecord(
                            tag=stem,
                            family=stem.split("-")[0].lower(),
                            variant="gguf",
                            gguf_path=full,
                            size_bytes=os.path.getsize(full),
                            digest=f"file:{fname}",
                        ),
                    )

    return sorted(records.values(), key=lambda r: r.tag)


def resolve_model(identifier: str) -> LocalModelRecord:
    """Resolve an Ollama tag, short prefix, or direct `.gguf` file path."""
    expanded = os.path.expanduser(identifier)
    if os.path.isfile(expanded):
        full = os.path.abspath(expanded)
        base = os.path.basename(full)
        return LocalModelRecord(
            tag=base[:-5] if base.lower().endswith(".gguf") else base,
            family=base.split("-")[0].lower(),
            variant="file",
            gguf_path=full,
            size_bytes=os.path.getsize(full),
            digest=f"file:{base}",
        )

    models = list_local_models()
    normalized = identifier if ":" in identifier else f"{identifier}:latest"

    for rec in models:
        if rec.tag == identifier or rec.tag == normalized:
            return rec

    # Fallback prefix match (e.g., `qwen2.5-coder:14b` -> `qwen2.5-coder:14b-instruct-q4_0`)
    matches = [r for r in models if r.tag.startswith(identifier)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Prefer larger model as target when ambiguous prefix is given
        matches.sort(key=lambda r: r.size_bytes, reverse=True)
        return matches[0]

    available = ", ".join(r.tag for r in models) or "<none>"
    raise FileNotFoundError(
        f"Model '{identifier}' not found in local Ollama store or models/ directory. "
        f"Available models: {available}"
    )


def find_compatible_draft_model(
    target: LocalModelRecord,
    target_arch: str,
    target_vocab_size: int,
    max_draft_bytes: int = 900 * 1024 * 1024,
) -> Optional[LocalModelRecord]:
    """Automatically locate a small, tokenizer-compatible draft model on disk.

    Follows Dovetail (ACL 2025) & Leviathan et al. (ICML 2023): a draft model must
    share the target vocabulary/tokenizer family and fit comfortably inside a small
    VRAM pocket (<900 MiB, ideally 300-500 MiB) so draft steps execute 100% on GPU.
    """
    from betterollama.gguf_inspector import inspect_gguf

    candidates = list_local_models()
    best: Optional[LocalModelRecord] = None
    best_score = -1

    base_family = target.family.split("/")[-1].lower()
    family_root = base_family.split("-")[0]  # e.g. "qwen2.5" from "qwen2.5-coder"

    for cand in candidates:
        if cand.gguf_path == target.gguf_path:
            continue
        if cand.size_bytes > max_draft_bytes:
            continue
        if cand.size_bytes * 3 >= target.size_bytes:
            continue

        try:
            prof = inspect_gguf(cand.gguf_path)
        except Exception:
            continue

        if prof.architecture != target_arch:
            continue
        # Allow Tensor-Core vocabulary alignment padding (e.g. Qwen2.5 0.5B=151936 vs 14B=152064)
        if (
            target_vocab_size > 0
            and prof.vocab_size > 0
            and abs(prof.vocab_size - target_vocab_size) > 512
        ):
            continue

        score = 10
        cand_fam = cand.family.split("/")[-1].lower()
        if cand_fam == base_family:
            score += 50  # Exact family match (e.g., qwen2.5-coder:0.5b for qwen2.5-coder:14b)
        elif cand_fam.startswith(family_root):
            score += 25
        # Prefer smaller draft models for ultra-fast GPU-resident drafting
        if cand.size_bytes <= 550 * 1024 * 1024:
            score += 15

        if score > best_score:
            best_score = score
            best = cand

    return best
