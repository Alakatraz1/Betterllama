"""Direct OCI/Ollama Registry & HuggingFace GGUF Downloader + Storage Manager.

Provides standalone model pulling (`betterollama pull`), zero-copy tag cloning
(`betterollama cp`), and reference-counted garbage-collecting model removal
(`betterollama rm`) directly against `https://registry.ollama.ai` and `https://huggingface.co`
without requiring the stock `ollama` binary.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from betterollama.ollama_store import discover_ollama_roots

OLLAMA_REGISTRY_BASE = "https://registry.ollama.ai"
HF_API_BASE = "https://huggingface.co/api/models"
HF_RESOLVE_BASE = "https://huggingface.co"

# Automatic lightweight GPU draft companions recommended for popular model families
RECOMMENDED_DRAFT_COMPANIONS: Dict[str, str] = {
    "qwen2.5-coder": "qwen2.5-coder:0.5b",
    "qwen2.5": "qwen2.5:0.5b",
    "qwen3": "qwen3:0.6b",
    "llama3.2": "llama3.2:1b",
    "llama3.1": "llama3.2:1b",
    "deepseek-r1": "deepseek-r1:1.5b",
    "gemma2": "gemma2:2b",
}


@dataclass(frozen=True)
class PullResult:
    tag: str
    manifest_path: str
    model_blob_path: str
    total_bytes: int
    downloaded_bytes: int
    reused_bytes: int


def get_writable_store_root() -> str:
    """Return a user-writable Ollama-compatible model store directory."""
    env_dir = os.environ.get("BETTEROLLAMA_MODELS") or os.environ.get("OLLAMA_MODELS")
    if env_dir:
        target = os.path.abspath(os.path.expanduser(env_dir))
        os.makedirs(os.path.join(target, "blobs"), exist_ok=True)
        os.makedirs(os.path.join(target, "manifests"), exist_ok=True)
        return target

    # Prefer ~/.ollama/models for non-root users so pulls never fail with PermissionError
    if os.geteuid() != 0:
        user_store = os.path.expanduser("~/.ollama/models")
        os.makedirs(os.path.join(user_store, "blobs"), exist_ok=True)
        os.makedirs(os.path.join(user_store, "manifests"), exist_ok=True)
        return user_store

    for root in discover_ollama_roots():
        if os.access(root, os.W_OK):
            os.makedirs(os.path.join(root, "blobs"), exist_ok=True)
            os.makedirs(os.path.join(root, "manifests"), exist_ok=True)
            return root

    fallback = os.path.expanduser("~/.ollama/models")
    os.makedirs(os.path.join(fallback, "blobs"), exist_ok=True)
    os.makedirs(os.path.join(fallback, "manifests"), exist_ok=True)
    return fallback


def parse_ollama_identifier(identifier: str) -> Tuple[str, str, str]:
    """Parse `<model>[:<tag>]` or `<namespace>/<model>[:<tag>]` into `(namespace, name, tag)`."""
    ident = identifier.strip()
    if ":" in ident:
        repo_part, tag = ident.rsplit(":", 1)
    else:
        repo_part, tag = ident, "latest"

    if "/" in repo_part:
        parts = repo_part.split("/")
        if parts[0] == "registry.ollama.ai" and len(parts) >= 3:
            namespace, name = parts[1], "/".join(parts[2:])
        else:
            namespace, name = parts[0], "/".join(parts[1:])
    else:
        namespace, name = "library", repo_part

    return namespace, name, tag


def _manifest_relpath(namespace: str, name: str, tag: str) -> str:
    return os.path.join("manifests", "registry.ollama.ai", namespace, name, tag)


def _find_existing_blob_across_stores(digest: str) -> Optional[str]:
    safe = digest.replace(":", "-")
    for root in discover_ollama_roots():
        cand = os.path.join(root, "blobs", safe)
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return cand
    return None


def _format_bytes(num: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(num) < 1024.0:
            return f"{num:6.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PiB"


def _download_with_resume(
    url: str,
    dest_blob_path: str,
    expected_digest: Optional[str],
    expected_size: int,
    label: str,
    quiet: bool = False,
) -> int:
    """Download a blob with HTTP Range resume, live terminal progress bar, and SHA256 verification."""
    part_path = f"{dest_blob_path}.part"
    existing_len = os.path.getsize(part_path) if os.path.isfile(part_path) else 0

    headers = {"User-Agent": "BetterOllama/0.1.0"}
    if existing_len > 0 and (expected_size <= 0 or existing_len < expected_size):
        headers["Range"] = f"bytes={existing_len}-"
    else:
        existing_len = 0

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as he:
        if he.code == 416 and existing_len > 0:
            # Range not satisfiable: reset partial file and retry clean
            os.unlink(part_path)
            existing_len = 0
            req = urllib.request.Request(url, headers={"User-Agent": "BetterOllama/0.1.0"})
            resp = urllib.request.urlopen(req, timeout=60)
        else:
            raise

    with resp:
        if resp.status == 200:
            existing_len = 0
            mode = "wb"
        elif resp.status == 206:
            mode = "ab"
        else:
            raise RuntimeError(f"Unexpected HTTP {resp.status} while downloading {label}")

        total = expected_size
        if total <= 0:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = existing_len + int(cl)

        downloaded_now = 0
        cur = existing_len
        t_start = time.monotonic()
        last_print = 0.0

        with open(part_path, mode) as out_fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_fh.write(chunk)
                cur += len(chunk)
                downloaded_now += len(chunk)

                now = time.monotonic()
                if not quiet and (now - last_print >= 0.12 or (total > 0 and cur >= total)):
                    last_print = now
                    elapsed = max(0.001, now - t_start)
                    speed = downloaded_now / elapsed
                    if total > 0:
                        pct = min(100.0, (cur * 100.0) / total)
                        filled = int(pct // 4)
                        bar = "#" * filled + "-" * (25 - filled)
                        eta_s = max(0.0, (total - cur) / max(1.0, speed))
                        sys.stdout.write(
                            f"\r  {label:<22} [{bar}] {pct:5.1f}%  {_format_bytes(cur)}/{_format_bytes(total)}  "
                            f"{_format_bytes(speed)}/s  ETA {int(eta_s)}s   "
                        )
                    else:
                        sys.stdout.write(
                            f"\r  {label:<22} {_format_bytes(cur)}  {_format_bytes(speed)}/s   "
                        )
                    sys.stdout.flush()

        if not quiet:
            sys.stdout.write("\n")
            sys.stdout.flush()

    # Verify cryptographic SHA256 digest when provided
    if expected_digest and expected_digest.startswith("sha256:"):
        want_hex = expected_digest.split(":", 1)[1].lower()
        if not quiet:
            sys.stdout.write(f"  Verifying sha256 ({want_hex[:12]})... ")
            sys.stdout.flush()
        h = hashlib.sha256()
        with open(part_path, "rb") as vfh:
            while True:
                blk = vfh.read(4 * 1024 * 1024)
                if not blk:
                    break
                h.update(blk)
        got_hex = h.hexdigest().lower()
        if got_hex != want_hex:
            os.unlink(part_path)
            raise ValueError(
                f"SHA256 mismatch for {label}: expected {want_hex}, got {got_hex}"
            )
        if not quiet:
            print("OK")

    os.replace(part_path, dest_blob_path)
    return downloaded_now


def pull_huggingface_gguf(identifier: str, quiet: bool = False) -> PullResult:
    """Pull a GGUF file directly from HuggingFace (`hf.co/<org>/<repo>[:<quant_or_file>]`)."""
    stripped = identifier
    for prefix in ("https://huggingface.co/", "huggingface.co/", "hf.co/"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
            break

    if ":" in stripped:
        repo_id, selector = stripped.split(":", 1)
    else:
        repo_id, selector = stripped, "Q4_K_M"

    api_url = f"{HF_API_BASE}/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "BetterOllama/0.1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        info = json.loads(resp.read().decode("utf-8"))

    siblings = [
        s.get("rfilename", "")
        for s in info.get("siblings", [])
        if str(s.get("rfilename", "")).lower().endswith(".gguf")
    ]
    if not siblings:
        raise FileNotFoundError(f"No .gguf files found in HuggingFace repo '{repo_id}'")

    sel_lower = selector.lower()
    chosen = ""
    for fname in siblings:
        if fname.lower() == sel_lower or sel_lower in fname.lower():
            chosen = fname
            break
    if not chosen:
        chosen = siblings[0]

    store_root = get_writable_store_root()
    dl_url = f"{HF_RESOLVE_BASE}/{repo_id}/resolve/main/{urllib.parse.quote(chosen)}"
    tmp_dest = os.path.join(store_root, "blobs", f"hf-tmp-{os.path.basename(chosen)}")

    if not quiet:
        print(f"[BetterOllama] Pulling '{chosen}' from HuggingFace ({repo_id})...")
    dl_bytes = _download_with_resume(
        url=dl_url,
        dest_blob_path=tmp_dest,
        expected_digest=None,
        expected_size=0,
        label=chosen[:22],
        quiet=quiet,
    )

    h = hashlib.sha256()
    size = 0
    with open(tmp_dest, "rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    digest = f"sha256:{h.hexdigest()}"
    final_blob = os.path.join(store_root, "blobs", digest.replace(":", "-"))
    os.replace(tmp_dest, final_blob)

    org, repo_name = repo_id.split("/", 1)
    clean_tag = selector.lower()
    manifest_obj = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": {"mediaType": "application/vnd.docker.container.image.v1+json", "digest": digest, "size": size},
        "layers": [
            {
                "mediaType": "application/vnd.ollama.image.model",
                "digest": digest,
                "size": size,
            }
        ],
    }
    mpath = os.path.join(
        store_root, "manifests", "hf.co", org.lower(), repo_name.lower(), clean_tag
    )
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    with open(mpath, "w", encoding="utf-8") as mfh:
        json.dump(manifest_obj, mfh, indent=2)

    final_tag = f"{org.lower()}/{repo_name.lower()}:{clean_tag}"
    return PullResult(
        tag=final_tag,
        manifest_path=mpath,
        model_blob_path=final_blob,
        total_bytes=size,
        downloaded_bytes=dl_bytes,
        reused_bytes=0,
    )


def pull_model(
    identifier: str,
    with_draft: bool = False,
    quiet: bool = False,
) -> PullResult:
    """Pull a model directly from `registry.ollama.ai` or HuggingFace (`hf.co/...`)."""
    if identifier.startswith(("hf.co/", "huggingface.co/", "https://huggingface.co/")):
        return pull_huggingface_gguf(identifier, quiet=quiet)

    namespace, name, tag = parse_ollama_identifier(identifier)
    canonical_tag = f"{name}:{tag}" if namespace == "library" else f"{namespace}/{name}:{tag}"

    manifest_url = f"{OLLAMA_REGISTRY_BASE}/v2/{namespace}/{name}/manifests/{tag}"
    if not quiet:
        print(f"[BetterOllama] Fetching manifest for '{canonical_tag}'...")

    req = urllib.request.Request(
        manifest_url,
        headers={
            "Accept": (
                "application/vnd.docker.distribution.manifest.v2+json, "
                "application/vnd.oci.image.manifest.v1+json"
            ),
            "User-Agent": "BetterOllama/0.1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            manifest_raw = resp.read().decode("utf-8")
            manifest = json.loads(manifest_raw)
    except urllib.error.HTTPError as he:
        if he.code == 404:
            raise FileNotFoundError(
                f"Model '{canonical_tag}' not found on registry.ollama.ai (HTTP 404)."
            ) from he
        raise

    store_root = get_writable_store_root()
    blobs_dir = os.path.join(store_root, "blobs")

    items: List[Dict[str, Any]] = []
    cfg = manifest.get("config")
    if isinstance(cfg, dict) and cfg.get("digest"):
        items.append(cfg)
    items.extend(manifest.get("layers", []))

    total_bytes = 0
    downloaded_bytes = 0
    reused_bytes = 0
    model_blob_path = ""

    for item in items:
        digest = str(item.get("digest", ""))
        size = int(item.get("size", 0))
        mtype = str(item.get("mediaType", ""))
        if not digest:
            continue
        total_bytes += size
        safe_name = digest.replace(":", "-")
        dest_blob = os.path.join(blobs_dir, safe_name)

        if mtype == "application/vnd.ollama.image.model":
            model_blob_path = dest_blob

        existing = _find_existing_blob_across_stores(digest)
        if existing is not None:
            reused_bytes += size
            if os.path.abspath(existing) != os.path.abspath(dest_blob):
                try:
                    os.link(existing, dest_blob)
                except OSError:
                    os.symlink(existing, dest_blob)
            if not quiet:
                print(f"  Layer {digest[7:19]} already present ({_format_bytes(size)}) — zero-copy linked.")
            continue

        blob_url = f"{OLLAMA_REGISTRY_BASE}/v2/{namespace}/{name}/blobs/{digest}"
        dl = _download_with_resume(
            url=blob_url,
            dest_blob_path=dest_blob,
            expected_digest=digest,
            expected_size=size,
            label=f"pulling {digest[7:19]}",
            quiet=quiet,
        )
        downloaded_bytes += dl

    mpath = os.path.join(store_root, _manifest_relpath(namespace, name, tag))
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    with open(mpath, "w", encoding="utf-8") as mfh:
        mfh.write(manifest_raw)

    if not quiet:
        print(f"[BetterOllama] Successfully pulled '{canonical_tag}'!")

    # Optional: auto-pull lightweight GPU draft accelerator if requested
    if with_draft:
        draft_cand = RECOMMENDED_DRAFT_COMPANIONS.get(name.lower())
        if draft_cand and draft_cand != canonical_tag:
            if not quiet:
                print(
                    f"[BetterOllama] Auto-pulling matched GPU draft companion '{draft_cand}'..."
                )
            try:
                pull_model(draft_cand, with_draft=False, quiet=quiet)
            except Exception as exc:
                if not quiet:
                    print(f"  Warning: Could not auto-pull draft companion ({exc})")

    return PullResult(
        tag=canonical_tag,
        manifest_path=mpath,
        model_blob_path=model_blob_path,
        total_bytes=total_bytes,
        downloaded_bytes=downloaded_bytes,
        reused_bytes=reused_bytes,
    )


def _collect_referenced_digests(root: str) -> Set[str]:
    referenced: Set[str] = set()
    manifests_dir = os.path.join(root, "manifests")
    if not os.path.isdir(manifests_dir):
        return referenced
    for dirpath, _, filenames in os.walk(manifests_dir):
        for fname in filenames:
            if fname.startswith("."):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                cfg = data.get("config")
                if isinstance(cfg, dict) and cfg.get("digest"):
                    referenced.add(str(cfg["digest"]))
                for layer in data.get("layers", []):
                    if layer.get("digest"):
                        referenced.add(str(layer["digest"]))
            except Exception:
                continue
    return referenced


def copy_model(src_identifier: str, dst_identifier: str) -> str:
    """Create a zero-copy tag alias (`betterollama cp <src> <dst>`) using 0 extra bytes."""
    s_ns, s_name, s_tag = parse_ollama_identifier(src_identifier)
    d_ns, d_name, d_tag = parse_ollama_identifier(dst_identifier)

    src_manifest_path = ""
    src_root = ""
    for root in discover_ollama_roots():
        cand = os.path.join(root, _manifest_relpath(s_ns, s_name, s_tag))
        if os.path.isfile(cand):
            src_manifest_path = cand
            src_root = root
            break

    if not src_manifest_path:
        raise FileNotFoundError(f"Source model '{src_identifier}' not found.")

    dst_root = get_writable_store_root()
    with open(src_manifest_path, "r", encoding="utf-8") as fh:
        manifest_raw = fh.read()
        manifest = json.loads(manifest_raw)

    # Ensure blobs are linked into dst_root if copying across system -> user store
    if os.path.abspath(src_root) != os.path.abspath(dst_root):
        items = [manifest.get("config", {})] + manifest.get("layers", [])
        for item in items:
            dg = item.get("digest")
            if not dg:
                continue
            safe = dg.replace(":", "-")
            s_blob = os.path.join(src_root, "blobs", safe)
            d_blob = os.path.join(dst_root, "blobs", safe)
            if os.path.isfile(s_blob) and not os.path.exists(d_blob):
                try:
                    os.link(s_blob, d_blob)
                except OSError:
                    os.symlink(s_blob, d_blob)

    dst_manifest_path = os.path.join(dst_root, _manifest_relpath(d_ns, d_name, d_tag))
    os.makedirs(os.path.dirname(dst_manifest_path), exist_ok=True)
    with open(dst_manifest_path, "w", encoding="utf-8") as fh:
        fh.write(manifest_raw)

    return f"{d_name}:{d_tag}" if d_ns == "library" else f"{d_ns}/{d_name}:{d_tag}"


def remove_model(identifier: str) -> Tuple[str, int]:
    """Delete a model manifest and safely garbage-collect unreferenced SHA256 blobs.

    Returns `(canonical_tag, freed_bytes)`.
    """
    expanded = os.path.expanduser(identifier)
    if os.path.isfile(expanded) and expanded.lower().endswith(".gguf"):
        sz = os.path.getsize(expanded)
        os.unlink(expanded)
        return os.path.basename(expanded), sz

    ns, name, tag = parse_ollama_identifier(identifier)
    canonical = f"{name}:{tag}" if ns == "library" else f"{ns}/{name}:{tag}"

    found_paths: List[Tuple[str, str]] = []
    for root in discover_ollama_roots():
        cand = os.path.join(root, _manifest_relpath(ns, name, tag))
        if os.path.isfile(cand):
            found_paths.append((root, cand))
        # Also check hf.co layout
        hf_cand = os.path.join(root, "manifests", "hf.co", ns, name, tag)
        if os.path.isfile(hf_cand):
            found_paths.append((root, hf_cand))

    if not found_paths:
        raise FileNotFoundError(f"Model '{identifier}' is not installed.")

    freed_bytes = 0
    for root, mpath in found_paths:
        if not os.access(os.path.dirname(mpath), os.W_OK):
            raise PermissionError(
                f"Model '{canonical}' is stored in system root '{root}' owned by root/ollama. "
                f"Run `sudo ./betterollama rm {canonical}` to delete system-wide models."
            )

        with open(mpath, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        candidate_digests: List[str] = []
        cfg = manifest.get("config")
        if isinstance(cfg, dict) and cfg.get("digest"):
            candidate_digests.append(str(cfg["digest"]))
        for layer in manifest.get("layers", []):
            if layer.get("digest"):
                candidate_digests.append(str(layer["digest"]))

        os.unlink(mpath)

        # Prune empty parent directories cleanly up to manifests/
        parent = os.path.dirname(mpath)
        manifests_base = os.path.join(root, "manifests")
        while parent != manifests_base and parent.startswith(manifests_base):
            try:
                os.rmdir(parent)
                parent = os.path.dirname(parent)
            except OSError:
                break

        still_referenced = _collect_referenced_digests(root)
        for dg in set(candidate_digests):
            if dg in still_referenced:
                continue
            bpath = os.path.join(root, "blobs", dg.replace(":", "-"))
            if os.path.lexists(bpath):
                try:
                    if not os.path.islink(bpath):
                        st = os.stat(bpath)
                        if st.st_nlink == 1:
                            freed_bytes += st.st_size
                    os.unlink(bpath)
                except OSError:
                    pass

    return canonical, freed_bytes
