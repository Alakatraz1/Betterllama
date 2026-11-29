"""Async Drop-In Ollama + OpenAI Compatible HTTP Server for BetterOllama.

Implements zero-dependency asyncio HTTP/1.1 serving (including chunked NDJSON
streaming for Ollama clients and SSE `text/event-stream` for OpenAI/IDE clients):
- Ollama endpoints: `/api/generate`, `/api/chat`, `/api/tags`, `/api/ps`, `/api/show`,
  `/api/pull`, `/api/delete`, `/api/copy`, `/api/version`
- OpenAI endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`
- BetterOllama endpoints: `/api/betterollama/status`, `/api/betterollama/plan`,
  `/api/betterollama/stop`, `/api/betterollama/shutdown`
"""

from __future__ import annotations

import asyncio
import datetime as dt
import http.client
import json
import os
import time
import urllib.parse
from dataclasses import asdict
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from betterollama import __version__
from betterollama.gguf_inspector import inspect_gguf
from betterollama.hardware import capture_system_snapshot
from betterollama.ollama_store import find_compatible_draft_model, list_local_models, resolve_model
from betterollama.planner import PlanOptions, build_execution_plan
from betterollama.registry import copy_model, pull_model, remove_model
from betterollama.runner import EngineSupervisor


def _iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _iso_from_mtime(path: str) -> str:
    try:
        ts = os.path.getmtime(path)
        return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")
    except OSError:
        return _iso_now()


class BetterOllamaServer:
    def __init__(
        self,
        supervisor: EngineSupervisor,
        host: str = "127.0.0.1",
        port: int = 11435,
        on_shutdown: Optional[Callable[[], None]] = None,
    ) -> None:
        self.supervisor = supervisor
        self.host = host
        self.port = port
        self.on_shutdown = on_shutdown

    async def start(self) -> asyncio.AbstractServer:
        return await asyncio.start_server(self._handle_client, self.host, self.port)

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not request_line:
                writer.close()
                return
            parts = request_line.decode("utf-8", errors="replace").strip().split(" ")
            if len(parts) < 2:
                writer.close()
                return
            method, raw_path = parts[0].upper(), parts[1]
            parsed = urllib.parse.urlparse(raw_path)
            path = parsed.path

            headers: Dict[str, str] = {}
            while True:
                hline = await reader.readline()
                if hline in (b"\r\n", b"\n", b""):
                    break
                decoded = hline.decode("utf-8", errors="replace").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body_bytes = await reader.readexactly(content_len) if content_len > 0 else b""

            if method == "OPTIONS":
                await self._send_json(writer, 200, {})
                return

            if method == "HEAD" and path == "/":
                await self._send_raw(writer, 200, "text/plain", b"")
                return

            if method == "GET" and path == "/":
                await self._send_raw(
                    writer, 200, "text/plain", b"BetterOllama is running\n"
                )
                return

            if method == "GET" and path == "/api/version":
                await self._send_json(
                    writer, 200, {"version": f"betterollama-{__version__}"}
                )
                return

            if method == "GET" and path in ("/api/tags", "/v1/models"):
                await self._handle_list_models(writer, openai_fmt=(path == "/v1/models"))
                return

            if method == "GET" and path == "/api/ps":
                await self._handle_ps(writer)
                return

            if method == "GET" and path == "/api/betterollama/status":
                status = await asyncio.to_thread(self.supervisor.status_dict)
                await self._send_json(writer, 200, status)
                return

            payload: Dict[str, Any] = {}
            if body_bytes:
                try:
                    payload = json.loads(body_bytes.decode("utf-8"))
                except json.JSONDecodeError:
                    await self._send_json(writer, 400, {"error": "Invalid JSON payload"})
                    return

            if method == "POST" and path == "/api/show":
                await self._handle_show(writer, payload)
                return

            if method in ("DELETE", "POST") and path == "/api/delete":
                await self._handle_delete(writer, payload)
                return

            if method == "POST" and path == "/api/copy":
                await self._handle_copy(writer, payload)
                return

            if method == "POST" and path == "/api/pull":
                await self._handle_pull(writer, payload)
                return

            if method == "POST" and path == "/api/betterollama/stop":
                target = payload.get("model")
                unloaded = await asyncio.to_thread(self.supervisor.stop, target)
                await self._send_json(writer, 200, {"stopped": unloaded})
                return

            if method == "POST" and path == "/api/betterollama/shutdown":
                await asyncio.to_thread(self.supervisor.close)
                await self._send_json(writer, 200, {"shutdown": True})
                if self.on_shutdown:
                    self.on_shutdown()
                return

            if method == "POST" and path == "/api/betterollama/plan":
                await self._handle_plan_preview(writer, payload)
                return

            if method == "POST" and path == "/api/generate":
                await self._handle_ollama_generate(writer, payload)
                return

            if method == "POST" and path == "/api/chat":
                await self._handle_ollama_chat(writer, payload)
                return

            if method == "POST" and path in ("/v1/chat/completions", "/v1/completions"):
                await self._handle_openai_proxy(writer, path, payload)
                return

            await self._send_json(writer, 404, {"error": f"Endpoint {path} not found"})
        except FileNotFoundError as fnf:
            try:
                await self._send_json(writer, 404, {"error": str(fnf)})
            except Exception:
                pass
        except Exception as exc:
            try:
                await self._send_json(writer, 500, {"error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_raw(
        self, writer: asyncio.StreamWriter, status: int, content_type: str, data: bytes
    ) -> None:
        reason = {
            200: "OK",
            400: "Bad Request",
            403: "Forbidden",
            404: "Not Found",
            500: "Internal Server Error",
        }.get(status, "OK")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(data)}\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(hdr.encode("utf-8") + data)
        await writer.drain()

    async def _send_json(
        self, writer: asyncio.StreamWriter, status: int, obj: Dict[str, Any]
    ) -> None:
        raw = json.dumps(obj).encode("utf-8")
        await self._send_raw(writer, status, "application/json", raw)

    async def _start_chunked(self, writer: asyncio.StreamWriter, content_type: str) -> None:
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            f"Content-Type: {content_type}\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(hdr.encode("utf-8"))
        await writer.drain()

    async def _write_chunk(self, writer: asyncio.StreamWriter, payload: bytes) -> None:
        if not payload:
            return
        chunk = f"{len(payload):X}\r\n".encode("ascii") + payload + b"\r\n"
        writer.write(chunk)
        await writer.drain()

    async def _finish_chunked(self, writer: asyncio.StreamWriter) -> None:
        writer.write(b"0\r\n\r\n")
        await writer.drain()

    async def _handle_list_models(
        self, writer: asyncio.StreamWriter, openai_fmt: bool = False
    ) -> None:
        models = await asyncio.to_thread(list_local_models)
        if openai_fmt:
            await self._send_json(
                writer,
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": m.tag,
                            "object": "model",
                            "owned_by": "betterollama",
                        }
                        for m in models
                    ],
                },
            )
            return

        out_models = []
        for m in models:
            quant = ""
            params = ""
            try:
                prof = await asyncio.to_thread(inspect_gguf, m.gguf_path)
                quant = prof.dominant_quant
                params = f"{prof.total_parameters / 1e9:.1f}B"
            except Exception:
                pass
            out_models.append(
                {
                    "name": m.tag,
                    "model": m.tag,
                    "modified_at": _iso_from_mtime(m.gguf_path),
                    "size": m.size_bytes,
                    "digest": m.digest,
                    "details": {
                        "family": m.family,
                        "format": "gguf",
                        "parameter_size": params,
                        "quantization_level": quant,
                    },
                }
            )
        await self._send_json(writer, 200, {"models": out_models})

    async def _handle_ps(self, writer: asyncio.StreamWriter) -> None:
        plan = self.supervisor.active_plan
        rec = self.supervisor.active_record
        if not plan or not rec or not self.supervisor.is_healthy():
            await self._send_json(writer, 200, {"models": []})
            return

        exp_sec = self.supervisor.expires_in_seconds()
        exp_iso = (
            dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=exp_sec)
        ).isoformat().replace("+00:00", "Z")
        gpu_pct = round(plan.gpu_weight_ratio_pct)
        cpu_pct = max(0, 100 - gpu_pct)

        await self._send_json(
            writer,
            200,
            {
                "models": [
                    {
                        "name": rec.tag,
                        "model": rec.tag,
                        "size": rec.size_bytes,
                        "size_vram": int(plan.estimated_vram_mib * 1048576),
                        "digest": rec.digest,
                        "expires_at": exp_iso,
                        "expires_in_seconds": round(exp_sec, 1),
                        "context_length": plan.num_ctx,
                        "processor": f"{cpu_pct}%/{gpu_pct}% CPU/GPU",
                        "betterollama_speculative": plan.speculative_active,
                        "betterollama_draft_model": plan.draft_tag,
                        "betterollama_gpu_layers": f"{plan.n_gpu_layers}/{plan.total_layers}",
                        "betterollama_avg_tps": round(self.supervisor.stats.avg_tokens_per_sec, 2),
                    }
                ]
            },
        )

    async def _handle_show(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        name = payload.get("name") or payload.get("model") or ""
        rec = await asyncio.to_thread(resolve_model, name)
        prof = await asyncio.to_thread(inspect_gguf, rec.gguf_path)
        await self._send_json(
            writer,
            200,
            {
                "tag": rec.tag,
                "digest": rec.digest,
                "size_bytes": rec.size_bytes,
                "gguf_path": rec.gguf_path,
                "model_info": {
                    "general.architecture": prof.architecture,
                    "general.name": prof.name,
                    "general.parameter_count": prof.total_parameters,
                    "block_count": prof.block_count,
                    "context_length": prof.context_length,
                    "embedding_length": prof.embedding_length,
                    "feed_forward_length": prof.feed_forward_length,
                    "vocab_size": prof.vocab_size,
                    "quantization": prof.dominant_quant,
                    "bits_per_weight": round(prof.bits_per_weight, 2),
                },
                "system": rec.system_prompt,
                "template": rec.template,
            },
        )

    async def _handle_delete(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        name = payload.get("name") or payload.get("model") or ""
        await asyncio.to_thread(self.supervisor.stop, name)
        tag, freed = await asyncio.to_thread(remove_model, name)
        await self._send_json(writer, 200, {"deleted": tag, "freed_bytes": freed})

    async def _handle_copy(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        src = payload.get("source") or ""
        dst = payload.get("destination") or ""
        created = await asyncio.to_thread(copy_model, src, dst)
        await self._send_json(writer, 200, {"copied": created})

    async def _handle_pull(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        name = payload.get("name") or payload.get("model") or ""
        with_draft = bool(payload.get("with_draft", False))
        res = await asyncio.to_thread(pull_model, name, with_draft, True)
        await self._send_json(
            writer,
            200,
            {
                "status": "success",
                "tag": res.tag,
                "total_bytes": res.total_bytes,
                "downloaded_bytes": res.downloaded_bytes,
            },
        )

    async def _handle_plan_preview(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        name = payload.get("model") or ""
        rec = await asyncio.to_thread(resolve_model, name)
        prof = await asyncio.to_thread(inspect_gguf, rec.gguf_path)
        snap = await asyncio.to_thread(capture_system_snapshot)
        draft_rec = await asyncio.to_thread(
            find_compatible_draft_model, rec, prof.architecture, prof.vocab_size
        )
        draft_prof = (
            await asyncio.to_thread(inspect_gguf, draft_rec.gguf_path)
            if draft_rec
            else None
        )
        opts = PlanOptions(
            num_ctx=int(payload.get("num_ctx", 4096)),
            kv_cache_type=str(payload.get("kv_cache_type", "auto")),
            speculative_mode=str(payload.get("speculative_mode", "auto")),
            tensor_mode=str(payload.get("tensor_mode", "auto")),
        )
        plan = build_execution_plan(
            target_tag=rec.tag,
            target_profile=prof,
            system=snap,
            options=opts,
            draft_tag=draft_rec.tag if draft_rec else None,
            draft_profile=draft_prof,
        )
        await self._send_json(writer, 200, asdict(plan))

    def _extract_plan_overrides(self, options: Dict[str, Any]) -> Optional[PlanOptions]:
        if not options:
            return None
        if not any(k in options for k in ("num_ctx", "kv_cache_type", "speculative_mode", "tensor_mode")):
            return None
        base = self.supervisor.default_options
        return PlanOptions(
            num_ctx=int(options.get("num_ctx", base.num_ctx)),
            kv_cache_type=str(options.get("kv_cache_type", base.kv_cache_type)),
            speculative_mode=str(options.get("speculative_mode", base.speculative_mode)),
            tensor_mode=str(options.get("tensor_mode", base.tensor_mode)),
            draft_max=int(options.get("draft_max", base.draft_max)),
            draft_min=int(options.get("draft_min", base.draft_min)),
            draft_p_min=float(options.get("draft_p_min", base.draft_p_min)),
        )

    async def _handle_ollama_generate(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        model_name = payload.get("model", "")
        keep_alive = payload.get("keep_alive")
        if keep_alive == 0 or str(keep_alive) == "0":
            await asyncio.to_thread(self.supervisor.stop, model_name or None)
            await self._send_json(
                writer, 200, {"model": model_name, "done": True, "done_reason": "unload"}
            )
            return

        t0 = time.perf_counter()
        options = payload.get("options") or {}
        plan_opts = self._extract_plan_overrides(options)
        plan = await asyncio.to_thread(
            self.supervisor.ensure_loaded,
            model_name,
            plan_opts,
            payload.get("draft_model"),
            keep_alive,
        )
        load_ns = int((time.perf_counter() - t0) * 1e9)

        prompt = payload.get("prompt", "")
        if not prompt and not payload.get("messages"):
            # Empty warmup request (`ollama run` preload handshake)
            await self._send_json(
                writer,
                200,
                {
                    "model": plan.target_tag,
                    "created_at": _iso_now(),
                    "response": "",
                    "done": True,
                    "done_reason": "load",
                    "load_duration": load_ns,
                },
            )
            return

        system_msg = payload.get("system", "")
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": prompt})

        stream = bool(payload.get("stream", True))
        await self._bridge_chat_to_ollama(
            writer=writer,
            model_tag=plan.target_tag,
            messages=messages,
            options=options,
            stream=stream,
            load_ns=load_ns,
            is_chat_endpoint=False,
            keep_alive=keep_alive,
        )

    async def _handle_ollama_chat(
        self, writer: asyncio.StreamWriter, payload: Dict[str, Any]
    ) -> None:
        model_name = payload.get("model", "")
        keep_alive = payload.get("keep_alive")
        if keep_alive == 0 or str(keep_alive) == "0":
            await asyncio.to_thread(self.supervisor.stop, model_name or None)
            await self._send_json(
                writer, 200, {"model": model_name, "done": True, "done_reason": "unload"}
            )
            return

        t0 = time.perf_counter()
        options = payload.get("options") or {}
        plan_opts = self._extract_plan_overrides(options)
        plan = await asyncio.to_thread(
            self.supervisor.ensure_loaded,
            model_name,
            plan_opts,
            payload.get("draft_model"),
            keep_alive,
        )
        load_ns = int((time.perf_counter() - t0) * 1e9)

        messages = payload.get("messages") or []
        if not messages:
            await self._send_json(
                writer,
                200,
                {
                    "model": plan.target_tag,
                    "created_at": _iso_now(),
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "load",
                    "load_duration": load_ns,
                },
            )
            return

        stream = bool(payload.get("stream", True))
        await self._bridge_chat_to_ollama(
            writer=writer,
            model_tag=plan.target_tag,
            messages=messages,
            options=options,
            stream=stream,
            load_ns=load_ns,
            is_chat_endpoint=True,
            keep_alive=keep_alive,
        )

    async def _bridge_chat_to_ollama(
        self,
        writer: asyncio.StreamWriter,
        model_tag: str,
        messages: List[Dict[str, Any]],
        options: Dict[str, Any],
        stream: bool,
        load_ns: int,
        is_chat_endpoint: bool,
        keep_alive: Any = None,
    ) -> None:
        # Default to greedy temperature=0.0 when unspecified to maximize lossless
        # speculative draft acceptance across multi-turn conversations.
        temp = float(options.get("temperature", 0.0))
        backend_body: Dict[str, Any] = {
            "id_slot": 0,
            "messages": messages,
            "stream": stream,
            "cache_prompt": True,
            "temperature": temp,
        }
        if "top_p" in options:
            backend_body["top_p"] = float(options["top_p"])
        if "num_predict" in options:
            backend_body["max_tokens"] = int(options["num_predict"])
        if "stop" in options:
            backend_body["stop"] = options["stop"]

        for m in messages:
            if isinstance(m.get("content"), str):
                self.supervisor.lookup_cache.ingest_tokens(m["content"].split())

        self.supervisor.begin_request()
        t_req_start = time.perf_counter()

        try:
            if not stream:
                result = await asyncio.to_thread(
                    self._post_backend_json, "/v1/chat/completions", backend_body
                )
                total_ns = int((time.perf_counter() - t_req_start) * 1e9) + load_ns
                choices = result.get("choices") or [{}]
                text = (choices[0].get("message") or {}).get("content", "")
                finish_reason = choices[0].get("finish_reason") or "stop"
                timings = result.get("timings") or {}
                usage = result.get("usage") or {}

                cache_n = int(timings.get("cache_n") or 0)
                prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
                prompt_ms = float(timings.get("prompt_ms") or 0.0)
                pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
                pred_ms = float(timings.get("predicted_ms") or max(1.0, (total_ns - load_ns) / 1e6))
                draft_n = int(timings.get("draft_n") or 0)
                draft_acc = int(timings.get("draft_n_accepted") or 0)

                self.supervisor.stats.total_requests += 1
                self.supervisor.stats.total_tokens_generated += pred_n
                self.supervisor.stats.total_eval_seconds += pred_ms / 1000.0
                self.supervisor.stats.drafted_tokens += draft_n
                self.supervisor.stats.accepted_tokens += draft_acc

                resp_obj: Dict[str, Any] = {
                    "model": model_tag,
                    "created_at": _iso_now(),
                    "done": True,
                    "done_reason": finish_reason,
                    "total_duration": total_ns,
                    "load_duration": load_ns,
                    "prompt_eval_count": prompt_n,
                    "prompt_eval_duration": int(prompt_ms * 1e6),
                    "eval_count": pred_n,
                    "eval_duration": int(pred_ms * 1e6),
                    "betterollama_timings": {
                        "tokens_per_sec": round(pred_n / max(0.001, pred_ms / 1000.0), 2),
                        "prompt_tokens_per_sec": round(prompt_n / max(0.001, prompt_ms / 1000.0), 2),
                        "cached_prompt_tokens": cache_n,
                        "draft_tokens": draft_n,
                        "draft_accepted": draft_acc,
                    },
                }
                if is_chat_endpoint:
                    resp_obj["message"] = {"role": "assistant", "content": text}
                else:
                    resp_obj["response"] = text

                await self._send_json(writer, 200, resp_obj)
                return

            backend_body["timings_per_token"] = True
            await self._start_chunked(writer, "application/x-ndjson")
            pred_n = 0
            cache_n = 0
            prompt_n = 0
            prompt_ms = 0.0
            pred_ms = 0.0
            draft_n = 0
            draft_acc = 0
            finish_reason = "stop"

            async for sse_obj in self._stream_backend_sse("/v1/chat/completions", backend_body):
                choices = sse_obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    if piece:
                        pred_n += 1
                        chunk_obj: Dict[str, Any] = {
                            "model": model_tag,
                            "created_at": _iso_now(),
                            "done": False,
                        }
                        if is_chat_endpoint:
                            chunk_obj["message"] = {"role": "assistant", "content": piece}
                        else:
                            chunk_obj["response"] = piece
                        await self._write_chunk(
                            writer, (json.dumps(chunk_obj) + "\n").encode("utf-8")
                        )

                timings = sse_obj.get("timings")
                if timings:
                    cache_n = int(timings.get("cache_n", cache_n))
                    prompt_n = int(timings.get("prompt_n", prompt_n))
                    prompt_ms = float(timings.get("prompt_ms", prompt_ms))
                    pred_n = int(timings.get("predicted_n", pred_n))
                    pred_ms = float(timings.get("predicted_ms", pred_ms))
                    draft_n = int(timings.get("draft_n", draft_n))
                    draft_acc = int(timings.get("draft_n_accepted", draft_acc))

            elapsed_s = max(0.001, time.perf_counter() - t_req_start)
            if pred_ms <= 0:
                pred_ms = elapsed_s * 1000.0

            self.supervisor.stats.total_requests += 1
            self.supervisor.stats.total_tokens_generated += pred_n
            self.supervisor.stats.total_eval_seconds += pred_ms / 1000.0
            self.supervisor.stats.drafted_tokens += draft_n
            self.supervisor.stats.accepted_tokens += draft_acc

            final_obj: Dict[str, Any] = {
                "model": model_tag,
                "created_at": _iso_now(),
                "done": True,
                "done_reason": finish_reason,
                "total_duration": int(elapsed_s * 1e9) + load_ns,
                "load_duration": load_ns,
                "prompt_eval_count": prompt_n,
                "prompt_eval_duration": int(prompt_ms * 1e6),
                "eval_count": pred_n,
                "eval_duration": int(pred_ms * 1e6),
                "betterollama_timings": {
                    "tokens_per_sec": round(pred_n / max(0.001, pred_ms / 1000.0), 2),
                    "cached_prompt_tokens": cache_n,
                    "draft_tokens": draft_n,
                    "draft_accepted": draft_acc,
                },
            }
            if is_chat_endpoint:
                final_obj["message"] = {"role": "assistant", "content": ""}
            else:
                final_obj["response"] = ""

            await self._write_chunk(writer, (json.dumps(final_obj) + "\n").encode("utf-8"))
            await self._finish_chunked(writer)
        finally:
            self.supervisor.end_request(keep_alive)

    async def _handle_openai_proxy(
        self, writer: asyncio.StreamWriter, path: str, payload: Dict[str, Any]
    ) -> None:
        model_name = payload.get("model", "")
        await asyncio.to_thread(self.supervisor.ensure_loaded, model_name)
        payload.setdefault("id_slot", 0)
        payload.setdefault("cache_prompt", True)
        self.supervisor.begin_request()
        try:
            if not payload.get("stream", False):
                res = await asyncio.to_thread(self._post_backend_json, path, payload)
                await self._send_json(writer, 200, res)
                return

            await self._start_chunked(writer, "text/event-stream")
            async for sse_obj in self._stream_backend_sse(path, payload):
                line = f"data: {json.dumps(sse_obj)}\n\n".encode("utf-8")
                await self._write_chunk(writer, line)
            await self._write_chunk(writer, b"data: [DONE]\n\n")
            await self._finish_chunked(writer)
        finally:
            self.supervisor.end_request()

    def _post_backend_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.supervisor.backend_port, timeout=600)
        try:
            raw = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(f"Backend HTTP {resp.status}: {body}")
            return json.loads(body)
        finally:
            conn.close()

    async def _stream_backend_sse(
        self, path: str, payload: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        b_reader, b_writer = await asyncio.open_connection(
            "127.0.0.1", self.supervisor.backend_port
        )
        try:
            raw = json.dumps(payload).encode("utf-8")
            req_hdr = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.supervisor.backend_port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(raw)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("utf-8")
            b_writer.write(req_hdr + raw)
            await b_writer.drain()

            while True:
                hline = await b_reader.readline()
                if hline in (b"\r\n", b"\n", b""):
                    break

            while True:
                line_bytes = await b_reader.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]" or not data_str:
                    break
                try:
                    yield json.loads(data_str)
                except json.JSONDecodeError:
                    continue
        finally:
            b_writer.close()
            try:
                await b_writer.wait_closed()
            except Exception:
                pass
