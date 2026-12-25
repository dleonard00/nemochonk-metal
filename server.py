#!/usr/bin/env python3
"""
Production FastAPI server for nemochonk-metal (mistralai/NemoChonk-Nano-95B-A7B-Preview).

Features:
  - Bare-metal C++20 / Metal 4.1 engine (libnemochonk_metal.dylib)
  - 100% lossless native BF16 trunk + MXFP4 512-expert Latent Shortcut MoE
  - 32x GDP Householder-3 w/ Zero-Replay Ring Snapshots + 8x DSA top-2048 Lightning Indexer
  - Built-in 3-token MTP + SLC-resident Q4 draft head + Zero-Cost PLD (greedy & Leviathan/Chen T>0)
  - Continuous batching (c1..c4) + Exact LRU Prefix Cache
  - Official mistral-common Tekken tokenizer with reasoning_effort (low/high/max) & [THINK]/[/THINK] parsing
  - OpenAI /v1/chat/completions + Anthropic /v1/messages (streaming & non-streaming) + /v1/models + /health
"""

import argparse
import array
import asyncio
import ctypes
import json
import os
import queue
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

EOS_ID = 2
THINK_START_ID = 34
THINK_END_ID = 35
MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


# ---------------------------------------------------------------------------
# ctypes Engine Wrapper
# ---------------------------------------------------------------------------
class NemoChonkLib:
    def __init__(self, dylib_path: str):
        lib = ctypes.CDLL(dylib_path)
        self.lib = lib

        lib.nemochonk_init.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32
        ]
        lib.nemochonk_init.restype = ctypes.c_void_p

        lib.nemochonk_destroy.argtypes = [ctypes.c_void_p]
        lib.nemochonk_destroy.restype = None

        lib.nemochonk_prefill_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.nemochonk_prefill_slot.restype = ctypes.c_int32

        lib.nemochonk_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.nemochonk_step_c1.restype = ctypes.c_int32

        lib.nemochonk_step_batch_ar.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.nemochonk_step_batch_ar.restype = None

        lib.nemochonk_step_batch_k1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.nemochonk_step_batch_k1.restype = None

        lib.nemochonk_step_batch_mtp_k.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        lib.nemochonk_step_batch_mtp_k.restype = None

        lib.nemochonk_get_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.nemochonk_get_stats.restype = None

        lib.nemochonk_set_qos_interactive.argtypes = []
        lib.nemochonk_set_qos_interactive.restype = None


# ---------------------------------------------------------------------------
# Request & Scheduler State
# ---------------------------------------------------------------------------
@dataclass
class GenRequest:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    seed: int
    stop_seqs: List[str]
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    cancel_ev: threading.Event = field(default_factory=threading.Event)

    # Assigned by worker thread
    slot: int = -1
    anchor: int = -1
    generated: int = 0
    cached_tokens: int = 0
    prefill_ms: float = 0.0


class IncrementalThinkDecoder:
    """O(1) Off-GPU streaming Tekken decoder separating [THINK]..[/THINK] from answer text."""

    def __init__(self, tok: MistralTokenizer):
        self.tok = tok
        self.in_think = False
        self._think_pend: List[int] = []
        self._ans_pend: List[int] = []
        self._think_parts: List[str] = []
        self._ans_parts: List[str] = []
        self.seen_think_start = False

    @property
    def think_text(self) -> str:
        return "".join(self._think_parts)

    @property
    def ans_text(self) -> str:
        return "".join(self._ans_parts)

    def feed(self, tid: int) -> Tuple[str, str]:
        if tid == EOS_ID:
            return "", ""
        if tid == THINK_START_ID:
            self.in_think = True
            self.seen_think_start = True
            return "", ""
        if tid == THINK_END_ID:
            if self._think_pend:
                s = self.tok.decode(self._think_pend)
                self._think_pend.clear()
                self._think_parts.append(s)
                self.in_think = False
                return s, ""
            self.in_think = False
            return "", ""

        if self.in_think:
            self._think_pend.append(tid)
            s = self.tok.decode(self._think_pend)
            if s.endswith("\ufffd"):
                return "", ""
            self._think_pend.clear()
            self._think_parts.append(s)
            return s, ""
        else:
            self._ans_pend.append(tid)
            s = self.tok.decode(self._ans_pend)
            if s.endswith("\ufffd"):
                return "", ""
            self._ans_pend.clear()
            self._ans_parts.append(s)
            return "", s

    def feed_batch(self, tids: List[int]) -> Tuple[str, str]:
        dts: List[str] = []
        das: List[str] = []
        for tid in tids:
            dt, da = self.feed(tid)
            if dt:
                dts.append(dt)
            if da:
                das.append(da)
        return "".join(dts), "".join(das)

    def flush(self) -> Tuple[str, str]:
        dt = ""
        da = ""
        if self._think_pend:
            dt = self.tok.decode(self._think_pend)
            self._think_pend.clear()
            self._think_parts.append(dt)
        if self._ans_pend:
            da = self.tok.decode(self._ans_pend)
            self._ans_pend.clear()
            self._ans_parts.append(da)
        return dt, da


class EngineServer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        base_dir = os.path.dirname(os.path.abspath(__file__))
        dylib_path = os.path.join(base_dir, "build", "libnemochonk_metal.dylib")
        metallib_path = os.path.join(base_dir, "build", "nemochonk.metallib")

        t0 = time.perf_counter()
        self.tokenizer = MistralTokenizer.from_file(os.path.join(args.model_dir, "tekken.json"))
        self.api = NemoChonkLib(dylib_path)
        self.handle = self.api.lib.nemochonk_init(
            args.model_dir.encode("utf-8"),
            metallib_path.encode("utf-8"),
            ctypes.c_uint32(args.max_ctx),
            ctypes.c_int(1 if args.mtp_depth > 0 else 0),
            ctypes.c_uint32(args.slots),
        )
        if not self.handle:
            raise RuntimeError("nemochonk_init failed")
        self.load_time_s = time.perf_counter() - t0
        print(
            f"[server] nemochonk-metal ready in {self.load_time_s:.2f}s "
            f"(slots={args.slots}, max_ctx={args.max_ctx}, mtp_depth={args.mtp_depth}, "
            f"batch_k={args.batch_k}, q4_head={args.q4_head}, pld={args.pld})",
            flush=True,
        )

        self.pending: queue.Queue[Optional[GenRequest]] = queue.Queue()
        self.shutdown_ev = threading.Event()
        self.worker = threading.Thread(target=self._worker_loop, name="gpu-worker", daemon=True)
        self.worker.start()

    def close(self):
        self.shutdown_ev.set()
        self.pending.put(None)
        self.worker.join(timeout=5.0)
        if self.handle:
            self.api.lib.nemochonk_destroy(self.handle)
            self.handle = None

    def get_stats(self) -> Dict[str, Any]:
        cyc = ctypes.c_uint64(0)
        acc = ctypes.c_double(0.0)
        em = ctypes.c_double(0.0)
        pld = ctypes.c_uint64(0)
        self.api.lib.nemochonk_get_stats(
            self.handle, ctypes.byref(cyc), ctypes.byref(acc), ctypes.byref(em), ctypes.byref(pld)
        )
        return {
            "cycles": int(cyc.value),
            "accept_pct": round(float(acc.value), 2),
            "mean_emit": round(float(em.value), 3),
            "pld_hits": int(pld.value),
        }

    def encode_messages(
        self, messages: List[Dict[str, Any]], reasoning_effort: Optional[str] = None
    ) -> List[int]:
        eff = (reasoning_effort or "high").lower()
        if eff not in ("low", "high", "max"):
            eff = "high"

        mc_msgs = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "text":
                        parts.append(p.get("text", ""))
                    elif isinstance(p, str):
                        parts.append(p)
                content = "\n".join(parts)
            if role == "system":
                mc_msgs.append(SystemMessage(content=content))
            elif role == "assistant":
                mc_msgs.append(AssistantMessage(content=content))
            else:
                mc_msgs.append(UserMessage(content=content))

        req = ChatCompletionRequest(messages=mc_msgs, reasoning_effort=eff)
        return list(self.tokenizer.encode_chat_completion(req).tokens)

    def submit(self, req: GenRequest):
        self.pending.put(req)

    def _emit_token(self, req: GenRequest, tok: int) -> bool:
        """Push one token ID to the async event loop. Returns True if request is finished."""
        if req.cancel_ev.is_set():
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", "stop", req.cached_tokens, req.prefill_ms))
            return True
        if tok == EOS_ID:
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", "stop", req.cached_tokens, req.prefill_ms))
            return True
        req.generated += 1
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok))
        if req.generated >= req.max_tokens:
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", "length", req.cached_tokens, req.prefill_ms))
            return True
        return False

    def _emit_tokens_batch(self, req: GenRequest, toks: List[int]) -> bool:
        """Push a whole MTP cycle of tokens in ONE event-loop wakeup!"""
        if req.cancel_ev.is_set():
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", "stop", req.cached_tokens, req.prefill_ms))
            return True
        out: List[int] = []
        done_reason: Optional[str] = None
        for tok in toks:
            if tok == EOS_ID:
                done_reason = "stop"
                break
            req.generated += 1
            out.append(tok)
            if req.generated >= req.max_tokens:
                done_reason = "length"
                break
        if out and done_reason is not None:
            def _push_both(q=req.out_q, b=out, r=done_reason, c=req.cached_tokens, p=req.prefill_ms):
                q.put_nowait(("toks", b))
                q.put_nowait(("done", r, c, p))
            req.loop.call_soon_threadsafe(_push_both)
            return True
        if out:
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("toks", out))
            return False
        if done_reason is not None:
            req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", done_reason, req.cached_tokens, req.prefill_ms))
            return True
        return False

    def _worker_loop(self):
        lib = self.api.lib
        lib.nemochonk_set_qos_interactive()
        max_slots = self.args.slots
        free_slots: List[int] = list(range(max_slots))
        active: List[GenRequest] = []

        out_toks_c1 = (ctypes.c_int32 * 8)()
        out_cnt_c1 = ctypes.c_int32(0)

        slots_arr = (ctypes.c_uint32 * max_slots)()
        anchors_arr = (ctypes.c_int32 * max_slots)()
        out_t0 = (ctypes.c_int32 * max_slots)()
        out_t1 = (ctypes.c_int32 * max_slots)()
        out_flat = (ctypes.c_int32 * (max_slots * 8))()
        out_cnt = (ctypes.c_int32 * max_slots)()

        while not self.shutdown_ev.is_set():
            # Block if idle
            if not active:
                try:
                    req = self.pending.get(timeout=0.1)
                except queue.Empty:
                    continue
                if req is None:
                    break
                batch_new = [req]
                # Coalesce any simultaneously arriving requests (up to free_slots)
                while len(batch_new) < len(free_slots):
                    try:
                        r2 = self.pending.get_nowait()
                    except queue.Empty:
                        break
                    if r2 is None:
                        self.shutdown_ev.set()
                        break
                    batch_new.append(r2)
            else:
                batch_new = []
                while free_slots:
                    try:
                        r2 = self.pending.get_nowait()
                    except queue.Empty:
                        break
                    if r2 is None:
                        self.shutdown_ev.set()
                        break
                    batch_new.append(r2)

            # Prefill any newly admitted requests
            for req in batch_new:
                if req.cancel_ev.is_set():
                    req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", "stop", 0, 0.0))
                    continue
                slot = free_slots.pop(0)
                req.slot = slot
                n_ids = len(req.prompt_ids)
                if n_ids >= self.args.max_ctx - 24:
                    req.prompt_ids = req.prompt_ids[-(self.args.max_ctx - 24):]
                    n_ids = len(req.prompt_ids)
                req.max_tokens = min(req.max_tokens, max(1, self.args.max_ctx - n_ids - 16))
                ids_arr = array.array("i", req.prompt_ids)
                ids_buf = (ctypes.c_int32 * n_ids).from_buffer(ids_arr)
                cached_out = ctypes.c_uint32(0)
                t_pf0 = time.perf_counter()
                first_tok = int(
                    lib.nemochonk_prefill_slot(
                        self.handle,
                        ctypes.c_uint32(slot),
                        ids_buf,
                        ctypes.c_uint32(n_ids),
                        ctypes.c_float(req.temperature),
                        ctypes.c_float(req.top_p),
                        ctypes.c_int(req.top_k),
                        ctypes.c_float(req.min_p),
                        ctypes.c_uint64(req.seed),
                        ctypes.c_int(1 if self.args.mtp_depth > 0 else 0),
                        ctypes.c_int(1),
                        ctypes.c_int(1),
                        ctypes.byref(cached_out),
                    )
                )
                req.prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
                req.cached_tokens = int(cached_out.value)
                req.anchor = first_tok
                if self._emit_token(req, first_tok):
                    free_slots.append(slot)
                else:
                    active.append(req)

            if not active:
                continue

            # Drop any cancelled requests before stepping GPU
            still_active = []
            for req in active:
                if req.cancel_ev.is_set():
                    req.loop.call_soon_threadsafe(
                        req.out_q.put_nowait, ("done", "stop", req.cached_tokens, req.prefill_ms)
                    )
                    free_slots.append(req.slot)
                else:
                    still_active.append(req)
            active = still_active
            if not active:
                continue

            # Decode step!
            if len(active) == 1:
                req = active[0]
                if self.args.mtp_depth > 0:
                    bonus = int(
                        lib.nemochonk_step_c1(
                            self.handle,
                            ctypes.c_uint32(req.slot),
                            ctypes.c_int32(req.anchor),
                            ctypes.c_int(self.args.mtp_depth),
                            ctypes.c_int(1 if self.args.q4_head else 0),
                            ctypes.c_int(1 if self.args.pld else 0),
                            out_toks_c1,
                            ctypes.byref(out_cnt_c1),
                        )
                    )
                    cnt = int(out_cnt_c1.value)
                    req.anchor = bonus
                    done = self._emit_tokens_batch(req, [int(out_toks_c1[i]) for i in range(cnt)])
                    if done:
                        free_slots.append(req.slot)
                        active.clear()
                else:
                    slots_arr[0] = req.slot
                    anchors_arr[0] = req.anchor
                    lib.nemochonk_step_batch_ar(self.handle, slots_arr, anchors_arr, 1, out_t0, out_cnt)
                    tok = int(out_t0[0])
                    req.anchor = tok
                    if self._emit_token(req, tok):
                        free_slots.append(req.slot)
                        active.clear()
            else:
                n_act = len(active)
                for i, req in enumerate(active):
                    slots_arr[i] = req.slot
                    anchors_arr[i] = req.anchor

                if self.args.batch_k != 0 and self.args.mtp_depth > 0:
                    lib.nemochonk_step_batch_mtp_k(
                        self.handle,
                        slots_arr,
                        anchors_arr,
                        ctypes.c_uint32(n_act),
                        ctypes.c_int(self.args.batch_k),
                        ctypes.c_int(1 if self.args.q4_head else 0),
                        out_flat,
                        out_cnt,
                    )
                    next_active = []
                    for i, req in enumerate(active):
                        c = int(out_cnt[i])
                        base_i = i * 8
                        req.anchor = int(out_flat[base_i + c - 1])
                        done = self._emit_tokens_batch(req, [int(out_flat[base_i + j]) for j in range(c)])
                        if done:
                            free_slots.append(req.slot)
                        else:
                            next_active.append(req)
                    active = next_active
                else:
                    lib.nemochonk_step_batch_ar(
                        self.handle, slots_arr, anchors_arr, ctypes.c_uint32(n_act), out_t0, out_cnt
                    )
                    next_active = []
                    for i, req in enumerate(active):
                        tok = int(out_t0[i])
                        req.anchor = tok
                        if self._emit_token(req, tok):
                            free_slots.append(req.slot)
                        else:
                            next_active.append(req)
                    active = next_active


# ---------------------------------------------------------------------------
# FastAPI App (OpenAI + Anthropic Compatible)
# ---------------------------------------------------------------------------
engine_srv: Optional[EngineServer] = None


def build_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global engine_srv
        engine_srv = EngineServer(args)
        yield
        if engine_srv:
            engine_srv.close()

    app = FastAPI(title="nemochonk-metal", lifespan=lifespan)

    @app.get("/health")
    async def health():
        assert engine_srv is not None
        return {
            "status": "ok",
            "model": MODEL_ID,
            "engine": "nemochonk-metal",
            "load_time_s": round(engine_srv.load_time_s, 3),
            "slots": args.slots,
            "max_ctx": args.max_ctx,
            "mtp_depth": args.mtp_depth,
            "batch_k": args.batch_k,
            "mtp": engine_srv.get_stats(),
        }

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "mistralai",
                }
            ],
        }

    def _check_stop(text: str, stops: List[str]) -> Optional[str]:
        for s in stops:
            if s and s in text:
                return s
        return None

    # ---- OpenAI /v1/chat/completions ----
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        assert engine_srv is not None
        body = await request.json()
        messages = body.get("messages")
        if not messages:
            raise HTTPException(status_code=400, detail="messages is required")

        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)
        temp = body.get("temperature")
        temperature = 1.0 if temp is None else float(temp)
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        min_p = float(body.get("min_p", 0.005 if temperature > 1e-6 else 0.0))
        seed = int(body.get("seed") if body.get("seed") is not None else (int(time.time_ns()) & 0x7FFFFFFF))
        reasoning_effort = body.get("reasoning_effort") or (body.get("extra_body") or {}).get("reasoning_effort") or "high"
        raw_stop = body.get("stop")
        stops = [raw_stop] if isinstance(raw_stop, str) else (list(raw_stop) if isinstance(raw_stop, list) else [])

        prompt_ids = engine_srv.encode_messages(messages, reasoning_effort=reasoning_effort)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_name = body.get("model") or MODEL_ID

        gen_req = GenRequest(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            stop_seqs=stops,
            loop=loop,
            out_q=q,
        )
        engine_srv.submit(gen_req)

        if not stream:
            dec = IncrementalThinkDecoder(engine_srv.tokenizer)
            finish_reason = "stop"
            comp_toks = 0
            cached_toks = 0
            while True:
                item = await q.get()
                if item[0] == "toks":
                    comp_toks += len(item[1])
                    dec.feed_batch(item[1])
                    if stops and _check_stop(dec.ans_text, stops):
                        gen_req.cancel_ev.set()
                        finish_reason = "stop"
                        break
                elif item[0] == "tok":
                    comp_toks += 1
                    dec.feed(item[1])
                    if stops and _check_stop(dec.ans_text, stops):
                        gen_req.cancel_ev.set()
                        finish_reason = "stop"
                        break
                else:
                    finish_reason = item[1]
                    cached_toks = item[2]
                    break
            dec.flush()
            ans = dec.ans_text
            for s in stops:
                if s and s in ans:
                    ans = ans.split(s)[0]
            msg_obj: Dict[str, Any] = {"role": "assistant", "content": ans}
            if dec.think_text:
                msg_obj["reasoning_content"] = dec.think_text
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {"index": 0, "message": msg_obj, "finish_reason": finish_reason}
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": comp_toks,
                        "total_tokens": len(prompt_ids) + comp_toks,
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                    },
                }
            )

        async def sse_gen():
            dec = IncrementalThinkDecoder(engine_srv.tokenizer)
            comp_toks = 0
            cached_toks = 0
            finish_reason = "stop"
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            try:
                while True:
                    item = await q.get()
                    if item[0] == "toks" or item[0] == "tok":
                        if item[0] == "toks":
                            comp_toks += len(item[1])
                            dt, da = dec.feed_batch(item[1])
                        else:
                            comp_toks += 1
                            dt, da = dec.feed(item[1])
                        if dt or da:
                            delta: Dict[str, Any] = {}
                            if dt:
                                delta["reasoning_content"] = dt
                            if da:
                                delta["content"] = da
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        if stops and _check_stop(dec.ans_text, stops):
                            gen_req.cancel_ev.set()
                            finish_reason = "stop"
                            break
                    else:
                        finish_reason = item[1]
                        cached_toks = item[2]
                        break
                dt, da = dec.flush()
                if dt or da:
                    delta = {}
                    if dt:
                        delta["reasoning_content"] = dt
                    if da:
                        delta["content"] = da
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                final_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                if include_usage:
                    final_chunk["usage"] = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": comp_toks,
                        "total_tokens": len(prompt_ids) + comp_toks,
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                    }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                gen_req.cancel_ev.set()

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    # ---- Anthropic /v1/messages ----
    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        assert engine_srv is not None
        body = await request.json()
        raw_msgs = body.get("messages")
        if not raw_msgs:
            raise HTTPException(status_code=400, detail="messages is required")

        msgs: List[Dict[str, Any]] = []
        sys_prompt = body.get("system")
        if sys_prompt:
            if isinstance(sys_prompt, list):
                sys_prompt = "\n".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
            msgs.append({"role": "system", "content": sys_prompt})
        msgs.extend(raw_msgs)

        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or 2048)
        temp = body.get("temperature")
        temperature = 1.0 if temp is None else float(temp)
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        min_p = float(body.get("min_p", 0.005 if temperature > 1e-6 else 0.0))
        seed = int(body.get("seed") if body.get("seed") is not None else (int(time.time_ns()) & 0x7FFFFFFF))
        stops = list(body.get("stop_sequences") or [])

        # Map Anthropic thinking / reasoning_effort cleanly
        reasoning_effort = body.get("reasoning_effort") or "high"
        thinking_cfg = body.get("thinking")
        if isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled":
            reasoning_effort = "low"

        prompt_ids = engine_srv.encode_messages(msgs, reasoning_effort=reasoning_effort)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        model_name = body.get("model") or MODEL_ID

        gen_req = GenRequest(
            req_id=msg_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            stop_seqs=stops,
            loop=loop,
            out_q=q,
        )
        engine_srv.submit(gen_req)

        if not stream:
            dec = IncrementalThinkDecoder(engine_srv.tokenizer)
            comp_toks = 0
            stop_reason = "end_turn"
            while True:
                item = await q.get()
                if item[0] == "toks":
                    comp_toks += len(item[1])
                    dec.feed_batch(item[1])
                    if stops and _check_stop(dec.ans_text, stops):
                        gen_req.cancel_ev.set()
                        stop_reason = "stop_sequence"
                        break
                elif item[0] == "tok":
                    comp_toks += 1
                    dec.feed(item[1])
                    if stops and _check_stop(dec.ans_text, stops):
                        gen_req.cancel_ev.set()
                        stop_reason = "stop_sequence"
                        break
                else:
                    stop_reason = "max_tokens" if item[1] == "length" else "end_turn"
                    break
            dec.flush()
            blocks = []
            if dec.think_text:
                blocks.append({"type": "thinking", "thinking": dec.think_text})
            blocks.append({"type": "text", "text": dec.ans_text})
            return JSONResponse(
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": len(prompt_ids),
                        "output_tokens": comp_toks,
                    },
                }
            )

        async def anth_sse():
            dec = IncrementalThinkDecoder(engine_srv.tokenizer)
            comp_toks = 0
            stop_reason = "end_turn"
            cur_block_idx = -1
            cur_block_type: Optional[str] = None

            def ev(name: str, data: Dict[str, Any]) -> str:
                return f"event: {name}\ndata: {json.dumps(data)}\n\n"

            try:
                yield ev(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": model_name,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                        },
                    },
                )
                while True:
                    item = await q.get()
                    if item[0] == "toks" or item[0] == "tok":
                        if item[0] == "toks":
                            comp_toks += len(item[1])
                            dt, da = dec.feed_batch(item[1])
                        else:
                            comp_toks += 1
                            dt, da = dec.feed(item[1])
                        if dt:
                            if cur_block_type != "thinking":
                                if cur_block_type is not None:
                                    yield ev("content_block_stop", {"type": "content_block_stop", "index": cur_block_idx})
                                cur_block_idx += 1
                                cur_block_type = "thinking"
                                yield ev(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": cur_block_idx, "content_block": {"type": "thinking", "thinking": ""}},
                                )
                            yield ev(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": cur_block_idx, "delta": {"type": "thinking_delta", "thinking": dt}},
                            )
                        if da:
                            if cur_block_type != "text":
                                if cur_block_type is not None:
                                    yield ev("content_block_stop", {"type": "content_block_stop", "index": cur_block_idx})
                                cur_block_idx += 1
                                cur_block_type = "text"
                                yield ev(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": cur_block_idx, "content_block": {"type": "text", "text": ""}},
                                )
                            yield ev(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": cur_block_idx, "delta": {"type": "text_delta", "text": da}},
                            )
                        if stops and _check_stop(dec.ans_text, stops):
                            gen_req.cancel_ev.set()
                            stop_reason = "stop_sequence"
                            break
                    else:
                        stop_reason = "max_tokens" if item[1] == "length" else "end_turn"
                        break

                dt, da = dec.flush()
                if dt and cur_block_type == "thinking":
                    yield ev("content_block_delta", {"type": "content_block_delta", "index": cur_block_idx, "delta": {"type": "thinking_delta", "thinking": dt}})
                if da:
                    if cur_block_type != "text":
                        if cur_block_type is not None:
                            yield ev("content_block_stop", {"type": "content_block_stop", "index": cur_block_idx})
                        cur_block_idx += 1
                        cur_block_type = "text"
                        yield ev("content_block_start", {"type": "content_block_start", "index": cur_block_idx, "content_block": {"type": "text", "text": ""}})
                    yield ev("content_block_delta", {"type": "content_block_delta", "index": cur_block_idx, "delta": {"type": "text_delta", "text": da}})

                if cur_block_type is not None:
                    yield ev("content_block_stop", {"type": "content_block_stop", "index": cur_block_idx})
                yield ev(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {"output_tokens": comp_toks},
                    },
                )
                yield ev("message_stop", {"type": "message_stop"})
            finally:
                gen_req.cancel_ev.set()

        return StreamingResponse(anth_sse(), media_type="text/event-stream")

    return app


def parse_args() -> argparse.Namespace:
    default_model_dir = (
        os.environ.get("NEMOCHONK_MODEL_DIR")
        or os.environ.get("MODEL_DIR")
        or os.path.expanduser("~/models/mistralai/NemoChonk-Nano-95B-A7B-Preview")
    )
    p = argparse.ArgumentParser(description="nemochonk-metal bare-metal Metal 4.1 FastAPI inference server")
    p.add_argument(
        "--model-dir",
        default=default_model_dir,
        help="Path to model weights directory (env: MODEL_DIR or NEMOCHONK_MODEL_DIR)",
    )
    p.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0, env: HOST)")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8112")), help="Bind port (default: 8112, env: PORT)")
    p.add_argument("--slots", type=int, default=int(os.environ.get("NEMOCHONK_SLOTS", "4")), help="Number of concurrent KV/GDP slots (default: 4)")
    p.add_argument("--max-ctx", type=int, default=int(os.environ.get("MAX_CTX", "1048576")), help="Max context length per slot (default: 1048576, env: MAX_CTX)")
    p.add_argument("--mtp-depth", type=int, default=int(os.environ.get("NEMOCHONK_MTP_DEPTH", "3")), help="Base MTP speculative depth (default: 3)")
    p.add_argument("--batch-k", type=int, default=int(os.environ.get("NEMOCHONK_BATCH_K", "-1")),
                   help="0=Batched AR, 1..3=Batched K-step MTP (B=(K+1)*n_slots), -1=Adaptive Bayes-optimal K*")
    p.add_argument("--q4-head", action=argparse.BooleanOptionalAction, default=True, help="Use SLC-resident Q4 draft LM head (default: enabled)")
    p.add_argument("--pld", action=argparse.BooleanOptionalAction, default=True, help="Enable zero-cost Prompt Lookup Decoding (default: enabled)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
