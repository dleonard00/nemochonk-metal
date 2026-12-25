#!/usr/bin/env python3
"""Lightweight prompt-only official mistral-common Tekken sidecar for nemochonk-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL on the hot decode path).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
Move 37 R9: 2-Level Exact Message LRU + Lossless \n\n Prefix BPE LRU + Compact JSON.
"""
from collections import OrderedDict
import json
import os
import sys

from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def _extract_text(content) -> str:
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", ""))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return str(content) if content is not None else ""


def main():
    model_dir = sys.argv[1]
    tok = MistralTokenizer.from_file(os.path.join(model_dir, "tekken.json"))
    inner = tok.instruct_tokenizer.tokenizer

    # Precompute exact single-user chat template wrappers per reasoning_effort (verified 100% bit-exact!)
    sentinel = "XYZ_NEMOCHONK_SENTINEL_987654"
    sent_ids = list(inner.encode(sentinel, bos=False, eos=False))
    wrappers = {}
    for eff in ("low", "high", "max"):
        full = list(tok.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=sentinel)], reasoning_effort=eff)
        ).tokens)
        pos = -1
        for i in range(len(full) - len(sent_ids) + 1):
            if full[i : i + len(sent_ids)] == sent_ids:
                pos = i
                break
        if pos >= 0:
            wrappers[eff] = (full[:pos], full[pos + len(sent_ids) :])

    exact_lru = OrderedDict()   # (endpoint, eff, canonical_key) -> list[int]
    prefix_lru = OrderedDict()  # prefix_str (ending in "\n\n") -> list[int]
    EXACT_CAP = 128
    PREFIX_CAP = 16
    MAX_EXACT_TOKS = 1_500_000  # Bound per-worker cache (~16 MiB) so 8 workers never leak GiBs on 1M prompts
    MAX_PREFIX_TOKS = 1_500_000
    exact_toks_total = 0
    prefix_toks_total = 0

    def exact_put(key, val):
        nonlocal exact_toks_total
        if len(val) > MAX_EXACT_TOKS:
            return
        old = exact_lru.pop(key, None)
        if old is not None:
            exact_toks_total -= len(old)
        exact_lru[key] = val
        exact_toks_total += len(val)
        while len(exact_lru) > EXACT_CAP or (exact_toks_total > MAX_EXACT_TOKS and len(exact_lru) > 1):
            _, ev = exact_lru.popitem(last=False)
            exact_toks_total -= len(ev)

    def prefix_put(key, val):
        nonlocal prefix_toks_total
        if len(val) > MAX_PREFIX_TOKS:
            return
        old = prefix_lru.pop(key, None)
        if old is not None:
            prefix_toks_total -= len(old)
        prefix_lru[key] = val
        prefix_toks_total += len(val)
        while len(prefix_lru) > PREFIX_CAP or (prefix_toks_total > MAX_PREFIX_TOKS and len(prefix_lru) > 1):
            _, ev = prefix_lru.popitem(last=False)
            prefix_toks_total -= len(ev)

    def encode_single_user_fast(txt: str, eff: str):
        w = wrappers.get(eff)
        if w is not None and len(txt) >= 2000:
            split_idx = txt.rfind("\n\n")
            if split_idx >= 1500:
                pfx = txt[: split_idx + 2]
                sfx = txt[split_idx + 2 :]
                pids = prefix_lru.get(pfx)
                if pids is not None:
                    prefix_lru.move_to_end(pfx)
                else:
                    pids = list(inner.encode(pfx, bos=False, eos=False))
                    prefix_put(pfx, pids)
                sids = list(inner.encode(sfx, bos=False, eos=False)) if sfx else []
                return w[0] + pids + sids + w[1]
        req = ChatCompletionRequest(messages=[UserMessage(content=txt)], reasoning_effort=eff)
        return list(tok.encode_chat_completion(req).tokens)

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")

            temp = body.get("temperature")
            temperature = 1.0 if temp is None else float(temp)
            top_p = float(body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0)
            top_k = int(body.get("top_k", 0) if body.get("top_k") is not None else 0)
            if body.get("min_p") is not None:
                min_p = float(body["min_p"])
            else:
                min_p = 0.005 if temperature > 1e-6 else 0.0

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                pstr = str(prompt)
                ckey = ("completions", "", pstr)
                ids = exact_lru.get(ckey)
                if ids is not None:
                    exact_lru.move_to_end(ckey)
                else:
                    ids = list(inner.encode(pstr, bos=True, eos=False))
                    exact_put(ckey, ids)
                stop_raw = body.get("stop") or []
            else:
                messages = list(body.get("messages") or [])
                if not messages:
                    raise ValueError("messages is required")

                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_prompt = "\n".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        messages = [{"role": "system", "content": str(sys_prompt)}] + messages
                    reasoning_effort = body.get("reasoning_effort") or "high"
                    thinking_cfg = body.get("thinking")
                    if isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled":
                        reasoning_effort = "low"
                    stop_raw = body.get("stop_sequences") or []
                else:
                    reasoning_effort = (
                        body.get("reasoning_effort")
                        or (body.get("extra_body") or {}).get("reasoning_effort")
                        or (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
                        or "high"
                    )
                    thinking_cfg = body.get("thinking")
                    if isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled":
                        reasoning_effort = "low"
                    ctk = body.get("chat_template_kwargs")
                    if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
                        reasoning_effort = "low"
                    stop_raw = body.get("stop") or []

                eff = str(reasoning_effort).lower()
                if eff in ("none", "off", "false", "disabled", "minimal"):
                    eff = "low"
                elif eff == "xhigh":
                    eff = "max"
                elif eff not in ("low", "high", "max"):
                    eff = "high"

                raw_tools = body.get("tools") or None
                raw_tool_choice = body.get("tool_choice")
                has_tool_fields = bool(raw_tools) or any(
                    m.get("role") == "tool" or m.get("tool_calls") for m in messages
                )

                if not has_tool_fields:
                    norm_msgs = tuple((m.get("role", "user"), _extract_text(m.get("content", ""))) for m in messages)
                    ckey = ("chat", eff, norm_msgs)
                else:
                    ckey = (
                        "chat_tools",
                        eff,
                        json.dumps(messages, sort_keys=True, separators=(",", ":")),
                        json.dumps(raw_tools, sort_keys=True, separators=(",", ":")),
                        json.dumps(raw_tool_choice, sort_keys=True, separators=(",", ":")),
                    )
                ids = exact_lru.get(ckey)
                if ids is not None:
                    exact_lru.move_to_end(ckey)
                else:
                    if not has_tool_fields and len(messages) == 1 and messages[0].get("role", "user") == "user":
                        ids = encode_single_user_fast(_extract_text(messages[0].get("content", "")), eff)
                    else:
                        mc_msgs = []
                        for m in messages:
                            role = m.get("role", "user")
                            txt = _extract_text(m.get("content", ""))
                            if role == "system":
                                mc_msgs.append(SystemMessage(content=txt))
                            elif role == "assistant":
                                tcs_in = m.get("tool_calls")
                                if isinstance(tcs_in, list) and tcs_in:
                                    mc_tcs = []
                                    for tc in tcs_in:
                                        if not isinstance(tc, dict):
                                            continue
                                        fn = tc.get("function") or {}
                                        args = fn.get("arguments", "{}")
                                        if not isinstance(args, str):
                                            args = json.dumps(args, separators=(",", ":"))
                                        tc_kwargs = {
                                            "function": FunctionCall(
                                                name=str(fn.get("name") or ""),
                                                arguments=args,
                                            )
                                        }
                                        if tc.get("id"):
                                            tc_kwargs["id"] = str(tc["id"])
                                        mc_tcs.append(ToolCall(**tc_kwargs))
                                    mc_msgs.append(AssistantMessage(content=txt if txt else None, tool_calls=mc_tcs))
                                else:
                                    mc_msgs.append(AssistantMessage(content=txt))
                            elif role == "tool":
                                tm_kwargs = {"content": txt}
                                if m.get("tool_call_id") is not None:
                                    tm_kwargs["tool_call_id"] = str(m["tool_call_id"])
                                if m.get("name") is not None:
                                    tm_kwargs["name"] = str(m["name"])
                                mc_msgs.append(ToolMessage(**tm_kwargs))
                            else:
                                mc_msgs.append(UserMessage(content=txt))

                        mc_tools = None
                        if isinstance(raw_tools, list) and raw_tools:
                            mc_tools = []
                            for t in raw_tools:
                                if not isinstance(t, dict):
                                    continue
                                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                                params = fn.get("parameters") if "parameters" in fn else fn.get("input_schema", {})
                                mc_tools.append(
                                    Tool(
                                        function=Function(
                                            name=str(fn.get("name") or ""),
                                            description=str(fn.get("description") or ""),
                                            parameters=params if isinstance(params, dict) else {},
                                        )
                                    )
                                )
                        req_kwargs = {"messages": mc_msgs, "reasoning_effort": eff}
                        if mc_tools:
                            req_kwargs["tools"] = mc_tools
                        if isinstance(raw_tool_choice, str):
                            tc_val = "any" if raw_tool_choice == "required" else raw_tool_choice
                            if tc_val in ("auto", "none", "any"):
                                req_kwargs["tool_choice"] = tc_val
                        req = ChatCompletionRequest(**req_kwargs)
                        ids = list(tok.encode_chat_completion(req).tokens)
                    exact_put(ckey, ids)

            if isinstance(stop_raw, str):
                stops = [stop_raw]
            elif isinstance(stop_raw, list):
                stops = [str(x) for x in stop_raw if x]
            else:
                stops = []

            max_toks = int(
                body.get("max_completion_tokens")
                or body.get("max_tokens")
                or 2048
            )
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

            out = {
                "ids": ids,
                "stream": bool(body.get("stream", False)),
                "include_usage": include_usage,
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "seed": body.get("seed"),
                "stop": stops,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}, separators=(",", ":")) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
