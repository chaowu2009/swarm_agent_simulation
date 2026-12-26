"""Talks to the language model: Ollama on this computer, OpenAI, or a service that copies OpenAI's older format."""
import http.client
import json
import os
import socket
import time
import urllib.parse


class LLMUnavailable(Exception):
    pass


DEFAULTS = {"ollama": ("http://localhost:11434", "gpt-oss:20b"), "openai": ("https://api.openai.com/v1", "gpt-6-luna")}


class LLM:
    """LLM_API picks the service: "openai" (the default) is OpenAI's hosted API, "ollama" runs on your computer.

    With "openai" and another LLM_URL, the older chat completions format is used, which most other services copy.
    """

    def __init__(self, base=None, model=None, api=None, key=None, think=None, num_ctx=None, temperature=None, timeout=None):
        env = lambda k: (os.environ.get(k) or "").strip()
        self.api = (api or env("LLM_API") or "openai").lower()
        if self.api not in DEFAULTS:
            raise SystemExit(f'LLM_API must be "ollama" or "openai", not "{self.api}"')
        url, name = DEFAULTS[self.api]
        self.base = (base or env("LLM_URL") or (env("OLLAMA_URL") if self.api == "ollama" else "") or url).rstrip("/")
        self.model = model or env("LLM_MODEL") or name
        own = urllib.parse.urlsplit(self.base).hostname == "api.openai.com"
        if self.api == "openai" and not own:
            self.api = "compatible"
        # OPENAI_API_KEY is only ever sent to OpenAI itself.
        self.key = "" if self.api == "ollama" else key or env("LLM_API_KEY") or (env("OPENAI_API_KEY") if own else "")
        self.think = think if think is not None else env("LLM_THINK") or ("low" if self.api == "openai" or "gpt-oss" in self.model else "")
        self.num_ctx = int(num_ctx or env("LLM_NUM_CTX") or 8192)
        self.temperature = float(temperature if temperature is not None else env("LLM_TEMPERATURE") or 0.2)
        self.conn, self.cancelled = None, False
        self.timeout = float(timeout or env("LLM_TIMEOUT") or (600 if self.api == "ollama" else 120))

    def cancel(self):
        """Drop the call in progress. Ollama stops working on it as soon as the connection closes."""
        self.cancelled = True
        sock = getattr(self.conn, "sock", None)
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _post(self, path, body, on_text=None):
        if self.cancelled:
            raise LLMUnavailable("cancelled")
        head = {"Content-Type": "application/json"}
        if self.key:
            head["Authorization"] = "Bearer " + self.key
        try:
            u = urllib.parse.urlsplit(self.base)
            kind = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            self.conn = kind(u.netloc, timeout=self.timeout)
            try:
                self.conn.request("POST", u.path + path, json.dumps(body).encode(), head)
                r = self.conn.getresponse()
                if r.status != 200:
                    raise LLMUnavailable(self._explain(r.status, r.read().decode(errors="replace")))
                return self._read_stream(r, on_text) if body.get("stream") else json.load(r)
            finally:
                self.conn.close()
        except (OSError, ValueError, http.client.HTTPException, AttributeError) as e:
            raise LLMUnavailable("cancelled" if self.cancelled else f"cannot reach {self.model} at {self.base}: {e}")

    def _explain(self, status, text):
        if status == 401:                               # do not repeat the reply: it can contain part of the key
            return f"{self.base} did not accept the API key. Check LLM_API_KEY in .env, then restart"
        try:
            err = json.loads(text)["error"]
            text = err["message"] if isinstance(err, dict) else err
        except (ValueError, KeyError, TypeError):
            pass
        return f"{self.model} at {self.base}: HTTP {status} {str(text)[:300]}"

    @staticmethod
    def _read_stream(r, on_text):
        """Join Ollama's streamed pieces into one reply, passing text on as it is written."""
        msg, last = {"role": "assistant", "content": ""}, {}
        for raw in r:
            last = json.loads(raw)
            if "error" in last:
                raise ValueError(last["error"])
            piece = last.get("message") or {}
            for k in ("content", "thinking"):
                if piece.get(k):
                    msg[k] = msg.get(k, "") + piece[k]
                    if on_text:
                        on_text(piece[k])
            if piece.get("tool_calls"):
                msg.setdefault("tool_calls", []).extend(piece["tool_calls"])
        if not last.get("done"):
            raise ValueError("the reply stopped early")
        return {**last, "message": msg}

    def chat(self, messages, tools, seed=0, on_text=None):
        """Returns (assistant message, [(tool name, arguments)], stats)."""
        t0 = time.time()
        if self.api == "ollama":
            body = {"model": self.model, "messages": messages, "tools": tools, "stream": True, "keep_alive": "2h",
                    "options": {"num_ctx": self.num_ctx, "temperature": self.temperature, "seed": seed, "num_predict": 1200}}
            if self.think:
                body["think"] = self.think
            r = self._post("/api/chat", body, on_text)
            msg, tokens = r.get("message") or {}, r.get("eval_count", 0)
            ns = lambda k: (r.get(k) or 0) / 1e9
            timing = (f"loading {ns('load_duration'):.1f} s, reading the {r.get('prompt_eval_count', 0)}-token prompt {ns('prompt_eval_duration'):.1f} s, "
                      f"writing {tokens} tokens {ns('eval_duration'):.1f} s ({tokens / max(ns('eval_duration'), .01):.1f} tokens/s)")
        elif self.api == "openai":
            return self._responses(messages, tools, t0)
        else:
            body = {"model": self.model, "messages": messages, "tools": tools, "temperature": self.temperature}
            r = self._post("/chat/completions", body)
            try:
                msg = r["choices"][0]["message"]
            except (KeyError, IndexError):
                raise LLMUnavailable(f"unexpected reply from {self.base}")
            tokens = (r.get("usage") or {}).get("completion_tokens", 0)
            timing = f"{tokens} tokens written"
        calls = [(c["function"]["name"], self._arguments(c["function"].get("arguments"))) for c in msg.get("tool_calls") or []]
        return msg, calls, {"seconds": round(time.time() - t0, 2), "tokens": tokens, "timing": timing}

    @staticmethod
    def _arguments(args):
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        return args if isinstance(args, dict) else {}

    def _responses(self, messages, tools, t0):
        """OpenAI's Responses API. Its current models accept tools together with reasoning only here."""
        if not self.key:
            raise LLMUnavailable("LLM_API_KEY is empty. Put your OpenAI API key in .env, then restart")
        items = []
        for m in messages:
            items += m["output"] if m.get("role") == "assistant" else [m]
        body = {"model": self.model, "input": items, "store": False, "include": ["reasoning.encrypted_content"],
                "reasoning": {"effort": self.think}, "max_output_tokens": 4000, "parallel_tool_calls": False,
                "tools": [{"type": "function", "strict": True, **t["function"],
                           "parameters": {**t["function"]["parameters"], "additionalProperties": False}} for t in tools]}
        r = self._post("/responses", body)
        if not isinstance(r.get("output"), list) or r.get("status") == "failed":
            raise LLMUnavailable(f"unexpected reply from {self.base}: {(r.get('error') or {}).get('message', r.get('status'))}")
        out, call = [], None
        for item in r["output"]:                        # keep one tool call: every call sent back needs an answer
            if item.get("type") == "function_call":
                if call:
                    continue
                call = item
            out.append(item)
        if r.get("status") == "incomplete":
            out, call = [], None                        # cut off, so do not act on half an answer
        use = r.get("usage") or {}
        told, wrote = use.get("input_tokens_details") or {}, use.get("output_tokens_details") or {}
        tokens = use.get("output_tokens", 0)
        timing = (f"{use.get('input_tokens', 0)} tokens read ({told.get('cached_tokens', 0)} from cache), "
                  f"{tokens} written ({wrote.get('reasoning_tokens', 0)} of them reasoning)")
        return ({"role": "assistant", "output": out}, [(call["name"], self._arguments(call.get("arguments")))] if call else [],
                {"seconds": round(time.time() - t0, 2), "tokens": tokens, "timing": timing})

    def tool_reply(self, msg, name, text):
        """The follow-up message that tells the model what its tool call did."""
        if self.api == "openai":
            return {"type": "function_call_output", "call_id": next(i["call_id"] for i in msg["output"] if i.get("type") == "function_call"), "output": text}
        if self.api == "ollama":
            return {"role": "tool", "tool_name": name, "content": text}
        return {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": text}
