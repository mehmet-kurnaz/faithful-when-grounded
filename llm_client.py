"""
llm_client.py  --  minimal, cached LLM client
=============================================
Backends
    anthropic  Anthropic Messages API        (pip install anthropic)
    openai     any OpenAI-compatible server  (pip install openai) -- OpenAI,
               vLLM, Ollama (base_url http://localhost:11434/v1), LM Studio ...
    dummy      deterministic stand-in that copies the evidence regions; ONLY
               for testing the pipeline end-to-end without an API.

Every call is cached on disk (sha256 of model + prompts), so re-running a stage
never pays twice and results are reproducible.
"""

import os
import re
import json
import hashlib
import time
import threading

import xai_config as C

_WRITE_LOCK = threading.Lock()
_CHECK_LOCK = threading.Lock()


def extract_json(text):
    """First balanced {...} block in text -> dict (None if not parseable)."""
    if text is None:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None



def _as_text(content):
    """Some servers (e.g. Mistral reasoning models) return message.content as a list of
    chunks such as {"type": "thinking", ...} and {"type": "text", "text": ...}.
    Keep only the answer text, so callers always get a string."""
    if content is None or isinstance(content, str):
        return content or ""
    parts = []
    for c in content:
        t = c.get("type") if isinstance(c, dict) else getattr(c, "type", None)
        if t not in (None, "text"):
            continue                      # skip thinking / reference chunks
        txt = c.get("text") if isinstance(c, dict) else getattr(c, "text", None)
        if isinstance(txt, str):
            parts.append(txt)
    return "".join(parts)

class LLMClient:
    def __init__(self, spec):
        self.spec = spec
        self.name = spec["name"]
        self.backend = spec["backend"]
        self.model = spec.get("model")
        self.cache_path = os.path.join(C.DIRS["llm_cache"], f"{self.name}.jsonl")
        self._cache = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        self._cache[d["key"]] = d["response"]
                    except Exception:
                        pass
        self._client = None
        self._last_call = 0.0

    # -----------------------------------------------------------------
    def _key(self, system, user):
        h = hashlib.sha256()
        h.update(json.dumps([self.backend, self.model, C.LLM_TEMPERATURE, system, user]).encode())
        return h.hexdigest()

    def _init(self):
        if self._client is not None or self.backend == "dummy":
            return
        key_env = self.spec.get("api_key_env")
        api_key = os.environ.get(key_env) if key_env else None
        if self.backend == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
        elif self.backend == "openai":
            from openai import OpenAI
            self._client = OpenAI(base_url=self.spec.get("base_url"), api_key=api_key or "not-needed")
        else:
            raise ValueError(self.backend)

    def _raw_call(self, system, user):
        """One API call with free-tier friendly pacing and retry on rate limits."""
        if self.backend == "dummy":
            return _dummy_response(user)
        self._init()
        gap = float(self.spec.get("min_interval_s", 0) or 0)     # e.g. 2.1 for 30 req/min
        wait = gap - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(8):
            try:
                self._last_call = time.time()
                return self._call_once(system, user)
            except Exception as e:
                msg = str(e).lower()
                limited = "429" in msg or "rate" in msg or "quota" in msg or "overloaded" in msg \
                    or "503" in msg or "resource_exhausted" in msg
                if not limited or attempt == 7:
                    raise
                if "per day" in msg or "daily" in msg or "requests per day" in msg:
                    raise RuntimeError(f"daily quota reached for {self.name}: run again tomorrow "
                                       f"(finished calls are cached)") from e
                sleep = min(120, 5 * 2 ** attempt)
                print(f"   rate-limited ({self.name}), waiting {sleep}s ...")
                time.sleep(sleep)

    def _call_once(self, system, user):
        if self.backend == "anthropic":
            r = self._client.messages.create(
                model=self.model, max_tokens=C.LLM_MAX_TOKENS, temperature=C.LLM_TEMPERATURE,
                system=system, messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        r = self._client.chat.completions.create(
            model=self.model, temperature=C.LLM_TEMPERATURE,
            max_tokens=self.spec.get("max_tokens", C.LLM_MAX_TOKENS),
            extra_body=self.spec.get("extra_body"),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        ch = r.choices[0]
        text = _as_text(ch.message.content)
        if not text and not getattr(self, "_warned_empty", False):
            self._warned_empty = True
            c = ch.message.content
            kinds = [x.get("type") if isinstance(x, dict) else getattr(x, "type", type(x).__name__)
                     for x in c] if isinstance(c, list) else type(c).__name__
            print(f"   !! empty answer from {self.name}: finish_reason={ch.finish_reason}, "
                  f"content parts={kinds} (not cached; raise max_tokens if 'length')")
        return text

    def _check_reachable(self):
        """Fail loudly (once) if the LLM cannot be reached, instead of writing empty files.
        Runs only on the first uncached call, so fully cached runs need no server/key."""
        if getattr(self, "_checked", False) or self.backend == "dummy":
            return
        self._checked = True
        try:
            self._init()
            # through _raw_call, so a rate limit (429) waits and retries instead of aborting
            if not self._raw_call("Answer with JSON.", 'Return {"ok": true}'):
                raise RuntimeError("the model returned an empty answer to a test prompt")
        except Exception as e:
            print(f"\n!! Cannot reach LLM '{self.name}' ({self.backend}, model={self.model}): {e}")
            key = self.spec.get("api_key_env")
            print("   Local model: is `ollama serve` running and was the model pulled "
                  f"(`ollama pull {self.model}`)?" + (f"  API: is {key} set?" if key else ""))
            raise SystemExit(1)

    def ask_json(self, system, user):
        """Returns (parsed_dict_or_None, raw_text). Retries on unparsable output."""
        key = self._key(system, user)
        if key in self._cache:
            raw = self._cache[key]
            return extract_json(raw), raw
        with _CHECK_LOCK:
            self._check_reachable()      # only when a NEW call is really needed
        raw = None
        for attempt in range(C.LLM_MAX_RETRIES + 1):
            u = user if attempt == 0 else user + "\n\nReturn ONLY the JSON object, nothing else."
            raw = self._raw_call(system, u)
            parsed = extract_json(raw)
            if parsed is not None:
                break
        if not raw:                        # never cache an empty answer: retry on next run
            return None, raw or ""
        with _WRITE_LOCK:                  # safe when several threads share one client
            self._cache[key] = raw
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": raw}, ensure_ascii=False) + "\n")
        return extract_json(raw), raw


# ---------------------------------------------------------------------
def _dummy_response(user):
    """Test stand-in: echoes evidence regions if present, else a fixed guess."""
    if "WHICH_CLASS_TASK" in user:              # simulatability judge
        m = re.search(r"CLASS OPTIONS: (.*)", user)
        first = m.group(1).split(" | ")[0].strip() if m else "class 1"
        return json.dumps({"model_prediction": first, "confidence": 0.5})
    regs = re.findall(r'"start": (\d+),\s*"end": (\d+)', user)
    if not regs:
        L = int(re.search(r"SERIES_LENGTH: (\d+)", user).group(1))
        regs = [(str(L // 4), str(L // 2))]
    kr = [{"start": int(s), "end": int(e)} for s, e in regs[:3]]
    claims = [{"region": i, "type": "above_runner_up_prototype"} for i in range(len(kr))]
    return json.dumps({"key_regions": kr, "claims": claims,
                       "explanation": "Dummy explanation that points at the evidence regions."})
