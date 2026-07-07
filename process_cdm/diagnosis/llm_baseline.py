"""P0-3 LLM direct-prediction baseline: few-shot next-step success forecasts.

The LLM sees the task type, the trajectory prefix (previous steps with
their observed outcomes — the same history the GRU consumes) and the
current step, and outputs P(success) as a number. No fitted parameters:
the "training set" only supplies few-shot exemplars, so it is the pure
"ask a strong prior" comparison point (execution doc v2, P0-3).

Design constraints:
- pluggable ``complete_fn(prompt) -> str`` so tests run on a stub and the
  provider can be swapped (any OpenAI-compatible endpoint via env vars);
- disk cache keyed by (model, prompt) hash — reruns and V1/V2/V3 overlap
  never re-bill;
- malformed replies fall back to the population success rate rather than
  crashing an 8k-step evaluation.

On synthetic worlds the step text is template junk, so this baseline is
only meaningful on real trajectories (P1-2); the wiring exists now so the
pilot can include it the day real data lands.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .baselines import BaselinePredictor
from .dataset import ModelArrays

_FLOAT_RE = re.compile(r"(?<!\d)(?:0?\.\d+|[01](?:\.\d+)?)")


def default_complete_fn(model: str, temperature: float = 0.0,
                        timeout: float = 60.0) -> Callable[[str], str]:
    """Chat completion against an OpenAI-compatible endpoint from env vars."""
    base = (os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or "https://api.openai.com/v1").rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "")

    def complete(prompt: str) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": 8,
        }
        req = urllib.request.Request(
            base + "/chat/completions", data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    return complete


class LLMDirectPredictor(BaselinePredictor):
    """Few-shot LLM P(success) forecasts for each step; see module docstring."""

    name = "llm_direct"

    def __init__(self, complete_fn: Callable[[str], str] | None = None,
                 model: str = "gpt-4o-mini",
                 cache_dir: str | os.PathLike = "results/.llm_cache",
                 n_fewshot: int = 6, history_window: int = 5,
                 max_workers: int = 8, seed: int = 0):
        self.model = model
        self.complete_fn = complete_fn
        self.cache_dir = Path(cache_dir)
        self.n_fewshot = n_fewshot
        self.history_window = history_window
        self.max_workers = max_workers
        self.seed = seed

    # ------------------------------------------------------------------ fit
    def fit(self, arrays: ModelArrays, train_idx: np.ndarray) -> "LLMDirectPredictor":
        if arrays.step_text is None:
            raise ValueError("LLMDirectPredictor needs ModelArrays.step_text")
        train_idx = np.asarray(train_idx)
        self._train_set = set(train_idx.tolist())
        self.pop_rate_ = float(arrays.y[train_idx].mean()) if len(train_idx) else 0.5

        # balanced few-shot exemplars from the training rows
        rng = np.random.default_rng(self.seed)
        ok = train_idx[arrays.y[train_idx] == 1.0]
        bad = train_idx[arrays.y[train_idx] == 0.0]
        half = self.n_fewshot // 2
        picks = np.concatenate([
            rng.choice(ok, size=min(half, len(ok)), replace=False) if len(ok) else [],
            rng.choice(bad, size=min(self.n_fewshot - half, len(bad)),
                       replace=False) if len(bad) else [],
        ]).astype(np.int64)
        self._fewshot = "\n\n".join(
            self._describe_step(arrays, int(r), include_history=False)
            + f"\nP(success) = {arrays.y[r]:.1f}" for r in picks)
        return self

    # -------------------------------------------------------------- prompts
    def _describe_step(self, arrays: ModelArrays, r: int,
                       include_history: bool = True) -> str:
        skills = [arrays.skill_keys[k] for k in np.where(arrays.q[r] > 0)[0]]
        zdesc = ", ".join(f"{k}={arrays.z[r][i]:.2f}"
                          for i, k in enumerate(arrays.z_keys))
        lines = []
        if include_history:
            ti = arrays.traj_idx[r]
            same = np.where((arrays.traj_idx == ti)
                            & (arrays.step_index < arrays.step_index[r]))[0]
            same = same[np.argsort(arrays.step_index[same])][-self.history_window:]
            if len(same):
                lines.append("Previous steps in this trajectory:")
                for s in same:
                    out = "SUCCEEDED" if arrays.y[s] == 1.0 else "FAILED"
                    lines.append(f"  - {arrays.step_text[s]} -> {out}")
        lines += [
            f"Task type: {arrays.task_types[arrays.task_type_idx[r]]}",
            f"Current step (index {arrays.step_index[r]}): {arrays.step_text[r]}",
            f"Skills required: {', '.join(skills)}",
            f"Environment: {zdesc}",
            f"Previous step failed: {'yes' if arrays.prev_fail[r] else 'no'}",
        ]
        return "\n".join(lines)

    def _prompt(self, arrays: ModelArrays, r: int) -> str:
        return (
            "You estimate whether an LLM agent's next step in a task "
            "trajectory will succeed. Reply with ONLY a probability in "
            "[0, 1], e.g. 0.73.\n\nExamples:\n\n"
            f"{self._fewshot}\n\nNow estimate:\n\n"
            f"{self._describe_step(arrays, r)}\nP(success) ="
        )

    # -------------------------------------------------------------- predict
    def _cache_path(self, prompt: str) -> Path:
        h = hashlib.sha1((self.model + "\x00" + prompt).encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def _parse(self, reply: str) -> float | None:
        m = _FLOAT_RE.search(reply)
        if m is None:
            return None
        return float(np.clip(float(m.group()), 0.0, 1.0))

    def predict_proba(self, arrays: ModelArrays, idx: np.ndarray) -> np.ndarray:
        complete = self.complete_fn or default_complete_fn(self.model)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        idx = np.asarray(idx)
        prompts = [self._prompt(arrays, int(r)) for r in idx]

        def one(prompt: str) -> float:
            path = self._cache_path(prompt)
            if path.exists():
                reply = json.loads(path.read_text())["reply"]
            else:
                reply = complete(prompt)
                path.write_text(json.dumps({"reply": reply}))
            p = self._parse(reply)
            return self.pop_rate_ if p is None else p

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            return np.asarray(list(ex.map(one, prompts)))
