"""Model clients. AstraClient calls the OpenAI Responses API; MockClient fakes answers from
ground truth (with injected errors) so the whole pipeline can be dry-run without an API key.

Every request and response is written to <run>/log/ so the run can be audited.
Images are logged as file paths, not base64.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from .imgutil import ensure_dir, png_data_url
from PIL import Image

# USD per 1M tokens (input, output), from the launch coverage; override with --price.
DEFAULT_PRICE = (8.0, 40.0)


class Part:
    """A prompt part: text, or an image file."""

    def __init__(self, text: str | None = None, image: Path | None = None, max_side: int | None = None):
        self.text, self.image, self.max_side = text, image, max_side

    def api(self) -> dict:
        if self.text is not None:
            return {"type": "input_text", "text": self.text}
        assert self.image is not None
        return {"type": "input_image", "detail": "high",
                "image_url": png_data_url(Image.open(self.image).convert("RGB"), self.max_side)}

    def log(self) -> dict:
        return {"text": self.text} if self.text is not None else {"image": str(self.image)}


class BudgetExceeded(RuntimeError):
    pass


class BaseClient:
    def __init__(self, log_dir: Path, budget_usd: float | None = None,
                 price: tuple[float, float] = DEFAULT_PRICE, verbose: bool = False):
        self.log_dir = ensure_dir(log_dir)
        self.n = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "seconds": 0.0, "cost_usd": 0.0}
        self.budget, self.price, self.verbose = budget_usd, price, verbose

    def cost(self, usage: dict) -> float:
        # Cached input is billed lower by OpenAI; we charge it at the full rate to stay conservative.
        return (int(usage.get("input_tokens", 0) or 0) / 1e6 * self.price[0]
                + int(usage.get("output_tokens", 0) or 0) / 1e6 * self.price[1])

    def _log(self, stage: str, kind: str, obj: Any):
        (self.log_dir / f"{self.n:03d}_{stage}_{kind}.json").write_text(json.dumps(obj, indent=1, default=str))

    def ask(self, stage: str, instructions: str, parts: list[Part], previous_id: str | None = None) -> tuple[str, str | None]:
        if self.budget is not None and self.usage["cost_usd"] >= self.budget:
            raise BudgetExceeded(f"budget ${self.budget:.2f} reached (spent ${self.usage['cost_usd']:.2f}); "
                                 f"not starting call '{stage}'")
        self.n += 1
        self._log(stage, "request", {"instructions": instructions, "previous_response_id": previous_id,
                                     "parts": [p.log() for p in parts]})
        t0 = time.time()
        text, rid, usage, raw, status = self._call(stage, instructions, parts, previous_id)
        dt = time.time() - t0
        c = self.cost(usage)
        if int(usage.get("input_tokens", 0) or 0) > 272_000:
            # Published pricing covers prompts under 272K tokens; above that the real rate is higher.
            self.usage["over_272k_calls"] = self.usage.get("over_272k_calls", 0) + 1
            print(f"WARNING: call '{stage}' used {usage['input_tokens']:,} input tokens (>272K): "
                  "real cost is higher than shown - check the OpenAI usage dashboard", flush=True)
        self.usage["calls"] += 1
        self.usage["seconds"] += dt
        self.usage["cost_usd"] = round(self.usage["cost_usd"] + c, 4)
        for k in ("input_tokens", "output_tokens"):
            self.usage[k] += int(usage.get(k, 0) or 0)
        self._log(stage, "response", {"seconds": round(dt, 1), "response_id": rid, "status": status,
                                      "usage": usage, "cost_usd": round(c, 4), "output_text": text, "raw": raw})
        (self.log_dir / "spend.json").write_text(json.dumps(self.usage, indent=1))
        if self.verbose:
            print(f"[{self.n:02d} {stage}] {status} {dt:.0f}s  in {usage.get('input_tokens', 0):,} "
                  f"out {usage.get('output_tokens', 0):,} tok  ${c:.3f}  (total ${self.usage['cost_usd']:.3f}"
                  + (f" of ${self.budget:.2f})" if self.budget is not None else ")"), flush=True)
        if status != "completed":
            raise RuntimeError(f"call '{stage}' ended with status {status} (see log/{self.n:03d}_{stage}_response.json)")
        return text, rid

    def _call(self, stage, instructions, parts, previous_id) -> tuple[str, str | None, dict, Any, str]:
        raise NotImplementedError


class AstraClient(BaseClient):
    def __init__(self, log_dir: Path, model: str = "gpt-6.3-astra", background: bool = False,
                 extra: dict | None = None, timeout: float = 3600, budget_usd: float | None = None,
                 price: tuple[float, float] = DEFAULT_PRICE, max_output_tokens: int | None = None):
        super().__init__(log_dir, budget_usd, price, verbose=True)
        self.max_output_tokens = max_output_tokens
        from openai import OpenAI  # imported lazily so mock runs need no key
        self.client = OpenAI(timeout=timeout)
        self.model, self.background, self.extra = model, background, extra or {}

    def _call(self, stage, instructions, parts, previous_id):
        kwargs: dict[str, Any] = dict(model=self.model, instructions=instructions,
                                      input=[{"role": "user", "content": [p.api() for p in parts]}],
                                      **self.extra)
        if previous_id:
            kwargs["previous_response_id"] = previous_id
        if self.max_output_tokens:
            kwargs["max_output_tokens"] = self.max_output_tokens  # caps reasoning + answer per call
        if self.background:
            kwargs["background"] = True
        resp = self.client.responses.create(**kwargs)
        while getattr(resp, "status", "completed") in ("queued", "in_progress"):
            time.sleep(15)
            resp = self.client.responses.retrieve(resp.id)
        status = getattr(resp, "status", None) or "completed"
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
        return resp.output_text, resp.id, usage, resp.model_dump(), status


class MockClient(BaseClient):
    """Answers from ground truth with controllable error. FOR PIPELINE TESTING ONLY:
    results from a mock run say nothing about any real model."""

    def __init__(self, log_dir: Path, truth_map: dict[str, dict], pages_truth: dict,
                 error_rate: float = 0.15, seed: int = 0):
        super().__init__(log_dir)
        self.tm, self.pt, self.err = truth_map, pages_truth, error_rate
        self.rng = random.Random(seed)
        self.round = 0
        self.visible: set[str] = set()

    def set_visible(self, ids: list[str]):
        self.visible = set(ids)

    def _layout(self) -> dict:
        err = self.err / (2 ** self.round)  # each refinement round halves the error
        self.round += 1
        pages: dict[str, list[dict]] = {}
        for fid in sorted(self.visible):
            t = self.tm.get(fid)
            if not t:
                continue
            pages.setdefault(t["page"], []).append({"id": fid, "row": t["row"], "col": t["col"], "rot": t["rot"]})
        for pl in pages.values():
            n_bad = int(len(pl) * err)
            for _ in range(n_bad // 2):  # swap pairs of positions
                a, b = self.rng.sample(pl, 2)
                a["row"], b["row"], a["col"], b["col"] = b["row"], a["row"], b["col"], a["col"]
            for p in self.rng.sample(pl, n_bad - n_bad // 2):
                p["rot"] = (p["rot"] + 180) % 360
        out = []
        for i, (pid, pl) in enumerate(sorted(pages.items())):
            g = next(self.tm[p["id"]]["grid"] for p in pl)
            out.append({"page_id": chr(65 + i), "description": f"mock page ({pid})",
                        "rows": g[0], "cols": g[1], "placements": pl})
        return {"pages": out, "unplaced": [], "notes": "MOCK"}

    def _transcribe(self, cite: bool) -> dict:
        out = []
        for i, page in enumerate(self.pt["pages"]):
            frs = [(fid, t) for fid, t in self.tm.items() if t["page"] == page["id"] and fid in self.visible]
            lines = []
            for ln in page["lines"]:
                text = list(ln["text"])
                for _ in range(max(0, int(len(text) * self.err * 0.2))):  # character noise
                    j = self.rng.randrange(len(text))
                    text[j] = self.rng.choice("aeinorst ")
                cites = []
                if cite and frs:
                    cw, ch = frs[0][1]["particle_px"]
                    x0, y0, x1, y1 = ln["bbox"]
                    cites = sorted(fid for fid, t in frs
                                   if t["row"] * ch < y1 and (t["row"] + 1) * ch > y0
                                   and t["col"] * cw < x1 and (t["col"] + 1) * cw > x0)
                lines.append({"text": "".join(text), "fragments": cites})
            if i == 0:  # one fabricated, uncited line to exercise the confabulation checks
                lines.append({"text": "Signed in the presence of Inspector Halloway.", "fragments": []})
            out.append({"page_id": chr(65 + i), "lines": lines})
        return {"pages": out}

    def _call(self, stage, instructions, parts, previous_id):
        if stage.startswith("layout") or stage.startswith("refine"):
            obj = self._layout()
        elif stage == "transcribe":
            obj = self._transcribe(cite=True)
        elif stage == "raw":
            obj = self._transcribe(cite=False)
        else:
            raise ValueError(stage)
        text = "```json\n" + json.dumps(obj) + "\n```"
        approx_in = sum(len(p.text or "") // 4 + (1500 if p.image else 0) for p in parts)
        return text, f"mock_{self.n}", {"input_tokens": approx_in, "output_tokens": len(text) // 4}, None, "completed"
