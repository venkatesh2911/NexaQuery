"""
Independent Local Semantic NLI Verification Layer for NexaQuery (Mission 18).

Provides an optional, strictly local-only Natural Language Inference (NLI)
interface (target model: cross-encoder/nli-deberta-v3-small, Apache-2.0) that
compares cited retrieved evidence (premise) against AI-generated factual claims
(hypothesis).

Design guarantees:
- Never downloads model weights or installs packages at runtime.
- Never performs remote/cloud inference or calls paid APIs.
- Never replaces or weakens deterministic NexaQuery Verify checks (citations,
  exact pricing, Spot exclusion, region/entity/lexical checks).
- Falls back cleanly to deterministic-only verification when NLI dependencies
  or local model weights are absent or disabled.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_NLI_ONNX_FILE = "onnx/model_quint8_avx2.onnx"
DEFAULT_NLI_LICENSE = "Apache-2.0"
DEFAULT_NLI_CACHE_DIR = (
    Path(__file__).resolve().parent.parent.parent / ".models" / "nli-deberta-v3-small"
)
DEFAULT_NLI_TIMEOUT_SECONDS = 5.0
DEFAULT_ENTAILMENT_THRESHOLD = 0.65
DEFAULT_CONTRADICTION_THRESHOLD = 0.60


def is_nli_enabled() -> bool:
    return os.environ.get("NEXAQUERY_NLI_ENABLED", "false").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _float_env(name: str, default: float, low: float = 0.0, high: float = 1.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return max(low, min(val, high))


def _softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


@dataclass
class NLIResult:
    label: str  # "entailment" | "contradiction" | "neutral" | "unavailable"
    scores: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    model_name: str = DEFAULT_NLI_MODEL
    backend: str = "unavailable"
    latency_ms: Optional[float] = None
    executed: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseNLIVerifier(ABC):
    """Abstract interface for independent local NLI claim-vs-evidence verification."""

    model_name: str = DEFAULT_NLI_MODEL
    backend_name: str = "base"

    @abstractmethod
    def is_available(self) -> Tuple[bool, str]:
        """Return (available, safe_reason) without network downloads."""

    @abstractmethod
    def predict(
        self,
        premise: str,
        hypothesis: str,
        timeout_seconds: Optional[float] = None,
    ) -> NLIResult:
        """Compare premise (evidence) against hypothesis (claim)."""


def _resolve_local_onnx_paths(model_dir: Path) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """Return (onnx_model_file, tokenizer_json_file, config_json_file) inside model_dir."""
    if not model_dir.exists() or not model_dir.is_dir():
        return None, None, None
    onnx_candidates = (
        model_dir / "onnx" / "model_quint8_avx2.onnx",
        model_dir / "model_quint8_avx2.onnx",
        model_dir / "model.onnx",
        model_dir / "onnx" / "model.onnx",
    )
    onnx_file = next((p for p in onnx_candidates if p.is_file()), None)
    tok_file = model_dir / "tokenizer.json"
    cfg_file = model_dir / "config.json"
    return (
        onnx_file,
        tok_file if tok_file.is_file() else None,
        cfg_file if cfg_file.is_file() else None,
    )


def inspect_nli_runtime() -> Dict[str, Any]:
    """Inspect local NLI configuration and optional runtime availability without network calls."""
    enabled = is_nli_enabled()
    model_name = os.environ.get("NEXAQUERY_NLI_MODEL", DEFAULT_NLI_MODEL).strip() or DEFAULT_NLI_MODEL
    local_path = os.environ.get("NEXAQUERY_NLI_MODEL_PATH", "").strip() or None
    backend = os.environ.get("NEXAQUERY_NLI_BACKEND", "auto").strip().lower() or "auto"

    onnx_installed = importlib.util.find_spec("onnxruntime") is not None
    tokenizers_installed = importlib.util.find_spec("tokenizers") is not None
    torch_installed = importlib.util.find_spec("torch") is not None
    transformers_installed = importlib.util.find_spec("transformers") is not None

    cache_dir = Path(local_path) if local_path else DEFAULT_NLI_CACHE_DIR
    onnx_file, tok_file, _cfg_file = _resolve_local_onnx_paths(cache_dir)
    local_onnx_assets_ready = bool(onnx_file is not None and tok_file is not None)
    runtime_ready = (
        (onnx_installed and (tokenizers_installed or transformers_installed))
        or (torch_installed and transformers_installed)
    )

    if not enabled:
        status_note = "Disabled by default (NEXAQUERY_NLI_ENABLED=false); deterministic verification active."
    elif not runtime_ready:
        status_note = "Optional NLI runtime packages (onnxruntime + tokenizers) are not installed."
    elif local_path and not Path(local_path).exists():
        status_note = "Configured NEXAQUERY_NLI_MODEL_PATH does not exist locally."
    elif (onnx_installed and tokenizers_installed) and not local_onnx_assets_ready:
        status_note = "Local ONNX model/tokenizer assets missing in ignored .models cache."
    else:
        status_note = "Local NLI runtime packages and assets present (strict offline mode)."

    return {
        "enabled": enabled,
        "model": model_name,
        "onnx_model_file": DEFAULT_NLI_ONNX_FILE,
        "license": DEFAULT_NLI_LICENSE,
        "backend": backend,
        "default_cache_dir": ".models/nli-deberta-v3-small",
        "local_model_path_configured": bool(local_path),
        "local_onnx_assets_ready": local_onnx_assets_ready,
        "onnxruntime_installed": onnx_installed,
        "tokenizers_installed": tokenizers_installed,
        "torch_installed": torch_installed,
        "transformers_installed": transformers_installed,
        "runtime_ready": runtime_ready,
        "entailment_threshold": _float_env(
            "NEXAQUERY_NLI_ENTAILMENT_THRESHOLD", DEFAULT_ENTAILMENT_THRESHOLD
        ),
        "contradiction_threshold": _float_env(
            "NEXAQUERY_NLI_CONTRADICTION_THRESHOLD", DEFAULT_CONTRADICTION_THRESHOLD
        ),
        "timeout_seconds": _float_env(
            "NEXAQUERY_NLI_TIMEOUT_SECONDS", DEFAULT_NLI_TIMEOUT_SECONDS, 0.5, 60.0
        ),
        "status_note": status_note,
    }


class LocalNLIVerifier(BaseNLIVerifier):
    """
    Local-only NLI verifier supporting HuggingFace Transformers (PyTorch CPU)
    or ONNX Runtime when manually installed and cached locally.
    Strictly sets local_files_only=True — never downloads weights at runtime.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        local_model_path: Optional[str] = None,
        backend: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        self.model_name = (
            model_name
            or os.environ.get("NEXAQUERY_NLI_MODEL", DEFAULT_NLI_MODEL).strip()
            or DEFAULT_NLI_MODEL
        )
        self.local_model_path = (
            local_model_path
            or os.environ.get("NEXAQUERY_NLI_MODEL_PATH", "").strip()
            or None
        )
        self.backend_name = (
            backend
            or os.environ.get("NEXAQUERY_NLI_BACKEND", "auto").strip().lower()
            or "auto"
        )
        self.timeout_seconds = (
            max(0.5, min(float(timeout_seconds), 60.0))
            if timeout_seconds is not None
            else _float_env("NEXAQUERY_NLI_TIMEOUT_SECONDS", DEFAULT_NLI_TIMEOUT_SECONDS, 0.5, 60.0)
        )
        self._tokenizer: Any = None
        self._fast_tokenizer: Any = None
        self._model: Any = None
        self._ort_session: Any = None
        self._id2label: Dict[int, str] = {0: "contradiction", 1: "entailment", 2: "neutral"}

    def _resolve_model_source(self) -> str:
        if self.local_model_path:
            return self.local_model_path
        if DEFAULT_NLI_CACHE_DIR.exists():
            return str(DEFAULT_NLI_CACHE_DIR)
        return self.model_name

    def is_available(self) -> Tuple[bool, str]:
        if self.local_model_path and not Path(self.local_model_path).exists():
            return False, "Configured local NLI model path does not exist."
        onnx_ok = importlib.util.find_spec("onnxruntime") is not None
        tok_ok = importlib.util.find_spec("tokenizers") is not None
        torch_ok = importlib.util.find_spec("torch") is not None
        tf_ok = importlib.util.find_spec("transformers") is not None

        if self.backend_name == "onnx" and not (onnx_ok and (tok_ok or tf_ok)):
            return False, "onnxruntime and tokenizers (or transformers) are required for ONNX NLI."
        if self.backend_name == "transformers" and not (torch_ok and tf_ok):
            return False, "torch and transformers are required for Transformers NLI."
        if not ((onnx_ok and (tok_ok or tf_ok)) or (torch_ok and tf_ok)):
            return False, "Optional NLI runtime packages (onnxruntime + tokenizers) are not installed."

        cache_dir = Path(self.local_model_path) if self.local_model_path else DEFAULT_NLI_CACHE_DIR
        if onnx_ok and tok_ok and not (torch_ok and tf_ok):
            onnx_file, tok_file, _cfg = _resolve_local_onnx_paths(cache_dir)
            if onnx_file is None or tok_file is None:
                return False, "Local ONNX NLI model or tokenizer.json not found in cache directory."
        return True, f"Local NLI runtime available for '{self.model_name}'."

    def _ensure_loaded(self) -> Tuple[bool, str]:
        ok, reason = self.is_available()
        if not ok:
            return False, reason
        if self._ort_session is not None or self._model is not None:
            return True, "Loaded."

        src = self._resolve_model_source()
        src_path = Path(src)
        onnx_ok = importlib.util.find_spec("onnxruntime") is not None
        tok_ok = importlib.util.find_spec("tokenizers") is not None

        # Preferred lightweight path: onnxruntime + tokenizers (no PyTorch or Transformers needed)
        if onnx_ok and tok_ok and self.backend_name in ("auto", "onnx") and src_path.is_dir():
            onnx_file, tok_file, cfg_file = _resolve_local_onnx_paths(src_path)
            if onnx_file is None or tok_file is None:
                return False, "Local ONNX NLI model or tokenizer.json not found in cache directory."
            try:
                import onnxruntime as ort  # type: ignore
                from tokenizers import Tokenizer  # type: ignore

                if cfg_file is not None:
                    cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8"))
                    if isinstance(cfg_obj.get("id2label"), dict):
                        self._id2label = {
                            int(k): str(v).lower()
                            for k, v in cfg_obj["id2label"].items()
                        }
                fast_tok = Tokenizer.from_file(str(tok_file))
                fast_tok.enable_truncation(max_length=512)
                self._fast_tokenizer = fast_tok
                self._ort_session = ort.InferenceSession(
                    str(onnx_file), providers=["CPUExecutionProvider"]
                )
                self.backend_name = "onnxruntime"
                return True, "Loaded lightweight ONNX NLI session."
            except Exception as exc:  # noqa: BLE001
                return False, f"Local ONNX NLI model failed to load ({type(exc).__name__})."

        try:
            from transformers import AutoConfig, AutoTokenizer  # type: ignore

            cfg = AutoConfig.from_pretrained(src, local_files_only=True)
            if hasattr(cfg, "id2label") and isinstance(cfg.id2label, dict):
                self._id2label = {
                    int(k): str(v).lower() for k, v in cfg.id2label.items()
                }
            self._tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)

            use_onnx = (
                self.backend_name == "onnx"
                or (
                    self.backend_name == "auto"
                    and onnx_ok
                    and src_path.is_dir()
                    and _resolve_local_onnx_paths(src_path)[0] is not None
                )
            )
            if use_onnx:
                import onnxruntime as ort  # type: ignore

                onnx_file = _resolve_local_onnx_paths(src_path)[0] if src_path.is_dir() else src_path
                if onnx_file is None or not onnx_file.is_file():
                    return False, "ONNX model file not found locally."
                self._ort_session = ort.InferenceSession(
                    str(onnx_file), providers=["CPUExecutionProvider"]
                )
                self.backend_name = "onnxruntime"
                return True, "Loaded ONNX NLI session."

            from transformers import AutoModelForSequenceClassification  # type: ignore

            self._model = AutoModelForSequenceClassification.from_pretrained(
                src, local_files_only=True
            )
            self._model.eval()
            self.backend_name = "transformers"
            return True, "Loaded local Transformers NLI model."
        except Exception as exc:  # noqa: BLE001
            return False, f"Local NLI model unavailable ({type(exc).__name__})."

    def predict(
        self,
        premise: str,
        hypothesis: str,
        timeout_seconds: Optional[float] = None,
    ) -> NLIResult:
        t0 = time.monotonic()
        budget = (
            max(0.5, min(float(timeout_seconds), 60.0))
            if timeout_seconds is not None
            else self.timeout_seconds
        )
        p_txt = " ".join(str(premise or "").split())
        h_txt = " ".join(str(hypothesis or "").split())
        if not p_txt or not h_txt:
            return NLIResult(
                label="neutral",
                scores={"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
                confidence=1.0,
                model_name=self.model_name,
                backend="validation",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                executed=False,
                error="Empty premise or hypothesis.",
            )

        loaded, load_msg = self._ensure_loaded()
        if not loaded:
            return NLIResult(
                label="unavailable",
                model_name=self.model_name,
                backend="unavailable",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                executed=False,
                error=load_msg,
            )

        if (time.monotonic() - t0) > budget:
            return NLIResult(
                label="unavailable",
                model_name=self.model_name,
                backend=self.backend_name,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                executed=False,
                error=f"NLI verification exceeded timeout ({budget:.1f}s).",
            )

        try:
            if self._ort_session is not None and self._fast_tokenizer is not None:
                import numpy as np  # type: ignore

                enc = self._fast_tokenizer.encode(p_txt, h_txt)
                inputs = {
                    "input_ids": np.asarray([enc.ids], dtype=np.int64),
                    "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
                    "token_type_ids": np.asarray([enc.type_ids], dtype=np.int64),
                }
                ort_inputs = {
                    inp.name: inputs[inp.name]
                    for inp in self._ort_session.get_inputs()
                    if inp.name in inputs
                }
                logits = self._ort_session.run(None, ort_inputs)[0][0].tolist()
            elif self._ort_session is not None:
                inputs = self._tokenizer(
                    p_txt,
                    h_txt,
                    truncation=True,
                    max_length=512,
                    return_tensors="np",
                )
                ort_inputs = {
                    inp.name: inputs[inp.name]
                    for inp in self._ort_session.get_inputs()
                    if inp.name in inputs
                }
                logits = self._ort_session.run(None, ort_inputs)[0][0].tolist()
            else:
                import torch  # type: ignore

                inputs = self._tokenizer(
                    p_txt,
                    h_txt,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    logits = self._model(**inputs).logits[0].tolist()
        except Exception as exc:  # noqa: BLE001
            return NLIResult(
                label="unavailable",
                model_name=self.model_name,
                backend=self.backend_name,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                executed=False,
                error=f"NLI inference error ({type(exc).__name__}).",
            )

        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if (time.monotonic() - t0) > budget:
            return NLIResult(
                label="unavailable",
                model_name=self.model_name,
                backend=self.backend_name,
                latency_ms=latency_ms,
                executed=False,
                error=f"NLI verification timed out after {budget:.1f}s.",
            )

        probs = _softmax([float(v) for v in logits])
        score_map: Dict[str, float] = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        for idx, prob in enumerate(probs):
            lbl = self._id2label.get(idx, "").lower()
            if "entail" in lbl:
                score_map["entailment"] = round(prob, 4)
            elif "contrad" in lbl:
                score_map["contradiction"] = round(prob, 4)
            elif "neutral" in lbl:
                score_map["neutral"] = round(prob, 4)

        best_label = max(score_map, key=lambda k: score_map[k])
        return NLIResult(
            label=best_label,
            scores=score_map,
            confidence=score_map[best_label],
            model_name=self.model_name,
            backend=self.backend_name,
            latency_ms=latency_ms,
            executed=True,
        )


def resolve_local_nli_verifier() -> Tuple[Optional[BaseNLIVerifier], str]:
    """
    Resolve LocalNLIVerifier only when NEXAQUERY_NLI_ENABLED=true and local runtime is available.
    Returns (None, reason) when disabled or unavailable so callers keep deterministic mode.
    """
    if not is_nli_enabled():
        return None, "NLI verification disabled (NEXAQUERY_NLI_ENABLED=false)."
    verifier = LocalNLIVerifier()
    ok, reason = verifier.is_available()
    if not ok:
        return None, reason
    return verifier, reason
