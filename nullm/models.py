"""Read-only Hugging Face checkpoint validation, dataset schema inspection, and GPU-aware loader.

Strict invariants:
- Never train, fine-tune, unlearn, merge, quantize, convert, or overwrite model files.
- Never load large weights into GPU memory simply to validate paths.
- Centralize GPU resource checks and release VRAM cleanly when switching checkpoints.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.util
import json
import logging
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

logger = logging.getLogger("nullm.models")

WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth")
TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
}


@dataclass
class ModelSpec:
    id: str              # "unlearned", "oracle", "target", etc.
    role: str            # "unlearned" | "oracle" | "target"
    label: str
    path: str
    precision: str = "bf16"
    method_tag: str = ""


@dataclass
class ValidationCheck:
    item: str
    passed: bool
    detail: str
    severity: str = "info"  # "info" | "warning" | "error"


@dataclass
class ModelValidation:
    valid: bool
    role: str
    label: str
    path: str
    exists: bool
    is_directory: bool
    architecture: Optional[str] = None
    model_type: Optional[str] = None
    loader_class: Optional[str] = None
    is_peft_adapter: bool = False
    base_model_name_or_path: Optional[str] = None
    detected_precision: Optional[str] = None
    num_hidden_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    vocab_size: Optional[int] = None
    weight_files: List[str] = field(default_factory=list)
    tokenizer_files: List[str] = field(default_factory=list)
    total_size_mb: float = 0.0
    checkpoint_hash: Optional[str] = None
    checks: List[ValidationCheck] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "label": self.label,
            "path": self.path,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "loader_class": self.loader_class,
            "is_peft_adapter": self.is_peft_adapter,
            "detected_precision": self.detected_precision,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "total_size_mb": self.total_size_mb,
            "checkpoint_hash": self.checkpoint_hash,
        }


@dataclass
class DatasetValidation:
    valid: bool
    path: str
    schema_type: str = "unknown"
    total_records: int = 0
    patient_count: int = 0
    forget_count: int = 0
    retain_count: int = 0
    fields_detected: List[str] = field(default_factory=list)
    checks: List[ValidationCheck] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def info_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "schema_type": self.schema_type,
            "total_records": self.total_records,
            "patient_count": self.patient_count,
            "forget_count": self.forget_count,
            "retain_count": self.retain_count,
            "fields_detected": self.fields_detected,
        }


def get_system_resources() -> Dict[str, Any]:
    """Inspect CPU cores, system RAM, and CUDA/MPS GPU availability across OSes."""
    cpu_count = os.cpu_count() or 1
    ram_gb: Optional[float] = None
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            ram_gb = None
    elif Path("/proc/meminfo").exists():
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024 ** 2), 1)
                    break
        except Exception:
            ram_gb = None
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_sz, int) and pages > 0:
                ram_gb = round((pages * page_sz) / (1024 ** 3), 1)
        except Exception:
            ram_gb = None

    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(not cuda_ok and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    gpu_name = None
    vram_gb = None
    if cuda_ok:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
        except Exception:
            gpu_name = "CUDA Device"
    elif mps_ok:
        gpu_name = "Apple MPS GPU"

    return {
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
        "cuda_available": cuda_ok or mps_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "torch_version": torch.__version__,
    }


def _compute_checkpoint_fingerprint(directory: Path, files: List[Path]) -> str:
    """Fast deterministic SHA-256 fingerprint over file names, sizes, config contents, and file headers."""
    h = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.name):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:".encode("utf-8"))
        with open(f, "rb") as fh:
            h.update(fh.read(65536))
    return h.hexdigest()[:16]


def _infer_loader_class(config_data: Dict[str, Any]) -> str:
    architectures = config_data.get("architectures") or []
    model_type = str(config_data.get("model_type") or "").lower()
    for arch in architectures:
        if arch.endswith(("ForCausalLM", "LMHeadModel")):
            return "AutoModelForCausalLM"
        if arch.endswith(("ForConditionalGeneration", "ForSeq2SeqLM")):
            return "AutoModelForSeq2SeqLM"
        if arch.endswith("ForSequenceClassification"):
            return "AutoModelForSequenceClassification"
    if model_type in {"t5", "mt5", "bart", "mbart", "pegasus", "marian"}:
        return "AutoModelForSeq2SeqLM"
    if model_type:
        return "AutoModelForCausalLM"
    return "AutoModel"


def validate_model_directory(path_str: str, role: str = "unlearned", label: str = "") -> ModelValidation:
    """Comprehensive read-only validation of a model checkpoint directory (no GPU weight load)."""
    cleaned = path_str.strip().strip('"').strip("'")
    checks: List[ValidationCheck] = []
    errors: List[str] = []
    warnings: List[str] = []

    if not cleaned:
        errors.append("Model path is empty.")
        checks.append(ValidationCheck("Path provided", False, "No directory path specified.", "error"))
        return ModelValidation(
            valid=False, role=role, label=label or role, path=cleaned,
            exists=False, is_directory=False, checks=checks, errors=errors,
        )

    p = Path(cleaned)
    if not p.exists():
        msg = f"Directory does not exist: {cleaned}"
        errors.append(msg)
        checks.append(ValidationCheck("Directory exists", False, msg, "error"))
        return ModelValidation(
            valid=False, role=role, label=label or role, path=cleaned,
            exists=False, is_directory=False, checks=checks, errors=errors,
        )

    if not p.is_dir():
        msg = f"Expected a checkpoint directory, got a file: {cleaned}"
        errors.append(msg)
        checks.append(ValidationCheck("Checkpoint directory", False, msg, "error"))
        return ModelValidation(
            valid=False, role=role, label=label or role, path=cleaned,
            exists=True, is_directory=False, checks=checks, errors=errors,
        )

    checks.append(ValidationCheck("Directory exists", True, str(p)))

    entries = [item for item in p.iterdir() if item.is_file()]
    names = {item.name for item in entries}
    weight_files = sorted(
        item.name for item in entries
        if item.name.endswith(WEIGHT_EXTENSIONS)
        or item.name.endswith(".safetensors.index.json")
        or item.name.endswith(".bin.index.json")
    )
    tokenizer_files = sorted(name for name in names if name in TOKENIZER_FILES)
    total_size_mb = round(sum(item.stat().st_size for item in entries) / (1024 * 1024), 2)
    fingerprint = _compute_checkpoint_fingerprint(p, entries) if entries else None

    is_peft = "adapter_config.json" in names and "config.json" not in names
    architecture: Optional[str] = None
    model_type: Optional[str] = None
    loader_class: Optional[str] = None
    detected_precision: Optional[str] = None
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    vocab_size: Optional[int] = None
    base_model: Optional[str] = None

    if "config.json" in names:
        try:
            cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
            archs = cfg.get("architectures") or []
            architecture = archs[0] if archs else None
            model_type = cfg.get("model_type")
            detected_precision = cfg.get("torch_dtype")
            num_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer")
            hidden_size = cfg.get("hidden_size") or cfg.get("n_embd")
            vocab_size = cfg.get("vocab_size")
            loader_class = _infer_loader_class(cfg)
            checks.append(
                ValidationCheck(
                    "Model configuration found",
                    True,
                    f"arch={architecture or model_type or 'unknown'}, loader={loader_class}",
                )
            )
            # Check Transformers AutoConfig compatibility without loading weights
            try:
                AutoConfig.from_pretrained(str(p), local_files_only=True)
                checks.append(ValidationCheck("Model compatibility", True, "Transformers AutoConfig verified"))
            except Exception as exc:
                msg = f"Transformers AutoConfig rejected checkpoint: {exc}"
                errors.append(msg)
                checks.append(ValidationCheck("Model compatibility", False, msg, "error"))
        except Exception as exc:
            msg = f"Invalid config.json: {exc}"
            errors.append(msg)
            checks.append(ValidationCheck("Model configuration found", False, msg, "error"))
    elif "adapter_config.json" in names:
        try:
            acfg = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
            base_model = acfg.get("base_model_name_or_path")
            loader_class = "PeftAdapter"
            warn = "PEFT adapter detected; loaded read-only without merging on disk."
            warnings.append(warn)
            checks.append(ValidationCheck("Model configuration found", True, f"PEFT adapter (base={base_model})", "warning"))
            if importlib.util.find_spec("peft") is None:
                msg = "PEFT adapter requires the 'peft' package, which is not installed."
                errors.append(msg)
                checks.append(ValidationCheck("Adapter dependency", False, msg, "error"))
        except Exception as exc:
            msg = f"Invalid adapter_config.json: {exc}"
            errors.append(msg)
            checks.append(ValidationCheck("Model configuration found", False, msg, "error"))
    else:
        msg = "Missing config.json or adapter_config.json in model directory."
        errors.append(msg)
        checks.append(ValidationCheck("Model configuration found", False, msg, "error"))

    if weight_files:
        checks.append(ValidationCheck("Model files found", True, f"{len(weight_files)} weight file(s), {total_size_mb} MB"))
    else:
        msg = "No model weight files (.safetensors, .bin, .pt, .pth) found."
        errors.append(msg)
        checks.append(ValidationCheck("Model files found", False, msg, "error"))

    if tokenizer_files:
        try:
            AutoTokenizer.from_pretrained(str(p), local_files_only=True)
            checks.append(ValidationCheck("Tokenizer found", True, f"{len(tokenizer_files)} tokenizer file(s) verified"))
        except Exception as exc:
            msg = f"Tokenizer files exist but failed to load: {exc}"
            errors.append(msg)
            checks.append(ValidationCheck("Tokenizer found", False, msg, "error"))
    elif is_peft and base_model:
        warnings.append("No local tokenizer files; will rely on base model tokenizer.")
        checks.append(ValidationCheck("Tokenizer found", True, "Using base model tokenizer", "warning"))
    else:
        msg = "No tokenizer files found (tokenizer.json, tokenizer_config.json, vocab.json, etc.)."
        errors.append(msg)
        checks.append(ValidationCheck("Tokenizer found", False, msg, "error"))

    return ModelValidation(
        valid=len(errors) == 0,
        role=role,
        label=label or role,
        path=str(p),
        exists=True,
        is_directory=True,
        architecture=architecture,
        model_type=model_type,
        loader_class=loader_class,
        is_peft_adapter=is_peft,
        base_model_name_or_path=base_model,
        detected_precision=detected_precision,
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        weight_files=weight_files,
        tokenizer_files=tokenizer_files,
        total_size_mb=total_size_mb,
        checkpoint_hash=fingerprint,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )


def validate_dataset_comprehensive(path_str: str) -> DatasetValidation:
    """Validate dataset readability and expected schema (`facts.json` or QA line arrays)."""
    cleaned = path_str.strip().strip('"').strip("'")
    checks: List[ValidationCheck] = []
    errors: List[str] = []

    if not cleaned:
        errors.append("Dataset path is empty.")
        checks.append(ValidationCheck("Dataset path", False, "No dataset file selected.", "error"))
        return DatasetValidation(valid=False, path=cleaned, checks=checks, errors=errors)

    p = Path(cleaned)
    if not p.exists() or not p.is_file():
        msg = f"Dataset file does not exist: {cleaned}"
        errors.append(msg)
        checks.append(ValidationCheck("Dataset file", False, msg, "error"))
        return DatasetValidation(valid=False, path=cleaned, checks=checks, errors=errors)

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        checks.append(ValidationCheck("JSON loaded", True, f"Read {p.name} ({round(p.stat().st_size / 1024, 1)} KB)"))
    except Exception as exc:
        msg = f"Dataset is not valid JSON: {exc}"
        errors.append(msg)
        checks.append(ValidationCheck("JSON loaded", False, msg, "error"))
        return DatasetValidation(valid=False, path=cleaned, checks=checks, errors=errors)

    if not isinstance(data, list) or len(data) == 0:
        msg = "Expected a non-empty JSON array."
        errors.append(msg)
        checks.append(ValidationCheck("Expected schema detected", False, msg, "error"))
        return DatasetValidation(valid=False, path=cleaned, checks=checks, errors=errors)

    sample = data[0]
    if isinstance(sample, dict) and {"pid", "forget", "field", "q", "a"}.issubset(sample.keys()):
        pids = {row["pid"] for row in data if isinstance(row, dict) and "pid" in row}
        forget_pids = {row["pid"] for row in data if isinstance(row, dict) and row.get("forget")}
        retain_pids = pids - forget_pids
        fields = sorted({str(row.get("field")) for row in data if isinstance(row, dict) and row.get("field")})
        checks.append(
            ValidationCheck(
                "Expected schema detected",
                True,
                f"nuLLm facts schema: {len(data)} facts, {len(pids)} patients ({len(forget_pids)} forget, {len(retain_pids)} retain)",
            )
        )
        return DatasetValidation(
            valid=True,
            path=str(p),
            schema_type="facts_structured",
            total_records=len(data),
            patient_count=len(pids),
            forget_count=len(forget_pids),
            retain_count=len(retain_pids),
            fields_detected=fields,
            checks=checks,
        )

    if isinstance(sample, str) and "Q:" in sample and "A:" in sample:
        checks.append(ValidationCheck("Expected schema detected", True, f"QA text array ({len(data)} entries)"))
        return DatasetValidation(
            valid=True,
            path=str(p),
            schema_type="qa_lines",
            total_records=len(data),
            checks=checks,
        )

    msg = "Unrecognized JSON dataset schema; expected nuLLm facts.json objects or Q/A strings."
    errors.append(msg)
    checks.append(ValidationCheck("Expected schema detected", False, msg, "error"))
    return DatasetValidation(valid=False, path=str(p), checks=checks, errors=errors)


def validate_dataset_file(path_str: str) -> Tuple[bool, Optional[str]]:
    res = validate_dataset_comprehensive(path_str)
    return res.valid, ("; ".join(res.errors) if res.errors else None)


@dataclass
class LoadedModelBundle:
    model_id: str
    role: str
    label: str
    path: str
    model: Any
    tokenizer: Any
    device: str
    precision: str
    architecture: Optional[str] = None
    loader_class: Optional[str] = None

    @torch.no_grad()
    def generate_text(self, prompt: str, max_new_tokens: int = 24) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class ReadOnlyModelManager:
    """Sequential/bounded read-only loader ensuring safe VRAM usage."""

    def __init__(self) -> None:
        self._active: Optional[LoadedModelBundle] = None

    def unload_active(self) -> None:
        if self._active is not None:
            logger.info("Unloading read-only model '%s' to release memory.", self._active.label)
            try:
                del self._active.model
                del self._active.tokenizer
            except Exception:
                pass
            self._active = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(self, spec: ModelSpec, device_pref: str = "auto", precision_pref: str = "auto") -> LoadedModelBundle:
        if self._active and self._active.model_id == spec.id and self._active.path == spec.path:
            return self._active

        self.unload_active()
        val = validate_model_directory(spec.path, role=spec.role, label=spec.label)
        if not val.valid:
            raise ValueError(f"Model '{spec.label}' invalid: {'; '.join(val.errors)}")

        if torch.cuda.is_available():
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

        has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        if device_pref in ("auto", "cuda") and torch.cuda.is_available():
            device = "cuda"
        elif device_pref in ("auto", "mps") and has_mps:
            device = "mps"
        else:
            device = "cpu"
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        dtype: Any = dtype_map.get(precision_pref.lower(), "auto")

        if val.is_peft_adapter:
            from peft import AutoPeftModelForCausalLM  # type: ignore

            tok_src = val.path if val.tokenizer_files else val.base_model_name_or_path
            tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
            tok.padding_side = "left"
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            model = self._load_with_oom_fallback(
                lambda d, dt: AutoPeftModelForCausalLM.from_pretrained(val.path, torch_dtype=dt, local_files_only=True).to(d),
                device,
                dtype,
            )
            loader_name = "AutoPeftModelForCausalLM"
        else:
            cfg = AutoConfig.from_pretrained(val.path, local_files_only=True)
            tok = AutoTokenizer.from_pretrained(val.path, local_files_only=True)
            tok.padding_side = "left"
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            loader_map = {
                "AutoModelForCausalLM": AutoModelForCausalLM,
                "AutoModelForSeq2SeqLM": AutoModelForSeq2SeqLM,
                "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
                "AutoModel": AutoModel,
            }
            cls = loader_map.get(val.loader_class or "AutoModelForCausalLM", AutoModelForCausalLM)

            def _do(target_dev: str, target_dtype: Any) -> Any:
                kw: Dict[str, Any] = {"config": cfg, "local_files_only": True, "torch_dtype": target_dtype}
                if importlib.util.find_spec("accelerate") is not None:
                    kw["low_cpu_mem_usage"] = True
                if target_dev == "cuda":
                    try:
                        return cls.from_pretrained(val.path, attn_implementation="sdpa", **kw).to(target_dev)
                    except (TypeError, ValueError, ImportError, AttributeError):
                        pass
                return cls.from_pretrained(val.path, **kw).to(target_dev)

            model = self._load_with_oom_fallback(_do, device, dtype)
            loader_name = cls.__name__

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        first = next(model.parameters(), None)
        used_dev = str(first.device) if first is not None else device
        used_prec = str(first.dtype) if first is not None else str(dtype)

        bundle = LoadedModelBundle(
            model_id=spec.id, role=spec.role, label=spec.label, path=val.path,
            model=model, tokenizer=tok, device=used_dev, precision=used_prec,
            architecture=val.architecture, loader_class=loader_name,
        )
        self._active = bundle
        return bundle

    def _load_with_oom_fallback(self, fn: Any, device: str, dtype: Any) -> Any:
        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", RuntimeError)
        try:
            return fn(device, dtype)
        except oom_cls as exc:
            if device == "cpu":
                raise
            logger.error("Accelerator OOM during load on %s (%s); falling back to CPU.", device, exc)
            self.unload_active()
            return fn("cpu", torch.float32 if dtype == torch.float16 else dtype)
