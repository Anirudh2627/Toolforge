"""Shared device, precision, and accelerator-memory handling."""

from __future__ import annotations

from typing import Any


class DeviceError(ValueError):
    """Raised when a requested device or precision is unavailable."""


def is_memory_exhaustion(exc: BaseException) -> bool:
    """Recognize PyTorch/device and host-memory allocation failures."""
    message = str(exc).lower()
    return any(phrase in message for phrase in (
        "out of memory", "allocation failed", "not enough memory", "cannot allocate memory"))


def memory_limit_guidance(device: str, workload: str) -> str:
    return (f"{workload} exceeded available {device} memory. Reduce configurable model/context "
            "size or per-device batch/rollout settings; no device fallback was attempted.")


_PRECISION_ALIASES = {
    "auto": "auto",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
}


def _setting(value: Any, *names: str) -> Any:
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    return value


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise DeviceError("Device resolution requires PyTorch; install the matching "
                          "CPU, CUDA, or XPU PyTorch build first.") from exc
    return torch


def device_available(device: str) -> bool:
    """Return whether ``device`` is available without changing the request."""
    torch = _torch()
    if device == "cpu":
        return True
    backend = getattr(torch, device, None) if device in ("cuda", "xpu") else None
    is_available = getattr(backend, "is_available", None)
    return bool(is_available()) if callable(is_available) else False


def resolve_device(request: Any = "auto") -> str:
    """Resolve auto to CUDA, then XPU, then CPU; reject unavailable explicit requests."""
    requested = str(_setting(request, "device")).lower()
    if requested not in ("auto", "cpu", "cuda", "xpu"):
        raise DeviceError(f"Unsupported device {requested!r}; choose auto, cpu, cuda, or xpu.")
    if requested == "auto":
        if device_available("cuda"):
            return "cuda"
        if device_available("xpu"):
            return "xpu"
        return "cpu"
    if not device_available(requested):
        raise DeviceError(f"Requested device {requested!r} is unavailable in this PyTorch "
                          "installation. Install/enable that backend or choose another device.")
    return requested


def _can_run_precision(torch: Any, device: str, dtype: Any) -> bool:
    try:
        value = torch.ones((2, 2), device=device, dtype=dtype)
        result = value @ value
        if hasattr(torch, "isfinite"):
            return bool(torch.isfinite(result).all().item())
        return True
    except (RuntimeError, TypeError, AttributeError):
        return False


def _supports_bf16(torch: Any, device: str) -> bool:
    backend = getattr(torch, device, None)
    probe = getattr(backend, "is_bf16_supported", None)
    if callable(probe):
        try:
            return bool(probe())
        except (RuntimeError, TypeError):
            pass
    dtype = getattr(torch, "bfloat16", None)
    return _can_run_precision(torch, device, dtype) if dtype is not None else False


def resolve_precision(request: Any = "auto", device: str | None = None) -> str:
    """Resolve and validate precision using the selected backend's available APIs."""
    raw = _setting(request, "precision", "dtype")
    normalized = _PRECISION_ALIASES.get(str(raw).lower())
    if normalized is None:
        raise DeviceError(f"Unsupported precision {raw!r}; choose auto, bf16, fp16, or fp32.")
    request_device = getattr(request, "device", "auto")
    resolved_device = resolve_device(device or request_device)
    if normalized == "auto":
        if resolved_device == "cpu":
            return "fp32"
        torch = _torch()
        return "bf16" if _supports_bf16(torch, resolved_device) else "fp16"

    if normalized == "fp32":
        return normalized
    torch = _torch()
    dtype = getattr(torch, "bfloat16" if normalized == "bf16" else "float16", None)
    if dtype is None:
        raise DeviceError(f"The installed PyTorch build cannot validate {normalized} precision.")
    if normalized == "bf16" and resolved_device in ("cuda", "xpu"):
        supported = _supports_bf16(torch, resolved_device)
    else:
        supported = _can_run_precision(torch, resolved_device, dtype)
    if not supported:
        raise DeviceError(f"Precision {normalized} is not supported on {resolved_device}.")
    return normalized


def verify_model_device(model: Any, device: str) -> str:
    """Verify model parameters are placed on the requested backend."""
    parameters = model.parameters()
    try:
        parameter = next(iter(parameters))
    except StopIteration as exc:
        raise DeviceError("Cannot verify model placement: model has no parameters.") from exc
    actual = parameter.device
    actual_type = getattr(actual, "type", str(actual).split(":", 1)[0])
    if actual_type != device:
        raise DeviceError(f"Model placement mismatch: requested {device}, parameters are on "
                          f"{actual}.")
    index = getattr(actual, "index", None) if hasattr(actual, "type") else None
    return f"{actual_type}:{index}" if index is not None else str(actual)


def reset_peak_memory_stats(device: str | None = None) -> None:
    """Reset peak counters for an available accelerator; CPU is a no-op."""
    resolved = resolve_device(device or "auto")
    if resolved == "cpu":
        return
    torch = _torch()
    backend = getattr(torch, resolved)
    reset = getattr(backend, "reset_peak_memory_stats", None)
    if callable(reset):
        reset()


def accelerator_memory_stats(device: str | None = None) -> dict[str, int | str] | None:
    """Return allocated/reserved/peak bytes for an available CUDA or XPU device."""
    resolved = resolve_device(device or "auto")
    if resolved == "cpu":
        return None
    torch = _torch()
    backend = getattr(torch, resolved)
    stats: dict[str, int | str] = {"device": resolved}
    for label, api_name in (
        ("allocated_bytes", "memory_allocated"),
        ("reserved_bytes", "memory_reserved"),
        ("peak_allocated_bytes", "max_memory_allocated"),
        ("peak_reserved_bytes", "max_memory_reserved"),
    ):
        api = getattr(backend, api_name, None)
        if callable(api):
            stats[label] = int(api())
    return stats
