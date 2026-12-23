"""Backend selection tests for the shared device resolver."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from toolforge.device import DeviceError, resolve_device, resolve_precision


def install_fake_torch(monkeypatch, *, cuda=False, xpu=False, bf16=False):
    torch = ModuleType("torch")
    torch.bfloat16 = object()
    torch.float16 = object()
    torch.cuda = SimpleNamespace(
        is_available=lambda: cuda,
        is_bf16_supported=lambda: bf16,
    )
    torch.xpu = SimpleNamespace(
        is_available=lambda: xpu,
        is_bf16_supported=lambda: bf16,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)


def test_auto_device_prefers_cuda_then_xpu_then_cpu(monkeypatch):
    install_fake_torch(monkeypatch, cuda=True, xpu=True)
    assert resolve_device("auto") == "cuda"

    install_fake_torch(monkeypatch, xpu=True)
    assert resolve_device("auto") == "xpu"

    install_fake_torch(monkeypatch)
    assert resolve_device("auto") == "cpu"


@pytest.mark.parametrize("requested", ["cuda", "xpu"])
def test_unavailable_explicit_backend_raises(monkeypatch, requested):
    install_fake_torch(monkeypatch)
    with pytest.raises(DeviceError, match="is unavailable"):
        resolve_device(requested)


@pytest.mark.parametrize(
    ("backend", "bf16", "expected"),
    [("xpu", True, "bf16"), ("xpu", False, "fp16"),
     ("cuda", True, "bf16"), ("cuda", False, "fp16"),
     ("cpu", False, "fp32")],
)
def test_auto_precision_matches_backend_support(monkeypatch, backend, bf16, expected):
    install_fake_torch(monkeypatch, cuda=backend == "cuda",
                       xpu=backend == "xpu", bf16=bf16)
    assert resolve_precision("auto", backend) == expected


def test_unknown_backend_is_rejected(monkeypatch):
    install_fake_torch(monkeypatch)
    with pytest.raises(DeviceError, match="Unsupported device"):
        resolve_device("tpu")
