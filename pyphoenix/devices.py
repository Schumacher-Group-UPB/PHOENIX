"""Device and capability discovery for a PHOENIX binary.

Capabilities (backends/precisions/systems/RNG engines) come from parsing the
binary's ``--help``/startup output. Devices come from the ``Available compute
devices`` block in that same output, or from ``--list-devices`` once the M6.1
flag lands.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from typing import Optional, Union

from pyphoenix import binary as _binary
from pyphoenix.binary import BinaryInfo, capabilities

__all__ = [
    "Device",
    "devices",
    "backends",
    "precisions",
    "rng_engines",
    "systems",
    "pick_devices",
]

_SECTION_RE = re.compile(r"^\s*\|?\s*(CUDA|Vulkan)\s+devices:\s*$", re.I)
_DEVICE_RE = re.compile(
    r"^\s*\|?\s*(\d+)\s*[-:]\s*(?P<rest>.*?)\s*$")
_SELECTED = "[selected]"


@dataclass
class Device:
    """One compute device advertised by the binary."""

    index: int
    name: str
    description: str = ""
    backend: str = ""
    selected: bool = False

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return "%s:%d %s" % (self.backend, self.index, self.name)


def _parse_device_line(line: str, backend: str) -> Optional[Device]:
    selected = _SELECTED in line
    line = line.replace(_SELECTED, "").strip()
    match = _DEVICE_RE.match(line)
    if not match:
        return None
    rest = match.group("rest").strip()
    description = ""
    name = rest
    if "(" in rest and rest.endswith(")"):
        name, _, tail = rest.rpartition("(")
        description = tail[:-1].strip()
        name = name.strip()
    if not name:
        return None
    return Device(index=int(match.group(1)), name=name, description=description,
                  backend=backend, selected=selected)


def _parse_devices_text(text: str) -> list[Device]:
    found: list[Device] = []
    backend = ""
    for raw in text.splitlines():
        line = raw.strip()
        section = _SECTION_RE.match(line)
        if section:
            backend = section.group(1).lower()
            continue
        if not backend or " - " not in line:
            continue
        device = _parse_device_line(line, backend)
        if device is not None:
            found.append(device)
    return found


def _list_devices_output(binary: Union[str, BinaryInfo]) -> Optional[str]:
    path = binary.path if isinstance(binary, BinaryInfo) else str(binary)
    try:
        proc = subprocess.run([path, "--list-devices"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=120)
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", "replace")
    except Exception:
        return None
    return None


def devices(backend: Optional[str] = None, binary: Union[None, str, BinaryInfo] = None) -> list[Device]:
    """Discover compute devices, optionally filtered to *backend*."""
    caps = capabilities(binary)
    text: Optional[str] = None
    if caps.supports_list_devices:
        info = binary if isinstance(binary, BinaryInfo) else (
            _binary.find_binary(explicit=binary) if isinstance(binary, str) else _binary.find_binary())
        text = _list_devices_output(info)
        if text and text.lstrip().startswith(("{", "[")):
            try:
                payload = json.loads(text)
                parsed = _devices_from_json(payload)
                if parsed:
                    return _filter(parsed, backend)
            except ValueError:
                pass
    if text is None:
        text = caps.raw
    found = _parse_devices_text(text)
    return _filter(found, backend)


def _devices_from_json(payload) -> list[Device]:
    items = payload.get("devices", []) if isinstance(payload, dict) else payload
    out: list[Device] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        out.append(Device(
            index=int(item.get("index", item.get("id", 0))),
            name=str(item.get("name", "")),
            description=str(item.get("description", "")),
            backend=str(item.get("backend", "")),
            selected=bool(item.get("selected", False)),
        ))
    return out


def _filter(found: list[Device], backend: Optional[str]) -> list[Device]:
    if backend is None:
        return found
    want = backend.lower()
    return [d for d in found if d.backend.lower() == want]


def backends(binary: Union[None, str, BinaryInfo] = None) -> tuple[str, ...]:
    return capabilities(binary).backends


def precisions(binary: Union[None, str, BinaryInfo] = None) -> tuple[str, ...]:
    return capabilities(binary).precisions


def rng_engines(binary: Union[None, str, BinaryInfo] = None) -> tuple[str, ...]:
    return capabilities(binary).rng_engines


def systems(binary: Union[None, str, BinaryInfo] = None) -> tuple[str, ...]:
    return capabilities(binary).systems


def pick_devices(n: int, backend: Optional[str] = None, *,
                 binary: Union[None, str, BinaryInfo] = None) -> list[int]:
    """Schedule the first *n* device indices, cycling when few devices exist."""
    found = devices(backend=backend, binary=binary)
    indices = [d.index for d in found]
    if not indices:
        return list(range(n))
    if n <= len(indices):
        return indices[:n]
    import warnings
    warnings.warn(
        "requested %d devices but only %d available; cycling devices" % (n, len(indices)),
        RuntimeWarning, stacklevel=2)
    return [indices[i % len(indices)] for i in range(n)]
