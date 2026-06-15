"""CAN schema loader.

Single source of truth for signal layout, used by both the synthetic
generator (encode) and the runtime decoder (decode). Keeping this shared
guarantees the synthetic and live decoding paths can never silently diverge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema" / "can_schema.yaml"


@dataclass(frozen=True)
class Signal:
    name: str
    can_id: int
    msg_name: str
    rate_hz: float
    group: Optional[str]
    start_byte: int
    length: int
    signed: bool
    scale: float
    offset: float
    unit: str
    min: float
    max: float

    @property
    def resolution(self) -> float:
        """Smallest representable change in physical units (quantization step)."""
        return self.scale

    def quantize(self, value: float) -> float:
        """Round to the nearest representable raw step and clip to range."""
        clipped = min(max(value, self.min), self.max)
        if self.scale == 0:
            return clipped
        steps = round((clipped - self.offset) / self.scale)
        return steps * self.scale + self.offset


class CANSchema:
    def __init__(self, path: Path = DEFAULT_SCHEMA_PATH):
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        self.version: str = raw["schema_version"]
        self.modes: Dict[int, str] = {int(k): v for k, v in raw["modes"].items()}
        self.mode_name_to_id: Dict[str, int] = {v: k for k, v in self.modes.items()}
        self.safety_limits: dict = raw.get("safety_limits", {})
        self.signal_pairs: List[Tuple[str, str]] = [tuple(p) for p in raw.get("signal_pairs", [])]

        self.signals: Dict[str, Signal] = {}
        self.messages: List[dict] = []
        for msg in raw["messages"]:
            can_id = int(msg["id"], 16) if isinstance(msg["id"], str) else int(msg["id"])
            self.messages.append({"id": can_id, "name": msg["name"], "rate_hz": msg["rate_hz"]})
            for sig in msg["signals"]:
                signal = Signal(
                    name=sig["name"],
                    can_id=can_id,
                    msg_name=msg["name"],
                    rate_hz=float(msg["rate_hz"]),
                    group=msg.get("group"),
                    start_byte=sig["start_byte"],
                    length=sig["length"],
                    signed=sig["signed"],
                    scale=float(sig["scale"]),
                    offset=float(sig["offset"]),
                    unit=sig["unit"],
                    min=float(sig["min"]),
                    max=float(sig["max"]),
                )
                self.signals[signal.name] = signal

    def signal_names(self) -> List[str]:
        return list(self.signals.keys())

    def groups(self) -> Dict[str, List[str]]:
        """Map group name -> list of signal names belonging to that group."""
        out: Dict[str, List[str]] = {}
        for name, sig in self.signals.items():
            if sig.group:
                out.setdefault(sig.group, []).append(name)
        return out

    def rate_of(self, signal_name: str) -> float:
        return self.signals[signal_name].rate_hz

    def mode_id(self, mode_name: str) -> int:
        return self.mode_name_to_id[mode_name]


if __name__ == "__main__":
    schema = CANSchema()
    print(f"schema_version={schema.version}")
    print(f"{len(schema.signals)} signals across {len(schema.messages)} CAN IDs")
    for g, sigs in schema.groups().items():
        print(f"  group={g}: {sigs}")
