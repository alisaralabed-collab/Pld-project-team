"""Python classes that represent detected objects."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class DetectedObject:
    """A detected object: label, confidence, box and the three attributes."""

    label: str
    confidence: float
    bbox: tuple
    color: str
    size: str
    position: str

    def to_dict(self) -> dict:
        """Return the object as a plain dictionary (for JSON export)."""
        return asdict(self)


def make_class(label: str) -> type:
    """Create dynamically a subclass of DetectedObject, e.g. 'car' -> class Car."""
    return type(label.capitalize().replace(" ", "_"), (DetectedObject,), {})
