"""Lightweight manifold-like simplex helpers."""

from __future__ import annotations

from dataclasses import dataclass

from geom_diag_reasoning.geometry.divergences import Distribution, normalize


@dataclass(frozen=True)
class SimplexChart:
    """A fixed coordinate chart for support distributions."""

    frame: tuple[str, ...]

    def coordinates(self, dist: Distribution) -> list[float]:
        """Map a distribution to chart coordinates."""
        norm = normalize(dist, frame=list(self.frame))
        return [norm[key] for key in self.frame]

    def distribution(self, coords: list[float]) -> dict[str, float]:
        """Map chart coordinates back to a normalized distribution."""
        if len(coords) != len(self.frame):
            raise ValueError("coordinate length does not match simplex frame")
        return normalize(dict(zip(self.frame, coords, strict=True)), frame=list(self.frame))

    @property
    def dimension(self) -> int:
        """Intrinsic simplex dimension."""
        return max(0, len(self.frame) - 1)

