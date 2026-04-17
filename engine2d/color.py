from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Color:
    """Immutable RGBA color.  Components stored as floats in [0.0, 1.0]."""

    r: float
    g: float
    b: float
    a: float = 1.0

    # ------------------------------------------------------------------ #
    # Constructors
    # ------------------------------------------------------------------ #

    @staticmethod
    def from_rgba8(r: int, g: int, b: int, a: int = 255) -> Color:
        """Construct from 0-255 integer channels."""
        return Color(r / 255.0, g / 255.0, b / 255.0, a / 255.0)

    @staticmethod
    def from_hex(hex_str: str) -> Color:
        """Parse CSS hex string.  Accepts #RRGGBB or #RRGGBBAA (# optional).

        Raises ValueError for malformed input.
        """
        s = hex_str.lstrip("#")
        if len(s) == 6:
            r = int(s[0:2], 16)
            g = int(s[2:4], 16)
            b = int(s[4:6], 16)
            return Color.from_rgba8(r, g, b, 255)
        elif len(s) == 8:
            r = int(s[0:2], 16)
            g = int(s[2:4], 16)
            b = int(s[4:6], 16)
            a = int(s[6:8], 16)
            return Color.from_rgba8(r, g, b, a)
        else:
            raise ValueError(f"Invalid hex color string: {hex_str!r}")

    @staticmethod
    def from_hsv(h: float, s: float, v: float, a: float = 1.0) -> Color:
        """Construct from HSV components.  h in [0, 360), s/v in [0, 1]."""
        h_norm = (h % 360.0) / 360.0
        r, g, b = colorsys.hsv_to_rgb(h_norm, s, v)
        return Color(r, g, b, a)

    @staticmethod
    def from_hsl(h: float, s: float, l: float, a: float = 1.0) -> Color:
        """Construct from HSL components.  h in [0, 360), s/l in [0, 1]."""
        h_norm = (h % 360.0) / 360.0
        r, g, b = colorsys.hls_to_rgb(h_norm, l, s)
        return Color(r, g, b, a)

    # ------------------------------------------------------------------ #
    # Conversion
    # ------------------------------------------------------------------ #

    def to_hsv(self) -> tuple[float, float, float]:
        """Return (h, s, v) tuple.  h in [0, 360), s/v in [0, 1].  Alpha excluded."""
        h, s, v = colorsys.rgb_to_hsv(self.r, self.g, self.b)
        return h * 360.0, s, v

    def to_hsl(self) -> tuple[float, float, float]:
        """Return (h, s, l) tuple.  h in [0, 360), s/l in [0, 1].  Alpha excluded."""
        h, l, s = colorsys.rgb_to_hls(self.r, self.g, self.b)
        return h * 360.0, s, l

    def to_rgba8_int(self) -> int:
        """Pack as 32-bit RGBA integer (0xRRGGBBAA)."""
        r = int(max(0.0, min(1.0, self.r)) * 255) & 0xFF
        g = int(max(0.0, min(1.0, self.g)) * 255) & 0xFF
        b = int(max(0.0, min(1.0, self.b)) * 255) & 0xFF
        a = int(max(0.0, min(1.0, self.a)) * 255) & 0xFF
        return (r << 24) | (g << 16) | (b << 8) | a

    def to_tuple(self) -> tuple[float, float, float, float]:
        """Return (r, g, b, a) float tuple."""
        return (self.r, self.g, self.b, self.a)

    # ------------------------------------------------------------------ #
    # Color math
    # ------------------------------------------------------------------ #

    @staticmethod
    def lerp(a: Color, b: Color, t: float) -> Color:
        """Linearly interpolate all four channels.  t clamped to [0, 1]."""
        t = max(0.0, min(1.0, t))
        return Color(
            a.r + (b.r - a.r) * t,
            a.g + (b.g - a.g) * t,
            a.b + (b.b - a.b) * t,
            a.a + (b.a - a.a) * t,
        )

    @staticmethod
    def blend(src: Color, dst: Color) -> Color:
        """Porter-Duff 'src over dst' alpha composite.  Returns clamped result."""
        out_a = src.a + dst.a * (1.0 - src.a)
        if out_a < 1e-9:
            return Color(0.0, 0.0, 0.0, 0.0)
        out_r = (src.r * src.a + dst.r * dst.a * (1.0 - src.a)) / out_a
        out_g = (src.g * src.a + dst.g * dst.a * (1.0 - src.a)) / out_a
        out_b = (src.b * src.a + dst.b * dst.a * (1.0 - src.a)) / out_a
        return Color(
            max(0.0, min(1.0, out_r)),
            max(0.0, min(1.0, out_g)),
            max(0.0, min(1.0, out_b)),
            max(0.0, min(1.0, out_a)),
        )

    def multiply(self, other: Color) -> Color:
        """Component-wise multiply.  Result clamped to [0, 1]."""
        return Color(
            max(0.0, min(1.0, self.r * other.r)),
            max(0.0, min(1.0, self.g * other.g)),
            max(0.0, min(1.0, self.b * other.b)),
            max(0.0, min(1.0, self.a * other.a)),
        )

    def add(self, other: Color) -> Color:
        """Component-wise additive mix.  Result clamped to [0, 1]."""
        return Color(
            max(0.0, min(1.0, self.r + other.r)),
            max(0.0, min(1.0, self.g + other.g)),
            max(0.0, min(1.0, self.b + other.b)),
            max(0.0, min(1.0, self.a + other.a)),
        )

    def with_alpha(self, a: float) -> Color:
        """Return copy with only alpha replaced."""
        return Color(self.r, self.g, self.b, a)

    def with_rgb(self, r: float, g: float, b: float) -> Color:
        """Return copy with RGB replaced, alpha preserved."""
        return Color(r, g, b, self.a)

    # ------------------------------------------------------------------ #
    # Predefined constants (defined after class body via class-level attrs)
    # ------------------------------------------------------------------ #


# Module-level constants assigned after class definition so frozen dataclass
# field defaults are not needed.
Color.WHITE = Color(1.0, 1.0, 1.0, 1.0)
Color.BLACK = Color(0.0, 0.0, 0.0, 1.0)
Color.TRANSPARENT = Color(0.0, 0.0, 0.0, 0.0)
Color.RED = Color(1.0, 0.0, 0.0, 1.0)
Color.GREEN = Color(0.0, 1.0, 0.0, 1.0)
Color.BLUE = Color(0.0, 0.0, 1.0, 1.0)
Color.YELLOW = Color(1.0, 1.0, 0.0, 1.0)
Color.CYAN = Color(0.0, 1.0, 1.0, 1.0)
Color.MAGENTA = Color(1.0, 0.0, 1.0, 1.0)
