from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .math import Vec2

if TYPE_CHECKING:
    from .camera import Camera2D


@dataclass
class Layer:
    """
    A single rendering layer with parallax and visibility properties.

    Immutable identity (name) — all other fields are mutable at runtime.
    """
    name: str
    z_order: int
    parallax: float  # 0.0=screen-fixed, 1.0=camera-locked, <1.0=bg, >1.0=fg
    visible: bool = True
    opacity: float = 1.0
    _insertion_index: int = field(default=0, init=False, repr=False)


class LayerCompositor:
    """
    Manages ordered rendering layers with independent parallax scroll rates.

    Computes per-layer scroll offsets from camera position each tick.
    Does not render — supplies transform data to the renderer.

    Parallax offset formula: offset = camera_position * (1.0 - parallax_factor)
    """

    def __init__(self) -> None:
        self._layers: dict[str, Layer] = {}
        self._insertion_counter: int = 0

    def add_layer(
        self,
        name: str,
        z_order: int,
        parallax: float,
        visible: bool = True,
        opacity: float = 1.0,
    ) -> Layer:
        """
        Register a new layer.

        Raises ValueError if a layer with the same name already exists.
        Returns the created Layer instance.
        """
        if name in self._layers:
            raise ValueError(f"Layer '{name}' already exists in compositor")

        layer = Layer(
            name=name,
            z_order=z_order,
            parallax=parallax,
            visible=visible,
            opacity=opacity,
        )
        layer._insertion_index = self._insertion_counter
        self._insertion_counter += 1
        self._layers[name] = layer
        return layer

    def remove_layer(self, name: str) -> None:
        """
        Remove a layer by name.

        Raises KeyError if the layer does not exist.
        """
        if name not in self._layers:
            raise KeyError(f"Layer '{name}' not found in compositor")
        del self._layers[name]

    def get_layer(self, name: str) -> Layer:
        """
        Retrieve a layer by name.

        Raises KeyError if the layer does not exist.
        """
        if name not in self._layers:
            raise KeyError(f"Layer '{name}' not found in compositor")
        return self._layers[name]

    def get_sorted_layers(self) -> list[Layer]:
        """
        Return all layers sorted ascending by z_order.

        Ties in z_order are stable-sorted by insertion order.
        Invisible layers are included — renderer is responsible for skipping them.
        """
        return sorted(
            self._layers.values(),
            key=lambda l: (l.z_order, l._insertion_index),
        )

    def get_layer_offset(self, name: str, camera_position: Vec2) -> Vec2:
        """
        Compute the scroll offset for a layer at the given camera position.

        Formula: offset = camera_position * (1.0 - layer.parallax)

        Raises KeyError if the layer does not exist.
        """
        layer = self.get_layer(name)
        factor = 1.0 - layer.parallax
        return Vec2(camera_position.x * factor, camera_position.y * factor)

    def set_parallax(self, name: str, factor: float) -> None:
        """Update the parallax factor for a layer. Raises KeyError if not found."""
        self.get_layer(name).parallax = factor

    def set_visible(self, name: str, visible: bool) -> None:
        """Set visibility for a layer. Raises KeyError if not found."""
        self.get_layer(name).visible = visible

    def set_opacity(self, name: str, opacity: float) -> None:
        """Set opacity for a layer (0.0–1.0). Raises KeyError if not found."""
        self.get_layer(name).opacity = opacity

    def tick(self, camera: "Camera2D") -> None:
        """
        Advance compositor state for the current frame.

        Reads camera.position to update cached offsets for all layers.
        Called once per frame before the renderer reads layer data.
        """
        # Cache the camera position for use by get_layer_offset if needed.
        # Offset computation is deterministic from camera_position + parallax factor,
        # so no additional state needs to be stored — get_layer_offset recomputes on demand.
        self._last_camera_position = camera.position
