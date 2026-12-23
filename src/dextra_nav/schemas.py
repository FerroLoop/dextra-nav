"""Strict Pydantic v2 schemas for Dextra pure-vision UI navigation (action-schema-v1 & v2)."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

MouseButton = Literal["left", "right", "middle"]
SurfaceKind = Literal["web", "desktop", "native_app"]


class ViewportGeometry(BaseModel):
    """Screen or browser viewport geometry used to map normalized [0, 1] coordinates to pixels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    width: PositiveInt
    height: PositiveInt
    device_scale_factor: Annotated[float, Field(gt=0.0, le=8.0)] = 1.0
    origin_x: int = 0
    origin_y: int = 0


class CursorWaypoint(BaseModel):
    """Single normalized [0, 1] cursor waypoint with optional per-segment timing (ms)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: Annotated[float, Field(ge=0.0, le=1.0)]
    y: Annotated[float, Field(ge=0.0, le=1.0)]
    dt_ms: Annotated[int, Field(ge=0, le=5_000)] | None = None

    def to_grid_1000(self) -> tuple[int, int]:
        """Convert normalized [0, 1] coordinates to integer [0, 1000] prompt grid."""
        return (round(self.x * 1000.0), round(self.y * 1000.0))

    def to_pixels(self, viewport: ViewportGeometry) -> tuple[float, float]:
        """Convert normalized [0, 1] coordinates to absolute screen/viewport pixels."""
        return (
            float(viewport.origin_x) + self.x * float(viewport.width),
            float(viewport.origin_y) + self.y * float(viewport.height),
        )

    @classmethod
    def from_grid_1000(cls, gx: int, gy: int, *, dt_ms: int | None = None) -> CursorWaypoint:
        """Create a normalized waypoint from integer [0, 1000] grid coordinates."""
        return cls(x=round(gx / 1000.0, 6), y=round(gy / 1000.0, 6), dt_ms=dt_ms)


class CursorPath(BaseModel):
    """Ordered sequence of multi-point cursor waypoints (human-like macro keyframes)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    waypoints: Annotated[tuple[CursorWaypoint, ...], Field(min_length=1, max_length=64)]

    @property
    def start(self) -> CursorWaypoint:
        return self.waypoints[0]

    @property
    def end(self) -> CursorWaypoint:
        return self.waypoints[-1]

    def segment_lengths(self) -> tuple[float, ...]:
        return tuple(
            math.hypot(b.x - a.x, b.y - a.y)
            for a, b in zip(self.waypoints, self.waypoints[1:], strict=False)
        )

    def direct_distance(self) -> float:
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)


class MoveAction(BaseModel):
    """Move/hover cursor along a multi-point path."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["move"] = "move"
    path: CursorPath


class ClickAction(BaseModel):
    """Move along a multi-point path and click at ``path.end``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["click"] = "click"
    path: CursorPath
    button: MouseButton = "left"
    click_count: Annotated[int, Field(ge=1, le=3)] = 1
    hold_ms: Annotated[int, Field(ge=0, le=2_000)] = 0


class DragAction(BaseModel):
    """Press at ``path.start``, drag along ``path``, and release/drop at ``path.end``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["drag"] = "drag"
    path: CursorPath
    button: MouseButton = "left"

    @model_validator(mode="after")
    def _validate_drag_waypoints(self) -> DragAction:
        if len(self.path.waypoints) < 2:
            raise ValueError("DragAction requires at least 2 waypoints (start and drop target).")
        return self


class ScrollAction(BaseModel):
    """Scroll horizontally/vertically, optionally moving cursor into position first."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["scroll"] = "scroll"
    delta_x: Annotated[int, Field(ge=-5_000, le=5_000)] = 0
    delta_y: Annotated[int, Field(ge=-5_000, le=5_000)] = 0
    path: CursorPath | None = None

    @model_validator(mode="after")
    def _validate_nonzero_delta(self) -> ScrollAction:
        if self.delta_x == 0 and self.delta_y == 0:
            raise ValueError("ScrollAction requires delta_x != 0 or delta_y != 0.")
        return self


class TypeTextAction(BaseModel):
    """Type text into the currently focused UI element."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["type_text"] = "type_text"
    text: Annotated[str, Field(min_length=1)]
    press_enter: bool = False
    clear_first: bool = False


class KeyPressAction(BaseModel):
    """Press a key or key chord (e.g. ``['Control', 'a']``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["key_press"] = "key_press"
    keys: Annotated[tuple[str, ...], Field(min_length=1, max_length=6)]

    @field_validator("keys")
    @classmethod
    def _validate_non_empty_keys(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(k.strip() for k in value if k.strip())
        if len(cleaned) != len(value):
            raise ValueError("KeyPressAction.keys cannot contain empty strings.")
        return cleaned


class WaitAction(BaseModel):
    """Pause for UI settle, animation, or network completion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["wait"] = "wait"
    duration_ms: Annotated[int, Field(ge=50, le=30_000)] = 500


class VisitUrlAction(BaseModel):
    """Navigate browser directly to an HTTP(S) URL (v2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["visit_url"] = "visit_url"
    url: Annotated[str, Field(min_length=1, max_length=2_048)]

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith(("http://", "https://")):
            raise ValueError("VisitUrlAction.url must start with 'http://' or 'https://'.")
        return stripped


class HistoryBackAction(BaseModel):
    """Navigate one step back in browser history (v2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["history_back"] = "history_back"


class WebSearchAction(BaseModel):
    """Execute a web search query (v2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["web_search"] = "web_search"
    query: Annotated[str, Field(min_length=1, max_length=512)]

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("WebSearchAction.query cannot be blank.")
        return stripped


class MemorizeFactAction(BaseModel):
    """Store a concise fact into cross-step working memory (v2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["pause_and_memorize_fact"] = "pause_and_memorize_fact"
    fact: Annotated[str, Field(min_length=1, max_length=512)]

    @field_validator("fact")
    @classmethod
    def _strip_fact(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("MemorizeFactAction.fact cannot be blank.")
        return stripped


class ZoomAction(BaseModel):
    """Request a native-resolution foveal crop over normalized ``(x1, y1, x2, y2)`` (v2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["zoom"] = "zoom"
    region: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _validate_region(self) -> ZoomAction:
        x1, y1, x2, y2 = self.region
        if not all(math.isfinite(c) for c in self.region):
            raise ValueError("ZoomAction region coordinates must be finite numbers.")
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(
                "ZoomAction region must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1."
            )
        if (x2 - x1) < 0.02 or (y2 - y1) < 0.02:
            raise ValueError("ZoomAction region span must be at least 0.02 on each axis.")
        if (x2 - x1) >= 0.999 and (y2 - y1) >= 0.999:
            raise ValueError("ZoomAction region must crop a sub-region, not the full frame.")
        return self

    def to_pixel_box(self, viewport: ViewportGeometry) -> tuple[int, int, int, int]:
        """Convert normalized zoom region to image-relative pixel box ``(l, t, r, b)``."""
        x1, y1, x2, y2 = self.region
        left = max(0, min(viewport.width - 1, round(x1 * viewport.width)))
        top = max(0, min(viewport.height - 1, round(y1 * viewport.height)))
        right = max(left + 1, min(viewport.width, round(x2 * viewport.width)))
        bottom = max(top + 1, min(viewport.height, round(y2 * viewport.height)))
        min_w = min(viewport.width, 28)
        min_h = min(viewport.height, 28)
        if (right - left) < min_w:
            cx = (left + right) // 2
            left = max(0, min(viewport.width - min_w, cx - min_w // 2))
            right = left + min_w
        if (bottom - top) < min_h:
            cy = (top + bottom) // 2
            top = max(0, min(viewport.height - min_h, cy - min_h // 2))
            bottom = top + min_h
        return (left, top, right, bottom)

    def effective_region(
        self, viewport: ViewportGeometry | None = None
    ) -> tuple[float, float, float, float]:
        """Return actual pixel-snapped normalized region matching ``to_pixel_box(viewport)``."""
        if viewport is None:
            return self.region
        left, top, right, bottom = self.to_pixel_box(viewport)
        return (
            left / float(viewport.width),
            top / float(viewport.height),
            right / float(viewport.width),
            bottom / float(viewport.height),
        )

    def remap_waypoint(
        self,
        crop_wp: CursorWaypoint,
        *,
        viewport: ViewportGeometry | None = None,
    ) -> CursorWaypoint:
        """Map a normalized crop-local waypoint back to full-viewport ``[0, 1]``."""
        x1, y1, x2, y2 = self.effective_region(viewport)
        full_x = max(0.0, min(1.0, x1 + crop_wp.x * (x2 - x1)))
        full_y = max(0.0, min(1.0, y1 + crop_wp.y * (y2 - y1)))
        return CursorWaypoint(x=round(full_x, 6), y=round(full_y, 6), dt_ms=crop_wp.dt_ms)

    def remap_action(
        self,
        action: UIAction,
        *,
        viewport: ViewportGeometry | None = None,
    ) -> UIAction:
        """Remap any pointer action predicted in crop-local space back to full viewport."""
        if isinstance(action, MoveAction):
            return MoveAction(
                path=CursorPath(
                    waypoints=tuple(
                        self.remap_waypoint(wp, viewport=viewport) for wp in action.path.waypoints
                    )
                )
            )
        if isinstance(action, ClickAction):
            return ClickAction(
                path=CursorPath(
                    waypoints=tuple(
                        self.remap_waypoint(wp, viewport=viewport) for wp in action.path.waypoints
                    )
                ),
                button=action.button,
                click_count=action.click_count,
                hold_ms=action.hold_ms,
            )
        if isinstance(action, DragAction):
            return DragAction(
                path=CursorPath(
                    waypoints=tuple(
                        self.remap_waypoint(wp, viewport=viewport) for wp in action.path.waypoints
                    )
                ),
                button=action.button,
            )
        if isinstance(action, ScrollAction) and action.path is not None:
            return ScrollAction(
                delta_x=action.delta_x,
                delta_y=action.delta_y,
                path=CursorPath(
                    waypoints=tuple(
                        self.remap_waypoint(wp, viewport=viewport) for wp in action.path.waypoints
                    )
                ),
            )
        return action


class TerminateAction(BaseModel):
    """Conclude the task with a reported status and concise outcome summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["terminate"] = "terminate"
    status: Literal["success", "infeasible", "failed"]
    summary: Annotated[str, Field(min_length=1)]

    @field_validator("summary")
    @classmethod
    def _strip_summary(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("TerminateAction.summary cannot be blank.")
        return stripped


UIAction = Annotated[
    MoveAction
    | ClickAction
    | DragAction
    | ScrollAction
    | TypeTextAction
    | KeyPressAction
    | WaitAction
    | VisitUrlAction
    | HistoryBackAction
    | WebSearchAction
    | MemorizeFactAction
    | ZoomAction
    | TerminateAction,
    Field(discriminator="kind"),
]


class ActionPrediction(BaseModel):
    """Canonical structured output predicted by a Dextra pure-vision navigation model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["v1", "v2"] = "v2"
    thought: str | None = None
    action: UIAction

    @model_validator(mode="after")
    def _validate_schema_version_gate(self) -> ActionPrediction:
        if self.schema_version == "v1" and isinstance(
            self.action,
            (VisitUrlAction, HistoryBackAction, WebSearchAction, MemorizeFactAction, ZoomAction),
        ):
            raise ValueError(
                f"Action kind '{self.action.kind}' requires schema_version='v2'."
            )
        return self


class ActionDecodeResult(BaseModel):
    """Decoded canonical action together with inference-time repair diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prediction: ActionPrediction
    dt_repaired: bool = False
    original_dt_len: int | None = None
    repaired_dt_len: int | None = None
    path_clamped: bool = False
    clamped_waypoint_count: NonNegativeInt = 0
    max_clamped_overshoot_grid: NonNegativeInt = 0


class MicroPointerEvent(BaseModel):
    """Single 100-125 Hz interpolated micro-pointer move event in pixel coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x_px: float
    y_px: float
    dt_ms: NonNegativeInt


class ExpandedCursorMotion(BaseModel):
    """Expanded micro-event stream plus pre-click dwell and button hold duration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    events: tuple[MicroPointerEvent, ...]
    pre_click_dwell_ms: NonNegativeInt
    click_hold_ms: NonNegativeInt
    total_duration_ms: NonNegativeInt
