"""Hardened Dextra 1.5 JSON codec with mass-conserving dt resampling & bezel clamping.

Handles:
- Paired, prompt-prefilled unpaired closing (e.g. Qwen 4 ``...CoT...</think>``), and
  truncated unclosed reasoning tags (``<think>``, ``<|channel>thought``) so thoughts never
  leak into answers or execute ghost JSON actions.
- Exact integer piecewise-constant mass-conserving ``dt`` resampling when a VLM miscounts
  ``len(dt)`` vs ``len(path) - 1`` within ``max_dt_length_delta`` (preserving total Fitts MT).
- Bounded screen-bezel clamping on intermediate waypoints ``path[1:-1]`` while strictly
  requiring ``start``, ``target``, ``path[0]``, and ``path[-1]`` inside ``[0, 1000]``.
- Zero-tolerance strict mode via ``max_dt_length_delta=0, max_bezel_overshoot_grid=0``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dextra_nav.schemas import (
    ActionDecodeResult,
    ActionPrediction,
    ClickAction,
    CursorPath,
    CursorWaypoint,
    DragAction,
    HistoryBackAction,
    KeyPressAction,
    MemorizeFactAction,
    MouseButton,
    MoveAction,
    ScrollAction,
    TerminateAction,
    TypeTextAction,
    UIAction,
    VisitUrlAction,
    WaitAction,
    WebSearchAction,
    ZoomAction,
)

GridCoord = Annotated[int, Field(ge=0, le=1000)]
GridPair = tuple[GridCoord, GridCoord]
GridRegion = tuple[GridCoord, GridCoord, GridCoord, GridCoord]
DtInterval = Annotated[int, Field(ge=1, le=5_000)]

_DT_MIN_MS = 1
_DT_MAX_MS = 5_000
_GRID_MIN = 0
_GRID_MAX = 1_000
_POINTER_ACTION_KINDS: frozenset[str] = frozenset({"move", "click", "drag", "scroll"})
DEFAULT_MAX_DT_LENGTH_DELTA = 2
DEFAULT_MAX_BEZEL_OVERSHOOT_GRID = 100

_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought\s*(.*?)<channel\|>", re.DOTALL)
_XML_THINK_RE = re.compile(r"<think>\s*(.*?)</think>", re.DOTALL | re.IGNORECASE)
_MUSE_SELF_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=self<\|message\|>(.*?)<\|eom\|>",
    re.DOTALL,
)
_MUSE_USER_PREFIX_RE = re.compile(
    r"^(?:<\|start\|>assistant)?\s*to=user<\|message\|>\s*",
    re.DOTALL,
)
_UNPAIRED_CLOSE_RE = re.compile(r"(?:</think>|<channel\|>)", re.IGNORECASE)
_UNCLOSED_OPEN_RE = re.compile(r"(?:<think>|<\|channel>thought)", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)
_STOP_TOKEN_RE = re.compile(
    r"(?:<end_of_turn>|<turn\|>|<\|im_end\|>|<\|endoftext\|>|<eos>|<\|return\|>|<\|eot_id\|>|<pad>)"
)


def strip_special_stop_tokens(raw_output: str) -> str:
    """Strip model EOS/turn-end/pad markers while preserving reasoning-channel tags."""
    return _STOP_TOKEN_RE.sub("", raw_output).strip()


def extract_thought_and_body(raw_output: str) -> tuple[str | None, str]:
    """Split reasoning traces from the final body, handling prefilled and truncated thoughts."""
    extracted: list[str] = []
    text = strip_special_stop_tokens(raw_output)

    for pattern in (_GEMMA_THOUGHT_RE, _XML_THINK_RE, _MUSE_SELF_RE):
        for match in pattern.finditer(text):
            chunk = match.group(1).strip()
            if chunk:
                extracted.append(chunk)
        text = pattern.sub("", text)

    # Prompt-prefilled thinking (e.g. Qwen 4 ending prompt with `<think>`) emits `...CoT...</think>`
    close_matches = list(_UNPAIRED_CLOSE_RE.finditer(text))
    if close_matches:
        last_close = close_matches[-1]
        prefix = text[: last_close.start()].strip()
        if prefix:
            extracted.append(prefix)
        text = text[last_close.end() :]

    # Truncated unclosed reasoning trace (`<think>...` or `<|channel>thought...`) has no valid body
    open_match = _UNCLOSED_OPEN_RE.search(text)
    if open_match is not None:
        dangling = text[open_match.end() :].strip()
        if dangling:
            extracted.append(dangling)
        text = text[: open_match.start()]

    text = _MUSE_USER_PREFIX_RE.sub("", text.strip())
    thought = "\n".join(extracted) if extracted else None
    return thought, text.strip()


def resample_parallel_dt(
    dt: Sequence[int],
    target_len: int,
    *,
    min_dt_ms: int = _DT_MIN_MS,
    max_dt_ms: int = _DT_MAX_MS,
) -> tuple[int, ...]:
    """Resample parallel per-segment ``dt`` onto ``target_len`` via mass-conserving integration."""
    if target_len < 0:
        raise ValueError(f"target_len must be >= 0 (got {target_len}).")
    if min_dt_ms < 1 or max_dt_ms < min_dt_ms:
        raise ValueError(f"Invalid dt bounds: [{min_dt_ms}, {max_dt_ms}].")
    if target_len == 0:
        return ()
    if not dt:
        raise ValueError("Cannot resample an empty dt sequence to a positive target_len.")

    cleaned: list[int] = []
    for val in dt:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"dt entries must be integers (got {val!r}).")
        if val < min_dt_ms or val > max_dt_ms:
            raise ValueError(f"dt entry {val} out of allowed bounds [{min_dt_ms}, {max_dt_ms}].")
        cleaned.append(val)

    src_len = len(cleaned)
    if src_len == target_len:
        return tuple(cleaned)

    out: list[int] = []
    rems: list[int] = []
    for i in range(target_len):
        t_lo = i * src_len
        t_hi = (i + 1) * src_len
        acc_num = 0
        j_start = t_lo // target_len
        j_end = min(src_len - 1, (t_hi - 1) // target_len)
        for j in range(j_start, j_end + 1):
            s_lo = j * target_len
            s_hi = (j + 1) * target_len
            overlap = min(t_hi, s_hi) - max(t_lo, s_lo)
            if overlap > 0:
                acc_num += cleaned[j] * overlap
        q, r = divmod(acc_num, target_len)
        clamped = max(min_dt_ms, min(max_dt_ms, q))
        out.append(clamped)
        rems.append(r if clamped == q else 0)

    target_total = max(target_len * min_dt_ms, min(target_len * max_dt_ms, sum(cleaned)))
    delta = target_total - sum(out)
    while delta > 0:
        eligible = [idx for idx, val in enumerate(out) if val < max_dt_ms]
        if not eligible:
            break
        if delta <= len(eligible):
            eligible.sort(key=lambda idx: (-rems[idx], idx))
            for idx in eligible[:delta]:
                out[idx] += 1
            delta = 0
        else:
            step = delta // len(eligible)
            applied = 0
            for idx in eligible:
                inc = min(step, max_dt_ms - out[idx])
                out[idx] += inc
                applied += inc
            delta -= applied

    while delta < 0:
        eligible = [idx for idx, val in enumerate(out) if val > min_dt_ms]
        if not eligible:
            break
        need = -delta
        if need <= len(eligible):
            eligible.sort(key=lambda idx: (rems[idx], idx))
            for idx in eligible[:need]:
                out[idx] -= 1
            delta = 0
        else:
            step = need // len(eligible)
            applied = 0
            for idx in eligible:
                dec = min(step, out[idx] - min_dt_ms)
                out[idx] -= dec
                applied += dec
            delta += applied

    return tuple(out)


def _is_int_grid_pair(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(coord, int) and not isinstance(coord, bool) for coord in value)
    )


def _in_grid_bounds(pair: Sequence[int]) -> bool:
    return _GRID_MIN <= pair[0] <= _GRID_MAX and _GRID_MIN <= pair[1] <= _GRID_MAX


def clamp_intermediate_path_bezel(
    path: Sequence[Sequence[int]],
    *,
    max_overshoot_grid: int = DEFAULT_MAX_BEZEL_OVERSHOOT_GRID,
) -> tuple[tuple[GridPair, ...], int, int]:
    """Clamp bounded screen-bezel overshoot on intermediate waypoints ``path[1:-1]``."""
    if max_overshoot_grid < 0:
        raise ValueError(f"max_overshoot_grid must be >= 0 (got {max_overshoot_grid}).")
    if len(path) < 3:
        raise ValueError(f"Path must have at least 3 waypoints (got {len(path)}).")
    if not all(_is_int_grid_pair(pt) for pt in path):
        raise ValueError("All path waypoints must be integer [x, y] pairs.")
    if not _in_grid_bounds(path[0]) or not _in_grid_bounds(path[-1]):
        raise ValueError("Start and end waypoints must already lie strictly within [0, 1000].")

    out: list[GridPair] = [(int(path[0][0]), int(path[0][1]))]
    clamped_count = 0
    max_seen = 0
    for pt in path[1:-1]:
        x, y = int(pt[0]), int(pt[1])
        ov = max(0, _GRID_MIN - x, x - _GRID_MAX, _GRID_MIN - y, y - _GRID_MAX)
        if ov > max_overshoot_grid:
            raise ValueError(
                f"Intermediate waypoint [{x}, {y}] exceeds allowed bezel overshoot "
                f"({ov} > {max_overshoot_grid})."
            )
        if ov > 0:
            clamped_count += 1
            max_seen = max(max_seen, ov)
            out.append((max(_GRID_MIN, min(_GRID_MAX, x)), max(_GRID_MIN, min(_GRID_MAX, y))))
        else:
            out.append((x, y))
    out.append((int(path[-1][0]), int(path[-1][1])))
    return tuple(out), clamped_count, max_seen


def _validate_parallel_dt(
    path: Sequence[GridPair] | None, dt: Sequence[int] | None, *, kind: str
) -> None:
    if dt is None:
        return
    if path is None:
        raise ValueError(f"{kind} cannot provide dt without path.")
    if len(dt) != len(path) - 1:
        raise ValueError(
            f"{kind} parallel dt length ({len(dt)}) must equal len(path) - 1 ({len(path) - 1})."
        )


class _CompactMove(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["move"] = "move"
    target: GridPair | None = None
    path: Annotated[tuple[GridPair, ...], Field(min_length=1, max_length=64)]
    dt: tuple[DtInterval, ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> _CompactMove:
        _validate_parallel_dt(self.path, self.dt, kind="move")
        return self


class _CompactClick(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["click"] = "click"
    target: GridPair | None = None
    path: Annotated[tuple[GridPair, ...], Field(min_length=1, max_length=64)]
    dt: tuple[DtInterval, ...] | None = None
    button: MouseButton = "left"
    click_count: Annotated[int, Field(ge=1, le=3)] = 1
    hold: Annotated[int, Field(ge=0, le=2_000)] | None = None

    @model_validator(mode="after")
    def _check(self) -> _CompactClick:
        _validate_parallel_dt(self.path, self.dt, kind="click")
        return self


class _CompactDrag(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["drag"] = "drag"
    start: GridPair | None = None
    target: GridPair | None = None
    path: Annotated[tuple[GridPair, ...], Field(min_length=2, max_length=64)]
    dt: tuple[DtInterval, ...] | None = None
    button: MouseButton = "left"

    @model_validator(mode="after")
    def _check(self) -> _CompactDrag:
        _validate_parallel_dt(self.path, self.dt, kind="drag")
        return self


class _CompactScroll(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["scroll"] = "scroll"
    delta_x: Annotated[int, Field(ge=-5_000, le=5_000)] = 0
    delta_y: Annotated[int, Field(ge=-5_000, le=5_000)] = 0
    path: Annotated[tuple[GridPair, ...], Field(min_length=1, max_length=64)] | None = None
    dt: tuple[DtInterval, ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> _CompactScroll:
        if self.delta_x == 0 and self.delta_y == 0:
            raise ValueError("Scroll action requires delta_x != 0 or delta_y != 0.")
        _validate_parallel_dt(self.path, self.dt, kind="scroll")
        return self


class _CompactZoom(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["zoom"] = "zoom"
    region: GridRegion

    @model_validator(mode="after")
    def _check(self) -> _CompactZoom:
        x1, y1, x2, y2 = self.region
        if not (x1 < x2 and y1 < y2):
            raise ValueError("zoom region requires x1 < x2 and y1 < y2.")
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            raise ValueError("zoom region span must be >= 20 grid units on each axis.")
        return self


_CompactAction = Annotated[
    _CompactMove
    | _CompactClick
    | _CompactDrag
    | _CompactScroll
    | TypeTextAction
    | KeyPressAction
    | WaitAction
    | VisitUrlAction
    | HistoryBackAction
    | WebSearchAction
    | MemorizeFactAction
    | _CompactZoom
    | TerminateAction,
    Field(discriminator="kind"),
]


class _CompactPrediction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    thought: str | None = None
    action: _CompactAction


def _clamp_payload_bezel(
    payload: dict[str, Any], *, max_bezel_overshoot_grid: int
) -> tuple[dict[str, Any], bool, int, int]:
    if max_bezel_overshoot_grid <= 0:
        return payload, False, 0, 0
    action = payload.get("action")
    if not isinstance(action, dict) or action.get("kind") not in _POINTER_ACTION_KINDS:
        return payload, False, 0, 0
    raw_path = action.get("path")
    if not isinstance(raw_path, list) or len(raw_path) < 3:
        return payload, False, 0, 0
    for ep_key in ("start", "target"):
        if ep_key in action and action[ep_key] is not None:
            ep = action[ep_key]
            if not _is_int_grid_pair(ep) or not _in_grid_bounds(ep):
                return payload, False, 0, 0
    if not all(_is_int_grid_pair(pt) for pt in raw_path):
        return payload, False, 0, 0
    if not _in_grid_bounds(raw_path[0]) or not _in_grid_bounds(raw_path[-1]):
        return payload, False, 0, 0
    if all(_in_grid_bounds(pt) for pt in raw_path[1:-1]):
        return payload, False, 0, 0
    try:
        clamped_path, count, max_ov = clamp_intermediate_path_bezel(
            raw_path, max_overshoot_grid=max_bezel_overshoot_grid
        )
    except ValueError:
        return payload, False, 0, 0
    if count == 0:
        return payload, False, 0, 0
    updated_action = dict(action)
    updated_action["path"] = [[x, y] for x, y in clamped_path]
    updated_payload = dict(payload)
    updated_payload["action"] = updated_action
    return updated_payload, True, count, max_ov


def _repair_payload_dt(
    payload: dict[str, Any], *, max_dt_length_delta: int
) -> tuple[dict[str, Any], bool, int | None, int | None]:
    if max_dt_length_delta <= 0:
        return payload, False, None, None
    action = payload.get("action")
    if not isinstance(action, dict) or action.get("kind") not in _POINTER_ACTION_KINDS:
        return payload, False, None, None
    raw_path = action.get("path")
    raw_dt = action.get("dt")
    if not isinstance(raw_path, list) or not isinstance(raw_dt, list) or len(raw_path) < 2:
        return payload, False, None, None
    expected_len = len(raw_path) - 1
    actual_len = len(raw_dt)
    if actual_len == expected_len or actual_len == 0:
        return payload, False, None, None
    allowed_delta = min(max_dt_length_delta, 1) if expected_len <= 2 else max_dt_length_delta
    if abs(actual_len - expected_len) > allowed_delta:
        return payload, False, None, None
    try:
        resampled = resample_parallel_dt(raw_dt, expected_len)
    except ValueError:
        return payload, False, None, None
    updated_action = dict(action)
    updated_action["dt"] = list(resampled)
    updated_payload = dict(payload)
    updated_payload["action"] = updated_action
    return updated_payload, True, actual_len, expected_len


def _iter_balanced_json_objects(text: str) -> list[str]:
    objects: list[str] = []
    depth = 0
    start_idx: int | None = None
    in_string = False
    escape = False
    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                objects.append(text[start_idx : idx + 1])
                start_idx = None
    return objects


def _extract_json_candidates(body: str) -> list[str]:
    candidates: list[str] = []
    for m in _FENCE_RE.finditer(body):
        block = m.group(1).strip()
        if block.startswith("{"):
            candidates.append(block)
        else:
            candidates.extend(_iter_balanced_json_objects(block))
    candidates.extend(_iter_balanced_json_objects(body))
    seen: set[str] = set()
    unique: list[str] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            unique.append(cand)
    return unique


def _compact_path_to_canonical(
    pts: Sequence[GridPair], dt: Sequence[int] | None
) -> CursorPath:
    wps: list[CursorWaypoint] = []
    for idx, (gx, gy) in enumerate(pts):
        seg_dt = 0 if (dt is not None and idx == 0) else (dt[idx - 1] if dt is not None else None)
        wps.append(CursorWaypoint.from_grid_1000(gx, gy, dt_ms=seg_dt))
    return CursorPath(waypoints=tuple(wps))


def _compact_to_canonical(
    compact: _CompactPrediction,
    *,
    extracted_thought: str | None,
    schema_version: Literal["v1", "v2"] | None,
) -> ActionPrediction:
    act = compact.action
    canonical: UIAction
    uses_v2 = False
    if isinstance(act, _CompactMove):
        uses_v2 = act.dt is not None
        canonical = MoveAction(path=_compact_path_to_canonical(act.path, act.dt))
    elif isinstance(act, _CompactClick):
        uses_v2 = act.dt is not None or act.hold is not None
        canonical = ClickAction(
            path=_compact_path_to_canonical(act.path, act.dt),
            button=act.button,
            click_count=act.click_count,
            hold_ms=int(act.hold or 0),
        )
    elif isinstance(act, _CompactDrag):
        uses_v2 = act.dt is not None
        canonical = DragAction(
            path=_compact_path_to_canonical(act.path, act.dt), button=act.button
        )
    elif isinstance(act, _CompactScroll):
        uses_v2 = act.dt is not None
        canonical = ScrollAction(
            delta_x=act.delta_x,
            delta_y=act.delta_y,
            path=_compact_path_to_canonical(act.path, act.dt) if act.path is not None else None,
        )
    elif isinstance(act, _CompactZoom):
        uses_v2 = True
        x1, y1, x2, y2 = act.region
        canonical = ZoomAction(
            region=(
                round(x1 / 1000.0, 6),
                round(y1 / 1000.0, 6),
                round(x2 / 1000.0, 6),
                round(y2 / 1000.0, 6),
            )
        )
    else:
        uses_v2 = isinstance(
            act, (VisitUrlAction, HistoryBackAction, WebSearchAction, MemorizeFactAction)
        )
        canonical = act

    resolved_version: Literal["v1", "v2"] = (
        schema_version if schema_version is not None else ("v2" if uses_v2 else "v1")
    )
    thought = compact.thought if compact.thought is not None else extracted_thought
    return ActionPrediction(schema_version=resolved_version, thought=thought, action=canonical)


def decode_action_prediction_with_diagnostics(
    raw_output: str,
    *,
    schema_version: Literal["v1", "v2"] | None = None,
    max_dt_length_delta: int = DEFAULT_MAX_DT_LENGTH_DELTA,
    max_bezel_overshoot_grid: int = DEFAULT_MAX_BEZEL_OVERSHOOT_GRID,
) -> ActionDecodeResult:
    """Decode raw VLM output into a validated ``ActionPrediction`` with repair diagnostics."""
    extracted_thought, body = extract_thought_and_body(raw_output)
    candidates = _extract_json_candidates(body)
    if not candidates:
        raise ValueError(f"No JSON object found in model output: {raw_output[:240]!r}")

    last_error: Exception | None = None
    for cand in reversed(candidates):
        try:
            raw_obj = json.loads(cand)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(raw_obj, dict):
            last_error = ValueError("Top-level JSON must be an object.")
            continue

        # Normalize bare action dicts without outer wrapper if needed
        payload: dict[str, Any] = (
            raw_obj if "action" in raw_obj else {"thought": None, "action": raw_obj}
        )
        clamped_payload, path_clamped, clamped_cnt, max_ov = _clamp_payload_bezel(
            payload, max_bezel_overshoot_grid=max_bezel_overshoot_grid
        )
        repaired_payload, dt_repaired, orig_dt_len, rep_dt_len = _repair_payload_dt(
            clamped_payload, max_dt_length_delta=max_dt_length_delta
        )
        try:
            compact = _CompactPrediction.model_validate(repaired_payload)
            prediction = _compact_to_canonical(
                compact,
                extracted_thought=extracted_thought,
                schema_version=schema_version,
            )
            return ActionDecodeResult(
                prediction=prediction,
                dt_repaired=dt_repaired,
                original_dt_len=orig_dt_len,
                repaired_dt_len=rep_dt_len,
                path_clamped=path_clamped,
                clamped_waypoint_count=clamped_cnt,
                max_clamped_overshoot_grid=max_ov,
            )
        except (ValidationError, ValueError) as exc:
            last_error = exc
            continue

    raise ValueError(f"Failed to validate action prediction JSON: {last_error}") from last_error


def decode_action_prediction(
    raw_output: str,
    *,
    schema_version: Literal["v1", "v2"] | None = None,
    max_dt_length_delta: int = DEFAULT_MAX_DT_LENGTH_DELTA,
    max_bezel_overshoot_grid: int = DEFAULT_MAX_BEZEL_OVERSHOOT_GRID,
) -> ActionPrediction:
    """Decode raw VLM output into a validated canonical ``ActionPrediction``."""
    return decode_action_prediction_with_diagnostics(
        raw_output,
        schema_version=schema_version,
        max_dt_length_delta=max_dt_length_delta,
        max_bezel_overshoot_grid=max_bezel_overshoot_grid,
    ).prediction
