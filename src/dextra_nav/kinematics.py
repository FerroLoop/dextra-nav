"""100-125 Hz stochastic neuromotor cursor bridge for Cursor 1.5 macro keyframes."""

from __future__ import annotations

import math
import random

from dextra_nav.schemas import (
    CursorPath,
    ExpandedCursorMotion,
    MicroPointerEvent,
    ViewportGeometry,
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def fitts_movement_time_ms(
    distance_norm: float,
    *,
    target_width_norm: float = 0.04,
    rng: random.Random | None = None,
) -> int:
    """Estimate human movement time (ms) from normalized distance via Fitts's Law."""
    gen = rng or random.Random(42)
    index_of_difficulty = math.log2(1.0 + max(0.0, distance_norm) / max(0.005, target_width_norm))
    mt = (140.0 + 135.0 * index_of_difficulty) * gen.uniform(0.88, 1.14)
    return max(80, min(2_400, round(mt)))


def _eval_catmull_rom_centripetal(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    t: float,
    *,
    alpha: float = 0.5,
) -> tuple[float, float]:
    def _knot(ti: float, a: tuple[float, float], b: tuple[float, float]) -> float:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        return ti + max(1e-4, d**alpha)

    t0 = 0.0
    t1 = _knot(t0, p0, p1)
    t2 = _knot(t1, p1, p2)
    t3 = _knot(t2, p2, p3)
    tau = t1 + _clamp01(t) * (t2 - t1)

    def _lerp(
        a: tuple[float, float], b: tuple[float, float], ta: float, tb: float
    ) -> tuple[float, float]:
        denom = max(1e-6, tb - ta)
        w = (tau - ta) / denom
        return ((1.0 - w) * a[0] + w * b[0], (1.0 - w) * a[1] + w * b[1])

    a1 = _lerp(p0, p1, t0, t1)
    a2 = _lerp(p1, p2, t1, t2)
    a3 = _lerp(p2, p3, t2, t3)
    b1 = _lerp(a1, a2, t0, t2)
    b2 = _lerp(a2, a3, t1, t3)
    return _lerp(b1, b2, t1, t2)


def expand_path_to_micro_events(
    path: CursorPath,
    viewport: ViewportGeometry,
    *,
    target_hz: float = 125.0,
    tremor_px: float = 1.2,
    seed: int | None = None,
) -> ExpandedCursorMotion:
    """Expand macro keyframes + ``dt`` into 100-125 Hz micro-events with physiological tremor.

    Honors VLM-predicted ``dt_ms`` timings when present, preserves exact endpoint arrival at
    ``path.end``, and suppresses tremor on degenerate zero-length segments (e.g., corner clamps).
    """
    rng = random.Random(seed)
    pts_px = [wp.to_pixels(viewport) for wp in path.waypoints]
    n = len(pts_px)
    if n == 1:
        ev0 = MicroPointerEvent(
            x_px=round(pts_px[0][0], 2), y_px=round(pts_px[0][1], 2), dt_ms=0
        )
        return ExpandedCursorMotion(
            events=(ev0,),
            pre_click_dwell_ms=rng.randint(32, 88),
            click_hold_ms=rng.randint(58, 126),
            total_duration_ms=0,
        )

    has_vlm_dt = all(wp.dt_ms is not None and wp.dt_ms > 0 for wp in path.waypoints[1:])
    if has_vlm_dt:
        seg_dts = [int(wp.dt_ms or 16) for wp in path.waypoints[1:]]
    else:
        total_est = fitts_movement_time_ms(path.direct_distance(), rng=rng)
        seg_lens = [max(1e-6, s) for s in path.segment_lengths()]
        len_sum = sum(seg_lens)
        weights = [
            (sl / len_sum) * (0.75 + 0.65 * (idx / max(1, n - 2)))
            for idx, sl in enumerate(seg_lens)
        ]
        w_sum = sum(weights)
        seg_dts = [max(12, round(total_est * (w / w_sum))) for w in weights]

    total_ms = sum(seg_dts)
    step_ms = max(8.0, 1000.0 / max(30.0, min(200.0, target_hz)))
    tremor_freq_hz = rng.uniform(8.2, 11.8)
    phase_x = rng.uniform(0.0, 2.0 * math.pi)
    phase_y = rng.uniform(0.0, 2.0 * math.pi)

    events: list[MicroPointerEvent] = [
        MicroPointerEvent(x_px=round(pts_px[0][0], 2), y_px=round(pts_px[0][1], 2), dt_ms=0)
    ]
    elapsed_ms = 0.0

    for seg_idx in range(n - 1):
        p0 = pts_px[max(0, seg_idx - 1)]
        p1 = pts_px[seg_idx]
        p2 = pts_px[seg_idx + 1]
        p3 = pts_px[min(n - 1, seg_idx + 2)]
        seg_dur = max(8, seg_dts[seg_idx])
        seg_dist_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        sub_count = max(1, round(seg_dur / step_ms))

        raw_ticks = [
            max(4.0, (seg_dur / sub_count) * rng.uniform(0.86, 1.14)) for _ in range(sub_count)
        ]
        tick_scale = seg_dur / sum(raw_ticks)
        int_ticks = [max(4, round(val * tick_scale)) for val in raw_ticks]
        diff = seg_dur - sum(int_ticks)
        if diff != 0 and int_ticks[-1] + diff >= 4:
            int_ticks[-1] += diff

        seg_t = 0.0
        seg_sum = float(sum(int_ticks))
        for k, tick_dt in enumerate(int_ticks):
            seg_t += tick_dt
            elapsed_ms += tick_dt
            t = 1.0 if k == sub_count - 1 else _clamp01(seg_t / seg_sum)
            is_endpoint = seg_idx == n - 2 and k == sub_count - 1
            if is_endpoint or seg_dist_px < 1e-6:
                fx, fy = p2[0], p2[1]
            else:
                bx, by = _eval_catmull_rom_centripetal(p0, p1, p2, p3, t)
                global_u = _clamp01(elapsed_ms / max(1.0, float(total_ms)))
                envelope = math.sin(math.pi * global_u) * math.sin(math.pi * t)
                t_sec = elapsed_ms / 1000.0
                ang = 2.0 * math.pi * tremor_freq_hz * t_sec
                jx = tremor_px * envelope * math.sin(ang + phase_x)
                jy = tremor_px * envelope * math.cos(ang + phase_y)
                fx = max(
                    float(viewport.origin_x),
                    min(float(viewport.origin_x + viewport.width), bx + jx),
                )
                fy = max(
                    float(viewport.origin_y),
                    min(float(viewport.origin_y + viewport.height), by + jy),
                )
            events.append(
                MicroPointerEvent(x_px=round(fx, 2), y_px=round(fy, 2), dt_ms=int(tick_dt))
            )

    return ExpandedCursorMotion(
        events=tuple(events),
        pre_click_dwell_ms=rng.randint(32, 88),
        click_hold_ms=rng.randint(58, 126),
        total_duration_ms=int(sum(ev.dt_ms for ev in events)),
    )
