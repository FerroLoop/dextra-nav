"""End-to-end tests for dextra-nav parser, prompts, zoom remapping, kinematics, and client."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from dextra_nav import (
    SYSTEM_PROMPT_V2,
    ClickAction,
    CursorPath,
    CursorWaypoint,
    OpenAINavigationClient,
    ViewportGeometry,
    ZoomAction,
    clamp_intermediate_path_bezel,
    crop_image_for_zoom,
    decode_action_prediction_with_diagnostics,
    expand_path_to_micro_events,
    extract_thought_and_body,
    render_cursor_overlay,
    resample_parallel_dt,
    system_prompt_for_version,
)


def test_combined_bezel_clamp_and_dt_resample_preserves_target_and_fitts_mt() -> None:
    raw = json.dumps(
        {
            "thought": "Move near top-right bezel and click Close.",
            "action": {
                "kind": "click",
                "target": [996, 12],
                "path": [
                    [420, 500],
                    [680, 290],
                    [860, 120],
                    [960, 35],
                    [1018, -4],
                    [996, 12],
                ],
                "dt": [65, 80, 95, 160],  # 4 entries for 5 segments (off-by-1)
                "button": "left",
                "click_count": 1,
                "hold": 82,
            },
        }
    )
    res = decode_action_prediction_with_diagnostics(raw)
    assert res.path_clamped is True
    assert res.clamped_waypoint_count == 1
    assert res.max_clamped_overshoot_grid == 18
    assert res.dt_repaired is True
    assert res.original_dt_len == 4
    assert res.repaired_dt_len == 5
    act = res.prediction.action
    assert isinstance(act, ClickAction)
    assert act.path.end.to_grid_1000() == (996, 12)
    assert act.path.waypoints[-2].to_grid_1000() == (1000, 0)
    assert sum(int(wp.dt_ms or 0) for wp in act.path.waypoints[1:]) == 400
    assert act.hold_ms == 82

    # Strict mode rejects both
    with pytest.raises(ValueError):
        decode_action_prediction_with_diagnostics(
            raw, max_dt_length_delta=0, max_bezel_overshoot_grid=0
        )


def test_unpaired_and_unclosed_think_tags_never_leak_or_execute_ghost_json() -> None:
    # Qwen 4 prompt-prefilled `<think>` produces `...reasoning...</think>REAL_BODY`
    prefilled = (
        'I should not emit {"thought":"ghost","action":{"kind":"click","target":[10,10],'
        '"path":[[0,0],[10,10]]}}.</think>'
        '{"thought":"real","action":{"kind":"click","target":[500,500],'
        '"path":[[100,100],[300,300],[500,500]],"dt":[80,120],"hold":75}}'
    )
    thought, body = extract_thought_and_body(prefilled)
    assert thought is not None and "ghost" in thought
    assert body.startswith('{"thought":"real"')
    res = decode_action_prediction_with_diagnostics(prefilled)
    assert isinstance(res.prediction.action, ClickAction)
    assert res.prediction.action.path.end.to_grid_1000() == (500, 500)

    # Truncated unclosed <think> containing an example JSON must NOT execute the ghost action!
    truncated = (
        '<think>Maybe emit {"thought":"ghost","action":{"kind":"click","target":[10,10],'
        '"path":[[0,0],[10,10]]}} wait still thinking...'
    )
    _, trunc_body = extract_thought_and_body(truncated)
    assert trunc_body == ""
    with pytest.raises(ValueError, match="No JSON object found"):
        decode_action_prediction_with_diagnostics(truncated)

    # Reject hallucinated kind="drop"
    with pytest.raises(ValueError):
        decode_action_prediction_with_diagnostics('{"thought":"drop","action":{"kind":"drop"}}')


def test_zoom_effective_region_matches_pixel_box_without_drift() -> None:
    # Mobile 360x640 with narrow 0.03 region expands to min 28px width
    vp = ViewportGeometry(width=360, height=640)
    zoom = ZoomAction(region=(0.01, 0.02, 0.04, 0.05))
    left, top, right, bottom = zoom.to_pixel_box(vp)
    assert right - left == 28
    assert bottom - top == 28
    eff = zoom.effective_region(vp)
    assert eff == pytest.approx((left / 360.0, top / 640.0, right / 360.0, bottom / 640.0))

    # Center of crop maps exactly to center of pixel box
    center = zoom.remap_waypoint(CursorWaypoint(x=0.5, y=0.5), viewport=vp)
    px, py = center.to_pixels(vp)
    assert px == pytest.approx((left + right) / 2.0, abs=0.5)
    assert py == pytest.approx((top + bottom) / 2.0, abs=0.5)

    img = Image.new("RGB", (360, 640), (30, 40, 50))
    crop, crop_cur, crop_eff = crop_image_for_zoom(img, zoom, cursor=CursorWaypoint(x=0.5, y=0.5))
    assert crop.size == (28, 28)
    assert crop_cur == CursorWaypoint(x=0.12, y=0.12)
    assert crop_eff == eff


def test_micro_events_suppress_tremor_on_duplicate_corner_waypoints() -> None:
    clamped, count, max_ov = clamp_intermediate_path_bezel(
        [[200, 200], [1020, 1010], [1040, 1030], [1000, 1000]]
    )
    assert count == 2 and max_ov == 40
    path = CursorPath(
        waypoints=tuple(
            CursorWaypoint.from_grid_1000(x, y, dt_ms=0 if i == 0 else 80)
            for i, (x, y) in enumerate(clamped)
        )
    )
    vp = ViewportGeometry(width=1920, height=1080)
    motion = expand_path_to_micro_events(path, vp, target_hz=125.0, seed=42)
    assert motion.events[-1].x_px == 1920.0
    assert motion.events[-1].y_px == 1080.0
    assert motion.total_duration_ms == 240
    # Stationary clamped corner ticks stay pinned at (1920.0, 1080.0) without tremor drift
    tail = motion.events[-10:]
    assert all(ev.x_px == 1920.0 and ev.y_px == 1080.0 for ev in tail)


def test_surface_scoped_prompt_and_cursor_overlay() -> None:
    assert system_prompt_for_version("v2") == SYSTEM_PROMPT_V2
    desktop_prompt = system_prompt_for_version("v2", surface="desktop", static_grounding=True)
    assert "do NOT emit visit_url, history_back, or web_search" in desktop_prompt
    assert "Single-step grounding mode" in desktop_prompt

    img = Image.new("RGB", (640, 360), (20, 20, 20))
    rendered = render_cursor_overlay(img, CursorWaypoint(x=0.5, y=0.5))
    assert rendered.size == (640, 360)
    assert rendered.getpixel((320, 180)) != (20, 20, 20)


def test_openai_client_auto_two_step_zoom_loop() -> None:
    calls: list[dict[str, object]] = []
    responses = [
        json.dumps(
            {"thought": "Zoom in", "action": {"kind": "zoom", "region": [400, 400, 800, 800]}}
        ),
        json.dumps(
            {
                "thought": "Click center of crop",
                "action": {
                    "kind": "click",
                    "target": [500, 500],
                    "path": [[120, 120], [310, 310], [500, 500]],
                    "dt": [70, 90],
                    "button": "left",
                    "click_count": 1,
                    "hold": 75,
                },
            }
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        content = responses[len(calls) - 1]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handler)
    with (
        httpx.Client(transport=transport) as http_client,
        OpenAINavigationClient(
            base_url="http://mock.local/v1",
            model="FerroLoop/Dextra-1.5-26B-A4B-G4-Uncensored",
            http_client=http_client,
        ) as client,
    ):
        img = Image.new("RGB", (1000, 1000), (128, 128, 128))
        step = client.predict(img, "Click the Save icon.")

    assert len(calls) == 2
    assert step.used_zoom is True
    assert step.zoom_region == (0.4, 0.4, 0.8, 0.8)
    assert isinstance(step.prediction.action, ClickAction)
    # Crop center [500, 500] inside [0.4, 0.4, 0.8, 0.8] remaps to full-frame [600, 600]
    assert step.prediction.action.path.end.to_grid_1000() == (600, 600)
    assert resample_parallel_dt([80, 120], 3) == (53, 67, 80)
