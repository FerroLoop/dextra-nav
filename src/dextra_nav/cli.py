"""Lightweight CLI for parsing, validating, and running Dextra pure-vision predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from dextra_nav.client import OpenAINavigationClient
from dextra_nav.parser import (
    DEFAULT_MAX_BEZEL_OVERSHOOT_GRID,
    DEFAULT_MAX_DT_LENGTH_DELTA,
    decode_action_prediction_with_diagnostics,
)
from dextra_nav.schemas import ActionPrediction, CursorWaypoint


def _cmd_parse(args: argparse.Namespace) -> int:
    raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
    result = decode_action_prediction_with_diagnostics(
        raw,
        schema_version=args.schema_version,
        max_dt_length_delta=0 if args.strict else args.max_dt_length_delta,
        max_bezel_overshoot_grid=0 if args.strict else args.max_bezel_overshoot_grid,
    )
    print(result.model_dump_json(indent=2))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    img = Image.open(args.image).convert("RGB")
    cursor = CursorWaypoint.from_grid_1000(args.cursor_x, args.cursor_y)
    with OpenAINavigationClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        schema_version=args.schema_version,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    ) as client:
        step = client.predict(
            img,
            args.instruction,
            cursor=cursor,
            surface=args.surface,
            render_cursor=not args.no_cursor_overlay,
            auto_zoom=not args.no_auto_zoom,
            static_grounding=args.static_grounding,
        )
    out = {
        "used_zoom": step.used_zoom,
        "zoom_region": step.zoom_region,
        "dt_repaired": step.decode_result.dt_repaired,
        "path_clamped": step.decode_result.path_clamped,
        "prediction": step.prediction.model_dump(mode="json"),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_schema(_args: argparse.Namespace) -> int:
    print(json.dumps(ActionPrediction.model_json_schema(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dextra-nav",
        description="FerroLoop Dextra pure-vision UI navigation parser & OpenAI-compatible client.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser("parse", help="Parse and validate a raw Dextra JSON model output.")
    p_parse.add_argument(
        "input", nargs="?", default="-", help="Path to raw output or '-' for stdin."
    )
    p_parse.add_argument("--schema-version", choices=["v1", "v2"], default=None)
    p_parse.add_argument("--strict", action="store_true", help="Disable dt & bezel repairs.")
    p_parse.add_argument("--max-dt-length-delta", type=int, default=DEFAULT_MAX_DT_LENGTH_DELTA)
    p_parse.add_argument(
        "--max-bezel-overshoot-grid", type=int, default=DEFAULT_MAX_BEZEL_OVERSHOOT_GRID
    )
    p_parse.set_defaults(func=_cmd_parse)

    p_pred = sub.add_parser(
        "predict", help="Run a screenshot through an OpenAI-compatible Dextra server."
    )
    p_pred.add_argument("--image", required=True, help="Path to screenshot PNG/JPEG/WebP.")
    p_pred.add_argument("--instruction", required=True, help="Task instruction.")
    p_pred.add_argument("--base-url", default="http://localhost:8000/v1")
    p_pred.add_argument("--model", default="FerroLoop/Dextra-1.5-26B-A4B-G4-Uncensored")
    p_pred.add_argument("--api-key", default="EMPTY")
    p_pred.add_argument("--schema-version", choices=["v1", "v2"], default="v2")
    p_pred.add_argument("--surface", choices=["web", "desktop", "native_app"], default="web")
    p_pred.add_argument("--cursor-x", type=int, default=500, help="Cursor x in [0, 1000].")
    p_pred.add_argument("--cursor-y", type=int, default=500, help="Cursor y in [0, 1000].")
    p_pred.add_argument("--temperature", type=float, default=0.0)
    p_pred.add_argument("--max-tokens", type=int, default=384)
    p_pred.add_argument("--no-cursor-overlay", action="store_true")
    p_pred.add_argument("--no-auto-zoom", action="store_true")
    p_pred.add_argument("--static-grounding", action="store_true")
    p_pred.set_defaults(func=_cmd_predict)

    p_schema = sub.add_parser("schema", help="Print the JSON Schema for ActionPrediction.")
    p_schema.set_defaults(func=_cmd_schema)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
