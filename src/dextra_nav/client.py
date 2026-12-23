"""OpenAI-compatible pure-vision client with automatic 2-step foveal zoom & hardened parsing.

Works out of the box with vLLM, llama-server (llama.cpp), Ollama, LM Studio, SGLang, or any
server exposing ``POST /v1/chat/completions`` with multimodal ``image_url`` support.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from PIL import Image

from dextra_nav.parser import (
    DEFAULT_MAX_BEZEL_OVERSHOOT_GRID,
    DEFAULT_MAX_DT_LENGTH_DELTA,
    decode_action_prediction_with_diagnostics,
)
from dextra_nav.prompting import (
    build_openai_messages,
    crop_image_for_zoom,
    format_observation_text,
    render_cursor_overlay,
    system_prompt_for_version,
)
from dextra_nav.schemas import (
    ActionDecodeResult,
    ActionPrediction,
    CursorWaypoint,
    SurfaceKind,
    ViewportGeometry,
    ZoomAction,
)


@dataclass(frozen=True)
class StepPrediction:
    """Complete result of a single navigation prediction (including optional 2-step zoom)."""

    decode_result: ActionDecodeResult
    raw_output: str
    used_zoom: bool = False
    zoom_region: tuple[float, float, float, float] | None = None
    pass1_raw_output: str | None = None

    @property
    def prediction(self) -> ActionPrediction:
        return self.decode_result.prediction


class OpenAINavigationClient:
    """Pure-vision Dextra client for OpenAI-compatible ``/v1/chat/completions`` endpoints."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8000/v1",
        model: str = "FerroLoop/Dextra-1.5-26B-A4B-G4-Uncensored",
        api_key: str = "EMPTY",
        schema_version: Literal["v1", "v2"] = "v2",
        temperature: float = 0.0,
        max_tokens: int = 384,
        timeout_s: float = 120.0,
        max_dt_length_delta: int = DEFAULT_MAX_DT_LENGTH_DELTA,
        max_bezel_overshoot_grid: int = DEFAULT_MAX_BEZEL_OVERSHOOT_GRID,
        image_format: Literal["PNG", "WEBP", "JPEG"] = "PNG",
        extra_body: dict[str, Any] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.schema_version = schema_version
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_dt_length_delta = max_dt_length_delta
        self.max_bezel_overshoot_grid = max_bezel_overshoot_grid
        self.image_format = image_format
        self.extra_body = dict(extra_body) if extra_body is not None else {}
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAINavigationClient:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _chat_completion(self, messages: list[dict[str, Any]]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        resp = self._client.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content)

    def predict(
        self,
        screenshot: Image.Image,
        instruction: str,
        *,
        cursor: CursorWaypoint | None = None,
        surface: SurfaceKind = "web",
        step_index: int = 0,
        memorized_facts: Sequence[str] = (),
        render_cursor: bool = True,
        auto_zoom: bool = True,
        static_grounding: bool = False,
        history_messages: Sequence[dict[str, Any]] = (),
    ) -> StepPrediction:
        """Predict the next pure-vision action, automatically executing 2-step foveal zoom."""
        viewport = ViewportGeometry(width=screenshot.width, height=screenshot.height)
        cur = cursor or CursorWaypoint(x=0.5, y=0.5)
        sys_prompt = system_prompt_for_version(
            self.schema_version, surface=surface, static_grounding=static_grounding
        )
        pass1_img = render_cursor_overlay(screenshot, cur) if render_cursor else screenshot
        pass1_text = format_observation_text(
            viewport=viewport,
            cursor=cur,
            instruction=instruction,
            step_index=step_index,
            surface=surface,
            memorized_facts=memorized_facts,
        )
        pass1_messages = build_openai_messages(
            system_prompt=sys_prompt,
            user_text=pass1_text,
            image=pass1_img,
            image_format=self.image_format,
            history_messages=history_messages,
        )
        raw1 = self._chat_completion(pass1_messages)
        res1 = decode_action_prediction_with_diagnostics(
            raw1,
            schema_version=self.schema_version,
            max_dt_length_delta=self.max_dt_length_delta,
            max_bezel_overshoot_grid=self.max_bezel_overshoot_grid,
        )
        if not (auto_zoom and isinstance(res1.prediction.action, ZoomAction)):
            return StepPrediction(decode_result=res1, raw_output=raw1)

        # Turn 2: native-resolution foveal crop + exact pixel-snapped coordinate remapping
        zoom_action = res1.prediction.action
        crop_img, crop_cursor, eff_region = crop_image_for_zoom(
            screenshot, zoom_action, cursor=cur, render_cursor=render_cursor
        )
        crop_viewport = ViewportGeometry(width=crop_img.width, height=crop_img.height)
        pass2_text = format_observation_text(
            viewport=crop_viewport,
            cursor=crop_cursor,
            instruction=instruction,
            step_index=step_index + 1,
            surface=surface,
            memorized_facts=memorized_facts,
            zoom_region=eff_region,
        )
        pass2_history = [
            *pass1_messages[1:],
            {"role": "assistant", "content": raw1},
        ]
        pass2_messages = build_openai_messages(
            system_prompt=sys_prompt,
            user_text=pass2_text,
            image=crop_img,
            image_format=self.image_format,
            history_messages=pass2_history,
        )
        raw2 = self._chat_completion(pass2_messages)
        res2 = decode_action_prediction_with_diagnostics(
            raw2,
            schema_version=self.schema_version,
            max_dt_length_delta=self.max_dt_length_delta,
            max_bezel_overshoot_grid=self.max_bezel_overshoot_grid,
        )
        remapped_action = zoom_action.remap_action(res2.prediction.action, viewport=viewport)
        remapped_pred = ActionPrediction(
            schema_version=res2.prediction.schema_version,
            thought=res2.prediction.thought,
            action=remapped_action,
        )
        remapped_res = res2.model_copy(update={"prediction": remapped_pred})
        return StepPrediction(
            decode_result=remapped_res,
            raw_output=raw2,
            used_zoom=True,
            zoom_region=eff_region,
            pass1_raw_output=raw1,
        )
