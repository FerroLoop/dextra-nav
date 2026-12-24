# `dextra-nav`

Lightweight pure-vision UI navigation runtime, hardened **`action-schema-v2`** parser, automatic **2-step foveal zoom** loop, and **125 Hz neuromotor cursor bridge** for FerroLoop [Dextra 1.5](https://huggingface.co/collections/FerroLoop/dextra-15-6b2c662276e072060f40c988) and [Dextra 1.0](https://huggingface.co/collections/FerroLoop/dextra-10-6b1f1a705124cfa8755c5cd5) vision-language models.

- **Zero heavy training dependencies:** Core runtime depends only on `pydantic>=2.8`, `pillow`, and `httpx` (Python `>=3.10`).
- **Hardened `Dextra 1.5` Reference Parser:** Exact integer mass-conserving parallel `dt` resampling + bounded screen-bezel intermediate waypoint clamping (`[-100, 1100] → [0, 1000]`) + safe unpaired/unclosed `<think>` stripping (`99.97%` valid rate across `9,546` grounding samples; strict zero-tolerance mode available via `max_dt_length_delta=0, max_bezel_overshoot_grid=0`).
- **Turnkey OpenAI-Compatible Client:** Works out of the box with `vLLM`, `llama-server`, `Ollama`, `LM Studio`, and `SGLang`, handling visual cursor overlays, 2-step foveal zoom cropping, and exact pixel-snapped coordinate remapping automatically.
- **125 Hz Neuromotor Cursor Bridge:** Expands `Cursor 1.5` macro keyframes (`path` + `dt` + `hold`) into smooth centripetal Catmull-Rom micro-pointer streams with physiological 8–12 Hz tremor and exact endpoint lock.

---

## Published Models (`FerroLoop` Hugging Face Hub)

All models are Apache-2.0 (`gated: auto`) pure-vision multi-point cursor navigation models trained without DOM or accessibility-tree inputs. Collections: **[Dextra 1.5](https://huggingface.co/collections/FerroLoop/dextra-15-6b2c662276e072060f40c988)** · **[Dextra 1.0](https://huggingface.co/collections/FerroLoop/dextra-10-6b1f1a705124cfa8755c5cd5)**.

| Model | Active / Total | `SS-Pro-300` 2-Step Zoom | `SS-Pro` 1-Step Native | `OSWorld-G` Zoom / Native | `UI-Vision` Zoom / Native | `ScreenSpot-v2` | `InfoVQA-200` (EM / ANLS) | `transformers` Min |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**Dextra-1.5-26B-A4B-G4-Uncensored**](https://huggingface.co/FerroLoop/Dextra-1.5-26B-A4B-G4-Uncensored) | `~4B / 26B` MoE | **61.33%** | 40.23% | **70.78%** / **61.57%** | **50.67%** / 43.33% | 87.19% *(~92% clicks)* | **79.0% / 0.843** | `>=5.5.0` |
| [**Dextra-1.5-12B-G4-Uncensored**](https://huggingface.co/FerroLoop/Dextra-1.5-12B-G4-Uncensored) | `12B` Dense | **55.33%** | 26.50% | **63.92%** / **51.76%** | **45.33%** / **40.67%** | 86.48% *(88.1% clicks)* | 67.0% / 0.738 | `>=5.27.0` |
| [Dextra-1-26B-A4B-G4-Uncensored](https://huggingface.co/FerroLoop/Dextra-1-26B-A4B-G4-Uncensored) | `~4B / 26B` MoE | 60.33% | 38.71% | 70.00% / 58.04% | — / 43.33% | **90.80%** | 82.5% / 0.855 | `>=5.5.0` |
| [Dextra-1-12B-G4-Uncensored](https://huggingface.co/FerroLoop/Dextra-1-12B-G4-Uncensored) | `12B` Dense | 52.67% | 23.97% | 64.31% / 46.08% | — / 31.33% | 86.87% | 62.5% / 0.695 | `>=5.27.0` |

> **Benchmark note:** `Dextra-1.5-26B` (`~4B` active params) 2-step zoom (`61.33%`) surpasses single-pass dense `Fara1.5-27B` (`58.33%` matched `seed=42` native), while trailing `Fara1.5-27B`'s published 2-step zoom (`66.8%`). On `ScreenSpot-v2`, `Dextra 1.5`'s browser macros (`history_back`/`scroll`) trigger on some mobile prompts under the default web prompt; pass `surface="native_app", static_grounding=True` in `system_prompt_for_version()` for non-browser apps.

---

## Install

```bash
pip install git+https://github.com/FerroLoop/dextra-nav.git
```

For local Hugging Face `transformers` inference (`12B` uses `gemma4_unified`, requiring `transformers>=5.27.0`):

```bash
pip install "dextra-nav[transformers] @ git+https://github.com/FerroLoop/dextra-nav.git"
```

---

## Quickstart

### 1. Serve with vLLM / `llama-server` / Ollama & Predict (with Automatic 2-Step Zoom)

> **Serving tip:** Always pass `temperature=0.0` (greedy) and `max_tokens=384` (shipped `generation_config.json` inherits base sampling defaults). For `transformers` / `vLLM`, set vision budget `max_soft_tokens=560` (or `1120` for 4K / dense UIs).

```python
from PIL import Image
from dextra_nav import (
    ClickAction,
    CursorWaypoint,
    OpenAINavigationClient,
    ViewportGeometry,
    expand_path_to_micro_events,
)

screenshot = Image.open("screenshot.png").convert("RGB")

with OpenAINavigationClient(
    base_url="http://localhost:8000/v1",
    model="FerroLoop/Dextra-1.5-26B-A4B-G4-Uncensored",
) as client:
    step = client.predict(
        screenshot,
        instruction="Click the Export CSV button in the toolbar.",
        cursor=CursorWaypoint(x=0.2, y=0.2),
        surface="desktop",
        auto_zoom=True,  # Automatically executes 2-step native-resolution crop + coordinate remap
    )

print("Action:", step.prediction.action.kind, "| Used zoom:", step.used_zoom)
if isinstance(step.prediction.action, ClickAction):
    vp = ViewportGeometry(width=screenshot.width, height=screenshot.height)
    motion = expand_path_to_micro_events(step.prediction.action.path, vp, target_hz=125.0)
    print(f"Target px: {step.prediction.action.path.end.to_pixels(vp)} | {len(motion.events)} micro-events ({motion.total_duration_ms} ms)")
```

### 2. Local `transformers` Inference + Hardened Parser

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from dextra_nav import (
    CursorWaypoint,
    ViewportGeometry,
    decode_action_prediction_with_diagnostics,
    format_observation_text,
    render_cursor_overlay,
    system_prompt_for_version,
)

model_id = "FerroLoop/Dextra-1.5-26B-A4B-G4-Uncensored"  # or Dextra-1.5-12B-G4-Uncensored
processor = AutoProcessor.from_pretrained(model_id)
processor.image_processor.max_soft_tokens = 560  # Use 1120 for 4K / dense desktop screenshots

model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)

raw_img = Image.open("screenshot.png").convert("RGB")
cursor = CursorWaypoint(x=0.2, y=0.2)
img = render_cursor_overlay(raw_img, cursor)  # Dextra expects a visible cursor matching [cx, cy]

messages = [
    {"role": "system", "content": [{"type": "text", "text": system_prompt_for_version("v2")}]},
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img},
            {
                "type": "text",
                "text": format_observation_text(
                    viewport=ViewportGeometry(width=img.width, height=img.height),
                    cursor=cursor,
                    instruction="Click the Submit button.",
                    surface="web",
                ),
            },
        ],
    },
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,
).to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=384, do_sample=False)

raw_text = processor.decode(out[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=False)
decoded = decode_action_prediction_with_diagnostics(raw_text)
print(decoded.prediction.model_dump_json(indent=2))
```

### 3. CLI Usage

```bash
# Parse & validate raw model output from stdin (use --strict to disable dt/bezel repair)
echo '{"thought":"Click","action":{"kind":"click","target":[500,500],"path":[[200,200],[350,360],[500,500]],"dt":[90,110],"hold":75}}' | dextra-nav parse -

# Predict directly against a running OpenAI-compatible VLM server
dextra-nav predict --image screenshot.png --instruction "Click Save" --base-url http://localhost:8000/v1

# Export full JSON Schema for ActionPrediction
dextra-nav schema
```

---

## `action-schema-v2` Wire Format

All pointer coordinates use an integer `[0, 1000] × [0, 1000]` normalized grid (`[0, 0]` top-left, `[1000, 1000]` bottom-right). When zoomed, coordinates are crop-local and remapped back to full-frame via `ZoomAction.remap_action(action, viewport=vp)`.

| # | Action `kind` | Compact JSON Payload |
| :-: | --- | --- |
| 1 | `move` | `{"kind":"move","target":[tx,ty],"path":[[x0,y0],...,[tx,ty]],"dt":[...]}` |
| 2 | `click` | `{"kind":"click","target":[tx,ty],"path":[...],"dt":[...],"button":"left\|right\|middle","click_count":1\|2\|3,"hold":75}` |
| 3 | `drag` | `{"kind":"drag","start":[x0,y0],"target":[tx,ty],"path":[...],"dt":[...],"button":"left\|right\|middle"}` |
| 4 | `scroll` | `{"kind":"scroll","delta_x":0,"delta_y":360,"path":[...],"dt":[...]}` |
| 5 | `type_text` | `{"kind":"type_text","text":"...","press_enter":false,"clear_first":false}` |
| 6 | `key_press` | `{"kind":"key_press","keys":["Control","a"]}` |
| 7 | `wait` | `{"kind":"wait","duration_ms":500}` |
| 8 | `visit_url` | `{"kind":"visit_url","url":"https://..."}` |
| 9 | `history_back` | `{"kind":"history_back"}` |
| 10 | `web_search` | `{"kind":"web_search","query":"..."}` |
| 11 | `pause_and_memorize_fact` | `{"kind":"pause_and_memorize_fact","fact":"Concise fact for later."}` |
| 12 | `zoom` | `{"kind":"zoom","region":[x1,y1,x2,y2]}` |
| 13 | `terminate` | `{"kind":"terminate","status":"success\|infeasible\|failed","summary":"..."}` |

---

## License

Apache License 2.0 — Copyright 2026 FerroLoop. See [`LICENSE`](LICENSE).
