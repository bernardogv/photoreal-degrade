# photoreal-degrade

Post-processing and workflow tooling for making AI-generated images and video **read as phone-captured, not rendered** — the last mile of photorealism that diffusion models consistently miss.

The core insight (measured, not vibes — background in [comfyui-mcp's realism findings](https://github.com/bernardogv/comfyui-mcp/blob/main/docs/realism-findings.md)): *film emulation* (grain, halation, vignette) makes generated stills look **vintage**, not real. What actually sells "someone shot this on a phone" is a different signal entirely — fine neutral **sensor noise**, chroma subsampling, and compression artifacts. Modern viewers calibrate "real" against smartphone output, and smartphones are crisp, bright, and subtly compressed.

## Tools

- **`degrade.py`** — video degrade pass: takes generated footage (e.g. from an i2v model) and applies phone-capture artifacts — sensor noise, 4:2:0 chroma subsampling, codec-shaped compression — with presets tuned per intensity. Turns "obviously rendered" motion into plausible camera footage.
- **`degrade_still.py`** — the same treatment for single frames; the single most effective fix for the airbrushed-skin AI tell.
- **`build_hybrid_workflow.py`** — programmatically generates a 3-stage hybrid realism workflow as ComfyUI GUI-format JSON (generation → refinement → capture-realism), rather than hand-wiring it on the canvas. Workflow-as-code: reviewable, diffable, regenerable.
- **`generate_portrait.py`** — a standalone multi-stage SDXL portrait pipeline against the ComfyUI API: base sample → 4x-UltraSharp pixel upscale → 1.5× hi-res fix → FaceDetailer → final upscale, with mode presets (portrait / full-body / square) and battle-tested negative prompts.

## Checks

```bash
python test_degrade.py   # runs every preset end-to-end; PASS/FAIL per check
```

## Requirements

`degrade*.py` need numpy + ffmpeg-side deps; `generate_portrait.py` and the workflow builder need a running [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (`COMFYUI_URL`, default `http://localhost:8188`) with the referenced checkpoints/custom nodes installed.

## License

MIT
