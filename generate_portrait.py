#!/usr/bin/env python3
"""
CyberRealistic XL v3 — Quick Image Generator
Usage:
  python generate_portrait.py --mode portrait --prompt "description..." --prefix "filename"
  python generate_portrait.py --mode fullbody --prompt "description..." --prefix "filename"
  python generate_portrait.py --mode portrait --prompt "description..." --prefix "filename" --no-final-upscale

Pipeline: Base KSampler -> Pixel Upscale (4x-UltraSharp) -> Resize 1.5x -> VAEEncode ->
          Hi-Res Fix -> VAEDecode -> FaceDetailer -> Final 4x Upscale -> Save
"""
import argparse, json, requests, random, sys

COMFYUI_URL = "http://localhost:8188"

# Mode presets
MODES = {
    "portrait":  {"width": 896,  "height": 1152, "up_w": 1344, "up_h": 1728},
    "fullbody":  {"width": 832,  "height": 1216, "up_w": 1248, "up_h": 1824},
    "square":    {"width": 1024, "height": 1024, "up_w": 1536, "up_h": 1536},
}

NEG_PORTRAIT = (
    "blurry, deformed, ugly, text, watermark, low quality, red spots, red dots, rash, "
    "excessive freckles, skin blemishes, dots on skin, spotted skin, cartoon, anime, "
    "illustration, painting, drawing, cgi, 3d render, masculine features, wrinkles, aged, "
    "soft focus, hazy, foggy, grainy"
)

NEG_FULLBODY = NEG_PORTRAIT + (
    ", extra fingers, extra limbs, missing fingers, bad anatomy, "
    "bad proportions, disfigured, mutated hands"
)

def build_prompt(pos_text, neg_text, mode_cfg, prefix, final_upscale=True):
    s = lambda: random.randint(1, 2**32)
    p = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "CyberRealisticXLPlay_V8.0_FP16.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": pos_text}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg_text}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": mode_cfg["width"], "height": mode_cfg["height"], "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": s(), "control_after_generate": "randomize",
            "steps": 35, "cfg": 4.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1.0
        }},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}},
        "8": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["7", 0], "image": ["6", 0]}},
        "9": {"class_type": "ImageScale", "inputs": {
            "image": ["8", 0], "upscale_method": "lanczos",
            "width": mode_cfg["up_w"], "height": mode_cfg["up_h"], "crop": "disabled"
        }},
        "10": {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["1", 2]}},
        "11": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["10", 0], "seed": s(), "control_after_generate": "randomize",
            "steps": 20, "cfg": 4.0, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 0.32
        }},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["1", 2]}},
        "13": {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": "bbox/face_yolov8m.pt"}},
        "14": {"class_type": "FaceDetailer", "inputs": {
            "image": ["12", 0], "model": ["1", 0], "clip": ["1", 1],
            "vae": ["1", 2], "positive": ["2", 0], "negative": ["3", 0],
            "bbox_detector": ["13", 0],
            "guide_size": 512, "guide_size_for": True, "max_size": 1024,
            "seed": s(), "control_after_generate": "randomize",
            "steps": 20, "cfg": 4.0, "sampler_name": "dpmpp_2m_sde",
            "scheduler": "karras", "denoise": 0.40, "feather": 5,
            "noise_mask": True, "force_inpaint": True,
            "bbox_threshold": 0.5, "bbox_dilation": 10,
            "bbox_crop_factor": 3.0, "sam_detection_hint": "center-1",
            "sam_dilation": 0, "sam_threshold": 0.93,
            "sam_bbox_expansion": 0, "sam_mask_hint_threshold": 0.7,
            "sam_mask_hint_use_negative": "False",
            "drop_size": 10, "wildcard": "", "cycle": 1
        }},
    }

    if final_upscale:
        p["15"] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["7", 0], "image": ["14", 0]}}
        p["16"] = {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}}
    else:
        p["15"] = {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}}

    return p

def main():
    parser = argparse.ArgumentParser(description="CyberRealistic XL v3 Image Generator")
    parser.add_argument("--mode", choices=MODES.keys(), default="portrait", help="Resolution mode")
    parser.add_argument("--prompt", required=True, help="Positive prompt text")
    parser.add_argument("--prefix", required=True, help="Output filename prefix")
    parser.add_argument("--negative", default=None, help="Custom negative prompt (optional)")
    parser.add_argument("--no-final-upscale", action="store_true", help="Skip final 4x upscale (faster, smaller files)")
    parser.add_argument("--count", type=int, default=1, help="Number of images to generate")
    args = parser.parse_args()

    mode_cfg = MODES[args.mode]
    neg = args.negative or (NEG_FULLBODY if args.mode == "fullbody" else NEG_PORTRAIT)
    final_upscale = not args.no_final_upscale

    print(f"Mode: {args.mode} ({mode_cfg['width']}x{mode_cfg['height']})")
    print(f"Final upscale: {final_upscale}")
    print(f"Generating {args.count} image(s)...\n")

    for i in range(args.count):
        prefix = f"{args.prefix}_{i+1:03d}" if args.count > 1 else args.prefix
        prompt = build_prompt(args.prompt, neg, mode_cfg, prefix, final_upscale)
        r = requests.post(f"{COMFYUI_URL}/prompt", json={"prompt": prompt})
        result = r.json()
        pid = result.get("prompt_id", "ERROR")
        if "error" in result:
            print(f"  [{i+1}] ERROR: {result['error'].get('message', result['error'])}")
        else:
            print(f"  [{i+1}] Queued: {pid} -> {prefix}")

if __name__ == "__main__":
    main()
