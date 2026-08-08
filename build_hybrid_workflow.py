#!/usr/bin/env python
"""Generate the 3-stage hybrid realism workflow as a ComfyUI GUI-format JSON.

Stage 1  Dark Beast Z          -> the idealised type (cute/short/big-bust). Fast, airbrushed.
Stage 2  Qwen 2512 img2img     -> repaints the surface with real skin. Body survives, face does not.
Stage 3  FaceDetailer w/ DBZ   -> restores the face inside the bbox only.

Written as a generator because hand-authoring 26 nodes + 30 links is error-prone.
Run:  python build_hybrid_workflow.py   (writes into user/default/workflows/)
"""
import json
from pathlib import Path

OUT = Path('~/ComfyUI/user/default/workflows/'
           'REALISM_4_hybrid_DBZ_Qwen_Face.json')

PROMPT = ("Casual iPhone 15 Pro snapshot of a cute 23-year-old Ukrainian woman with delicate Slavic "
          "features, high sharp cheekbones, wide-set pale blue-grey eyes, a straight narrow nose, full "
          "soft lips, a youthful rounded face, porcelain fair skin with light freckles across her nose, "
          "long dark brown hair, smooth youthful complexion, very slim skinny build with a tiny narrow "
          "waist, visible delicate collarbones, flat lean stomach, thin arms and slender legs, short "
          "petite stature, large full natural bust, heavy rounded breasts, deep cleavage, full heavy "
          "chest, sitting on the edge of an unmade bed in an ordinary lived-in bedroom wearing a "
          "matching black lace lingerie set, leaning forward with both hands on the mattress, laughing "
          "and looking just off camera, warm bedside lamp light mixed with a phone flash, real "
          "background with rumpled sheets, clothes on a chair and a phone charger, off-center framing, "
          "healthy skin with natural texture and visible pores, wide 26mm phone lens perspective, "
          "deep focus, ordinary casual phone photo")

FACE_P = ("a cute 23-year-old Ukrainian woman with delicate Slavic features, high sharp cheekbones, "
          "wide-set pale blue-grey eyes, a straight narrow nose, full soft lips, a youthful rounded "
          "face, porcelain fair skin with light freckles, smooth youthful complexion, natural skin "
          "texture with visible pores, sharp detailed eyes with visible iris detail, fine eyelashes")

SEED = 41988

# (id, type, pos, widgets, {input_name: (src_id, src_slot)}, [output (name, type)])
SPEC = [
    # ---------------- STAGE 1 : Dark Beast Z ----------------
    (1,  'UNETLoader',            (40, 40),   ['dark_beast_z.safetensors', 'default'], {}, [('MODEL', 'MODEL')]),
    (2,  'ModelSamplingAuraFlow', (350, 40),  [3.0], {'model': (1, 0)}, [('MODEL', 'MODEL')]),
    (3,  'CLIPLoader',            (40, 170),  ['qwen_3_4b.safetensors', 'lumina2', 'default'], {}, [('CLIP', 'CLIP')]),
    (4,  'VAELoader',             (40, 320),  ['ae.safetensors'], {}, [('VAE', 'VAE')]),
    (5,  'CLIPTextEncode',        (350, 170), [PROMPT], {'clip': (3, 0)}, [('CONDITIONING', 'CONDITIONING')]),
    (6,  'ConditioningZeroOut',   (350, 430), [], {'conditioning': (5, 0)}, [('CONDITIONING', 'CONDITIONING')]),
    (7,  'EmptySD3LatentImage',   (350, 530), [832, 1216, 1], {}, [('LATENT', 'LATENT')]),
    (8,  'KSampler',              (760, 170), [SEED, 'fixed', 8, 1.0, 'res_multistep', 'simple', 1.0],
         {'model': (2, 0), 'positive': (5, 0), 'negative': (6, 0), 'latent_image': (7, 0)}, [('LATENT', 'LATENT')]),
    (9,  'VAEDecode',             (1090, 170), [], {'samples': (8, 0), 'vae': (4, 0)}, [('IMAGE', 'IMAGE')]),
    (10, 'SaveImage',             (1090, 280), ['hybrid_stage1_dbz'], {'images': (9, 0)}, []),

    # ---------------- STAGE 2 : Qwen img2img ----------------
    (11, 'UNETLoader',            (40, 720),  ['qwen_image_2512_fp8_e4m3fn.safetensors', 'default'], {}, [('MODEL', 'MODEL')]),
    (12, 'ModelSamplingAuraFlow', (350, 720), [3.0], {'model': (11, 0)}, [('MODEL', 'MODEL')]),
    (13, 'CLIPLoader',            (40, 850),  ['qwen_2.5_vl_7b_fp8_scaled.safetensors', 'qwen_image', 'default'], {}, [('CLIP', 'CLIP')]),
    (14, 'VAELoader',             (40, 1000), ['qwen_image_vae.safetensors'], {}, [('VAE', 'VAE')]),
    (15, 'ImageScale',            (350, 1100), ['lanczos', 1152, 1728, 'disabled'], {'image': (9, 0)}, [('IMAGE', 'IMAGE')]),
    (16, 'VAEEncode',             (660, 1100), [], {'pixels': (15, 0), 'vae': (14, 0)}, [('LATENT', 'LATENT')]),
    (17, 'CLIPTextEncode',        (350, 850), [PROMPT], {'clip': (13, 0)}, [('CONDITIONING', 'CONDITIONING')]),
    (18, 'ConditioningZeroOut',   (660, 990), [], {'conditioning': (17, 0)}, [('CONDITIONING', 'CONDITIONING')]),
    (19, 'KSampler',              (960, 850), [SEED, 'fixed', 20, 4.0, 'euler', 'simple', 0.25],
         {'model': (12, 0), 'positive': (17, 0), 'negative': (18, 0), 'latent_image': (16, 0)}, [('LATENT', 'LATENT')]),
    (20, 'VAEDecode',             (1300, 850), [], {'samples': (19, 0), 'vae': (14, 0)}, [('IMAGE', 'IMAGE')]),
    (21, 'SaveImage',             (1300, 960), ['hybrid_stage2_qwen_skin'], {'images': (20, 0)}, []),

    # ---------------- STAGE 3 : FaceDetailer with Dark Beast Z ----------------
    (22, 'UltralyticsDetectorProvider', (1300, 1350), ['bbox/face_yolov8m.pt'], {},
         [('BBOX_DETECTOR', 'BBOX_DETECTOR'), ('SEGM_DETECTOR', 'SEGM_DETECTOR')]),
    (23, 'CLIPTextEncode',        (1300, 1500), [FACE_P], {'clip': (3, 0)}, [('CONDITIONING', 'CONDITIONING')]),
    (24, 'ConditioningZeroOut',   (1300, 1750), [], {'conditioning': (23, 0)}, [('CONDITIONING', 'CONDITIONING')]),
    # widgets: guide_size, guide_size_for, max_size, seed, control, steps, cfg, sampler, scheduler,
    #          denoise, feather, noise_mask, force_inpaint, bbox_threshold, bbox_dilation,
    #          bbox_crop_factor, sam_detection_hint, sam_dilation, sam_threshold, sam_bbox_expansion,
    #          sam_mask_hint_threshold, sam_mask_hint_use_negative, drop_size, wildcard, cycle
    # guide_size MUST exceed the face crop or FaceDetailer silently skips; force_inpaint=True forces it.
    (25, 'FaceDetailer',          (1700, 850),
         [1024, True, 1536, SEED, 'fixed', 8, 1.0, 'res_multistep', 'simple', 0.45, 5, True, True,
          0.5, 10, 3.0, 'center-1', 0, 0.93, 0, 0.7, 'False', 10, '', 1],
         {'image': (20, 0), 'model': (2, 0), 'clip': (3, 0), 'vae': (4, 0),
          'positive': (23, 0), 'negative': (24, 0), 'bbox_detector': (22, 0)},
         [('image', 'IMAGE'), ('cropped_refined', 'IMAGE'), ('cropped_enhanced_alpha', 'IMAGE'),
          ('mask', 'MASK'), ('detailer_pipe', 'DETAILER_PIPE'), ('cnet_images', 'IMAGE')]),
    (26, 'SaveImage',             (2100, 850), ['hybrid_stage3_FINAL'], {'images': (25, 0)}, []),
]

TYPE_OF = {}
for nid, _t, _p, _w, _in, outs in SPEC:
    for slot, (_n, ty) in enumerate(outs):
        TYPE_OF[(nid, slot)] = ty

nodes, links, link_id = [], [], 0
out_links = {}

for order, (nid, ntype, pos, widgets, inputs, outputs) in enumerate(SPEC):
    node_inputs = []
    for name, (src_id, src_slot) in inputs.items():
        link_id += 1
        ltype = TYPE_OF[(src_id, src_slot)]
        links.append([link_id, src_id, src_slot, nid, len(node_inputs), ltype])
        out_links.setdefault((src_id, src_slot), []).append(link_id)
        node_inputs.append({'name': name, 'type': ltype, 'link': link_id})
    nodes.append({
        'id': nid, 'type': ntype, 'pos': list(pos), 'size': [340, 120], 'flags': {},
        'order': order, 'mode': 0, 'inputs': node_inputs,
        'outputs': [{'name': n, 'type': t, 'links': [], 'slot_index': i}
                    for i, (n, t) in enumerate(outputs)],
        'properties': {'Node name for S&R': ntype},
        'widgets_values': widgets,
    })

by_id = {n['id']: n for n in nodes}
for (src_id, src_slot), lids in out_links.items():
    by_id[src_id]['outputs'][src_slot]['links'] = lids

wf = {
    'id': 'realism-hybrid-3stage', 'revision': 0,
    'last_node_id': max(n['id'] for n in nodes), 'last_link_id': link_id,
    'nodes': nodes, 'links': links, 'groups': [
        {'id': 1, 'title': 'STAGE 1 - Dark Beast Z (the idealised type)', 'bounding': [20, -20, 1400, 660], 'color': '#3f789e'},
        {'id': 2, 'title': 'STAGE 2 - Qwen 2512 img2img (real skin, denoise 0.25)', 'bounding': [20, 660, 1620, 620], 'color': '#88A', 'font_size': 24},
        {'id': 3, 'title': 'STAGE 3 - FaceDetailer w/ Dark Beast Z (restore the face)', 'bounding': [1280, 800, 1180, 1100], 'color': '#a1309b'},
    ],
    'config': {}, 'extra': {}, 'version': 0.4,
}

OUT.write_text(json.dumps(wf, indent=1))
print(f'wrote {OUT}')
print(f'  {len(nodes)} nodes, {len(links)} links')
