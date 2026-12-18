# Bowify

Add David Bowie to any photo. Everything runs in the browser, on the user's device; no photo is ever uploaded.

Source: <https://github.com/donniet/DavidBowify> · Made with [Claude](https://claude.com/claude-code).

## Run locally

```sh
python3 -m http.server 8082
# open http://localhost:8082/
```

Any static file server works. Use `localhost` (a secure context) to get WebGPU; plain-http LAN addresses fall back to WebAssembly.

## How it works

1. **Depth** – a Web Worker runs [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) with ONNX Runtime Web: WebGPU + fp16 model (~50 MB) where supported, otherwise WebAssembly + int8 model (~27 MB). The UI and photo picker work while it downloads. Files are kept in Cache Storage after the first visit.
2. **Placement** (`js/placement.js`) – fits a ground plane to the depth map (depth must be linear in image row *and* change at the plane's rate going down), estimates the horizon, and sizes a standing Bowie so his head sits near the horizon (eye-level camera). Candidate spots are scored for ground support, not covering things in the scene, and not being hidden; randomness makes every "Try again" different. With no usable ground, Bowie photobombs from the bottom edge instead, just behind the nearest subject.
3. **Compositing** (`js/compositor.js`, WebGL2) – contact shadow, partial colour/contrast transfer from the surrounding photo, edge feathering, depth-based occlusion, and grain matching.

## Bowie images

Cutouts in `assets/bowie/` are made offline from photos on the official gallery, <https://www.davidbowie.com/full-gallery>; `assets/bowie/manifest.json` records the source URL, photographer (only where the source names one) and licence for each. The app shows the credit with each result, burns it into saved images, and lists everything under "Image credits".

To add or change images, edit `tools/sources.json` and run:

```sh
python3 -m venv tools/.venv
tools/.venv/bin/pip install "rembg[cpu]"
tools/.venv/bin/python tools/prepare_cutouts.py            # all
tools/.venv/bin/python tools/prepare_cutouts.py --only 1980_clown
```

`pose` is `stand`, `crouch` or `bust` (a crop that ends at the waist/chest; used for photobombs).

## Third-party code and models

| What | Where | Licence |
|---|---|---|
| ONNX Runtime Web 1.31.1 | `vendor/onnxruntime-web/` | MIT |
| Depth Anything V2 Small (ONNX export by onnx-community) | `models/depth-anything-v2-small/` | Apache-2.0 |
| rembg (build-time only) | `tools/` venv | MIT |

Photographs of David Bowie remain the property of their rights holders. This is an unofficial fan project.
