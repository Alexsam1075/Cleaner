"""Generate dataset-like RGB-D frames on real or bundled demo floor backgrounds.

  python -m polygon.generate --out polygon_data --n 5 --seed 0

Writes <out>/train/g_XXXXX/{color.png, depth.png, meta.json} and <out>/labels/gen_train.json in the
dataset's COCO format (attributes: form, material, volume_ml, mass_g, take, object_id, kind).
When prepared private data is available, only empty real/train frames are used; the test split is
never read. Otherwise a clearly marked demo background is generated from the bundled floor tile.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .render import DEV, Background, Camera, render_over_frame
from .sensor import floor_sigma_mm, simulate_depth
from .trash import random_trash
from .demo_data import input_data_root


def empty_frames(data: Path) -> list[str]:
    lab = json.loads((data / "labels/real_train.json").read_text())
    used = {a["image_id"] for a in lab["annotations"]}
    return [Path(i["file_name"]).parent.name for i in lab["images"] if i["id"] not in used]


def place(objs, bg: Background, cam: Camera, rng, tries=200):
    """Floor positions where each object's footprint is visible free floor and objects do not overlap."""
    H, W = cam.H, cam.W
    floor = bg.floor.cpu().numpy()
    ys, xs = np.nonzero(floor[int(H * 0.3):int(H * 0.95), int(W * 0.1):int(W * 0.9)])
    ys, xs = ys + int(H * 0.3), xs + int(W * 0.1)
    placed = []
    for ob in objs:
        for _ in range(tries):
            j = int(rng.integers(len(xs)))
            o, d, _ = cam.rays(torch.tensor([[float(xs[j]), float(ys[j])]], device=DEV))
            t = -o[0, 2] / d[0, 2]
            x, y = (o[0] + d[0] * t)[:2].tolist()
            if any(math.hypot(x - px, y - py) < ob.radius + pr + 0.02 for px, py, pr, _ in placed):
                continue
            ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            ring = torch.tensor(np.c_[x + ob.radius * np.cos(ang), y + ob.radius * np.sin(ang), np.zeros(16)],
                                device=DEV, dtype=torch.float32)
            pix, z = cam.project(ring)
            pix = pix.cpu().numpy().round().astype(int)
            ok = (pix[:, 0] >= 2) & (pix[:, 0] < W - 2) & (pix[:, 1] >= 2) & (pix[:, 1] < H - 2)
            if not ok.all() or not floor[pix[:, 1], pix[:, 0]].mean() > 0.9:
                continue
            placed.append((x, y, ob.radius, float(rng.uniform(0, 2 * np.pi))))
            break
        else:
            return None
    return placed


def mask_to_ann(mask: np.ndarray):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segs = [c.reshape(-1).astype(float).tolist() for c in cs if len(c) >= 3]
    ys, xs = np.nonzero(mask)
    return segs, [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)], float(mask.sum())


def _scaled_camera(camera: dict, width: int, height: int) -> dict:
    sx, sy = width / camera["width"], height / camera["height"]
    return {**camera, "width": width, "height": height,
            "fx": camera["fx"] * sx, "fy": camera["fy"] * sy,
            "cx": camera["cx"] * sx, "cy": camera["cy"] * sy}


def _restore_demo_resolution(rendered: dict, rgb_small: np.ndarray, rgb_full: np.ndarray,
                             depth_full: np.ndarray, floor_small: np.ndarray) -> tuple[dict, np.ndarray]:
    """Keep the sharp full-size floor while enlarging a CPU-rendered demo object layer."""
    height, width = depth_full.shape
    size = (width, height)
    rgb_layer = cv2.resize(rendered["color"], size, interpolation=cv2.INTER_CUBIC)
    delta = np.max(np.abs(rendered["color"].astype(np.int16) - rgb_small.astype(np.int16)), axis=2)
    changed = ((delta > 2) | (rendered["ids"] >= 0)).astype(np.uint8)
    changed = cv2.dilate(changed, np.ones((9, 9), dtype=np.uint8))
    alpha = cv2.resize(changed.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.0)[..., None].clip(0.0, 1.0)
    color = np.clip(rgb_full.astype(np.float32) * (1.0 - alpha) + rgb_layer.astype(np.float32) * alpha + 0.5,
                    0, 255).astype(np.uint8)

    ids = cv2.resize(rendered["ids"].astype(np.int32), size, interpolation=cv2.INTER_NEAREST)
    depth_true = depth_full.astype(np.float32) / 1000.0
    object_depth = cv2.resize(rendered["depth_true"].astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
    depth_true[ids >= 0] = object_depth[ids >= 0]
    spec = cv2.resize(rendered["spec"].astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    floor = cv2.resize(floor_small.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    return {"color": color, "depth_true": depth_true, "ids": ids, "spec": spec}, floor


def generate_dataset(data: Path, out: Path, n: int, seed: int, max_objects: int, ss: int,
                    *, frame_prefix: str = "g", renderer: str = "polygon") -> None:
    if n < 1:
        raise ValueError("n must be at least 1")
    if max_objects < 1:
        raise ValueError("max_objects must be at least 1")
    if ss < 1:
        raise ValueError("ss must be at least 1")
    rng = np.random.default_rng(seed)
    cam_json = json.loads((data / "camera.json").read_text(encoding="utf-8"))
    frames = empty_frames(data)
    if not frames:
        raise ValueError(f"No empty real/train frames found in {data}")
    out_train = out / "train"
    out_train.mkdir(parents=True, exist_ok=True)
    coco = {"categories": [{"id": 1, "name": "bulk"}, {"id": 2, "name": "solid"}], "images": [], "annotations": []}
    ann_id = 1
    t0 = time.time()
    for i in range(n):
        fid = frames[int(rng.integers(len(frames)))]
        fdir = data / "real/train" / fid
        meta = json.loads((fdir / "meta.json").read_text(encoding="utf-8"))
        rgb_full = cv2.imread(str(fdir / "color.png"))
        depth_full = cv2.imread(str(fdir / "depth.png"), cv2.IMREAD_UNCHANGED)
        if rgb_full is None or depth_full is None:
            raise OSError(f"Could not read RGB/depth background frame {fdir}")
        output_height, output_width = rgb_full.shape[:2]
        demo_cpu = bool(meta.get("demo_background")) and DEV.type == "cpu" and max(output_width, output_height) > 320
        if demo_cpu:
            scale = 640 / max(output_width, output_height)
            render_width = max(1, round(output_width * scale))
            render_height = max(1, round(output_height * scale))
            rgb = cv2.resize(rgb_full, (render_width, render_height), interpolation=cv2.INTER_AREA)
            dep = cv2.resize(depth_full, (render_width, render_height), interpolation=cv2.INTER_NEAREST)
            render_camera_json = _scaled_camera(cam_json, render_width, render_height)
            if i == 0:
                print(f"CPU demo: rendering objects at {render_width}x{render_height}; output stays "
                      f"{output_width}x{output_height}", flush=True)
        else:
            rgb, dep = rgb_full, depth_full
            render_camera_json = cam_json
            render_width, render_height = output_width, output_height
        cam = Camera.from_plane(render_camera_json, meta["floor_plane"])
        bg = Background.from_frame(rgb, dep, cam)
        objs = [random_trash(rng) for _ in range(int(rng.integers(1, max_objects + 1)))]
        pos = place(objs, bg, cam, rng)
        if pos is None:
            print(f"skip {i + 1}/{n}: could not place objects on background {fid}", flush=True)
            continue
        parts, props = [], {}
        for k, (ob, (x, y, _, yaw)) in enumerate(zip(objs, pos)):
            parts += ob.placed(x, y, yaw, k)
            m = ob.parts[0].material
            props[k] = {"transmission": m.transmission, "metallic": m.metallic, "roughness": m.roughness}
        rendered = render_over_frame(parts, cam, bg, ss=ss, seed=seed * 100000 + i)
        if demo_cpu:
            res, floor = _restore_demo_resolution(rendered, rgb, rgb_full, depth_full, bg.floor.cpu().numpy())
            noise_background = depth_full
            fx = float(cam_json["fx"])
        else:
            res = rendered
            floor = bg.floor.cpu().numpy()
            noise_background = dep
            fx = cam.fx
        sigma = floor_sigma_mm(noise_background, floor)
        depth = simulate_depth(res["depth_true"], noise_background, res["ids"], res["spec"], props, fx, sigma, rng)
        gid = f"{frame_prefix}_{seed:02d}{i:05d}"
        d = out_train / gid
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "color.png"), res["color"])
        cv2.imwrite(str(d / "depth.png"), depth)
        (d / "meta.json").write_text(json.dumps({**meta, "id": gid, "synthetic": True, "renderer": renderer,
                                                 "render_samples": 1 if ss < 2 else 4,
                                                 "output_resolution": [output_width, output_height],
                                                 "render_resolution": [render_width, render_height],
                                                 "background_frame": fid}, ensure_ascii=False), encoding="utf-8")
        img_id = len(coco["images"]) + 1
        coco["images"].append({"id": img_id, "file_name": f"train/{gid}/color.png",
                                "width": output_width, "height": output_height})
        for k, ob in enumerate(objs):
            m = res["ids"] == k
            if m.sum() < 30:
                continue
            segs, bbox, area = mask_to_ann(m)
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "bbox": bbox, "area": area, "iscrowd": 0,
                "category_id": 1 if ob.form == "bulk" else 2, "segmentation": segs,
                "attributes": {"form": ob.form, "material": ob.material, "volume_ml": round(ob.volume_ml, 1),
                               "mass_g": round(ob.mass_g, 1), "take": ob.take, "kind": ob.kind,
                               "filled": ob.filled, "object_id": f"{gid}_{k}"}})
            ann_id += 1
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{n} frames, {time.time() - t0:.0f}s", flush=True)
    (out / "labels").mkdir(exist_ok=True)
    (out / "labels/gen_train.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    print(f"done: {len(coco['images'])}/{n} frames, {len(coco['annotations'])} objects, {time.time() - t0:.0f}s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, type=Path,
                    help="prepared dataset root; defaults to datasets/raw or bundled demo background")
    ap.add_argument("--out", default="polygon_data", type=Path)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-objects", type=int, default=3)
    ap.add_argument("--ss", type=int, default=2)
    args = ap.parse_args(argv)
    if args.n < 1:
        ap.error("--n must be at least 1")
    if args.max_objects < 1:
        ap.error("--max-objects must be at least 1")
    if args.ss < 1:
        ap.error("--ss must be at least 1")
    with input_data_root(args.data) as data:
        generate_dataset(data, args.out, args.n, args.seed, args.max_objects, args.ss)


if __name__ == "__main__":
    main()
