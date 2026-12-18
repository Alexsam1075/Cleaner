"""Build a tiny, public demo RGB-D floor frame when the private raw dataset is absent."""
from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "datasets" / "raw"
FLOOR_TILE = Path(__file__).resolve().parent / "assets" / "floor_tile.png"


def _ready_frames(data: Path) -> list[str]:
    camera_path = data / "camera.json"
    labels_path = data / "labels" / "real_train.json"
    if not camera_path.is_file() or not labels_path.is_file():
        return []
    try:
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        used = {ann["image_id"] for ann in labels["annotations"]}
        frames = []
        for image in labels["images"]:
            if image["id"] in used:
                continue
            frame_id = Path(image["file_name"]).parent.name
            frame_dir = data / "real" / "train" / frame_id
            if all((frame_dir / name).is_file() for name in ("color.png", "depth.png", "meta.json")):
                frames.append(frame_id)
        return frames
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return []


def _dataset_problem(data: Path) -> str | None:
    missing = [str(path) for path in (data / "camera.json", data / "labels" / "real_train.json")
               if not path.is_file()]
    if missing:
        return "missing " + ", ".join(missing)
    if not _ready_frames(data):
        return "no empty real/train frame with color.png, depth.png, and meta.json"
    return None


def create_demo_dataset(root: Path) -> None:
    """Write one compact RGB-D floor frame from the repository's bundled tile texture."""
    if not FLOOR_TILE.is_file():
        raise FileNotFoundError(f"Bundled demo floor texture is missing: {FLOOR_TILE}")

    width, height = 1280, 720
    camera = {
        "width": width,
        "height": height,
        "fx": 900.0,
        "fy": 900.0,
        "cx": width / 2,
        "cy": height / 2,
        "model": "pinhole",
    }
    # Camera-frame floor plane: n . X + d = 0, with n pointing toward world up.
    plane = [0.0, -0.6, -0.8, 0.75]
    normal = np.asarray(plane[:3], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    offset = float(plane[3]) / np.linalg.norm(plane[:3])
    if offset < 0:
        normal, offset = -normal, -offset

    forward = np.array([0.0, 0.0, 1.0]) - normal * normal[2]
    forward /= np.linalg.norm(forward)
    side = np.cross(normal, forward)
    rotation = np.stack([forward, side, normal])

    yy, xx = np.mgrid[:height, :width]
    camera_rays = np.stack([
        (xx - camera["cx"]) / camera["fx"],
        (yy - camera["cy"]) / camera["fy"],
        np.ones((height, width), dtype=np.float64),
    ], axis=-1)
    world_rays = camera_rays @ rotation.T
    ray_t = -offset / world_rays[..., 2]
    valid = np.isfinite(ray_t) & (ray_t > 0)
    ray_t = np.where(valid, ray_t, 0.0)
    points = np.array([0.0, 0.0, offset]) + world_rays * ray_t[..., None]

    tile = cv2.imread(str(FLOOR_TILE), cv2.IMREAD_COLOR)
    if tile is None:
        raise OSError(f"Could not read bundled demo floor texture: {FLOOR_TILE}")
    tile_info_path = FLOOR_TILE.with_suffix(".json")
    tile_info = json.loads(tile_info_path.read_text(encoding="utf-8")) if tile_info_path.is_file() else {}
    size_x, size_y = tile_info.get("size_m", [0.56, 0.60])
    phase_x = np.mod(points[..., 0] / size_x, 2.0)
    phase_y = np.mod(points[..., 1] / size_y, 2.0)
    u = np.where(phase_x > 1.0, 2.0 - phase_x, phase_x)
    v = np.where(phase_y > 1.0, 2.0 - phase_y, phase_y)
    map_x = (u * (tile.shape[1] - 1)).astype(np.float32)
    map_y = (v * (tile.shape[0] - 1)).astype(np.float32)
    color = cv2.remap(tile, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    color[~valid] = (112, 116, 120)
    depth = np.where(valid, np.rint(ray_t * 1000), 0).clip(0, 65535).astype(np.uint16)

    frame_id = "demo_floor_0001"
    frame_dir = root / "real" / "train" / frame_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "camera.json").write_text(json.dumps(camera, indent=2), encoding="utf-8")
    (frame_dir / "meta.json").write_text(json.dumps({
        "id": frame_id,
        "floor_plane": plane,
        "demo_background": True,
        "background_source": "bundled polygon/assets/floor_tile.png",
    }, indent=2), encoding="utf-8")
    if not cv2.imwrite(str(frame_dir / "color.png"), color):
        raise OSError(f"Could not write demo RGB frame to {frame_dir / 'color.png'}")
    if not cv2.imwrite(str(frame_dir / "depth.png"), depth):
        raise OSError(f"Could not write demo depth frame to {frame_dir / 'depth.png'}")
    (root / "labels" / "real_train.json").write_text(json.dumps({
        "images": [{
            "id": 1,
            "file_name": f"real/train/{frame_id}/color.png",
            "width": width,
            "height": height,
        }],
        "annotations": [],
        "categories": [],
    }, indent=2), encoding="utf-8")


@contextmanager
def input_data_root(requested: Path | None) -> Iterator[Path]:
    """Use explicitly supplied/available real data, otherwise create an honest demo input."""
    if requested is not None:
        data = requested.expanduser().resolve()
        empty_default = data == DEFAULT_DATA.resolve() and (
            not data.is_dir() or not any(data.iterdir())
        )
        if not empty_default:
            problem = _dataset_problem(data)
            if problem:
                raise SystemExit(
                    f"Dataset is incomplete at {data}: {problem}. "
                    "Omit --data to use the bundled demo floor, or pass a prepared dataset root."
                )
            print(f"Using real empty training frames from {data}", flush=True)
            yield data
            return

    if DEFAULT_DATA.exists() and any(DEFAULT_DATA.iterdir()):
        problem = _dataset_problem(DEFAULT_DATA)
        if problem:
            raise SystemExit(
                f"Default dataset is incomplete at {DEFAULT_DATA}: {problem}. "
                "Fix that dataset or pass another prepared root with --data."
            )
        print(f"Using real empty training frames from {DEFAULT_DATA}", flush=True)
        yield DEFAULT_DATA
        return

    with tempfile.TemporaryDirectory(prefix="polygon-demo-data-") as temp:
        demo_root = Path(temp)
        create_demo_dataset(demo_root)
        print(
            "No prepared datasets/raw found; using the bundled demo floor texture. "
            "This makes a smoke/demo dataset, not a substitute for real training backgrounds.",
            flush=True,
        )
        yield demo_root
