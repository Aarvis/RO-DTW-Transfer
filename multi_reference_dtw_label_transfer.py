from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModel


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "configs" / "multidtw_vith_stride10.yaml"


@dataclass(frozen=True)
class EpisodePaths:
    stem: str
    root: Path
    checkpoints_json: Path | None
    modality_files: dict[str, Path]


@dataclass
class EpisodeFeatures:
    stem: str
    frame_count_full: int
    lattice_indices: np.ndarray
    fused: np.ndarray
    tactile_full: np.ndarray | None
    modality_shapes: dict[str, list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transfer checkpoint labels to target episodes using multi-reference DTW over "
            "stride-sampled DINOv3 OOI/wrist features plus tactile 60D."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--force-features", action="store_true", help="Recompute cached features.")
    parser.add_argument("--validate-only", action="store_true", help="Validate inputs/config and exit.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Install PyYAML or use a JSON config file.") from exc
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def as_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def l2_normalize_rows(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, 1e-12)


def torch_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def video_metadata(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"frame_count": frame_count, "fps": fps, "width": width, "height": height}


def discover_episodes(root: Path, modality_config: dict[str, Any], require_checkpoints: bool) -> list[EpisodePaths]:
    stems_by_modality: dict[str, set[str]] = {}
    files_by_modality: dict[str, dict[str, Path]] = {}

    for modality_name, spec in modality_config.items():
        folder = root / spec["folder"]
        if not folder.exists():
            raise FileNotFoundError(f"Missing modality folder: {folder}")
        suffix = ".json" if spec["kind"] == "tactile_json" else ".mp4"
        files = {p.stem: p for p in sorted(folder.glob(f"*{suffix}")) if p.name != "crop_manifest.json"}
        stems_by_modality[modality_name] = set(files)
        files_by_modality[modality_name] = files

    if require_checkpoints:
        checkpoint_dir = root / "checkpoints"
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Missing checkpoints folder: {checkpoint_dir}")
        checkpoint_files = {p.stem: p for p in sorted(checkpoint_dir.glob("*.json"))}
        common = set(checkpoint_files)
    else:
        checkpoint_files = {}
        common = None

    for stems in stems_by_modality.values():
        common = set(stems) if common is None else common & stems

    episodes: list[EpisodePaths] = []
    for stem in sorted(common or []):
        episodes.append(
            EpisodePaths(
                stem=stem,
                root=root,
                checkpoints_json=checkpoint_files.get(stem),
                modality_files={name: files[stem] for name, files in files_by_modality.items()},
            )
        )
    return episodes


def validate_checkpoint_json(path: Path, stride: int) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data.get("segments", [])
    if not segments:
        raise ValueError(f"No segments in checkpoint file: {path}")
    expected_start = int(segments[0]["start_frame"])
    if expected_start != 0:
        raise ValueError(f"First segment must start at 0 in {path}; got {expected_start}")
    for prev, cur in zip(segments, segments[1:]):
        if int(prev["end_frame_exclusive"]) != int(cur["start_frame"]):
            raise ValueError(f"Checkpoint segments are not contiguous in {path}")
    ann = data.get("frame_indexing", {}).get("annotation_sampling", {})
    if ann and int(ann.get("original_frame_stride", stride)) != stride:
        raise ValueError(f"{path} annotation stride differs from config stride={stride}")
    return data


def preprocess_frames(frames_bgr: list[np.ndarray], resize_size: int, device: torch.device) -> torch.Tensor:
    rgb = []
    for frame in frames_bgr:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize_size > 0:
            frame = cv2.resize(frame, (resize_size, resize_size), interpolation=cv2.INTER_AREA)
        rgb.append(frame)
    arr = np.stack(rgb, axis=0)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.to(device, non_blocking=True)


def extract_dino_stride_features(
    video_path: Path,
    cache_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    dino_cfg: dict[str, Any],
    stride: int,
    frame_offset: int,
    force: bool,
    desc: str,
) -> tuple[np.ndarray, int]:
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists() and not force:
        arr = np.load(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return arr.astype(np.float32, copy=False), int(meta["frame_count_full"])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sampled_count = max(0, ((frame_count - 1 - frame_offset) // stride) + 1)
    batch_size = int(dino_cfg.get("batch_size", 1))
    resize_size = int(dino_cfg.get("resize_size", 480))
    embedding_kind = dino_cfg.get("embedding", "cls")
    out: list[np.ndarray] = []
    batch: list[np.ndarray] = []

    pbar = tqdm(total=sampled_count, desc=desc, unit="frame", leave=False)
    next_sample = frame_offset
    frame_index = 0
    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index == next_sample:
                batch.append(frame)
                next_sample += stride
                if len(batch) >= batch_size:
                    out.append(run_dino_batch(batch, model, device, resize_size, embedding_kind))
                    pbar.update(len(batch))
                    batch = []
            frame_index += 1
        if batch:
            out.append(run_dino_batch(batch, model, device, resize_size, embedding_kind))
            pbar.update(len(batch))
    pbar.close()
    cap.release()

    features = np.concatenate(out, axis=0).astype(np.float32, copy=False) if out else np.empty((0, 0), np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    meta_path.write_text(
        json.dumps(
            {
                "video_path": str(video_path),
                "frame_count_full": frame_count,
                "stride": stride,
                "frame_offset": frame_offset,
                "sampled_count": int(features.shape[0]),
                "feature_shape": list(features.shape),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return features, frame_count


def run_dino_batch(
    frames_bgr: list[np.ndarray],
    model: torch.nn.Module,
    device: torch.device,
    resize_size: int,
    embedding_kind: str,
) -> np.ndarray:
    tensor = preprocess_frames(frames_bgr, resize_size, device)
    model_dtype = next(model.parameters()).dtype
    tensor = tensor.to(dtype=model_dtype)
    outputs = model(pixel_values=tensor)
    tokens = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    if embedding_kind == "cls":
        emb = tokens[:, 0]
    elif embedding_kind == "mean_patch":
        patch_tokens = tokens[:, 1:]
        emb = patch_tokens.mean(dim=1)
    else:
        raise ValueError(f"Unsupported DINO embedding kind: {embedding_kind}")
    return emb.float().cpu().numpy()


def load_tactile_json(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    tactile = np.asarray([row["tactile_60D"] for row in frames], dtype=np.float32)
    frame_indices = np.asarray([int(row["frame_index"]) for row in frames], dtype=np.int64)
    if tactile.ndim != 2 or tactile.shape[1] != 60:
        raise ValueError(f"Expected tactile shape [N, 60], got {tactile.shape} in {path}")
    return tactile, frame_indices


def tactile_stride_features(
    tactile_path: Path,
    cache_path: Path,
    stride: int,
    frame_offset: int,
    force: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists() and not force:
        data = np.load(cache_path)
        return data["stride_features"].astype(np.float32), data["full_features"].astype(np.float32), data["lattice_indices"].astype(np.int64)

    full, _ = load_tactile_json(tactile_path)
    lattice_indices = np.arange(frame_offset, full.shape[0], stride, dtype=np.int64)
    stride_features = full[lattice_indices]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        stride_features=stride_features.astype(np.float32),
        full_features=full.astype(np.float32),
        lattice_indices=lattice_indices,
    )
    meta_path.write_text(
        json.dumps(
            {
                "tactile_path": str(tactile_path),
                "frame_count_full": int(full.shape[0]),
                "stride": stride,
                "frame_offset": frame_offset,
                "sampled_count": int(stride_features.shape[0]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return stride_features, full, lattice_indices


def cache_file(cache_root: Path, role: str, stem: str, modality: str, suffix: str) -> Path:
    return cache_root / role / stem / f"{modality}_{suffix}"


def compute_tactile_stats(
    episodes: list[EpisodePaths],
    modality_config: dict[str, Any],
    cache_root: Path,
    stride: int,
    frame_offset: int,
    force: bool,
) -> tuple[np.ndarray, np.ndarray]:
    all_tactile = []
    tactile_name = next((name for name, spec in modality_config.items() if spec["kind"] == "tactile_json"), None)
    if tactile_name is None:
        return np.zeros((60,), np.float32), np.ones((60,), np.float32)
    for episode in tqdm(episodes, desc="Tactile stats", unit="episode", leave=False):
        path = episode.modality_files[tactile_name]
        stride_features, _, _ = tactile_stride_features(
            path,
            cache_file(cache_root, "shared", episode.stem, tactile_name, "stride10_tactile.npz"),
            stride,
            frame_offset,
            force=False,
        )
        all_tactile.append(stride_features)
    stacked = np.concatenate(all_tactile, axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def build_episode_features(
    episode: EpisodePaths,
    role: str,
    model: torch.nn.Module,
    device: torch.device,
    config: dict[str, Any],
    tactile_mean: np.ndarray,
    tactile_std: np.ndarray,
    force: bool,
) -> EpisodeFeatures:
    data_cfg = config["data"]
    dino_cfg = config["dino"]
    fusion_cfg = config["fusion"]
    cache_root = as_path(config["paths"]["feature_cache_dir"])
    stride = int(data_cfg["stride"])
    frame_offset = int(data_cfg.get("frame_offset", 0))
    fused_parts = []
    frame_counts = []
    lattice_indices: np.ndarray | None = None
    tactile_full: np.ndarray | None = None
    shapes: dict[str, list[int]] = {}

    for modality_name, spec in data_cfg["modalities"].items():
        kind = spec["kind"]
        weight = float(spec.get("weight", 1.0))
        if kind == "video_dino":
            features, frame_count = extract_dino_stride_features(
                episode.modality_files[modality_name],
                cache_file(cache_root, role, episode.stem, modality_name, "stride10_dinov3_cls.npy"),
                model,
                device,
                dino_cfg,
                stride,
                frame_offset,
                force,
                desc=f"{role}:{episode.stem[:24]}:{modality_name}",
            )
            frame_counts.append(frame_count)
            part = l2_normalize_rows(features) if fusion_cfg.get("l2_normalize_each_modality", True) else features
        elif kind == "tactile_json":
            stride_features, full_features, tactile_lattice = tactile_stride_features(
                episode.modality_files[modality_name],
                cache_file(cache_root, role, episode.stem, modality_name, "stride10_tactile.npz"),
                stride,
                frame_offset,
                force,
            )
            tactile_full = full_features
            lattice_indices = tactile_lattice
            frame_counts.append(full_features.shape[0])
            if fusion_cfg.get("tactile_normalization") == "global_zscore":
                part = (stride_features - tactile_mean) / tactile_std
            else:
                part = stride_features
            part = l2_normalize_rows(part) if fusion_cfg.get("l2_normalize_each_modality", True) else part
        else:
            raise ValueError(f"Unsupported modality kind: {kind}")

        part = part.astype(np.float32, copy=False) * weight
        shapes[modality_name] = list(part.shape)
        fused_parts.append(part)

    min_len = min(part.shape[0] for part in fused_parts)
    if min_len <= 0:
        raise ValueError(f"No stride features for episode {episode.stem}")
    if any(part.shape[0] != min_len for part in fused_parts):
        shapes_msg = {k: v for k, v in shapes.items()}
        tqdm.write(f"Warning: trimming unequal modality feature lengths for {episode.stem}: {shapes_msg}")

    fused = np.concatenate([part[:min_len] for part in fused_parts], axis=1)
    if fusion_cfg.get("l2_normalize_fused_feature", True):
        fused = l2_normalize_rows(fused)
    if lattice_indices is None:
        lattice_indices = np.arange(frame_offset, min(frame_counts), stride, dtype=np.int64)
    lattice_indices = lattice_indices[:min_len]
    frame_count_full = min(frame_counts)
    return EpisodeFeatures(
        stem=episode.stem,
        frame_count_full=frame_count_full,
        lattice_indices=lattice_indices,
        fused=fused.astype(np.float32, copy=False),
        tactile_full=tactile_full,
        modality_shapes=shapes,
    )


def trim_reference_to_labeled_lattice(features: EpisodeFeatures, checkpoint_data: dict[str, Any]) -> EpisodeFeatures:
    label_end = int(checkpoint_data["segments"][-1]["end_frame_exclusive"])
    if label_end <= 0:
        raise ValueError(f"Invalid labeled lattice end for {features.stem}: {label_end}")
    if features.fused.shape[0] < label_end:
        raise ValueError(
            f"Reference {features.stem} has only {features.fused.shape[0]} stride features, "
            f"but checkpoint labels end at lattice frame {label_end}."
        )
    if features.fused.shape[0] > label_end:
        tqdm.write(
            f"Trimming reference {features.stem}: stride features {features.fused.shape[0]} -> "
            f"labeled lattice frames {label_end}"
        )
        features.fused = features.fused[:label_end]
        features.lattice_indices = features.lattice_indices[:label_end]
    return features


def cosine_distance_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = l2_normalize_rows(source)
    target = l2_normalize_rows(target)
    dist = 1.0 - (source @ target.T)
    return np.clip(dist, 0.0, 2.0).astype(np.float32, copy=False)


def dtw_cost_and_back(distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, m = distance.shape
    cost = np.full((n, m), np.inf, dtype=np.float32)
    back = np.full((n, m), -1, dtype=np.int8)
    cost[0, 0] = distance[0, 0]
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            best = np.inf
            move = -1
            if i > 0 and cost[i - 1, j] < best:
                best = cost[i - 1, j]
                move = 0
            if j > 0 and cost[i, j - 1] < best:
                best = cost[i, j - 1]
                move = 1
            if i > 0 and j > 0 and cost[i - 1, j - 1] < best:
                best = cost[i - 1, j - 1]
                move = 2
            cost[i, j] = distance[i, j] + best
            back[i, j] = move
    return cost, back


def backtrack(back: np.ndarray) -> list[tuple[int, int]]:
    i, j = back.shape[0] - 1, back.shape[1] - 1
    path: list[tuple[int, int]] = []
    while True:
        path.append((i, j))
        move = int(back[i, j])
        if move == -1:
            break
        if move == 0:
            i -= 1
        elif move == 1:
            j -= 1
        elif move == 2:
            i -= 1
            j -= 1
        else:
            raise RuntimeError(f"Bad DTW move {move}")
    path.reverse()
    return path


def path_to_mapping(path: list[tuple[int, int]]) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for source_i, target_j in path:
        mapping.setdefault(int(source_i), []).append(int(target_j))
    return mapping


def map_boundary(
    source_boundary: int,
    mapping: dict[int, list[int]],
    source_len: int,
    target_len: int,
    source_window: int,
) -> int:
    if source_boundary <= 0:
        return 0
    if source_boundary >= source_len:
        return target_len
    start = max(0, source_boundary - source_window)
    end = min(source_len, source_boundary + source_window + 1)
    values: list[int] = []
    for source_i in range(start, end):
        values.extend(mapping.get(source_i, []))
    if values:
        return int(round(float(np.median(np.asarray(values)))))

    for radius in range(source_window + 1, source_len + 1):
        for source_i in (source_boundary - radius, source_boundary + radius):
            if 0 <= source_i < source_len and source_i in mapping:
                return int(round(float(np.median(np.asarray(mapping[source_i])))))
    return min(max(source_boundary, 0), target_len)


def transfer_boundaries_for_reference(
    checkpoint_data: dict[str, Any],
    mapping: dict[int, list[int]],
    source_len: int,
    target_len: int,
    source_window: int,
) -> list[int]:
    segments = checkpoint_data["segments"]
    boundaries = [0]
    for segment in segments[:-1]:
        source_boundary = int(segment["end_frame_exclusive"])
        boundaries.append(map_boundary(source_boundary, mapping, source_len, target_len, source_window))
    boundaries.append(target_len)
    return enforce_monotonic_boundaries(boundaries, target_len, min_gap=1)


def enforce_monotonic_boundaries(boundaries: list[int], max_len: int, min_gap: int) -> list[int]:
    out = [0]
    internal_count = len(boundaries) - 2
    for idx, value in enumerate(boundaries[1:-1], start=1):
        min_allowed = out[-1] + min_gap
        remaining = internal_count - idx + 1
        max_allowed = max_len - remaining * min_gap
        out.append(int(max(min_allowed, min(int(round(value)), max_allowed))))
    out.append(max_len)
    return out


def refinement_sources(cfg: dict[str, Any]) -> list[str]:
    if "feature_sources" in cfg:
        return [str(item) for item in cfg["feature_sources"]]
    if "feature_source" in cfg:
        return [str(cfg["feature_source"])]
    return ["tactile_60d"]


def refinement_needed_indices(boundaries_original: list[int], cfg: dict[str, Any], max_frame: int) -> np.ndarray:
    radius = int(cfg.get("radius_original_frames", 20))
    proto_window = int(cfg.get("prototype_window_original_frames", 40))
    needed: set[int] = set()
    for coarse in boundaries_original[1:-1]:
        start = max(0, int(coarse) - radius)
        end = min(max_frame - 1, int(coarse) + radius)
        needed.update(range(start, end + 1))

        prev_start = max(0, int(coarse) - radius - proto_window)
        prev_end = max(prev_start + 1, int(coarse) - radius)
        needed.update(range(prev_start, prev_end))

        next_start = min(max_frame, int(coarse) + radius + 1)
        next_end = min(max_frame, next_start + proto_window)
        if next_end <= next_start:
            next_start = min(max_frame - 1, int(coarse) + radius)
            next_end = min(max_frame, next_start + 1)
        needed.update(range(next_start, next_end))
    return np.asarray(sorted(i for i in needed if 0 <= i < max_frame), dtype=np.int64)


def extract_dino_selected_frame_features(
    video_path: Path,
    cache_path: Path,
    frame_indices: np.ndarray,
    max_frame: int,
    model: torch.nn.Module,
    device: torch.device,
    dino_cfg: dict[str, Any],
    force: bool,
    desc: str,
) -> np.ndarray:
    meta_path = cache_path.with_suffix(".json")
    requested = np.asarray(sorted(set(int(i) for i in frame_indices)), dtype=np.int64)
    if requested.size == 0:
        raise ValueError("No frame indices requested for selected DINO feature extraction.")

    if cache_path.exists() and meta_path.exists() and not force:
        data = np.load(cache_path)
        cached_indices = data["frame_indices"].astype(np.int64)
        cached_features = data["features"].astype(np.float32)
        if set(requested.tolist()).issubset(set(cached_indices.tolist())):
            dense = np.zeros((max_frame, cached_features.shape[1]), dtype=np.float32)
            dense[cached_indices] = cached_features
            return dense

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    requested_set = set(requested.tolist())
    batch_size = int(dino_cfg.get("batch_size", 1))
    resize_size = int(dino_cfg.get("resize_size", 480))
    embedding_kind = dino_cfg.get("embedding", "cls")
    batch_frames: list[np.ndarray] = []
    batch_indices: list[int] = []
    out_indices: list[int] = []
    out_features: list[np.ndarray] = []

    pbar = tqdm(total=len(requested_set), desc=desc, unit="frame", leave=False)
    frame_index = 0
    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index in requested_set:
                batch_frames.append(frame)
                batch_indices.append(frame_index)
                if len(batch_frames) >= batch_size:
                    feats = run_dino_batch(batch_frames, model, device, resize_size, embedding_kind)
                    out_features.append(feats)
                    out_indices.extend(batch_indices)
                    pbar.update(len(batch_frames))
                    batch_frames = []
                    batch_indices = []
            frame_index += 1
        if batch_frames:
            feats = run_dino_batch(batch_frames, model, device, resize_size, embedding_kind)
            out_features.append(feats)
            out_indices.extend(batch_indices)
            pbar.update(len(batch_frames))
    pbar.close()
    cap.release()

    if not out_features:
        raise RuntimeError(f"No selected frames could be extracted from {video_path}")
    features = np.concatenate(out_features, axis=0).astype(np.float32, copy=False)
    indices = np.asarray(out_indices, dtype=np.int64)
    missing = sorted(requested_set - set(indices.tolist()))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} requested OOI frames from {video_path}; first={missing[0]}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, frame_indices=indices, features=features)
    meta_path.write_text(
        json.dumps(
            {
                "video_path": str(video_path),
                "frame_count_full": max_frame,
                "num_selected_frames": int(indices.size),
                "feature_shape": list(features.shape),
                "selection": "boundary_refinement_windows",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    dense = np.zeros((max_frame, features.shape[1]), dtype=np.float32)
    dense[indices] = features
    return dense


def reference_weight(normalized_cost: float, temperature: float) -> float:
    return float(math.exp(-normalized_cost / max(temperature, 1e-6)))


def weighted_median(values: list[int], weights: list[float]) -> int:
    pairs = sorted(zip(values, weights), key=lambda item: item[0])
    total = sum(max(0.0, w) for _, w in pairs)
    if total <= 0:
        return int(round(float(np.median(np.asarray(values)))))
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += max(0.0, weight)
        if cumulative >= total * 0.5:
            return int(value)
    return int(pairs[-1][0])


def fuse_boundaries(votes: list[dict[str, Any]], top_k: int, target_len: int) -> tuple[list[int], list[dict[str, Any]]]:
    selected = votes[: min(top_k, len(votes))]
    if not selected:
        raise ValueError("No reference DTW votes available.")
    n_boundaries = len(selected[0]["boundaries_lattice"])
    fused = [0]
    diagnostics: list[dict[str, Any]] = []
    for boundary_index in range(1, n_boundaries - 1):
        values = [int(vote["boundaries_lattice"][boundary_index]) for vote in selected]
        weights = [float(vote["weight"]) for vote in selected]
        boundary = weighted_median(values, weights)
        spread = float(np.std(np.asarray(values, dtype=np.float32)))
        diagnostics.append(
            {
                "boundary_index": boundary_index,
                "weighted_median_lattice": boundary,
                "vote_min_lattice": int(min(values)),
                "vote_max_lattice": int(max(values)),
                "vote_std_lattice": spread,
                "num_votes": len(values),
            }
        )
        fused.append(boundary)
    fused.append(target_len)
    return enforce_monotonic_boundaries(fused, target_len, min_gap=1), diagnostics


def refine_original_boundaries_multimodal(
    boundaries_original: list[int],
    feature_arrays: dict[str, np.ndarray],
    cfg: dict[str, Any],
    max_frame: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    if not feature_arrays or not cfg.get("enabled", True):
        return boundaries_original, []
    radius = int(cfg.get("radius_original_frames", 20))
    proto_window = int(cfg.get("prototype_window_original_frames", 40))
    source_weights = {str(k): float(v) for k, v in cfg.get("source_weights", {}).items()}
    refined = [0]
    diagnostics = []
    normalized_features = {
        name: l2_normalize_rows(array.astype(np.float32, copy=False))
        for name, array in feature_arrays.items()
        if array is not None and array.shape[0] >= max_frame
    }

    for boundary_index, coarse in enumerate(boundaries_original[1:-1], start=1):
        start = max(refined[-1] + 1, coarse - radius)
        end = min(max_frame - 1, coarse + radius)
        if end <= start:
            refined_boundary = max(refined[-1] + 1, min(coarse, max_frame - 1))
            refined.append(refined_boundary)
            continue

        prev_start = max(0, coarse - radius - proto_window)
        prev_end = max(prev_start + 1, coarse - radius)
        next_start = min(max_frame, coarse + radius + 1)
        next_end = min(max_frame, next_start + proto_window)
        if next_end <= next_start:
            next_start = min(max_frame - 1, coarse + radius)
            next_end = min(max_frame, next_start + 1)

        prototypes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for source_name, feature_array in normalized_features.items():
            prev_proto = feature_array[prev_start:prev_end].mean(axis=0)
            next_proto = feature_array[next_start:next_end].mean(axis=0)
            prev_proto = prev_proto / max(float(np.linalg.norm(prev_proto)), 1e-12)
            next_proto = next_proto / max(float(np.linalg.norm(next_proto)), 1e-12)
            prototypes[source_name] = (prev_proto, next_proto)

        best_boundary = start
        best_score = -np.inf
        for candidate in range(start, end + 1):
            score = 0.0
            for source_name, feature_array in normalized_features.items():
                prev_proto, next_proto = prototypes[source_name]
                weight = source_weights.get(source_name, 1.0)
                prev_part = feature_array[start:candidate]
                next_part = feature_array[candidate : end + 1]
                prev_score = float((prev_part @ prev_proto).sum()) if prev_part.size else 0.0
                next_score = float((next_part @ next_proto).sum()) if next_part.size else 0.0
                score += weight * (prev_score + next_score)
            if score > best_score:
                best_score = score
                best_boundary = candidate
        refined.append(best_boundary)
        diagnostics.append(
            {
                "boundary_index": boundary_index,
                "coarse_original_frame": int(coarse),
                "refined_original_frame": int(best_boundary),
                "search_start": int(start),
                "search_end_inclusive": int(end),
                "score": float(best_score),
                "feature_sources": list(normalized_features.keys()),
                "source_weights": source_weights,
            }
        )
    refined.append(max_frame)
    return enforce_monotonic_boundaries(refined, max_frame, min_gap=int(cfg.get("min_segment_original_frames", 1))), diagnostics


def boundary_confidence(diagnostics: list[dict[str, Any]], selected_votes: list[dict[str, Any]], temperature: float) -> list[dict[str, Any]]:
    mean_cost = float(np.mean([vote["normalized_cost"] for vote in selected_votes])) if selected_votes else 1.0
    match_quality = float(math.exp(-mean_cost / max(temperature, 1e-6)))
    out = []
    for item in diagnostics:
        std = float(item["vote_std_lattice"])
        agreement = 1.0 / (1.0 + std / 5.0)
        conf = max(0.0, min(1.0, agreement * match_quality))
        enriched = dict(item)
        enriched.update(
            {
                "reference_agreement_score": agreement,
                "reference_match_quality": match_quality,
                "confidence": conf,
            }
        )
        out.append(enriched)
    return out


def segments_from_boundaries(
    labels: list[str],
    boundaries_lattice: list[int],
    boundaries_original: list[int],
    boundary_conf: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    conf_by_end_boundary = {int(item["boundary_index"]): float(item["confidence"]) for item in boundary_conf}
    lattice_segments = []
    original_segments = []
    for idx, label in enumerate(labels):
        start_l = int(boundaries_lattice[idx])
        end_l = int(boundaries_lattice[idx + 1])
        start_o = int(boundaries_original[idx])
        end_o = int(boundaries_original[idx + 1])
        start_conf = conf_by_end_boundary.get(idx, 1.0 if idx == 0 else None)
        end_conf = conf_by_end_boundary.get(idx + 1, 1.0 if idx == len(labels) - 1 else None)
        conf_values = [v for v in (start_conf, end_conf) if v is not None]
        segment_conf = float(np.mean(conf_values)) if conf_values else None
        lattice_segments.append(
            {
                "segment_id": idx,
                "label": label,
                "start_frame": start_l,
                "end_frame_exclusive": end_l,
                "end_frame_inclusive": end_l - 1,
                "num_frames": max(0, end_l - start_l),
                "confidence": segment_conf,
            }
        )
        original_segments.append(
            {
                "segment_id": idx,
                "label": label,
                "start_frame": start_o,
                "end_frame_exclusive": end_o,
                "end_frame_inclusive": end_o - 1,
                "num_frames": max(0, end_o - start_o),
                "confidence": segment_conf,
            }
        )
    return original_segments, lattice_segments


def write_alignment_jsonl(path: Path, dtw_path: list[tuple[int, int]], distance: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for step, (source_i, target_j) in enumerate(dtw_path):
            f.write(
                json.dumps(
                    {
                        "dtw_step": step,
                        "source_lattice_frame": int(source_i),
                        "target_lattice_frame": int(target_j),
                        "cosine_distance": float(distance[source_i, target_j]),
                        "cosine_similarity": float(1.0 - distance[source_i, target_j]),
                    }
                )
                + "\n"
            )


def maybe_render_matrix(path: Path, distance: np.ndarray, dtw_path: list[tuple[int, int]], max_pixels: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        tqdm.write("matplotlib not installed; skipping DTW matrix PNG.")
        return
    source_len, target_len = distance.shape
    step = max(1, int(np.ceil(max(source_len, target_len) / max_pixels)))
    rendered = distance[::step, ::step]
    arr = np.asarray(dtw_path, dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 8), dpi=160)
    plt.imshow(rendered, origin="lower", aspect="auto", cmap="viridis")
    plt.plot(arr[:, 1] / step, arr[:, 0] / step, color="red", linewidth=1.0)
    plt.xlabel("Target lattice frame")
    plt.ylabel("Reference lattice frame")
    plt.title("Stride-10 fused-feature cosine distance with DTW path")
    plt.colorbar(label="cosine distance")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def labels_from_canonical_reference(reference_checkpoints: list[dict[str, Any]]) -> list[str]:
    labels = [segment["label"] for segment in reference_checkpoints[0]["segments"]]
    for data in reference_checkpoints[1:]:
        other = [segment["label"] for segment in data["segments"]]
        if other != labels:
            raise ValueError("Reference checkpoint label order differs across references.")
    return labels


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    reference_root = as_path(paths["reference_root"])
    target_root = as_path(paths["target_root"])
    output_dir = as_path(paths["output_checkpoint_dir"])
    debug_dir = as_path(paths["debug_dir"])
    cache_root = as_path(paths["feature_cache_dir"])
    model_dir = as_path(paths["dino_model_dir"])
    data_cfg = config["data"]
    stride = int(data_cfg["stride"])
    frame_offset = int(data_cfg.get("frame_offset", 0))

    references = discover_episodes(reference_root, data_cfg["modalities"], require_checkpoints=True)
    targets = discover_episodes(target_root, data_cfg["modalities"], require_checkpoints=False)
    if not references:
        raise RuntimeError(f"No complete reference episodes found in {reference_root}")
    if not targets:
        raise RuntimeError(f"No complete target episodes found in {target_root}")

    reference_checkpoint_data = [validate_checkpoint_json(ep.checkpoints_json, stride) for ep in references if ep.checkpoints_json]
    labels = labels_from_canonical_reference(reference_checkpoint_data)

    print("Multi-reference DTW label transfer")
    print(f"  references : {len(references)}")
    print(f"  targets    : {len(targets)}")
    print(f"  stride     : {stride} frames, offset={frame_offset}")
    print(f"  labels     : {len(labels)}")
    print(f"  model      : {model_dir}")
    print(f"  output     : {output_dir}")
    if args.validate_only:
        print("Validation OK.")
        return 0

    overall = tqdm(total=6, desc="Overall stages", unit="stage")

    all_episodes = references + targets
    tactile_mean, tactile_std = compute_tactile_stats(
        all_episodes,
        data_cfg["modalities"],
        cache_root,
        stride,
        frame_offset,
        force=args.force_features,
    )
    overall.update(1)

    if not model_dir.exists():
        raise FileNotFoundError(f"DINO model folder not found: {model_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This ViT-H+ pipeline is intended for GPU inference.")
    device = torch.device("cuda")
    dtype = torch_dtype(config["dino"].get("dtype", "float16"))
    model = AutoModel.from_pretrained(
        str(model_dir),
        local_files_only=bool(config["dino"].get("local_files_only", True)),
        trust_remote_code=bool(config["dino"].get("trust_remote_code", False)),
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    overall.update(1)

    reference_features = []
    for ep, checkpoint_data in tqdm(
        list(zip(references, reference_checkpoint_data)),
        desc="Reference features",
        unit="episode",
    ):
        features = build_episode_features(
            ep,
            "reference",
            model,
            device,
            config,
            tactile_mean,
            tactile_std,
            args.force_features,
        )
        reference_features.append(trim_reference_to_labeled_lattice(features, checkpoint_data))
    overall.update(1)

    target_features = []
    for ep in tqdm(targets, desc="Target features", unit="episode"):
        target_features.append(
            build_episode_features(ep, "target", model, device, config, tactile_mean, tactile_std, args.force_features)
        )
    overall.update(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)
    scores_csv = output_dir / "multi_reference_dtw_scores.csv"
    csv_rows = []

    for target_ep, target_feat in tqdm(list(zip(targets, target_features)), desc="Target DTW transfer", unit="target"):
        votes = []
        for ref_ep, ref_data, ref_feat in tqdm(
            list(zip(references, reference_checkpoint_data, reference_features)),
            desc=f"DTW refs -> {target_ep.stem[:28]}",
            unit="ref",
            leave=False,
        ):
            distance = cosine_distance_matrix(ref_feat.fused, target_feat.fused)
            cost, back = dtw_cost_and_back(distance)
            path = backtrack(back)
            mapping = path_to_mapping(path)
            normalized_cost = float(cost[-1, -1] / max(1, len(path)))
            weight = reference_weight(normalized_cost, float(config["dtw"]["temperature"]))
            boundaries = transfer_boundaries_for_reference(
                ref_data,
                mapping,
                source_len=ref_feat.fused.shape[0],
                target_len=target_feat.fused.shape[0],
                source_window=int(config["dtw"].get("boundary_source_window", 2)),
            )
            vote = {
                "reference_stem": ref_ep.stem,
                "normalized_cost": normalized_cost,
                "total_cost": float(cost[-1, -1]),
                "path_length": len(path),
                "weight": weight,
                "boundaries_lattice": boundaries,
                "distance": distance,
                "path": path,
            }
            votes.append(vote)
            csv_rows.append(
                {
                    "target_stem": target_ep.stem,
                    "reference_stem": ref_ep.stem,
                    "normalized_cost": normalized_cost,
                    "total_cost": float(cost[-1, -1]),
                    "path_length": len(path),
                    "weight": weight,
                }
            )

        votes.sort(key=lambda row: row["normalized_cost"])
        top_k = int(config["dtw"]["top_k"])
        selected_votes = votes[: min(top_k, len(votes))]
        fused_lattice, boundary_diag = fuse_boundaries(votes, top_k=top_k, target_len=target_feat.fused.shape[0])
        boundary_conf = boundary_confidence(
            boundary_diag,
            selected_votes,
            temperature=float(config["dtw"]["temperature"]),
        )
        coarse_original = [min(int(b * stride + frame_offset), target_feat.frame_count_full) for b in fused_lattice]
        refine_cfg = config["boundary_refinement"]
        refine_features: dict[str, np.ndarray] = {}
        sources = refinement_sources(refine_cfg)
        if "tactile_60d" in sources:
            if target_feat.tactile_full is None:
                tqdm.write(f"Warning: tactile_60d requested for refinement but missing for {target_ep.stem}")
            else:
                refine_features["tactile_60d"] = target_feat.tactile_full
        if "ooi_zoom" in sources:
            needed_indices = refinement_needed_indices(
                coarse_original,
                refine_cfg,
                target_feat.frame_count_full,
            )
            refine_features["ooi_zoom"] = extract_dino_selected_frame_features(
                target_ep.modality_files["ooi_zoom"],
                cache_file(
                    cache_root,
                    "target",
                    target_ep.stem,
                    "ooi_zoom_refinement",
                    (
                        f"r{int(refine_cfg.get('radius_original_frames', 20))}"
                        f"_p{int(refine_cfg.get('prototype_window_original_frames', 40))}"
                        "_dinov3_cls.npz"
                    ),
                ),
                needed_indices,
                target_feat.frame_count_full,
                model,
                device,
                config["dino"],
                args.force_features,
                desc=f"refine:{target_ep.stem[:24]}:ooi",
            )
        refined_original, refine_diag = refine_original_boundaries_multimodal(
            coarse_original,
            refine_features,
            refine_cfg,
            max_frame=target_feat.frame_count_full,
        )
        original_segments, lattice_segments = segments_from_boundaries(
            labels,
            fused_lattice,
            refined_original,
            boundary_conf,
        )

        debug_target_dir = debug_dir / target_ep.stem
        for rank, vote in enumerate(selected_votes[: int(config["dtw"].get("save_debug_for_top_k", 3))], start=1):
            if config["output"].get("write_alignment_jsonl", True):
                write_alignment_jsonl(
                    debug_target_dir / f"top{rank:02d}__{vote['reference_stem']}__alignment.jsonl",
                    vote["path"],
                    vote["distance"],
                )
            maybe_render_matrix(
                debug_target_dir / f"top{rank:02d}__{vote['reference_stem']}__dtw_matrix.png",
                vote["distance"],
                vote["path"],
                int(config["dtw"].get("max_matrix_image_pixels", 1600)),
            )

        payload = {
            "schema_version": "1.0",
            "description": "Multi-reference stride-10 DTW transferred checkpoint labels for one target episode.",
            "video_stem": target_ep.stem,
            "video_file": str(target_ep.modality_files.get("ooi_zoom") or next(iter(target_ep.modality_files.values()))),
            "frame_indexing": {
                "base": 0,
                "segments": "full-rate original video frame indices",
                "segments_lattice": "stride-10 lattice frame indices",
                "start_frame": "inclusive",
                "end_frame_exclusive": "exclusive",
                "annotation_sampling": {
                    "type": "10x_speedup_lattice1",
                    "original_frame_stride": stride,
                    "original_frame_offset": frame_offset,
                    "sampled_original_frames": "0, 10, 20, 30, 40, ...",
                    "annotation_frame_k_maps_to_original_frame": f"k * {stride} + {frame_offset}",
                },
            },
            "summary": {
                "num_references_total": len(references),
                "top_k": len(selected_votes),
                "num_segments": len(original_segments),
                "target_full_frame_count": target_feat.frame_count_full,
                "target_lattice_frame_count": int(target_feat.fused.shape[0]),
                "best_reference_stem": selected_votes[0]["reference_stem"],
                "best_reference_normalized_cost": selected_votes[0]["normalized_cost"],
                "mean_topk_normalized_cost": float(np.mean([v["normalized_cost"] for v in selected_votes])),
            },
            "method": {
                "name": "multi_reference_stride10_dtw",
                "distance": "1 - cosine_similarity over L2-normalized fused features",
                "modalities": data_cfg["modalities"],
                "boundary_fusion": "weighted median over top-K references",
                "reference_weight": "exp(-normalized_dtw_cost / temperature)",
                "boundary_refinement": config["boundary_refinement"],
            },
            "labels": labels,
            "segments": original_segments,
            "segments_lattice": lattice_segments,
            "boundaries": {
                "fused_lattice": fused_lattice,
                "coarse_original": coarse_original,
                "refined_original": refined_original,
                "confidence": boundary_conf,
                "refinement_diagnostics": refine_diag,
            },
            "top_references": [
                {
                    "rank": rank,
                    "reference_stem": vote["reference_stem"],
                    "normalized_cost": vote["normalized_cost"],
                    "total_cost": vote["total_cost"],
                    "path_length": vote["path_length"],
                    "weight": vote["weight"],
                    "boundaries_lattice": vote["boundaries_lattice"],
                }
                for rank, vote in enumerate(selected_votes, start=1)
            ],
        }
        if config["output"].get("include_per_reference_boundary_votes", True):
            payload["all_reference_votes"] = [
                {
                    "reference_stem": vote["reference_stem"],
                    "normalized_cost": vote["normalized_cost"],
                    "weight": vote["weight"],
                    "boundaries_lattice": vote["boundaries_lattice"],
                }
                for vote in votes
            ]
        out_path = output_dir / f"{target_ep.stem}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tqdm.write(f"Wrote transferred checkpoints: {out_path}")

    overall.update(1)

    if config["output"].get("write_reference_scores_csv", True):
        with scores_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["target_stem", "reference_stem", "normalized_cost", "total_cost", "path_length", "weight"],
            )
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"Wrote DTW score CSV: {scores_csv}")
    overall.update(1)
    overall.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
