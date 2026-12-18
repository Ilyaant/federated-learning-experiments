"""Генерация фрагментов изображений и каскада кратных аугментаций.

Точно воспроизводит логику разбиения на фрагменты и аугментаций из эксперимента
с федеративным обучением (ветка ``texture-federated-experiment``):
- Базовый датасет: ``data/dataset2_exp_prepared_flatfield_filesplit`` (train/val/test).
- Сетка фрагментов 224x224 с перекрытием 50% (шаг 112 пк + крайний ряд/столбец
  по границе кадра -> 300 фрагментов на кадр 2272x1704) на ВСЕХ выборках (train, val, test).
- Случайный сдвиг узлов сетки ``[-stride//2, +stride//2]`` = ``[-56, +56]`` пк
  с ограничением в границах кадра применяется ТОЛЬКО на ``train``.
- Каскад из 5 аугментаций (без масштабирования контраста), каждая из которых
  кратно расширяет текущее множество фрагментов (на train, val и test):
    0) чистые фрагменты                       ->  1x (300 / кадр)
    1) + поворот кратно 90° (90°, 180°, 270°) ->  4x (1 200 / кадр)
    2) + горизонтальное отражение             ->  8x (2 400 / кадр)
    3) + вертикальное отражение               -> 16x (4 800 / кадр)
    4) + линейный градиент освещённости       -> 32x (9 600 / кадр)
    5) + аддитивный гауссов шум               -> 64x (19 200 / кадр)

Может вызываться как модуль из оркестратора SFTP или напрямую из CLI для локальной проверки:
    python scripts/patch_generator.py --limit-images 1 --output-dir /tmp/sample_patches
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import yaml

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SourceImageTask:
    """Описание одного исходного кадра для нарезки и аугментации."""

    split: str
    class_name: str
    src_path: str
    rel_stem: str  # Относительный путь внутри {split}/{class} без расширения

    @property
    def image_key(self) -> str:
        return f"{self.split}/{self.class_name}/{self.rel_stem}"


@dataclass(frozen=True)
class PatchGenConfig:
    """Параметры нарезки и каскада аугментаций."""

    seed: int = 42
    grayscale: bool = True
    subdir_per_image: bool = True
    png_compress_level: int = 1
    patch_size: int = 224
    overlap: float = 0.5
    downscale: float = 1.0
    pad_mode: str = "reflect"
    train_grid_jitter: bool = True
    rot90_mode: str = "all_4"  # all_4 | plus_90 | random_1 | none
    hflip: bool = True
    vflip: bool = True
    illum_enabled: bool = True
    illum_max_strength: float = 0.02
    noise_enabled: bool = True
    noise_std: float = 0.01
    noise_space: str = "federated"  # federated ([-1, 1]) | unit ([0, 1])

    @property
    def stride(self) -> int:
        return max(1, int(self.patch_size * (1.0 - self.overlap)))

    def stage_multipliers(self) -> List[Tuple[str, int, int]]:
        """Возвращает список (название_этапа, множитель_шага, накопленный_множитель)."""
        stages: List[Tuple[str, int, int]] = []
        cum = 1
        stages.append(("0. Чистые фрагменты (clean)", 1, cum))

        if self.rot90_mode == "all_4":
            cum *= 4
            stages.append(("1. + Поворот кратно 90° (90°, 180°, 270°)", 4, cum))
        elif self.rot90_mode in {"plus_90", "random_1"}:
            cum *= 2
            stages.append((f"1. + Поворот кратно 90° ({self.rot90_mode})", 2, cum))

        if self.hflip:
            cum *= 2
            stages.append(("2. + Горизонтальное отражение (hflip)", 2, cum))

        if self.vflip:
            cum *= 2
            stages.append(("3. + Вертикальное отражение (vflip)", 2, cum))

        if self.illum_enabled and self.illum_max_strength > 0:
            cum *= 2
            stages.append(
                (f"4. + Градиент освещённости (max_strength={self.illum_max_strength})", 2, cum)
            )

        if self.noise_enabled and self.noise_std > 0:
            cum *= 2
            stages.append(
                (f"5. + Аддитивный гауссов шум (std={self.noise_std}, space={self.noise_space})", 2, cum)
            )

        return stages

    @property
    def total_multiplier(self) -> int:
        return self.stage_multipliers()[-1][2]

    @classmethod
    def from_dict(cls, cfg: dict) -> "PatchGenConfig":
        ds = cfg.get("dataset", {})
        pt = cfg.get("patches", {})
        aug = cfg.get("augmentations", {})
        illum = aug.get("illumination_gradient") or {}
        noise = aug.get("gaussian_noise") or {}

        patch_size = int(pt.get("size", 224))
        overlap = float(pt.get("overlap", 0.5))
        downscale = float(pt.get("downscale", 1.0))
        if patch_size <= 0:
            raise ValueError(f"patches.size must be > 0, got {patch_size}")
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"patches.overlap must satisfy 0 <= overlap < 1, got {overlap}")
        if downscale < 1.0:
            raise ValueError(f"patches.downscale must be >= 1.0, got {downscale}")

        rot90_mode = str(aug.get("rot90_mode", "all_4"))
        if rot90_mode not in {"all_4", "plus_90", "random_1", "none"}:
            raise ValueError(f"Unsupported rot90_mode: {rot90_mode!r}")

        noise_space = str(noise.get("space", "federated"))
        if noise_space not in {"federated", "unit"}:
            raise ValueError(f"Unsupported gaussian_noise.space: {noise_space!r}")

        return cls(
            seed=int(cfg.get("seed", 42)),
            grayscale=bool(ds.get("grayscale", True)),
            subdir_per_image=bool(ds.get("subdir_per_image", True)),
            png_compress_level=int(ds.get("png_compress_level", 1)),
            patch_size=patch_size,
            overlap=overlap,
            downscale=downscale,
            pad_mode=str(pt.get("pad_mode", "reflect")),
            train_grid_jitter=bool(pt.get("train_grid_jitter", True)),
            rot90_mode=rot90_mode,
            hflip=bool(aug.get("hflip", True)),
            vflip=bool(aug.get("vflip", True)),
            illum_enabled=bool(illum.get("enabled", True)),
            illum_max_strength=float(illum.get("max_strength", 0.02)),
            noise_enabled=bool(noise.get("enabled", True)),
            noise_std=float(noise.get("std", 0.01)),
            noise_space=noise_space,
        )


def discover_source_images(
    source_root: str | Path,
    splits: Sequence[str] = ("train", "val", "test"),
) -> List[SourceImageTask]:
    """Собирает детерминированно отсортированный список исходных кадров по всем выборкам."""
    root = Path(source_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {root}")

    tasks: List[SourceImageTask] = []
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory does not exist: {split_dir}")

        class_names = sorted(
            d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith("_")
        )
        for cls in class_names:
            cls_dir = split_dir / cls
            files = sorted(
                f for f in cls_dir.rglob("*") if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
            )
            for f in files:
                rel_no_ext = f.relative_to(cls_dir).with_suffix("").as_posix()
                tasks.append(
                    SourceImageTask(
                        split=split,
                        class_name=cls,
                        src_path=str(f),
                        rel_stem=rel_no_ext,
                    )
                )
    return tasks


def scaled_dimensions(width: int, height: int, downscale: float) -> Tuple[int, int]:
    if downscale == 1.0:
        return width, height
    return max(1, round(width / downscale)), max(1, round(height / downscale))


def grid_positions(size: int, patch_size: int, stride: int) -> List[int]:
    """Координаты вдоль одной оси (идентично ``PatchExtractor._positions`` в FL-эксперименте)."""
    if size <= patch_size:
        return [0]
    positions = list(range(0, size - patch_size + 1, stride))
    if positions[-1] != size - patch_size:
        positions.append(size - patch_size)
    return positions


def grid_coordinates(width: int, height: int, patch_size: int, stride: int) -> List[Tuple[int, int]]:
    xs = grid_positions(width, patch_size, stride)
    ys = grid_positions(height, patch_size, stride)
    return [(x, y) for y in ys for x in xs]


def count_base_patches_for_image(path: str | Path, gen_cfg: PatchGenConfig) -> Tuple[int, int, int]:
    """Читает только заголовок файла и возвращает ``(width, height, num_base_patches)``."""
    with Image.open(path) as im:
        w, h = scaled_dimensions(im.size[0], im.size[1], gen_cfg.downscale)
    coords = grid_coordinates(w, h, gen_cfg.patch_size, gen_cfg.stride)
    return w, h, len(coords)


def _deterministic_patch_rng(seed: int, image_key: str, patch_idx: int) -> np.random.Generator:
    """Детерминированный генератор случайных чисел для конкретного фрагмента.

    Не зависит от разбиения кадра на подзадачи и числа CPU-воркеров.
    """
    digest = hashlib.blake2b(
        f"{seed}:{image_key}:{patch_idx}".encode("utf-8"),
        digest_size=16,
    ).digest()
    entropy = np.frombuffer(digest, dtype=np.uint32)
    return np.random.default_rng(entropy)


def _load_and_pad_image(path: str, gen_cfg: PatchGenConfig) -> Tuple[np.ndarray, int, int]:
    """Загружает кадр как ``uint8`` массив ``[H, W]`` (или ``[H, W, 3]``) и при необходимости дополняет до patch_size."""
    mode = "L" if gen_cfg.grayscale else "RGB"
    with Image.open(path) as img:
        scaled = scaled_dimensions(*img.size, gen_cfg.downscale)
        if scaled != img.size and hasattr(img, "draft"):
            img.draft(mode, scaled)
        img = img.convert(mode)
        if scaled != img.size:
            img = img.resize(scaled, Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.uint8)

    orig_h, orig_w = arr.shape[:2]
    pad_h = max(0, gen_cfg.patch_size - orig_h)
    pad_w = max(0, gen_cfg.patch_size - orig_w)
    if pad_h or pad_w:
        pad_mode = "reflect" if gen_cfg.pad_mode == "reflect" else "edge"
        if pad_mode == "reflect" and (pad_w >= orig_w or pad_h >= orig_h or orig_w <= 1 or orig_h <= 1):
            pad_mode = "edge"
        pad_spec = ((0, pad_h), (0, pad_w)) if arr.ndim == 2 else ((0, pad_h), (0, pad_w), (0, 0))
        arr = np.pad(arr, pad_spec, mode=pad_mode)

    return arr, orig_w, orig_h


def _append_tag(existing: str, added: str) -> str:
    return added if existing == "clean" else f"{existing}_{added}"


def expand_patch_cascade(
    base_patch_u8: np.ndarray,
    rng: np.random.Generator,
    gen_cfg: PatchGenConfig,
    ys_lin: np.ndarray,
    xs_lin: np.ndarray,
) -> List[Tuple[np.ndarray, str]]:
    """Применяет каскад аугментаций с кратным расширением выборки для одного базового фрагмента.

    Возвращает список пар ``(uint8_patch, aug_tag)``, содержащий:
    - чистый фрагмент (``clean``),
    - фрагменты с одиночными аугментациями,
    - фрагменты со всеми промежуточными комбинациями,
    - фрагменты со всеми аугментациями сразу.
    """
    # Этап 0: чистый фрагмент (1x)
    geom_patches: List[np.ndarray] = [base_patch_u8]
    geom_tags: List[str] = ["clean"]

    # Этап 1: поворот кратно 90° (x4 для all_4, x2 для plus_90/random_1)
    if gen_cfg.rot90_mode == "all_4":
        base_items = list(zip(geom_patches, geom_tags))
        geom_patches = []
        geom_tags = []
        for p, t in base_items:
            geom_patches.append(p)
            geom_tags.append(t)
            for k, deg in ((1, "r90"), (2, "r180"), (3, "r270")):
                geom_patches.append(np.rot90(p, k, axes=(0, 1)))
                geom_tags.append(_append_tag(t, deg))
    elif gen_cfg.rot90_mode == "plus_90":
        added_p = [np.rot90(p, 1, axes=(0, 1)) for p in geom_patches]
        added_t = [_append_tag(t, "r90") for t in geom_tags]
        geom_patches.extend(added_p)
        geom_tags.extend(added_t)
    elif gen_cfg.rot90_mode == "random_1":
        added_p = []
        added_t = []
        for p, t in zip(geom_patches, geom_tags):
            k = int(rng.integers(1, 4))
            deg = {1: "r90", 2: "r180", 3: "r270"}[k]
            added_p.append(np.rot90(p, k, axes=(0, 1)))
            added_t.append(_append_tag(t, deg))
        geom_patches.extend(added_p)
        geom_tags.extend(added_t)

    # Этап 2: горизонтальное отражение (x2)
    if gen_cfg.hflip:
        added_p = [np.fliplr(p) for p in geom_patches]
        added_t = [_append_tag(t, "hf") for t in geom_tags]
        geom_patches.extend(added_p)
        geom_tags.extend(added_t)

    # Этап 3: вертикальное отражение (x2)
    if gen_cfg.vflip:
        added_p = [np.flipud(p) for p in geom_patches]
        added_t = [_append_tag(t, "vf") for t in geom_tags]
        geom_patches.extend(added_p)
        geom_tags.extend(added_t)

    # Переходим во float32 [0, 255] перед фотометрическими аугментациями, чтобы при комбинации
    # illum + noise не было промежуточного квантования в uint8 (как в T.Compose).
    # Чисто геометрические копии останутся побитово идентичными исходным uint8.
    has_illum = gen_cfg.illum_enabled and gen_cfg.illum_max_strength > 0.0
    has_noise = gen_cfg.noise_enabled and gen_cfg.noise_std > 0.0

    if not has_illum and not has_noise:
        return [
            (np.ascontiguousarray(p, dtype=np.uint8), t)
            for p, t in zip(geom_patches, geom_tags)
        ]

    # Массив текущих фрагментов во float32 в шкале [0, 255]
    pool_f32: np.ndarray = np.stack([p.astype(np.float32) for p in geom_patches], axis=0)
    pool_is_exact_u8: List[bool] = [True] * len(geom_patches)
    pool_tags: List[str] = list(geom_tags)

    # Этап 4: градиент освещённости (x2)
    # В FL-эксперименте: max_strength * 2.0 в [-1, 1] == max_strength в [0, 1] == max_strength * 255 в [0, 255].
    if has_illum:
        n_cur = pool_f32.shape[0]
        amp_255 = gen_cfg.illum_max_strength * 255.0
        gx = rng.uniform(-amp_255, amp_255, size=(n_cur, 1, 1)).astype(np.float32)
        gy = rng.uniform(-amp_255, amp_255, size=(n_cur, 1, 1)).astype(np.float32)
        grad = gy * ys_lin + gx * xs_lin  # (n_cur, H, W)
        if pool_f32.ndim == 4:
            grad = grad[..., None]
        illum_f32 = np.clip(pool_f32 + grad, 0.0, 255.0)

        pool_f32 = np.concatenate([pool_f32, illum_f32], axis=0)
        pool_is_exact_u8.extend([False] * n_cur)
        pool_tags.extend([_append_tag(t, "il") for t in pool_tags[:n_cur]])

    # Этап 5: аддитивный гауссов шум (x2)
    # В FL-эксперименте (space='federated'): тензор нормализован (x - 0.5)/0.5 в [-1, 1],
    # поэтому std=0.01 в [-1, 1] соответствует std * 127.5 в шкале [0, 255].
    # В режиме space='unit' std задан в [0, 1] -> std * 255.0 в шкале [0, 255].
    if has_noise:
        n_cur = pool_f32.shape[0]
        scale_255 = 127.5 if gen_cfg.noise_space == "federated" else 255.0
        noise_sigma = gen_cfg.noise_std * scale_255
        noise = rng.normal(0.0, noise_sigma, size=pool_f32.shape).astype(np.float32)
        noisy_f32 = np.clip(pool_f32 + noise, 0.0, 255.0)

        pool_f32 = np.concatenate([pool_f32, noisy_f32], axis=0)
        pool_is_exact_u8.extend([False] * n_cur)
        pool_tags.extend([_append_tag(t, "ns") for t in pool_tags[:n_cur]])

    results: List[Tuple[np.ndarray, str]] = []
    for idx, tag in enumerate(pool_tags):
        if pool_is_exact_u8[idx]:
            # Первые len(geom_patches) элементов не менялись фотометрически
            u8 = np.ascontiguousarray(geom_patches[idx], dtype=np.uint8)
        else:
            u8 = np.rint(pool_f32[idx]).astype(np.uint8)
        results.append((u8, tag))
    return results


def generate_patches_for_slice(
    args: Tuple[SourceImageTask, str, PatchGenConfig, Optional[Tuple[int, int]]],
) -> Dict[str, object]:
    """Генерирует и сохраняет на диск срез ``[start_idx, end_idx)`` базовых фрагментов одного кадра."""
    task, staging_root_str, gen_cfg, patch_range = args
    staging_root = Path(staging_root_str)

    arr, orig_w, orig_h = _load_and_pad_image(task.src_path, gen_cfg)
    coords = grid_coordinates(orig_w, orig_h, gen_cfg.patch_size, gen_cfg.stride)

    start_idx, end_idx = patch_range if patch_range is not None else (0, len(coords))
    slice_coords = coords[start_idx:end_idx]

    ps = gen_cfg.patch_size
    half_stride = gen_cfg.stride // 2
    apply_jitter = task.split == "train" and gen_cfg.train_grid_jitter and half_stride > 0

    ys_lin = np.linspace(-1.0, 1.0, ps, dtype=np.float32).reshape(1, ps, 1)
    xs_lin = np.linspace(-1.0, 1.0, ps, dtype=np.float32).reshape(1, 1, ps)

    if gen_cfg.subdir_per_image:
        out_dir = staging_root / task.split / task.class_name / task.rel_stem
        file_prefix = ""
    else:
        safe_stem = task.rel_stem.replace("/", "__")
        out_dir = staging_root / task.split / task.class_name
        file_prefix = f"{safe_stem}__"

    out_dir.mkdir(parents=True, exist_ok=True)
    pil_mode = "L" if gen_cfg.grayscale else "RGB"
    compress_level = gen_cfg.png_compress_level

    written_files = 0
    written_bytes = 0
    max_x = max(0, arr.shape[1] - ps)
    max_y = max(0, arr.shape[0] - ps)
    buf = io.BytesIO()

    for offset, (gx, gy) in enumerate(slice_coords):
        patch_idx = start_idx + offset
        rng = _deterministic_patch_rng(gen_cfg.seed, task.image_key, patch_idx)
        x, y = gx, gy
        if apply_jitter:
            dx = int(rng.integers(-half_stride, half_stride + 1))
            dy = int(rng.integers(-half_stride, half_stride + 1))
            x = min(max_x, max(0, x + dx))
            y = min(max_y, max(0, y + dy))

        base_patch = arr[y : y + ps, x : x + ps]
        variants = expand_patch_cascade(base_patch, rng, gen_cfg, ys_lin, xs_lin)

        coord_prefix = f"{file_prefix}p{patch_idx:03d}_x{x:04d}_y{y:04d}__"
        for patch_u8, aug_tag in variants:
            buf.seek(0)
            buf.truncate(0)
            Image.fromarray(patch_u8, mode=pil_mode).save(
                buf,
                format="PNG",
                compress_level=compress_level,
            )
            data = buf.getvalue()
            (out_dir / f"{coord_prefix}{aug_tag}.png").write_bytes(data)
            written_files += 1
            written_bytes += len(data)

    return {
        "image_key": task.image_key,
        "split": task.split,
        "class_name": task.class_name,
        "base_patches": len(slice_coords),
        "written_files": written_files,
        "written_bytes": written_bytes,
    }


def generate_patches_for_image(args: Tuple[SourceImageTask, str, PatchGenConfig]) -> Dict[str, object]:
    """Генерирует и сохраняет на диск все фрагменты и их аугментации для одного исходного кадра."""
    task, staging_root_str, gen_cfg = args
    return generate_patches_for_slice((task, staging_root_str, gen_cfg, None))


def generate_chunk(
    tasks: Sequence[SourceImageTask],
    chunk_dir: str | Path,
    gen_cfg: PatchGenConfig,
    cpu_workers: int = 8,
) -> Dict[str, object]:
    """Генерирует пачку исходных кадров в ``chunk_dir`` параллельно на всех доступных ядрах CPU."""
    chunk_path = Path(chunk_dir)
    chunk_path.mkdir(parents=True, exist_ok=True)
    if not tasks:
        return {"num_images": 0, "base_patches": 0, "written_files": 0, "written_bytes": 0, "images": []}

    avail_cpus = max(1, min(int(cpu_workers), os.cpu_count() or 1))
    # Если ядер больше, чем кадров в чанке (например, 12 ядер и 4 кадра),
    # делим каждый кадр на несколько срезов, чтобы загрузить все CPU-воркеры равномерно.
    slices_per_image = max(1, (avail_cpus + len(tasks) - 1) // len(tasks))

    worker_args: List[Tuple[SourceImageTask, str, PatchGenConfig, Optional[Tuple[int, int]]]] = []
    for t in tasks:
        if slices_per_image == 1:
            worker_args.append((t, str(chunk_path), gen_cfg, None))
        else:
            _, _, n_base = count_base_patches_for_image(t.src_path, gen_cfg)
            eff_slices = min(slices_per_image, max(1, n_base))
            for s_idx in range(eff_slices):
                lo = (n_base * s_idx) // eff_slices
                hi = (n_base * (s_idx + 1)) // eff_slices
                if lo < hi:
                    worker_args.append((t, str(chunk_path), gen_cfg, (lo, hi)))

    max_workers = max(1, min(avail_cpus, len(worker_args)))
    slice_stats: List[Dict[str, object]] = []
    if max_workers == 1:
        for item in worker_args:
            slice_stats.append(generate_patches_for_slice(item))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for stat in pool.map(generate_patches_for_slice, worker_args, chunksize=1):
                slice_stats.append(stat)

    by_key: Dict[str, Dict[str, object]] = defaultdict(
        lambda: {"base_patches": 0, "written_files": 0, "written_bytes": 0}
    )
    for st in slice_stats:
        k = str(st["image_key"])
        entry = by_key[k]
        entry["image_key"] = k
        entry["split"] = st["split"]
        entry["class_name"] = st["class_name"]
        entry["base_patches"] = int(entry["base_patches"]) + int(st["base_patches"])
        entry["written_files"] = int(entry["written_files"]) + int(st["written_files"])
        entry["written_bytes"] = int(entry["written_bytes"]) + int(st["written_bytes"])

    per_image_stats = [by_key[t.image_key] for t in tasks]
    return {
        "num_images": len(per_image_stats),
        "base_patches": sum(int(s["base_patches"]) for s in per_image_stats),
        "written_files": sum(int(s["written_files"]) for s in per_image_stats),
        "written_bytes": sum(int(s["written_bytes"]) for s in per_image_stats),
        "images": per_image_stats,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Локальная генерация фрагментов и каскада аугментаций (без SFTP)."
    )
    parser.add_argument(
        "--config",
        default="configs/patch_dataset_sftp.yaml",
        help="Путь к YAML-конфигурации",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Локальная директория для сохранения сгенерированных фрагментов",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        choices=["train", "val", "test"],
        help="Ограничить список выборок",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Ограничить количество исходных кадров (для быстрой проверки)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Число CPU-процессов",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    gen_cfg = PatchGenConfig.from_dict(cfg)
    splits = args.splits or cfg.get("dataset", {}).get("splits", ["train", "val", "test"])
    tasks = discover_source_images(cfg["dataset"]["source_root"], splits=splits)
    if args.limit_images is not None:
        tasks = tasks[: args.limit_images]

    workers = args.workers or int(cfg.get("chunking", {}).get("cpu_workers", 8))
    summary = generate_chunk(tasks, args.output_dir, gen_cfg, cpu_workers=workers)
    mib = summary["written_bytes"] / (1024 * 1024)
    print(
        f"Готово: кадров={summary['num_images']}, "
        f"базовых фрагментов={summary['base_patches']}, "
        f"итоговых PNG={summary['written_files']}, "
        f"объём={mib:.2f} MiB -> {args.output_dir}"
    )


if __name__ == "__main__":
    _cli()
