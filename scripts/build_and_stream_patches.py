"""Потоковая сборка датасета фрагментов (64x) чанками с отправкой по SFTP и очисткой диска.

Пайплайн:
1. Индексирует все изображения из ``data/dataset2_exp_prepared_flatfield_filesplit``
   (train, val, test) и сверяется с файлом чекпоинта ``state_file`` (безопасное
   возобновление с места остановки после сбоя сети или Ctrl+C).
2. Разбивает очередь кадров на небольшие чанки по ``images_per_chunk`` изображений
   (например, 4 кадра = 76 800 PNG ≈ 2.4 GiB на локальном диске).
3. Перед каждым чанком проверяет свободное место на локальном диске.
4. Генерирует фрагменты и каскад из 5 кратных аугментаций на CPU-пуле.
   При ``prefetch_chunks: 1`` подготовка следующего чанка выполняется параллельно
   с отправкой текущего чанка по SFTP (не более 2 чанков одновременно на диске).
5. Передаёт распакованные PNG-файлы напрямую в ``{remote_root}/{split}/{class}/...``
   по чистому SFTP в несколько параллельных потоков.
6. Только после подтверждённого завершения SFTP (код возврата 0 всех воркеров)
   атомарно обновляет ``state_file`` и полностью удаляет локальную папку чанка.
7. В начале и в конце работы выгружает на сервер ``split_manifest.json`` и итоговый
   манифест ``patch_dataset_manifest.json``.

Примеры запуска:
    # Расчёт точного плана (количество фрагментов по этапам и выборкам, оценка объёма) без генерации:
    python scripts/build_and_stream_patches.py --config configs/patch_dataset_sftp.yaml --plan

    # Проверка SFTP-подключения перед стартом:
    python scripts/build_and_stream_patches.py --config configs/patch_dataset_sftp.yaml --check-sftp

    # Запуск полного конвейера:
    python scripts/build_and_stream_patches.py --config configs/patch_dataset_sftp.yaml
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from patch_generator import (  # noqa: E402
    PatchGenConfig,
    SourceImageTask,
    count_base_patches_for_image,
    discover_source_images,
    generate_chunk,
)
from sftp_uploader import SFTPConfig, SFTPUploader  # noqa: E402

logger = logging.getLogger("patch_stream")


def _gib(num_bytes: float) -> float:
    return num_bytes / (1024**3)


def _mib(num_bytes: float) -> float:
    return num_bytes / (1024**2)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}ч {m:02d}м {s:02d}с"
    if m > 0:
        return f"{m}м {s:02d}с"
    return f"{s}с"


def load_state(state_path: Path) -> Dict[str, object]:
    if not state_path.is_file():
        return {
            "completed_images": [],
            "uploaded_files": 0,
            "uploaded_bytes": 0,
            "chunks_completed": 0,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": None,
        }
    with open(state_path, encoding="utf-8") as f:
        return json.load(f)


def save_state_atomic(state_path: Path, state: Dict[str, object]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{state_path.name}.",
        suffix=".tmp",
        dir=str(state_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, state_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def ensure_free_space(staging_dir: Path, min_free_gib: float) -> float:
    staging_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(staging_dir)
    free_gib = _gib(usage.free)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Недостаточно свободного места в {staging_dir}: доступно {free_gib:.2f} GiB, "
            f"требуемый минимум {min_free_gib:.2f} GiB."
        )
    return free_gib


def cleanup_stale_chunks(staging_dir: Path) -> int:
    """Удаляет незавершённые папки ``chunk_*`` от прерванных предыдущих запусков."""
    if not staging_dir.is_dir():
        return 0
    removed = 0
    for child in staging_dir.iterdir():
        if child.is_dir() and child.name.startswith("chunk_"):
            shutil.rmtree(child)
            removed += 1
    return removed


def compute_dataset_plan(
    tasks: Sequence[SourceImageTask],
    gen_cfg: PatchGenConfig,
    images_per_chunk: int,
    est_bytes_per_png: int = 32_650,
) -> Dict[str, object]:
    split_images: Counter = Counter()
    split_base_patches: Counter = Counter()
    class_images: Dict[str, Counter] = defaultdict(Counter)

    for t in tasks:
        _, _, n_base = count_base_patches_for_image(t.src_path, gen_cfg)
        split_images[t.split] += 1
        split_base_patches[t.split] += n_base
        class_images[t.split][t.class_name] += 1

    total_base = sum(split_base_patches.values())
    mult = gen_cfg.total_multiplier
    total_final = total_base * mult
    num_chunks = (len(tasks) + images_per_chunk - 1) // images_per_chunk if tasks else 0

    stage_rows = []
    for name, step_m, cum_m in gen_cfg.stage_multipliers():
        stage_patches = total_base * cum_m
        stage_rows.append(
            {
                "stage": name,
                "step_multiplier": step_m,
                "cumulative_multiplier": cum_m,
                "patches_total": stage_patches,
                "patches_by_split": {s: split_base_patches[s] * cum_m for s in split_base_patches},
                "est_gib_png": round(_gib(stage_patches * est_bytes_per_png), 2),
            }
        )

    return {
        "total_source_images": len(tasks),
        "total_base_patches": total_base,
        "total_multiplier": mult,
        "total_output_patches": total_final,
        "images_per_chunk": images_per_chunk,
        "total_chunks": num_chunks,
        "est_chunk_gib_png": round(
            _gib((total_final / max(1, len(tasks))) * images_per_chunk * est_bytes_per_png),
            2,
        ),
        "est_total_gib_png": round(_gib(total_final * est_bytes_per_png), 2),
        "splits": {
            s: {
                "images": split_images[s],
                "classes": dict(sorted(class_images[s].items())),
                "base_patches": split_base_patches[s],
                "augmented_patches": split_base_patches[s] * mult,
                "grid_jitter": bool(s == "train" and gen_cfg.train_grid_jitter),
                "overlap": gen_cfg.overlap,
            }
            for s in split_images
        },
        "augmentation_stages": stage_rows,
    }


def _fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def print_plan(plan: Dict[str, object], sftp_cfg: SFTPConfig, staging_dir: Path) -> None:
    print("=" * 88, flush=True)
    print("ПЛАН ГЕНЕРАЦИИ И SFTP-ПЕРЕДАЧИ ДАТАСЕТА ФРАГМЕНТОВ")
    print("=" * 88, flush=True)
    print(f"Всего исходных изображений : {plan['total_source_images']}")
    print(f"Базовых фрагментов (1x)    : {_fmt_int(plan['total_base_patches'])}")
    print(f"Итоговый множитель каскада : {plan['total_multiplier']}x")
    print(f"Итоговых PNG-фрагментов    : {_fmt_int(plan['total_output_patches'])}")
    print(f"Оценка общего объёма PNG   : ~{plan['est_total_gib_png']:.1f} GiB")
    print(
        f"Размер одного чанка        : {plan['images_per_chunk']} кадра(ов) "
        f"(всего {plan['total_chunks']} чанков, ~{plan['est_chunk_gib_png']:.2f} GiB/чанк)"
    )
    print(f"Локальный буфер (staging)  : {staging_dir}")
    if sftp_cfg.enabled:
        dest = sftp_cfg.destination or "<не задан host>"
        print(
            f"Назначение SFTP            : {dest}:{sftp_cfg.remote_root} "
            f"(port {sftp_cfg.port}, workers={sftp_cfg.workers})"
        )
    else:
        print("Назначение SFTP            : ВЫКЛЮЧЕНО (sftp.enabled=false)")
    print("-" * 88)
    print("Разбивка по выборкам:")
    for split, info in plan["splits"].items():
        jitter_str = "да [-stride//2, +stride//2]" if info["grid_jitter"] else "нет (точная сетка)"
        print(
            f"  {split:5s}: {info['images']:3d} кадров | "
            f"overlap={info['overlap']:.2f} | сдвиг={jitter_str} | "
            f"{_fmt_int(info['base_patches']):>7s} баз. -> {_fmt_int(info['augmented_patches']):>9s} итог. фрагментов"
        )
    print("-" * 88)
    print("Каскад кратного увеличения количества фрагментов:")
    for row in plan["augmentation_stages"]:
        print(
            f"  {row['stage']:<62s} | x{row['step_multiplier']} -> {row['cumulative_multiplier']:2d}x | "
            f"{_fmt_int(row['patches_total']):>10s} шт. (~{row['est_gib_png']:6.1f} GiB)"
        )
    print("=" * 88, flush=True)


def _upload_manifests(
    uploader: SFTPUploader,
    source_root: Path,
    manifest_payload: Dict[str, object],
) -> None:
    src_manifest = source_root / "split_manifest.json"
    if src_manifest.is_file():
        uploader.upload_single_file(src_manifest, "split_manifest.json")

    with tempfile.TemporaryDirectory(prefix="patch_manifest_") as tmp:
        out_manifest = Path(tmp) / "patch_dataset_manifest.json"
        out_manifest.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        uploader.upload_single_file(out_manifest, "patch_dataset_manifest.json")


def run_pipeline(
    cfg: dict,
    limit_images: Optional[int] = None,
    splits_override: Optional[Sequence[str]] = None,
    reset_state: bool = False,
    keep_local_on_disable_sftp: bool = False,
) -> None:
    gen_cfg = PatchGenConfig.from_dict(cfg)
    sftp_cfg = SFTPConfig.from_dict(cfg)

    source_root = Path(cfg["dataset"]["source_root"])
    splits = list(splits_override or cfg.get("dataset", {}).get("splits", ["train", "val", "test"]))

    chunk_cfg = cfg.get("chunking", {})
    staging_dir = Path(os.environ.get("PATCH_STAGING_DIR") or chunk_cfg.get("staging_dir", "/tmp/patch_dataset_staging"))
    images_per_chunk = max(1, int(chunk_cfg.get("images_per_chunk", 4)))
    min_free_gib = float(chunk_cfg.get("min_free_gib", 8.0))
    cpu_workers = max(1, int(chunk_cfg.get("cpu_workers", 8)))
    prefetch_chunks = max(0, min(1, int(chunk_cfg.get("prefetch_chunks", 1))))
    state_path = Path(chunk_cfg.get("state_file", "logs/patch_dataset_sftp_state.json"))

    all_tasks = discover_source_images(source_root, splits=splits)
    if limit_images is not None:
        all_tasks = all_tasks[:limit_images]

    plan = compute_dataset_plan(all_tasks, gen_cfg, images_per_chunk)
    print_plan(plan, sftp_cfg, staging_dir)

    if reset_state and state_path.exists():
        state_path.unlink()
        logger.info("Сброшен предыдущий чекпоинт: %s", state_path)

    stale = cleanup_stale_chunks(staging_dir)
    if stale:
        logger.info("Очищено незавершённых временных папок чанков: %d", stale)

    state = load_state(state_path)
    done_set = set(state.get("completed_images", []))
    pending_tasks = [t for t in all_tasks if t.image_key not in done_set]

    if done_set:
        logger.info(
            "Возобновление по чекпоинту %s: уже готово %d/%d кадров, осталось %d кадров.",
            state_path,
            len(all_tasks) - len(pending_tasks),
            len(all_tasks),
            len(pending_tasks),
        )

    uploader: Optional[SFTPUploader] = None
    if sftp_cfg.enabled:
        uploader = SFTPUploader(sftp_cfg)
        probe_info = uploader.check_connection()
        logger.info("SFTP-сервер проверен и готов к приёму: %s", probe_info)

    if not pending_tasks:
        logger.info("Все кадры (%d) уже обработаны и выгружены!", len(all_tasks))
        return

    chunks: List[List[SourceImageTask]] = [
        pending_tasks[i : i + images_per_chunk]
        for i in range(0, len(pending_tasks), images_per_chunk)
    ]

    if uploader is not None:
        _upload_manifests(
            uploader,
            source_root,
            {
                "status": "in_progress",
                "config": cfg,
                "plan": plan,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    pipeline_t0 = time.perf_counter()
    session_images_done = 0

    def _prepare_chunk(chunk_idx: int, chunk_tasks: Sequence[SourceImageTask]) -> tuple[Path, Dict[str, object], float]:
        free_gib = ensure_free_space(staging_dir, min_free_gib)
        chunk_dir = staging_dir / f"chunk_{chunk_idx:04d}"
        if chunk_dir.exists():
            shutil.rmtree(chunk_dir)
        t0 = time.perf_counter()
        logger.info(
            "[Чанк %d/%d] Генерация %d кадров (свободно %.1f GiB): %s ...",
            chunk_idx + 1,
            len(chunks),
            len(chunk_tasks),
            free_gib,
            [t.image_key for t in chunk_tasks],
        )
        gen_stats = generate_chunk(chunk_tasks, chunk_dir, gen_cfg, cpu_workers=cpu_workers)
        gen_sec = time.perf_counter() - t0
        return chunk_dir, gen_stats, gen_sec

    with ThreadPoolExecutor(max_workers=1) as prefetch_executor:
        next_future: Optional[Future] = None
        if prefetch_chunks >= 1 and len(chunks) > 0:
            next_future = prefetch_executor.submit(_prepare_chunk, 0, chunks[0])

        for idx, chunk_tasks in enumerate(chunks):
            if next_future is not None:
                chunk_dir, gen_stats, gen_sec = next_future.result()
                next_future = None
            else:
                chunk_dir, gen_stats, gen_sec = _prepare_chunk(idx, chunk_tasks)

            # Запускаем генерацию следующего чанка параллельно с SFTP-отправкой текущего
            if prefetch_chunks >= 1 and (idx + 1) < len(chunks):
                next_future = prefetch_executor.submit(_prepare_chunk, idx + 1, chunks[idx + 1])

            up_t0 = time.perf_counter()
            if uploader is not None:
                up_stats = uploader.upload_staging_directory(chunk_dir)
                up_sec = time.perf_counter() - up_t0
                if up_stats["uploaded_files"] != gen_stats["written_files"]:
                    raise RuntimeError(
                        f"Несовпадение числа файлов в чанке {idx + 1}: "
                        f"сгенерировано {gen_stats['written_files']}, отправлено {up_stats['uploaded_files']}"
                    )
            else:
                up_stats = {
                    "uploaded_files": int(gen_stats["written_files"]),
                    "uploaded_bytes": int(gen_stats["written_bytes"]),
                    "workers_used": 0,
                }
                up_sec = 0.0

            # Атомарно фиксируем прогресс до удаления локального чанка
            completed_list: List[str] = list(state.get("completed_images", []))
            for t in chunk_tasks:
                completed_list.append(t.image_key)
            state["completed_images"] = completed_list
            state["uploaded_files"] = int(state.get("uploaded_files", 0)) + int(up_stats["uploaded_files"])
            state["uploaded_bytes"] = int(state.get("uploaded_bytes", 0)) + int(up_stats["uploaded_bytes"])
            state["chunks_completed"] = int(state.get("chunks_completed", 0)) + 1
            save_state_atomic(state_path, state)

            # Удаляем локальные файлы чанка
            if uploader is not None or not keep_local_on_disable_sftp:
                shutil.rmtree(chunk_dir)

            session_images_done += len(chunk_tasks)
            elapsed_total = time.perf_counter() - pipeline_t0
            avg_per_img = elapsed_total / max(1, session_images_done)
            rem_images = len(pending_tasks) - session_images_done
            eta_str = _format_duration(avg_per_img * rem_images)
            chunk_mib = _mib(int(gen_stats["written_bytes"]))
            speed_mib_s = chunk_mib / up_sec if up_sec > 0 else 0.0

            logger.info(
                "[Чанк %d/%d ГОТОВ] %d PNG (%.1f MiB) | ген: %.1fс | SFTP: %.1fс (%.1f MiB/s) | "
                "локальный чанк удалён | всего кадров: %d/%d | ETA: %s",
                idx + 1,
                len(chunks),
                gen_stats["written_files"],
                chunk_mib,
                gen_sec,
                up_sec,
                speed_mib_s,
                len(state["completed_images"]),
                len(all_tasks),
                eta_str,
            )

    if uploader is not None:
        _upload_manifests(
            uploader,
            source_root,
            {
                "status": "completed",
                "config": cfg,
                "plan": plan,
                "total_uploaded_files": state["uploaded_files"],
                "total_uploaded_bytes": state["uploaded_bytes"],
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    if staging_dir.is_dir() and not any(staging_dir.iterdir()):
        staging_dir.rmdir()

    total_sec = time.perf_counter() - pipeline_t0
    logger.info(
        "Сборка и передача датасета полностью завершена за %s! Всего файлов: %d (%.2f GiB).",
        _format_duration(total_sec),
        int(state["uploaded_files"]),
        _gib(int(state["uploaded_bytes"])),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Потоковая генерация датасета фрагментов (64x) чанками с выгрузкой по SFTP и удалением."
    )
    parser.add_argument(
        "--config",
        default="configs/patch_dataset_sftp.yaml",
        help="Путь к YAML-конфигурации",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Только рассчитать и вывести точный план (количество фрагментов и объём) без генерации",
    )
    parser.add_argument(
        "--check-sftp",
        action="store_true",
        help="Проверить подключение и права записи по SFTP и завершиться",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        choices=["train", "val", "test"],
        help="Ограничить обработку выбранными сплитами",
    )
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Ограничить число исходных кадров (для пробного прогона)",
    )
    parser.add_argument(
        "--images-per-chunk",
        type=int,
        default=None,
        help="Переопределить число исходных кадров в одном чанке",
    )
    parser.add_argument(
        "--staging-dir",
        default=None,
        help="Переопределить путь к временной локальной директории чанков",
    )
    parser.add_argument(
        "--sftp-host",
        default=None,
        help="Переопределить sftp.host",
    )
    parser.add_argument(
        "--sftp-port",
        type=int,
        default=None,
        help="Переопределить sftp.port",
    )
    parser.add_argument(
        "--sftp-user",
        default=None,
        help="Переопределить sftp.user",
    )
    parser.add_argument(
        "--remote-root",
        default=None,
        help="Переопределить sftp.remote_root на целевом сервере",
    )
    parser.add_argument(
        "--identity-file",
        default=None,
        help="Путь к приватному SSH-ключу для SFTP",
    )
    parser.add_argument(
        "--disable-sftp",
        action="store_true",
        help="Отключить отправку по SFTP (для локального теста цикла чанков)",
    )
    parser.add_argument(
        "--keep-local",
        action="store_true",
        help="Не удалять чанки локально при --disable-sftp",
    )
    parser.add_argument(
        "--reset-state",
        action="store_true",
        help="Игнорировать предыдущий файл чекпоинта и начать с нуля",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.images_per_chunk is not None:
        cfg.setdefault("chunking", {})["images_per_chunk"] = args.images_per_chunk
    if args.staging_dir is not None:
        cfg.setdefault("chunking", {})["staging_dir"] = args.staging_dir
    if args.sftp_host is not None:
        cfg.setdefault("sftp", {})["host"] = args.sftp_host
    if args.sftp_port is not None:
        cfg.setdefault("sftp", {})["port"] = args.sftp_port
    if args.sftp_user is not None:
        cfg.setdefault("sftp", {})["user"] = args.sftp_user
    if args.remote_root is not None:
        cfg.setdefault("sftp", {})["remote_root"] = args.remote_root
    if args.identity_file is not None:
        cfg.setdefault("sftp", {})["identity_file"] = args.identity_file
    if args.disable_sftp:
        cfg.setdefault("sftp", {})["enabled"] = False

    if args.plan:
        gen_cfg = PatchGenConfig.from_dict(cfg)
        sftp_cfg = SFTPConfig.from_dict(cfg)
        splits = args.splits or cfg.get("dataset", {}).get("splits", ["train", "val", "test"])
        tasks = discover_source_images(cfg["dataset"]["source_root"], splits=splits)
        if args.limit_images is not None:
            tasks = tasks[: args.limit_images]
        images_per_chunk = max(1, int(cfg.get("chunking", {}).get("images_per_chunk", 4)))
        staging_dir = Path(cfg.get("chunking", {}).get("staging_dir", "/tmp/patch_dataset_staging"))
        plan = compute_dataset_plan(tasks, gen_cfg, images_per_chunk)
        print_plan(plan, sftp_cfg, staging_dir)
        return

    if args.check_sftp:
        sftp_cfg = SFTPConfig.from_dict(cfg)
        uploader = SFTPUploader(sftp_cfg)
        info = uploader.check_connection()
        logger.info("Проверка SFTP успешна: %s", info)
        return

    run_pipeline(
        cfg,
        limit_images=args.limit_images,
        splits_override=args.splits,
        reset_state=args.reset_state,
        keep_local_on_disable_sftp=args.keep_local,
    )


if __name__ == "__main__":
    main()
