"""Высокопроизводительная пакетная выгрузка директорий с фрагментами по чистому SFTP.

Особенности:
- Работает исключительно по протоколу SFTP (``/usr/bin/sftp -b``), без выполнения
  удалённых SSH-команд (подходит для chroot / ``internal-sftp`` серверов).
- Автоматически создаёт иерархию папок через идемпотентный ``-mkdir`` и проверяет
  доступность целевых директорий командой ``cd``.
- Распараллеливает передачу мелких PNG-файлов между ``workers`` одновременными
  сессиями ``sftp`` с увеличенным буфером (``-B 262144``) и конвейеризацией запросов (``-R 256``).
- Поддерживает аутентификацию по SSH-ключу / ssh-agent, а также по паролю через
  переменную окружения ``SFTP_PASSWORD`` (механизм ``SSH_ASKPASS_REQUIRE=force`` в OpenSSH,
  не требующий установки ``sshpass`` или сторонних Python-библиотек).

Проверка соединения и прав записи на удалённом сервере:
    python scripts/sftp_uploader.py --config configs/patch_dataset_sftp.yaml --check
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

logger = logging.getLogger(__name__)


@dataclass
class SFTPConfig:
    enabled: bool = True
    host: str = ""
    port: int = 22
    user: str = ""
    remote_root: str = "/data/dataset2_exp_patches_64x"
    identity_file: Optional[str] = None
    ssh_config: Optional[str] = None
    strict_host_key_checking: str = "accept-new"
    workers: int = 8
    buffer_size: int = 262144
    num_requests: int = 256
    compression: bool = False
    cipher: Optional[str] = None
    connect_timeout_sec: int = 30
    retries: int = 5
    retry_backoff_sec: float = 5.0
    password_env: str = "SFTP_PASSWORD"
    # Опционально: локальная команда sftp-server для флага ``sftp -D`` (для автономного тестирования)
    sftp_server_command: Optional[str] = None
    _created_dirs_cache: Set[str] = field(default_factory=set, init=False, repr=False)

    @classmethod
    def from_dict(cls, cfg: dict) -> "SFTPConfig":
        s = cfg.get("sftp", {})
        return cls(
            enabled=bool(s.get("enabled", True)),
            host=str(os.environ.get("SFTP_HOST") or s.get("host") or "").strip(),
            port=int(os.environ.get("SFTP_PORT") or s.get("port", 22)),
            user=str(os.environ.get("SFTP_USER") or s.get("user") or "").strip(),
            remote_root=str(
                os.environ.get("SFTP_REMOTE_ROOT") or s.get("remote_root") or "/data/dataset2_exp_patches_64x"
            ).strip(),
            identity_file=os.environ.get("SFTP_KEY") or s.get("identity_file") or None,
            ssh_config=s.get("ssh_config") or None,
            strict_host_key_checking=str(s.get("strict_host_key_checking", "accept-new")),
            workers=max(1, int(os.environ.get("SFTP_WORKERS") or s.get("workers", 8))),
            buffer_size=max(32768, int(s.get("buffer_size", 262144))),
            num_requests=max(16, int(s.get("num_requests", 256))),
            compression=bool(s.get("compression", False)),
            cipher=s.get("cipher") or None,
            connect_timeout_sec=max(5, int(s.get("connect_timeout_sec", 30))),
            retries=max(1, int(s.get("retries", 5))),
            retry_backoff_sec=max(1.0, float(s.get("retry_backoff_sec", 5.0))),
            password_env=str(s.get("password_env", "SFTP_PASSWORD")),
            sftp_server_command=os.environ.get("SFTP_SERVER_CMD") or s.get("sftp_server_command") or None,
        )

    def validate(self) -> None:
        if not self.enabled:
            return
        if not self.sftp_server_command and not self.host:
            raise ValueError(
                "Не задан адрес SFTP-сервера (sftp.host в конфиге или переменная окружения SFTP_HOST)."
            )
        if not self.remote_root:
            raise ValueError("Не задан удалённый путь назначения (sftp.remote_root).")
        if shutil.which("sftp") is None:
            raise RuntimeError("Системная утилита 'sftp' (openssh-client) не найдена в PATH.")

    @property
    def destination(self) -> str:
        if self.sftp_server_command:
            return self.host or "localhost"
        return f"{self.user}@{self.host}" if self.user else self.host


def sftp_quote(path_str: str) -> str:
    """Экранирует путь в двойные кавычки для пакетного парсера OpenSSH ``sftp``."""
    escaped = path_str.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def sftp_quote_glob_literal(path_str: str) -> str:
    """Экранирует спецсимволы POSIX ``glob(3)`` для первого аргумента ``put`` в ``sftp``."""
    out: List[str] = []
    for ch in path_str:
        if ch in ("\\", '"', "*", "?", "[", "]"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _posix_prefixes(remote_path: str) -> List[str]:
    """Возвращает все префиксные директории от верхнего уровня до ``remote_path`` включительно."""
    p = PurePosixPath(remote_path)
    parts = p.parts
    if not parts:
        return []

    prefixes: List[str] = []
    if parts[0] == "/":
        cur = PurePosixPath("/")
        for part in parts[1:]:
            cur = cur / part
            prefixes.append(str(cur))
    else:
        cur = PurePosixPath(parts[0])
        prefixes.append(str(cur))
        for part in parts[1:]:
            cur = cur / part
            prefixes.append(str(cur))
    return prefixes


class SFTPUploader:
    """Пакетный загрузчик директорий и файлов по чистому протоколу SFTP."""

    def __init__(self, cfg: SFTPConfig):
        self.cfg = cfg
        self.cfg.validate()

    def _build_sftp_command(self, batch_file: Path, use_password: bool) -> List[str]:
        cmd: List[str] = [
            "sftp",
            "-B",
            str(self.cfg.buffer_size),
            "-R",
            str(self.cfg.num_requests),
        ]

        if self.cfg.sftp_server_command:
            cmd.extend(["-D", self.cfg.sftp_server_command])
        else:
            cmd.extend(["-P", str(self.cfg.port)])
            if self.cfg.compression:
                cmd.append("-C")
            if self.cfg.cipher:
                cmd.extend(["-c", self.cfg.cipher])
            if self.cfg.ssh_config:
                cmd.extend(["-F", str(self.cfg.ssh_config)])
            if self.cfg.identity_file:
                cmd.extend(["-i", str(self.cfg.identity_file)])

            cmd.extend(
                [
                    "-o",
                    f"ConnectTimeout={self.cfg.connect_timeout_sec}",
                    "-o",
                    f"StrictHostKeyChecking={self.cfg.strict_host_key_checking}",
                    "-o",
                    "ServerAliveInterval=30",
                    "-o",
                    "ServerAliveCountMax=6",
                ]
            )
            # Важно: ``sftp -b`` сам добавляет ``-obatchmode yes`` в конец опций ssh,
            # но в OpenSSH побеждает ПЕРВОЕ вхождение ``-o BatchMode=...``.
            if use_password:
                cmd.extend(
                    [
                        "-o",
                        "BatchMode=no",
                        "-o",
                        "PreferredAuthentications=keyboard-interactive,password,publickey",
                    ]
                )
            else:
                cmd.extend(["-o", "BatchMode=yes"])

        cmd.extend(["-b", str(batch_file), self.cfg.destination])
        return cmd

    def _run_batch(self, lines: Sequence[str], label: str = "sftp") -> None:
        """Выполняет список команд ``sftp`` с повторными попытками при сетевых сбоях."""
        if not lines:
            return

        password = os.environ.get(self.cfg.password_env, "")
        use_password = bool(password) and not self.cfg.sftp_server_command

        with tempfile.TemporaryDirectory(prefix="sftp_batch_") as tmp:
            tmp_path = Path(tmp)
            batch_path = tmp_path / "commands.sftp"
            batch_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            env = os.environ.copy()
            if use_password:
                askpass_script = tmp_path / "askpass.sh"
                askpass_script.write_text(
                    f'#!/bin/sh\nprintf "%s\\n" "${self.cfg.password_env}"\n',
                    encoding="utf-8",
                )
                askpass_script.chmod(0o700)
                env["SSH_ASKPASS"] = str(askpass_script)
                env["SSH_ASKPASS_REQUIRE"] = "force"
                env.setdefault("DISPLAY", "sftp:0")

            cmd = self._build_sftp_command(batch_path, use_password=use_password)
            last_err = ""

            for attempt in range(1, self.cfg.retries + 1):
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                if proc.returncode == 0:
                    return

                last_err = (proc.stderr or proc.stdout or "").strip()
                if attempt < self.cfg.retries:
                    delay = self.cfg.retry_backoff_sec * (2 ** (attempt - 1))
                    logger.warning(
                        "[%s] SFTP попытка %d/%d завершилась с кодом %d (%s). Повтор через %.1f с...",
                        label,
                        attempt,
                        self.cfg.retries,
                        proc.returncode,
                        last_err.splitlines()[-1] if last_err else "no stderr",
                        delay,
                    )
                    time.sleep(delay)

            raise RuntimeError(
                f"Ошибка SFTP [{label}] после {self.cfg.retries} попыток:\n{last_err}"
            )

    def ensure_remote_dirs(self, remote_dirs: Iterable[str]) -> None:
        """Идемпотентно создаёт удалённые директории через ``-mkdir`` и проверяет их через ``cd``."""
        all_prefixes: List[str] = []
        seen: Set[str] = set()
        leaf_dirs: List[str] = []

        for d in sorted(set(remote_dirs)):
            if d not in self.cfg._created_dirs_cache:
                leaf_dirs.append(d)
            for pfx in _posix_prefixes(d):
                if pfx not in seen and pfx not in self.cfg._created_dirs_cache:
                    seen.add(pfx)
                    all_prefixes.append(pfx)

        if not all_prefixes and not leaf_dirs:
            return

        # Если remote_root относительный, запоминаем стартовую рабочую директорию SFTP,
        # но проще использовать абсолютный remote_root или проверять относительно корня сессии.
        is_abs = self.cfg.remote_root.startswith("/")
        lines: List[str] = []
        for pfx in all_prefixes:
            lines.append(f"-mkdir {sftp_quote(pfx)}")

        # Проверяем, что конечные папки действительно существуют и доступны
        if is_abs:
            for leaf in leaf_dirs:
                lines.append(f"cd {sftp_quote(leaf)}")

        self._run_batch(lines, label="mkdir")
        self.cfg._created_dirs_cache.update(all_prefixes)
        self.cfg._created_dirs_cache.update(leaf_dirs)

    def check_connection(self) -> Dict[str, object]:
        """Проверяет подключение по SFTP, создание ``remote_root``, запись и удаление пробного файла."""
        t0 = time.perf_counter()
        remote_root = self.cfg.remote_root.rstrip("/") or "/"
        self.ensure_remote_dirs([remote_root])

        with tempfile.TemporaryDirectory(prefix="sftp_probe_") as tmp:
            probe_local = Path(tmp) / ".sftp_write_probe.tmp"
            probe_local.write_text("ok\n", encoding="utf-8")
            probe_remote = f"{remote_root}/.sftp_write_probe_{os.getpid()}.tmp"

            lines = [
                f"put {sftp_quote_glob_literal(str(probe_local))} {sftp_quote(probe_remote)}",
                f"ls -l {sftp_quote(probe_remote)}",
                f"rm {sftp_quote(probe_remote)}",
            ]
            self._run_batch(lines, label="probe")

        elapsed = time.perf_counter() - t0
        return {
            "destination": self.cfg.destination,
            "port": self.cfg.port,
            "remote_root": remote_root,
            "elapsed_sec": round(elapsed, 3),
        }

    def upload_single_file(self, local_file: str | Path, remote_rel_path: str) -> None:
        """Загружает одиночный файл (например, манифест датасета) в ``{remote_root}/{remote_rel_path}``."""
        local_path = Path(local_file).resolve()
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")

        remote_root = PurePosixPath(self.cfg.remote_root)
        remote_target = remote_root / PurePosixPath(remote_rel_path)
        self.ensure_remote_dirs([str(remote_target.parent)])

        lines = [
            f"put {sftp_quote_glob_literal(str(local_path))} {sftp_quote(str(remote_target))}"
        ]
        self._run_batch(lines, label=f"file:{remote_rel_path}")

    def upload_staging_directory(self, staging_dir: str | Path) -> Dict[str, int]:
        """Параллельно выгружает все файлы из ``staging_dir`` в ``remote_root`` по SFTP.

        Возвращает ``{'uploaded_files': N, 'uploaded_bytes': B, 'workers_used': W}``.
        """
        root_local = Path(staging_dir).resolve()
        if not root_local.is_dir():
            raise FileNotFoundError(f"Staging directory not found: {root_local}")

        remote_root = PurePosixPath(self.cfg.remote_root)
        is_abs_remote = self.cfg.remote_root.startswith("/")

        # Собираем все файлы, сгруппированные по относительной директории
        grouped_files: List[Tuple[Path, str, str, int]] = []
        remote_dirs_needed: Set[str] = {str(remote_root)}

        for dirpath, dirnames, filenames in os.walk(root_local):
            dirnames.sort()
            filenames.sort()
            if not filenames:
                continue
            local_dir = Path(dirpath)
            rel_posix = local_dir.relative_to(root_local).as_posix()
            remote_dir = str(remote_root if rel_posix == "." else remote_root / rel_posix)
            remote_dirs_needed.add(remote_dir)

            for fname in filenames:
                fpath = local_dir / fname
                fsize = fpath.stat().st_size
                grouped_files.append((local_dir, remote_dir, fname, fsize))

        if not grouped_files:
            return {"uploaded_files": 0, "uploaded_bytes": 0, "workers_used": 0}

        # 1. Создаём все необходимые директории до старта параллельных воркеров
        self.ensure_remote_dirs(remote_dirs_needed)

        # 2. Делим список файлов на непрерывные блоки (сохраняя группировку по папкам,
        #    чтобы каждый воркер делал минимум команд lcd/cd)
        num_workers = min(self.cfg.workers, len(grouped_files))
        total_files = len(grouped_files)
        worker_batches: List[List[str]] = []

        for w_idx in range(num_workers):
            start = (total_files * w_idx) // num_workers
            end = (total_files * (w_idx + 1)) // num_workers
            slice_items = grouped_files[start:end]
            if not slice_items:
                continue

            lines: List[str] = []
            cur_local_dir: Optional[Path] = None
            cur_remote_dir: Optional[str] = None

            for local_dir, remote_dir, fname, _ in slice_items:
                if is_abs_remote:
                    if local_dir != cur_local_dir:
                        lines.append(f"lcd {sftp_quote(str(local_dir))}")
                        cur_local_dir = local_dir
                    if remote_dir != cur_remote_dir:
                        lines.append(f"cd {sftp_quote(remote_dir)}")
                        cur_remote_dir = remote_dir
                    lines.append(
                        f"put {sftp_quote_glob_literal(fname)} {sftp_quote(fname)}"
                    )
                else:
                    # Для относительного remote_root передаём полные пути относительно старта сессии
                    full_local = str(local_dir / fname)
                    full_remote = f"{remote_dir}/{fname}"
                    lines.append(
                        f"put {sftp_quote_glob_literal(full_local)} {sftp_quote(full_remote)}"
                    )

            worker_batches.append(lines)

        # 3. Запускаем параллельные SFTP-сессии; ошибка любого воркера прерывает выгрузку чанка
        if len(worker_batches) == 1:
            self._run_batch(worker_batches[0], label="chunk-w0")
        else:
            with ThreadPoolExecutor(max_workers=len(worker_batches)) as pool:
                futures = {
                    pool.submit(self._run_batch, batch, f"chunk-w{idx}"): idx
                    for idx, batch in enumerate(worker_batches)
                }
                for fut in as_completed(futures):
                    fut.result()

        total_bytes = sum(item[3] for item in grouped_files)
        return {
            "uploaded_files": total_files,
            "uploaded_bytes": total_bytes,
            "workers_used": len(worker_batches),
        }


def _cli() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Утилита проверки и пакетной выгрузки папки на сервер по чистому SFTP."
    )
    parser.add_argument(
        "--config",
        default="configs/patch_dataset_sftp.yaml",
        help="Путь к YAML-конфигурации",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Проверить подключение по SFTP и права на запись в remote_root",
    )
    parser.add_argument(
        "--upload-dir",
        default=None,
        help="Локальная папка для тестовой выгрузки содержимого в remote_root",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sftp_cfg = SFTPConfig.from_dict(cfg)
    uploader = SFTPUploader(sftp_cfg)

    if args.check:
        info = uploader.check_connection()
        logger.info("Проверка SFTP успешна: %s", info)
    if args.upload_dir:
        stats = uploader.upload_staging_directory(args.upload_dir)
        logger.info("Выгрузка завершена: %s", stats)
    if not args.check and not args.upload_dir:
        parser.print_help()


if __name__ == "__main__":
    _cli()
