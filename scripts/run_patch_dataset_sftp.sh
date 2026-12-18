#!/usr/bin/env bash
# Запуск потоковой генерации датасета фрагментов (64x) и передачи по SFTP.
#
# Использование:
#   1) Заполните секцию sftp в configs/patch_dataset_sftp.yaml
#      ИЛИ задайте переменные окружения перед запуском:
#        export SFTP_HOST="192.168.1.50"
#        export SFTP_PORT="22"
#        export SFTP_USER="ilya"
#        export SFTP_REMOTE_ROOT="/mnt/storage/dataset2_exp_patches_64x"
#        # При входе по ключу:
#        export SFTP_KEY="$HOME/.ssh/id_ed25519"
#        # При входе по паролю (без sshpass):
#        export SFTP_PASSWORD="your_password"
#
#   2) Посмотреть точный план объёма и количества фрагментов:
#        bash scripts/run_patch_dataset_sftp.sh --plan
#
#   3) Проверить доступность SFTP и права записи:
#        bash scripts/run_patch_dataset_sftp.sh --check-sftp
#
#   4) Пробный прогон на 2 изображениях:
#        bash scripts/run_patch_dataset_sftp.sh --limit-images 2
#
#   5) Полный запуск (при обрыве связи повторный запуск продолжит с последнего чекпоинта):
#        bash scripts/run_patch_dataset_sftp.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${CONFIG_PATH:-configs/patch_dataset_sftp.yaml}"

exec python3 scripts/build_and_stream_patches.py --config "${CONFIG_PATH}" "$@"
