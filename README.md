# Централизованная классификация текстур

Код для централизованного обучения классификатора текстур на патчах (FastViT-T8).

Актуальный прогон: `fastvit_t8_centralized_flatfield_filesplit_pretrained_20261029_190114`.

## Подготовка данных

Исходные изображения лежат в папках-классах (`clear`, `G`, `GP`, `M`, `T`).
Скрипт переводит их в grayscale, убирает виньетирование микроскопа и делит файлы на train/val/test:

```shell
python -m src.preprocessing \
  --output-root data/dataset2_exp_prepared_flatfield_filesplit \
  --group-by none
```

Путь к сырым кадрам по умолчанию — `data/dataset2_exp`. Полученный каталог совпадает с `dataset.root` в `configs/texture.yaml`.

Препроцессинг:

- flat-field: вычитание низкочастотной подсветки (гауссово размытие, `sigma=64`) и усиление остатка текстуры в 4 раза вокруг средней яркости кадра (`contrast_gain=4`, средняя яркость кадра сохраняется);
- разбиение по файлам (`--group-by none`, 70/15/15, seed 42). Кадры одной съёмки могут попасть в разные сплиты. `--group-by sample` держит кадры одной съёмки вместе **(не используется)**.

В обучении `dataset.regroup: false`: берутся папки `train` / `val` / `test` как они лежат на диске.

| split | G | GP | M | T | clear | всего |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 103 | 106 | 88 | 99 | 59 | 455 |
| val | 22 | 22 | 19 | 21 | 12 | 96 |
| test | 23 | 24 | 20 | 22 | 14 | 103 |

## Запуск

```shell
pip install -r requirements.txt
python main.py --config configs/texture.yaml
```

Конфиг — `configs/texture.yaml`. Отдельные поля можно переопределить, не правя файл:

```shell
python main.py --run-name smoke --epochs 1 \
  --override dataset.max_images_per_class=2 --dry-run
python main.py --override train.lr=3e-5 --override patches.train_overlap=0.5
```

`--dry-run` собирает датасеты и модель и останавливается до обучения.

Имя модели задаётся в `model.name`: `fastvit_t8` и другие имена timm, `texture_cnn`, `twistnet18`, `hipervit`, `vortex`. Для FastViT `model.pretrained: true` берёт веса ImageNet; `model.weights` подставляет локальный state dict (например `models/brodatz_fastvit_t8.pth`) вместо чекпоинта timm. Голова с другим числом классов создаётся заново, RGB-stem для grayscale суммируется по каналам.

Лучший чекпоинт (`model_best.pt`) выбирается по patch-level macro F1 на val (`val_patch_f1`). Ранняя остановка — `evaluation.early_stopping_patience` эпох без улучшения. Test считается один раз в конце на лучшем чекпоинте.

Каталог запуска: `logs/<run_name>_<timestamp>/`.

- `config.yaml` — конфиг прогона
- `experiment.log` — лог
- `metrics.csv` / `history.json` — метрики по эпохам (train, train в eval-режиме, val; патчи и изображения)
- `final_metrics.csv` / `summary.json` — метрики лучшего чекпоинта на train/val/test
- `split_manifest.json` — состав сплитов
- `model_best.pt` / `model_last.pt` — лучшие и последние веса

## Эксперимент `fastvit_t8_centralized_flatfield_filesplit_pretrained_20261029_190114`

Данные: `data/dataset2_exp_prepared_flatfield_filesplit`.
Кадры нарезаются на патчи 224×224 с перекрытием 50% (шаг 112) и на train, и на val/test.
Крайние патчи сдвигаются к границе кадра, чтобы покрыть изображение целиком.
На train сетка дополнительно сдвигается в пределах `[-stride/2, +stride/2]` (`train_grid_jitter`).
За эпоху берутся все патчи сетки.

Общие параметры прогона:

- FastViT-T8, предобучение ImageNet через timm, grayscale-stem, backbone не заморожен (`dropout=0.2`, `drop_path_rate=0.1`)
- 40 эпох, ранняя остановка с терпением 10; выбран чекпоинт эпохи 10
- lr `1e-4`, линейный разогрев 2 эпохи, затем косинус до `1e-6`; `weight_decay=0.05`, `batch_size=32`, label smoothing `0.1`, градиенты обрезаются по норме 1.0, AMP на CUDA
- нормализация патча фиксированная: `(x - 0.5) / 0.5`
- метка изображения — argmax среднего вероятностей патчей
- классы в loss не взвешиваются

Аугментации на train применяются к патчу случайно:

- поворот на случайное кратное 90° (`rot90`, вероятность 1)
- отражения по горизонтали и вертикали с вероятностью 0.5
- контраст вокруг среднего патча, множитель из `[0.9, 1.1]`, вероятность 0.3
- слабый линейный градиент яркости (сила до 0.02), вероятность 0.2
- аддитивный гауссов шум `N(0, 0.01)`, вероятность 0.3

Блюр и поворот на произвольный угол выключены.

Лучшая модель — эпоха 10, `val_patch_f1=0.7450`. Метрики этого чекпоинта:

| | accuracy | macro F1 |
| --- | ---: | ---: |
| val, патчи | 0.768 | 0.745 |
| val, изображения | 0.854 | 0.834 |
| test, патчи | 0.782 | 0.761 |
| test, изображения | 0.883 | 0.865 |

Train в `summary.json` посчитан без аугментаций и только по 16 фиксированным патчам на изображение (`evaluation.train_eval_patches_per_image`): patch accuracy 0.956, macro F1 0.955; image accuracy 0.998, macro F1 0.997. Val и test используют всю сетку.

Результаты: `logs/fastvit_t8_centralized_flatfield_filesplit_pretrained_20261029_190114`

Анализ: `notebooks/metrics_lookup.ipynb`
