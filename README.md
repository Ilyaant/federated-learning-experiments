# Эксперименты по федеративному обучению

Код для федеративного обучения классификатора текстур (FastViT-T8 + Flower FedAvg).

Актуальный прогон: `exp_flatfield_filesplit_3epochs_fraction_0.4`.

## Подготовка данных

Исходные изображения лежат в папках-классах (`clear`, `G`, `GP`, `M`, `T`).
Скрипт переводит их в grayscale, убирает виньетирование микроскопа и делит файлы на train/val/test:

```shell
python -m src.datasets.preprocessing
```

Пути по умолчанию: `data/dataset2_exp` -> `data/dataset2_exp_prepared_flatfield_filesplit`
(совпадает с `dataset.root` в `configs/texture.yaml`).

Препроцессинг:

- flat-field: вычитание низкочастотной подсветки (гауссово размытие, `sigma=64`) и усиление остатка текстуры в 4 раза вокруг средней яркости кадра (`contrast_gain=4`, средняя яркость кадра сохраняется);
- разбиение по файлам (`--group-by none`, 70/15/15, seed 42). Кадры одной съёмки могут попасть в разные сплиты. `--group-by sample` держит кадры одной съёмки вместе **(не используется)**.

## Запуск

### Локальная симуляция (один процесс, Ray)

```shell
python main.py --mode simulation
```

### Распределённый запуск (server + clients)

```shell
# терминал 1
python main.py --mode server

# терминал 2+
python main.py --mode client --client-id 0
python main.py --mode client --client-id 1
```

Конфигурация: `configs/texture.yaml`.

Ключи, от которых зависит качество на патчах:

- `dataset.downscale` — во сколько раз уменьшить изображение перед нарезкой (1 = нативный масштаб).
- `dataset.train_grid_jitter` — случайный сдвиг узлов сетки на train в пределах `[-stride/2, +stride/2]`.
- `train.epoch_fraction` — доля патчей каждого изображения, которую клиент видит за локальную эпоху (`balanced_per_image: true` берёт эту долю с каждого кадра).
- `train.local_epochs` — число локальных эпох за раунд.
- `evaluation.tta` — усреднение предсказаний по 8 симметриям квадрата (flip/rot90) на val/test.
- `evaluation.swa_window` — усреднение весов глобальной модели за последние N раундов. SWA-модель оценивается на полном val/test (`swa_*` в `metrics.csv`, каждые `evaluation.swa_eval_every` раундов) и сохраняется как `model_swa.pt`.

Лучший чекпоинт (`model_best.pt`) выбирается по patch-level macro F1 на val (`val_f1`).

## Эксперимент `exp_flatfield_filesplit_3epochs_fraction_0.4`

Данные: `data/dataset2_exp_prepared_flatfield_filesplit`.
Кадры нарезаются на патчи 224×224 с перекрытием 50% на нативном масштабе (`downscale=1`).
На train сетка патчей слегка сдвигается (`train_grid_jitter`).
За каждую локальную эпоху клиент берёт 40% патчей каждого своего изображения, без возвращения.

Общие параметры прогона:

- FastViT-T8, предобучение `timm/fastvit_t8.apple_in1k`, grayscale-stem, backbone не заморожен (`dropout=0.2`, `drop_path_rate=0.1`)
- FedAvg, 10 клиентов, стратифицированное разбиение, 100 раундов, 3 локальные эпохи
- lr от `1e-4` до `1e-5` по косинусу, `weight_decay=0.05`, `batch_size=32`, label smoothing `0.1`, взвешенный loss (`class_weight_power=0.5`)
- метка изображения — argmax среднего вероятностей патчей
- TTA по 8 симметриям на val/test, SWA по последним 10 раундам

Аугментации на train применяются к патчу случайно, а не как фиксированный набор копий:

- поворот на случайное кратное 90° (`rot90_prob=1`)
- отражения по горизонтали и вертикали с вероятностью 0.5
- контраст вокруг среднего патча, множитель из `[0.9, 1.1]`, вероятность 0.3
- слабый линейный градиент яркости (сила до 0.02), вероятность 0.2
- аддитивный гауссов шум `N(0, 0.01)`, вероятность 0.3

Блюр и поворот на произвольный угол выключены.

Прогон шёл с `train.local_epochs: 3` и `logging.save_dir: logs/exp_flatfield_filesplit_3epochs_fraction_0.4`.
В текущем `configs/texture.yaml` эти два поля стоят на варианте с 1 локальной эпохой.

Лучшая модель — раунд 100, `val_f1=0.6569`. Метрики этого раунда:

| | accuracy | macro F1 |
| --- | ---: | ---: |
| val, патчи | 0.694 | 0.657 |
| val, изображения | 0.698 | 0.653 |
| test, патчи | 0.757 | 0.732 |
| test, изображения | 0.806 | 0.770 |
| SWA test, патчи | 0.757 | 0.733 |
| SWA test, изображения | 0.816 | 0.788 |

Результаты: `logs/exp_flatfield_filesplit_3epochs_fraction_0.4`

Анализ: `notebooks/metrics.ipynb`
