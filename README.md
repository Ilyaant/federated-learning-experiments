# Эксперименты по федеративному обучению

В этом репозитории содержатся эксперименты с датасетом CIFAR-100 и федеративным обучением (Flower, стратегия FedAvg, локальная симуляция через Ray).

Один запуск `__main__.py` последовательно прогоняет четыре стратегии разбиения данных:

- `dirichlet` — label distribution skew (`alpha=0.1`)
- `pathological` — клиенты получают непересекающиеся классы
- `quantity_skew` — клиенты получают разный объём данных
- `iid` — равномерное разбиение

Параметр `shared_ratio` задаёт долю общей выборки (data sharing), которая добавляется каждому клиенту.

## Установка зависимостей

### Напрямую

**Требуется Python 3.12.10**

Для скачивания репозитория выполнить:

```shell
git clone https://github.com/Ilyaant/federated-learning-experiments.git
cd federated-learning-experiments
```

Для установки зависимостей выполнить:

```shell
pip install -r requirements.txt
```

CIFAR-100 скачивается автоматически при первом запуске эксперимента.

### С использованием Docker

Выполнить сборку образа:

```shell
docker build -t fl-experiments-image .
```

Запустить контейнер:

```shell
docker run -itd --name fl-experiments --ipc=host --gpus all fl-experiments-image /bin/bash
```

Внутрь контейнера клонировать репозиторий и выполнить установку зависимостей (см. предыдущий пункт).

## Запуск экспериментов

Запускать из корня репозитория: `__main__.py` импортирует `src.run_experiment`.

Для запуска эксперимента **с подходом data sharing** выполнить:

```shell
python __main__.py --shared_ratio=0.1
```

или через готовый конфиг:

```shell
python __main__.py --config_path=configs/config_data_sharing.yaml
```

Для запуска эксперимента **без использования data sharing** выполнить:

```shell
python __main__.py --shared_ratio=0.0
```

или:

```shell
python __main__.py --config_path=configs/config_0.yaml
```

Для короткой проверки пайплайна:

```shell
python __main__.py --config_path=configs/config_check_small.yaml
```

Для запуска эксперимента со своими параметрами создать соответствующий конфиг в папке `configs` и выполнить:

```shell
python __main__.py --config_path=configs/<кастомный конфиг>.yaml
```

Параметры можно задавать и через CLI, например:

```shell
python __main__.py --shared_ratio=0.1 --num_clients=15 --rounds=100 --epochs=3 --batch_size=64 --model=CIFARMediumCNN
```

## Параметры

Значения по умолчанию заданы в `Config` в `__main__.py`:

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `shared_ratio` | `0.0` | Доля общей выборки для data sharing |
| `num_clients` | `15` | Число клиентов Flower |
| `rounds` | `100` | Число раундов федеративного обучения |
| `epochs` | `3` | Число локальных эпох на клиенте |
| `batch_size` | `64` | Размер батча |
| `model` | `CIFARMediumCNN` | Также доступны `efficientnet_v2_s` и `resnet18` |
| `num_classes` | `100` | Число классов CIFAR-100 |

Устройство выбирается автоматически: `mps`, если доступен, иначе `cpu`.

Готовые конфиги:

- `configs/config_0.yaml` — `shared_ratio: 0`
- `configs/config_data_sharing.yaml` — `shared_ratio: 0.1`
- `configs/config_check_small.yaml` — короткий прогон: 2 клиента, 3 раунда, 3 эпохи

## Результаты

После каждой стратегии в консоль печатаются accuracy и F1 последнего раунда.

История эксперимента сохраняется в `../metrics/history_<strategy>_<shared_ratio>.pkl` относительно текущей директории. Логи пишутся в `../logs/metrics_ds.txt` при ненулевом `shared_ratio` и в `../logs/metrics_0.txt` при `shared_ratio=0`.

В репозитории уже лежат результаты основных прогонов:

- `metrics/history_<strategy>_0.pkl` и `metrics/history_<strategy>_0.1.pkl`
- `logs/metrics_0.txt`, `logs/metrics.txt`, `logs/log_0.txt`, `logs/log.txt`

Графики по этим результатам собраны в ноутбуках (пути в `cifar100_exp.ipynb` рассчитаны на запуск из папки `notebooks/`):

- `notebooks/small_exp.ipynb` — пробный эксперимент с малым числом клиентов и эпох
- `notebooks/cifar100_exp.ipynb` — сравнение стратегий с data sharing и без него
