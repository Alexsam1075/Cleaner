<div align="center">

# LiveCleaner

**Робот-уборщик Astramis: по одному кадру RGB-D находит мусор и решает, что забрать, а что объехать**

Хакатон ЦУ · RealSense D435 · YOLO11-seg + RGB-D атрибуты · свой рендер реального времени на CUDA

![Автопилот на нашей модели в симуляторе](docs/media/polygon_autopilot.gif)

*Живой полигон: робот ездит на решениях нашей модели. Зелёное — модель решила забрать, красное — объехать.*

[Модуль объёма](#модуль-объёма) · [Полигон](#полигон) · [Запуск](#запуск) · [Модель](#архитектура-модели) · [Данные](#данные) · [Результаты](#результаты)

</div>

Код полигона (`polygon/`), модуля объёма (`volume/`, `geometry/volume_parts.py`) и навигации (`tools/nav.py`) включён в эту ветку.

Для каждого предмета: форма, материал, объём и решение take. Метрика кейса:
`Score = 100 · (0.40·D + 0.20·M + 0.25·V + 0.15·S)` — детекция и форма, материал, объём, решение take.

## Материалы проекта

- [Итоговый CSV](deliverables/submission_best.csv) с предсказаниями для 137 тестовых кадров.
- [Презентация AI B2B SaaShka](deliverables/AI%20B2B%20SaaShka.pdf) в формате PDF.

## Результаты

**Текущий платформенный результат команды — 89.5114 балла.** Это сообщённый командой результат; серверный scoreboard не привязывает его к конкретному имени CSV. Поэтому он отделён от оценки на сгруппированной валидации.

Последний записанный полностью автоматический пайплайн получил **85.48 среднего Score по четырём object-ID фолдам**. Все версии ниже оценены одним протоколом и официальным score.py.

| Этап пайплайна | Фолд 1 | Фолд 2 | Фолд 3 | Фолд 4 | Среднее |
|---|---:|---:|---:|---:|---:|
| Базовый | 88.31 | 85.04 | 83.17 | 60.22 | 79.19 |
| Материал v2 | 91.24 | 85.04 | 81.77 | 70.87 | 82.23 |
| Форма v2 + объединение серии | 88.98 | 89.98 | 89.60 | 73.35 | **85.48** |

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/server_validation_folds_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/server_validation_folds_light.svg">
  <img src="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/server_validation_folds_light.svg" width="560" alt="Score по четырём object-ID фолдам">
</picture>
</div>

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/server_validation_components_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/server_validation_components_light.svg">
  <img src="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/server_validation_components_light.svg" width="560" alt="Метрики D, M, V, S и итоговый Score">
</picture>
</div>

## Что в репозитории

| Часть | Что делает | Где |
|---|---|---|
| Модель | YOLO11-seg детектор + ResNet-18 с RGB-D веткой (форма, материал, take) | `train.py`, `validate.py`, `predict.py`, `models/`, `training/` |
| Модуль объёма | Объём и масса по глубине, маске, плоскости пола, форме и материалу | `volume/`, `geometry/volume_parts.py`, `docs/VOLUME.md` |
| Навигация | Маршрут объезда по одному кадру, режим осторожности по массе | `tools/nav.py`, `tools/README_nav.md` |
| Полигон | Свой рендер реального времени, генератор мусора, модель D435, цифровой робот | `polygon/` |

## Модуль объёма

Облако точек над полом → чистка шума по шуму пола (3σ) → карта высот 4 мм → невидимая сторона достраивается зеркально через гребень → предмет режется на части, на каждую подгоняется фигура (коробка, цилиндр, эллипсоид, купол) → несколько оценок объединяет поправка по форме и материалу в лог-шкале с изломами на 50 и 300 мл. Для стекла без глубины объём считается по отпечатку маски на полу с учётом высоты класса. Масса = объём × плотность класса.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/volume_folds_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/volume_folds_light.svg">
  <img src="https://raw.githubusercontent.com/Alexsam1075/Cleaner/main/docs/media/volume_folds_light.svg" width="560" alt="Оценка объёма по фолдам: геометрия и варианты материала">
</picture>
</div>

| Проверка (официальный scorer, V) | Старая геометрия | Модуль, материал модели | Модуль, верный материал |
|---|---:|---:|---:|
| fold 1, маски детектора | 0.595 | 0.691 | 0.718 |
| fold 2, маски детектора | 0.524 | 0.629 | 0.719 |
| fold 3, маски детектора | 0.603 | 0.649 | 0.787 |
| GT-маски, grouped CV по `object_id` (5×3) | 0.565 | — | 0.764 |

Чем точнее материал на входе, тем точнее объём. Объём из модуля подставляется в любой submission:

```bash
python -m volume.submission --submission in.csv --out out.csv --detector detector.pt \
    --labels val_labels.json            # посчитать метрику; --oracle-material — потолок с верным материалом
```

Из кода: `VolumeEstimator.load(...).estimate(depth, mask, plane, form, material)`. Подробности, честная валидация по фолдам и пересборка калибратора — в [`docs/VOLUME.md`](docs/VOLUME.md).

## Полигон

### Рендер реального времени

Весь кадр считается одним CUDA-ядром (`polygon/fastrt_kernel.cu`): один поток GPU — один пиксель. Сцена задаётся таблицей примитивов (SDF) и материалов; в ядре трассировка, GGX, мягкие тени, затенение в углах, отражения в глянцевой плитке, преломление в стекле, текстура пола с MIP. Ядро собирается во время запуска через NVRTC из пакета torch и запускается через CUDA driver API, отдельные зависимости не нужны.

![Материалы](docs/media/renderer_materials.jpg)

| Сцена | Время кадра (V100, общий с другими задачами) |
|---|---:|
| Простая сцена 960×540 | 1.7 мс |
| Робот и мусор 960×540, 2 сэмпла на пиксель | 15–30 мс |
| Кадр датасета 1280×720 на реальном полу | 4.7 мс |

### Цифровой робот

Модель собрана по фотографиям: корпус с красной окантовкой и логотипом, чёрное основание, гусеницы с катками (грунтозацепы бегут по контуру ленты со скоростью своей стороны, бортовой поворот), две щётки, D435 на высоте 0.25 м под наклоном 30°, лидар, планшет, кнопка остановки, съёмный бак.

![Анимация робота](docs/media/robot_animation.gif)

### Наша модель в симуляторе

Кадр с камеры робота рендерится с интринсиками из `camera.json`, получает модель глубины D435 и `meta.json` с плоскостью пола — и идёт в тот же `predict_frame`, что и для сабмита. Полигон огорожен стенами, на нём стоят стол, стулья, коробки, вёдра и колонны, около трети мусора тяжёлый (кирпичи, большие камни, полные бутылки, болванки). Стены и мебель робот видит лидаром и физически в них упирается; мусор видит только наша модель. Автопилот держит память объектов в координатах пола, едет к тому, что модель назвала TAKE, объезжает AVOID и препятствия (разворот, проезд вдоль, задний ход после касания), при пустом кадре прочёсывает полигон полосами. Счётчики наездов на тяжёлый мусор и касаний мебели показывают, где ошибаются модель и автопилот.

![Что видит модель](docs/media/model_view.gif)

### Генератор обучающих кадров

Если подготовленный `datasets/raw` доступен, процедурный мусор рендерится в пустые кадры пола из `real/train`: свет и яркость согласуются с кадром, а глубина объектов получает шум, краевые выбросы, стереотень с базой 50 мм, дыры на стекле и бликах металла, квантование 1 мм. Тест-сплит не читается.

Сырые кадры не входят в скачиваемый репозиторий. Поэтому без `datasets/raw` генератор сам создаёт полноразмерный фон 1280×720 из фото плитки `polygon/assets/floor_tile.png`. На CPU слой объектов рассчитывается при 640×360 и композитится на резкий фон 1280×720; обе величины записываются в `meta.json`. Эти кадры помечены как demo и подходят для проверки формата COCO + color/depth/meta. Для генерации на реальных фонах и обучения передайте подготовленный каталог через `--data`.

![Сравнение](docs/media/real_vs_synthetic.jpg)

![RGB и глубина](docs/media/generator_rgbd.jpg)

### Запуск

```bash
# Зависимости генератора
python -m pip install -r requirements-generator.txt

# Сразу после скачивания репозитория: короткий прогон на встроенном demo-фоне.
# На Windows/CPU будет работать медленнее; Linux + NVIDIA CUDA использует быстрый рендерер.
python -m polygon.generate_fast --out polygon_data --n 5 --seed 0

# Полная генерация поверх настоящих пустых кадров train:
python -m polygon.generate_fast --data datasets/raw --out polygon_data --n 2000 --seed 0

# живой полигон: на GPU-сервере, затем ssh -L 8790:localhost:8790 и http://localhost:8790
python -m polygon.live --port 8790
#   мышь — камера, W A S D — робот, P — автопилот по модели, V — что видит модель, G — истина, пробел — мусор

python -m polygon.animate_fast --out polygon_out/robot.mp4               # анимация робота
python -m polygon.record --seconds 50 && python -m polygon.make_media    # медиа для README
python -m pytest tests -q --import-mode=importlib                        # тесты
```

## Данные

263 реальных кадра train (214 объектов, 49 пустых кадров), 600 синтетических кадров (678 объектов), 137 реальных кадров теста. В train всего 40 физических предметов (`object_id`), каждый есть и в синтетике с теми же атрибутами. Поэтому валидация только по группам `object_id`, а синтетика с предметами валидационного фолда выкидывается из обучения. Аудит данных: `python -m datasets.audit` → `references/data_audit.md`.

## Архитектура модели

- **Детектор и сегментация:** YOLO11n-seg, дообученный на выбранной конфигурации real/synth. Scorer берёт рамки, маски идут в геометрию.
- **Атрибуты:** ResNet-18 + RGB-D ветка высоты над полом, отдельные головы формы, материала, take (и вспомогательные log-объём и log-масса). Варианты слияния: `rgb_only`, `late`, `intermediate`, `intermediate_geom`.
- **Геометрия:** глубина разворачивается по `camera.json`, нормируется по `floor_plane` кадра; невалидная глубина остаётся явным признаком.

| Эксперимент | Детектор | Атрибуты |
|---|---|---|
| `A_real` | только real | только real |
| `B_synth_then_real` | предобучение на synth, дообучение на real | то же |
| `C_joint` | real + synth вместе | то же |
| `D_domain_randomized` | real + synth с сильной аугментацией | то же, с цветовой рандомизацией |

```bash
bash setup_aionlab.sh && source .venv/bin/activate
python train.py --data-root datasets/raw --device 0
python validate.py --experiment C_joint --fusion rgb_only
python predict.py --experiment C_joint --fusion rgb_only --volume-backend parts \
    --volume-calibrator checkpoints/volume_parts/calibrator.json
```

