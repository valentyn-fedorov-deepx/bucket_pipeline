# Bucket Fill Estimation Pipeline

Автоматична оцінка рівня заповнення бакету (ковша екскаватора) з одного RGB-кадру відео за допомогою моноклюлярної оцінки глибини, pose estimation та 3D-реконструкції.

---

## Зміст

- [Ідея проекту](#ідея-проекту)
- [Встановлення](#встановлення)
- [Структура репозиторію](#структура-репозиторію)
- [Вхідні дані](#вхідні-дані)
- [Пайплайн: крок за кроком](#пайплайн-крок-за-кроком)
  - [Step 1: Завантаження даних](#step-1-завантаження-зображення-pose-та-сегментації)
  - [Step 2: Оцінка глибини (MoGe v2)](#step-2-оцінка-глибини-moge-v2)
  - [Step 3: Аналіз keypoints + глибина](#step-3-аналіз-keypoints--глибина--матеріал)
  - [Step 4: 3D-реконструкція та fill %](#step-4-3d-реконструкція-прізма-та-fill-)
- [Експеримент: Transfer geometry](#експеримент-transfer-geometry-з-пустого-бакету-на-повний)
- [Frame Matcher: пошук найкращого кадру](#frame-matcher-пошук-найкращого-кадру-з-відео)
- [Алгоритми в деталях](#алгоритми-в-деталях)
  - [Preprocessing зображення](#preprocessing-зображення)
  - [Depth backends](#depth-backends-moge-v2-та-marigold)
  - [Інференс відсутніх keypoints](#інференс-відсутніх-keypoints)
  - [Стратегії визначення нижніх точок](#стратегії-визначення-нижніх-точок)
  - [Plane fitting та об'єм](#plane-fitting-та-обчислення-обєму)
  - [Procrustes alignment](#procrustes-alignment-порівняння-поз)
- [Константи та геометрія бакету](#константи-та-геометрія-бакету)
- [CLI та batch-режим](#cli-та-batch-режим)
- [Вихідні файли](#вихідні-файли)

---

## Ідея проекту

**Задача**: визначити, наскільки заповнений бакет (ковш) екскаватора, маючи лише одне RGB-зображення з камери.

**Підхід** поєднує три джерела інформації:

1. **Pose estimation** (8 keypoints) -- визначає положення 4 верхніх та 4 нижніх кутів бакету в кадрі
2. **Semantic segmentation** -- виділяє маски матеріалу, внутрішньої порожнини та зовнішньої оболонки бакету
3. **Monocular depth estimation** (MoGe v2) -- перетворює плоске зображення у 3D-карту точок

Комбінуючи ці дані, пайплайн:
- Масштабує 3D-карту до метричних одиниць (використовуючи відому ширину бакету 3.04 м)
- Будує прізму (8-вершинну модель бакету) у 3D-просторі
- Обчислює підписану відстань кожного пікселя матеріалу до площини верхнього краю
- Інтегрує об'єм матеріалу та ділить на повну ємність бакету

**Результат**: `fill_percent` -- відсоток заповнення бакету (0-100%).

---

## Встановлення

### Системні вимоги

| Компонент | Мінімум | Рекомендовано |
|-----------|---------|---------------|
| Python | 3.10+ | 3.11 |
| GPU | -- (CPU fallback є) | NVIDIA з CUDA 11.8+ та 8+ GB VRAM |
| RAM | 8 GB | 16+ GB |
| Disk | 2 GB (моделі) | 5 GB |

### Крок 1: Створення virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### Крок 2: Встановлення PyTorch

PyTorch потрібно встановити окремо, бо версія залежить від вашого GPU/CUDA.

```bash
# CUDA 11.8 (Windows / Linux)
pip install torch>=2.2 torchvision>=0.17 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch>=2.2 torchvision>=0.17 --index-url https://download.pytorch.org/whl/cu121

# CPU only (повільніше, але працює)
pip install torch>=2.2 torchvision>=0.17 --index-url https://download.pytorch.org/whl/cpu
```

Перевірка:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Крок 3: Встановлення MoGe v2

MoGe v2 -- модель Microsoft для моноклюлярної оцінки глибини. Встановлюється з GitHub:

```bash
pip install git+https://github.com/microsoft/MoGe.git
```

**Можливі проблеми та рішення:**

| Проблема | Рішення |
|----------|---------|
| `error: Microsoft Visual C++ 14.0 or greater is required` | Встановити [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/), вибрати "C++ build tools" |
| `ModuleNotFoundError: No module named 'moge'` | Перевірте що venv активований, повторіть `pip install` |
| `CUDA out of memory` | Зменшіть `resolution_level` (з 9 до 7) або використайте CPU |

### Крок 4: Решта залежностей

```bash
pip install numpy>=1.24 opencv-python>=4.8 diffusers>=0.30 transformers>=4.44 accelerate>=0.33 matplotlib>=3.8 plotly>=5.24 pandas>=2.0 jupyter>=1.0
```

Або одною командою:
```bash
pip install -r requirements.txt
```

### Крок 5: Перевірка встановлення

```bash
python -c "
import cv2, numpy, torch, pandas, plotly, matplotlib
print('OpenCV:', cv2.__version__)
print('NumPy:', numpy.__version__)
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
try:
    import moge
    print('MoGe: OK')
except ImportError:
    print('MoGe: NOT INSTALLED')
print('All core deps OK')
"
```

### Крок 6: Перший запуск моделі (автозавантаження ваг)

При першому запуску MoGe v2 автоматично завантажить ваги моделі з Hugging Face (~1.5 GB):

```
Model: Ruicheng/moge-2-vitl-normal
```

Це відбувається автоматично при першому виконанні Step 2 в ноутбуці. Потрібне інтернет-з'єднання.

### Опціональна залежність: Marigold

Marigold -- альтернативний depth backend (дифузійна модель). Не потрібен для основного пайплайну, але підтримується як fallback.

```bash
# Marigold вже встановлюється через diffusers, додаткових кроків не потрібно
# Модель: prs-eth/marigold-depth-v1-1 (завантажується автоматично при використанні)
```

---

## Структура репозиторію

```
bucket_pipeline_baseline/
├── pipeline_bucket_step_by_step.ipynb   # Головний ноутбук (23 клітинки)
├── bucket_volume_pipeline.py            # Core модуль (~3000 рядків)
│                                        #   depth backends, geometry, inference,
│                                        #   volume calculation, CLI
├── bucket_analysis_helpers.py           # Хелпери (~520 рядків)
│                                        #   preprocessing, calibration, 3D viz
├── frame_matcher.py                     # Пошук найкращого фрейму за позою
├── requirements.txt                     # Залежності
├── _staging_pose_new/                   # Вхідні дані: pose keypoints
│   ├── data.yaml                        #   схема keypoints (8 точок)
│   ├── images/train/bucket_frames/      #   RGB-кадри (.jpg)
│   └── labels/train/bucket_frames/      #   YOLO-pose лейбли (.txt)
├── _staging_seg_new/                    # Вхідні дані: segmentation masks
│   ├── images/train/                    #   RGB-кадри (.jpg)
│   └── labels/train/                    #   YOLO-seg лейбли (.txt)
├── step_by_step_outputs/                # Результати пайплайну (генерується)
└── .gitignore
```

---

## Вхідні дані

### Зображення

RGB-кадри з відео (формат `.jpg` або `.png`), роздільна здатність 1440x1080.

### Pose labels (YOLO-pose format)

Кожен `.txt` файл -- один кадр. Кожен рядок -- один keypoint:

```
<keypoint_id> <x_norm> <y_norm> 0 0 <x_norm> <y_norm> <visibility>
```

Приклад:
```
0 0.682285 0.482806 0.000000 0.000000 0.682285 0.482806 2
1 0.660708 0.866056 0.000000 0.000000 0.660708 0.866056 2
2 0.324736 0.413389 0.000000 0.000000 0.324736 0.413389 2
3 0.247319 0.772528 0.000000 0.000000 0.247319 0.772528 2
```

- `keypoint_id`: 0-7 (див. схему нижче)
- `x_norm, y_norm`: нормалізовані координати [0.0, 1.0]
- `visibility`: 2 = видимий

**Схема 8 keypoints:**

```
Вигляд зверху (top view):          Вигляд збоку:

    far (далеко від камери)            top_left_far ─── top_right_far
    ┌──────────────────┐                    │                  │
    │ 2(TLF)    0(TRF) │                    │     TOP RIM      │
    │                  │                    │                  │
    │     BUCKET       │               bot_left_far ─── bot_right_far
    │                  │                    │                  │
    │ 3(TLC)    1(TRC) │                    │    BOTTOM         │
    └──────────────────┘               bot_left_close── bot_right_close
    close (близько до камери)

ID → Name mapping:
  0: top_right_far       4: bot_right_far
  1: top_right_close     5: bot_right_close
  2: top_left_far        6: bot_left_far
  3: top_left_close      7: bot_left_close

TOP_IDS  = [2, 0, 1, 3]  (порядок обходу: TLF → TRF → TRC → TLC)
BOTTOM_IDS = [6, 4, 5, 7]  (порядок: BLF → BRF → BRC → BLC)
```

### Segmentation labels (YOLO-seg format)

Кожен рядок -- один полігон:

```
<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

Класи:
- `0` -- **material** (матеріал всередині бакету: земля, грунт, пісок)
- `1` -- **inner** (внутрішня порожнина бакету -- видима пуста частина)
- `2` -- **outer** (зовнішня оболонка бакету -- металевий корпус)

### data.yaml (конфігурація keypoints)

```yaml
kpt_shape: [1, 3]
names:
  0: top_right_far
  1: top_right_close
  2: top_left_far
  3: top_left_close
  4: bot_right_far
  5: bot_right_close
  6: bot_left_far
  7: bot_left_close
```

---

## Пайплайн: крок за кроком

### Step 1: Завантаження зображення, pose та сегментації

**Клітинки ноутбука: 1-3**

```
RGB Image ──┐
             ├──→ overlay з масками + keypoints
Pose .txt ──┤
             │
Seg .txt ───┘
```

**Операції:**

1. **Завантаження зображення** через OpenCV (`cv2.imread`)
2. **Парсинг pose** (`bp.parse_pose_label_file()`) -- повертає `{kpt_id: [x_norm, y_norm]}`
3. **Парсинг сегментації** (`bp.parse_seg_label_file()`) -- повертає `{class_id: [polygon_array]}`
4. **Растеризація масок**: полігони → бінарні маски (H x W)
   - `material_mask` -- де лежить матеріал
   - `inner_mask` -- видима внутрішня порожнина
   - `outer_mask` -- зовнішня оболонка бакету
   - `bucket_mask` -- об'єднання material + inner + outer

**Вихід:** `image_bgr`, `pose_raw`, маски, `step1_overlay.png`

---

### Step 2: Оцінка глибини (MoGe v2)

**Клітинки ноутбука: 5-6**

```
RGB Image → [Preprocessing] → [MoGe v2 ViT-L] → point_map (H×W×3) + depth_z (H×W)
```

**Ініціалізація backend:**

```python
backend = MoGeV2DepthBackend(
    model_name="Ruicheng/moge-2-vitl-normal",
    device="cuda",          # fallback на "cpu" якщо GPU недоступний
    resolution_level=9,     # роздільна здатність виводу (1-15)
    use_fp16=True,          # half-precision для швидкості
    preprocess_profile="clahe_dehaze_unsharp"
)
```

**Preprocessing перед inference** (profile `clahe_dehaze_unsharp`):

1. **CLAHE** (Contrast Limited Adaptive Histogram Equalization)
   - Перетворення BGR → LAB, CLAHE на L-канал
   - `clip_limit=2.0`, `tile_size=8`
2. **Dehaze** (видалення серпанку)
   - Dark channel prior: знаходить атмосферне світло
   - Transmission map: `t = 1 - 0.92 * (dark / A_max)`
   - Відновлення: `J = (I - A) / max(t, 0.12) + A`
3. **Unsharp mask** (підвищення різкості)
   - `output = image * (1 + 1.0) - gaussian_blur(image, sigma=1.2) * 1.0`
4. **Gamma correction** (гамма = 1.05)
   - `output = input^(1/1.05)` через LUT

**Вихід MoGe v2:**

- `point_map_raw` -- shape `(H, W, 3)` -- 3D-координати кожного пікселя (x, y, z)
- `depth_z` -- shape `(H, W)` -- Z-компонента (глибина від камери)

**Статистика глибини по класах:**

Для кожної маски обчислюється: min, p05, median, p95, max, mean, std.

---

### Step 3: Аналіз keypoints + глибина + матеріал

**Клітинки ноутбука: 8-10**

```
pose_raw + depth_z → [Infer missing] → [Sample depth] → keypoints з глибиною
material_mask + depth_z → extremal points (centroid, min/max depth, bounds)
```

**3a. Інференс відсутніх keypoints:**

Якщо в кадрі видно не всі 8 точок (наприклад, нижні кути закриті матеріалом):

1. **PnP-метод** (пріоритетний): за 4+ видимими точками визначає 6-DOF позу камери → проектує невидимі точки
2. **Евристичний** (fallback): використовує правило паралелограма -- `a + c = b + d` для протилежних кутів

Детальніше: [Інференс відсутніх keypoints](#інференс-відсутніх-keypoints)

**3b. Sampling глибини:**

Для кожного keypoint: `depth_at_kpt = bp.bilinear_sample(depth_z, px, py)` -- білінійна інтерполяція.

**3c. Аналіз матеріалу:**

Знаходить крайні точки маски матеріалу: leftmost, rightmost, topmost, bottommost, nearest (найменша глибина), farthest (найбільша глибина), centroid.

**Вихід:** `pose_for_analysis` (повні 8 точок), `step3_overlay.png`, CSVs з метриками.

---

### Step 4: 3D-реконструкція (прізма) та fill %

**Клітинки ноутбука: 12-13**

Це ключовий крок -- побудова 3D-моделі бакету та обчислення об'єму заповнення.

```
point_map_raw + pose (8 kpts) → [Scale to metric] → [Fit top plane]
→ [Build prism] → [Signed distance] → [Volume integration] → fill_%
```

**4a. Побудова масок:**

```
bucket_hull_mask  = convex_hull(8 keypoints)        -- обриси бакету з keypoints
segmented_bucket  = material ∪ inner ∪ outer         -- об'єднана сегментація
sampling_mask     = segmented_bucket ∩ bucket_hull   -- перетин (надійна зона)
material_for_vol  = material ∩ sampling_mask          -- матеріал для об'єму
reference_for_cap = inner ∩ sampling_mask             -- inner для ємності
```

**4b. Масштабування до метрів:**

```python
# Вимірюємо ширину верхнього краю в пікселях
top_far_width_px  = ||top_left_far_3d - top_right_far_3d||
top_close_width_px = ||top_left_close_3d - top_right_close_3d||
width_mean_px = (top_far_width_px + top_close_width_px) / 2

# Відома ширина бакету: 3.040 м
scale_to_metric = 3.040 / width_mean_px

# Масштабуємо всю 3D-карту
point_map_metric = point_map_raw * scale_to_metric
depth_z_metric   = point_map_metric[:, :, 2]
```

**4c. Robust sampling 3D-точок:**

Для кожного keypoint замість одного пікселя, сканується вікно 8x8 навколо нього. З валідних (кінцевих) пікселів береться медіана -- це дає стабільніші 3D-координати.

**4d. Fit top plane:**

```python
# SVD-based plane fitting через 4 верхніх точки
normal, d = bp.fit_plane(top_pts3d)  # ax + by + cz + d = 0

# Підписана відстань кожного пікселя до цієї площини
signed_dist = point_map_metric @ normal + d
# signed_dist < 0 → під площиною верхнього краю (тобто всередині бакету)
```

**4e. Обчислення fill %:**

```python
# Об'єм матеріалу: сума "висот" пікселів матеріалу під верхньою площиною
material_heights = -signed_dist[material_for_vol]   # знак інвертовано
material_heights = clip(material_heights, 0, bucket_depth_proxy_m)
pseudo_volume = sum(material_heights)

# Ємність: глибина бакету × кількість reference пікселів
pseudo_capacity = bucket_depth_proxy_m * count(reference_mask)

# Заповнення
fill_percent = 100 * pseudo_volume / pseudo_capacity
```

**4f. Перевірка паралельності:**

Для кожної пари top-bottom ребер (4 пари) обчислюється кут між ними. Малий кут (~0°) = ребра паралельні = геометрія коректна. Великий кут → попередження.

**Вихід:**
- `step4_overlay.png` -- зображення з fill % та метриками
- `step4_prism_3d_plotly.html` -- інтерактивна 3D-візуалізація (Plotly)
- `step4_metrics.csv` -- усі числові метрики
- `step4_prism_vertices.csv` -- 8 вершин прізми (X, Y, Z в метрах)
- `step4_signed_dist.npy` -- карта підписаних відстаней
- `step4_summary.json` -- зведений JSON

---

## Експеримент: Transfer geometry з пустого бакету на повний

**Клітинки ноутбука: 15-19**

**Ідея**: коли бакет повний, нижні точки закриті матеріалом. Але якщо ми маємо калібрувальний кадр з пустим бакетом, можемо перенести геометрію дна.

**Алгоритм:**

1. **Калібрація (пустий бакет):**
   - Завантажити збережені вершини прізми (`step4_prism_vertices.csv`)
   - Побудувати ортонормальний базис top-площини: u (ширина), v (глибина), n (нормаль)
   - Зберегти координати нижніх точок у локальному базисі: `[cu, cv, cw]`

2. **Повний бакет:**
   - Завантажити новий кадр з pose + seg
   - Виконати MoGe v2 depth inference
   - Масштабувати до метрів (за шириною верхнього краю)
   - Побудувати top-базис для нового кадру

3. **Transfer:**
   ```python
   # Для кожної нижньої точки:
   bottom_predicted = center_full + cu * u_full + cv * v_full + cw * n_full
   ```
   - Застосувати parallelogram fix якщо потрібно
   - Fit bottom plane через predicted точки

4. **Fill % з transferred geometry:**
   - Ray casting вздовж Z-осі через polyhedron (6 граней прізми)
   - Для кожної клітинки інтеграційної сітки: знайти z-інтервал всередині прізми
   - Порівняти з висотою матеріалу
   - Hole filling: пропагувати fill ratio на клітинки без даних

---

## Frame Matcher: пошук найкращого кадру з відео

**Файл: `frame_matcher.py` | Клітинки ноутбука: 20-22**

**Задача**: з набору відлейблених кадрів відео знайти той, де бакет найбільш схожий за позою на еталонний (пустий) кадр. Це потрібно для transfer experiment -- чим ближча поза, тим точніший перенос геометрії.

### Метрики порівняння

| Метрика | Вага | Що вимірює |
|---------|------|------------|
| Procrustes distance | 3.0 | Схожість форми top-4 keypoints після вирівнювання |
| Scale ratio | 1.5 | `\|scale - 1.0\|` -- різниця розміру бакету в кадрі |
| Center offset | 1.0 | Зміщення центроїду бакету (норм. координати) |
| Sharpness | 0.5 | `1 - (Laplacian_var / max)` -- різкість зображення |
| Keypoint penalty | 0.5 | `max(0, 4 - n_top_kpts) * 0.2` -- штраф за відсутні точки |
| Quad regularity | 0.3 | `1 - min(diag) / max(diag)` -- прямокутність top-квадрілатерала |
| Seg coverage | 0.3 | `1 - min(area * 10, 1)` -- повнота сегментації |

**Composite score** = зважена сума (менше = краще).

### Використання (CLI)

```bash
python frame_matcher.py \
  --ref-label  _staging_pose_new/labels/train/bucket_frames/vid_...323.txt \
  --cand-dir   /path/to/video-pose/labels/ \
  --image-dir  /path/to/video-pose/images/ \
  --seg-dir    /path/to/video-seg/labels/ \
  --top-n 10 \
  --output match_ranking.csv
```

### Використання (ноутбук)

В клітинці 21 вказати шляхи `CAND_POSE_DIR`, `CAND_IMAGE_DIR`, `CAND_SEG_DIR` і виконати.

### Приклад виводу

```
Rank  Frame                  Score   Procr   Scale  CentOff   Rot°  Kpts  Sharp
─────────────────────────────────────────────────────────────────────────────────
   1  frame_0116            0.4151  0.0922   0.969   0.0847    4.8     4  216.0
   2  frame_0234            0.5820  0.1200   1.050   0.1200    2.1     4  180.5
   3  frame_0089            0.7100  0.1800   0.880   0.1500   -8.3     4  195.2
```

---

## Алгоритми в деталях

### Preprocessing зображення

Перед depth inference зображення проходить 4 етапи покращення:

**1. CLAHE** (Contrast Limited Adaptive Histogram Equalization)
```
BGR → LAB → CLAHE(L, clip=2.0, tile=8×8) → LAB → BGR
```
Вирівнює локальний контраст без перенасичення яскравих зон.

**2. Dehaze** (Dark Channel Prior)
```
dark_channel = min_channel(min_pool(image, 15×15))
atmospheric_light = top 0.1% brightest pixels
transmission = 1 - 0.92 × (dark / A_max)
dehazed = (image - A) / max(transmission, 0.12) + A
```
Видаляє серпанок/туман, покращує видимість далеких об'єктів.

**3. Unsharp Mask**
```
blurred = gaussian_blur(image, sigma=1.2)
sharpened = image × 2.0 - blurred × 1.0
```
Підвищує чіткість меж та текстур.

**4. Gamma Correction**
```
output = pow(input / 255, 1 / 1.05) × 255
```
Легке освітлення темних зон (гамма 1.05).

---

### Depth backends: MoGe v2 та Marigold

#### MoGe v2 (основний)

**Модель**: `Ruicheng/moge-2-vitl-normal` (Vision Transformer Large)

**Принцип**: трансформер прямо передбачує 3D-координати (x, y, z) для кожного пікселя. Не потрібна додаткова конверсія depth → point map.

**Параметри:**
- `resolution_level=9` -- внутрішня роздільна здатність (вище = детальніше, більше VRAM)
- `use_fp16=True` -- half-precision (на ~40% швидше, без помітної втрати якості)

**Вихід**: `point_map (H, W, 3)` -- уже в 3D-просторі (масштаб відносний, не метричний).

#### Marigold (альтернативний)

**Модель**: `prs-eth/marigold-depth-v1-1` (дифузійна модель на базі Stable Diffusion)

**Принцип**: генеративна модель, що "малює" карту глибини. Потребує кілька кроків дифузії.

**Параметри:**
- `num_inference_steps=4` -- кількість кроків (більше = якісніше, але повільніше)
- `ensemble_size=1` -- кількість прогонів для усереднення
- `processing_resolution=768` -- внутрішня роздільна здатність

**Конверсія depth → point map:**
```python
fov_half = radians(fov_deg / 2)    # fov_deg = 90°
fx = fy = (width / 2) / tan(fov_half)
x = (col - cx) / fx × depth
y = (row - cy) / fy × depth
z = depth
```

---

### Інференс відсутніх keypoints

Коли деякі з 8 keypoints не видимі (закриті матеріалом, за межами кадру), пайплайн їх відновлює.

#### Метод 1: PnP (Perspective-n-Point) -- пріоритетний

**Ідея**: знаючи 3D-модель бакету (фіксовані розміри 3.04 × 1.30 × 1.35 м) та координати ≥4 видимих keypoints у 2D, можна обчислити 6-DOF позу камери і спроектувати невидимі точки.

```
Відомо:                  Шукаємо:
- 3D-модель бакету       - rvec (вектор ротації)
- 2D-координати 4+ kpts  - tvec (вектор трансляції)
- Camera matrix K         → Проекція всіх 8 точок
```

**Кроки:**
1. Побудувати camera matrix K із FOV (за замовчуванням 90°):
   ```
   f = (max(W, H) / 2) / tan(45°)
   K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
   ```
2. Виклик `cv2.solvePnPRansac()` з SQPNP / EPNP / ITERATIVE
3. Проекція: `cv2.projectPoints(all_8_model_points, rvec, tvec, K, dist_coeffs)`
4. Конверсія назад у нормалізовані координати

#### Метод 2: Евристичний (parallelogram law) -- fallback

**Ідея**: для планарного чотирикутника [a, b, c, d]: `a + c = b + d`

```
Якщо відомі 3 з 4 точок квадрілатерала:
  missing = opposite1 + opposite2 - known_diagonal_partner
```

Працює окремо для TOP_IDS та BOTTOM_IDS, потім для пар top-bottom через медіанний offset-вектор.

---

### Стратегії визначення нижніх точок

Коли бакет повний, нижні кути закриті. Каскад стратегій:

| Пріоритет | Стратегія | Умова |
|-----------|-----------|-------|
| 1 | PnP transfer | ≥4 видимих top keypoints |
| 2 | Template projection | Є bottom template з пустих кадрів |
| 3 | Parallelogram | Є хоча б 1 видима пара top-bottom |
| 4 | Homography transfer | Є geometry reference з пустого кадру |

Після визначення нижніх точок:
- **Snap to inner mask** -- зміщення точок, щоб вони не виходили за межі внутрішньої маски
- **Enforce parallel edges** -- ротація нижніх ребер для паралельності з верхніми

---

### Plane fitting та обчислення об'єму

#### Fit plane (SVD)

Для N 3D-точок `{p_i}`:
1. Обчислити центроїд `c = mean(p_i)`
2. Центрувати: `q_i = p_i - c`
3. SVD матриці `[q_1 | q_2 | ... | q_N]^T = U S V^T`
4. Нормаль площини = останній рядок V^T (найменше сингулярне значення)
5. Offset: `d = -normal · c`

#### Підписана відстань (signed distance)

```
signed_dist(point, plane) = normal · point + d
```
- `> 0` → точка над площиною
- `< 0` → точка під площиною

#### Об'єм матеріалу

```
Для кожного пікселя в material_mask:
  height = clip(-signed_dist, 0, bucket_depth)

pseudo_volume = Σ height_i
pseudo_capacity = bucket_depth × |reference_mask|
fill_% = 100 × pseudo_volume / pseudo_capacity
```

Це "псевдо-об'єм" -- він пропорційний реальному, але не в кубічних метрах (бо піксельна сітка нерівномірна в 3D). Для відсотка заповнення це не має значення, бо і чисельник, і знаменник в тих самих одиницях.

---

### Procrustes alignment (порівняння поз)

**Використовується у `frame_matcher.py` для порівняння поз бакету.**

Procrustes alignment вирівнює два набори точок, видаляючи різницю в трансляції, масштабі та ротації, залишаючи тільки різницю в формі.

**Алгоритм:**

1. **Центрування**: відняти центроїд від кожного набору
   ```
   ref_c = ref - mean(ref)
   cand_c = cand - mean(cand)
   ```

2. **Нормалізація масштабу**: поділити на Frobenius norm
   ```
   ref_n = ref_c / ||ref_c||_F
   cand_n = cand_c / ||cand_c||_F
   ```

3. **Оптимальна ротація** (SVD):
   ```
   M = cand_n^T @ ref_n
   U, S, V^T = SVD(M)
   R = V^T^T @ D @ U^T     (D забезпечує det(R) = +1)
   ```

4. **Відстань**: RMSE між вирівняними точками
   ```
   dist = sqrt(mean(||ref_n - cand_n @ R||^2))
   ```

Менше значення = більш схожа поза.

---

## Константи та геометрія бакету

### Реальні розміри

| Параметр | Значення | Опис |
|----------|----------|------|
| `BUCKET_WIDTH_M` | 3.040 м | Ширина верхнього краю (left-right) |
| `BUCKET_HEIGHT_M` | 1.300 м | Висота бакету (top-bottom) |
| `BUCKET_DEPTH_M` | 1.350 м | Глибина бакету (far-close) |
| `BUCKET_RATIO` | 0.4276 | height / width |

### 3D-модель бакету (в об'єктних координатах)

```
Вершина           X (м)    Y (м)    Z (м)
─────────────────────────────────────────
top_right_far     3.040    0.000    1.350
top_right_close   3.040    0.000    0.000
top_left_far      0.000    0.000    1.350
top_left_close    0.000    0.000    0.000
bot_right_far     3.040    1.300    1.350
bot_right_close   3.040    1.300    0.000
bot_left_far      0.000    1.300    1.350
bot_left_close    0.000    1.300    0.000
```

- **X** -- горизонтальна вісь (ширина)
- **Y** -- вертикальна вісь вниз (висота)
- **Z** -- вісь від камери (глибина)

### Skeleton edges (12 ребер)

```
TOP:    TLF─TRF, TRF─TRC, TRC─TLC, TLC─TLF    (4 ребра верхнього обводу)
BOTTOM: BLF─BRF, BRF─BRC, BRC─BLC, BLC─BLF    (4 ребра нижнього обводу)
SIDES:  TLF─BLF, TRF─BRF, TRC─BRC, TLC─BLC    (4 вертикальних ребра)
```

### Пари паралельних ребер (для валідації)

```
right depth:  (TRF─TRC) ∥ (BRF─BRC)
left depth:   (TLF─TLC) ∥ (BLF─BLC)
far width:    (TLF─TRF) ∥ (BLF─BRF)
close width:  (TLC─TRC) ∥ (BLC─BRC)
```

---

## CLI та batch-режим

`bucket_volume_pipeline.py` може працювати як CLI для batch-обробки:

```bash
python bucket_volume_pipeline.py \
  --seg-root _staging_seg_new \
  --pose-root _staging_pose_new \
  --output-dir results/ \
  --depth-backend moge \
  --device cuda \
  --fp16 \
  --preprocess-profile clahe_dehaze_unsharp \
  --save-viz \
  --save-material-3d
```

### Основні аргументи

| Аргумент | Значення | Опис |
|----------|----------|------|
| `--depth-backend` | `moge` / `marigold` | Вибір моделі глибини |
| `--device` | `cuda` / `cpu` | Пристрій для inference |
| `--fp16` | flag | Half-precision (швидше, менше VRAM) |
| `--preprocess-profile` | `baseline` / `clahe` / `clahe_dehaze` / `clahe_dehaze_unsharp` | Preprocessing |
| `--pnp-fov-deg` | `90.0` | FOV камери для PnP |
| `--enforce-parallel-edges` | flag | Примусова паралельність ребер |
| `--normalize-depth-by-top` | flag | Нормалізація глибини по top points |
| `--build-bucket-geometry` | flag | Побудувати reference geometry з пустих кадрів |
| `--max-frames` | число | Обмежити кількість кадрів |
| `--save-viz` | flag | Зберігати 9-панельні візуалізації |

---

## Вихідні файли

### Per-frame outputs (в `step_by_step_outputs/`)

| Файл | Опис |
|------|------|
| `{FRAME}_step1_overlay.png` | Overlay: зображення + маски + keypoints |
| `{FRAME}_point_map.npy` | 3D-карта точок (H×W×3, float32) |
| `{FRAME}_depth_z.npy` | Z-depth (H×W, float32) |
| `{FRAME}_depth_stats.csv` | Статистика глибини по класах |
| `{FRAME}_step3_keypoint_depths.csv` | 8 keypoints з глибиною |
| `{FRAME}_step3_material_points.csv` | Крайні точки матеріалу |
| `{FRAME}_step3_overlay.png` | Depth colormap + keypoints + material |
| `{FRAME}_step4_metrics.csv` | Fill %, depth, width, angles |
| `{FRAME}_step4_prism_vertices.csv` | 8 вершин прізми (X, Y, Z м) |
| `{FRAME}_step4_signed_dist.npy` | Підписана відстань до top plane |
| `{FRAME}_step4_overlay.png` | Фінальна візуалізація з метриками |
| `{FRAME}_step4_prism_3d_plotly.html` | Інтерактивний 3D-plot |
| `{FRAME}_step4_summary.json` | Зведений JSON |

### Frame matcher outputs

| Файл | Опис |
|------|------|
| `frame_match_ranking.csv` | Рейтинг всіх кандидатів з метриками |
| `match_vs_{frame}.png` | Side-by-side порівняння reference vs best match |
