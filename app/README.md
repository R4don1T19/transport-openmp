# Моделирование переноса примесей в сплошных средах

Программный комплекс для численного решения уравнения адвекции-диффузии-реакции
в 2D и 3D постановке методом конечных разностей (МКР).

---

## Содержание

1. [Математическая модель](#математическая-модель)
2. [Численные схемы](#численные-схемы)
3. [Структура проекта](#структура-проекта)
4. [Установка](#установка)
5. [Быстрый старт](#быстрый-старт)
6. [Описание параметров конфига](#описание-параметров-конфига)
7. [Примеры запуска](#примеры-запуска)
8. [Воспроизведение тестов](#воспроизведение-тестов)
9. [Выходные данные](#выходные-данные)
10. [Расширение проекта](#расширение-проекта)

---

## Математическая модель

Решается нестационарное уравнение переноса примеси:

```
∂C/∂t + ∇·(v C) = ∇·(D ∇C) - λC + S(x,t)
```

| Символ | Смысл |
|--------|-------|
| `C(x,t)` | концентрация примеси |
| `v` | поле скорости жидкости |
| `D` | тензор диффузии (Dx, Dy, Dz) |
| `λ` | константа линейного распада |
| `S(x,t)` | внешний источник (гауссов или постоянный) |

**Граничные условия:** Дирихле на всех границах расчётной области.  
**Начальное условие:** гауссиан, ступенька, равномерное или нулевое поле.

---

## Численные схемы

### 2D — ADI Peaceman-Rachford

Два полушага за один шаг `dt`:

```
Шаг 1 (x неявный):  (I - dt/2·Lx) C* = (I + dt/2·Ly) Cⁿ + dt/2·R(Cⁿ)
Шаг 2 (y неявный):  (I - dt/2·Ly) C^{n+1} = (I + dt/2·Lx) C* + dt/2·R(C*)
```

### 3D — ADI Douglas-Rachford

Три стадии за один шаг `dt`:

```
Стадия 1:  (I - dt/2·Lx) C¹ = (I + dt/2·Lx + dt·Ly + dt·Lz) Cⁿ + dt·R(Cⁿ)
Стадия 2:  (I - dt/2·Ly) C² = C¹ - dt/2·Ly·Cⁿ
Стадия 3:  (I - dt/2·Lz) C^{n+1} = C² - dt/2·Lz·Cⁿ
```

Трёхдиагональные системы решаются векторизованным **алгоритмом Томаса**.

| Свойство | 2D | 3D |
|----------|----|----|
| Схема | Peaceman-Rachford | Douglas-Rachford |
| Порядок точности | 2-й по пространству и времени | 2-й по диффузии |
| Устойчивость | Безусловная по диффузии | Безусловная по диффузии |
| Адвекция | Upwind 1-й порядок | Upwind 1-й порядок |
| Контроль CFL | Адаптивный dt | Адаптивный dt |

---

## Структура проекта

```
impurity_transport/
├── src/
│   └── impurity_transport/
│       ├── cli.py                  ← точка входа CLI
│       ├── solver/
│       │   ├── solver_2d.py        ← ADI 2D (Peaceman-Rachford)
│       │   ├── solver_3d.py        ← ADI 3D (Douglas-Rachford)
│       │   ├── boundary.py         ← граничные условия Дирихле
│       │   ├── reaction.py         ← R = -λC + S(x,t)
│       │   └── stability.py        ← CFL, адаптивный dt
│       ├── visualization/
│       │   ├── plots_2d.py         ← тепловые карты, профили, эволюция
│       │   └── plots_3d.py         ← срезы, временные ряды 3D
│       ├── validation/
│       │   └── analytical.py       ← аналитические решения, нормы ошибок
│       └── io/
│           ├── config.py           ← загрузка и валидация JSON
│           └── output.py           ← CSV-экспорт
├── tests/                          ← 67 модульных тестов
├── configs/
│   ├── default_2d.json             ← готовый конфиг для 2D
│   └── default_3d.json             ← готовый конфиг для 3D
├── data/output/                    ← результаты (CSV, PNG)
├── requirements.txt
└── pyproject.toml
```

---

## Установка

### Требования

- Python 3.10+
- pip

### 1. Клонировать / распаковать проект

```bash
cd C:/Users/user/NIR/impurity_transport
```

### 2. Установить зависимости

```bash
pip install -r requirements.txt
```

Зависимости:
```
numpy>=1.26
scipy>=1.12
matplotlib>=3.8
pytest>=8.0
pytest-cov>=5.0
```

### 3. (Опционально) Установить пакет в режиме разработки

```bash
pip install -e .
```

После этого доступна команда `impurity-transport` напрямую из терминала.

---

## Быстрый старт

### Запуск 2D симуляции

```bash
# Через модуль Python (универсально)
python -m impurity_transport.cli --config configs/default_2d.json

# Или через установленную команду
impurity-transport --config configs/default_2d.json
```

### Запуск 3D симуляции

```bash
python -m impurity_transport.cli --config configs/default_3d.json
```

### Запуск с валидацией против аналитики

```bash
python -m impurity_transport.cli --config configs/default_2d.json --validate
```

### Запуск без сохранения графиков (только расчёт + CSV)

```bash
python -m impurity_transport.cli --config configs/default_2d.json --no-plots
```

---

## Описание параметров конфига

Конфиги находятся в `configs/`. Формат — JSON.

### `simulation`

| Параметр | Тип | Описание |
|----------|-----|---------|
| `dimensions` | int | Размерность задачи: `2` или `3` |
| `description` | str | Произвольное описание |

### `domain`

| Параметр | Описание |
|----------|---------|
| `x_min`, `x_max` | Границы области по x |
| `y_min`, `y_max` | Границы области по y |
| `z_min`, `z_max` | Границы по z (только 3D) |

### `grid`

| Параметр | Описание |
|----------|---------|
| `nx`, `ny` | Число узлов по x, y (минимум 2) |
| `nz` | Число узлов по z (только 3D) |

> **Рекомендации по сетке:**
> - 2D: 64×64 — хорошее качество, ~1 с/симуляцию
> - 3D: 32×32×32 — разумный баланс; 64³ требует ~10 с

### `time`

| Параметр | Тип | Описание |
|----------|-----|---------|
| `t_start` | float | Начальное время |
| `t_end` | float | Конечное время |
| `dt` | float | Начальный шаг по времени |
| `adaptive_dt` | bool | Автоматически уменьшать dt при нарушении CFL |
| `cfl_target` | float | Целевое число CFL (рекомендуется 0.4) |

### `velocity`

| Параметр | Описание |
|----------|---------|
| `type` | `"uniform"` — равномерный поток; `"poiseuille"` — параболический профиль |
| `vx`, `vy`, `vz` | Компоненты скорости |

> При `type: "poiseuille"` параметр `vx` задаёт **максимальную** скорость (в центре канала).

### `diffusion`

| Параметр | Описание |
|----------|---------|
| `Dx`, `Dy`, `Dz` | Коэффициенты диффузии по каждому направлению |

### `reaction`

| Параметр | Описание |
|----------|---------|
| `decay_rate` | Константа линейного распада λ ≥ 0 |
| `source.enabled` | `true` / `false` — включить источник |
| `source.type` | `"gaussian"`, `"constant"`, `"none"` |
| `source.x0`, `y0`, `z0` | Центр гауссова источника |
| `source.amplitude` | Амплитуда источника |
| `source.sigma` | Ширина гауссова источника |

### `initial_condition`

| Параметр | Описание |
|----------|---------|
| `type` | `"gaussian"`, `"uniform"`, `"zero"`, `"step"` |
| `x0`, `y0`, `z0` | Центр начального пятна |
| `amplitude` | Амплитуда |
| `sigma_x`, `sigma_y`, `sigma_z` | Ширина гауссианы по каждой оси |

### `boundary_conditions`

| Параметр | Описание |
|----------|---------|
| `type` | `"dirichlet"` (единственный поддерживаемый тип) |
| **2D:** `left`, `right`, `bottom`, `top` | Значения концентрации на границах |
| **3D:** `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max` | Значения на гранях |

### `advection_scheme`

| Значение | Описание |
|----------|---------|
| `"upwind"` | Схема против потока, 1-й порядок, безусловно устойчива |
| `"lax_wendroff"` | 2-й порядок, менее диссипативна (экспериментально) |

### `output`

| Параметр | Описание |
|----------|---------|
| `output_dir` | Путь для сохранения результатов |
| `save_interval` | Сохранять снимок каждые N шагов |
| `save_csv` | Сохранять ли CSV-файлы |
| `save_plots` | Сохранять ли PNG-графики |
| `plot_interval` | Интервал построения графиков |

---

## Примеры запуска

### Пример 1: Диффузия без переноса

Изменить в конфиге:
```json
"velocity": { "type": "uniform", "vx": 0.0, "vy": 0.0 },
"reaction":  { "decay_rate": 0.0, "source": { "enabled": false } }
```

Запуск:
```bash
python -m impurity_transport.cli --config configs/default_2d.json --validate
```

### Пример 2: Поток Пуазейля с источником

```json
"velocity": { "type": "poiseuille", "vx": 0.5, "vy": 0.0 },
"reaction":  { "decay_rate": 0.1, "source": { "enabled": true, "type": "gaussian",
               "x0": 0.2, "y0": 0.5, "amplitude": 2.0, "sigma": 0.05 } }
```

### Пример 3: Тонкая сетка для высокой точности (2D)

```json
"grid": { "nx": 128, "ny": 128 },
"time": { "dt": 0.0005, "adaptive_dt": true }
```

### Пример 4: 3D симуляция с записью в нестандартную папку

```bash
python -m impurity_transport.cli \
  --config configs/default_3d.json \
  --output-dir results/run_001 \
  --no-plots
```

---

## Воспроизведение тестов

### Запуск всех тестов

```bash
# Из корня проекта
PYTHONPATH=src python -m pytest tests/ -v
```

### Запуск конкретной группы тестов

```bash
# Только граничные условия
PYTHONPATH=src python -m pytest tests/test_boundary.py -v

# Только 2D солвер
PYTHONPATH=src python -m pytest tests/test_solver_2d.py -v

# Только 3D солвер
PYTHONPATH=src python -m pytest tests/test_solver_3d.py -v

# Валидация против аналитики (включает интеграционный тест сходимости)
PYTHONPATH=src python -m pytest tests/test_validation.py -v
```

### Ожидаемый результат

```
67 passed in ~1.5s
```

### Покрытие кода

```bash
PYTHONPATH=src python -m pytest tests/ --cov=src/impurity_transport --cov-report=term-missing
```

---

## Выходные данные

После запуска в `data/output/` (или `--output-dir`) появятся:

```
data/output/
├── time_series_2d.csv          ← время, масса, max(C), mean(C) по шагам
├── snapshot_2d_step000010_t0.0100.csv  ← поле C(x,y) в момент t
├── ...
└── plots/
    ├── final_2d.png            ← тепловая карта финального поля
    ├── time_evolution_2d.png   ← 6 кадров эволюции
    ├── time_series_2d.png      ← масса и max(C) vs время
    └── validation_2d.png       ← сравнение с аналитикой (при --validate)
```

Для 3D:
```
data/output/
├── time_series_3d.csv
└── plots/
    ├── slices_final_3d.png     ← три ортогональных среза финального поля
    ├── slice_sequence_3d.png   ← серия кадров среза во времени
    ├── time_series_3d.png
    └── validation_3d.png       ← (при --validate)
```

### Формат `time_series_2d.csv`

```
time,total_mass,max_concentration,mean_concentration
0.000000e+00,1.234567e-02,9.751e-01,2.345e-04
1.000000e-02,1.198234e-02,8.432e-01,2.281e-04
...
```

---

## Расширение проекта

### Добавить новый тип начального условия

1. Открыть `src/impurity_transport/solver/solver_2d.py` (метод `_setup_initial_condition`)
2. Добавить `elif ic_type == "my_type":` с нужным выражением
3. Повторить в `solver_3d.py`
4. Добавить `"my_type"` в `_VALID_IC_TYPES` в `io/config.py`

### Добавить новый тип источника

1. Открыть `src/impurity_transport/solver/reaction.py`
2. Добавить ветку в `_source_2d` и `_source_3d`

### Добавить схему Lax-Wendroff для адвекции

Переключатель уже есть в конфиге (`"advection_scheme": "lax_wendroff"`).
Реализация в `solver_2d.py` — заменить `np.where(V >= 0, ...)` на схему Lax-Wendroff.

---

## Авторы и лицензия

Разработано в рамках научно-исследовательской работы.  
Python 3.10+, NumPy, SciPy, Matplotlib.
