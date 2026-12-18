# brain_vla_pi
## Panda — TidyBot Motion Retargeting

Кинематический адаптер для переноса действий pi05_droid
между Franka Panda и Stanford TidyBot.

### Подготовка окружения

```powershell
py -m venv .venv

.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Загрузка моделей

```powershell
mkdir external

git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git external/mujoco_menagerie

git -C external/mujoco_menagerie sparse-checkout set franka_emika_panda stanford_tidybot

git -C external/mujoco_menagerie checkout --detach c78175e250ba36b0c131b8886bdce64eb77bb22a
```

### Запуск экспериментов

```powershell
.venv\Scripts\python.exe verify_retargeting.py
```

Результаты сохраняются в `results/week1_retargeting.csv`.

### Запуск тестов

```powershell
.venv\Scripts\python.exe -m pytest tests -v
```

### Документация

- [Контракт действий](docs/action_contract.md)
- [Результаты первой недели](docs/week1_results.md)

Прототип проверен на Windows с Python 3.14.5 и MuJoCo 4.2.0.
Совместимость с окружением ROS 2 Jazzy требует отдельной проверки.