# brain_vla_pi

- [Концепция развёртывания π₀.₅](pi05-youbot-deployment.md)
- [Контракт ROS 2 для согласования с командой платформы](docs/youbot-vla-ros2-contract.md)

## Общее окружение

Собирайте образ `brain_vla_pi` с Docker Compose. В [compose.yaml](compose.yaml) закреплён [коммит `b151bca` из `ITMO_PR`](https://github.com/nik-c43/ITMO_PR/commit/b151bcaeb6507f3cd050ad74b38877b5a3e0fe28) с исправлением второго захвата. Ревизии трёх пакетов платформы указаны в [dependencies.repos](docker/dependencies.repos). Исходники VLA подключаются при запуске, выходные записи сохраняются в `outputs/`. Версию ROS 2 и MuJoCo задаёт [Dockerfile](Dockerfile).

```bash
mkdir -p outputs
export VLA_UID="$(id -u)" VLA_GID="$(id -g)"
docker compose build
```

### Проверка интерфейсов youBot

Запустите `youbot_bringup` с mock-оборудованием и выполните проверку из того же контейнера.

```bash
docker compose run -d --name vla-platform-mock vla \
  ros2 launch youbot_bringup control.launch.py use_mock:=true rviz:=false
docker exec vla-platform-mock /usr/local/bin/vla-entrypoint \
  python3 scripts/check_ros_contract.py --timeout 30
docker stop vla-platform-mock
```

Скрипт ждёт семь позиций в `/joint_states` и два action-сервера `FollowJointTrajectory`. Для проверки камер добавьте `--wrist-topic` и, при наличии второй камеры, `--exterior-topic`. Имена топика состояния и action-серверов можно переопределить через параметры скрипта. Проверка читает граф и наблюдения.

### Подключение новой симуляции из ITMO_PR

Соберите образ командой `docker compose build`. Для симуляции с двумя камерами используйте запуск из общего проекта.

```bash
docker compose run -d --name vla-youbot-sim vla \
  ros2 launch sortbot_ros youbot.launch.py profile:=dual
docker exec vla-youbot-sim /usr/local/bin/vla-entrypoint \
  python3 scripts/check_ros_contract.py --timeout 30 \
    --wrist-topic /wrist/image_raw --exterior-topic /exterior/image_raw
docker stop vla-youbot-sim
```

Для одной камеры задайте `profile:=wrist` и передайте только `--wrist-topic`. Соседнюю рабочую копию можно подключить командой `ITMO_PR_CONTEXT=../ITMO_PR docker compose build`. Для сборки другого коммита задайте `ITMO_PR_REVISION`. Путь к ROS-пакетам внутри общего проекта задаёт `ITMO_PR_ROS_PATH`.

### Запись наблюдений youBot

В образе с новой симуляцией можно записать эталонный перенос напрямую из MuJoCo. Оба RGB-кадра, состояние руки и пальцев снимаются на одном шаге физики с частотой 5 Гц.

```bash
docker compose run --rm vla python3 scripts/record_youbot_observations.py --output /output/youbot_one_cube.npz
```

Схема архива совпадает с форматом ниже. Поле `robot` указывает `youbot`, `joint_position_rad` содержит пять углов, а `finger_names` и `finger_position_m` хранят имена и положения двух пальцев в метрах. `gripper_closure` рассчитывается по диапазонам из URDF.

## Замкнутый прогон двухрукого youBot с заглушкой OpenPI

Сначала загрузите модель Panda в `external/mujoco_menagerie` по [инструкции](#загрузка-моделей).
Запуск из корня VLA собирает симулятор из закреплённой ревизии `ITMO_PR` на GitHub
и последовательно проверяет обе руки в свежих сценах.

```bash
mkdir -p outputs
docker compose run --build --rm vla python3 -m vla_mock.run --arm both
```

Параметр `--arm front` запускает перенос передней рукой с парой `wrist` и `exterior`.
Параметр `--arm rear` запускает перенос задней рукой с парой `wrist_2` и `exterior`.
Во втором прогоне кубик и синяя площадка размещаются в зоне досягаемости задней руки
на том же столе у левого борта.

Адаптер ожидает кадры и `/joint_states` с общей меткой времени, переводит измеренное
состояние в состояние виртуальной Panda и передаёт его вместе с двумя кадрами заглушке.
Заглушка преобразует эталонные движения в пакет DROID `(15, 8)`. Адаптер декодирует
пакет, решает IK youBot и отправляет позиции руки и пальцев через `FollowJointTrajectory`.
Положение кубика из `/sim/cube` используется только для оценки подъёма и попадания
на площадку. Успешный прогон печатает `PASS`, положения кубика и цели, высоту подъёма
и использованную пару камер.

Для записи наблюдений из двухрукой сцены добавьте `--robot youbot_dual_arm` к
команде `scripts/record_youbot_observations.py`. Запись содержит три кадра на метку
времени, состояние передней руки и пальцев.

## Эталонная запись TidyBot

[one_cube.npz](data/one_cube.npz) содержит эталонный перенос красного кубика 18 мм на синюю площадку в [сцене с неподвижной базой](scenes/one_cube.xml). Запись получена на TidyBot с помощью `Skills` из общего проекта. Для инференса π₀.₅ используйте кадры и состояние после преобразования в формат DROID. `joint_position_rad` содержит семь углов TidyBot.

| Поле | Содержимое |
| --- | --- |
| `stamp_ns` | Одно модельное время для пары кадров и состояния руки, в наносекундах. Запись идёт с частотой 5 Гц. |
| `rgb_wrist`, `rgb_exterior` | RGB `uint8` в формате HWC. Размеры 320×180 и 320×240 соответственно. Для однокамерного профиля используется `rgb_wrist`. |
| `joint_names`, `joint_position_rad`, `gripper_closure` | Порядок суставов и измеренные углы в радианах. Захват нормирован от 0 (открыт) до 1 (закрыт). |
| `world_from_wrist_optical`, `world_from_exterior_optical` | Матрицы 4×4, переводящие координаты из оптического кадра в мир MuJoCo. |
| `prompt` | Англоязычная команда для переноса. |

Для повторной записи соберите отдельный образ с исходной ревизией `77fe4b2`.

```bash
VLA_IMAGE=brain-vla-pi:tidybot ITMO_PR_REVISION=77fe4b2b655f5ff6f4b55096b020699816325a39 \
  docker compose build
VLA_IMAGE=brain-vla-pi:tidybot docker compose run --rm vla \
  python3 scripts/record_sim_observations.py --output /output/one_cube.npz
```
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

## Исполнение действий DROID на TidyBot

Реализован последовательный перенос пакетов действий
Panda → TidyBot с исполнением в MuJoCo, проверкой ограничений
суставов и обработкой недостижимых целей.

Демонстрация со сценарной заглушкой OpenPI:

```bash
python -m scripts.run_tidybot_demo
```

Проверка отклонения недостижимой цели и сброса остатка пакета:

```bash
python -m scripts.verify_unreachable_target
```

Проверка устойчивости удержания положения:

```bash
python -m scripts.verify_hold_stability
```

Анализ эталонного журнала:

```bash
python -m scripts.analyze_execution results/tidybot_reference/tidybot_execution.jsonl
```

Подготовка окружения, описание архитектуры, формат журналов
и результаты экспериментов приведены в
[документации исполнения действий TidyBot](docs/tidybot-execution.md).

Замкнутый прогон π₀.₅ на TidyBot в MuJoCo

Из корня проекта с установленными requirements.txt и моделями Menagerie.
./scripts/run_experiment.sh --mock --adaptive --clean
./scripts/start_server.sh
После загрузки pi05_droid во втором терминале для проверки модели без помощи и масштабирования
./scripts/run_experiment.sh --clean
Для сравнения с адаптивным ограничением движений
./scripts/run_experiment.sh --adaptive --clean
Для исходной позы и камер добавьте --baseline. Флаг --clean отключает искусственную задержку. Запуск без флагов проверяет задержку второго ответа на пяти пакетах по восемь действий.

Новая фиксированная поза рассчитана для сцены one_cube. После стабилизации захват примерно в 9 см над кубиком. Камера на запястье направлена между пальцами, внешняя охватывает захват, кубик и цель. Координаты кубика и цели используются только в метриках.
В outputs/loop_*/input.png слева внешний RGB, справа запястье. first_observation.npz содержит первый вход модели, включая два кадра RGB uint8 224×224×3, семь углов Panda в радианах, закрытие захвата от 0 до 1 и текст команды.
Повторная проверка сохранённого входа без движения
.venv/bin/python -m vla --backend openpi --timeout 120 --input outputs/ИМЯ_ПРОГОНА/first_observation.npz

metrics.json и trajectory.jsonl сохраняются и при прерывании цикла из-за IK. Измерения выполняются после стабилизации и на каждом шаге управления. Расстояния и подъём в метрах. loop_complete означает завершение цикла. picked требует одновременного контакта обеих губок с кубиком и подъёма на 10 мм. placed требует picked и трёх последних измерений с кубиком целиком в пределах синего квадрата и в контакте только со столом.

В run_experiment.sh с --clean проверяются все 15 строк ответа (15, 8). После двух действий при 15 Гц обновляются оба кадра и состояние суставов и захвата. Остальные 13 строк получают причину refresh_observation. При 60 пакетах это до 120 действий за 8 секунд симуляции. Для прежнего режима добавьте --horizon 8. При явном --horizon от 1 до 15, кроме 2, скрипт с --clean запрашивает 15 пакетов. --assist сохраняет свой интервал 8.
В one_cube направление подхода совпадает по локальной оси Z обоих захватов, направление от правого пальца к левому совпадает по Y Panda и X TidyBot. Смещение положений по home сохранено. --baseline меняет только позу и камеры.
Перед отправкой команд копия состояния MuJoCo проверяет столкновения со столом и полом и обратную кинематику Panda после каждого действия. Контакт с кубиком разрешён. --adaptive уменьшает масштаб движения руки при отказе. В packets.jsonl записаны попытки, в metrics.json поля collision_rejections и reverse_ik_rejections считают отклонённые варианты до исполнения.
cameras.mp4 показывает синхронные виды снаружи и с запястья, exterior.mp4 сохраняет внешний вид отдельно.

Проверка на Mac
.venv/bin/python -m pytest tests -q
103 теста прошли. При воспроизведении пяти записанных ответов от 31 декабря с горизонтом 8 выполнено 40 шагов и рассчитано следующее состояние Panda. Новый прогон на GPU и перенос кубика моделью требуют отдельной проверки.

При прогнозе контакта со столом уже на первом шаге даже при масштабе 1/16 режим --adaptive сохраняет команду пальцев, ограничивает боковое движение до 4 мм за шаг, фиксирует наклон и приподнимает захват. Скорректированный пакет снова проверяется в копии MuJoCo. При отказе сохраняется прежняя остановка. Число применений записывается в table_projections.
./scripts/run_experiment.sh --adaptive --clean

Демонстрация с визуальной помощью для one_cube
./scripts/run_experiment.sh --mock --assist
./scripts/run_experiment.sh --assist
Первая команда работает без GPU. Вторая требует запущенного OpenPI. В обоих случаях контроллер находит кубик и цель по цвету на первом внешнем кадре, использует калибровку камеры и высоту стола, задаёт точки переноса и момент сжатия пальцев. Ответы политики корректируют скорость. Этот опыт не измеряет самостоятельную способность π₀.₅ перенести кубик. Режим --assist использует 15 пакетов по 8 шагов без добавленной задержки и несовместим с --adaptive и --baseline. Если перенос не подтверждён, процесс завершится с ошибкой. В журнале сохраняются visual_assist, assist_phase, raw_action и planned_action.

Проверки на Mac
.venv/bin/python -m pytest -q tests
107 тестов прошли. С рендером MuJoCo прошли 26 тестов test_closed_loop.py и test_table_motion.py.
./scripts/run_experiment.sh --mock --assist
120 команд, подъём 67 мм, отклонение от центра цели 6,3 мм, picked и placed истинны. Локальный WebSocket с повторением пяти сохранённых ответов OpenPI также завершил перенос с --assist. Рендер на Mac запускался с локальным адаптером CGL.

Сервер вуза, 31.12.2026, b531839
./scripts/run_experiment.sh --assist
OpenPI и визуальный контроллер завершили перенос в MuJoCo. 120 команд, медиана 57,43 мс, подъём 67,2 мм, ошибка относительно центра цели 6,4 мм, picked=true, placed=true.
./scripts/run_experiment.sh --adaptive --clean
51 команда, picked=false, placed=false. После восьми пакетов клиент остановился с Policy action outside the DROID range. Значение и индекс в исходном логе отсутствуют.

Обработка выхода за диапазон DROID
В --adaptive и --assist клиент отбрасывает весь ответ и запрашивает новый прогноз до двух раз на том же наблюдении. Симуляция на паузе, лимит 500 мс общий. Третий выход за диапазон останавливает прогон. Неверный размер, NaN, разрыв связи и таймаут не повторяются. В packets.jsonl поле range_rejections содержит строку и ось с нуля, первое недопустимое значение и число нарушений. В metrics.json это число отброшенных ответов.
.venv/bin/python -m pytest -q tests
111 тестов прошли на Mac. Отдельно с рендером прошли 30 тестов test_closed_loop.py и test_table_motion.py. Локальный WebSocket с сохранёнными ответами и одним искусственным выходом за диапазон завершил --assist, 120 команд, placed=true. На сервере с bdb531f выходов за диапазон не было. При горизонте 8 после девяти действий проверка предсказала столкновение left_pad1 со столом, picked=false, placed=false.

Проверка интервала в два действия на Mac
.venv/bin/python -m pytest -q tests
118 тестов прошли. С рендером MuJoCo прошли 37 тестов test_table_motion.py и test_closed_loop.py.
./scripts/run_experiment.sh --mock --adaptive --clean
60 пакетов, 120 действий, loop_complete=true, picked=false, placed=false. Для рендера использован локальный адаптер CGL. Заглушка удерживает руку.

Сервер вуза, 31.12.2026, ba9affe, π₀.₅ DROID и TidyBot в MuJoCo
.venv/bin/python -m pytest tests -q
118 тестов прошли за 8,22 с.

./scripts/run_experiment.sh --clean
Без визуальной помощи и масштабирования. После 8 действий проверка отклонила пятый пакет из-за ожидаемого контакта left_pad1 со столом. Медиана задержки 57,55 мс. Минимальное расстояние от центра захвата до кубика 34,4 мм. RuntimeError: Loop incomplete. loop_complete=false, picked=false, placed=false.

./scripts/run_experiment.sh --adaptive --clean
Без визуальной помощи, с адаптивным ограничением движений. 60 пакетов, 110 действий, медиана задержки 57,19 мс. Минимальное расстояние до кубика 31,5 мм. Контроллер скорректировал движение у стола в 33 пакетах. При предварительной проверке отклонено 239 вариантов движения из-за риска столкновения. Клиент отбросил 7 ответов за выход из диапазона DROID. Цикл завершился, кубик остался на столе в 180 мм от центра цели. loop_complete=true, picked=false, placed=false.

Отложенная задача
Добиться переноса кубика без --assist. Проверить соответствие высоты пальцев Panda и TidyBot над столом и момент закрытия захвата. Критерий успеха в metrics.json при запуске с OpenPI без заданной траектории и программного управления пальцами — visual_assist=false, loop_complete=true, picked=true, placed=true.
