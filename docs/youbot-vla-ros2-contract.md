# Контракт ROS 2 между youBot и VLA

Черновик для согласования с командой платформы. Таблица отражает конфигурацию `youbot_bringup` для варианта `youbot` без namespace. Сценарий VLA использует одну руку и захват при неподвижной базе.

## Интерфейсы из репозиториев платформы

| Назначение | ROS 2 API | Соглашение для адаптера VLA |
| --- | --- | --- |
| Состояние руки и захвата | `/joint_states`, `sensor_msgs/msg/JointState` | Читать по именам `arm_joint_1`…`arm_joint_5`, `gripper_finger_joint_l` и `gripper_finger_joint_r`. Углы руки в радианах, ход пальцев в метрах. |
| Команда руке | `/arm_controller/follow_joint_trajectory`, `control_msgs/action/FollowJointTrajectory` | Позиционная траектория пяти суставов с `time_from_start`. Используем имена и пределы из URDF. В URDF `arm_joint_3` имеет отрицательный диапазон. |
| Команда захвату | `/gripper_controller/follow_joint_trajectory`, тот же тип action | Положение обоих пальцев в метрах. В описании рост координат раздвигает пальцы, предел хода — 0,0115 м на палец. Фактическое раскрытие и пределы контроллера сверяем на стенде. |
| Геометрия | TF от `robot_state_publisher` | Есть `base_link`, `arm_link_5` и `gripper_palm_link`. Для преобразования действий согласуем TCP и оптические кадры камер. |
| Наблюдения камер | Согласуем с командой платформы | RGB с запястья, опционально внешний RGB, метки времени и TF. Для сравнения камер воспроизводим их расположение в симуляции. |

Для управления выбираем action-интерфейс с результатом исполнения и отменой траектории. Имена action и топиков остаются параметрами адаптера. В симуляции и на роботе ядро VLA получает одинаковые поля наблюдения, а профиль адаптера задаёт имена суставов, единицы и интерфейс исполнения. Формат старого MuJoCo-моста с массивами `Float64MultiArray` потребуется заменить или обернуть адаптером. Временную проверку ROS 2 API можно выполнить через `youbot_bringup` с `use_mock:=true`, затем сравнить с графом на стенде.

Развёрнутый Xacro статически сверён с YAML контроллеров для mock- и аппаратного режимов. Имена семи сочленений и заявленные интерфейсы совпадают. Проверка запущенного ROS 2-графа остаётся задачей интеграции.

В симуляции `ITMO_PR` профиль `wrist` публикует `/wrist/image_raw`, а `dual` также публикует `/exterior/image_raw`. Эти пути относятся к запуску симулятора без namespace. [Команды проверки](../README.md#подключение-новой-симуляции-из-itmo_pr)

## На согласование с платформой

1. Подтвердить версию `youbot_bringup` для стенда, namespace и доступность обоих `FollowJointTrajectory`. Нужны выводы `ros2 action list -t` и `ros2 topic info /joint_states -v` с рабочего запуска.
2. Уточнить реальные пределы, обратную связь пальцев, рабочее раскрытие и поведение контроллеров при отмене или замене короткой траектории. Для захвата предлагаем проверить кубик с ребром 18 мм.
3. Согласовать преобразование от `gripper_palm_link` до TCP. Для камер нужны размещение, RGB-топики, оптические кадры, QoS и источник меток времени для одного и двух ракурсов.
4. Согласовать окно для проверки ROS 2-интерфейсов и прогон на youBot к концу четвёртой недели. Уточнить, какие версии драйверов будут доступны для этого окна.

Источники платформы зафиксированы по коммитам. [Интерфейсы `youbot_control`](https://github.com/kittvnebluda/youbot_control/blob/c78774f7cd255023b26516fd367f0b159343f9de/urdf/youbot.ros2_control.xacro) · [Контроллеры `youbot_bringup`](https://github.com/kittvnebluda/youbot_bringup/blob/eaafbaa7078e3d422f754933723e88ec9573cb12/config/youbot_controllers.yaml) · [Запуск `youbot_bringup`](https://github.com/kittvnebluda/youbot_bringup/blob/eaafbaa7078e3d422f754933723e88ec9573cb12/launch/control.launch.py) · [Геометрия `youbot_description`](https://github.com/kittvnebluda/youbot_description/tree/44b6d3f94c5bc09d008d52d8b57d147a7b731d40) · [ROS 2 Jazzy `JointTrajectoryController`](https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html)
