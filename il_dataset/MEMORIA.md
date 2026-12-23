# Generación de un dataset de aprendizaje por imitación para navegación con LiDAR 2D (TurtleBot 4 + Nav2)

Documento técnico de referencia para la memoria del proyecto. Describe la arquitectura ROS 2 (nodos, tópicos, acciones, servicios y TF), el pipeline completo de generación de datos, cada script, el formato del dataset, las decisiones de diseño, los problemas encontrados y los resultados obtenidos.

---

## 1. Resumen y objetivo

El objetivo es entrenar una red neuronal que **imite al stack de navegación Nav2**. La red recibe la lectura de un **LiDAR 2D** y la posición relativa del **destino**, y produce un comando de velocidad **`cmd_vel` = (v, w)**. Se trata de aprendizaje por imitación de tipo *behavioural cloning*: el "experto" es Nav2 (planificador global NavFn + controlador MPPI) navegando un TurtleBot 4 en simulación (Gazebo Harmonic).

Para ello se ha construido un sistema automático que:

1. **Prepara los mundos.** Convierte mapas 2D de ocupación (`.pgm` + `.yaml`) en mundos 3D de Gazebo, o genera mapas aleatorios.
2. **Lanza la simulación completa.** Arranca Gazebo, el robot, la localización AMCL y Nav2 dentro de un contenedor Docker.
3. **Genera episodios.** Elige destinos aleatorios alcanzables, envía el robot con Nav2 y graba a 10 Hz la entrada (LiDAR + destino) y la salida (velocidad comandada por Nav2).
4. **Perturba las trayectorias.** Introduce perturbaciones tipo **DART** para que el dataset contenga estados fuera de la trayectoria ideal junto con la corrección del experto.
5. **Une los datos.** Junta los episodios en un dataset final con partición de validación, por episodio o por **mapas no vistos**.

**Problema detectado y solución.** El primer modelo entrenado solo sabía moverse en los mapas con los que se había entrenado. Se diagnosticaron tres causas y se atacaron así:

| Causa | Solución |
|---|---|
| Poca variedad de geometrías | 120 mapas procedurales de 4 familias distintas |
| Desplazamiento de covariables (*covariate shift*) | Perturbaciones DART durante la recolección |
| Validación engañosa (split por episodio dentro de los mismos mapas) | Validación por mapas no vistos (`--val-maps`) |

---

## 2. Entorno de ejecución

### 2.1 Contenedor Docker `il-collector`

Construido con el `Dockerfile` del proyecto:

| Capa | Contenido |
|---|---|
| Base | Ubuntu 24.04, locales `en_US.UTF-8` |
| ROS 2 | **ROS 2 Jazzy** (`ros-jazzy-desktop`), `ros-jazzy-ros-gz` |
| Simulador | **Gazebo Harmonic** (`gz-harmonic`, gz-sim 8) |
| Navegación | `navigation2`, `nav2-bringup`, `slam-toolbox`, `robot-localization`, `twist-mux` |
| Robot | `turtlebot4-simulator`, `turtlebot4-navigation`, `turtlebot4-description`, `turtlebot4-viz` |
| Render/datos (bloque 7b) | `xvfb`, `xauth`, `mesa-utils`, `libegl1`, `libgl1-mesa-dri`, `python3-numpy`, `python3-opencv` |
| Usuario | `developer` (UID 1000), sudo sin contraseña, `TURTLEBOT4_MODEL=standard`, `GZ_VERSION=harmonic` |

El proyecto se monta en el contenedor como `/work` (`-v $PWD:/work`).

### 2.2 Modos de renderizado (`RENDER`)

Gazebo necesita renderizar aunque no haya GUI, porque los sensores LiDAR (`gpu_lidar`) y la cámara usan Ogre.

| Modo | Cómo funciona | Requisitos | Velocidad |
|---|---|---|---|
| `host` (usado) | Usa la GPU NVIDIA y el servidor X del anfitrión | `xhost +local:docker`, `--gpus all`, `--device /dev/dri`, montar `/tmp/.X11-unix`, `DISPLAY`, `__NV_PRIME_RENDER_OFFLOAD=1`, `__GLX_VENDOR_LIBRARY_NAME=nvidia` | RTF ≈ 1.0 |
| `xvfb` | X virtual con render por software (`LIBGL_ALWAYS_SOFTWARE=1`) | Ninguno | ~10 veces más lento |
| `egl` | `--headless-rendering` de gz | EGL funcional | — |

### 2.3 Comunicación

- **DDS:** FastDDS (RMW por defecto en Jazzy), `ROS_DOMAIN_ID=42` para aislarse de otros sistemas ROS de la red.
- **Memoria compartida:** `--shm-size=2g`, porque FastDDS usa memoria compartida en `/dev/shm`.
- **Tiempo simulado:** todos los nodos usan `use_sim_time=true`. El tiempo lo publica Gazebo en `/clock`.

---

## 3. Arquitectura ROS 2

### 3.1 Procesos lanzados por `sim_headless.launch.py`

El launch propio incluye los launch oficiales de TurtleBot 4 con estos parámetros:

| Bloque | Launch incluido / nodo | Parámetros |
|---|---|---|
| Simulador | `ros_gz_sim/gz_sim.launch.py` | `gz_args="<mundo>.sdf -r -s -v 2"`: `-r` arranca corriendo, `-s` solo servidor sin GUI. Con `on_exit_shutdown` se apaga todo si Gazebo muere |
| Reloj | Nodo `ros_gz_bridge/parameter_bridge` llamado `clock_bridge` | `/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock` (Gazebo → ROS) |
| Robot | `turtlebot4_gz_bringup/turtlebot4_spawn.launch.py` | `model=standard`, `x`, `y`, `yaw` (spawn), `rviz=false`, `localization=false`, `slam=false`, `nav2=false` |
| Localización | `turtlebot4_navigation/localization.launch.py` | `map=<yaml>`, `use_sim_time=true` |
| Navegación | `turtlebot4_navigation/nav2.launch.py` | `use_sim_time=true` |

El launch también fija `GZ_SIM_RESOURCE_PATH` con, en orden: `il_dataset/worlds`, los mundos de `turtlebot4_gz_bringup`, los de `irobot_create_gz_bringup` y las descripciones del TB4 y del Create3. Así Gazebo encuentra los `.sdf` generados.

**Procesos observados en ejecución** (extraídos de `logs/sim_*.log`):

| Grupo | Procesos |
|---|---|
| Simulación | `gazebo` (gz sim), `parameter_bridge` (varios puentes ros_gz), `create` (spawn del modelo) |
| Descripción del robot | `robot_state_publisher`, `joint_state_publisher`, `static_transform_publisher` (LiDAR, cámara) |
| Create 3 (base) | `motion_control`, `hazards_vector_publisher`, `ir_intensity_vector_publisher`, `wheel_status_publisher`, `pose_republisher_node`, `sensors_node`, `interface_buttons_node`, `kidnap_estimator_publisher`, `mock_publisher`, `robot_state`, `ui_mgr`, `spawner` (controladores de ros2_control) |
| TurtleBot 4 | `turtlebot4_node`, `turtlebot4_gz_hmi_node` |
| Localización | `map_server`, `amcl`, `lifecycle_manager` (localización) |
| Nav2 | `planner_server`, `controller_server`, `smoother_server`, `behavior_server`, `bt_navigator`, `waypoint_follower`, `velocity_smoother`, `collision_monitor`, `route_server`, `opennav_docking` (docking_server), `lifecycle_manager` (navegación) |
| Recolector (propio) | `dataset_collector` (`collect_dataset.py`), lanzado aparte por `run_collection.sh` |

### 3.2 Grafo general

```mermaid
flowchart LR
  subgraph GZ[Gazebo Harmonic]
    W[Mundo SDF<br/>paredes = cajas]
    R[TurtleBot 4<br/>diff-drive]
    L[RPLIDAR<br/>640 rayos 360°]
    C[OAK-D RGB]
  end
  subgraph BR[ros_gz_bridge]
    BC[/clock/]
    BS[/scan/]
    BI[/oakd/rgb/preview/image_raw/]
    BV[/cmd_vel → diffdrive/]
    BT[/tf odom→base_link/]
  end
  GZ --> BC & BS & BI & BT
  BV --> R
  MS[map_server] -- /map --> AMCL[amcl]
  BS --> AMCL
  AMCL -- TF map→odom --> TF[(TF)]
  BT --> TF
  MS -- /map --> GC[global_costmap]
  BS --> GC & LC[local_costmap]
  BTN[bt_navigator<br/>NavigateToPose] --> PL[planner_server<br/>NavFn]
  BTN --> CT[controller_server<br/>MPPI 20 Hz]
  CT -- cmd_vel_nav --> VS[velocity_smoother]
  VS -- cmd_vel_smoothed --> CM[collision_monitor]
  CM -- /cmd_vel TwistStamped --> BV
  DC[dataset_collector]
  BS --> DC
  MS -- /map --> DC
  CM -- /cmd_vel --> DC
  BI -. --images .-> DC
  TF --> DC
  DC -- /initialpose --> AMCL
  DC -- NavigateToPose --> BTN
  DC -- ComputePathToPose --> PL
  DC -. perturbación /cmd_vel .-> BV
```

### 3.3 Cadena de velocidades (de dónde sale la etiqueta `Y`)

```
controller_server (MPPI, 20 Hz)
   └─ cmd_vel_nav ──► velocity_smoother (20 Hz, límites ±0.26 m/s, ±1.0 rad/s, acel. 2.5 m/s², 3.2 rad/s²)
                         └─ cmd_vel_smoothed ──► collision_monitor (polígono FootprintApproach, 1.2 s)
                                                    └─ /cmd_vel (geometry_msgs/TwistStamped)
                                                          ├─► cmd_vel_bridge (ros_gz) ──► diffdrive del robot en Gazebo
                                                          └─► dataset_collector  (etiqueta Y = [linear.x, angular.z])
```

- Los nombres intermedios `cmd_vel_nav` y `cmd_vel_smoothed` son los de la cadena estándar de Nav2 Jazzy con `collision_monitor`. `cmd_vel_smoothed → cmd_vel` está explícito en `nav2.yaml` del TB4.
- Todos los nodos tienen `enable_stamped_cmd_vel: true`, así que `/cmd_vel` es **`TwistStamped`**. El recolector detecta el tipo en tiempo de ejecución con `get_topic_names_and_types()` y vale tanto para `Twist` como para `TwistStamped`.
- La etiqueta se graba **al final de la cadena**, es decir, lo que realmente recibe el robot (ya suavizado y filtrado por seguridad). Por eso el rango de `Y` es v ∈ [−0.26, 0.26] m/s y w ∈ [−1.0, 1.0] rad/s.

### 3.4 Árbol de transformadas (TF)

```
map ──(amcl)──► odom ──(puente gz /model/turtlebot4/tf)──► base_link ──(estático)──► rplidar_link
                                                                    └─(estático)──► oakd_rgb_camera_frame ...
```

- `map → odom`: lo publica **AMCL** (`tf_broadcast: true`).
- `odom → base_link`: odometría del diff-drive de Gazebo, vía `odom_base_tf_bridge` (Create3).
- `base_link → rplidar_link`: transformada estática del URDF. El recolector la consulta una vez para conocer el offset y el yaw del LiDAR (`lidar_tf`), que usa en la puntuación de alineación y en la comprobación de seguridad frontal.

### 3.5 Sensores del robot (TurtleBot 4 standard)

| Sensor | Tópico ROS | Características |
|---|---|---|
| RPLIDAR A1 (simulado, `rplidar.urdf.xacro`) | `/scan` (`sensor_msgs/LaserScan`) | 640 muestras, 360° (−π..π), 0.164–12 m, resolución 0.01 m, 62 Hz |
| OAK-D (cámara RGB) | `/oakd/rgb/preview/image_raw` (`sensor_msgs/Image`) | Se reescala a 64×64×3 (solo con `--images`; el modelo final no la usa) |

### 3.6 Nodo propio `dataset_collector` (`collect_dataset.py`)

Es un nodo `rclpy` con `use_sim_time=true`. Su interfaz ROS completa:

| Tipo | Nombre | Mensaje / tipo | QoS / detalles | Uso |
|---|---|---|---|---|
| Suscripción | `/scan` | `sensor_msgs/LaserScan` | `qos_profile_sensor_data` (best effort) | Entrada del modelo; detección de simulación colgada |
| Suscripción | `/map` | `nav_msgs/OccupancyGrid` | depth 1, **TRANSIENT_LOCAL**, RELIABLE (para recibir el mapa *latched*) | Construir `FreeSpace` (zonas libres, destinos, puntuación) |
| Suscripción | `/cmd_vel` | `TwistStamped` o `Twist` (autodetectado) | sensor_data | **Etiqueta `Y`** |
| Suscripción (opcional) | `/oakd/rgb/preview/image_raw` | `sensor_msgs/Image` | sensor_data, solo con `--images` | Imagen `I` |
| Suscripción (implícita) | `/clock` | `rosgraph_msgs/Clock` | por `use_sim_time` | Tiempo simulado |
| Publicador | `/initialpose` | `geometry_msgs/PoseWithCovarianceStamped` | depth 10 | Pose inicial de AMCL (σ²xy = 0.25, σ²yaw = 0.068) |
| Publicador | `/cmd_vel` | mismo tipo detectado | depth 10 | **Solo durante las perturbaciones DART** |
| Cliente de acción | `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | — | Enviar al robot al destino (el experto) |
| Cliente de acción | `compute_path_to_pose` | `nav2_msgs/action/ComputePathToPose` | `use_start=false` (desde la pose actual) | Validar que el destino es alcanzable y medir la longitud del plan |
| Cliente de acción | `undock` | `irobot_create_msgs/action/Undock` | — | Salir de la base de carga al empezar |
| Cliente de servicio | `/global_costmap/clear_entirely_global_costmap` | `nav2_msgs/srv/ClearEntireCostmap` | — | Limpiar costmaps tras fallos |
| Cliente de servicio | `/local_costmap/clear_entirely_local_costmap` | `nav2_msgs/srv/ClearEntireCostmap` | — | Ídem |
| Cliente de servicio | `/amcl/get_state`, `/planner_server/get_state`, `/controller_server/get_state`, `/bt_navigator/get_state` | `lifecycle_msgs/srv/GetState` | — | Esperar a que los nodos *lifecycle* estén **activos** (id 3) |
| TF listener | `map → base_link` | `tf2_ros.Buffer` | Se descarta si la TF tiene más de 1 s | Pose del robot |
| TF listener | `base_link → <frame del scan>` | — | Una vez al arrancar | Offset del LiDAR |
| Timer | `on_tick` | — | 1/`rate` = **10 Hz** | Muestreo |

**Modelo de concurrencia.** Un `SingleThreadedExecutor` gira en un hilo *daemon* (callbacks de subscripciones y timer). La lógica del episodio (acciones, esperas) corre en el hilo principal mediante *futures* con sondeo (`wait_future`). Un `threading.Lock` protege el buffer del episodio y el flag `recording`. SIGINT y SIGTERM ponen `stop = True` para un cierre ordenado.

### 3.7 Parámetros relevantes de Nav2 y AMCL (configuración de `turtlebot4_navigation`)

| Componente | Parámetros clave |
|---|---|
| **AMCL** | `likelihood_field`, 500–2000 partículas, `max_beams 60`, `laser_likelihood_max_dist 2.0`, `sigma_hit 0.2`, `z_hit 0.5`, `z_rand 0.5`, alphas 0.2, `update_min_d 0.25`, `update_min_a 0.2`, `DifferentialMotionModel` |
| **Planner** | `NavfnPlanner` (Dijkstra, `use_astar false`), `tolerance 0.5`, `allow_unknown true` |
| **Controller** | **MPPI**, 20 Hz, 56 pasos × 0.05 s, 2000 trayectorias, vx ∈ [−0.35, 0.5], wz_max 1.9. Críticos: Constraint, Cost, Goal, GoalAngle, PathAlign, PathFollow, PathAngle, PreferForward |
| **Goal checker** | xy 0.25 m, yaw 0.25 rad (*stateful*) |
| **Progress checker** | 0.5 m en 10 s |
| **Costmaps** | resolución 0.06 m, inflación 0.45 m (factor 4.0), footprint octogonal de radio 0.189 m. Local: 3×3 m rolling, voxel layer. Global: static + obstacle layer, `track_unknown_space` |
| **Velocity smoother** | ±0.26 m/s, ±1.0 rad/s, OPEN_LOOP |
| **Collision monitor** | `FootprintApproach`, `time_before_collision 1.2 s`, fuente `scan` |
| **Behavior server** | spin, backup, drive_on_heading, wait, assisted_teleop |

---

## 4. Pipeline de datos de extremo a extremo

```mermaid
flowchart TD
  A1[mapas/*.pgm + *.yaml<br/>9 mapas de evaluación] --> P
  A2[gen_maps.py<br/>mapas aleatorios rand_XXX] --> A3[mapas_gen/*.pgm + *.yaml + preview.png] --> P
  P[pgm_to_world.py] --> WD[worlds/<br/>.sdf mundo Gazebo<br/>.pgm/.yaml mapa hueco para AMCL<br/>.spawn x y yaw<br/>_check.png]
  WD --> RM[run_maps.sh<br/>bucle de mapas + reparto de tiempo]
  RM --> RC[run_collection.sh<br/>supervisor por mapa: reinicios, límites, limpieza DDS]
  RC --> SIM[sim_headless.launch.py<br/>Gazebo + TB4 + AMCL + Nav2]
  RC --> COL[collect_dataset.py<br/>dataset_collector]
  SIM <--> COL
  COL --> EP[data/maps/&lt;mapa&gt;/episodes/ep_XXXXX.npz<br/>+ objetivos.csv]
  EP --> MD1[merge por mapa<br/>data/maps/&lt;mapa&gt;/dataset.npz]
  EP --> MG[merge_datasets.py<br/>prefijo de mapa, columna map, is_val]
  MG --> DS[data/dataset_*.npz]
  DS --> VZ[plot_path.py / video_path.py]
  DS --> TR[Entrenamiento del modelo<br/>fuera de este repositorio]
```

**Estructura de carpetas:**

```
il_dataset/
├── Dockerfile                 imagen il-collector
├── sim_headless.launch.py     launch de simulación sin GUI
├── run_collection.sh          supervisor de recolección (un mapa)
├── run_maps.sh                bucle sobre varios mapas + merge global
├── collect_dataset.py         nodo ROS 2 recolector
├── dataset_core.py            utilidades (LiDAR, features, FreeSpace, IO)
├── pgm_to_world.py            mapa 2D → mundo Gazebo (+ mapa hueco, spawn)
├── gen_maps.py                generador procedural de mapas
├── merge_datasets.py          unión de episodios + split train/val
├── plot_path.py               figura de la trayectoria de un episodio
├── video_path.py              vídeo MP4 de un episodio
├── comandos.txt               chuleta de comandos
├── mapas/                     9 mapas 2D de evaluación (+ *.scenarios.yaml del evaluador)
├── mapas_gen/                 120 mapas aleatorios (rand_000..119) + preview.png
├── worlds/                    mundos generados (.sdf/.pgm/.yaml/.spawn/_check.png)
├── data/
│   ├── episodes/              episodios de warehouse
│   ├── maps/<mapa>/episodes/  episodios por mapa (ep_XXXXX.npz, objetivos.csv, failed/)
│   ├── dataset_v1.npz         warehouse
│   ├── dataset_mapas.npz      9 mapas 2D
│   └── dataset_gen_all.npz    9 mapas + 118 aleatorios
└── logs/                      maps.log, collector.log, merge.log, sim_<t>.log
```

---

## 5. Detalle de cada componente

### 5.1 `pgm_to_world.py`: mapa 2D a mundo de Gazebo

**Entrada:** uno o varios `.yaml` de mapa (formato `map_server`); ignora los `*.scenarios.yaml`.
**Salida en `worlds/`:** `<m>.sdf`, `<m>.pgm`/`<m>.yaml` (mapa hueco), `<m>.spawn`, `<m>_check.png`.

1. **Lectura del PGM.** `read_pgm` es un parser P5 propio que admite comentarios. Calcula la probabilidad de ocupación `p = 1 − img` (o `img` si `negate`): ocupado si `p > occupied_thresh`, libre si `p < free_thresh`.
2. **Ocupación → cajas (`rectangles`).** Barrido por filas: cada fila se divide en tramos ocupados contiguos. Un tramo que se repite en filas consecutivas extiende un rectángulo abierto, y cuando desaparece el rectángulo se cierra. El resultado es un conjunto de rectángulos que **reconstruye exactamente** el mapa; se comprueba con `rebuilt_ok`.
3. **SDF.**
   - La cabecera copia los plugins del mundo `warehouse` del TB4: Physics (ODE, paso 0.003 s, RTF 1), UserCommands, SceneBroadcaster y Contact.
   - Añade un sol direccional, luz ambiente 0.8 y un plano de suelo de 200×200 m.
   - Cada rectángulo es un `model` estático con una caja de **1 m de alto**, con colisión y visual, en colores cíclicos.
4. **Mapa "hueco" para AMCL/Nav2 (`write_hollow`).**
   - Las celdas ocupadas a más de 0.15 m (3 px) de cualquier celda no ocupada pasan a **desconocido (valor 128)**, y solo queda ocupada una "piel" de pared.
   - Se usa 128 y no 205 porque, con `free_thresh 0.25`, el valor 205 (p ≈ 0.2) se leería como **libre**.
   - Motivo: con bloques macizos grandes, el campo de verosimilitud de AMCL se degenera y las partículas pueden "vivir" dentro del bloque. Se observó AMCL derivando 1.5 m dentro de un bloque y el planificador empezando en espacio letal.
5. **Punto de aparición (`.spawn`).**
   - **Posición:** la celda libre de máxima holgura. La holgura se calcula con un BFS de 8 vecinos desde los obstáculos y el borde.
   - **Orientación:** de las 8 direcciones, la que deja **más espacio libre detrás** del robot, porque el TB4 aparece acoplado a su base y el *undock* retrocede.
6. **`_check.png`.** Mapa original con las cajas reconstruidas en rojo y el spawn en verde, para revisarlo a ojo.

### 5.2 `gen_maps.py`: generador procedural de mapas

Genera `mapas_gen/rand_XXX.pgm/.yaml`, a resolución 0.05 m, en modo `trinary`, con origen (0,0) y umbrales 0.65/0.25. Añade un comentario con la familia y el tamaño, y un mosaico `preview.png`. Es reproducible por semilla (`--seed`). La familia se asigna de forma cíclica (`i % 4`): con `--n 120` salen 30 mapas de cada familia.

| Familia | Algoritmo | Parámetros aleatorios |
|---|---|---|
| `rooms` | Partición **BSP** recursiva de un rectángulo; cada corte es una pared con una puerta. En las hojas se colocan muebles (cajas o cilindros) | Tamaño 8–16 × 6–12 m, pared 0.10–0.20 m, profundidad ≤ 3, salas ≥ 5 m, puertas 0.8–1.5 m, 0–2 muebles por sala (35 % cilindros r 0.15–0.5 m, cajas 0.3–1.4 m, margen 0.8 m) |
| `corridors` | Rejilla gruesa (lattice) sobre un bloque macizo; 1–3 paseos aleatorios de 3–8 pasos que "tallan" pasillos (L, S, zigzag, cruces) | Anchura 1.2–2.3 m, separación anchura + 1.0–2.5 m, rejilla 3–6 × 3–5 |
| `clutter` | Sala abierta con N obstáculos dispersos | 7–14 × 6–11 m, 5–21 objetos, margen 0.6 m |
| `maze` | Laberinto por **DFS con backtracking** sobre celdas; después elimina un 0–15 % de paredes interiores para crear ciclos | Celda 1.6–2.5 m, 3–6 × 3–4 celdas, pared 0.10–0.15 m |

- **Recorte (`crop`):** se queda con el bounding box del espacio libre más un margen de 6 px. Sin él, los mapas de pasillos eran mayoritariamente macizos.
- **Validación (`valid`):** se reutiliza `FreeSpace` de `dataset_core.py`. Se exige ≥ 50 celdas seguras, que la componente alcanzable desde el centro cubra **≥ 85 %** de las celdas seguras y que la diagonal del área alcanzable mida **≥ 4 m**. Se hacen hasta 50 intentos por mapa.

### 5.3 `sim_headless.launch.py`

**Argumentos:** `world` (defecto `warehouse`), `map` (yaml; por defecto el del paquete TB4), `render` (`egl`/`host`/`xvfb`), `model` (`standard`), `x`, `y`, `yaw` (spawn). Usa un `OpaqueFunction` para resolver los argumentos y construir los includes descritos en la sección 3.1.

### 5.4 `collect_dataset.py`: el recolector

#### 5.4.1 Secuencia de arranque (`startup`)

```mermaid
sequenceDiagram
  participant DC as dataset_collector
  participant G as Gazebo (/clock, /scan)
  participant MS as map_server
  participant A as amcl
  participant N as Nav2
  DC->>G: espera /clock (t_sim > 0.5 s, 180 s)
  DC->>MS: espera /map (latched, 180 s)
  DC->>A: GetState hasta ACTIVE (300 s)
  DC->>G: espera /scan (120 s)
  loop cada 1.5 s (≤ 90 s)
    DC->>A: /initialpose (spawn, covarianza)
  end
  Note over DC: hasta que existe TF map→base_link
  DC->>N: GetState planner/controller/bt_navigator ACTIVE (300 s)
  DC->>DC: detecta tipo de /cmd_vel, crea sub + pub
  DC->>N: espera servidor navigate_to_pose (60 s)
  DC->>N: acción Undock (Create3)
  DC->>DC: TF base_link→lidar, FreeSpace(/map), set_start
  DC->>DC: score de alineación scan-mapa (aborta si < 0.2)
```

La **puntuación de alineación** (`FreeSpace.score`) es la fracción de impactos del LiDAR (rangos < tope) que, proyectados con la pose de AMCL, caen en celdas ocupadas dilatadas 3 px. Un valor bajo indica que el mundo de Gazebo y el mapa no coinciden o que la pose inicial es incorrecta. Valores típicos: 0.76–0.96.

#### 5.4.2 Bucle de episodios (`run` → `run_episode` → `navigate` → `save`)

1. **Selección de destino (`pick_goal`), hasta 25 intentos:**
   - `FreeSpace.sample` elige una celda **segura** (holgura ≥ 0.45 m) de la **componente alcanzable** a una distancia euclídea de **2–14 m**.
   - El muestreo está **balanceado por cobertura**: peso `1 / (1 + visitas/30)` sobre una rejilla de 1 m que cuenta las muestras grabadas en cada zona. Así se exploran zonas poco visitadas.
   - Se valida con la acción **`ComputePathToPose`** (NavFn desde la pose actual): el plan debe medir **2–30 m**.
   - La orientación del destino es la dirección de los últimos ~5 puntos del plan, para una llegada natural.
2. **Navegación (`navigate`):** se envía **`NavigateToPose`**. Mientras dura:
   - **Timeouts:** 240 s simulados (`nav_timeout`), 3600 s reales, y "simulación colgada" si no llegan scans en 60 s reales. Ante cualquiera se cancela el goal.
   - **Perturbaciones DART:** opcionales, ver sección 7.
   - Cada 30 s se registra el progreso (`sim`, `wall`, **RTF**, distancia al destino, muestras).
3. **Muestreo a 10 Hz (`on_tick`):** solo mientras `recording`. Una muestra se **descarta** si:

   | Motivo | Condición |
   |---|---|
   | `stale` | Scan con más de 0.3 s o `cmd_vel` con más de 0.25 s (`cmd_tolerance`) |
   | `pose` | No hay TF `map→base_link` reciente (< 1 s) |
   | `idle` | v = w = 0 y el robot está a más de 0.6 m del destino. Se conservan las paradas finales junto al destino |
   | `lidar` | Menos del 70 % de rayos válidos |
   | `image` | Imagen ausente o con más de 0.5 s (solo con `--images`) |

   Por cada muestra válida se guardan `X = features(ranges, pose, goal)`, `Y = [v, w]`, `stamps`, `pose`, `score` y, opcionalmente, `I`.
4. **Fin y guardado (`save`):**
   - Estados posibles: `success`, `aborted`, `canceled`, `timeout`, `wall_timeout`, `sim_stalled`, `interrupted`, `rejected`, `too_short` (menos de 30 muestras) y `bad_localization` (si se usa `--min-loc-score`).
   - Solo se guardan los episodios `success` con ≥ 30 muestras. Los fallidos solo se guardan con `--keep-failed`, en `failed/`.
   - Guardado **atómico** (`save_npz`: escribe un temporal y hace `os.replace`).
   - Cada episodio añade una fila a `objetivos.csv` con: recorrido, goal_x, goal_y, resultado, muestras, duración simulada, longitud del plan, loc_score, start_x, start_y.
5. **Encadenado:** el siguiente episodio parte de donde terminó el anterior (sin teletransporte). Tras un fallo se limpian los costmaps. Con **8 fallos consecutivos** se pide reiniciar la simulación.
6. **Reanudación:** `scan_dir` busca el mayor `ep_XXXXX` existente, incluido `failed/`, y suma las muestras ya guardadas. Así `--target-samples` cuenta lo acumulado y la numeración continúa tras un reinicio.
7. **Fin de la recolección:** al alcanzar `--target-samples`, `--episodes` o `--max-seconds`.

**Códigos de salida:**

| Código | Significado |
|---|---|
| 0 | Terminó o se paró |
| 1 | Error no recuperable (p. ej. mala alineación inicial) |
| 3 | Reiniciar la simulación (arranque fallido, simulación muerta o colgada, fallos consecutivos) |

#### 5.4.3 Argumentos principales

| Argumento | Defecto | Descripción |
|---|---|---|
| `--out-dir` | `data/episodes` | Carpeta de episodios |
| `--target-samples` / `--episodes` / `--max-seconds` | 0 (sin límite) | Criterios de parada |
| `--rate` | 10 Hz | Frecuencia de muestreo |
| `--beams` / `--range-cap` | 180 / 8.0 m | Remuestreo del LiDAR |
| `--min-goal-dist` / `--max-goal-dist` | 2 / 14 m | Distancia euclídea al destino |
| `--min-path` / `--max-path` | 2 / 30 m | Longitud del plan |
| `--clearance` / `--cell` | 0.45 m / 0.1 m | Holgura de destinos y tamaño de rejilla |
| `--goal-attempts` | 25 | Intentos de destino |
| `--nav-timeout` / `--wall-timeout` | 240 s sim / 3600 s | Timeouts por episodio |
| `--max-consec-fail` | 8 | Fallos seguidos antes de reiniciar |
| `--min-samples` | 30 | Mínimo de muestras para guardar un episodio |
| `--idle-keep-dist` | 0.6 m | Distancia al destino por debajo de la cual se conservan las muestras paradas |
| `--cmd-tolerance` | 0.25 s | Antigüedad máxima del `cmd_vel` |
| `--min-start-score` / `--min-loc-score` | 0.2 / 0.0 | Umbrales de alineación |
| `--images` / `--image-size` | off / 64 | Guardar cámara |
| `--init-x/y/yaw` | 0 | Pose inicial (la del `.spawn`) |
| `--no-undock`, `--no-balance`, `--keep-failed`, `--seed` | — | Opciones varias |
| `--perturb-prob` / `--perturb-time` / `--max-perturb` | 0.0 / 1.5 s / 3 | Perturbaciones DART |

### 5.5 `dataset_core.py`

- **`lidar_resample`:**
  1. Ordena por ángulo.
  2. `+inf` pasa a ser el tope y se descartan los scans con menos del 70 % de valores válidos.
  3. Recorta a [0, 8 m] e **interpola linealmente a 180 rayos** equiespaciados sobre el barrido completo (360°, 2° por rayo).
- **`features`:** `X = [r₀ … r₁₇₉, d_goal, θ_goal]`, donde `d_goal` es la distancia euclídea al destino y `θ_goal = wrap(atan2(dy,dx) − yaw)` es el ángulo del destino en el marco del robot, en (−π, π]. Así la entrada es **independiente de la pose absoluta**.
- **`FreeSpace`** (planificación de destinos sobre el `/map`):
  - Libre: `0 ≤ ocupación < 25`. Una celda gruesa de 0.1 m es libre solo si todos sus píxeles lo son.
  - `safe`: espacio libre erosionado con holgura 0.45 m (destinos).
  - `reach`: espacio libre erosionado 0.2 m, aproximadamente el radio del robot.
  - `set_start`: hace un *flood fill* 4-conexo en `reach` desde la celda más cercana al robot y lo interseca con `safe`. Así los destinos pueden estar **al otro lado de puertas estrechas** (antes se usaba `safe` y oficina solo tenía 698 de 4784 celdas alcanzables).
  - `sample`, `mark` (cobertura) y `score` (alineación).
- **`image_to_array`:** convierte rgb8/bgr8/rgba8/bgra8/mono8 a RGB 64×64 con `cv2.INTER_AREA`.
- **`save_npz`** (atómico) y **`scan_dir`** (reanudación).

### 5.6 `run_collection.sh`: supervisor de un mapa

Variables de entorno:

| Variable | Defecto | Uso |
|---|---|---|
| `WORLD` | `warehouse` | Nombre del mundo |
| `RENDER` | `xvfb` | Modo de render (`host`, `xvfb`) |
| `TARGET_SAMPLES` | 50000 | Muestras objetivo |
| `MAX_MINUTES` | 0 | Límite de tiempo para el mapa |
| `MAX_RESTARTS` | 20 | Reinicios máximos de la simulación |
| `IMAGES` | 0 | Guardar cámara |
| `EXTRA` | — | Argumentos adicionales para `collect_dataset.py` |
| `MAP`, `OUT`, `FINAL`, `LOGS` | — | Rutas |

Funcionamiento:

1. **Rutas.** Para `warehouse`, `OUT=data/episodes` y `FINAL=data/dataset_v1.npz`. Para el resto, `data/maps/$WORLD/episodes` y `data/maps/$WORLD/dataset.npz`. Usa `worlds/$WORLD.yaml` (mapa hueco) si existe y lee la pose de `worlds/$WORLD.spawn`.
2. **Limpieza DDS.** `clean_shm` borra `/dev/shm/fastrtps_*` y `sem.fastrtps_*` al empezar y tras cada parada de la simulación.
3. **Bucle:**
   1. Lanza la simulación en su propio grupo de procesos (`setsid`, log en `logs/sim_<t>.log`).
   2. Lanza el recolector (log en `logs/collector.log`), pasándole `--max-seconds` con el tiempo restante.
   3. Vigila ambos cada 2 s. Si la simulación muere, mata al recolector y fija el código a 3.
   4. Para la simulación: SIGINT al grupo, espera 5 s, SIGKILL y `pkill "gz sim"`.
   5. Si el código es 3, reinicia, hasta `MAX_RESTARTS`. Si la simulación muere en menos de 150 s tres veces seguidas, se rinde.
4. **Merge del mapa.** Al final ejecuta `merge_datasets.py` sobre los episodios del mapa.
5. Atrapa TERM/INT y los reenvía al recolector para un cierre limpio.

### 5.7 `run_maps.sh`: bucle de mapas

- **`MAPS`:** por defecto los 9 mapas de evaluación. `MAPS=gen` usa todos los `worlds/rand_*.sdf`.
- **`TOTAL_MINUTES`:** se reparte a partes iguales entre los mapas (`MAX_MINUTES = TOTAL/nº mapas`, mínimo 1).
- Para cada mapa llama a `run_collection.sh` y anota inicio, fin y código en `logs/maps.log`.
- Al final une **todos** los episodios de `data/maps/*/episodes/` en `${ALL:-data/dataset_mapas.npz}`.

### 5.8 `merge_datasets.py`

1. **Carga.** Carga cada `ep_*.npz` y deduce el nombre del mapa de la ruta (`data/maps/<mapa>/episodes`; si no, `warehouse`).
2. **Identificadores.** Prefija `episode_id` con el mapa (`oficina/ep_00002`) para evitar colisiones entre mapas y añade la columna `map`.
3. **Comprobaciones.** Valores finitos, longitudes coherentes y la misma anchura de `X` en todos los episodios.
4. **Unión.** Concatena las claves comunes. Si algún episodio no tiene `I`, la imagen se descarta y se informa en `dropped`.
5. **Partición:**
   - Por defecto, el **15 % de los episodios** va a validación (semilla 0).
   - Con `--val-maps m1 m2 …`, **todas las muestras de esos mapas** van a validación (generalización a mapas no vistos).
6. **Informe.** Muestras, episodios y validación por mapa, estadísticas de v y w, y porcentajes de parado, giro y marcha atrás.

### 5.9 Visualización

- **`plot_path.py`:** dibuja sobre el mapa (de `mapas/` o `worlds/`) la trayectoria coloreada por v, flechas de orientación, el inicio y el destino. Admite un episodio suelto o un dataset unido (`--map`, `--episode`).
- **`video_path.py`:** genera un MP4 (`mp4v`) con tres paneles: el mapa con la estela y el robot, la cámara (si hay `I`) y las series v(t) y w(t) con un cursor. Opciones `--fps` y `--step`.

---

## 6. Formato del dataset (`.npz`)

| Clave | Forma | Tipo | Descripción |
|---|---|---|---|
| `X` | (N, 182) | float32 | 180 distancias LiDAR [m], tope 8 m, de −π a π en el marco del LiDAR, + `d_goal` [m] + `θ_goal` [rad]. El LiDAR del TB4 está girado +90° respecto a `base_link`: índice 0 = derecha, **45 = frente**, 90 = izquierda, 135 = detrás (comprobado proyectando los rayos sobre el mapa) |
| `Y` | (N, 2) | float32 | `[v, w]`: `linear.x` [m/s] y `angular.z` [rad/s] de `/cmd_vel` |
| `I` | (N, 64, 64, 3) | uint8 | Imagen RGB (solo si se recolectó con `--images`) |
| `pose` | (N, 3) | float32 | `x, y, yaw` en `map` (AMCL). **No usar como entrada** |
| `goal` | (N, 2) | float32 | Destino en `map` |
| `stamps` | (N,) | float64 | Tiempo simulado [s] |
| `episode_id` | (N,) | str | `ep_XXXXX`; en datasets unidos, `<mapa>/ep_XXXXX` |
| `map` | (N,) | str | Mapa de origen (solo en datasets unidos) |
| `is_val` | (N,) | bool | Partición de validación (solo en datasets unidos) |
| `lidar_beams`, `lidar_max_range` | escalar | int32 / float32 | 180, 8.0 |
| `loc_score` | escalar | float32 | Alineación media del episodio (solo en `ep_*.npz`) |

---

## 7. Perturbaciones tipo DART (*Disturbances for Augmenting Robot Trajectories*)

**Motivación.** En *behavioural cloning* el experto siempre sigue la trayectoria ideal. Al desplegar el modelo, cualquier pequeño error lo lleva a estados que nunca vio, y los errores se acumulan (*covariate shift*). DART inyecta perturbaciones durante la demostración para que el dataset contenga **estados desviados etiquetados con la acción correctora del experto**.

**Implementación** (en `navigate`):

1. Como mucho una vez por segundo real, y con probabilidad `--perturb-prob`, se intenta una perturbación, hasta `--max-perturb` por episodio.
2. **Condiciones de seguridad (`can_perturb`):**
   - Destino a más de 1.5 m.
   - Rango mínimo del LiDAR mayor de 0.4 m.
   - Sector frontal (±0.6 rad, corregido con el yaw del LiDAR) libre más de 0.8 m.
3. Se **pausa la grabación** y se **cancela el goal** de `NavigateToPose` (espera hasta 5 s).
4. `perturb()` publica en `/cmd_vel` (`TwistStamped`, cada 50 ms) un arco aleatorio durante `--perturb-time` (1.5 s simulados): v ∈ [0, 0.15] m/s y |w| ∈ [0.5, 1.2] rad/s con signo aleatorio. Después envía 3 comandos de parada.
5. Se **reenvía el mismo goal**, se invalida el último `cmd` para no grabar un comando antiguo y se **reanuda la grabación**.
6. Las muestras del tramo perturbado **no se guardan**. Solo se guarda la recuperación de Nav2 desde el estado desviado.

**Evidencia (prueba en `rand_001`).** En los huecos de grabación de 1.9 s el robot se desplazó 0.09–0.23 m y giró 0.84–1.39 rad, y después Nav2 lo devolvió a la ruta y completó el episodio con éxito. Esto se ve en `logs/rand_001_ep0.png` como pequeños quiebros en la trayectoria.

**Ajuste.** Con `prob 0.4` y `max 3`, las tres perturbaciones se concentraban en los primeros ~12 s del episodio. Para la recolección larga se usó **`--perturb-prob 0.1 --max-perturb 5`**, con lo que quedan repartidas a lo largo del recorrido.

La marcha atrás ronda el 14–16 % de las muestras tanto en los mapas de evaluación (sin perturbaciones) como en los aleatorios (con perturbaciones). Es propia del MPPI (vx_min = −0.35, limitado por el smoother a −0.26), no un efecto de DART.

---

## 8. Generalización a mapas no vistos

### 8.1 Diagnóstico

1. **Poca variedad:** solo 10 mapas (warehouse + 9). La red memoriza formas concretas de los rayos en vez de reglas generales como "esquivar la pared" o "ir hacia el destino".
2. **Desplazamiento de covariables:** sin perturbaciones, la red nunca ve cómo recuperarse.
3. **Validación engañosa:** el split por episodio dentro de los mismos mapas no detecta el sobreajuste al mapa.

### 8.2 Solución aplicada

- **Mapas procedurales:** 120 mapas (`gen_maps.py --n 120 --seed 0`), 30 por familia: habitaciones, pasillos, obstáculos dispersos y laberintos.
- **DART:** perturbaciones durante la recolección (sección 7).
- **Validación por mapas no vistos:** `--val-maps` con los 9 mapas de evaluación. Se entrena solo con `rand_*` y se valida en mapas que la red nunca ha visto.

### 8.3 Recomendaciones para el entrenamiento

- Monitorizar la pérdida en mapas no vistos. Si sube mientras la de entrenamiento baja, el modelo está memorizando.
- **Aumento por espejo:** reflejar respecto al eje delantero del robot y cambiar el signo de `θ_goal` y de `w`. Duplica los datos y elimina el sesgo de giro. Como el LiDAR está girado +90° (índice 45 = frente), **no basta con invertir el orden de los rayos**, porque eso refleja respecto al eje izquierda-derecha. El espejo correcto es `r_espejo = np.roll(r[::-1], 91)`, es decir, `r_espejo[j] = r[(90 − j) mod 180]` (error < 1° por el espaciado de 2.01°).
- **Ruido** gaussiano pequeño en los rangos (σ ≈ 1–3 cm) y algún rayo suelto puesto al tope, para robustez.
- **No usar `pose` ni `goal` absolutos como entrada**; solo `X`, que ya es relativa al robot.

---

## 9. Ejecuciones y resultados

| Dataset | Mapas | Muestras | Episodios | Imágenes | Notas |
|---|---|---|---|---|---|
| `dataset_v1.npz` | warehouse | 50 526 | 109 | Sí | Primera recolección (`TARGET_SAMPLES=50000`, `IMAGES=1`) |
| `dataset_mapas.npz` | 9 mapas 2D | 217 789 | 710 | Sí | ≈ 25 000 por mapa |
| Recolección 8 h | 118 `rand_*` | 178 226 | 556 | No | `MAPS=gen TOTAL_MINUTES=480 --episodes 5 --perturb-prob 0.1 --max-perturb 5` |
| `dataset_gen_all.npz` | 127 (9 + 118) | 396 015 | 1 266 | No (se descarta al mezclar) | Merge global de `run_maps.sh` |

Muestras por mapa de evaluación en `dataset_mapas.npz`:

| Mapa | Muestras |
|---|---|
| estrecho | 20 024 |
| obstaculos | 24 501 |
| oficina | 25 323 |
| pasillo_l | 25 018 |
| pasillo_s | 24 679 |
| puerta | 24 414 |
| sala_vacia | 24 362 |
| slalom | 24 950 |
| trampa_u | 24 518 |

**Tasas de éxito (`objetivos.csv`):**

| Conjunto | Éxitos | Total | Tasa |
|---|---|---|---|
| Mapas de evaluación | 710 | 728 | 97.5 % |
| Mapas aleatorios con perturbaciones | 556 | 558 | 99.6 % |
| Warehouse | 109 | 110 | 99.1 % |

**Rendimiento.** Con `RENDER=host` (GPU NVIDIA RTX 5070 Laptop), el RTF es ≈ 1.0. Un episodio típico dura 20–60 s simulados, y el arranque de la simulación y de Nav2 lleva ~1 min. La recolección de 8 h recorrió los 120 mapas entre el 7/12 a las 17:34 y el 8/12 a las 00:46 (UTC), porque muchos mapas terminaban sus 5 episodios antes de agotar sus 4 min.

**Mapas aleatorios sin datos:**
- `rand_080` y `rand_115`: `map_server` no respondió a su `change_state` (timeout de DDS), en los 3 intentos. Se saltaron gracias a `MAX_RESTARTS=2`.

**Estadísticas de `Y`** (dataset global):

| Magnitud | Valor |
|---|---|
| v media | 0.173 m/s, rango [−0.26, 0.26] |
| w media | ≈ 0, rango [−0.93, 1.0] |
| Giro (\|w\| > 0.3) | 21.5 % |
| Marcha atrás | 15 % |
| Parado | 0 % |

Los mapas de evaluación tienen además ficheros `*.scenarios.yaml` (inicio, destino, longitud de referencia, timeout) que usa un **evaluador externo** (`./p2.sh map:=<mapa>`). No se usan para entrenar.


---

## 10. Comandos principales

Todos están detallados en `comandos.txt`. Resumen:

```bash
xhost +local:docker
docker build -t il-collector .

docker run --rm --user developer -v $PWD:/work il-collector bash -c \
  'python3 /work/pgm_to_world.py /work/mapas/*.yaml'

docker run -d --name il_gen --user developer --shm-size=2g --gpus all --device /dev/dri \
  --env DISPLAY=$DISPLAY --env QT_X11_NO_MITSHM=1 --env NVIDIA_DRIVER_CAPABILITIES=all \
  --env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia \
  --volume /tmp/.X11-unix:/tmp/.X11-unix:rw -v $PWD:/work \
  -e RENDER=host -e IMAGES=0 -e MAPS=gen -e TOTAL_MINUTES=480 -e MAX_RESTARTS=2 \
  -e EXTRA="--episodes 5 --perturb-prob 0.1 --max-perturb 5" \
  -e ALL=/work/data/dataset_gen_all.npz \
  il-collector bash -c 'cd /work && python3 gen_maps.py --n 120 --seed 0 \
    && python3 pgm_to_world.py mapas_gen/rand_*.yaml && bash run_maps.sh'

python3 merge_datasets.py data/maps/*/episodes/ep_*.npz --output data/dataset_gen.npz \
  --val-maps sala_vacia puerta estrecho slalom obstaculos trampa_u pasillo_l pasillo_s oficina

docker run --rm --user developer -v $PWD:/work il-collector bash -c \
  'cd /work && python3 plot_path.py data/maps/oficina/episodes/ep_00002.npz'
docker run --rm --user developer -v $PWD:/work il-collector bash -c \
  'cd /work && python3 video_path.py data/maps/oficina/episodes/ep_00002.npz'
```

Seguimiento: `tail -f logs/maps.log`, `tail -f logs/collector.log`, `docker logs -f il_gen`, `docker stop il_gen`.

