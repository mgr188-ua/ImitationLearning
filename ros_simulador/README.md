# Práctica 2: navegación por imitación con TurtleBot 4

Un modelo aprendido por imitación (`ros2_ws/src/p2_imitation/models/policy.pt`) lleva un TurtleBot 4 de un origen a una meta usando solo el LiDAR y la posición relativa de la meta, sin Nav2.

```bash
./p2.sh                                   # 2D, mapa warehouse, en pantalla
./p2.sh map:=obstaculos scenario:=random  # 2D, 5 recorridos aleatorios
./p2.sh sim:=3d                            # Gazebo + RViz
```

Cada ejecución muestra la simulación en RViz (y Gazebo en 3D) y, al terminar los escenarios, se cierra sola e imprime el resumen (éxitos/fallos) en la terminal.

## Requisitos

- **Linux (Ubuntu) o Windows con WSL2**, y **Docker**.
- **La imagen Docker del curso** `robotica_inteligente_grado:latest` (ROS 2 Jazzy, Gazebo Harmonic, TurtleBot 4). Si tiene otro nombre: `BASE_IMAGE=nombre:tag ./p2.sh ...`.
- **Un display X** (WSLg en Windows; en Linux nativo `p2.sh` ejecuta `xhost +local:`).
- **Internet la primera vez**: construye la imagen de la práctica (añade `torch` CPU) y descarga los modelos del mundo de Gazebo (~50 MB, solo para el 3D).

No hace falta GPU: Gazebo y RViz usan renderizado por software.

## Primera ejecución

```bash
cd Entrega_practica_final_RI
chmod +x p2.sh
./p2.sh --list                            # construye la imagen, compila y lista mapas
./p2.sh map:=obstaculos scenario:=random  # demo 2D
```

Cada `./p2.sh` compila el workspace (`colcon build`, unos segundos) y lanza. La imagen y los modelos de Gazebo solo se preparan una vez.

## Estructura

```text
Entrega_practica_final_RI/
├── p2.sh                      lanzador único (se ejecuta en el host)
├── docker/Dockerfile          imagen de la práctica = imagen del curso + torch
└── ros2_ws/src/
    ├── p2_imitation/          inferencia y control
    │   ├── p2_imitation/
    │   │   ├── policy_node.py  scan + TF + meta → observación → modelo → /cmd_vel
    │   │   ├── observation.py  preprocesado (idéntico al del dataset)
    │   │   └── policies.py     carga del modelo TorchScript + respaldo reactivo
    │   ├── config/policy.yaml  parámetros del nodo
    │   ├── launch/policy.launch.py   Gazebo + localización (AMCL) + policy_node
    │   └── models/policy.pt    modelo entrenado
    └── p2_sim/                 simulador 2D y evaluación
        ├── launch/p2.launch.py punto de entrada de ./p2.sh
        ├── p2_sim/
        │   ├── sim2d_node.py    simulador 2D con la misma interfaz que Gazebo
        │   ├── evaluator_node.py escenarios, resultados y marcadores de RViz
        │   ├── maptools.py      mapas, LiDAR simulado, caminos y escenarios
        │   └── list_maps.py     ./p2.sh --list
        ├── rviz/p2.rviz.template
        └── maps/                mapas de prueba y escenarios
```

## Argumentos (`nombre:=valor`)

| Argumento | Por defecto | Para qué sirve |
|---|---|---|
| `sim` | `2d` | `2d` (rápido) o `3d` (Gazebo). |
| `map` | `warehouse` | Mapa de `p2_sim/maps`, mapa base (`warehouse`, `depot`, `maze`) o ruta a un `.yaml` (solo 2D). |
| `maps_dir` | `p2_sim/maps` | Otra carpeta de mapas, dentro de `ros2_ws`. |
| `scenario` | `all` | `all`, un nombre, un índice, una lista o `random`. |
| `random_runs` | `5` | Con `scenario:=random`, cuántos recorridos (en 3D siempre 1). |
| `seed` | nueva | Semilla del modo aleatorio (se muestra para repetir la tanda). |
| `timeout` | según el camino | Tiempo límite por recorrido, en segundos simulados. |
| `start`, `goal` | — | Origen y meta a mano: `start:=x,y,yaw goal:=x,y`. |
| `speed` | `3` | Solo 2D: veces más rápido que el tiempo real. |
| `policy_type` | `auto` | `auto`, `torchscript` o `reactive` (controlador simple sin modelo). |
| `model_path` | `models/policy.pt` | Otro modelo, por ruta. |
| `rviz` | `true` | Abrir RViz o no. |

`./p2.sh --list` lista mapas y escenarios; `./p2.sh --shell` abre una shell en el contenedor; `./p2.sh --build-image` reconstruye la imagen.

## Qué se ve

En RViz: el mapa, el LiDAR (naranja), el robot (amarillo con flecha), el inicio (verde), la meta (rojo con su círculo de tolerancia) y el recorrido (azul). Cada recorrido se evalúa y el resultado sale en la terminal.

Resultados posibles: `exito`, `colision`, `atascado`, `parado_cerca`, `tiempo_agotado`. Un recorrido bloqueado se corta solo (por atasco o por tiempo límite).

## Cómo funciona

- **`policy_node`** construye cada 0,1 s la observación (180 distancias del LiDAR + distancia y ángulo a la meta), ejecuta el modelo y publica `[v, w]` en `/cmd_vel`, con límites de velocidad y paradas de seguridad.
- **2D:** `sim2d_node` simula el robot y un LiDAR equivalente al del TurtleBot 4, y publica los mismos *topics* que Gazebo, así que `policy_node` corre igual sin cambios.
- **3D:** `policy.launch.py` arranca Gazebo, la localización (AMCL), la salida de la base de carga y `policy_node`. No se usa Nav2.
- **`evaluator_node`** coloca el robot en cada origen, envía la meta, decide el resultado y lo dibuja en RViz.

## Problemas frecuentes

- **"no existe la imagen base":** carga la imagen del curso o indica su nombre con `BASE_IMAGE=...`.
- **No se abre ninguna ventana:** comprueba `DISPLAY` y, en Linux nativo, `xhost +local:`.
- **El 3D va lento:** Gazebo usa renderizado por software; es normal.
