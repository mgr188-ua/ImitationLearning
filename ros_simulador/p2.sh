#!/usr/bin/env bash
# =============================================================================
# p2.sh - Lanzador unico de la practica 2 (navegacion por imitacion, TurtleBot 4)
# =============================================================================
#   ./p2.sh [arg:=valor ...]   lanza la simulacion (argumentos en README.md)
#   ./p2.sh --list             lista los mapas y sus escenarios
#   ./p2.sh --help             muestra todos los argumentos del launch
#   ./p2.sh --shell            abre una shell en el contenedor con todo compilado
#   ./p2.sh --build-image      (re)construye la imagen Docker de la practica
#
# Ejemplos:
#   ./p2.sh                                       2D, mapa warehouse, en directo
#   ./p2.sh map:=oficina                          2D, mapa propio, en directo
#   ./p2.sh map:=oficina scenario:=random         2D, 5 recorridos aleatorios
#   ./p2.sh map:=oficina scenario:=random         2D, 5 recorridos aleatorios
#   ./p2.sh sim:=3d                               Gazebo + RViz en pantalla
#
# Lo que hace:
#   1. La primera vez construye la imagen ri_practica2 a partir de la imagen del
#      curso (BASE_IMAGE) anadiendo torch (CPU) (docker/Dockerfile).
#   2. Arranca un contenedor con el workspace ros2_ws/ montado y acceso al display X.
#   3. Compila el workspace (colcon build --symlink-install) y lanza
#      ros2 launch p2_sim p2.launch.py con los argumentos dados.
#
# Variables de entorno opcionales:
#   BASE_IMAGE   imagen del curso (por defecto robotica_inteligente_grado:latest)
#   IMAGE        nombre de la imagen de la practica (por defecto ri_practica2:latest)
#   P2_PERMITIR_VARIAS=1  permite lanzar con otra simulacion en marcha (no recomendado)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE="${BASE_IMAGE:-robotica_inteligente_grado:latest}"
IMAGE="${IMAGE:-ri_practica2:latest}"
WS_HOST="$HERE/ros2_ws"
WS="/home/developer/ros2_ws"
GZ_CACHE="$HERE/.gz-cache"   # modelos de Gazebo Fuel (warehouse ~50 MB), se descargan una vez

die() { echo "p2.sh: $*" >&2; exit 1; }
command -v docker >/dev/null || die "docker no esta instalado o no esta en el PATH"

# --------------------------------------------------------------- imagen Docker
build_image() {
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 \
    || die "no existe la imagen base $BASE_IMAGE (la del curso). Cargala o indica otra con BASE_IMAGE=..."
  echo "p2.sh: construyendo $IMAGE desde $BASE_IMAGE (solo la primera vez, ~2 min, necesita internet)..."
  docker build -t "$IMAGE" --build-arg BASE_IMAGE="$BASE_IMAGE" "$HERE/docker"
}
if [ "${1:-}" = "--build-image" ]; then
  build_image
  exit 0
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || build_image

# ------------------------------------------- una sola simulacion a la vez
# Dos contenedores en la misma red Docker se descubren por DDS y comparten /clock,
# TF y /goal_pose: dos simulaciones a la vez se estropean entre si.
case "${1:-}" in --list|-h|--help) ;; *)
  if [ "${P2_PERMITIR_VARIAS:-0}" != 1 ]; then
    running=$(docker ps --filter "ancestor=$IMAGE" --format '{{.Names}}' | tr '\n' ' ')
    if [ -n "$running" ]; then
      echo "p2.sh: ya hay una simulacion de la practica en marcha: $running" >&2
      echo "       cierrala antes (Ctrl+C en su terminal o: docker stop $running)." >&2
      exit 1
    fi
  fi ;;
esac

# --------------------------------------------------------------- contenedor
mkdir -p "$GZ_CACHE"
run_args=(--rm --shm-size=2g
  -e DISPLAY="${DISPLAY:-:0}" -e QT_X11_NO_MITSHM=1
  -e TURTLEBOT4_MODEL=standard -e GZ_VERSION=harmonic
  -v /tmp/.X11-unix:/tmp/.X11-unix
  -v "$WS_HOST:$WS" -v "$GZ_CACHE:/home/developer/.gz"
  -w "$WS")
if [ -t 0 ] && [ -t 1 ]; then run_args+=(-it); else run_args+=(-i); fi

# El usuario del contenedor (developer) tiene UID 1000. Con otro UID en el host se
# ejecuta con el UID del host para poder escribir en ros2_ws/ (build, evidencias).
if [ "$(id -u)" != 1000 ]; then
  mkdir -p "$WS_HOST/.home"
  run_args+=(--user "$(id -u):$(id -g)" -e HOME="$WS/.home" -e ROS_LOG_DIR="$WS/log/ros"
             -v "$GZ_CACHE:$WS/.home/.gz")
fi

# Linux nativo: permitir que el contenedor use el servidor X (en WSLg no hace falta).
if [ ! -d /mnt/wslg ] && command -v xhost >/dev/null && [ -n "${DISPLAY:-}" ]; then
  xhost +local: >/dev/null 2>&1 || true
fi

# --------------------------------------------------------------- orden a ejecutar
PREPARE="ulimit -c 0
source /opt/ros/jazzy/setup.bash
cd $WS
if ! colcon build --symlink-install > /tmp/p2_build.log 2>&1; then
  cat /tmp/p2_build.log; exit 1
fi
source install/setup.bash"

case "${1:-}" in
  --list)    CMD="$PREPARE
ros2 run p2_sim list_maps ${2:-}" ;;
  -h|--help) CMD="$PREPARE
ros2 launch p2_sim p2.launch.py --show-args" ;;
  --shell)   CMD="$PREPARE
echo 'Entorno listo. Ejemplo: ros2 launch p2_sim p2.launch.py map:=oficina'
exec bash -i" ;;
  *)         ARGS=""
             [ $# -gt 0 ] && ARGS=$(printf '%q ' "$@")
             CMD="$PREPARE
exec ros2 launch p2_sim p2.launch.py $ARGS" ;;
esac

exec docker run "${run_args[@]}" "$IMAGE" bash -c "$CMD"
