# Navegación por imitación con TurtleBot 4

[Repositorio en GitHub](https://github.com/mgr188-ua/ImitationLearning)

El experimento evalúa una política entrenada por imitación de Nav2. A partir del LiDAR y de la posición relativa de la meta, la red predice las velocidades lineal y angular del robot. La evaluación recorre todos los escenarios predefinidos del mapa `warehouse` en el simulador 2D de ROS 2.

## 1. Preparar el contenedor

En Ubuntu o WSL2, necesitas Docker en marcha, Git con Git LFS y la imagen del curso `robotica_inteligente_grado:latest` disponible en Docker. La primera construcción requiere conexión a Internet para instalar PyTorch. No hace falta GPU.

Desde una terminal Bash del equipo anfitrión, ejecuta lo siguiente. Si ya tienes el repositorio, empieza en su raíz y ejecuta solo la última línea.

```bash
git clone https://github.com/mgr188-ua/ImitationLearning.git
cd ImitationLearning
bash ros_simulador/p2.sh --shell
```

El lanzador prepara la imagen, monta el directorio `ros2_ws`, compila los paquetes con `colcon` y abre una terminal dentro del contenedor.

## 2. Ejecutar el experimento completo con un único comando

En la terminal **dentro del contenedor**, ejecuta esta línea desde `/home/developer/ros2_ws`:

```bash
source install/setup.bash && ros2 launch p2_sim p2.launch.py sim:=2d map:=warehouse scenario:=all policy_type:=torchscript rviz:=false
```

El comando carga el modelo entregado en `src/p2_imitation/models/policy.pt`, inicia el simulador y evalúa cada recorrido sin intervención manual. Para ver los recorridos en RViz, cambia `rviz:=false` por `rviz:=true` con un servidor X o WSLg disponible.

## 3. Comprobar los resultados

La terminal muestra el resultado de cada recorrido y, al terminar, el resumen de éxitos y fallos. Los posibles resultados son `exito`, `colision`, `atascado`, `parado_cerca` y `tiempo_agotado`. La simulación se cierra automáticamente. Escribe `exit` para salir del contenedor.

## Datos y entrenamiento

La evaluación utiliza el modelo ya entrenado. La generación de datos y el entrenamiento se realizan por separado y no forman parte del comando anterior.

- [Generación del dataset](il_dataset/README.md)
- [Entrenamiento y métricas del modelo](modelo/README.md)
- [Otros mapas, escenarios y simulación 3D](ros_simulador/README.md)
