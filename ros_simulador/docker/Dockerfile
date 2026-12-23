# Imagen de ejecucion de la practica 2: la imagen del curso
# (ROS 2 Jazzy, Gazebo Harmonic, TurtleBot 4) mas torch (CPU) para cargar el modelo
# TorchScript ros2_ws/src/p2_imitation/models/policy.pt.
# p2.sh la construye automaticamente la primera vez (necesita conexion a internet).
ARG BASE_IMAGE=robotica_inteligente_grado:latest
FROM ${BASE_IMAGE}

USER root
# torch se instala sin dependencias automaticas: pip sustituiria el setuptools del
# sistema (el que usa colcon) por uno nuevo. Se anaden a mano las que torch necesita.
RUN python3 -m pip install --no-cache-dir --break-system-packages --no-deps \
        --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && python3 -m pip install --no-cache-dir --break-system-packages \
        filelock 'typing-extensions>=4.10' 'sympy>=1.13.3' 'networkx>=2.5.1' jinja2 fsspec

USER developer
WORKDIR /home/developer/ros2_ws
