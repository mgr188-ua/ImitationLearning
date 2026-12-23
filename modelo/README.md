# Práctica II de Robótica Inteligente

Entrenamos una política para TurtleBot 4 mediante aprendizaje por imitación.
La red recibe un escaneo LiDAR 2D y la meta relativa y aprende a aproximar las
velocidades que Nav2 aplicó durante los recorridos registrados.

## Archivos de la última ejecución

- `policy.pt` es el modelo TorchScript para ROS 2.
- `dataset_gen_all.npz` contiene las 396.015 muestras y la división por episodios.
- `entrenamiento_imitacion_lidar.ipynb` contiene el flujo de entrenamiento.
- `resultados_entrenamiento/` conserva el checkpoint, el manifiesto, las métricas
  y las gráficas del modelo entregado. Las comparaciones guardadas en el JSON
  pertenecen a esa ejecución.

Para repetir el entrenamiento, abre el notebook en Jupyter o VS Code desde esta
carpeta y ejecuta todas las celdas con Python, PyTorch, NumPy y Matplotlib.
Cada ejecución crea su propia carpeta en `reentrenamientos/`.

## Guion para defender el código

1. **Datos.** Cada observación contiene 180 distancias LiDAR, la distancia a la
   meta y el ángulo relativo. La etiqueta es la acción de Nav2: velocidad lineal
   en m/s y angular en rad/s. Se separan episodios completos para evitar que
   observaciones consecutivas de un mismo recorrido aparezcan en ambos conjuntos.
2. **Modelo.** La CNN 1D identifica patrones entre rayos contiguos. La segunda
   rama codifica la meta con su distancia, seno y coseno para evitar el salto
   entre −π y π. La red concatena ambas representaciones y predice dos velocidades.
3. **Entrenamiento.** AdamW ajusta la red desde cero. Smooth L1 se calcula con las
   velocidades divididas por sus escalas para que sus unidades no determinen el
   peso relativo de cada error. Se guarda la época con menor pérdida de validación.
4. **Resultado.** La mejor época fue la 5 de 17. El MAE fue 0,02413 m/s en
   velocidad lineal y 0,09715 rad/s en velocidad angular. La validación mide la
   imitación en recorridos grabados y utiliza mapas que también están presentes
   en entrenamiento. Queda por medir éxito, colisiones y tiempo en Gazebo.
5. **Exportación.** TorchScript incorpora las transformaciones y los pesos. ROS 2
   entrega un tensor float32 de forma (1, 182) y recibe (1, 2). Se configura
   `normalize:=false` porque la red ya transforma la entrada.
