# Aprendizaje profundo con Python, Keras y TensorFlow

### Un libro práctico en cuadernos Jupyter: de la neurona a las redes convolucionales y recurrentes

Este repositorio es un **libro completo de aprendizaje profundo** (*deep learning*) en español, escrito como una serie de 12 cuadernos de Jupyter. Es la continuación del libro de aprendizaje automático ([ML_Py_Libro](https://github.com/gttealainctorw/ML_Py_Libro)). Cada capítulo combina:

* **teoría con intuición y matemáticas**: la analogía del **antro y sus porteros** (capas, neuronas y una decisión final) acompaña todo el libro, junto a las derivaciones formales (retropropagación, inicialización, entropía cruzada, optimizadores, LSTM…);
* **cálculos a mano verificados**: el ejemplo 3-2-3-4 del curso y un paso de entrenamiento de Keras, reproducidos con NumPy y comprobados con diferenciación automática;
* **código ejecutable** con Keras 3 y TensorFlow, con todas las salidas ya incluidas;
* **experimentos que muestran los fenómenos**: gradientes que se desvanecen, neuronas ReLU muertas, sobreajuste, efecto de la inicialización, la *batch normalization* o el aumento de datos;
* **casos de estudio con datos reales** (gasto de clientes, autos, enfermedad cardiaca, abandono de clientes, vidrios forenses, vinos, dígitos, pasajeros de avión, noticias), siempre comparados con líneas base y modelos clásicos;
* un **resumen** y **ejercicios con respuestas sugeridas** al final de cada capítulo.

Está organizado al estilo de un libro de texto y es el segundo de una serie de tres:

1. [ML_Py_Libro](https://github.com/gttealainctorw/ML_Py_Libro): aprendizaje automático con scikit-learn.
2. **DL_Py_Libro** (este): aprendizaje profundo con Keras y TensorFlow.
3. [LLM_Py_Libro](https://github.com/gttealainctorw/LLM_Py_Libro): modelos de lenguaje y Transformers, hasta un mini-GPT entrenado desde cero.

El capítulo 12 termina donde empieza el tercer libro: el paso de las redes recurrentes a los Transformers.

## Índice

| # | Capítulo | Contenido principal |
|---|---|---|
| 1 | [¿Qué es el aprendizaje profundo?](C01_Que_es_el_aprendizaje_profundo.ipynb) | IA, ML y DL; historia; aprendizaje de representaciones; tensores y `GradientTape`; primera red |
| 2 | [Arquitectura de una red neuronal](C02_Arquitectura_de_una_red_neuronal.ipynb) | La neurona como portero, capas, conteo de parámetros, XOR, regiones lineales de ReLU, APIs secuencial, funcional y de subclases |
| 3 | [El modelo matemático y la retropropagación](C03_Modelo_matematico_y_retropropagacion.ipynb) | Notación matricial, propagación hacia adelante y hacia atrás con ejemplos numéricos completos, grafos computacionales, lotes y mini-lotes, un paso de Keras reproducido a mano |
| 4 | [Funciones de activación e inicialización](C04_Funciones_de_activacion_e_inicializacion.ipynb) | Sigmoide, tanh, ReLU, ELU, SELU, GELU, Swish, softmax; gradientes que se desvanecen y explotan; neuronas muertas; geometría por tramos; Glorot y He |
| 5 | [Funciones de pérdida](C05_Funciones_de_perdida.ipynb) | MSE, MAE, Huber, cuantílica; entropía cruzada y máxima verosimilitud; `from_logits`; pérdidas ponderadas y personalizadas |
| 6 | [Entrenamiento, validación y optimizadores](C06_Entrenamiento_validacion_y_optimizacion.ipynb) | Curvas de aprendizaje, validación cruzada, SGD, momento, Nesterov, AdaGrad, RMSProp, Adam, AdamW, prueba de rango de la tasa, programaciones, tamaño del lote, *callbacks* |
| 7 | [Redes para regresión y regularización](C07_Redes_para_regresion_y_regularizacion.ipynb) | API funcional con preprocesamiento integrado, L2, *dropout*, parada temprana, *Monte Carlo dropout*, guardar y cargar modelos |
| 8 | [Clasificación binaria](C08_Clasificacion_binaria.ipynb) | Faltantes disfrazados, métricas, ROC y PR, elección del umbral por costos, calibración, desbalance (sesgo inicial y pesos por clase) |
| 9 | [Clasificación multiclase](C09_Clasificacion_multiclase.ipynb) | Softmax, métricas macro y ponderadas, top-$k$, validación cruzada con pocos datos, suavizado de etiquetas, representaciones internas |
| 10 | [Criterios de diseño](C10_Criterios_de_diseno.ipynb) | De la decisión a la arquitectura, presupuesto de parámetros, *batch normalization*, curvas por tamaño de muestra, búsqueda aleatoria, importancia por permutación, lista de verificación |
| 11 | [Redes convolucionales](C11_Redes_convolucionales.ipynb) | Convolución a mano, filtros, relleno, paso, campo receptivo, *pooling*, CNN en Keras, mapas de activación, aumento de datos, bloques residuales, transferencia con tus propias imágenes |
| 12 | [Redes recurrentes](C12_Redes_recurrentes.ipynb) | RNN a mano, BPTT, LSTM y GRU, experimento de memoria, pronóstico de series, clasificación de texto con *embeddings*, hacia los Transformers |

### Rutas de lectura sugeridas

* **Curso completo**: capítulos 1 a 12 en orden.
* **Fundamentos teóricos**: 2, 3, 4, 5, 6.
* **Práctico, para empezar a construir modelos ya**: 1, 6, 7, 8, 10 y luego 11 o 12 según tus datos.

## Cómo usar el libro

1. Instala Python 3.10 o posterior y las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

2. Abre los cuadernos con Jupyter (o VS Code, o Google Colab subiendo la carpeta completa con `data/`):

   ```bash
   jupyter lab
   ```

3. Los cuadernos ya incluyen sus salidas, así que puedes leerlos sin ejecutarlos. Para practicar, ejecútalos de arriba abajo (**Kernel → Restart & Run All**), modifica los ejemplos y resuelve los ejercicios antes de abrir las respuestas.

Todos los ejemplos funcionan en una CPU normal y usan semillas fijas (`keras.utils.set_random_seed`). Aun así, el entrenamiento de redes no es exactamente reproducible entre sistemas operativos, versiones de TensorFlow o procesadores: es normal que tus números difieran ligeramente de los impresos. Los capítulos más largos (6, 7, 10, 11 y 12) tardan varios minutos en una CPU; en una GPU o en Colab son mucho más rápidos.

## Estructura del repositorio

```
DL_Py_Libro/
├── C01_...ipynb … C12_...ipynb   ← los capítulos (cuadernos con salidas)
├── fuentes/                       ← los capítulos en Markdown (fuente editable)
├── herramientas/construir.py      ← convierte las fuentes en cuadernos y los ejecuta
├── data/                          ← conjuntos de datos usados en el libro
└── requirements.txt
```

### Editar o reconstruir los capítulos

Los cuadernos se **generan** a partir de los archivos de `fuentes/`: el texto Markdown se convierte en celdas de texto y cada bloque ` ```python ` en una celda de código (los bloques sin el indicador `python`, como la plantilla de aprendizaje por transferencia del capítulo 11, se muestran como texto y no se ejecutan). Para modificar un capítulo, edita su fuente y reconstruye:

```bash
python herramientas/construir.py                  # regenera todos los cuadernos (sin ejecutar)
python herramientas/construir.py --ejecutar       # regenera y ejecuta todos (guarda las salidas)
python herramientas/construir.py C07 --ejecutar   # solo el capítulo 7
```

Algunos capítulos guardan archivos en la carpeta raíz como ejemplo: `mejor_modelo_mpg.keras` (capítulo 6) y `modelo_mpg.keras` (capítulo 7).

## Conjuntos de datos

| Archivo | Descripción | Capítulos |
|---|---|---|
| `clientes.csv`, `clientes_nuevos.csv` | 570 visitas a un antro: perfil del cliente, consumo y gasto total | 1, 2, 3, 7 |
| `mpg.csv`, `mpg_nuevos.csv` | 398 autos (1970–1982): características y rendimiento de combustible | 6, 7 |
| `heart.csv`, `heart_nuevos.csv` | 868 pacientes: variables clínicas y diagnóstico de enfermedad cardiaca | 8 |
| `telco.csv`, `telco_nuevos.csv` | 6 932 clientes de telefonía y si abandonaron el servicio | 8, 10 |
| `vinos.csv`, `vinos_nuevos.csv` | 158 vinos de tres cultivares: análisis químico | 9 |
| `glass.csv`, `glass_nuevos.csv` | 204 fragmentos de vidrio de seis tipos: composición química | 9 |
| `cancer.csv`, `cancer_nuevos.csv` | Tumores de mama: 30 medidas y diagnóstico (para ejercicios adicionales) | — |
| `series/passengers.zip` | Pasajeros mensuales de una aerolínea, 1949–1959 | 12 |
| `textos/ag_news.zip` | 127 600 noticias en inglés de cuatro categorías | 12 |
| (`load_digits`, `load_sample_image` de scikit-learn) | Dígitos de 8×8 píxeles; una fotografía de ejemplo | 4, 6, 9, 10, 11 |
| (`make_circles`, `make_moons` de scikit-learn) | Datos sintéticos: círculos concéntricos y lunas | 1, 4 |

Los archivos `*_nuevos.csv` simulan datos que llegan después del entrenamiento, para practicar la predicción con un modelo ya entrenado.

## Requisitos

* Python ≥ 3.10
* TensorFlow ≥ 2.16 con Keras 3 (los cuadernos se verificaron con TensorFlow 2.22, Keras 3.16, scikit-learn 1.9, pandas 3.1, NumPy 2.5 y Matplotlib 3.11)
* Ver `requirements.txt`.
