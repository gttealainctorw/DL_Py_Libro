# Capítulo 1. ¿Qué es el aprendizaje profundo?

En 2012, una red neuronal llamada AlexNet ganó la competencia de reconocimiento de imágenes ImageNet con un margen tan grande —su tasa de error fue de 15.3%, contra 26.2% del segundo lugar— que en pocos meses toda la comunidad de visión por computadora cambió de rumbo. Diez años después, redes neuronales con miles de millones de parámetros conversan, traducen, programan, generan imágenes a partir de descripciones y ayudan a descubrir la estructura de las proteínas. Ese conjunto de técnicas se llama **aprendizaje profundo** (*deep learning*).

Este libro es la continuación del libro de **aprendizaje automático con scikit-learn**. Allí terminamos con el perceptrón multicapa; aquí lo convertiremos en el centro de todo: entenderemos con detalle sus matemáticas, aprenderemos a entrenarlo bien con **Keras** y **TensorFlow**, y lo extenderemos a imágenes (redes convolucionales) y secuencias (redes recurrentes).

En este capítulo:

* situaremos el aprendizaje profundo dentro de la inteligencia artificial y repasaremos su historia;
* entenderemos qué significa **aprender representaciones** y por qué la profundidad importa;
* compararemos el aprendizaje automático clásico con el profundo y veremos cuándo conviene cada uno;
* conoceremos el ecosistema (TensorFlow, Keras, PyTorch) y los **tensores**;
* y entrenaremos nuestra primera red con Keras para predecir el gasto de los clientes de un antro.

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"        # oculta mensajes informativos de TensorFlow

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
tf.get_logger().setLevel("ERROR")

keras.utils.set_random_seed(42)                 # fija las semillas de Python, NumPy y TensorFlow
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
```

## 1.1 Inteligencia artificial, aprendizaje automático y aprendizaje profundo

Los tres términos suelen usarse como sinónimos, pero son conjuntos anidados:

* **Inteligencia artificial** (IA): el esfuerzo por automatizar tareas que normalmente requieren inteligencia humana. Nació formalmente en 1956 (conferencia de Dartmouth). Durante décadas dominó la **IA simbólica**: programas con reglas escritas a mano por expertos (los "sistemas expertos" de los años ochenta).
* **Aprendizaje automático** (ML): en lugar de programar las reglas, se le dan al sistema **ejemplos** (datos y respuestas) y **aprende** las reglas. Es un cambio de paradigma: la programación clásica toma reglas y datos y produce respuestas; el aprendizaje automático toma datos y respuestas y produce reglas.
* **Aprendizaje profundo** (DL): un subcampo del aprendizaje automático que aprende **representaciones sucesivas** de los datos mediante modelos con muchas **capas**: las redes neuronales profundas.

```python
fig, eje = plt.subplots(figsize=(7, 5))
for radio, color, texto in [(2.4, "#cfe2f3", "Inteligencia artificial"), (1.65, "#9fc5e8", "Aprendizaje automático"),
                            (0.85, "#3d85c6", "Aprendizaje\nprofundo")]:
    centro_y = -2.4 + radio
    eje.add_patch(plt.Circle((0, centro_y), radio, color=color, ec="k"))
    y_texto = centro_y if radio < 1 else -2.4 + 2 * radio - 0.35
    eje.text(0, y_texto, texto, ha="center", va="center", fontsize=13, weight="bold", color="w" if radio < 1 else "k")
eje.set_xlim(-2.6, 2.6); eje.set_ylim(-2.6, 2.6); eje.set_aspect("equal"); eje.axis("off")
plt.title("Tres conjuntos anidados"); plt.show()
```

## 1.2 Una breve historia

La historia de las redes neuronales es una historia de entusiasmos, decepciones y regresos triunfales.

| Año | Hito |
|---|---|
| 1943 | McCulloch y Pitts proponen la neurona artificial binaria |
| 1957 | Rosenblatt construye el **perceptrón**, que aprende de ejemplos |
| 1969 | Minsky y Papert muestran que un perceptrón no puede resolver XOR: comienza el primer "invierno" de las redes |
| 1986 | Rumelhart, Hinton y Williams popularizan la **retropropagación**: se pueden entrenar redes multicapa |
| 1989–1998 | LeCun entrena redes **convolucionales** (LeNet) para leer códigos postales y cheques |
| 1997 | Hochreiter y Schmidhuber inventan la **LSTM** |
| 1990s–2000s | Las SVM y los ensambles dominan; las redes caen en desuso (segundo invierno) |
| 2006 | Hinton et al. entrenan redes profundas capa por capa: renace el término *deep learning* |
| 2012 | **AlexNet** gana ImageNet usando GPU, ReLU y *dropout* |
| 2014 | Redes generativas adversarias (GAN); modelos *seq2seq* para traducción |
| 2015 | Redes residuales (ResNet) de más de 100 capas; normalización por lotes |
| 2016 | AlphaGo vence al campeón mundial de Go |
| 2017 | El **Transformer** ("Attention is all you need") |
| 2018–hoy | Modelos de lenguaje preentrenados (BERT, GPT…), modelos de difusión, modelos multimodales |

### ¿Por qué ahora?

Las ideas centrales (retropropagación, convoluciones, LSTM) existían desde los ochenta y noventa. Lo que cambió fueron tres cosas:

1. **Datos**: internet, los teléfonos y los sensores produjeron conjuntos de datos enormes y etiquetados (ImageNet: 14 millones de imágenes).
2. **Cómputo**: las **GPU**, diseñadas para videojuegos, resultaron ideales para las multiplicaciones de matrices de las redes; luego llegaron las TPU y otros aceleradores.
3. **Algoritmos**: pequeños avances acumulados que hicieron posible entrenar redes profundas: la activación **ReLU**, mejores **inicializaciones**, el ***dropout***, la **normalización por lotes**, optimizadores como **Adam** y las **conexiones residuales**. Los estudiaremos a lo largo del libro.

## 1.3 Aprender representaciones

¿Qué hace una red profunda, en esencia? Transforma los datos de entrada en una serie de **representaciones** sucesivas, cada vez más útiles para la tarea. Cada **capa** es una transformación; la palabra "profundo" se refiere simplemente a que hay **muchas capas** de representaciones.

En un clasificador de imágenes, por ejemplo:

* las primeras capas detectan **bordes** y cambios de color;
* las capas intermedias combinan bordes en **texturas**, esquinas y formas simples;
* las capas profundas combinan formas en **partes de objetos** (ojos, ruedas) y luego en **objetos** completos.

Nadie programa esos detectores: la red los **descubre** al minimizar su error en los datos de entrenamiento. Esta es la gran diferencia con el aprendizaje automático clásico, donde un experto diseña a mano las características (*feature engineering*).

Veamos un ejemplo mínimo de qué significa "encontrar una buena representación". Los puntos de la izquierda (dos espirales entrelazadas) no se pueden separar con una recta. Una red pequeña aprende una transformación del plano en la que las clases quedan casi linealmente separables en su última capa oculta:

```python
from sklearn.datasets import make_circles

X_c, y_c = make_circles(n_samples=1000, noise=0.08, factor=0.45, random_state=0)
red = keras.Sequential([
    keras.layers.Input(shape=(2,)),
    keras.layers.Dense(16, activation="tanh"),
    keras.layers.Dense(2, activation="tanh", name="representacion"),   # una capa de 2 neuronas para poder dibujarla
    keras.layers.Dense(1, activation="sigmoid"),
])
red.compile(optimizer=keras.optimizers.Adam(0.02), loss="binary_crossentropy", metrics=["accuracy"])
red.fit(X_c, y_c, epochs=60, batch_size=32, verbose=0)

extractor = keras.Model(red.inputs, red.get_layer("representacion").output)
Z_c = extractor.predict(X_c, verbose=0)

fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8))
ejes[0].scatter(*X_c.T, c=y_c, cmap="coolwarm", s=8); ejes[0].set_title("Espacio original: no separable con una recta")
ejes[1].scatter(*Z_c.T, c=y_c, cmap="coolwarm", s=8); ejes[1].set_title("Representación aprendida (última capa oculta)")
plt.tight_layout(); plt.show()
print(f"Exactitud de la red: {red.evaluate(X_c, y_c, verbose=0)[1]:.3f}")
```

La red **deformó el plano** hasta que el círculo interior quedó en una región y el anillo exterior en otra. Ese es, a escala diminuta, el truco de todo el aprendizaje profundo: aprender transformaciones geométricas de los datos que vuelvan sencilla la tarea final.

## 1.4 Aprendizaje automático clásico frente a profundo

| | Aprendizaje automático clásico | Aprendizaje profundo |
|---|---|---|
| Modelos típicos | Regresión lineal y logística, árboles, SVM, KNN, ensambles | Redes neuronales con muchas capas |
| Características | Diseñadas a mano por expertos | Aprendidas automáticamente |
| Datos necesarios | Funciona bien con pocos datos (cientos o miles) | Brilla con muchos datos (miles a millones) |
| Tipo de datos ideal | Tabulares (estructurados) | No estructurados: imágenes, audio, texto, video |
| Cómputo | CPU, segundos o minutos | GPU/TPU, de minutos a semanas |
| Interpretabilidad | Mayor | Menor ("caja negra") |
| Ajuste | Pocos hiperparámetros | Muchos: arquitectura, optimizador, regularización… |

¿Cuándo usar aprendizaje profundo?

* Cuando los datos son **no estructurados** (imágenes, sonido, texto).
* Cuando hay **muchos datos** y el problema es **complejo** (muchas interacciones no lineales).
* Cuando se busca el mejor desempeño posible, aun sacrificando interpretabilidad.

Para problemas **tabulares pequeños o medianos**, los métodos clásicos —en especial el *gradient boosting*— suelen ser igual de buenos o mejores, más rápidos y más fáciles de interpretar. Un buen profesional conoce ambas cajas de herramientas.

Una forma de verlo es la **curva de aprendizaje respecto al tamaño de los datos**: con pocos datos, un modelo simple con buenas suposiciones gana; al crecer los datos, un modelo flexible (como una red) puede seguir mejorando cuando el simple ya se estancó.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
def tablero(n):                        # un patrón de "tablero de ajedrez": muy no lineal
    X = rng.uniform(-3, 3, (n, 2))
    y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2).astype(int)
    return X, y

X_pru, y_pru = tablero(5000)
tamaños = [100, 300, 1000, 3000, 10000, 30000]
exactitudes = {"Regresión logística": [], "Red neuronal (MLP)": []}
for n in tamaños:
    X_ent, y_ent = tablero(n)
    exactitudes["Regresión logística"].append(LogisticRegression().fit(X_ent, y_ent).score(X_pru, y_pru))
    mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=600, early_stopping=n >= 1000, random_state=0)
    exactitudes["Red neuronal (MLP)"].append(mlp.fit(X_ent, y_ent).score(X_pru, y_pru))
for nombre, valores in exactitudes.items():
    plt.semilogx(tamaños, valores, "o-", label=nombre)
plt.xlabel("Número de ejemplos de entrenamiento"); plt.ylabel("Exactitud en prueba"); plt.legend()
plt.title("Con más datos, el modelo flexible sigue mejorando"); plt.show()
```

## 1.5 El ecosistema: TensorFlow, Keras y PyTorch

* **TensorFlow** (Google, 2015): biblioteca de cálculo numérico con **diferenciación automática**, ejecución en GPU/TPU y herramientas de producción (TF Serving, TF Lite para móviles, TF.js para navegadores).
* **Keras** (François Chollet, 2015): una API de alto nivel para construir y entrenar redes de forma sencilla. Desde Keras 3 funciona sobre **TensorFlow, JAX o PyTorch**. Es la que usaremos en este libro.
* **PyTorch** (Meta, 2016): muy popular en investigación; su estilo es más "pythónico" y explícito.

Los conceptos son los mismos en todas: tensores, capas, funciones de pérdida, optimizadores, diferenciación automática. Lo que aprendas aquí se traslada fácilmente.

### Tensores

Un **tensor** es un arreglo multidimensional de números, la estructura de datos fundamental del aprendizaje profundo (en NumPy se llama `ndarray`). Sus atributos clave:

* **rango** (número de ejes): un escalar tiene rango 0; un vector, 1; una matriz, 2;
* **forma** (`shape`): cuántos elementos hay en cada eje;
* **tipo** (`dtype`): normalmente `float32` en redes neuronales.

| Datos | Forma típica del tensor |
|---|---|
| Tabla con $n$ filas y $m$ columnas | `(n, m)` |
| Series de tiempo o texto | `(n, pasos, características)` |
| Imágenes | `(n, alto, ancho, canales)` |
| Video | `(n, cuadros, alto, ancho, canales)` |

El primer eje casi siempre es el del **lote** (*batch*): las instancias que se procesan juntas.

```python
escalar = tf.constant(3.0)
vector = tf.constant([1.0, 2.0, 3.0])
matriz = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
lote_imagenes = tf.zeros((32, 28, 28, 1))
for nombre, t in [("escalar", escalar), ("vector", vector), ("matriz", matriz), ("lote de imágenes", lote_imagenes)]:
    print(f"{nombre:<17} rango = {len(t.shape)}  forma = {tuple(t.shape)}  tipo = {t.dtype.name}")

print("\nOperaciones como en NumPy:")
print("matriz @ [1, 1] =", (matriz @ tf.constant([[1.0], [1.0]])).numpy().ravel())
print("suma por columnas:", tf.reduce_sum(matriz, axis=0).numpy())
print("Convertir a NumPy y de regreso:", type(matriz.numpy()).__name__, "→", type(tf.convert_to_tensor(np.eye(2))).__name__)
```

### Diferenciación automática

La pieza que hace posible entrenar redes es la capacidad de calcular **derivadas automáticamente**. En TensorFlow, `tf.GradientTape` "graba" las operaciones y luego calcula gradientes:

```python
x = tf.Variable(3.0)
with tf.GradientTape() as cinta:
    y = x**2 + 2 * x + 1
print("dy/dx en x = 3:", cinta.gradient(y, x).numpy(), " (analíticamente: 2x + 2 = 8)")
```

En el capítulo 3 veremos que la retropropagación es exactamente esto, aplicado a millones de parámetros.

## 1.6 Nuestra primera red: el gasto de los clientes del antro

A lo largo del libro usaremos una analogía: una red neuronal es como el **sistema de porteros de un antro**. Los clientes hacen fila (la **capa de entrada**), pasan por varios filtros de porteros que evalúan distintos aspectos (las **capas ocultas**) y al final el gerente toma una decisión (la **capa de salida**). El archivo `clientes.csv` contiene datos de 570 visitas a un antro: edad, género, ingreso, si es cliente frecuente, tamaño del grupo, día y hora de llegada, duración, consumo y si había promoción o evento. Queremos predecir el **gasto total**.

```python
clientes = pd.read_csv("data/clientes.csv")
clientes.head()
```

El flujo de trabajo con Keras tiene siempre los mismos pasos:

1. **Preparar los datos**: separar entrenamiento y prueba y escalar.
2. **Definir la arquitectura**: las capas.
3. **Compilar**: elegir la función de pérdida, el optimizador y las métricas.
4. **Entrenar** con `fit`.
5. **Evaluar** con `evaluate` y **predecir** con `predict`.

```python
from sklearn.preprocessing import StandardScaler

X = clientes.drop(columns="gasto_total").to_numpy(dtype="float32")
y = clientes["gasto_total"].to_numpy(dtype="float32")
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, random_state=42)
escalador = StandardScaler().fit(X_ent)
X_ent_s, X_pru_s = escalador.transform(X_ent), escalador.transform(X_pru)

modelo = keras.Sequential([
    keras.layers.Input(shape=(X.shape[1],)),        # 13 características: la fila de clientes
    keras.layers.Dense(32, activation="relu"),       # primer filtro de porteros
    keras.layers.Dense(16, activation="relu"),       # segundo filtro
    keras.layers.Dense(1),                           # el gerente: un número (el gasto)
])
modelo.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=0.01), metrics=["mae"])
modelo.summary()
```

```python
historia = modelo.fit(X_ent_s, y_ent, epochs=150, batch_size=32, validation_split=0.2, verbose=0)

pd.DataFrame(historia.history)[["mae", "val_mae"]].plot(logy=True)
plt.xlabel("Época"); plt.ylabel("Error absoluto medio"); plt.title("Curvas de aprendizaje"); plt.show()

mse, mae = modelo.evaluate(X_pru_s, y_pru, verbose=0)
print(f"Prueba: MAE = {mae:.1f}, RMSE = {np.sqrt(mse):.1f}  (gasto promedio: {y.mean():.1f})")
print(f"Época con menor error de validación: {np.argmin(historia.history['val_mae']) + 1} de 150")
```

Comparemos con una regresión lineal, la línea base que **siempre** debemos tener:

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

lineal = LinearRegression().fit(X_ent_s, y_ent)
print(f"Regresión lineal: MAE = {mean_absolute_error(y_pru, lineal.predict(X_pru_s)):.1f}")
print(f"Red neuronal:     MAE = {mae:.1f}")

nuevos = pd.read_csv("data/clientes_nuevos.csv", encoding="utf-8-sig")
pred = modelo.predict(escalador.transform(nuevos.drop(columns="gasto_total").to_numpy("float32")), verbose=0).ravel()
pd.DataFrame({"gasto real": nuevos["gasto_total"], "predicción de la red": pred.astype(float)}).round(1)
```

La red funciona y sus predicciones son razonables… pero **la humilde regresión lineal la supera**. ¿Por qué? Con solo 456 ejemplos de entrenamiento y una relación casi lineal entre las variables y el gasto, la red (con casi mil parámetros, entrenada 150 épocas) se ajusta de más a los datos de entrenamiento: el error de validación alcanza su mínimo hacia la época 84 y después ya no mejora, mientras el de entrenamiento sigue bajando. Es la primera lección del libro: **compara siempre con una línea base sencilla**. En el capítulo 7 volveremos a este problema con regularización y parada temprana.

Quedan muchas preguntas abiertas: ¿por qué 32 y 16 neuronas? ¿Qué es exactamente `relu`? ¿Qué hace `Adam`? ¿Cuántas épocas? ¿Cómo evitar el sobreajuste? El resto del libro responde esas preguntas, empezando por la arquitectura (capítulo 2) y las matemáticas (capítulo 3).

## 1.7 Aplicaciones

* **Visión por computadora**: clasificación de imágenes, detección de objetos (autos autónomos), segmentación (imágenes médicas), reconocimiento facial.
* **Lenguaje natural**: traducción automática, asistentes conversacionales, análisis de sentimiento, resumen de textos, búsqueda semántica.
* **Audio y voz**: reconocimiento de voz, síntesis de voz, identificación de hablantes, generación de música.
* **Ciencia**: predicción de la estructura de proteínas (AlphaFold), descubrimiento de fármacos, predicción del clima, física de partículas.
* **Juegos y control**: AlphaGo/AlphaZero, robótica, aprendizaje por refuerzo profundo.
* **Generación**: imágenes a partir de texto, video, código, datos sintéticos.

## Resumen

* El **aprendizaje profundo** es la parte del aprendizaje automático que usa redes neuronales con muchas capas para aprender **representaciones** sucesivas de los datos.
* Las ideas existían desde hace décadas; su auge desde 2012 se debe a los **datos**, el **cómputo** (GPU) y mejoras **algorítmicas** (ReLU, inicialización, *dropout*, normalización, Adam, conexiones residuales).
* Frente al ML clásico, el DL aprende sus propias características y escala mejor con datos no estructurados y abundantes; para datos tabulares pequeños, los métodos clásicos siguen siendo excelentes.
* Los **tensores** son arreglos multidimensionales; la **diferenciación automática** (`tf.GradientTape`) calcula derivadas por nosotros.
* El flujo de Keras: preparar datos → definir capas → `compile` → `fit` → `evaluate`/`predict`.

## Ejercicios

1. Explica con tus palabras la diferencia entre programación clásica y aprendizaje automático.
2. ¿Qué significa la palabra "profundo" en aprendizaje profundo?
3. Menciona dos problemas en los que usarías aprendizaje profundo y dos en los que preferirías un modelo clásico. Justifica.
4. ¿Qué forma tendría el tensor de un lote de 64 imágenes a color de 224×224 píxeles? ¿Y el de 100 series de tiempo de 30 pasos con 5 variables cada una?
5. Usa `tf.GradientTape` para calcular la derivada de $f(x) = \sin(x)\,e^{x}$ en $x = 0$ y compárala con el valor analítico.
6. **Práctica.** Modifica la red de la sección 1.6: prueba con una sola capa oculta de 8 neuronas y con tres capas de 64. Compara el MAE de prueba. ¿Qué observas?
7. **Práctica.** En la sección 1.3, cambia la capa `representacion` a activación lineal. ¿Sigue funcionando? ¿Por qué?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. La programación clásica recibe reglas y datos y produce respuestas; el aprendizaje automático recibe datos y respuestas (ejemplos) y produce las reglas (un modelo).
2. Que el modelo aprende una sucesión de muchas capas de representaciones; no se refiere a una comprensión "profunda".
3. Por ejemplo, DL: diagnóstico a partir de radiografías, transcripción de audio. Clásico: predecir el precio de casas con 15 variables y 2 000 ejemplos, *scoring* de crédito que debe ser interpretable.
4. `(64, 224, 224, 3)` y `(100, 30, 5)`.
5. $f'(x) = e^x(\sin x+\cos x)$, que vale 1 en $x=0$.
6. La red pequeña suele quedarse algo peor (subajuste) y la grande puede sobreajustar con solo 570 datos; ambas deberían compararse con la regresión lineal.
7. Si la capa de 2 neuronas es lineal, la representación sigue dependiendo de la primera capa (no lineal), así que aún puede funcionar; pero si **todas** las capas ocultas fueran lineales, la red sería un modelo lineal y no podría separar los círculos.
</details>
