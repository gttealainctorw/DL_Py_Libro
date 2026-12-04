# Capítulo 11. Redes neuronales convolucionales

Hasta ahora, nuestros porteros recibían a cada cliente como una **lista de números** sin estructura: daba igual el orden de las variables. Pero una imagen no es una lista: un píxel tiene **vecinos**, y lo que importa son los **patrones locales** (bordes, esquinas, texturas) y su disposición. Las **redes convolucionales** (CNN) son antros con porteros especializados en mirar **pequeñas ventanas** de la imagen, que además comparten su criterio en todas las posiciones.

En este capítulo:

* por qué las redes densas son una mala idea para imágenes;
* la operación de **convolución**, implementada a mano;
* **filtros**, **canales**, **relleno**, **paso** y **campo receptivo**, con sus fórmulas;
* el ***pooling*** y el ***global average pooling***;
* una CNN en Keras para reconocer dígitos, y su robustez frente a desplazamientos;
* qué aprenden los filtros: visualización de **mapas de activación**;
* **aumento de datos**, *batch normalization* y bloques **residuales**;
* las arquitecturas clásicas y el **aprendizaje por transferencia** con tus propias imágenes.

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
tf.get_logger().setLevel("ERROR")

from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(42)
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
```

## 11.1 Por qué no basta con una red densa

Una imagen en color de $224\times224$ píxeles tiene $224\cdot224\cdot3 = 150\,528$ valores. Una sola capa densa de 1 000 neuronas sobre ella tendría **150 millones** de pesos. Además:

* **Ignora la geometría**: si barajamos los píxeles (siempre con la misma permutación), una red densa aprende exactamente igual de bien o de mal. No sabe que dos píxeles son vecinos.
* **No reutiliza lo aprendido**: un detector de "ojo" aprendido en la esquina superior izquierda no sirve en la derecha; tiene que aprenderse otra vez con otros pesos.
* **No es robusta a desplazamientos**: mover el objeto unos píxeles cambia por completo el vector de entrada.

Las CNN resuelven esto con dos ideas, inspiradas en la corteza visual (Hubel y Wiesel, 1959; Fukushima, 1980; LeCun, 1989):

1. **Conectividad local**: cada neurona mira solo una pequeña ventana (por ejemplo, $3\times3$) de la capa anterior.
2. **Pesos compartidos**: la misma ventana de pesos (el **filtro** o *kernel*) se aplica en **todas las posiciones**. Un detector de bordes verticales sirve en toda la imagen.

## 11.2 La convolución

Dada una imagen $X$ (una matriz) y un filtro $K$ de tamaño $k\times k$, la convolución (en aprendizaje profundo, técnicamente una **correlación cruzada**) produce un **mapa de características** $Y$:

$$Y_{i,j} = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1}K_{u,v}\,X_{i+u,\,j+v} + b.$$

El filtro "se desliza" sobre la imagen; en cada posición calcula un producto punto entre el filtro y la ventana. El resultado es grande donde la ventana **se parece** al filtro.

```python
def convolucion2d(X, K, b=0.0):
    k1, k2 = K.shape
    salida = np.zeros((X.shape[0] - k1 + 1, X.shape[1] - k2 + 1))
    for i in range(salida.shape[0]):
        for j in range(salida.shape[1]):
            salida[i, j] = np.sum(X[i:i + k1, j:j + k2] * K) + b
    return salida

X = np.array([[0, 0, 0, 9, 9, 9],
              [0, 0, 0, 9, 9, 9],
              [0, 0, 0, 9, 9, 9],
              [0, 0, 0, 9, 9, 9]], dtype=float)
borde_vertical = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)
print("Imagen:\n", X); print("Resultado de la convolución con un detector de bordes verticales:\n", convolucion2d(X, borde_vertical))
```

El filtro responde **solo** donde hay un cambio de oscuro a claro: ha detectado el borde. Comprobemos que TensorFlow hace la misma cuenta (su formato es `(lote, alto, ancho, canales)` para la imagen y `(alto, ancho, canales_entrada, canales_salida)` para el filtro):

```python
y_tf = tf.nn.conv2d(X[None, :, :, None], borde_vertical[:, :, None, None], strides=1, padding="VALID")
print(np.allclose(y_tf.numpy()[0, :, :, 0], convolucion2d(X, borde_vertical)))
```

### Filtros clásicos sobre una foto real

Antes de las CNN, los filtros se diseñaban a mano. Apliquemos algunos a una foto incluida en scikit-learn:

```python
from sklearn.datasets import load_sample_image
foto = load_sample_image("china.jpg").mean(axis=2) / 255.0          # a escala de grises
filtros = {
    "bordes verticales (Sobel)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
    "bordes horizontales (Sobel)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    "desenfoque (promedio 5×5)": np.ones((5, 5)) / 25,
    "realce (sharpen)": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
    "bordes en todas direcciones (Laplaciano)": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
}
fig, ejes = plt.subplots(2, 3, figsize=(15, 7))
ejes[0, 0].imshow(foto, cmap="gray"); ejes[0, 0].set_title("original")
for eje, (nombre, K) in zip(ejes.ravel()[1:], filtros.items()):
    salida = tf.nn.conv2d(foto[None, :, :, None].astype("float32"), K[:, :, None, None].astype("float32"), 1, "SAME")[0, :, :, 0]
    eje.imshow(np.abs(salida) if "bordes" in nombre else salida, cmap="gray"); eje.set_title(nombre)
for eje in ejes.ravel(): eje.axis("off")
plt.tight_layout(); plt.show()
```

La gran idea de las CNN: **no diseñar los filtros a mano, sino aprenderlos** con retropropagación. Los pesos del filtro son parámetros como cualquier otro.

## 11.3 Canales, relleno, paso y campo receptivo

### Canales y múltiples filtros

Una imagen en color tiene 3 **canales** (rojo, verde, azul). Un filtro sobre una entrada de $C_{in}$ canales es en realidad un bloque $k\times k\times C_{in}$: suma sobre los tres ejes. Una capa convolucional aplica $C_{out}$ filtros distintos y produce $C_{out}$ mapas de características (canales de salida). Su número de parámetros es

$$P = (k\cdot k\cdot C_{in}+1)\cdot C_{out},$$

independiente del tamaño de la imagen. Por ejemplo, 64 filtros $3\times3$ sobre una imagen RGB: $(3\cdot3\cdot3+1)\cdot64 = 1\,792$ parámetros, frente a los millones de una capa densa.

### Relleno (*padding*) y paso (*stride*)

* Sin relleno (`padding="valid"`), la salida es más pequeña que la entrada: se pierden $k-1$ filas y columnas.
* Con relleno de ceros (`padding="same"` y paso 1), la salida tiene el mismo tamaño que la entrada.
* El **paso** $s$ indica cuántos píxeles se mueve el filtro cada vez: con $s = 2$ la salida tiene aproximadamente la mitad de alto y de ancho.

Con entrada de tamaño $n$, filtro $k$, relleno $p$ (en cada lado) y paso $s$:

$$n_{salida} = \left\lfloor\frac{n+2p-k}{s}\right\rfloor+1.$$

```python
def tamano_salida(n, k, p, s):
    return (n + 2 * p - k) // s + 1

entrada = keras.Input(shape=(32, 32, 3))
for k, s, relleno in [(3, 1, "valid"), (3, 1, "same"), (5, 1, "valid"), (3, 2, "same"), (3, 2, "valid")]:
    salida = keras.layers.Conv2D(8, k, strides=s, padding=relleno)(entrada)
    p = (k - 1) // 2 if relleno == "same" else 0
    print(f"k={k}, s={s}, padding={relleno:<5}  → Keras: {tuple(salida.shape[1:3])};  fórmula: {tamano_salida(32, k, p, s)}")
```

(Con `same` y paso 2, Keras rellena lo necesario para que la salida sea $\lceil n/s\rceil$.)

### Campo receptivo

Cada neurona de la primera capa convolucional ($3\times3$) "ve" una ventana de $3\times3$ píxeles. Una neurona de la segunda capa ve $3\times3$ neuronas de la primera, que a su vez cubren $5\times5$ píxeles. En general, apilando $L$ capas $3\times3$ con paso 1, el **campo receptivo** es $(2L+1)\times(2L+1)$; el *pooling* y los pasos mayores lo hacen crecer mucho más rápido. Por eso las CNN construyen una **jerarquía**: las primeras capas detectan bordes, las intermedias texturas y partes, y las últimas objetos completos.

Dos capas $3\times3$ tienen el mismo campo receptivo que una $5\times5$, pero con menos parámetros ($2\cdot9C^2 = 18C^2$ frente a $25C^2$) y con una no linealidad extra. Esta observación (VGG, 2014) explica por qué casi todas las CNN modernas usan filtros pequeños.

## 11.4 *Pooling*

Una capa de ***max pooling*** $2\times2$ divide cada mapa en bloques de $2\times2$ y conserva el **máximo** de cada uno: reduce el alto y el ancho a la mitad, sin parámetros. Efectos:

* reduce el costo de las capas siguientes;
* aumenta el campo receptivo;
* aporta cierta **invariancia** a pequeños desplazamientos: si el rasgo se mueve un píxel dentro del bloque, el máximo no cambia.

El ***average pooling*** promedia en lugar de tomar el máximo. El ***global average pooling*** (GAP) promedia **cada mapa completo** en un solo número: convierte una salida de $h\times w\times C$ en un vector de $C$ valores, sin importar el tamaño de la imagen, y sustituye con ventaja a las grandes capas densas del final.

```python
mapa = np.array([[1, 3, 2, 0], [4, 6, 1, 1], [0, 2, 9, 5], [1, 1, 3, 7]], dtype="float32")
print("Max pooling 2×2:\n", keras.layers.MaxPooling2D(2)(mapa[None, :, :, None]).numpy()[0, :, :, 0])
print("Average pooling 2×2:\n", keras.layers.AveragePooling2D(2)(mapa[None, :, :, None]).numpy()[0, :, :, 0])
print("Global average pooling:", keras.layers.GlobalAveragePooling2D()(mapa[None, :, :, None]).numpy())
```

## 11.5 Una CNN para dígitos

Volvemos a los dígitos de $8\times8$ del capítulo 9, ahora tratados como **imágenes** de un canal. La arquitectura típica alterna bloques convolucionales y de *pooling*, y termina con capas densas (o GAP) y softmax:

$$\text{entrada}\to[\text{Conv}\to\text{ReLU}]\times n\to\text{Pool}\to\cdots\to\text{Aplanar/GAP}\to\text{Dense}\to\text{softmax}$$

```python
from sklearn.datasets import load_digits
digitos = load_digits()
imagenes = (digitos.images / 16).astype("float32")[..., None]           # forma (1797, 8, 8, 1)
etiquetas = digitos.target
I_ent, I_pru, e_ent, e_pru = train_test_split(imagenes, etiquetas, test_size=0.25, stratify=etiquetas, random_state=0)
print("Forma de los datos de entrenamiento:", I_ent.shape)

def cnn_digitos(semilla=0):
    keras.utils.set_random_seed(semilla)
    modelo = keras.Sequential([
        keras.layers.Input(shape=(8, 8, 1)),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),      # 8×8×32
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),      # 8×8×32
        keras.layers.MaxPooling2D(2),                                       # 4×4×32
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),      # 4×4×64
        keras.layers.MaxPooling2D(2),                                       # 2×2×64
        keras.layers.Flatten(),                                             # 256
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo

def mlp_digitos(semilla=0):
    keras.utils.set_random_seed(semilla)
    modelo = keras.Sequential([keras.layers.Input(shape=(8, 8, 1)), keras.layers.Flatten(),
                               keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.3),
                               keras.layers.Dense(64, activation="relu"), keras.layers.Dense(10, activation="softmax")])
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo

cnn = cnn_digitos()
cnn.summary()
```

Verifiquemos un conteo de parámetros con la fórmula: la segunda capa convolucional tiene $(3\cdot3\cdot32+1)\cdot32 = 9\,248$ parámetros.

```python
parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
h_cnn = cnn.fit(I_ent, e_ent, validation_split=0.15, epochs=60, batch_size=32, callbacks=[parada], verbose=0).history
mlp = mlp_digitos()
h_mlp = mlp.fit(I_ent, e_ent, validation_split=0.15, epochs=60, batch_size=32, callbacks=[parada], verbose=0).history
print(f"CNN: exactitud de prueba {cnn.evaluate(I_pru, e_pru, verbose=0)[1]:.4f} con {cnn.count_params():,} parámetros")
print(f"MLP: exactitud de prueba {mlp.evaluate(I_pru, e_pru, verbose=0)[1]:.4f} con {mlp.count_params():,} parámetros")
```

En imágenes tan pequeñas ($8\times8$) la ventaja de la CNN sobre el perceptrón multicapa es modesta: casi no hay estructura espacial que explotar. La diferencia se vuelve enorme con imágenes reales de cientos de píxeles por lado. Pero hay una propiedad que ya se nota aquí: la **robustez a desplazamientos**.

### Robustez frente a desplazamientos

Desplazamos las imágenes de prueba un píxel en distintas direcciones (rellenando con ceros) y medimos la exactitud de ambos modelos, **sin reentrenar**:

```python
def desplaza(imgs, dy, dx):
    return np.roll(np.pad(imgs, ((0, 0), (1, 1), (1, 1), (0, 0))), (dy, dx), axis=(1, 2))[:, 1:-1, 1:-1, :]

filas = []
for dy, dx in [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1)]:
    I_d = desplaza(I_pru, dy, dx)
    filas.append({"desplazamiento (dy, dx)": (dy, dx), "CNN": cnn.evaluate(I_d, e_pru, verbose=0)[1],
                  "MLP": mlp.evaluate(I_d, e_pru, verbose=0)[1]})
print(pd.DataFrame(filas).set_index("desplazamiento (dy, dx)").round(3))
```

Mover la imagen un solo píxel (¡en una imagen de 8 píxeles de lado es un desplazamiento enorme!) hace caer a ambos modelos, pero en casi todas las direcciones la CNN conserva mucha más exactitud: sus filtros compartidos detectan los mismos trazos en cualquier posición, y el *pooling* absorbe parte del movimiento.

## 11.6 ¿Qué aprendió la red? Filtros y mapas de activación

Los 32 filtros de la primera capa son pequeñas plantillas de $3\times3$. Veamos los filtros y lo que produce cada uno al aplicarlo a un dígito:

```python
filtros_aprendidos = cnn.layers[0].get_weights()[0][:, :, 0, :]        # (3, 3, 32)
fig, ejes = plt.subplots(2, 8, figsize=(12, 3.2))
for i, eje in enumerate(ejes.ravel()):
    eje.imshow(filtros_aprendidos[:, :, i], cmap="RdBu", vmin=-0.6, vmax=0.6); eje.axis("off")
plt.suptitle("16 de los 32 filtros aprendidos en la primera capa (rojo: negativo, azul: positivo)"); plt.show()

extractor = keras.Model(cnn.inputs, [cnn.layers[0].output, cnn.layers[3].output])
mapas1, mapas3 = extractor.predict(I_pru[:1], verbose=0)
fig, ejes = plt.subplots(3, 9, figsize=(14, 5))
ejes[0, 0].imshow(I_pru[0, :, :, 0], cmap="gray_r"); ejes[0, 0].set_title(f"dígito {e_pru[0]}")
for i in range(8):
    ejes[0, i + 1].imshow(mapas1[0, :, :, i], cmap="viridis"); ejes[0, i + 1].set_title(f"capa 1, filtro {i}", fontsize=8)
    ejes[1, i + 1].imshow(mapas1[0, :, :, i + 8], cmap="viridis")
    ejes[2, i + 1].imshow(mapas3[0, :, :, i], cmap="viridis"); ejes[2, i + 1].set_title(f"capa 3 (4×4), mapa {i}", fontsize=8)
for eje in ejes.ravel(): eje.axis("off")
plt.tight_layout(); plt.show()
```

Cada mapa de la primera capa resalta un tipo de trazo (bordes en cierta orientación, zonas llenas o vacías). En capas profundas los mapas son más pequeños y más abstractos: indican **qué** rasgos complejos están presentes y aproximadamente **dónde**.

## 11.7 Aumento de datos

Con pocos datos, una CNN sobreajusta. El **aumento de datos** (*data augmentation*) genera variaciones **plausibles** de cada imagen en cada época —pequeñas rotaciones, traslaciones, acercamientos, reflejos, cambios de brillo— para que la red aprenda invariancias en lugar de memorizar. En Keras se hace con capas que **solo actúan durante el entrenamiento**:

```python
aumento = keras.Sequential([
    keras.layers.RandomTranslation(0.12, 0.12, fill_mode="constant"),
    keras.layers.RandomRotation(0.06, fill_mode="constant"),
    keras.layers.RandomZoom(0.1, fill_mode="constant"),
], name="aumento")

fig, ejes = plt.subplots(1, 8, figsize=(12, 1.8))
ejes[0].imshow(I_ent[3, :, :, 0], cmap="gray_r"); ejes[0].set_title("original", fontsize=8)
for eje in ejes[1:]:
    eje.imshow(aumento(I_ent[3:4], training=True)[0, :, :, 0], cmap="gray_r"); eje.set_title("aumentada", fontsize=8)
for eje in ejes: eje.axis("off")
plt.show()
```

¡Cuidado con las transformaciones que **cambian la clase**! Un reflejo horizontal es razonable para fotos de gatos, pero no para dígitos (un 2 reflejado no es un 2), y una rotación de 180° convierte un 6 en un 9.

Simulamos un escenario de **pocos datos**: entrenamos con solo 300 imágenes, con y sin aumento, y evaluamos en las imágenes de prueba originales y en las desplazadas:

```python
def cnn_con_aumento(con_aumento, semilla=0):
    keras.utils.set_random_seed(semilla)
    capas = [keras.layers.Input(shape=(8, 8, 1))] + ([aumento] if con_aumento else []) + cnn_digitos(semilla).layers
    modelo = keras.Sequential(capas)
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo

I_poco, e_poco = I_ent[:300], e_ent[:300]
I_desplazadas = np.concatenate([desplaza(I_pru, dy, dx) for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]])
e_desplazadas = np.tile(e_pru, 4)
filas = []
for con in [False, True]:
    m = cnn_con_aumento(con)
    m.fit(I_poco, e_poco, epochs=150, batch_size=32, verbose=0)
    filas.append({"aumento de datos": "sí" if con else "no", "exactitud de entrenamiento": m.evaluate(I_poco, e_poco, verbose=0)[1],
                  "prueba (original)": m.evaluate(I_pru, e_pru, verbose=0)[1],
                  "prueba (desplazada 1 px)": m.evaluate(I_desplazadas, e_desplazadas, verbose=0)[1]})
print(pd.DataFrame(filas).set_index("aumento de datos").round(3))
```

En las imágenes de prueba originales, ambos modelos rinden casi igual (los dos memorizan por completo sus 300 imágenes de entrenamiento). La gran diferencia está en la **robustez**: con aumento de datos, el modelo apenas se inmuta ante desplazamientos que nunca vio, mientras que sin él la exactitud se desploma. Es una de las técnicas de regularización más eficaces en visión.

## 11.8 *Batch normalization*, GAP y bloques residuales

Las CNN modernas incorporan tres ingredientes más:

* ***Batch normalization*** (capítulo 10) después de cada convolución: `Conv2D → BatchNormalization → ReLU`.
* ***Global average pooling*** en lugar de `Flatten` + densas grandes: menos parámetros y entradas de cualquier tamaño.
* **Conexiones residuales** (ResNet, He et al., 2015): en lugar de que un bloque aprenda una transformación $H(\mathbf{x})$, aprende el **residuo** $F(\mathbf{x}) = H(\mathbf{x})-\mathbf{x}$ y la salida es $F(\mathbf{x})+\mathbf{x}$.

¿Por qué ayudan los residuos? Si lo óptimo para un bloque es "no hacer nada", basta con que $F = 0$ (fácil), en vez de aprender la identidad con capas no lineales (difícil). Y en la retropropagación, el atajo deja pasar el gradiente intacto: $\frac{\partial(\mathbf{x}+F(\mathbf{x}))}{\partial\mathbf{x}} = I+\frac{\partial F}{\partial\mathbf{x}}$, lo que combate el desvanecimiento. Gracias a esto se entrenan redes de **cientos** de capas.

```python
def bloque_residual(x, filtros):
    atajo = x
    y = keras.layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
    y = keras.layers.BatchNormalization()(y)
    y = keras.layers.Activation("relu")(y)
    y = keras.layers.Conv2D(filtros, 3, padding="same", use_bias=False)(y)
    y = keras.layers.BatchNormalization()(y)
    if atajo.shape[-1] != filtros:                                   # proyección 1×1 si cambia el número de canales
        atajo = keras.layers.Conv2D(filtros, 1, use_bias=False)(atajo)
    return keras.layers.Activation("relu")(keras.layers.Add()([y, atajo]))

def mini_resnet(semilla=0):
    keras.utils.set_random_seed(semilla)
    entrada = keras.Input(shape=(8, 8, 1))
    x = aumento(entrada)
    x = keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x); x = keras.layers.Activation("relu")(x)
    x = bloque_residual(x, 32)
    x = keras.layers.MaxPooling2D(2)(x)
    x = bloque_residual(x, 64)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    salida = keras.layers.Dense(10, activation="softmax")(x)
    modelo = keras.Model(entrada, salida, name="mini_resnet")
    modelo.compile(optimizer=keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo

resnet = mini_resnet()
print(f"Parámetros: {resnet.count_params():,}")
resnet.fit(I_ent, e_ent, validation_split=0.15, epochs=60, batch_size=32, verbose=0,
           callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)])
print(f"Mini-ResNet: exactitud de prueba {resnet.evaluate(I_pru, e_pru, verbose=0)[1]:.4f};"
      f" con imágenes desplazadas {resnet.evaluate(I_desplazadas, e_desplazadas, verbose=0)[1]:.4f}")
```

La mini-ResNet, entrenada con el conjunto completo y con aumento de datos, supera a la CNN sencilla de la sección 11.5 (≈0.99 frente a ≈0.98) y, sobre todo, conserva ≈0.98 con las imágenes desplazadas, donde la CNN sin aumento caía a valores de entre 0.5 y 0.86. Juntos, el aumento de datos, la normalización por lotes, el GAP y los atajos residuales dan un modelo más exacto **y** más robusto con menos de 80 000 parámetros.

## 11.9 Arquitecturas clásicas

| Año | Red | Idea principal |
|---|---|---|
| 1998 | **LeNet-5** | Convolución + *pooling* + densas para leer cheques (dígitos) |
| 2012 | **AlexNet** | CNN profunda en GPU con ReLU y *dropout*; gana ImageNet por amplio margen y desata la revolución |
| 2014 | **VGG** | Solo filtros $3\times3$ apilados; profundidad 16–19 capas |
| 2014 | **GoogLeNet / Inception** | Módulos con filtros de varios tamaños en paralelo; convoluciones $1\times1$ para reducir canales |
| 2015 | **ResNet** | Conexiones residuales; 50, 101, 152 capas |
| 2017 | **MobileNet** | Convoluciones separables en profundidad: muy eficiente para móviles |
| 2019 | **EfficientNet** | Escalado equilibrado de profundidad, anchura y resolución |
| 2020 | **Vision Transformer (ViT)** | Divide la imagen en parches y usa atención (sin convoluciones) |
| 2022 | **ConvNeXt** | CNN "modernizada" que compite con los Transformers |

## 11.10 Aprendizaje por transferencia con tus propias imágenes

Entrenar una CNN grande desde cero requiere cientos de miles de imágenes. Pero los filtros de las primeras capas (bordes, texturas, formas) son **útiles para casi cualquier problema** de visión. El **aprendizaje por transferencia** reutiliza una red preentrenada (por ejemplo, con ImageNet: 1.2 millones de imágenes, 1 000 clases):

1. Carga la red preentrenada **sin** su capa de clasificación final (`include_top=False`).
2. **Congela** sus pesos (`trainable = False`) y añade encima una cabeza nueva (GAP + densa + softmax para tus clases).
3. Entrena solo la cabeza unas épocas.
4. Opcionalmente, **descongela** las últimas capas de la base y ajusta todo con una tasa de aprendizaje muy pequeña (*fine-tuning*).

El curso original organiza las imágenes en una carpeta por clase, que es justo el formato que lee `keras.utils.image_dataset_from_directory`:

```
mis_imagenes/
├── gatos/      (gato001.jpg, gato002.jpg, …)
├── perros/
└── conejos/
```

El código siguiente es una plantilla completa (no se ejecuta en este cuaderno porque requiere tus imágenes y descargar los pesos de MobileNetV2; se recomienda una GPU, por ejemplo en Google Colab):

```
import keras, tensorflow as tf

TAM, LOTE = (160, 160), 32
entrenamiento = keras.utils.image_dataset_from_directory(
    "mis_imagenes", validation_split=0.2, subset="training", seed=123, image_size=TAM, batch_size=LOTE)
validacion = keras.utils.image_dataset_from_directory(
    "mis_imagenes", validation_split=0.2, subset="validation", seed=123, image_size=TAM, batch_size=LOTE)
clases = entrenamiento.class_names
entrenamiento = entrenamiento.prefetch(tf.data.AUTOTUNE); validacion = validacion.prefetch(tf.data.AUTOTUNE)

# 1. Base preentrenada, congelada
base = keras.applications.MobileNetV2(input_shape=TAM + (3,), include_top=False, weights="imagenet")
base.trainable = False

# 2. Modelo completo: aumento → preprocesamiento propio de la red → base → cabeza nueva
entrada = keras.Input(shape=TAM + (3,))
x = keras.layers.RandomFlip("horizontal")(entrada)
x = keras.layers.RandomRotation(0.1)(x)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)                     # training=False: la BN de la base usa sus estadísticas guardadas
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dropout(0.2)(x)
salida = keras.layers.Dense(len(clases), activation="softmax")(x)
modelo = keras.Model(entrada, salida)

# 3. Entrenar solo la cabeza
modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
modelo.fit(entrenamiento, validation_data=validacion, epochs=10)

# 4. Fine-tuning: descongelar las últimas 30 capas con una tasa pequeña
base.trainable = True
for capa in base.layers[:-30]:
    capa.trainable = False
modelo.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
modelo.fit(entrenamiento, validation_data=validacion, epochs=10,
           callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
modelo.save("clasificador_imagenes.keras")

# Predecir una imagen nueva
img = keras.utils.load_img("nueva.jpg", target_size=TAM)
probas = modelo.predict(tf.expand_dims(keras.utils.img_to_array(img), 0))[0]
print(clases[probas.argmax()], probas.max())
```

Con unos cientos de imágenes por clase, esta receta suele alcanzar exactitudes que serían imposibles entrenando desde cero.

## Resumen

* Las CNN explotan la **estructura espacial**: conectividad local y **pesos compartidos**. Una capa convolucional tiene $(k^2C_{in}+1)C_{out}$ parámetros, sin importar el tamaño de la imagen.
* La **convolución** desliza un filtro y calcula productos punto; los filtros se **aprenden**.
* Tamaño de salida: $\lfloor(n+2p-k)/s\rfloor+1$. El **campo receptivo** crece con la profundidad, el *pooling* y el paso: las capas forman una jerarquía de rasgos.
* El ***pooling*** reduce el tamaño y aporta invariancia a desplazamientos pequeños; el **GAP** sustituye a las densas finales.
* El **aumento de datos** regulariza y enseña invariancias; cuidado con las transformaciones que cambian la clase.
* **BN**, **GAP** y **conexiones residuales** permiten entrenar redes muy profundas.
* El **aprendizaje por transferencia** reutiliza redes preentrenadas: la opción por defecto con pocos datos.

## Ejercicios

1. ¿Cuántos parámetros tiene una capa `Conv2D(128, 3)` sobre una entrada de 64 canales? ¿Y una `Dense(128)` sobre una entrada de $32\times32\times64$ aplanada?
2. Una imagen de $224\times224$ pasa por una convolución $7\times7$ con paso 2 y relleno 3, y luego por un *max pooling* $3\times3$ con paso 2 y relleno 1. ¿Qué tamaño tiene la salida?
3. ¿Cuál es el campo receptivo de una neurona tras tres capas $3\times3$ (paso 1) seguidas de un *pooling* $2\times2$ y otra capa $3\times3$?
4. Diseña a mano un filtro $3\times3$ que detecte líneas diagonales.
5. ¿Por qué un reflejo horizontal es un mal aumento para reconocer dígitos o letras?
6. **Práctica.** Reemplaza `Flatten` + `Dense(64)` por `GlobalAveragePooling2D` en `cnn_digitos`. ¿Cuántos parámetros ahorras? ¿Cambia la exactitud?
7. **Práctica.** Desplaza las imágenes de prueba 2 píxeles y repite la comparación CNN vs MLP. Luego entrena la CNN con aumento y compara.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $(3\cdot3\cdot64+1)\cdot128 = 73\,856$. La densa: $(32\cdot32\cdot64+1)\cdot128 = 8\,388\,736$, más de 100 veces más.
2. Convolución: $\lfloor(224+6-7)/2\rfloor+1 = 112$. *Pooling*: $\lfloor(112+2-3)/2\rfloor+1 = 56$. Salida de $56\times56$ (como en ResNet).
3. Tres capas $3\times3$: $7\times7$. El *pooling* $2\times2$: $8\times8$. La capa siguiente, con "píxeles" que valen 2: $8+2\cdot2 = 12$, es decir, $12\times12$.
4. Por ejemplo, $\begin{pmatrix}2&-1&-1\\-1&2&-1\\-1&-1&2\end{pmatrix}$.
5. Porque produce símbolos que no pertenecen a la clase (un 2 o una "b" reflejados).
6. Se ahorran unos $256\cdot64$ pesos; con imágenes tan pequeñas la exactitud cambia poco.
7. Con 2 píxeles ambos modelos caen mucho más; el aumento de datos con traslaciones mayores recupera buena parte.
</details>
