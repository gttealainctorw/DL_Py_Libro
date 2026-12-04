# Capítulo 2. Arquitectura de una red neuronal

Antes de las ecuaciones, la intuición. En este capítulo construiremos una imagen mental clara de cómo está organizada una red neuronal, usando una analogía que nos acompañará en todo el libro: **los porteros de un antro**. Después traduciremos esa imagen a código con las tres formas de construir modelos en Keras.

En este capítulo:

* entenderemos la **neurona artificial** como un "portero" que pondera señales;
* veremos cómo se organizan las neuronas en **capas** (entrada, ocultas, salida) y qué significa la **profundidad**;
* aprenderemos a **contar parámetros**;
* resolveremos el problema **XOR** con una red diminuta y visualizaremos lo que hace cada neurona;
* construiremos modelos con las APIs **secuencial**, **funcional** y de **subclases** de Keras;
* y repasaremos, todavía de forma intuitiva, cómo **aprende** una red.

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
tf.get_logger().setLevel("ERROR")

keras.utils.set_random_seed(42)
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
```

## 2.1 El perceptrón: un portero que decide

Imagina la entrada de un antro concurrido. En la puerta hay un portero que no conoce a nadie: solo observa algunas **señales** de cada persona (si trae identificación, cómo va vestida, su actitud, si parece sobria). No todas pesan igual: la identificación pesa mucho; la vestimenta, menos. El portero combina las señales y toma una decisión simple: **pasa** o **no pasa**.

Eso es una **neurona artificial**:

* recibe **entradas** numéricas $x_1,\dots,x_n$ (las señales);
* multiplica cada una por un **peso** $w_j$ (la importancia que le da);
* suma todo y añade un **sesgo** $b$ (su "personalidad": qué tan estricto es de entrada);
* aplica una **función de activación** $f$ al resultado (su regla para decidir):

$$z = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b = \mathbf{w}\cdot\mathbf{x} + b,\qquad a = f(z).$$

A $z$ la llamaremos el **juicio crudo** de la neurona, y a $a$, su **activación** (lo que comunica). Si $f$ es la función escalón, tenemos el **perceptrón** de Rosenblatt: el portero dice 1 ("pasa") si $z\ge0$ y 0 si no.

```python
def portero(x, w, b):
    z = np.dot(w, x) + b
    return int(z >= 0), z

# señales: [identificación (0/1), vestimenta (0-10), actitud (0-10)]
w = np.array([5.0, 0.3, 0.6])       # la identificación pesa muchísimo
b = -9.5                            # un portero bastante estricto
for persona in [[1, 6, 7], [0, 10, 10], [1, 2, 3]]:
    decision, z = portero(np.array(persona), w, b)
    print(f"Señales {persona}: juicio crudo z = {z:5.1f} → {'PASA' if decision else 'NO PASA'}")
```

Geométricamente, la frontera $\mathbf{w}\cdot\mathbf{x}+b=0$ es un **hiperplano**: un solo portero solo puede separar el espacio de señales en dos mitades con un corte recto.

## 2.2 De un portero a un sistema de porteros: las capas

Un portero basta para un bar pequeño. Para un antro grande, la decisión se reparte en un **sistema organizado de muchos porteros simples**:

* **Capa de entrada: la fila.** No juzga nada; solo registra la información de cada persona. Tiene tantas "neuronas" como características hay. No tiene parámetros.
* **Capas ocultas: los filtros internos.** Un primer filtro revisa lo básico; otro evalúa algo distinto con lo que le pasó el primero; otro mira el contexto… Cada portero toma decisiones simples, ninguno ve el panorama completo, y cada uno pasa su evaluación al siguiente nivel. Lo que fluye entre capas no son imágenes ni ideas: son **números transformados**.
* **Capa de salida: el gerente.** Recibe las evaluaciones de la última capa oculta y toma la decisión final: una probabilidad, una clase o un número.

Cuando todos los porteros de una capa reciben las señales de **todos** los de la capa anterior, la capa es **densa** (o totalmente conectada). Una red con varias capas ocultas es una **red profunda**. La **profundidad** (número de capas) permite construir evaluaciones cada vez más abstractas; el **ancho** (neuronas por capa) determina cuántos aspectos distintos se evalúan en cada nivel.

```python
def dibuja_red(capas, eje, titulo=""):
    xs = np.linspace(0, 1, len(capas))
    posiciones = []
    for x, n in zip(xs, capas):
        ys = np.linspace(0.5 - 0.08 * (n - 1) / 2, 0.5 + 0.08 * (n - 1) / 2, n)
        posiciones.append([(x, y) for y in ys])
    for capa_a, capa_b in zip(posiciones[:-1], posiciones[1:]):
        for (x0, y0) in capa_a:
            for (x1, y1) in capa_b:
                eje.plot([x0, x1], [y0, y1], color="gray", lw=0.6, zorder=1)
    colores = ["#9fc5e8"] + ["#f6b26b"] * (len(capas) - 2) + ["#93c47d"]
    for capa, color in zip(posiciones, colores):
        for (x, y) in capa:
            eje.scatter(x, y, s=500, color=color, edgecolor="k", zorder=2)
    for x, nombre in zip(xs, ["Entrada"] + [f"Oculta {i}" for i in range(1, len(capas) - 1)] + ["Salida"]):
        eje.text(x, 0.08, nombre, ha="center", fontsize=11)
    eje.set_xlim(-0.1, 1.1); eje.set_ylim(0, 1); eje.axis("off"); eje.set_title(titulo)

fig, ejes = plt.subplots(1, 2, figsize=(15, 5))
dibuja_red([3, 2, 3, 4], ejes[0], "Arquitectura 3-2-3-4")
dibuja_red([4, 6, 6, 6, 1], ejes[1], "Red profunda 4-6-6-6-1")
plt.show()
```

## 2.3 Contar parámetros

Cada neurona de una capa densa tiene **un peso por cada neurona de la capa anterior, más un sesgo**. Si la capa anterior tiene $n_k$ neuronas y la actual $n_{k+1}$, la capa aporta $n_{k+1}(n_k+1)$ parámetros. Para una red $n_0$-$n_1$-$\cdots$-$n_{R+1}$:

$$P = \sum_{k=0}^{R} n_{k+1}\,(n_k+1).$$

Para la arquitectura 3-2-3-4: $2(3+1) + 3(2+1) + 4(3+1) = 8 + 9 + 16 = 33$ parámetros. Comprobémoslo con Keras:

```python
def cuenta_parametros(capas):
    return sum(n_sig * (n_ant + 1) for n_ant, n_sig in zip(capas[:-1], capas[1:]))

modelo_3234 = keras.Sequential([keras.layers.Input(shape=(3,)),
                                keras.layers.Dense(2, activation="relu"),
                                keras.layers.Dense(3, activation="relu"),
                                keras.layers.Dense(4)])
print("Fórmula:", cuenta_parametros([3, 2, 3, 4]), "| Keras:", modelo_3234.count_params())
for capa in modelo_3234.layers:
    W, b = capa.get_weights()
    print(f"{capa.name:<8} pesos W: {W.shape}, sesgos b: {b.shape}")
```

> **Convención de Keras.** La matriz de pesos de una capa densa (`kernel`) tiene forma `(entradas, neuronas)`, de modo que la capa calcula $XW + \mathbf{b}$ para un lote $X$ con una instancia por fila. En muchos textos (y en el capítulo 3) se escribe $W\mathbf{x}+\mathbf{b}$ con $W$ de forma `(neuronas, entradas)`: es la misma operación, transpuesta.

El número de parámetros crece con el **producto** de anchos consecutivos: una red para imágenes de 224×224×3 con una primera capa densa de 1 000 neuronas tendría ¡150 millones de pesos solo en esa capa! Por eso las imágenes requieren arquitecturas especiales (capítulo 11).

```python
for capas in [[13, 32, 16, 1], [784, 300, 100, 10], [224 * 224 * 3, 1000, 10]]:
    print(f"{str(capas):<28} → {cuenta_parametros(capas):>13,} parámetros")
```

## 2.4 XOR: lo que un portero no puede y dos sí

Recordemos el problema que hundió al perceptrón: la función XOR. Ninguna recta separa $(0,1),(1,0)$ de $(0,0),(1,1)$. Pero una capa oculta con dos neuronas basta. Entrenemos una red 2-2-1 en Keras y veamos qué aprende cada neurona oculta:

```python
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float32")
y_xor = np.array([0, 1, 1, 0], dtype="float32")

keras.utils.set_random_seed(1)
red_xor = keras.Sequential([keras.layers.Input(shape=(2,)),
                            keras.layers.Dense(2, activation="tanh", name="oculta"),
                            keras.layers.Dense(1, activation="sigmoid", name="salida")])
red_xor.compile(optimizer=keras.optimizers.Adam(learning_rate=0.1), loss="binary_crossentropy")
red_xor.fit(X_xor, y_xor, epochs=300, verbose=0)
print("Probabilidades predichas:", red_xor.predict(X_xor, verbose=0).ravel().round(3))
```

```python
x0, x1 = np.meshgrid(np.linspace(-0.5, 1.5, 300), np.linspace(-0.5, 1.5, 300))
malla = np.c_[x0.ravel(), x1.ravel()].astype("float32")
ocultas = keras.Model(red_xor.inputs, red_xor.get_layer("oculta").output).predict(malla, verbose=0)
salida = red_xor.predict(malla, verbose=0).ravel()

fig, ejes = plt.subplots(1, 3, figsize=(17, 4.6))
for eje, valores, titulo in [(ejes[0], ocultas[:, 0], "Neurona oculta 1"), (ejes[1], ocultas[:, 1], "Neurona oculta 2"),
                             (ejes[2], salida, "Salida de la red: P(XOR = 1)")]:
    cs = eje.contourf(x0, x1, valores.reshape(x0.shape), levels=20, cmap="RdBu_r")
    eje.scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor, cmap="RdBu_r", s=150, edgecolor="k")
    eje.set_title(titulo); fig.colorbar(cs, ax=eje)
plt.tight_layout(); plt.show()
```

Cada neurona oculta traza **una recta** (una frontera suave). La neurona de salida **combina** ambas, y el resultado es una franja que separa correctamente las cuatro esquinas. Muchas decisiones simples, bien organizadas, producen comportamientos complejos: **ahí nacen las redes neuronales**.

### La geometría de las capas ReLU

Con activación ReLU, cada neurona de la primera capa oculta "se enciende" en un semiespacio y "se apaga" en el otro. Las fronteras de $n_1$ neuronas parten el plano en **regiones**, y dentro de cada región la red es una función **lineal**. Una red ReLU es, por tanto, una función **lineal por tramos**, con más tramos cuanto más ancha y profunda sea.

```python
keras.utils.set_random_seed(3)
red_relu = keras.Sequential([keras.layers.Input(shape=(2,)), keras.layers.Dense(6, activation="relu"),
                             keras.layers.Dense(6, activation="relu"), keras.layers.Dense(1)])
x0, x1 = np.meshgrid(np.linspace(-2, 2, 400), np.linspace(-2, 2, 400))
malla = np.c_[x0.ravel(), x1.ravel()].astype("float32")
capa1 = keras.Model(red_relu.inputs, red_relu.layers[0].output).predict(malla, verbose=0)
capa2 = keras.Model(red_relu.inputs, red_relu.layers[1].output).predict(malla, verbose=0)

def patron_activacion(A):
    codigos = (A > 0).astype(int) @ (2 ** np.arange(A.shape[1]))
    _, region = np.unique(codigos, return_inverse=True)
    return region.reshape(x0.shape), len(np.unique(codigos))

fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
for eje, A, titulo in [(ejes[0], capa1, "Después de 1 capa de 6 ReLU"), (ejes[1], np.c_[capa1, capa2], "Después de 2 capas de 6 ReLU")]:
    regiones, n = patron_activacion(A)
    eje.imshow(regiones, extent=(-2, 2, -2, 2), origin="lower", cmap="tab20", interpolation="nearest")
    eje.set_title(f"{titulo}: {n} regiones lineales"); eje.grid(False)
plt.tight_layout(); plt.show()
```

Cada color es una región donde el **patrón** de neuronas encendidas/apagadas es el mismo (y la red es lineal). La segunda capa vuelve a cortar cada región de la primera: la profundidad **multiplica** las regiones, mientras que el ancho solo las suma. Esta es una de las razones teóricas por las que las redes profundas son más expresivas que las anchas con el mismo número de parámetros.

## 2.5 Tres formas de construir modelos en Keras

### API secuencial

Para pilas simples de capas, una tras otra. Es la más usada:

```python
modelo_seq = keras.Sequential([
    keras.layers.Input(shape=(13,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1),
], name="secuencial")
modelo_seq.summary()
```

### API funcional

Permite topologías arbitrarias: varias entradas o salidas, ramas, conexiones que se saltan capas. Cada capa se **llama** como una función sobre un tensor. Por ejemplo, una arquitectura **"ancha y profunda"** (*wide & deep*, Cheng et al., 2016): parte de las entradas va directamente a la salida (camino "ancho", para patrones simples) y parte pasa por capas ocultas (camino "profundo", para patrones complejos).

```python
entrada = keras.layers.Input(shape=(13,), name="caracteristicas")
oculta1 = keras.layers.Dense(32, activation="relu")(entrada)
oculta2 = keras.layers.Dense(16, activation="relu")(oculta1)
concatenada = keras.layers.Concatenate()([entrada, oculta2])          # el camino ancho se une al profundo
salida = keras.layers.Dense(1, name="gasto")(concatenada)
modelo_func = keras.Model(inputs=entrada, outputs=salida, name="ancho_y_profundo")
modelo_func.summary()
```

### Subclases

Para máxima flexibilidad (comportamiento dinámico, bucles, condiciones), se hereda de `keras.Model` y se define el cálculo en `call`. Es el estilo habitual en PyTorch:

```python
class RedPorteros(keras.Model):
    def __init__(self, unidades=(32, 16), **kwargs):
        super().__init__(**kwargs)
        self.ocultas = [keras.layers.Dense(u, activation="relu") for u in unidades]
        self.salida = keras.layers.Dense(1)

    def call(self, x):
        for capa in self.ocultas:
            x = capa(x)
        return self.salida(x)

modelo_sub = RedPorteros(name="subclase")
modelo_sub(tf.zeros((1, 13)))           # se construye al recibir la primera entrada
print("Parámetros:", modelo_sub.count_params())
```

Probemos las tres con los datos de clientes del capítulo 1:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

clientes = pd.read_csv("data/clientes.csv")
X = clientes.drop(columns="gasto_total").to_numpy("float32")
y = clientes["gasto_total"].to_numpy("float32")
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.2, random_state=42)
esc = StandardScaler().fit(X_ent)
X_ent, X_pru = esc.transform(X_ent), esc.transform(X_pru)

for modelo in [modelo_seq, modelo_func, modelo_sub]:
    keras.utils.set_random_seed(0)
    modelo.compile(loss="mse", optimizer=keras.optimizers.Adam(0.01), metrics=["mae"])
    modelo.fit(X_ent, y_ent, epochs=80, batch_size=32, verbose=0)
    print(f"{modelo.name:<17} MAE de prueba = {modelo.evaluate(X_pru, y_pru, verbose=0)[1]:.1f}")
```

Las tres redes obtienen errores parecidos, y todas siguen por encima del MAE ≈ 29 de la regresión lineal del capítulo 1. La arquitectura, por sí sola, no resuelve el problema: con 456 ejemplos, el reto es **controlar el sobreajuste** (capítulos 7 y 10). La ventaja de la API funcional no está en este caso concreto, sino en que permite diseños que la secuencial no puede expresar: varias entradas o salidas, ramas paralelas, conexiones residuales…

## 2.6 Cómo aprende el sistema de porteros (intuición)

Los porteros no nacen sabiendo a quién dejar pasar. El primer día, con criterios al azar, entran personas que no debían y se quedan fuera otras que sí encajaban. Una red sin entrenar decide, pero decide mal. Aprender consiste en repetir, noche tras noche:

1. **Decidir**: los clientes pasan por todos los filtros y el gerente decide (**propagación hacia adelante**).
2. **Medir qué tan mal salió**: no basta con "hubo error"; hay grados (noche un poco mala, muy mala, desastrosa). Ese número es la **función de pérdida**.
3. **Repartir la responsabilidad hacia atrás**: ¿falló el filtro del contexto, el del estilo, el de la identificación? El error se detecta al final, pero la corrección se distribuye hacia atrás, a todos los porteros involucrados (**retropropagación**).
4. **Ajustar un poco**: cada portero modifica ligeramente sus criterios (pesos y sesgos). Ajustar demasiado rápido vuelve el sistema inestable; demasiado lento, nunca mejora (la **tasa de aprendizaje**).

Cada "noche" con un grupo de clientes es un **lote** (*batch*); pasar por todos los clientes del registro una vez es una **época**. Y la verdadera prueba no son los clientes conocidos, sino **gente nueva**: si el sistema funciona con ellos, **generalizó**; si solo funciona con los habituales, se **sobreajustó** (memorizó a los clientes en lugar de aprender criterios).

Los capítulos 3 a 6 convierten cada uno de estos pasos en matemáticas precisas.

## Resumen

* Una **neurona** calcula un juicio crudo $z = \mathbf{w}\cdot\mathbf{x}+b$ y lo transforma con una **activación**: $a = f(z)$. El perceptrón usa un escalón y solo traza fronteras rectas.
* Las neuronas se organizan en **capas**: entrada (sin parámetros), ocultas y salida. La **profundidad** es el número de capas; el **ancho**, las neuronas por capa.
* Una capa densa de $n_{k+1}$ neuronas sobre $n_k$ entradas tiene $n_{k+1}(n_k+1)$ parámetros.
* Una capa oculta basta para resolver XOR: neuronas simples combinadas producen fronteras complejas. Las redes ReLU son **lineales por tramos**, y la profundidad multiplica los tramos.
* Keras ofrece tres APIs: **secuencial** (pilas simples), **funcional** (grafos arbitrarios) y **subclases** (máxima flexibilidad).
* Aprender = propagar hacia adelante, medir la pérdida, retropropagar y ajustar un poco, durante muchas épocas.

## Ejercicios

1. ¿Cuántos parámetros tiene una red 10-50-20-3? ¿Y una 784-128-64-10?
2. Diseña a mano los pesos de una red 2-2-1 con activación escalón que calcule XOR.
3. ¿Por qué la capa de entrada no tiene parámetros?
4. Si duplicas el ancho de todas las capas ocultas de una red, ¿aproximadamente cómo cambia el número de parámetros?
5. **Práctica.** Construye con la API funcional un modelo con **dos entradas**: las 5 primeras columnas de `clientes.csv` pasan por dos capas ocultas, y las demás van directo a la capa de salida. Entrénalo y compáralo con el secuencial.
6. **Práctica.** Repite el experimento de las regiones lineales con capas de 12 neuronas, y con 4 capas de 6 neuronas. ¿Qué crece más rápido?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $50\cdot11 + 20\cdot51 + 3\cdot21 = 550+1020+63 = 1\,633$. Y $128\cdot785+64\cdot129+10\cdot65 = 100\,480+8\,256+650 = 109\,386$.
2. Por ejemplo, neurona 1 = OR: $\mathbf{w}=(1,1)$, $b=-0.5$; neurona 2 = AND: $\mathbf{w}=(1,1)$, $b=-1.5$; salida: $\mathbf{w}=(1,-1)$, $b=-0.5$.
3. Porque solo representa los datos de entrada; no hace ningún cálculo.
4. Los términos entre capas ocultas se cuadruplican (producto de dos anchos duplicados); los de la entrada y la salida se duplican. En redes con capas ocultas grandes, el total se multiplica casi por 4.
5. Usa dos `keras.layers.Input` y `keras.Model(inputs=[entrada_a, entrada_b], outputs=salida)`; al entrenar, pasa `[X[:, :5], X[:, 5:]]`.
6. Agregar capas suele multiplicar el número de regiones más rápido que agregar neuronas a una sola capa.
</details>
