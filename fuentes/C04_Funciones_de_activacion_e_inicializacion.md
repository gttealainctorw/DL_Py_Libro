# Capítulo 4. Funciones de activación e inicialización

La activación es el "criterio" de cada portero: la regla con la que transforma su juicio crudo $z$ en lo que comunica a la siguiente capa. Sin ella (o con una activación lineal), toda la red colapsaría en una sola transformación lineal, por muchas capas que tuviera. En este capítulo veremos:

* por qué las activaciones **deben ser no lineales**;
* el catálogo de activaciones: escalón, sigmoide, tanh, ReLU y sus variantes (Leaky ReLU, ELU, SELU), GELU, Swish y softmax;
* el problema de los **gradientes que se desvanecen o explotan** y por qué ReLU lo alivió;
* las **neuronas ReLU muertas**;
* la **geometría** de una red ReLU: funciones lineales por tramos;
* la **inicialización** de los pesos (Glorot y He) y por qué importa tanto;
* cómo elegir la activación de la **capa de salida** según el problema.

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

## 4.1 ¿Por qué no lineal?

Si todas las capas usan la identidad, $f(t) = t$, la red es

$$\hat{\mathbf{y}} = W_{out}(\cdots W_2(W_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2\cdots)+\mathbf{b}_{out} = \underbrace{W_{out}\cdots W_2W_1}_{W}\,\mathbf{x} + \mathbf{b},$$

una **regresión lineal** disfrazada. Lo mismo ocurre con cualquier activación afín $f(t) = \alpha t+\beta$. Para que añadir capas sirva de algo, $f$ tiene que doblar el espacio. Comprobémoslo con un problema no lineal sencillo, las dos lunas:

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

def red_lunas(activacion, capas=3, neuronas=16):
    m = keras.Sequential([keras.layers.Input(shape=(2,))] +
                         [keras.layers.Dense(neuronas, activation=activacion) for _ in range(capas)] +
                         [keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    m.fit(X_tr, y_tr, epochs=100, batch_size=32, verbose=0)
    return m

modelos = {act: red_lunas(act) for act in ["linear", "relu"]}
fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5))
xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 200), np.linspace(-1, 1.5, 200))
for eje, (act, m) in zip(ejes, modelos.items()):
    zz = m.predict(np.c_[xx.ravel(), yy.ravel()], verbose=0).reshape(xx.shape)
    eje.contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.6)
    eje.scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap="RdBu", edgecolor="k", s=15)
    exactitud = m.evaluate(X_te, y_te, verbose=0)[1]
    eje.set_title(f"3 capas ocultas, activación '{act}': exactitud {exactitud:.3f}")
plt.tight_layout(); plt.show()
```

Con tres capas ocultas lineales, la frontera sigue siendo una **recta**. Con ReLU, la red dibuja una frontera curva que sigue las lunas.

## 4.2 El catálogo de activaciones

| Nombre | $f(t)$ | $f'(t)$ | Rango | Comentarios |
|---|---|---|---|---|
| Escalón | $1$ si $t\ge0$; $0$ si no | $0$ (casi en todas partes) | $\{0,1\}$ | El perceptrón original; **no se puede entrenar con gradientes** |
| Sigmoide | $\sigma(t) = \frac{1}{1+e^{-t}}$ | $\sigma(t)(1-\sigma(t))\le\frac14$ | $(0,1)$ | Salida de clasificación binaria; se satura |
| Tangente hiperbólica | $\tanh t = 2\sigma(2t)-1$ | $1-\tanh^2t\le1$ | $(-1,1)$ | Centrada en cero; se satura; común en RNN |
| ReLU | $\max(0,t)$ | $1$ si $t>0$; $0$ si $t<0$ | $[0,\infty)$ | El estándar en capas ocultas; barata; no se satura para $t>0$ |
| Leaky ReLU | $\max(\alpha t, t)$, $\alpha\approx0.01$–$0.3$ | $1$ o $\alpha$ | $\mathbb{R}$ | Evita neuronas muertas |
| ELU | $t$ si $t\ge0$; $\alpha(e^t-1)$ si no | $1$ o $\alpha e^t$ | $(-\alpha,\infty)$ | Suave, salidas con media cercana a cero |
| SELU | $\lambda\,\text{ELU}_\alpha(t)$, $\lambda\approx1.0507$, $\alpha\approx1.6733$ | | $(-\lambda\alpha,\infty)$ | Autonormalizante en redes densas secuenciales |
| GELU | $t\,\Phi(t)$ ($\Phi$ = normal acumulada) | | $\approx(-0.17,\infty)$ | Usada en los Transformers (BERT, GPT) |
| Swish / SiLU | $t\,\sigma(t)$ | | $\approx(-0.28,\infty)$ | Suave y no monótona; buena en redes profundas |
| Softmax | $\frac{e^{t_i}}{\sum_je^{t_j}}$ (vectorial) | | simplex | Salida de clasificación multiclase |

```python
t = np.linspace(-5, 5, 500)
activaciones = ["sigmoid", "tanh", "relu", "leaky_relu", "elu", "selu", "gelu", "silu"]
fig, ejes = plt.subplots(2, 4, figsize=(14, 6), sharex=True)
tt = tf.constant(t, dtype=tf.float32)
for eje, nombre in zip(ejes.ravel(), activaciones):
    f = keras.activations.get(nombre)
    with tf.GradientTape() as cinta:
        cinta.watch(tt)
        valores = f(tt)
    derivada = cinta.gradient(valores, tt)
    eje.plot(t, valores.numpy(), label="f(t)", lw=2)
    eje.plot(t, derivada.numpy(), "--", label="f'(t)")
    eje.axhline(0, color="k", lw=0.5); eje.axvline(0, color="k", lw=0.5)
    eje.set_title(nombre); eje.set_ylim(-2, 3)
ejes[0, 0].legend()
plt.suptitle("Activaciones (línea continua) y sus derivadas (línea discontinua)"); plt.tight_layout(); plt.show()
```

Observa las derivadas: la de la sigmoide nunca pasa de $0.25$ y la de tanh, de $1$; ambas tienden a **cero** cuando $|t|$ crece (**saturación**). La de ReLU vale exactamente $1$ para todo $t>0$.

### La sigmoide y la tanh

La sigmoide fue la activación por defecto durante décadas porque es suave, acotada y se interpreta como probabilidad. Sus derivadas son elegantes:

$$\sigma'(t) = \frac{e^{-t}}{(1+e^{-t})^2} = \sigma(t)\big(1-\sigma(t)\big),\qquad\tanh'(t) = 1-\tanh^2(t).$$

Tienen dos problemas: **se saturan** (para $|t|$ grande la derivada es prácticamente cero, y la neurona deja de aprender) y la sigmoide **no está centrada en cero** (todas sus salidas son positivas, lo que hace que los gradientes de los pesos de la siguiente capa tengan todos el mismo signo y el descenso avance en zigzag). La tanh corrige lo segundo, por eso suele ser preferible a la sigmoide en capas ocultas.

### ReLU: sencilla y eficaz

$$\text{ReLU}(t) = \max(0,t).$$

Su adopción (alrededor de 2010–2012) fue uno de los ingredientes del renacimiento del aprendizaje profundo:

* **No se satura** para $t>0$: la derivada es $1$, así que los gradientes no se encogen al atravesar capas activas.
* Es **barata**: una comparación, sin exponenciales.
* Produce activaciones **dispersas**: muchas neuronas valen exactamente cero, lo que hace las representaciones más simples.

Su punto débil son las **neuronas muertas** (sección 4.4). Las variantes Leaky ReLU, ELU, SELU, GELU y Swish dan un pequeño gradiente para $t<0$.

### Softmax

Para clasificación con $K$ clases, la capa de salida tiene $K$ neuronas y la softmax convierte sus juicios crudos (*logits*) en probabilidades:

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^Ke^{z_j}},\qquad\frac{\partial\,\text{softmax}_i}{\partial z_j} = \text{softmax}_i(\delta_{ij}-\text{softmax}_j).$$

Es invariante a sumar una constante a todos los logits, lo que permite calcularla de forma estable restando $\max_j z_j$:

```python
def softmax_ingenua(z):
    return np.exp(z) / np.exp(z).sum()

def softmax_estable(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("Ingenua:", softmax_ingenua(z))
print("Estable:", softmax_estable(z))
print("Keras:  ", keras.activations.softmax(tf.constant([z])).numpy()[0])
```

## 4.3 Gradientes que se desvanecen y que explotan

Recordemos la ecuación de la retropropagación: $\boldsymbol\delta_r = f_r'(\mathbf{z}_r)\odot W_{r+1}^T\boldsymbol\delta_{r+1}$. Desenrollándola, la señal de error que llega a la capa 1 es un **producto** de $R$ factores:

$$\boldsymbol\delta_1 \approx \Big(\prod_{r=1}^{R}\text{diag}(f_r'(\mathbf{z}_r))\,W_{r+1}^T\Big)\boldsymbol\delta_{out}.$$

Si cada factor "encoge" la señal (por ejemplo, $f'\le0.25$ con la sigmoide y pesos pequeños), el producto decae **exponencialmente** con la profundidad: las primeras capas casi no reciben gradiente y no aprenden. Si cada factor la "agranda", el producto **explota**. Este fue el gran obstáculo para entrenar redes profundas antes de 2010.

Medimos la norma del gradiente que llega a cada capa en una red de 20 capas, con distintas activaciones:

```python
X_ruido = np.random.default_rng(0).normal(size=(256, 50)).astype("float32")
y_ruido = np.random.default_rng(1).normal(size=(256, 1)).astype("float32")

def normas_gradiente(activacion, inicializador, capas=20, neuronas=50):
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(50,))] +
                         [keras.layers.Dense(neuronas, activation=activacion, kernel_initializer=inicializador) for _ in range(capas)] +
                         [keras.layers.Dense(1)])
    with tf.GradientTape() as cinta:
        perdida = tf.reduce_mean((m(X_ruido) - y_ruido) ** 2)
    gradientes = cinta.gradient(perdida, [capa.kernel for capa in m.layers[:-1]])
    return [float(tf.norm(g)) for g in gradientes]

configuraciones = {
    "sigmoide + Glorot": ("sigmoid", "glorot_uniform"),
    "tanh + Glorot": ("tanh", "glorot_uniform"),
    "ReLU + Glorot": ("relu", "glorot_uniform"),
    "ReLU + He": ("relu", "he_normal"),
    "ReLU + N(0, 0.5²)": ("relu", keras.initializers.RandomNormal(stddev=0.5)),
}
normas = pd.DataFrame({nombre: normas_gradiente(*cfg) for nombre, cfg in configuraciones.items()},
                      index=range(1, 21))
normas.plot(logy=True, marker="o", ms=3)
plt.xlabel("Capa (1 = la más cercana a la entrada)"); plt.ylabel("‖∂L/∂W‖ (escala log)")
plt.title("Norma del gradiente por capa en una red de 20 capas"); plt.show()
print(normas.iloc[[0, 9, 19]].map(lambda v: f"{v:.2e}"))
```

La tabla cuenta la historia:

* Con la **sigmoide**, el gradiente se encoge varios órdenes de magnitud de la última capa a la primera: **se desvanece**.
* Con **ReLU + N(0, 0.5²)** (pesos unas 2.5 veces más grandes de lo recomendable) **explota**: crece muchos órdenes de magnitud. Con $N(0,1)$ ni siquiera cabe en un número de punto flotante (`inf`).
* Con **ReLU + Glorot** es estable pero pequeño: Glorot no compensa que ReLU anula la mitad de la señal.
* Con **tanh + Glorot** y **ReLU + He**, el gradiente se mantiene en el mismo orden de magnitud en todas las capas. La activación y la **inicialización** tienen que ir de la mano.

## 4.4 Neuronas ReLU muertas

Si el juicio crudo de una neurona ReLU es negativo **para todos los ejemplos** de entrenamiento, su salida es siempre cero y su derivada también: no recibe gradiente y nunca se recupera. Está **muerta**. Ocurre sobre todo con tasas de aprendizaje grandes: un paso brusco puede empujar los sesgos a valores muy negativos.

Provoquémoslo deliberadamente. Simulamos ese "paso brusco" inicializando los sesgos de la capa oculta en $-5$: con las entradas de las lunas (que viven aproximadamente en $[-1.5, 2.5]$) y pesos pequeños, **todas** las neuronas quedan con $z<0$ para todos los ejemplos. Después entrenamos con una ReLU y con una Leaky ReLU (que en Keras tiene pendiente $0.2$ para $t<0$):

```python
def fraccion_muertas(modelo, X):
    """Fracción de neuronas de la primera capa oculta cuya salida es <= 0 para todos los ejemplos."""
    z = modelo.layers[0](X)
    return float(tf.reduce_mean(tf.cast(tf.reduce_max(z, axis=0) <= 0, tf.float32)))

X_l = X_tr.astype("float32")
for act in ["relu", "leaky_relu"]:
    keras.utils.set_random_seed(3)
    m = keras.Sequential([keras.layers.Input(shape=(2,)),
                          keras.layers.Dense(32, activation=act, bias_initializer=keras.initializers.Constant(-5.0)),
                          keras.layers.Dense(32, activation="relu"),
                          keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    antes = fraccion_muertas(m, X_l)
    m.fit(X_tr, y_tr, epochs=100, batch_size=32, verbose=0)
    print(f"{act:<10} neuronas con salida ≤ 0 en todos los ejemplos: antes {antes:.0%}, después {fraccion_muertas(m, X_l):.0%};"
          f"  exactitud de prueba = {m.evaluate(X_te, y_te, verbose=0)[1]:.3f}")
```

La red ReLU **no puede salir** del agujero: sus 32 neuronas siguen muertas después de 100 épocas, la red ignora por completo la entrada y su exactitud es la de lanzar una moneda. La Leaky ReLU, en cambio, sigue recibiendo un gradiente (multiplicado por $0.2$) aunque $z<0$: un tercio de sus neuronas vuelve a activarse, y las demás, aunque sigan en la zona negativa, **siguen transmitiendo información** (con pendiente $0.2$ no son constantes). La red aprende sin problema. Por eso Leaky ReLU (o ELU, GELU…) es una alternativa sensata cuando sospechas este problema. Las otras dos defensas son una tasa de aprendizaje razonable y una buena inicialización.

## 4.5 La geometría de las redes ReLU

Una red con activaciones ReLU (y salida lineal) es una **función continua lineal por tramos**: cada neurona oculta "dobla" el espacio a lo largo del hiperplano $\mathbf{w}\cdot\mathbf{x}+b = 0$, y la red divide el espacio de entrada en **regiones** dentro de las cuales es una función afín. Más neuronas y más capas significan más regiones y, por tanto, funciones más flexibles.

Lo vemos en una dimensión: ajustamos $\sin(3x)$ con redes ReLU de distinto tamaño y marcamos los "codos":

```python
x1 = np.linspace(-2, 2, 400).reshape(-1, 1).astype("float32")
y1 = np.sin(3 * x1)
fig, ejes = plt.subplots(1, 3, figsize=(14, 4))
for eje, neuronas in zip(ejes, [3, 8, 32]):
    keras.utils.set_random_seed(1)
    m = keras.Sequential([keras.layers.Input(shape=(1,)), keras.layers.Dense(neuronas, activation="relu"), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(0.02), loss="mse")
    m.fit(x1, y1, epochs=600, batch_size=400, verbose=0)
    W, b = m.layers[0].get_weights()
    codos = (-b / W[0])[(np.abs(W[0]) > 1e-6) & (np.abs(-b / W[0]) < 2)]
    eje.plot(x1, y1, "k:", label="sin(3x)")
    eje.plot(x1, m.predict(x1, verbose=0), lw=2, label="red ReLU")
    for c in codos: eje.axvline(c, color="tab:red", alpha=0.3)
    eje.set_title(f"{neuronas} neuronas ReLU: {len(codos)} codos en [-2, 2]"); eje.legend(fontsize=8)
plt.tight_layout(); plt.show()
```

Cada línea roja es el punto donde una neurona "cambia de opinión" ($z = 0$). Entre dos codos consecutivos, la red es exactamente una recta.

**La profundidad multiplica las regiones.** Una capa de $n$ neuronas ReLU en una dimensión produce a lo más $n+1$ tramos. Pero componiendo capas, el número de tramos puede crecer **exponencialmente** con la profundidad: la función "diente de sierra" $g(x) = 2\,\text{ReLU}(x) - 4\,\text{ReLU}(x-\tfrac12)$ en $[0,1]$ usa 2 neuronas, y su composición $g\circ g\circ\cdots\circ g$ ($L$ veces) tiene $2^L$ tramos con solo $2L$ neuronas. Una red poco profunda necesitaría $\approx2^L$ neuronas para lo mismo.

```python
relu = lambda v: np.maximum(0, v)
g = lambda v: 2 * relu(v) - 4 * relu(v - 0.5)
x = np.linspace(0, 1, 2001)
fig, ejes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
y_comp = x
for L, eje in enumerate(ejes, start=1):
    y_comp = g(y_comp)
    eje.plot(x, y_comp); eje.set_title(f"{L} capa(s), {2 * L} neuronas: {2 ** L} tramos")
plt.tight_layout(); plt.show()
```

Esta es una de las justificaciones teóricas de por qué la **profundidad** ayuda: con pocos parámetros, una red profunda puede representar funciones muy "onduladas" que una red ancha y poco profunda solo lograría con muchísimas neuronas.

## 4.6 Inicialización de los pesos

¿Con qué valores empiezan los pesos? No pueden ser **todos iguales** (por ejemplo, cero): por simetría, todas las neuronas de una capa calcularían lo mismo, recibirían el mismo gradiente y seguirían siendo iguales para siempre. Hay que **romper la simetría** con valores aleatorios. Pero ¿de qué tamaño?

### El argumento de la varianza

Considera una neurona con $n_{in}$ entradas independientes, de media cero y varianza $\text{Var}(a)$, y pesos independientes de media cero y varianza $\text{Var}(w)$. Entonces

$$\text{Var}(z) = \text{Var}\Big(\sum_{s=1}^{n_{in}}w_sa_s\Big) = n_{in}\,\text{Var}(w)\,\text{Var}(a).$$

Para que la señal no crezca ni se encoja al atravesar las capas queremos $\text{Var}(z)\approx\text{Var}(a)$, es decir, $\text{Var}(w)\approx1/n_{in}$. Un razonamiento simétrico para la propagación **hacia atrás** pide $\text{Var}(w)\approx1/n_{out}$. Los esquemas clásicos son compromisos:

| Esquema | Varianza de los pesos | Para activaciones |
|---|---|---|
| **Glorot / Xavier** (2010) | $\frac{2}{n_{in}+n_{out}}$ | Sigmoide, tanh, softmax, lineal |
| **He / Kaiming** (2015) | $\frac{2}{n_{in}}$ | ReLU y variantes |
| **LeCun** (1998) | $\frac{1}{n_{in}}$ | SELU |

El factor $2$ de He compensa que ReLU anula, en promedio, la mitad de las entradas. En Keras, `Dense` usa `glorot_uniform` por omisión; para capas ReLU profundas conviene `kernel_initializer="he_normal"`. Los sesgos se inicializan en cero.

Observemos cómo se propaga la señal **hacia adelante** (la desviación estándar de las activaciones de cada capa) en una red de 30 capas ReLU:

```python
X_senal = np.random.default_rng(5).normal(size=(1000, 100)).astype("float32")
fig, eje = plt.subplots()
for nombre, inic in [("N(0, 0.01²)", keras.initializers.RandomNormal(stddev=0.01)),
                     ("N(0, 1)", keras.initializers.RandomNormal(stddev=1.0)),
                     ("Glorot", "glorot_normal"), ("He", "he_normal")]:
    keras.utils.set_random_seed(0)
    a = X_senal; desviaciones = []
    for _ in range(30):
        a = keras.layers.Dense(100, activation="relu", kernel_initializer=inic)(a)
        desviaciones.append(float(tf.math.reduce_std(a)))
    eje.plot(range(1, 31), desviaciones, marker="o", ms=3, label=nombre)
eje.set_yscale("log"); eje.set_xlabel("Capa"); eje.set_ylabel("Desv. estándar de las activaciones (log)")
eje.set_title("Propagación hacia adelante en 30 capas ReLU"); eje.legend(); plt.show()
```

Pesos demasiado pequeños apagan la señal; demasiado grandes la hacen explotar. Glorot la encoge poco a poco (con ReLU pierde la mitad de la varianza en cada capa); He la mantiene estable.

### Efecto en el entrenamiento

```python
from sklearn.datasets import load_digits
digitos = load_digits()
Xd = (digitos.data / 16).astype("float32"); yd = digitos.target
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=42)

historias = {}
for nombre, act, inic in [("sigmoide + Glorot", "sigmoid", "glorot_uniform"), ("ReLU + N(0, 0.01²)", "relu", keras.initializers.RandomNormal(stddev=0.01)),
                          ("ReLU + He", "relu", "he_normal"), ("SELU + LeCun", "selu", "lecun_normal")]:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(64,))] +
                         [keras.layers.Dense(64, activation=act, kernel_initializer=inic) for _ in range(10)] +
                         [keras.layers.Dense(10, activation="softmax")])
    m.compile(optimizer=keras.optimizers.SGD(learning_rate=0.05), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    historias[nombre] = m.fit(Xd_tr, yd_tr, epochs=40, batch_size=64, validation_data=(Xd_te, yd_te), verbose=0).history

fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
for nombre, h in historias.items():
    ejes[0].plot(h["loss"], label=nombre); ejes[1].plot(h["val_accuracy"], label=nombre)
ejes[0].set_title("Pérdida de entrenamiento"); ejes[1].set_title("Exactitud de validación"); ejes[0].legend()
for e in ejes: e.set_xlabel("Época")
plt.tight_layout(); plt.show()
print({nombre: round(h["val_accuracy"][-1], 3) for nombre, h in historias.items()})
```

Con 10 capas ocultas y SGD simple, la red sigmoide y la red ReLU con pesos diminutos tardan mucho en arrancar (o no arrancan), mientras que ReLU + He y SELU + LeCun aprenden desde las primeras épocas. Mismos datos, misma arquitectura, mismo optimizador: solo cambia cómo empiezan los pesos y qué criterio usa cada portero.

## 4.7 La activación de la capa de salida

La activación de la última capa no es una elección de estilo: la dicta **el tipo de respuesta** que queremos.

| Problema | Neuronas de salida | Activación de salida | Pérdida (capítulo 5) |
|---|---|---|---|
| Regresión (cualquier real) | 1 por variable | lineal | MSE, MAE, Huber |
| Regresión positiva | 1 por variable | softplus / exp / ReLU | MSE, Poisson |
| Regresión acotada en $[0,1]$ | 1 por variable | sigmoide | MSE, BCE |
| Clasificación binaria | 1 | sigmoide | entropía cruzada binaria |
| Multietiqueta (varias a la vez) | 1 por etiqueta | sigmoide | entropía cruzada binaria |
| Multiclase (una de $K$) | $K$ | softmax | entropía cruzada categórica |

## 4.8 Recomendaciones prácticas

* **Capas ocultas**: empieza con **ReLU** + inicialización **He**. Si sospechas de neuronas muertas, prueba Leaky ReLU o ELU. En redes muy profundas o Transformers, GELU o Swish suelen rendir algo mejor. SELU con LeCun en redes densas secuenciales sin *batch normalization* ni *dropout* clásico.
* **Evita** la sigmoide en capas ocultas profundas; tanh sigue siendo habitual en redes recurrentes (capítulo 12).
* **Capa de salida**: según la tabla anterior.
* Una regla práctica de rendimiento citada a menudo: SELU > ELU > Leaky ReLU > ReLU > tanh > sigmoide, pero las diferencias son pequeñas frente a otras decisiones (datos, arquitectura, regularización, tasa de aprendizaje). ReLU es rápida y casi siempre "suficientemente buena".

## Resumen

* Sin activaciones no lineales, una red profunda equivale a un modelo lineal.
* Las activaciones saturantes (sigmoide, tanh) tienen derivadas pequeñas lejos del origen; en redes profundas provocan **gradientes que se desvanecen**. Pesos demasiado grandes provocan **gradientes que explotan**.
* ReLU no se satura para $t>0$ y es barata, pero puede producir **neuronas muertas**; Leaky ReLU, ELU, SELU, GELU y Swish las evitan.
* Una red ReLU es una función **lineal por tramos**; la profundidad puede multiplicar exponencialmente el número de tramos.
* La **inicialización** debe mantener la varianza de la señal: Glorot para sigmoide/tanh, He para ReLU, LeCun para SELU.
* La activación de la **salida** depende del tipo de respuesta: lineal, sigmoide o softmax.

## Ejercicios

1. Demuestra que $\sigma'(t) = \sigma(t)(1-\sigma(t))$ y que su máximo es $\tfrac14$, en $t = 0$.
2. Demuestra que $\tanh t = 2\sigma(2t)-1$.
3. Si una red tiene 10 capas sigmoides y en cada una $\|W\|\approx1$, ¿por qué factor (aproximado, en el mejor de los casos) se reduce el gradiente desde la salida hasta la primera capa?
4. Explica por qué inicializar todos los pesos a cero impide aprender, pero inicializar los **sesgos** a cero no causa problema.
5. ¿Por qué la softmax con dos clases es equivalente a la sigmoide? (Pista: $\text{softmax}(z_1,z_2)_1 = \sigma(z_1-z_2)$).
6. **Práctica.** Repite el experimento de la sección 4.6 con `Dense(..., activation="relu")` y `kernel_initializer="he_normal"`, pero con 30 capas. ¿Sigue aprendiendo? ¿Y con `glorot_uniform`?
7. **Práctica.** Ajusta $f(x) = |x|$ en $[-1,1]$ con una red de **2 neuronas ReLU**. ¿Puede representarla exactamente? Encuentra los pesos a mano.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\sigma'(t) = e^{-t}/(1+e^{-t})^2 = \frac{1}{1+e^{-t}}\cdot\frac{e^{-t}}{1+e^{-t}} = \sigma(1-\sigma)$. El producto $p(1-p)$ es máximo en $p = \tfrac12$, es decir, $t = 0$.
2. $2\sigma(2t)-1 = \frac{2}{1+e^{-2t}}-1 = \frac{1-e^{-2t}}{1+e^{-2t}} = \frac{e^t-e^{-t}}{e^t+e^{-t}}$.
3. En el mejor caso cada capa multiplica por $\le\tfrac14$: $(1/4)^{10}\approx10^{-6}$.
4. Con pesos iguales, todas las neuronas de una capa son idénticas y reciben gradientes idénticos (simetría). Los sesgos en cero no importan porque la aleatoriedad de los pesos ya rompe la simetría.
5. $\frac{e^{z_1}}{e^{z_1}+e^{z_2}} = \frac{1}{1+e^{-(z_1-z_2)}}$.
6. Con He suele seguir aprendiendo; con Glorot la señal se encoge en cada capa ReLU y el aprendizaje es mucho más lento.
7. Sí: $|x| = \text{ReLU}(x)+\text{ReLU}(-x)$, con pesos ocultos $(1,-1)$, sesgos $0$ y pesos de salida $(1,1)$.
</details>
