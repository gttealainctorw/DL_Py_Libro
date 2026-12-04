# Capítulo 5. Funciones de pérdida

La función de pérdida es la forma en que le decimos a la red **qué significa equivocarse**. En la analogía del antro, es el criterio con el que el dueño evalúa al gerente al final de la noche: ¿es igual de grave dejar entrar a un cliente problemático que rechazar a uno bueno? ¿Un error de 100 pesos en la predicción del gasto es diez veces peor que uno de 10, o cien veces peor? Cada respuesta corresponde a una pérdida distinta, y la red aprenderá cosas distintas con cada una.

En este capítulo:

* distinguiremos **pérdida**, **función de costo** y **métrica**;
* estudiaremos las pérdidas de regresión: **MSE**, **MAE**, **Huber**, **log-cosh** y la **pérdida cuantílica**;
* derivaremos las pérdidas de clasificación (**entropía cruzada binaria y categórica**) a partir de la **máxima verosimilitud**;
* veremos por qué conviene trabajar con **logits** (`from_logits=True`) por estabilidad numérica;
* y escribiremos **pérdidas personalizadas** en Keras.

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

## 5.1 Pérdida, costo y métrica

* La **pérdida** $\ell(y,\hat y)$ mide el error en **un** ejemplo.
* La **función de costo** (o *pérdida empírica*) es su promedio sobre un conjunto (o un mini-lote), más posibles términos de regularización:
  $$J(\boldsymbol\theta) = \frac1n\sum_{k=1}^n\ell\big(y^{(k)},\hat y^{(k)}(\boldsymbol\theta)\big) + \lambda\,\Omega(\boldsymbol\theta).$$
  Es lo que el optimizador **minimiza**; debe ser **diferenciable** (al menos casi en todas partes).
* Una **métrica** es lo que a nosotros nos importa para evaluar el modelo: exactitud, F1, RMSE en pesos, AUC… No tiene por qué ser diferenciable (la exactitud no lo es: es escalonada) y no se usa para entrenar.

Lo ideal es que la pérdida sea un buen **sustituto diferenciable** de la métrica. En Keras, la primera va en `loss=` y las segundas en `metrics=`.

## 5.2 Pérdidas para regresión

Sea $e = y-\hat y$ el residuo.

| Pérdida | $\ell(e)$ | Derivada $\partial\ell/\partial\hat y$ | Predice la… | Robusta a atípicos |
|---|---|---|---|---|
| **MSE** (cuadrática) | $e^2$ | $-2e$ | media condicional | No |
| **MAE** (absoluta) | $|e|$ | $-\text{sign}(e)$ | mediana condicional | Sí |
| **Huber** ($\delta$) | $\frac12e^2$ si $|e|\le\delta$; $\delta(|e|-\frac\delta2)$ si no | $-e$ o $-\delta\,\text{sign}(e)$ | entre media y mediana | Sí |
| **Log-cosh** | $\log\cosh e$ | $-\tanh e$ | parecida a Huber | Sí |
| **Cuantílica** ($\tau$) | $\max(\tau e,\ (\tau-1)e)$ | $-\tau$ o $1-\tau$ | cuantil $\tau$ | Sí |

```python
e = np.linspace(-4, 4, 400)
perdidas = {
    "MSE": e ** 2,
    "MAE": np.abs(e),
    "Huber (δ=1)": np.where(np.abs(e) <= 1, 0.5 * e ** 2, np.abs(e) - 0.5),
    "log-cosh": np.log(np.cosh(e)),
    "cuantílica (τ=0.9)": np.maximum(0.9 * e, -0.1 * e),
}
fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
for nombre, valores in perdidas.items():
    ejes[0].plot(e, valores, label=nombre); ejes[1].plot(e, np.gradient(valores, e), label=nombre)
ejes[0].set_ylim(0, 6); ejes[0].set_title("Pérdida ℓ(e)"); ejes[1].set_title("Derivada respecto a e (fuerza de la corrección)")
for eje in ejes: eje.set_xlabel("residuo e = y − ŷ"); eje.legend(fontsize=8)
plt.tight_layout(); plt.show()
```

La derivada es la "fuerza" con la que cada ejemplo tira de los parámetros. Con MSE, un residuo de 10 tira diez veces más fuerte que uno de 1: los **atípicos dominan** el entrenamiento. Con MAE, todos tiran con la misma fuerza. Huber y log-cosh combinan lo mejor de ambas: cuadráticas cerca de cero (suaves y con gradiente que se reduce al acercarse al mínimo) y lineales lejos (robustas).

### ¿Qué estima cada pérdida?

Un resultado clave: si minimizamos la pérdida esperada eligiendo una constante $c$,

* con MSE, $\mathbb{E}[(Y-c)^2]$ se minimiza en $c = \mathbb{E}[Y]$ (la **media**): derivando, $-2\mathbb{E}[Y-c] = 0$;
* con MAE, $\mathbb{E}|Y-c|$ se minimiza en la **mediana**: la derivada es $P(Y<c)-P(Y>c)$, que vale cero cuando la mitad de la masa queda a cada lado;
* con la pérdida cuantílica de nivel $\tau$, en el **cuantil** $\tau$: la derivada es $(1-\tau)P(Y<c)-\tau P(Y>c) = 0\iff P(Y<c) = \tau$.

Una red flexible hace esto **para cada $\mathbf{x}$**: con MSE aprende $\mathbb{E}[Y\mid\mathbf{x}]$, con MAE la mediana condicional y con la cuantílica el cuantil condicional. Lo comprobamos con datos cuyo ruido es **asimétrico** (exponencial, con cola larga a la derecha):

```python
rng = np.random.default_rng(0)
x = rng.uniform(0, 4, 3000).astype("float32").reshape(-1, 1)
y = (np.sin(1.5 * x[:, 0]) + rng.exponential(scale=0.5 + 0.4 * x[:, 0])).astype("float32")

def cuantilica(tau):
    def perdida(y_true, y_pred):
        e = y_true - y_pred
        return tf.reduce_mean(tf.maximum(tau * e, (tau - 1) * e))
    return perdida

def ajusta(perdida):
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(1,)), keras.layers.Dense(32, activation="relu"),
                          keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(0.01), loss=perdida)
    m.fit(x, y, epochs=60, batch_size=128, verbose=0)
    return m

xs = np.linspace(0, 4, 200).reshape(-1, 1).astype("float32")
plt.scatter(x, y, s=3, alpha=0.2, color="gray")
for nombre, perdida in [("MSE → media", "mse"), ("MAE → mediana", "mae"),
                        ("cuantílica τ=0.1", cuantilica(0.1)), ("cuantílica τ=0.9", cuantilica(0.9))]:
    plt.plot(xs, ajusta(perdida).predict(xs, verbose=0), lw=2.5, label=nombre)
plt.plot(xs, np.sin(1.5 * xs) + (0.5 + 0.4 * xs), "k--", lw=1, label="media verdadera")
plt.plot(xs, np.sin(1.5 * xs) + np.log(2) * (0.5 + 0.4 * xs), "k:", lw=1, label="mediana verdadera")
plt.legend(fontsize=8); plt.title("La misma red con distintas pérdidas"); plt.show()
```

Con ruido asimétrico, la media queda **por encima** de la mediana; las cuantílicas de nivel 0.1 y 0.9 dibujan una **banda de predicción** del 80 %, cuya anchura crece con $x$ (porque el ruido crece). ¡Una red con dos salidas y pérdida cuantílica da intervalos de predicción, no solo predicciones puntuales!

### Efecto de los atípicos

Contaminamos el 5 % de un conjunto con valores extremos y comparamos:

```python
rng = np.random.default_rng(1)
x_a = rng.uniform(-2, 2, 1000).astype("float32").reshape(-1, 1)
y_a = (2 * x_a[:, 0] + 1 + rng.normal(0, 0.3, 1000)).astype("float32")
atipicos = rng.choice(1000, 50, replace=False)
y_a[atipicos] += rng.uniform(15, 30, 50)

xs = np.array([[-2.0], [2.0]], dtype="float32")
plt.scatter(x_a, y_a, s=5, alpha=0.4, color="gray")
for nombre, perdida in [("MSE", "mse"), ("MAE", "mae"), ("Huber", keras.losses.Huber(delta=1.0)), ("log-cosh", "log_cosh")]:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(1,)), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(0.05), loss=perdida)
    m.fit(x_a, y_a, epochs=100, batch_size=64, verbose=0)
    w, b = (v.ravel()[0] for v in m.layers[0].get_weights())
    plt.plot(xs, m.predict(xs, verbose=0), lw=2, label=f"{nombre}: ŷ = {w:.2f}x + {b:.2f}")
plt.ylim(-6, 32); plt.legend(); plt.title("Recta verdadera: y = 2x + 1, con 5 % de atípicos"); plt.show()
```

MSE "se va" hacia los atípicos (el intercepto sube mucho); MAE, Huber y log-cosh se mantienen cerca de la recta verdadera.

### Conexión con la verosimilitud

Las pérdidas no son arbitrarias: corresponden a **supuestos sobre el ruido**. Si $y = h(\mathbf{x})+\varepsilon$ con $\varepsilon\sim\mathcal{N}(0,\sigma^2)$, la log-verosimilitud de los datos es

$$\log L = -\frac{1}{2\sigma^2}\sum_k\big(y^{(k)}-h(\mathbf{x}^{(k)})\big)^2 + \text{constante},$$

así que **maximizar la verosimilitud gaussiana equivale a minimizar el MSE**. Con ruido de Laplace ($p(\varepsilon)\propto e^{-|\varepsilon|/b}$), el mismo argumento da el **MAE**. Elegir la pérdida es elegir un modelo para el ruido.

## 5.3 Pérdidas para clasificación: entropía cruzada

### Clasificación binaria

La red produce $\hat p = \sigma(z)\in(0,1)$, la probabilidad estimada de la clase 1. Modelamos $y\mid\mathbf{x}\sim\text{Bernoulli}(\hat p)$, cuya probabilidad es $\hat p^{\,y}(1-\hat p)^{1-y}$. La log-verosimilitud **negativa** de un ejemplo es la **entropía cruzada binaria** (BCE, o *log loss*):

$$\ell_{BCE}(y,\hat p) = -\big[y\log\hat p + (1-y)\log(1-\hat p)\big].$$

* Si $y = 1$, la pérdida es $-\log\hat p$: cero si $\hat p = 1$, **infinita** si $\hat p\to0$. Equivocarse con seguridad cuesta muchísimo.
* Si $y = 0$, la pérdida es $-\log(1-\hat p)$.

**¿Por qué no MSE para clasificar?** Con sigmoide + MSE, la derivada respecto al logit es $\partial\ell/\partial z = 2(\hat p-y)\,\hat p(1-\hat p)$: cuando la red está **muy equivocada** (por ejemplo $y = 1$ y $\hat p\approx0$), el factor $\hat p(1-\hat p)\approx0$ hace que el gradiente **desaparezca**, justo cuando más se necesita. Con BCE, en cambio, sucede una cancelación bellísima:

$$\frac{\partial\ell_{BCE}}{\partial z} = \frac{\partial\ell_{BCE}}{\partial\hat p}\cdot\sigma'(z) = \Big(-\frac{y}{\hat p}+\frac{1-y}{1-\hat p}\Big)\hat p(1-\hat p) = \hat p - y.$$

El gradiente es simplemente el **error**, sin factor de saturación.

```python
z = np.linspace(-8, 8, 400)
p = 1 / (1 + np.exp(-z))
fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
ejes[0].plot(z, -np.log(p), label="BCE (y = 1)"); ejes[0].plot(z, (1 - p) ** 2, label="MSE (y = 1)")
ejes[0].set_title("Pérdida en función del logit z, con y = 1"); ejes[0].set_ylim(0, 4)
ejes[1].plot(z, np.abs(p - 1), label="|∂BCE/∂z| = |p̂ − y|"); ejes[1].plot(z, np.abs(2 * (p - 1) * p * (1 - p)), label="|∂MSE/∂z|")
ejes[1].set_title("Magnitud del gradiente respecto al logit")
for eje in ejes: eje.set_xlabel("logit z"); eje.legend()
plt.tight_layout(); plt.show()
```

A la izquierda de la gráfica derecha (logits muy negativos, cuando la red está segura de la clase equivocada), el gradiente de MSE se apaga y el de BCE se mantiene en 1.

### Clasificación multiclase

Con $K$ clases, la red produce logits $\mathbf{z}\in\mathbb{R}^K$ y probabilidades $\hat{\mathbf{p}} = \text{softmax}(\mathbf{z})$. Si la clase verdadera se codifica *one-hot* como $\mathbf{y} = (0,\dots,1,\dots,0)$, la **entropía cruzada categórica** es

$$\ell_{CCE}(\mathbf{y},\hat{\mathbf{p}}) = -\sum_{i=1}^Ky_i\log\hat p_i = -\log\hat p_{\text{clase verdadera}},$$

y otra vez ocurre la cancelación: $\partial\ell_{CCE}/\partial\mathbf{z} = \hat{\mathbf{p}}-\mathbf{y}$.

En Keras hay dos versiones que calculan **lo mismo** y solo difieren en el formato de las etiquetas:

| Pérdida en Keras | Etiquetas |
|---|---|
| `categorical_crossentropy` | *one-hot*: `[[0,0,1], [1,0,0], …]` |
| `sparse_categorical_crossentropy` | enteros: `[2, 0, …]` |

```python
y_entero = np.array([2, 0, 1])
y_onehot = keras.utils.to_categorical(y_entero, 3)
probabilidades = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.3, 0.4, 0.3]])
print("Con one-hot:", keras.losses.CategoricalCrossentropy()(y_onehot, probabilidades).numpy())
print("Con enteros:", keras.losses.SparseCategoricalCrossentropy()(y_entero, probabilidades).numpy())
print("A mano:     ", -np.mean(np.log(probabilidades[np.arange(3), y_entero])))
```

### Entropía, entropía cruzada y divergencia KL

El nombre viene de la teoría de la información. La **entropía** de una distribución $p$, $H(p) = -\sum_ip_i\log p_i$, mide su incertidumbre. La **entropía cruzada** $H(p,q) = -\sum_ip_i\log q_i$ es el costo de describir datos que siguen $p$ usando el modelo $q$, y cumple

$$H(p,q) = H(p) + D_{KL}(p\,\|\,q),\qquad D_{KL}(p\,\|\,q) = \sum_ip_i\log\frac{p_i}{q_i}\ge0.$$

Como $H(p)$ no depende del modelo, **minimizar la entropía cruzada equivale a minimizar la divergencia KL** entre la distribución real de las etiquetas y la que predice la red.

### Multietiqueta

Cuando un ejemplo puede pertenecer a **varias** clases a la vez (una película que es "comedia" y "romance"), cada etiqueta es un problema binario independiente: $K$ salidas sigmoides y BCE promediada sobre las etiquetas.

## 5.4 Estabilidad numérica: trabajar con logits

Calcular $\log(\sigma(z))$ en dos pasos es peligroso: para $z = -100$, $\sigma(z)\approx3.7\times10^{-44}$, que en `float32` se redondea a $0$, y $\log0 = -\infty$. Pero algebraicamente

$$-\log\sigma(z) = \log(1+e^{-z}) = \text{softplus}(-z),$$

que se puede evaluar de forma estable para cualquier $z$. Por eso Keras permite **omitir la activación de salida** y decirle a la pérdida que recibe logits:

```python
z = tf.constant([[-100.0], [-20.0], [0.0], [20.0]])
y = tf.constant([[1.0], [1.0], [1.0], [1.0]])
dos_pasos = keras.losses.BinaryCrossentropy(reduction=None)(y, tf.sigmoid(z))
desde_logits = keras.losses.BinaryCrossentropy(from_logits=True, reduction=None)(y, z)
print(pd.DataFrame({"logit z": z.numpy().ravel(), "BCE en dos pasos": dos_pasos.numpy(),
                    "BCE con from_logits": desde_logits.numpy(), "exacta = softplus(−z)": tf.nn.softplus(-z).numpy().ravel()}))
```

En dos pasos, Keras tiene que "recortar" las probabilidades (a $[10^{-7}, 1-10^{-7}]$) para evitar el infinito, y la pérdida se queda atascada en $\approx16.1$ aunque el error sea muchísimo mayor. Con `from_logits=True` el valor es exacto. La práctica recomendada:

```python
# Opción numéricamente más estable
modelo = keras.Sequential([keras.layers.Input(shape=(10,)), keras.layers.Dense(16, activation="relu"),
                           keras.layers.Dense(3)])                       # sin softmax: produce logits
modelo.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
# Para obtener probabilidades al predecir: keras.activations.softmax(modelo(x))
```

En la práctica, con datos y redes bien comportados, `activation="softmax"` + pérdida normal funciona casi siempre igual de bien; pero conviene conocer la opción con logits para cuando aparezcan pérdidas `nan` o estancadas.

## 5.5 Pérdidas con pesos y desbalance

Si una clase es rara (fraudes, enfermedades), la red puede minimizar la BCE prediciendo casi siempre la mayoritaria. Dos remedios sencillos, que veremos en acción en el capítulo 8:

* **Pesos por clase**: multiplicar la pérdida de cada ejemplo por $w_{y}$, típicamente $w_c = \frac{n}{K\,n_c}$. En Keras: `fit(..., class_weight={0: 1.0, 1: 5.0})`.
* **Pesos por ejemplo**: `fit(..., sample_weight=w)`.

Matemáticamente, ambas cambian la función de costo a $J = \frac{1}{n}\sum_kw^{(k)}\ell^{(k)}$, lo que equivale a fingir que los ejemplos con peso alto aparecen más veces.

Otra opción, muy usada en detección de objetos, es la **focal loss**, $\ell = -(1-\hat p_t)^\gamma\log\hat p_t$, que reduce el peso de los ejemplos **fáciles** (los que ya se clasifican bien con alta confianza) para que el entrenamiento se concentre en los difíciles. Keras la incluye como `keras.losses.BinaryFocalCrossentropy`.

## 5.6 Pérdidas personalizadas

Cualquier función de TensorFlow que reciba `(y_true, y_pred)` y devuelva un tensor puede ser una pérdida. Como ejemplo, una pérdida **asimétrica** para predecir la demanda de bebidas en el antro: quedarse corto (perder ventas) cuesta el triple que pasarse (bebidas sobrantes):

```python
def perdida_asimetrica(costo_faltante=3.0, costo_sobrante=1.0):
    def perdida(y_true, y_pred):
        e = y_true - y_pred                                     # e > 0: nos quedamos cortos
        return tf.reduce_mean(tf.where(e > 0, costo_faltante * e, -costo_sobrante * e))
    return perdida

rng = np.random.default_rng(2)
x_d = rng.uniform(0, 1, (2000, 1)).astype("float32")
demanda = (100 + 80 * x_d[:, 0] + rng.normal(0, 15, 2000)).astype("float32")
resultados = {}
for nombre, perdida in [("MAE (simétrica)", "mae"), ("asimétrica 3:1", perdida_asimetrica())]:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(1,)), keras.layers.Dense(16, activation="relu"), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(0.05), loss=perdida)
    m.fit(x_d, demanda, epochs=80, batch_size=64, verbose=0)
    pred = m.predict(x_d, verbose=0).ravel()
    resultados[nombre] = {"pedido promedio": pred.mean(), "% de noches con faltante": 100 * np.mean(demanda > pred)}
print(pd.DataFrame(resultados).T.round(1))
```

Con la pérdida asimétrica 3:1, la red aprende a pedir de más: el pedido óptimo es el **cuantil** $\frac{3}{3+1} = 0.75$ de la demanda, así que solo hay faltante alrededor del 25 % de las noches (contra el 50 % con MAE). Es la pérdida cuantílica de la sección 5.2 con otro nombre: el famoso **problema del vendedor de periódicos**.

## 5.7 Resumen: qué pérdida usar

| Problema | Activación de salida | Pérdida |
|---|---|---|
| Regresión, ruido "normal" | lineal | `mse` |
| Regresión con atípicos | lineal | `mae`, `Huber`, `log_cosh` |
| Regresión de cuantiles / intervalos | lineal | cuantílica (personalizada) |
| Conteos | exponencial / softplus | `poisson` |
| Binaria | sigmoide (o ninguna + `from_logits=True`) | `binary_crossentropy` |
| Multietiqueta | sigmoide por etiqueta | `binary_crossentropy` |
| Multiclase, etiquetas enteras | softmax (o ninguna + `from_logits=True`) | `sparse_categorical_crossentropy` |
| Multiclase, *one-hot* | softmax | `categorical_crossentropy` |

## Resumen

* La **pérdida** se minimiza y debe ser diferenciable; la **métrica** es lo que nos importa y no tiene por qué serlo.
* MSE estima la media condicional y es sensible a atípicos; MAE estima la mediana y es robusta; Huber y log-cosh combinan ambas; la pérdida cuantílica estima cuantiles y produce intervalos.
* Cada pérdida corresponde a un **modelo de ruido**: MSE ↔ gaussiano, MAE ↔ Laplace, BCE ↔ Bernoulli, CCE ↔ categórico. Minimizar la pérdida es maximizar la verosimilitud.
* Con sigmoide/softmax + entropía cruzada, el gradiente respecto a los logits es $\hat{\mathbf{p}}-\mathbf{y}$: no se satura. Con MSE sí.
* `from_logits=True` evita problemas numéricos.
* Los pesos por clase o por ejemplo, la focal loss y las pérdidas personalizadas permiten codificar los **costos reales** del problema.

## Ejercicios

1. Demuestra que $\mathbb{E}[(Y-c)^2]$ se minimiza en $c = \mathbb{E}[Y]$ y que el valor mínimo es $\text{Var}(Y)$.
2. Calcula la BCE de un ejemplo con $y = 1$ si la red predice $\hat p = 0.9$, $0.5$ y $0.01$.
3. Verifica que $\partial\ell_{CCE}/\partial z_j = \hat p_j - y_j$ usando la derivada de la softmax del capítulo 4.
4. ¿Por qué no se puede usar la exactitud como pérdida?
5. Una red de clasificación binaria tiene pérdida de entrenamiento $0.693$ que no baja. ¿Qué está prediciendo? (Pista: $\log2\approx0.693$).
6. **Práctica.** Modifica la red cuantílica para que tenga **tres** salidas ($\tau = 0.1, 0.5, 0.9$) entrenadas a la vez con una sola pérdida (la suma de las tres cuantílicas). ¿Se cruzan alguna vez las curvas?
7. **Práctica.** Con la pérdida asimétrica, encuentra empíricamente la relación entre el cociente de costos $c_f/c_s$ y el porcentaje de noches con faltante. Compara con la fórmula $\frac{c_s}{c_f+c_s}$.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\mathbb{E}[(Y-c)^2] = \text{Var}(Y)+(\mathbb{E}[Y]-c)^2$, mínimo en $c = \mathbb{E}[Y]$.
2. $-\log0.9\approx0.105$, $-\log0.5\approx0.693$, $-\log0.01\approx4.61$.
3. $\partial\ell/\partial z_j = -\sum_iy_i\frac{1}{\hat p_i}\hat p_i(\delta_{ij}-\hat p_j) = -y_j+\hat p_j\sum_iy_i = \hat p_j-y_j$.
4. Es constante a trozos: su gradiente es cero casi en todas partes, así que no da dirección de mejora.
5. Predice $\hat p = 0.5$ para todo: la red no está aprendiendo nada (revisa la escala de los datos, la tasa de aprendizaje, las etiquetas…).
6. Con tres salidas pueden cruzarse en zonas con pocos datos; hay técnicas para evitarlo (predecir incrementos positivos).
7. Debería coincidir con la fórmula aproximadamente.
</details>
