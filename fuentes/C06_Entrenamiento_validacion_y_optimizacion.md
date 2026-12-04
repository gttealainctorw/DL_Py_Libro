# Capítulo 6. Entrenamiento, validación, prueba y optimizadores

Ya sabemos **qué** calcula una red (capítulos 2–4), **qué** minimiza (capítulo 5) y **cómo** obtener los gradientes (capítulo 3). Este capítulo trata de **cómo entrenarla bien** y de **cómo saber si funciona**:

* el papel de los conjuntos de **entrenamiento, validación y prueba**, y las **curvas de aprendizaje**;
* la **validación cruzada** adaptada al aprendizaje profundo;
* los **optimizadores**: SGD, momento, Nesterov, AdaGrad, RMSProp, Adam y AdamW;
* la **tasa de aprendizaje**: cómo elegirla y cómo variarla durante el entrenamiento;
* el **tamaño del lote**;
* los ***callbacks*** de Keras: parada temprana, puntos de control, reducción de la tasa.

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

## 6.1 Tres conjuntos, tres papeles

Una red con miles de parámetros puede **memorizar** su conjunto de entrenamiento. Para saber si aprendió algo que sirva con datos nuevos necesitamos datos que **no vio**. En aprendizaje profundo se usan tres conjuntos:

| Conjunto | Se usa para | ¿Influye en el modelo? |
|---|---|---|
| **Entrenamiento** | Ajustar los pesos (descenso de gradiente) | Directamente |
| **Validación** | Elegir hiperparámetros (arquitectura, tasa de aprendizaje, regularización, número de épocas…) y detectar sobreajuste | Indirectamente: nosotros elegimos lo que mejor le va |
| **Prueba** | Estimar el desempeño final, **una sola vez** | No |

En la analogía del antro: el **entrenamiento** son las noches de práctica, donde los porteros corrigen sus criterios después de cada error; la **validación** son ensayos generales que el dueño usa para decidir cuántos porteros contratar o cuánto tiempo entrenarlos; la **prueba** es la noche de estreno, con clientes que nadie ha visto.

Si usamos el conjunto de prueba para tomar decisiones, deja de ser una estimación honesta: el modelo (a través de nosotros) se **ajusta a la prueba**. Proporciones habituales: 60/20/20 o 70/15/15 con pocos datos; con millones de ejemplos, basta con 1–2 % para validación y prueba.

**Reglas de oro**:

1. Separa la prueba **antes** de mirar los datos con detalle.
2. Todo lo que se "aprende" de los datos (medias para normalizar, vocabularios, categorías, imputaciones) se calcula **solo con el entrenamiento** y se aplica después a validación y prueba.
3. Si los datos tienen estructura temporal o por grupos (pacientes, clientes), la separación debe respetarla.

Preparemos los datos de rendimiento de combustible de autos (`mpg`), que usaremos en este capítulo:

```python
from sklearn.model_selection import train_test_split

autos = pd.read_csv("data/mpg.csv", encoding="utf-8-sig").dropna()
autos = pd.get_dummies(autos, columns=["origin"], dtype="float32")
X = autos.drop(columns="mpg").to_numpy("float32")
y = autos["mpg"].to_numpy("float32")

X_tmp, X_prueba, y_tmp, y_prueba = train_test_split(X, y, test_size=0.2, random_state=42)
X_ent, X_val, y_ent, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=42)
print(f"Entrenamiento: {len(X_ent)},  validación: {len(X_val)},  prueba: {len(X_prueba)}")
print("Variables:", list(autos.drop(columns='mpg').columns))
```

La capa `Normalization` de Keras estandariza las entradas **dentro del modelo**. Su método `adapt` calcula medias y desviaciones; lo llamamos **solo con el entrenamiento**:

```python
def construye_red(normalizador, ocultas=(64, 64), lr=1e-3, optimizador=None):
    capas = [keras.layers.Input(shape=(X.shape[1],)), normalizador]
    capas += [keras.layers.Dense(n, activation="relu") for n in ocultas]
    red = keras.Sequential(capas + [keras.layers.Dense(1)])
    red.compile(optimizer=optimizador or keras.optimizers.Adam(lr), loss="mse", metrics=["mae"])
    return red

normalizador = keras.layers.Normalization()
normalizador.adapt(X_ent)
print("Medias aprendidas (primeras 4):", normalizador.mean.numpy().ravel()[:4].round(1))
```

## 6.2 Curvas de aprendizaje y sobreajuste

Entrenamos una red deliberadamente grande durante muchas épocas, vigilando la validación:

```python
keras.utils.set_random_seed(0)
red = construye_red(normalizador, ocultas=(256, 256, 256))
historia = red.fit(X_ent, y_ent, validation_data=(X_val, y_val), epochs=250, batch_size=32, verbose=0).history

fig, eje = plt.subplots()
eje.plot(historia["mae"], label="entrenamiento"); eje.plot(historia["val_mae"], label="validación")
mejor = int(np.argmin(historia["val_mae"]))
eje.axvline(mejor, color="k", ls="--", lw=1, label=f"mejor época de validación ({mejor + 1})")
eje.set_yscale("log"); eje.set_xlabel("Época"); eje.set_ylabel("MAE (mpg)"); eje.legend(); plt.show()
print(f"MAE final: entrenamiento {historia['mae'][-1]:.2f}, validación {historia['val_mae'][-1]:.2f};"
      f" mejor validación {historia['val_mae'][mejor]:.2f} en la época {mejor + 1}")
```

Es el patrón clásico: el error de entrenamiento baja casi sin límite, mientras que el de validación baja, toca fondo y empieza a **subir**. A partir de ahí la red memoriza detalles de los 231 autos de entrenamiento que no se repiten en otros autos: **sobreajuste**.

Cómo leer las curvas de aprendizaje:

| Lo que ves | Diagnóstico | Qué probar |
|---|---|---|
| Ambas curvas altas y planas | **Subajuste** (sesgo alto) | Red más grande, más épocas, mayor tasa de aprendizaje, mejores variables |
| Entrenamiento bajo, validación alta y creciente | **Sobreajuste** (varianza alta) | Más datos, regularización (L2, *dropout*), parada temprana, red más pequeña |
| Ambas bajas y cercanas | Buen ajuste | Evaluar en prueba |
| Curvas muy ruidosas o pérdida `nan` | Tasa de aprendizaje demasiado alta, datos sin escalar | Bajar $\eta$, normalizar |

## 6.3 Validación cruzada en aprendizaje profundo

Con pocos datos, una sola partición de validación da una estimación **ruidosa**: depende mucho de qué ejemplos cayeron en ella. La **validación cruzada con $K$ particiones** reparte el riesgo:

1. Separa el conjunto de prueba y déjalo aparte.
2. Divide el resto en $K$ particiones del mismo tamaño $\mathcal{D}_1,\dots,\mathcal{D}_K$.
3. Para cada $k = 1,\dots,K$:
   * **reinicializa** la red (pesos aleatorios nuevos) y ajusta el normalizador con $\mathcal{D}\setminus\mathcal{D}_k$;
   * entrena durante $E$ épocas con $\mathcal{D}\setminus\mathcal{D}_k$;
   * registra la pérdida de validación $\mathcal{L}_{val}^{(k)}$ en $\mathcal{D}_k$ (y su curva por época).
4. Resume con la media y la desviación estándar: $\bar{\mathcal{L}}_{val} = \frac1K\sum_k\mathcal{L}_{val}^{(k)}$.
5. Con los hiperparámetros elegidos (incluido el número de épocas), **reentrena con todos** los datos de desarrollo y evalúa **una vez** en la prueba.

(Para que el ejemplo corra en pocos minutos usamos lotes de 64 y una tasa de aprendizaje algo mayor, $3\times10^{-3}$, con 120 épocas.) Su costo es $K$ entrenamientos, por lo que en aprendizaje profundo se usa sobre todo con conjuntos pequeños (como el nuestro). Con conjuntos grandes, una sola partición de validación suele bastar.

```python
from sklearn.model_selection import KFold

def validacion_cruzada(ocultas, epocas=120, K=5, semilla=0):
    curvas = []
    for k, (i_ent, i_val) in enumerate(KFold(K, shuffle=True, random_state=semilla).split(X_tmp)):
        keras.utils.set_random_seed(k)
        norm = keras.layers.Normalization(); norm.adapt(X_tmp[i_ent])
        red = construye_red(norm, ocultas=ocultas, lr=3e-3)
        h = red.fit(X_tmp[i_ent], y_tmp[i_ent], validation_data=(X_tmp[i_val], y_tmp[i_val]),
                    epochs=epocas, batch_size=64, verbose=0)
        curvas.append(h.history["val_mae"])
    return np.array(curvas)                      # forma (K, épocas)

arquitecturas = {"(16,)": (16,), "(64, 64)": (64, 64), "(256, 256, 256)": (256, 256, 256)}
resultados = {nombre: validacion_cruzada(oc) for nombre, oc in arquitecturas.items()}

fig, eje = plt.subplots()
resumen = []
for nombre, curvas in resultados.items():
    media = curvas.mean(axis=0)
    eje.plot(media, label=nombre)
    mejor = int(np.argmin(media))
    resumen.append({"arquitectura": nombre, "mejor época": mejor + 1, "MAE val. (media)": media[mejor],
                    "desv. entre particiones": curvas[:, mejor].std(), "MAE val. al final": media[-1]})
eje.set_ylim(1.5, 4); eje.set_xlabel("Época"); eje.set_ylabel("MAE de validación (promedio de 5 particiones)"); eje.legend(); plt.show()
print(pd.DataFrame(resumen).round(3).to_string(index=False))
```

La validación cruzada nos dice dos cosas: qué arquitectura generaliza mejor **en promedio**, y **cuántas épocas** conviene entrenar. Aquí la red pequeña (16,) se queda corta (subajuste); la (64, 64) y la (256, 256, 256) empatan en la práctica (su diferencia es mucho menor que la desviación entre particiones), pero la grande alcanza su mínimo antes y luego empeora, señal de sobreajuste. La (64, 64) aún mejoraba en la última época: con más épocas quizá bajaría un poco más. La desviación entre particiones nos recuerda que diferencias menores que ella probablemente sean ruido.

Ahora sí, reentrenamos con todos los datos de desarrollo y evaluamos **una sola vez** en la prueba:

```python
fila = min(resumen, key=lambda r: r["MAE val. (media)"])
keras.utils.set_random_seed(0)
norm = keras.layers.Normalization(); norm.adapt(X_tmp)
final = construye_red(norm, ocultas=arquitecturas[fila["arquitectura"]], lr=3e-3)
final.fit(X_tmp, y_tmp, epochs=fila["mejor época"], batch_size=64, verbose=0)
mae_prueba = final.evaluate(X_prueba, y_prueba, verbose=0)[1]

from sklearn.linear_model import LinearRegression
lineal = LinearRegression().fit(X_tmp, y_tmp)
print(f"Arquitectura elegida: {fila['arquitectura']}, {fila['mejor época']} épocas")
print(f"MAE de prueba — red: {mae_prueba:.2f} mpg;  regresión lineal: {np.abs(lineal.predict(X_prueba) - y_prueba).mean():.2f} mpg")
```

## 6.4 Optimizadores

El descenso de gradiente estocástico (SGD) básico, $\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\,\mathbf{g}$ con $\mathbf{g} = \nabla J(\boldsymbol\theta)$ estimado en un mini-lote, tiene tres problemas:

* en **valles alargados** (cuando la curvatura es muy distinta según la dirección) avanza en **zigzag**: rebota entre las paredes y progresa lentamente a lo largo del valle;
* usa **la misma tasa** para todos los parámetros, aunque unos reciban gradientes grandes y otros diminutos;
* se frena en **mesetas** y puntos de silla, donde el gradiente es casi cero.

Los optimizadores modernos atacan estos problemas con dos ideas: **momento** y **tasas adaptativas**.

### Momento

Imagina una bola que rueda cuesta abajo y acumula velocidad:

$$\mathbf{v}\leftarrow\beta\mathbf{v} - \eta\,\mathbf{g},\qquad\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf{v},\qquad\beta\approx0.9.$$

La velocidad $\mathbf{v}$ es un **promedio exponencial** de los gradientes pasados. En el zigzag, las componentes que cambian de signo se **cancelan**, y las que apuntan siempre en la misma dirección (a lo largo del valle) se **acumulan**: con $\beta = 0.9$, en una pendiente constante el paso efectivo es $\eta/(1-\beta) = 10\eta$.

**Nesterov** evalúa el gradiente en el punto "adelantado" $\boldsymbol\theta+\beta\mathbf{v}$, lo que corrige antes la trayectoria y suele converger algo más rápido.

### Tasas adaptativas: AdaGrad, RMSProp

**AdaGrad** divide el paso de cada parámetro entre la raíz de la suma de sus gradientes al cuadrado:

$$\mathbf{s}\leftarrow\mathbf{s}+\mathbf{g}\odot\mathbf{g},\qquad\boldsymbol\theta\leftarrow\boldsymbol\theta-\frac{\eta}{\sqrt{\mathbf{s}}+\epsilon}\odot\mathbf{g}.$$

Los parámetros con gradientes grandes dan pasos pequeños y viceversa: el valle alargado se "redondea". Su problema es que $\mathbf{s}$ solo crece, así que el aprendizaje acaba deteniéndose. **RMSProp** lo corrige con un promedio exponencial: $\mathbf{s}\leftarrow\rho\mathbf{s}+(1-\rho)\mathbf{g}\odot\mathbf{g}$.

### Adam

**Adam** (*adaptive moment estimation*, 2014) combina ambas ideas y es el optimizador por defecto más popular:

$$\begin{aligned}
\mathbf{m}&\leftarrow\beta_1\mathbf{m}+(1-\beta_1)\mathbf{g} &&\text{(momento: media de los gradientes)}\\
\mathbf{s}&\leftarrow\beta_2\mathbf{s}+(1-\beta_2)\mathbf{g}\odot\mathbf{g} &&\text{(escala: media de los cuadrados)}\\
\hat{\mathbf{m}}&=\frac{\mathbf{m}}{1-\beta_1^t},\quad\hat{\mathbf{s}}=\frac{\mathbf{s}}{1-\beta_2^t} &&\text{(corrección de sesgo)}\\
\boldsymbol\theta&\leftarrow\boldsymbol\theta-\eta\,\frac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{s}}}+\epsilon}
\end{aligned}$$

con valores típicos $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\eta = 10^{-3}$. La **corrección de sesgo** compensa que $\mathbf{m}$ y $\mathbf{s}$ empiezan en cero: en el primer paso, $\mathbf{m} = 0.1\,\mathbf{g}$, pero $\hat{\mathbf{m}} = \mathbf{g}$.

**AdamW** separa la regularización L2 (*weight decay*) del paso adaptativo: en lugar de sumar $\lambda\boldsymbol\theta$ al gradiente (que Adam luego reescala de forma distinta para cada parámetro), resta $\eta\lambda\boldsymbol\theta$ directamente. En la práctica generaliza mejor que Adam + L2 y es el estándar para entrenar Transformers.

Implementemos Adam a mano y comparémoslo con el de Keras en un paso:

```python
def adam_paso(theta, g, m, s, t, eta=0.001, b1=0.9, b2=0.999, eps=1e-7):
    m = b1 * m + (1 - b1) * g
    s = b2 * s + (1 - b2) * g * g
    m_hat, s_hat = m / (1 - b1 ** t), s / (1 - b2 ** t)
    return theta - eta * m_hat / (np.sqrt(s_hat) + eps), m, s

theta0 = np.array([1.0, -2.0]); g = np.array([0.5, -4.0])
theta_mano, _, _ = adam_paso(theta0, g, np.zeros(2), np.zeros(2), t=1)
v = tf.Variable(theta0); adam = keras.optimizers.Adam(learning_rate=0.001)
adam.apply_gradients([(tf.constant(g), v)])
print("A mano:", theta_mano, "  Keras:", v.numpy())
```

Observa: en el primer paso **ambos** parámetros se movieron $\approx\eta = 0.001$, aunque sus gradientes difieren en un factor 8. Adam normaliza la escala del gradiente: el tamaño del paso lo fija $\eta$, y el gradiente solo aporta la **dirección** (el signo, en este primer paso).

### Las trayectorias, a la vista

Comparamos los optimizadores en un valle alargado, $J(\theta_1,\theta_2) = \frac{1}{2}(\theta_1^2 + 25\,\theta_2^2)$, partiendo del mismo punto:

```python
def trayectoria(optimizador, pasos=60, inicio=(-4.0, 1.5)):
    theta = tf.Variable(inicio, dtype=tf.float64)
    puntos = [theta.numpy().copy()]
    for _ in range(pasos):
        with tf.GradientTape() as cinta:
            J = 0.5 * (theta[0] ** 2 + 25 * theta[1] ** 2)
        optimizador.apply_gradients([(cinta.gradient(J, theta), theta)])
        puntos.append(theta.numpy().copy())
    return np.array(puntos)

optimizadores = {
    "SGD (η=0.07)": keras.optimizers.SGD(0.07),
    "SGD + momento (η=0.02, β=0.9)": keras.optimizers.SGD(0.02, momentum=0.9),
    "Nesterov (η=0.02, β=0.9)": keras.optimizers.SGD(0.02, momentum=0.9, nesterov=True),
    "RMSProp (η=0.1)": keras.optimizers.RMSprop(0.1),
    "Adam (η=0.3)": keras.optimizers.Adam(0.3),
}
a, b = np.meshgrid(np.linspace(-4.5, 1.5, 200), np.linspace(-2, 2, 200))
fig, ejes = plt.subplots(1, 2, figsize=(14, 5))
ejes[0].contour(a, b, 0.5 * (a ** 2 + 25 * b ** 2), levels=np.logspace(-2, 2, 15), cmap="Greys", alpha=0.6)
distancias = {}
for nombre, opt in optimizadores.items():
    tray = trayectoria(opt)
    ejes[0].plot(tray[:, 0], tray[:, 1], "o-", ms=2, lw=1, label=nombre)
    distancias[nombre] = np.linalg.norm(tray, axis=1)
ejes[0].plot(0, 0, "k*", ms=12); ejes[0].set_title("Trayectorias en un valle alargado"); ejes[0].legend(fontsize=7)
for nombre, d in distancias.items(): ejes[1].plot(d, label=nombre)
ejes[1].set_yscale("log"); ejes[1].set_xlabel("Paso"); ejes[1].set_ylabel("Distancia al mínimo"); ejes[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
```

Con SGD, la tasa de aprendizaje está limitada por la dirección **más empinada** ($\theta_2$, curvatura 25: con $\eta>2/25 = 0.08$ diverge), así que el avance a lo largo de $\theta_1$ (curvatura 1) es lento. El momento acelera a lo largo del valle; RMSProp y Adam "igualan" las escalas de las dos direcciones y van más directo, aunque al final oscilan alrededor del mínimo (un efecto de la tasa fija, que corrigen las **programaciones** de la sección 6.5).

### En una red real

```python
from sklearn.datasets import load_digits
digitos = load_digits()
Xd = (digitos.data / 16).astype("float32"); yd = digitos.target
Xd_ent, Xd_val, yd_ent, yd_val = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)

candidatos = {
    "SGD (η=0.01)": lambda: keras.optimizers.SGD(0.01),
    "SGD + momento": lambda: keras.optimizers.SGD(0.01, momentum=0.9),
    "Nesterov": lambda: keras.optimizers.SGD(0.01, momentum=0.9, nesterov=True),
    "AdaGrad": lambda: keras.optimizers.Adagrad(0.01),
    "RMSProp": lambda: keras.optimizers.RMSprop(0.001),
    "Adam": lambda: keras.optimizers.Adam(0.001),
    "AdamW": lambda: keras.optimizers.AdamW(0.001, weight_decay=0.004),
}
historias = {}
for nombre, fabrica in candidatos.items():
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(64,)), keras.layers.Dense(128, activation="relu"),
                          keras.layers.Dense(128, activation="relu"), keras.layers.Dense(10, activation="softmax")])
    m.compile(optimizer=fabrica(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    historias[nombre] = m.fit(Xd_ent, yd_ent, validation_data=(Xd_val, yd_val), epochs=30, batch_size=32, verbose=0).history

fig, ejes = plt.subplots(1, 2, figsize=(13, 4))
for nombre, h in historias.items():
    ejes[0].plot(h["loss"], label=nombre); ejes[1].plot(h["val_accuracy"], label=nombre)
ejes[0].set_yscale("log"); ejes[0].set_title("Pérdida de entrenamiento"); ejes[1].set_title("Exactitud de validación")
ejes[1].set_ylim(0.8, 1); ejes[0].legend(fontsize=8)
for e in ejes: e.set_xlabel("Época")
plt.tight_layout(); plt.show()
print(pd.Series({n: h["val_accuracy"][-1] for n, h in historias.items()}, name="exactitud de validación final").round(3))
```

En la práctica: **Adam** (o AdamW) con $\eta = 10^{-3}$ es un excelente punto de partida, porque funciona razonablemente bien "sin ajustar" casi siempre. SGD con momento bien ajustado (y una buena programación de la tasa) a menudo **generaliza** igual o mejor en visión por computadora, pero exige más ajuste.

## 6.5 La tasa de aprendizaje

La tasa de aprendizaje $\eta$ es, casi siempre, **el hiperparámetro más importante**. Demasiado pequeña: el entrenamiento es lentísimo o se queda atorado. Demasiado grande: la pérdida oscila o diverge.

### Prueba de rango de la tasa de aprendizaje

Una técnica práctica (Leslie Smith, 2015): entrenar **una sola época** aumentando $\eta$ exponencialmente en cada lote, de $10^{-6}$ a $10$, y graficar la pérdida contra $\eta$. Una buena tasa está aproximadamente **un orden de magnitud por debajo** del punto donde la pérdida empieza a dispararse.

```python
class RangoTasa(keras.callbacks.Callback):
    def __init__(self, inicio=1e-6, fin=10.0, pasos=200):
        super().__init__(); self.factor = (fin / inicio) ** (1 / pasos); self.inicio = inicio
        self.tasas, self.perdidas = [], []
    def on_train_batch_begin(self, lote, logs=None):
        self.model.optimizer.learning_rate.assign(self.inicio * self.factor ** len(self.tasas))
    def on_train_batch_end(self, lote, logs=None):
        self.tasas.append(float(self.model.optimizer.learning_rate.numpy())); self.perdidas.append(logs["loss"])
        if logs["loss"] > 4 * min(self.perdidas): self.model.stop_training = True

keras.utils.set_random_seed(0)
m = keras.Sequential([keras.layers.Input(shape=(64,)), keras.layers.Dense(128, activation="relu"),
                      keras.layers.Dense(128, activation="relu"), keras.layers.Dense(10, activation="softmax")])
m.compile(optimizer=keras.optimizers.SGD(momentum=0.9), loss="sparse_categorical_crossentropy")
rango = RangoTasa(pasos=len(Xd_ent) // 8)
m.fit(Xd_ent, yd_ent, epochs=1, batch_size=8, callbacks=[rango], verbose=0)
plt.semilogx(rango.tasas, pd.Series(rango.perdidas).ewm(alpha=0.1).mean())
plt.xlabel("Tasa de aprendizaje η (escala log)"); plt.ylabel("Pérdida (suavizada)"); plt.title("Prueba de rango de la tasa de aprendizaje"); plt.show()
```

La pérdida apenas se mueve con tasas diminutas, baja con rapidez en un rango intermedio y explota cuando $\eta$ es demasiado grande. Elegiríamos una tasa en la zona de bajada pronunciada.

### Programaciones de la tasa (*learning rate schedules*)

Al principio conviene dar pasos grandes para avanzar rápido; al final, pasos pequeños para asentarse en el fondo del valle sin rebotar. Las programaciones más comunes:

| Programación | $\eta_t$ | En Keras |
|---|---|---|
| Escalonada | $\eta_0\cdot\gamma^{\lfloor t/T\rfloor}$ | `PiecewiseConstantDecay` |
| Exponencial | $\eta_0\cdot\gamma^{t/T}$ | `ExponentialDecay` |
| Coseno | $\eta_{min}+\frac12(\eta_0-\eta_{min})(1+\cos\frac{\pi t}{T})$ | `CosineDecay` |
| Calentamiento + coseno | crece linealmente $w$ pasos, luego coseno | `CosineDecay(warmup_steps=...)` |
| Por desempeño | divide $\eta$ entre $k$ si la validación no mejora en $p$ épocas | `ReduceLROnPlateau` |

```python
pasos = 1000
programaciones = {
    "escalonada": keras.optimizers.schedules.PiecewiseConstantDecay([300, 600], [0.1, 0.01, 0.001]),
    "exponencial": keras.optimizers.schedules.ExponentialDecay(0.1, decay_steps=100, decay_rate=0.8),
    "coseno": keras.optimizers.schedules.CosineDecay(0.1, decay_steps=pasos),
    "calentamiento + coseno": keras.optimizers.schedules.CosineDecay(0.0, decay_steps=pasos - 100, warmup_target=0.1, warmup_steps=100),
}
for nombre, prog in programaciones.items():
    plt.plot([float(prog(t)) for t in range(pasos)], label=nombre)
plt.xlabel("Paso de entrenamiento"); plt.ylabel("η"); plt.legend(); plt.title("Programaciones de la tasa de aprendizaje"); plt.show()
```

El **calentamiento** (*warmup*) es importante con optimizadores adaptativos y lotes grandes: al principio las estimaciones de $\mathbf{m}$ y $\mathbf{s}$ son poco fiables y los pesos aleatorios producen gradientes grandes, así que empezar con pasos pequeños evita que el entrenamiento se descarrile.

Se usan pasando la programación como `learning_rate`:

```python
keras.utils.set_random_seed(0)
res = {}
for nombre, lr in [("Adam, η = 0.003 fija", 0.003),
                   ("Adam, coseno desde 0.003", keras.optimizers.schedules.CosineDecay(0.003, decay_steps=40 * int(np.ceil(len(Xd_ent) / 32))))]:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(64,)), keras.layers.Dense(128, activation="relu"),
                          keras.layers.Dense(128, activation="relu"), keras.layers.Dense(10, activation="softmax")])
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    res[nombre] = m.fit(Xd_ent, yd_ent, validation_data=(Xd_val, yd_val), epochs=40, batch_size=32, verbose=0).history
for nombre, h in res.items(): plt.plot(h["val_loss"], label=nombre)
plt.xlabel("Época"); plt.ylabel("Pérdida de validación"); plt.legend(); plt.show()
print({n: (round(min(h['val_loss']), 4), round(h['val_loss'][-1], 4)) for n, h in res.items()}, "← (mínima, final)")
```

En este problema pequeño las dos versiones terminan prácticamente igual: las programaciones marcan más diferencia en entrenamientos largos, con muchos datos y tasas iniciales altas (por ejemplo, en visión por computadora), donde la fase final con pasos pequeños permite asentarse en un mínimo mejor.

## 6.6 El tamaño del lote

El tamaño del lote $|B|$ interactúa con la tasa de aprendizaje:

* Lotes **pequeños** (8–64): gradientes ruidosos, muchas actualizaciones por época; el ruido actúa como **regularizador** y ayuda a escapar de mínimos agudos.
* Lotes **grandes** (256–8192): gradientes precisos y mejor aprovechamiento de la GPU, pero menos actualizaciones por época; suelen necesitar una tasa más grande (una regla empírica: escalar $\eta$ linealmente con $|B|$) y calentamiento.

```python
filas = []
for lote in [8, 32, 128, 512]:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(64,)), keras.layers.Dense(128, activation="relu"),
                          keras.layers.Dense(128, activation="relu"), keras.layers.Dense(10, activation="softmax")])
    m.compile(optimizer=keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    import time; t0 = time.perf_counter()
    h = m.fit(Xd_ent, yd_ent, validation_data=(Xd_val, yd_val), epochs=30, batch_size=lote, verbose=0).history
    filas.append({"tamaño de lote": lote, "actualizaciones": 30 * int(np.ceil(len(Xd_ent) / lote)),
                  "segundos": time.perf_counter() - t0, "exactitud val.": h["val_accuracy"][-1]})
print(pd.DataFrame(filas).round(3).to_string(index=False))
```

Con la misma tasa y el mismo número de épocas, los lotes grandes hacen muchas menos actualizaciones y se quedan algo atrás; los pequeños tardan más por época (en una CPU; en una GPU la diferencia de tiempo es aún mayor a favor de los lotes grandes). Valores entre 32 y 128 son un buen compromiso por omisión.

## 6.7 *Callbacks*: controlar el entrenamiento

Un *callback* es un objeto que Keras llama en momentos concretos del entrenamiento (inicio/fin de cada época o lote). Los más útiles:

* **`EarlyStopping`**: detiene el entrenamiento cuando la métrica vigilada deja de mejorar durante `patience` épocas y, con `restore_best_weights=True`, recupera los pesos de la mejor época. Es una forma de **regularización** (capítulo 7) y nos ahorra elegir el número de épocas.
* **`ModelCheckpoint`**: guarda el modelo (o el mejor modelo) en disco durante el entrenamiento.
* **`ReduceLROnPlateau`**: divide la tasa de aprendizaje cuando la validación se estanca.
* **`TensorBoard`**, **`CSVLogger`**: registran métricas.

```python
keras.utils.set_random_seed(0)
red = construye_red(normalizador, ocultas=(256, 256, 256))
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_mae", patience=30, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=10, min_lr=1e-5),
    keras.callbacks.ModelCheckpoint("mejor_modelo_mpg.keras", monitor="val_mae", save_best_only=True),
]
h = red.fit(X_ent, y_ent, validation_data=(X_val, y_val), epochs=500, batch_size=32, callbacks=callbacks, verbose=0).history
print(f"Se detuvo en la época {len(h['loss'])} de 500; mejor MAE de validación: {min(h['val_mae']):.2f}")
print("Tasa de aprendizaje final:", float(red.optimizer.learning_rate.numpy()))
recuperado = keras.models.load_model("mejor_modelo_mpg.keras")
print("MAE de validación del modelo guardado:", round(recuperado.evaluate(X_val, y_val, verbose=0)[1], 2))
```

También podemos escribir los nuestros heredando de `keras.callbacks.Callback`, como hicimos con la prueba de rango. Otro ejemplo: detener el entrenamiento si la pérdida se vuelve `nan` (Keras ya trae `TerminateOnNaN`) o imprimir algo cada cierto número de épocas.

## 6.8 Una receta de entrenamiento

1. Separa prueba (y validación, o usa validación cruzada si hay pocos datos).
2. Normaliza las entradas con estadísticas del entrenamiento.
3. Empieza con una red modesta, ReLU + He, **Adam** con $\eta = 10^{-3}$ y lotes de 32.
4. Comprueba que puede **sobreajustar** un subconjunto pequeño (si no, hay un error o la red es demasiado pequeña).
5. Ajusta la tasa de aprendizaje (prueba de rango) y añade una programación o `ReduceLROnPlateau`.
6. Usa `EarlyStopping(restore_best_weights=True)`.
7. Combate el sobreajuste con regularización (capítulo 7) y ajusta la arquitectura (capítulo 10).
8. Evalúa **una vez** en la prueba.

## Resumen

* Entrenamiento ajusta los pesos, validación elige hiperparámetros, prueba estima el desempeño final (una vez).
* Las **curvas de aprendizaje** diagnostican subajuste y sobreajuste.
* La **validación cruzada** reinicializa la red en cada partición y da medias y desviaciones; con ella elegimos arquitectura y número de épocas.
* **Momento** acumula velocidad y amortigua el zigzag; **RMSProp/Adam** adaptan la tasa por parámetro; **AdamW** desacopla el decaimiento de pesos.
* La **tasa de aprendizaje** es el hiperparámetro más importante: la prueba de rango ayuda a elegirla y las **programaciones** (coseno, calentamiento, reducción en meseta) la ajustan durante el entrenamiento.
* El **tamaño del lote** cambia el número de actualizaciones y el ruido del gradiente.
* Los ***callbacks*** (`EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`) automatizan buenas prácticas.

## Ejercicios

1. ¿Por qué el normalizador se ajusta dentro de cada partición en la validación cruzada y no una vez con todos los datos?
2. Con momento $\beta$ y gradiente constante $g$, demuestra que la velocidad tiende a $-\eta g/(1-\beta)$.
3. En el primer paso de Adam, ¿cuánto se mueve cada parámetro, aproximadamente? ¿Por qué?
4. En $J = \frac12(\theta_1^2+25\theta_2^2)$, demuestra que SGD diverge si $\eta>2/25$.
5. Explica por qué `EarlyStopping` es una forma de regularización.
6. **Práctica.** Repite la comparación de optimizadores con la tasa de aprendizaje de SGD multiplicada por 10. ¿Cambia la clasificación?
7. **Práctica.** Haz validación cruzada con 10 particiones para la arquitectura (64, 64) y compara la media y la desviación con las de 5 particiones.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. Porque la partición de validación debe simular datos nuevos: si sus medias se usan para normalizar, hay **fuga de información**.
2. $v_t = \beta v_{t-1}-\eta g$ es una recurrencia lineal con punto fijo $v^* = -\eta g/(1-\beta)$, al que converge porque $|\beta|<1$.
3. $\approx\eta$ en la dirección de $-\text{sign}(g)$, porque $\hat m/\sqrt{\hat s} = g/|g|$.
4. Para $\theta_2$, la actualización es $\theta_2\leftarrow(1-25\eta)\theta_2$; diverge si $|1-25\eta|>1$, es decir, $\eta>2/25$.
5. Limita el número de pasos de optimización, y con ello cuánto pueden alejarse los pesos de su inicialización (pequeña): restringe la complejidad efectiva del modelo.
6. SGD simple mejora mucho; suele acercarse a los demás.
7. La media será parecida; la desviación por partición crece (cada partición de validación es más pequeña), pero la media es más estable.
</details>
