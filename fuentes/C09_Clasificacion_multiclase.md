# Capítulo 9. Clasificación multiclase

El gerente ya no decide "entra o no entra": asigna a cada cliente **una de varias zonas** del antro (pista, barra, VIP, terraza). Es un problema **multiclase**: una sola respuesta entre $K>2$ opciones. En este capítulo:

* la capa de salida **softmax** y la **entropía cruzada categórica**, y la relación con la regresión logística multinomial;
* etiquetas enteras frente a *one-hot*;
* métricas multiclase: matriz de confusión, promedios *macro* y *ponderado*, exactitud top-$k$;
* tres casos de estudio: **vinos** (pocas muestras, fácil), **vidrios forenses** (pocas muestras, clases desbalanceadas y difíciles) y **dígitos escritos a mano**;
* **suavizado de etiquetas**;
* qué "ve" la red: las **representaciones** de las capas ocultas.

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
tf.get_logger().setLevel("ERROR")

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn import metrics

keras.utils.set_random_seed(42)
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
```

## 9.1 Anatomía

Para $K$ clases, la capa de salida tiene **$K$ neuronas** con activación **softmax**:

$$\hat p_k = \frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}},\qquad k = 1,\dots,K,$$

de modo que $\hat p_k\ge0$ y $\sum_k\hat p_k = 1$: una distribución de probabilidad sobre las clases. La predicción es la clase más probable, $\hat y = \arg\max_k\hat p_k$. La pérdida es la entropía cruzada categórica (capítulo 5), $\ell = -\log\hat p_{y}$.

Si la red no tiene capas ocultas, el modelo es exactamente la **regresión logística multinomial** (softmax) del aprendizaje automático clásico. Las capas ocultas le permiten construir primero una representación no lineal de las entradas y aplicar la softmax sobre ella.

| Formato de las etiquetas | Pérdida en Keras | Métrica de exactitud |
|---|---|---|
| Enteros $0,\dots,K-1$ | `sparse_categorical_crossentropy` | `accuracy` (o `sparse_categorical_accuracy`) |
| *One-hot* | `categorical_crossentropy` | `accuracy` (o `categorical_accuracy`) |

**Cuidado**: las etiquetas deben ir de $0$ a $K-1$. Si vienen como 1, 2, 3 (como los vinos) o con huecos (como los vidrios: 1, 2, 3, 5, 6, 7), hay que **recodificarlas**.

## 9.2 Caso 1: vinos

158 vinos de tres cultivares, con 13 mediciones químicas.

```python
vinos = pd.read_csv("data/vinos.csv")
print(vinos.shape); print(vinos["Wine"].value_counts().sort_index().to_dict())
Xv = vinos.drop(columns="Wine").to_numpy("float32")
yv = vinos["Wine"].to_numpy() - 1                     # 1,2,3 → 0,1,2
Xv_ent, Xv_pru, yv_ent, yv_pru = train_test_split(Xv, yv, test_size=0.25, stratify=yv, random_state=0)

def red_softmax(n_entradas, n_clases, ocultas=(32,), dropout=0.0, normalizador=None, semilla=0, lr=1e-3, suavizado=None):
    keras.utils.set_random_seed(semilla)
    capas = [keras.layers.Input(shape=(n_entradas,))] + ([normalizador] if normalizador is not None else [])
    for n in ocultas:
        capas.append(keras.layers.Dense(n, activation="relu"))
        if dropout: capas.append(keras.layers.Dropout(dropout))
    capas.append(keras.layers.Dense(n_clases, activation="softmax"))
    m = keras.Sequential(capas)
    perdida = (keras.losses.CategoricalCrossentropy(label_smoothing=suavizado) if suavizado is not None
               else keras.losses.SparseCategoricalCrossentropy())
    m.compile(optimizer=keras.optimizers.Adam(lr), loss=perdida, metrics=["accuracy"])
    return m

norm_v = keras.layers.Normalization(); norm_v.adapt(Xv_ent)
red_v = red_softmax(13, 3, normalizador=norm_v)
h = red_v.fit(Xv_ent, yv_ent, validation_split=0.2, epochs=200, batch_size=16, verbose=0).history
print(f"Exactitud de prueba: {red_v.evaluate(Xv_pru, yv_pru, verbose=0)[1]:.3f}")
```

Con datos bien separados, una red pequeña acierta casi todo. Veamos las probabilidades que asigna a algunos vinos de prueba:

```python
probas = red_v.predict(Xv_pru[:6], verbose=0)
print(pd.DataFrame(probas, columns=["cultivar 1", "cultivar 2", "cultivar 3"]).assign(real=yv_pru[:6] + 1).round(3))
```

Y para vinos nuevos sin etiqueta:

```python
vinos_nuevos = pd.read_csv("data/vinos_nuevos.csv", encoding="utf-8-sig")
p_nuevos = red_v.predict(vinos_nuevos.to_numpy("float32"), verbose=0)
resumen = pd.DataFrame({"cultivar predicho": p_nuevos.argmax(axis=1) + 1, "confianza": p_nuevos.max(axis=1).round(3)})
print(resumen.T.to_string())
```

## 9.3 Caso 2: vidrios en la escena del crimen

En criminalística, un fragmento de vidrio encontrado en la escena puede ser evidencia si se identifica su origen. El conjunto `glass.csv` contiene 204 fragmentos con su índice de refracción (`RI`) y su composición química (porcentaje en peso de óxidos de sodio, magnesio, aluminio, silicio, potasio, calcio, bario y hierro). Hay seis tipos:

| Código | Tipo | Fragmentos |
|---|---|---|
| 1 | Ventanas de edificios (flotado) | 66 |
| 2 | Ventanas de edificios (no flotado) | 73 |
| 3 | Ventanas de vehículos (flotado) | 16 |
| 5 | Contenedores | 11 |
| 6 | Vajilla | 9 |
| 7 | Faros | 29 |

Es un problema mucho más difícil: pocas muestras, clases **desbalanceadas** y tipos muy parecidos entre sí (las ventanas 1, 2 y 3).

```python
vidrios = pd.read_csv("data/glass.csv")
codigos = sorted(int(c) for c in vidrios["Type of glass"].unique())
a_indice = {c: i for i, c in enumerate(codigos)}
nombres = {1: "edif. flotado", 2: "edif. no flot.", 3: "vehíc. flotado", 5: "contenedor", 6: "vajilla", 7: "faro"}
Xg = vidrios.drop(columns="Type of glass").to_numpy("float32")
yg = vidrios["Type of glass"].map(a_indice).to_numpy()
print("Recodificación:", a_indice)

fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
for eje, (a, b) in zip(ejes, [("Na", "Mg"), ("Al", "Ba"), ("RI", "Ca")]):
    for c in codigos:
        sel = vidrios["Type of glass"] == c
        eje.scatter(vidrios.loc[sel, a], vidrios.loc[sel, b], s=12, label=nombres[c])
    eje.set_xlabel(a); eje.set_ylabel(b)
ejes[0].legend(fontsize=8); plt.tight_layout(); plt.show()
```

Los faros y la vajilla se distinguen por el bario y el magnesio; las ventanas se solapan mucho.

Con tan pocos datos, una sola partición de prueba de ~40 fragmentos es demasiado ruidosa (¡la vajilla tendría 2 ejemplos!). Usamos **validación cruzada estratificada** (capítulo 6) para comparar la red con modelos clásicos, y reunimos las predicciones de todas las particiones (predicciones *fuera de la partición*) para construir una única matriz de confusión:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

pliegues = StratifiedKFold(5, shuffle=True, random_state=0)
predicciones = {n: np.zeros(len(yg), dtype=int) for n in ["regresión logística", "bosque aleatorio", "red (64, 32)"]}
for k, (i_ent, i_val) in enumerate(pliegues.split(Xg, yg)):
    rl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xg[i_ent], yg[i_ent])
    predicciones["regresión logística"][i_val] = rl.predict(Xg[i_val])
    rf = RandomForestClassifier(500, random_state=0).fit(Xg[i_ent], yg[i_ent])
    predicciones["bosque aleatorio"][i_val] = rf.predict(Xg[i_val])
    norm = keras.layers.Normalization(); norm.adapt(Xg[i_ent])
    red = red_softmax(9, len(codigos), ocultas=(64, 32), dropout=0.2, normalizador=norm, semilla=k, lr=3e-3)
    red.fit(Xg[i_ent], yg[i_ent], epochs=150, batch_size=16, verbose=0)
    predicciones["red (64, 32)"][i_val] = red.predict(Xg[i_val], verbose=0).argmax(axis=1)

filas = []
for nombre, pred in predicciones.items():
    filas.append({"modelo": nombre, "exactitud": metrics.accuracy_score(yg, pred),
                  "F1 macro": metrics.f1_score(yg, pred, average="macro"),
                  "F1 ponderado": metrics.f1_score(yg, pred, average="weighted"),
                  "exactitud balanceada": metrics.balanced_accuracy_score(yg, pred)})
print(pd.DataFrame(filas).set_index("modelo").round(3))
```

### Métricas multiclase

Con $K$ clases, precisión, sensibilidad y F1 se calculan **por clase** (cada clase contra el resto) y luego se promedian:

* **Macro**: promedio simple de las $K$ clases. Todas pesan lo mismo, así que las clases pequeñas importan tanto como las grandes.
* **Ponderado**: promedio ponderado por el número de ejemplos de cada clase. Se parece más a la exactitud.
* **Exactitud balanceada**: promedio de las sensibilidades por clase.

Cuando el F1 macro es mucho menor que el ponderado, el modelo falla en las clases **pequeñas**. La matriz de confusión muestra dónde:

```python
mejor = max(filas, key=lambda f: f["F1 macro"])["modelo"]
fig, ejes = plt.subplots(1, 2, figsize=(14, 5.5))
for eje, nombre in zip(ejes, ["red (64, 32)", "bosque aleatorio"]):
    metrics.ConfusionMatrixDisplay.from_predictions(yg, predicciones[nombre], display_labels=[nombres[c] for c in codigos],
                                                    ax=eje, cmap="Blues", colorbar=False, xticks_rotation=45)
    eje.set_title(nombre); eje.grid(False)
plt.tight_layout(); plt.show()
print(metrics.classification_report(yg, predicciones["red (64, 32)"], target_names=[nombres[c] for c in codigos], digits=3, zero_division=0))
```

Las confusiones se concentran, como era de esperar, entre los tres tipos de **ventanas**. Las ventanas de vehículos, con solo 16 ejemplos, son la clase peor reconocida. Faros, vajilla y contenedores (químicamente distintos) se reconocen mejor. La red supera con claridad a la regresión logística (las fronteras no son lineales), pero en este conjunto pequeño y tabular el **bosque aleatorio gana**: de nuevo, el aprendizaje profundo no es automáticamente la mejor herramienta para tablas pequeñas.

## 9.4 Caso 3: dígitos escritos a mano

El conjunto `load_digits` de scikit-learn contiene 1 797 imágenes de $8\times8$ píxeles de dígitos del 0 al 9. Aquí las redes se sienten en casa.

```python
from sklearn.datasets import load_digits
digitos = load_digits()
Xd = (digitos.data / 16).astype("float32"); yd = digitos.target
Xd_des, Xd_pru, yd_des, yd_pru = train_test_split(Xd, yd, test_size=0.25, stratify=yd, random_state=0)

fig, ejes = plt.subplots(2, 10, figsize=(12, 2.8))
for i, eje in enumerate(ejes.ravel()):
    eje.imshow(Xd_des[i].reshape(8, 8), cmap="gray_r"); eje.set_title(yd_des[i]); eje.axis("off")
plt.show()

red_d = red_softmax(64, 10, ocultas=(128, 64), dropout=0.2)
h = red_d.fit(Xd_des, yd_des, validation_split=0.2, epochs=60, batch_size=32, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)]).history
p_d = red_d.predict(Xd_pru, verbose=0)
print(f"Exactitud de prueba: {metrics.accuracy_score(yd_pru, p_d.argmax(1)):.4f}   ({len(h['loss'])} épocas)")
```

### Exactitud top-$k$

En problemas con muchas clases se reporta también la **exactitud top-$k$**: la fracción de casos en que la clase verdadera está entre las $k$ más probables. Es útil cuando el sistema sugiere varias opciones (un teclado predictivo, un buscador de imágenes):

```python
for k in [1, 2, 3]:
    print(f"Exactitud top-{k}: {metrics.top_k_accuracy_score(yd_pru, p_d, k=k):.4f}")
```

### Los errores de la red

Mirar los errores es una de las mejores formas de entender un modelo:

```python
errores = np.where(p_d.argmax(1) != yd_pru)[0]
fig, ejes = plt.subplots(1, min(10, len(errores)), figsize=(14, 2))
for eje, i in zip(np.atleast_1d(ejes), errores[:10]):
    eje.imshow(Xd_pru[i].reshape(8, 8), cmap="gray_r"); eje.axis("off")
    eje.set_title(f"real {yd_pru[i]}\npred {p_d[i].argmax()} ({p_d[i].max():.0%})", fontsize=9)
plt.show()
```

Muchos errores son dígitos ambiguos incluso para un humano, a la resolución de $8\times8$.

## 9.5 Suavizado de etiquetas

La entropía cruzada premia que la red asigne probabilidad **1** a la clase correcta, lo que empuja los logits a crecer sin límite y produce redes **sobreconfiadas**. El **suavizado de etiquetas** (*label smoothing*) reemplaza el objetivo *one-hot* por

$$\tilde y_k = (1-\varepsilon)\,y_k + \frac{\varepsilon}{K},$$

por ejemplo con $\varepsilon = 0.1$ y $K = 10$: $0.91$ para la clase correcta y $0.01$ para las demás. La red ya no tiene incentivo para ser absolutamente segura. Suele mejorar ligeramente la generalización y la calibración (se usa en los grandes modelos de visión y de lenguaje).

```python
yd_des_oh = keras.utils.to_categorical(yd_des, 10)
filas = []
for eps in [0.0, 0.1, 0.2]:
    m = red_softmax(64, 10, ocultas=(128, 64), dropout=0.2, suavizado=eps)
    m.fit(Xd_des, yd_des_oh, validation_split=0.2, epochs=60, batch_size=32, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)])
    p = m.predict(Xd_pru, verbose=0)
    filas.append({"ε": eps, "exactitud": metrics.accuracy_score(yd_pru, p.argmax(1)),
                  "confianza media": p.max(1).mean(), "confianza media en errores": p.max(1)[p.argmax(1) != yd_pru].mean(),
                  "log loss": metrics.log_loss(yd_pru, p)})
print(pd.DataFrame(filas).set_index("ε").round(4))
```

Con suavizado, la confianza promedio (sobre todo en los **errores**) baja: la red "duda" más cuando se equivoca. La exactitud apenas cambia (aquí sube un poco). El *log loss*, en cambio, **empeora**: con $\varepsilon = 0.2$ la red nunca asigna más de $\approx0.82$ a ninguna clase, aunque acierte casi siempre, así que queda **subconfiada**. El suavizado es un regulador que hay que dosificar: valores como $\varepsilon = 0.05$–$0.1$ son los habituales.

## 9.6 ¿Qué aprende la red? Representaciones internas

Cada capa oculta transforma los datos en una nueva **representación**. Si la red funciona, en la última capa oculta las clases deberían estar casi **linealmente separables** (porque la capa softmax final es un clasificador lineal). Podemos visualizarlo proyectando las activaciones de la última capa oculta a 2D con t-SNE, y compararlas con los píxeles originales:

```python
from sklearn.manifold import TSNE
extractor = keras.Model(red_d.inputs, red_d.layers[-2].output)        # salida de la última capa oculta (tras dropout)
representacion = extractor.predict(Xd_pru, verbose=0)

fig, ejes = plt.subplots(1, 2, figsize=(13, 5.5))
for eje, datos, titulo in [(ejes[0], Xd_pru, "Píxeles originales (64 dimensiones)"),
                           (ejes[1], representacion, f"Última capa oculta ({representacion.shape[1]} dimensiones)")]:
    proy = TSNE(n_components=2, random_state=0, init="pca").fit_transform(datos)
    disp = eje.scatter(proy[:, 0], proy[:, 1], c=yd_pru, cmap="tab10", s=10)
    eje.set_title(titulo); eje.set_xticks([]); eje.set_yticks([])
fig.colorbar(disp, ax=ejes, ticks=range(10)); plt.show()

from sklearn.linear_model import LogisticRegression
for nombre, datos in [("píxeles", Xd_pru), ("representación oculta", representacion)]:
    a, b, ya, yb = train_test_split(datos, yd_pru, test_size=0.5, stratify=yd_pru, random_state=0)
    print(f"Regresión logística sobre {nombre}: exactitud {LogisticRegression(max_iter=5000).fit(a, ya).score(b, yb):.3f}")
```

En la representación aprendida, los grupos de cada dígito son más compactos y separados. Este es el corazón del aprendizaje profundo: **aprender representaciones** útiles. En el capítulo 11 veremos cómo las redes convolucionales llevan esta idea mucho más lejos con imágenes.

## Resumen

* Multiclase: **$K$ neuronas con softmax** + **entropía cruzada categórica**. Sin capas ocultas, es la regresión logística multinomial.
* Etiquetas enteras $0..K-1$ → `sparse_categorical_crossentropy`; *one-hot* → `categorical_crossentropy`. Recodifica etiquetas que no empiecen en 0 o tengan huecos.
* Métricas: matriz de confusión, F1 **macro** (todas las clases pesan igual) y **ponderado**, exactitud balanceada, exactitud **top-$k$**.
* Con pocos datos, usa validación cruzada estratificada y predicciones fuera de la partición.
* El **suavizado de etiquetas** reduce la sobreconfianza.
* Las capas ocultas aprenden **representaciones** en las que las clases se vuelven más separables.

## Ejercicios

1. Demuestra que la softmax con $K = 2$ se reduce a la sigmoide de la diferencia de logits.
2. Si una red asigna probabilidades $(0.5, 0.3, 0.2)$ y la clase verdadera es la tercera, ¿cuál es la pérdida? ¿Y con suavizado $\varepsilon = 0.1$?
3. ¿Por qué el F1 macro puede ser mucho menor que la exactitud en el problema de los vidrios?
4. ¿Qué pasa si entrenas con `sparse_categorical_crossentropy` y etiquetas 1, 2, 3 en una red con 3 salidas?
5. **Práctica.** En los vidrios, agrupa los tipos 1, 2 y 3 en una sola clase "ventana" y vuelve a evaluar. ¿Cuánto mejora la exactitud? ¿Qué te dice eso?
6. **Práctica.** Entrena la red de dígitos con `class_weight` aleatorios exagerados (por ejemplo, peso 10 para el dígito 8). ¿Cómo cambia la matriz de confusión?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\frac{e^{z_1}}{e^{z_1}+e^{z_2}} = \frac{1}{1+e^{-(z_1-z_2)}} = \sigma(z_1-z_2)$.
2. $-\log0.2\approx1.609$. Con suavizado, el objetivo es $(0.0\overline{3}, 0.0\overline{3}, 0.9\overline{3})$ y la pérdida es $-\sum\tilde y_k\log\hat p_k\approx1.596$.
3. Porque las clases pequeñas (vajilla, contenedores, ventanas de vehículos) se clasifican peor y en el promedio macro pesan tanto como las grandes.
4. La etiqueta 3 está fuera de rango (las salidas son 0, 1, 2): según el entorno da un error o resultados sin sentido; además la clase 0 nunca aparece.
5. La exactitud sube mucho: casi todos los errores eran confusiones entre tipos de ventana.
6. La red predice "8" con más frecuencia: aumenta la sensibilidad del 8 y aparecen falsos 8.
</details>
