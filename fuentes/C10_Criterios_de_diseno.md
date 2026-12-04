# Capítulo 10. Criterios de diseño: del problema a la arquitectura

Hasta ahora hemos visto **cómo funciona** una red por dentro. Este capítulo trata de **cómo se diseña**: cuántas capas, cuántas neuronas, cuánta regularización, qué optimizar y cómo saber si el diseño es bueno. No hay fórmulas mágicas, pero sí criterios razonados que evitan el "probé muchas redes y me quedé con la que dio más exactitud".

En este capítulo:

* la primera pregunta: **¿qué decisión quiero tomar?**;
* el **presupuesto de parámetros** y una heurística para proponer una arquitectura inicial;
* la ***batch normalization***;
* las **curvas de aprendizaje por tamaño de muestra**: ¿me sirven más datos o un modelo más grande?;
* la **búsqueda aleatoria** de hiperparámetros;
* **leer lo que pasa dentro del antro**: importancia de variables por permutación;
* una lista de verificación final.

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
from sklearn import metrics

keras.utils.set_random_seed(42)
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
```

## 10.1 Primero, la decisión

Al final del antro siempre hay **una** decisión. Antes de pensar en porteros, hay que tenerla clara:

| Pregunta del negocio | Tipo de problema | Salida | Pérdida | Métrica que importa |
|---|---|---|---|---|
| ¿Cuánto gastará este cliente? | Regresión | 1 lineal | MSE / MAE / Huber | MAE en pesos |
| ¿Entra o no entra? | Binaria | 1 sigmoide | BCE | Según costos: sensibilidad, precisión, costo total |
| ¿A qué zona va? | Multiclase | $K$ softmax | CCE | Exactitud, F1 macro |
| ¿Qué servicios le interesan? | Multietiqueta | $K$ sigmoides | BCE | F1 por etiqueta |
| ¿Cuánto gastará con 90 % de seguridad? | Regresión cuantílica | 1 lineal | Cuantílica | Cobertura del intervalo |

Errores frecuentes que **ningún número de porteros arregla**:

* tratar como clasificación algo que es regresión (o al revés: discretizar el gasto en "alto/bajo" tira información);
* usar exactitud cuando una clase es rara o crítica;
* optimizar una pérdida que no refleja la decisión (por ejemplo, MSE cuando los atípicos no importan, o ignorar los costos asimétricos).

**La pérdida y la métrica hacen trabajos distintos.** En el antro, la pérdida es el **capitán** que entrena a los porteros noche a noche (debe ser diferenciable); la métrica es el **gerente** que decide si el antro está funcionando (debe reflejar el objetivo real). Si la pérdida baja pero la métrica no mejora, no es necesariamente un error: estás entrenando una cosa y evaluando otra. Elige la pérdida como el mejor **sustituto diferenciable** de la métrica.

## 10.2 ¿Cuántos porteros? El presupuesto de parámetros

Una red con $P$ parámetros entrenada con $d$ ejemplos puede **memorizar** fácilmente si $P\gg d$. No existe una regla exacta (las redes modernas tienen muchos más parámetros que datos y aun así generalizan, gracias a la regularización implícita del descenso de gradiente y a la estructura de los datos), pero en **datos tabulares pequeños** un presupuesto prudente de parámetros es un excelente punto de partida.

El curso del que nace este libro propone una heurística para regresión y clasificación tabular. Sus ideas:

1. **Presupuesto**: a lo más $k$ parámetros por ejemplo, $P_{max} = k\cdot d$ (con $k\approx10$).
2. **Primera capa**: un poco más ancha que la entrada ($c_1\cdot n_0$, con $c_1\approx2$) para que la red pueda "expandir" las variables en combinaciones útiles, sin pasarse del presupuesto ni de un ancho máximo $n_{max}$ que crece con $d$.
3. **Embudo**: cada capa siguiente tiene una fracción $r\approx0.5$ de la anterior, hasta un mínimo $n_{min}\approx8$ neuronas o un máximo de $L_{max}\approx4$ capas.
4. **Recorte**: si el total de parámetros excede el presupuesto, quitar capas o adelgazar la primera.
5. **Regularización** según el tamaño de muestra y la ocupación del presupuesto $\rho = P/P_{max}$: más *dropout* y más L2 cuanto menos datos y más lleno esté el presupuesto.

Implementémosla:

```python
def cuenta_parametros(n0, capas, n_salida=1):
    tamanos = [n0] + list(capas) + [n_salida]
    return sum((a + 1) * b for a, b in zip(tamanos[:-1], tamanos[1:]))

def disena_red(d, n0, n_salida=1, k=10, c1=2.0, r=0.5, n_min=8, L_max=4):
    """Propone capas ocultas y regularización para una red densa tabular con d ejemplos y n0 variables."""
    if d < 2 * n0:
        return {"aviso": "Conjunto muy pequeño para una red: alto riesgo de sobreajuste"}
    n_max = min(1024, max(64, d // 4))
    P_max = k * d
    n1 = min(int(c1 * n0), P_max // (n0 + 1), n_max)
    if n1 < n_min:
        return {"aviso": "Presupuesto insuficiente para una capa de al menos n_min neuronas"}
    capas = [n1]
    while len(capas) < L_max and int(r * capas[-1]) >= n_min:
        capas.append(min(int(r * capas[-1]), n_max))
    while cuenta_parametros(n0, capas, n_salida) > P_max:          # recorte
        if len(capas) > 1:
            capas.pop()
        else:
            capas[0] = int(0.9 * capas[0])
            if capas[0] < n_min:
                return {"aviso": "Presupuesto insuficiente"}
    P = cuenta_parametros(n0, capas, n_salida)
    rho = P / P_max
    dropout = (0.35 if d < 2000 else 0.25 if d < 20000 else 0.1) * (0.5 + 0.5 * rho)
    l2 = (1e-3 if d < 2000 else 1e-4 if d < 20000 else 1e-5) * (0.5 + rho)
    paciencia = 30 if d < 2000 else 15 if d < 20000 else 8
    return {"capas": capas, "parámetros": P, "P_max": P_max, "ρ": round(rho, 2),
            "dropout": round(dropout, 2), "L2": float(f"{l2:.1e}"), "paciencia": paciencia}

casos = {"clientes (570 × 13)": (456, 13), "autos mpg (392 × 9)": (313, 9), "corazón (868 × 18)": (694, 18),
         "telco (6932 × 45)": (5545, 45), "dígitos (1797 × 64)": (1437, 64), "vidrios (204 × 9)": (163, 9),
         "hipotético (200 000 × 30)": (200000, 30)}
print(pd.DataFrame({nombre: disena_red(d, n0) for nombre, (d, n0) in casos.items()}).T.to_string())
```

(Aquí $d$ es el número de ejemplos de **entrenamiento**, el 80 % del total). La heurística propone redes **modestas** para conjuntos pequeños, que es justo lo que la experiencia de los capítulos anteriores nos enseñó: con unos cientos de ejemplos tabulares, una red grande sin regularizar memoriza.

No es una ley: es un **punto de partida razonado** que después se valida (sección 10.5). Lo que importa es el principio: **el antro mínimo suficiente**. Más salones no garantizan mejores decisiones, y si el antro ya decide bien con cierta estructura, crecerlo solo aumenta el riesgo de memorizar caras en lugar de aprender patrones.

## 10.3 *Batch normalization*

Al entrenar, la distribución de las entradas de cada capa cambia constantemente (porque cambian los pesos de las capas anteriores). La ***batch normalization*** (Ioffe y Szegedy, 2015) normaliza las activaciones de una capa **con las estadísticas del mini-lote** y luego les aplica una escala y un desplazamiento aprendibles:

$$\hat z_i = \frac{z_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad\text{BN}(z_i) = \gamma\,\hat z_i+\beta,$$

donde $\mu_B$ y $\sigma_B^2$ son la media y la varianza de esa neurona en el mini-lote, y $\gamma$, $\beta$ son parámetros que se aprenden (así la red puede deshacer la normalización si le conviene). Durante el entrenamiento se mantiene un **promedio móvil** de $\mu$ y $\sigma^2$, que es lo que se usa al **predecir** (cuando puede no haber lote).

Efectos prácticos:

* permite **tasas de aprendizaje mayores** y hace el entrenamiento menos sensible a la inicialización;
* tiene un ligero efecto **regularizador** (el ruido de las estadísticas del lote);
* es casi obligatoria en redes convolucionales profundas (capítulo 11).

Comparemos una red profunda de 10 capas en los dígitos con y sin BN, con una tasa de aprendizaje agresiva:

```python
from sklearn.datasets import load_digits
digitos = load_digits()
Xd = (digitos.data / 16).astype("float32"); yd = digitos.target
Xd_ent, Xd_val, yd_ent, yd_val = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)

def red_profunda(bn, lr):
    keras.utils.set_random_seed(0)
    capas = [keras.layers.Input(shape=(64,))]
    for _ in range(10):
        capas.append(keras.layers.Dense(64, use_bias=not bn))      # con BN el sesgo sobra (β lo reemplaza)
        if bn: capas.append(keras.layers.BatchNormalization())
        capas.append(keras.layers.Activation("relu"))
    capas.append(keras.layers.Dense(10, activation="softmax"))
    m = keras.Sequential(capas)
    m.compile(optimizer=keras.optimizers.SGD(lr, momentum=0.9), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

fig, eje = plt.subplots()
for bn in [False, True]:
    for lr in [0.01, 0.1]:
        h = red_profunda(bn, lr).fit(Xd_ent, yd_ent, validation_data=(Xd_val, yd_val), epochs=30, batch_size=32, verbose=0).history
        eje.plot(h["val_accuracy"], label=f"{'con' if bn else 'sin'} BN, η = {lr}: final {h['val_accuracy'][-1]:.3f}")
eje.set_xlabel("Época"); eje.set_ylabel("Exactitud de validación"); eje.legend(); plt.show()
```

La capa `BatchNormalization` cuenta con 4 parámetros por neurona: $\gamma$ y $\beta$ (entrenables) y la media y varianza móviles (no entrenables):

```python
red_profunda(True, 0.1).summary(line_length=90)
```

Alternativas relacionadas: la ***layer normalization*** normaliza sobre las neuronas de **cada ejemplo** (no sobre el lote), así que no depende del tamaño del lote; es la usada en redes recurrentes y Transformers.

## 10.4 ¿Más datos o más modelo? Curvas por tamaño de muestra

Una pregunta de diseño clave antes de invertir esfuerzo: si consigo más datos, ¿mejorará el modelo? Las **curvas de aprendizaje por tamaño de muestra** lo responden: entrenamos con fracciones crecientes de los datos y medimos el desempeño en validación.

Usamos los clientes de la compañía telefónica:

```python
telco = pd.read_csv("data/telco.csv")
cat_t = [c for c in telco.columns if telco[c].dtype not in ("float64", "int64")]
Xt = pd.get_dummies(telco.drop(columns="Churn"), columns=cat_t, dtype="float32").to_numpy()
yt = telco["Churn"].to_numpy("float32")
Xt_ent, Xt_val, yt_ent, yt_val = train_test_split(Xt, yt, test_size=0.25, stratify=yt, random_state=0)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def red_telco(n_ent, capas=(64, 32), dropout=0.3, l2=0.0, lr=1e-3, semilla=0):
    keras.utils.set_random_seed(semilla)
    norm = keras.layers.Normalization(); norm.adapt(Xt_ent[:n_ent])
    c = [keras.layers.Input(shape=(Xt.shape[1],)), norm]
    for n in capas:
        c += [keras.layers.Dense(n, activation="relu", kernel_regularizer=keras.regularizers.l2(l2) if l2 else None),
              keras.layers.Dropout(dropout)]
    m = keras.Sequential(c + [keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy")
    return m

filas = []
for n in [150, 300, 600, 1200, 2400, len(Xt_ent)]:
    m = red_telco(n)
    m.fit(Xt_ent[:n], yt_ent[:n], validation_data=(Xt_val, yt_val), epochs=300, batch_size=32, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
    p_red_ent, p_red_val = m.predict(Xt_ent[:n], verbose=0).ravel(), m.predict(Xt_val, verbose=0).ravel()
    rl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xt_ent[:n], yt_ent[:n])
    filas.append({"n": n, "red: entrenamiento": metrics.roc_auc_score(yt_ent[:n], p_red_ent),
                  "red: validación": metrics.roc_auc_score(yt_val, p_red_val),
                  "logística: validación": metrics.roc_auc_score(yt_val, rl.predict_proba(Xt_val)[:, 1])})
curva = pd.DataFrame(filas).set_index("n")
curva.plot(marker="o", logx=True); plt.ylabel("AUC ROC"); plt.xlabel("Ejemplos de entrenamiento (escala log)")
plt.title("Curvas de aprendizaje por tamaño de muestra"); plt.show()
print(curva.round(3))
```

Cómo leerlas:

* Si la brecha entre entrenamiento y validación es **grande** y la validación sigue **subiendo** al añadir datos, conseguir más datos ayudará.
* Si las curvas ya **convergieron** (meseta, brecha pequeña), más datos del mismo tipo no ayudarán mucho: hace falta un modelo más expresivo o, sobre todo, **mejores variables**.

En `telco`, la red y la regresión logística convergen a valores muy parecidos (AUC ≈ 0.86): la información disponible en estas variables parece estar casi agotada, y la diferencia la harían nuevas variables (historial de quejas, uso del servicio…), no más porteros.

## 10.5 Búsqueda de hiperparámetros

Los hiperparámetros de una red (número de capas, neuronas, *dropout*, L2, tasa de aprendizaje, tamaño del lote…) interactúan entre sí. Tres estrategias:

* **Búsqueda en rejilla**: probar todas las combinaciones de una lista de valores. Su costo crece exponencialmente con el número de hiperparámetros.
* **Búsqueda aleatoria** (Bergstra y Bengio, 2012): muestrear combinaciones al azar. Con el mismo presupuesto, explora **más valores distintos** de cada hiperparámetro, lo que importa porque casi siempre solo unos pocos hiperparámetros influyen de verdad.
* **Optimización bayesiana** y variantes (Hyperband, Optuna, KerasTuner): usan los resultados anteriores para elegir dónde probar después.

Las cantidades de escala (tasa de aprendizaje, L2) se muestrean en **escala logarítmica**: entre $10^{-4}$ y $10^{-2}$ hay tanto "espacio" interesante como entre $10^{-3}$ y $10^{-2}$.

```python
rng = np.random.default_rng(0)
def configuracion_aleatoria():
    n_capas = int(rng.integers(1, 4))
    ancho = int(rng.choice([16, 32, 64, 128, 256]))
    return {"capas": tuple(max(8, ancho // 2 ** i) for i in range(n_capas)),
            "dropout": round(float(rng.uniform(0, 0.5)), 2),
            "l2": float(f"{10 ** rng.uniform(-6, -2):.1e}"),
            "lr": float(f"{10 ** rng.uniform(-4, -2):.1e}")}

resultados = []
for i in range(12):
    cfg = configuracion_aleatoria()
    m = red_telco(len(Xt_ent), capas=cfg["capas"], dropout=cfg["dropout"], l2=cfg["l2"], lr=cfg["lr"], semilla=i)
    h = m.fit(Xt_ent, yt_ent, validation_data=(Xt_val, yt_val), epochs=200, batch_size=64, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)]).history
    auc = metrics.roc_auc_score(yt_val, m.predict(Xt_val, verbose=0).ravel())
    resultados.append({**cfg, "épocas": len(h["loss"]), "val loss": min(h["val_loss"]), "AUC val": auc,
                       "parámetros": m.count_params()})
busqueda = pd.DataFrame(resultados).sort_values("val loss")
print(busqueda.head(8).to_string(index=False))
print("…\nPeores:"); print(busqueda.tail(3).to_string(index=False))
```

```python
fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
for eje, col in zip(ejes, ["lr", "l2", "dropout"]):
    eje.scatter(busqueda[col], busqueda["val loss"])
    eje.set_xlabel(col); eje.set_ylabel("Pérdida de validación")
    if col != "dropout": eje.set_xscale("log")
plt.tight_layout(); plt.show()
```

Los gráficos de dispersión muestran qué hiperparámetros **importan**. En este problema, sin embargo, casi todas las configuraciones quedan en un rango estrecho (pérdidas de validación entre ≈0.41 y ≈0.44, AUC entre ≈0.85 y ≈0.86): redes de 1 000 o de 16 000 parámetros, con poco o mucho *dropout*, llegan prácticamente al mismo lugar. La excepción es la red más grande con casi nada de *dropout*, que sobreajusta (pérdida ≈0.49). (Recuerda que la pérdida de validación de Keras incluye la penalización L2, por eso conviene mirar también el AUC). Es otra señal de que el techo lo ponen los datos, no la arquitectura.

Comparemos el ganador de las 12 configuraciones con la propuesta de la heurística de la sección 10.2, sin búsqueda alguna:

```python
propuesta = disena_red(len(Xt_ent), Xt.shape[1])
print("Propuesta de la heurística:", propuesta)
m = red_telco(len(Xt_ent), capas=propuesta["capas"], dropout=propuesta["dropout"], l2=propuesta["L2"], lr=1e-3)
m.fit(Xt_ent, yt_ent, validation_data=(Xt_val, yt_val), epochs=300, batch_size=64, verbose=0,
      callbacks=[keras.callbacks.EarlyStopping(patience=propuesta["paciencia"], restore_best_weights=True)])
print(f"AUC de validación — heurística: {metrics.roc_auc_score(yt_val, m.predict(Xt_val, verbose=0).ravel()):.4f};"
      f"  mejor de la búsqueda: {busqueda['AUC val'].max():.4f}")
```

Un diseño razonado de entrada queda muy cerca del mejor encontrado por búsqueda. **Ojo**: elegir la mejor de 12 configuraciones en validación sobreestima ligeramente su desempeño (estamos "ajustando a la validación"); la evaluación definitiva siempre es en una prueba que no se usó para elegir.

## 10.6 Leer lo que pasa dentro del antro: importancia por permutación

Una red no tiene coeficientes interpretables como una regresión lineal. Una técnica sencilla y agnóstica al modelo para saber **qué variables usa** es la **importancia por permutación**: barajar al azar los valores de una variable en el conjunto de validación (rompiendo su relación con la respuesta) y medir cuánto empeora el modelo. Si empeora mucho, el modelo dependía de esa variable.

Como las variables *one-hot* de una misma categórica deben barajarse **juntas**, agrupamos las columnas por variable original:

```python
columnas = pd.get_dummies(telco.drop(columns="Churn"), columns=cat_t, dtype="float32").columns
grupos = {v: [i for i, c in enumerate(columnas) if c == v or c.startswith(v + "_")] for v in telco.columns if v != "Churn"}

def importancia_permutacion(modelo, X, y, grupos, repeticiones=5, semilla=0):
    rng = np.random.default_rng(semilla)
    base = metrics.roc_auc_score(y, modelo.predict(X, verbose=0).ravel())
    resultado = {}
    for nombre, cols in grupos.items():
        caidas = []
        for _ in range(repeticiones):
            Xp = X.copy(); Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]
            caidas.append(base - metrics.roc_auc_score(y, modelo.predict(Xp, verbose=0).ravel()))
        resultado[nombre] = np.mean(caidas)
    return pd.Series(resultado).sort_values()

importancias = importancia_permutacion(m, Xt_val, yt_val, grupos)
importancias.plot.barh(figsize=(7, 6)); plt.xlabel("Caída del AUC al permutar la variable"); plt.title("¿Qué miran los porteros?"); plt.show()
print(importancias.sort_values(ascending=False).head(5).round(4))
```

El tipo de **contrato**, la **antigüedad** (`tenure`) y el servicio de internet dominan: los clientes mes a mes, recientes y con fibra óptica abandonan más. Este tipo de análisis responde preguntas de diseño ("¿esta variable aporta algo?") y de negocio ("¿en qué clientes enfocar la retención?"), y sirve para detectar **fugas de información** (una variable sospechosamente importante, como el colesterol = 0 del capítulo 8).

## 10.7 Lista de verificación de diseño

1. **La decisión**: ¿regresión, binaria, multiclase, multietiqueta? ¿Qué métrica refleja el objetivo real? ¿Hay costos asimétricos?
2. **Línea base**: ¿qué logra un modelo trivial (la media, la clase mayoritaria) y uno clásico (regresión lineal/logística, bosque aleatorio)?
3. **Datos**: separación correcta (prueba intocable), preprocesamiento ajustado solo con entrenamiento, faltantes disfrazados, fugas de información.
4. **Arquitectura inicial**: modesta y acorde al presupuesto de parámetros; ReLU + He; salida y pérdida según la decisión.
5. **Optimización**: Adam, $\eta = 10^{-3}$ (o prueba de rango), lotes de 32–128, parada temprana.
6. **Sobreajusta primero, regulariza después**: verifica que la red puede aprender (sobreajustar un subconjunto), luego añade L2, *dropout*, BN según las curvas.
7. **Diagnóstico**: curvas de aprendizaje por época y por tamaño de muestra.
8. **Búsqueda** de hiperparámetros con presupuesto, en escala log, evaluada en validación.
9. **Interpretación**: importancia por permutación, errores típicos, calibración.
10. **Prueba final**, una sola vez, y documentación de todas las decisiones.

Deep learning no es probar todo hasta que algo funcione: es **saber qué reglas poner en el antro y por qué**. En los dos capítulos siguientes cambiaremos el tipo de porteros —especializados en imágenes (CNN) y con memoria (RNN)—, pero la lógica de diseño será la misma.

## Resumen

* Define primero la **decisión**, la pérdida (el capitán que entrena) y la métrica (el gerente que evalúa).
* Un **presupuesto de parámetros** proporcional a los datos da arquitecturas iniciales razonables para datos tabulares; la heurística del embudo es un punto de partida, no una ley.
* La ***batch normalization*** normaliza con estadísticas del lote; permite tasas mayores y estabiliza redes profundas.
* Las **curvas por tamaño de muestra** dicen si conviene conseguir más datos o mejores variables.
* La **búsqueda aleatoria** en escala logarítmica es simple y eficaz; cuidado con sobreajustar a la validación.
* La **importancia por permutación** revela qué variables usa la red y ayuda a detectar fugas.

## Ejercicios

1. Calcula a mano el número de parámetros de una red 45-90-45-22-11-1.
2. ¿Por qué con `BatchNormalization` después de una `Dense` se puede quitar el sesgo de la `Dense`?
3. ¿Qué pasa con la BN si entrenas con lotes de tamaño 1?
4. En una curva de aprendizaje por tamaño de muestra, el AUC de entrenamiento es 0.99 y el de validación 0.70, y ambos se mantienen al duplicar los datos. ¿Qué harías?
5. ¿Por qué las variables *one-hot* de una misma categórica se permutan juntas?
6. **Práctica.** Aplica `disena_red` al problema del corazón (capítulo 8) y compara su desempeño con la red (32, 16) que usamos allí.
7. **Práctica.** Repite la búsqueda aleatoria con 40 configuraciones y calcula la correlación de Spearman entre cada hiperparámetro y la pérdida de validación.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $46\cdot90 + 91\cdot45 + 46\cdot22 + 23\cdot11 + 12\cdot1 = 4140+4095+1012+253+12 = 9512$.
2. Porque la BN resta la media del lote (que elimina cualquier constante sumada) y luego suma $\beta$, que cumple el papel del sesgo.
3. La varianza del lote es 0 y la media es el propio ejemplo: la salida normalizada sería siempre 0 (más $\beta$). La BN no funciona con lotes diminutos; usa *layer normalization*.
4. Brecha grande y estable: sobreajuste que no se corrige con algo más de datos; regulariza más, reduce el modelo o mejora las variables.
5. Porque juntas representan una sola variable; permutarlas por separado crearía combinaciones imposibles (dos categorías activas a la vez).
6. Depende de la semilla; suele quedar muy parecido.
7. Usa `scipy.stats.spearmanr`.
</details>
