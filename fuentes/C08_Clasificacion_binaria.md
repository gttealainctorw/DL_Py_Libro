# Capítulo 8. Clasificación binaria

Ahora el gerente del antro no predice un número: toma una **decisión de sí o no**. ¿Tiene este paciente una enfermedad cardiaca? ¿Abandonará este cliente la compañía telefónica? En este capítulo:

* la anatomía de una red de clasificación binaria (sigmoide + entropía cruzada);
* un caso completo con **datos médicos** que mezclan variables numéricas y categóricas, y que esconden valores faltantes;
* las **métricas**: matriz de confusión, precisión, sensibilidad, F1, curvas ROC y PR;
* la elección del **umbral** de decisión según los costos;
* la **calibración** de las probabilidades;
* el **desbalance** de clases: pesos por clase e inicialización del sesgo, con un caso de abandono de clientes.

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

## 8.1 Anatomía

| Componente | Elección |
|---|---|
| Capa de salida | **1 neurona con sigmoide**: $\hat p = \sigma(z) = P(y = 1\mid\mathbf{x})$ |
| Pérdida | **Entropía cruzada binaria** (capítulo 5) |
| Decisión | $\hat y = 1$ si $\hat p\ge t$ (umbral $t$, por omisión 0.5) |
| Métricas | Exactitud, precisión, sensibilidad, AUC… según el problema |

La red produce una **probabilidad**, no una decisión. La decisión depende además del umbral, que es una elección de negocio (o médica), no un parámetro que la red aprenda.

## 8.2 Caso de estudio: enfermedad cardiaca

El archivo `heart.csv` contiene 868 pacientes con 11 variables clínicas y el diagnóstico (`HeartDisease`: 1 = enfermedad cardiaca).

```python
corazon = pd.read_csv("data/heart.csv")
print(corazon.shape, "— proporción con enfermedad:", round(corazon["HeartDisease"].mean(), 3))
corazon.head()
```

| Variable | Significado |
|---|---|
| `Age`, `Sex` | Edad, sexo (M/F) |
| `ChestPainType` | Tipo de dolor de pecho: TA típica, ATA atípica, NAP no anginoso, ASY asintomático |
| `RestingBP` | Presión arterial en reposo (mm Hg) |
| `Cholesterol` | Colesterol sérico (mg/dl) |
| `FastingBS` | Glucosa en ayunas > 120 mg/dl (1/0) |
| `RestingECG` | Electrocardiograma en reposo: Normal, ST, LVH |
| `MaxHR` | Frecuencia cardiaca máxima alcanzada |
| `ExerciseAngina` | Angina inducida por ejercicio (Y/N) |
| `Oldpeak` | Depresión del segmento ST inducida por ejercicio |
| `ST_Slope` | Pendiente del segmento ST en el pico del ejercicio: Up, Flat, Down |

### Exploración: un valor faltante disfrazado

```python
fig, ejes = plt.subplots(1, 3, figsize=(15, 3.8))
corazon["Cholesterol"].hist(bins=40, ax=ejes[0]); ejes[0].set_title("Colesterol")
pd.crosstab(corazon["ST_Slope"], corazon["HeartDisease"], normalize="index").plot.bar(stacked=True, ax=ejes[1])
ejes[1].set_title("Proporción con enfermedad según ST_Slope")
pd.crosstab(corazon["ChestPainType"], corazon["HeartDisease"], normalize="index").plot.bar(stacked=True, ax=ejes[2])
ejes[2].set_title("… según el tipo de dolor de pecho"); plt.tight_layout(); plt.show()
print("Pacientes con colesterol = 0:", (corazon["Cholesterol"] == 0).sum())
print("Proporción con enfermedad entre ellos:", round(corazon.loc[corazon["Cholesterol"] == 0, "HeartDisease"].mean(), 3))
```

Hay 161 pacientes con colesterol **cero**, lo cual es fisiológicamente imposible: es un **valor faltante** codificado como 0. Y, curiosamente, casi todos esos pacientes tienen la enfermedad (probablemente provienen de un hospital que no midió el colesterol y atendía casos graves). Si dejamos el 0 tal cual, la red aprenderá que "colesterol 0 = enfermo", un patrón que no se generalizaría a otros hospitales. Lo correcto es:

1. reemplazar el 0 por un valor plausible (la mediana del entrenamiento), y
2. añadir una variable indicadora `colesterol_faltante`, para que el modelo pueda usar la información de que el dato falta **de forma explícita** (y nosotros podamos vigilarla).

Lo mismo hacemos con el único paciente con presión arterial 0.

```python
def prepara(df, medianas):
    df = df.copy()
    for col in ["Cholesterol", "RestingBP"]:
        df[f"{col}_faltante"] = (df[col] == 0).astype("float32")
        df[col] = df[col].replace(0, medianas[col])
    return df

desarrollo, prueba = train_test_split(corazon, test_size=0.2, stratify=corazon["HeartDisease"], random_state=42)
entrenamiento, validacion = train_test_split(desarrollo, test_size=0.2, stratify=desarrollo["HeartDisease"], random_state=42)
medianas = entrenamiento[["Cholesterol", "RestingBP"]].replace(0, np.nan).median()
entrenamiento, validacion, prueba = (prepara(d, medianas) for d in (entrenamiento, validacion, prueba))
print("Medianas de entrenamiento usadas para imputar:", medianas.to_dict())
```

### El modelo: preprocesamiento dentro de la red

Como en el capítulo 7, el modelo recibe los datos crudos. Las variables categóricas pasan por `StringLookup` en modo *one-hot*:

```python
numericas = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak", "Cholesterol_faltante", "RestingBP_faltante"]
categoricas = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

def a_diccionario(df):
    d = {"numericas": df[numericas].to_numpy("float32")}
    d.update({c: tf.constant(df[c].astype(str).tolist())[:, None] for c in categoricas})   # textos como tensores de TensorFlow
    return d

def red_corazon(ocultas=(32, 16), dropout=0.3, semilla=0):
    keras.utils.set_random_seed(semilla)
    entrada_num = keras.Input(shape=(len(numericas),), name="numericas")
    norm = keras.layers.Normalization(); norm.adapt(entrenamiento[numericas].to_numpy("float32"))
    partes, entradas = [norm(entrada_num)], [entrada_num]
    for c in categoricas:
        e = keras.Input(shape=(1,), dtype="string", name=c)
        vocab = sorted(entrenamiento[c].astype(str).unique())
        partes.append(keras.layers.StringLookup(vocabulary=vocab, output_mode="one_hot", num_oov_indices=1)(e))
        entradas.append(e)
    x = keras.layers.Concatenate()(partes)
    for n in ocultas:
        x = keras.layers.Dense(n, activation="relu")(x)
        x = keras.layers.Dropout(dropout)(x)
    salida = keras.layers.Dense(1, activation="sigmoid")(x)
    modelo = keras.Model(entradas, salida)
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                   metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return modelo

y_ent, y_val, y_pru = (d["HeartDisease"].to_numpy("float32") for d in (entrenamiento, validacion, prueba))
modelo = red_corazon()
h = modelo.fit(a_diccionario(entrenamiento), y_ent, validation_data=(a_diccionario(validacion), y_val),
               epochs=500, batch_size=32, verbose=0,
               callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True)]).history
fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
ejes[0].plot(h["loss"], label="entrenamiento"); ejes[0].plot(h["val_loss"], label="validación"); ejes[0].set_title("Entropía cruzada")
ejes[1].plot(h["auc"], label="entrenamiento"); ejes[1].plot(h["val_auc"], label="validación"); ejes[1].set_title("AUC")
for e in ejes: e.legend(); e.set_xlabel("Época")
plt.tight_layout(); plt.show()
print(f"{len(h['loss'])} épocas; mejor pérdida de validación {min(h['val_loss']):.3f}")
```

## 8.3 Evaluación

### La matriz de confusión y sus métricas

Con el umbral 0.5, cada paciente cae en una de cuatro casillas:

|  | Predicho sano ($\hat y=0$) | Predicho enfermo ($\hat y=1$) |
|---|---|---|
| **Sano** ($y=0$) | Verdadero negativo (VN) | Falso positivo (FP) |
| **Enfermo** ($y=1$) | Falso negativo (FN) | Verdadero positivo (VP) |

De ella salen las métricas habituales:

* **Exactitud** $= \frac{VP+VN}{n}$: fracción de aciertos.
* **Precisión** $= \frac{VP}{VP+FP}$: de los que la red señala como enfermos, ¿cuántos lo están?
* **Sensibilidad** (*recall*, tasa de verdaderos positivos) $= \frac{VP}{VP+FN}$: de los enfermos, ¿cuántos detecta?
* **Especificidad** $= \frac{VN}{VN+FP}$: de los sanos, ¿cuántos reconoce como sanos?
* **F1** $= \frac{2\cdot\text{precisión}\cdot\text{sensibilidad}}{\text{precisión}+\text{sensibilidad}}$: media armónica de ambas.

```python
p_val = modelo.predict(a_diccionario(validacion), verbose=0).ravel()
p_pru = modelo.predict(a_diccionario(prueba), verbose=0).ravel()
y_hat = (p_pru >= 0.5).astype(int)
matriz = metrics.confusion_matrix(y_pru, y_hat)
metrics.ConfusionMatrixDisplay(matriz, display_labels=["sano", "enfermo"]).plot(cmap="Blues"); plt.grid(False); plt.show()
print(metrics.classification_report(y_pru, y_hat, target_names=["sano", "enfermo"], digits=3))
print("AUC ROC de prueba:", round(metrics.roc_auc_score(y_pru, p_pru), 3))
```

### Comparación con modelos clásicos

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def tabla(df):
    return pd.get_dummies(df[numericas + categoricas], columns=categoricas, dtype=float)
X_des_cl = tabla(pd.concat([entrenamiento, validacion])); y_des_cl = np.r_[y_ent, y_val]
X_pru_cl = tabla(prueba).reindex(columns=X_des_cl.columns, fill_value=0)
modelos_clasicos = {"Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                    "Bosque aleatorio": RandomForestClassifier(500, min_samples_leaf=3, random_state=0)}
filas = []
for nombre, m in modelos_clasicos.items():
    p = m.fit(X_des_cl, y_des_cl).predict_proba(X_pru_cl)[:, 1]
    filas.append({"modelo": nombre, "exactitud": metrics.accuracy_score(y_pru, p >= 0.5), "AUC": metrics.roc_auc_score(y_pru, p),
                  "log loss": metrics.log_loss(y_pru, p)})
filas.append({"modelo": "Red neuronal", "exactitud": metrics.accuracy_score(y_pru, p_pru >= 0.5),
              "AUC": metrics.roc_auc_score(y_pru, p_pru), "log loss": metrics.log_loss(y_pru, p_pru)})
print(pd.DataFrame(filas).set_index("modelo").round(3))
```

Los tres modelos quedan muy parejos: con 868 pacientes y relaciones mayormente monótonas, una regresión logística ya captura casi toda la señal. Es un resultado frecuente (y sano de reconocer) en datos tabulares pequeños.

### Curvas ROC y precisión–sensibilidad

Cada umbral da una matriz de confusión distinta. La **curva ROC** grafica la sensibilidad contra la tasa de falsos positivos ($1-$ especificidad) para todos los umbrales; el **AUC** (área bajo la curva) es la probabilidad de que un enfermo elegido al azar reciba un $\hat p$ mayor que un sano elegido al azar. La **curva PR** grafica precisión contra sensibilidad y es más informativa cuando la clase positiva es rara.

```python
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
metrics.RocCurveDisplay.from_predictions(y_pru, p_pru, ax=ejes[0], name="red")
ejes[0].plot([0, 1], [0, 1], "k--", lw=1, label="azar"); ejes[0].legend()
metrics.PrecisionRecallDisplay.from_predictions(y_pru, p_pru, ax=ejes[1], name="red")
ejes[1].axhline(y_pru.mean(), color="k", ls="--", lw=1, label="azar (prevalencia)"); ejes[1].legend()
plt.tight_layout(); plt.show()
```

## 8.4 Elegir el umbral

En un tamizaje médico, **no detectar** a un enfermo (falso negativo) suele ser mucho más grave que mandar a un sano a una prueba adicional (falso positivo). Supongamos que queremos detectar al menos el **98 %** de los enfermos. Elegimos el umbral **en validación** (nunca en prueba) y luego comprobamos en prueba:

```python
precision, sensibilidad, umbrales = metrics.precision_recall_curve(y_val, p_val)
validos = np.where(sensibilidad[:-1] >= 0.98)[0]
umbral = umbrales[validos[-1]]                         # el mayor umbral que aún alcanza 98 % de sensibilidad
print(f"Umbral elegido en validación: {umbral:.3f}")
for nombre, t in [("umbral 0.5", 0.5), (f"umbral {umbral:.2f}", umbral), ("umbral 0.2", 0.2), ("umbral 0.1", 0.1)]:
    yh = (p_pru >= t).astype(int)
    vn, fp, fn, vp = metrics.confusion_matrix(y_pru, yh).ravel()
    print(f"{nombre:<12}  sensibilidad {vp / (vp + fn):.3f}   especificidad {vn / (vn + fp):.3f}   "
          f"precisión {vp / (vp + fp):.3f}   enfermos no detectados: {fn}   sanos enviados a más pruebas: {fp}")
```

Bajar el umbral intercambia falsos negativos por falsos positivos. No existe un umbral "correcto" universal: depende de los **costos** de cada error. Si un falso negativo cuesta $c_{FN}$ y un falso positivo $c_{FP}$, y las probabilidades están bien calibradas, el umbral que minimiza el costo esperado es

$$t^* = \frac{c_{FP}}{c_{FP}+c_{FN}}.$$

(Predecir "enfermo" cuesta $(1-\hat p)\,c_{FP}$ en promedio; predecir "sano" cuesta $\hat p\,c_{FN}$; conviene lo primero cuando $\hat p>t^*$). Por ejemplo, si un falso negativo es 9 veces peor que un falso positivo, $t^* = 0.1$.

## 8.5 Calibración

La fórmula anterior supone que $\hat p$ es una probabilidad **calibrada**: de los pacientes a los que la red asigna $\hat p\approx0.8$, aproximadamente el 80 % deben estar enfermos. El **diagrama de confiabilidad** lo comprueba:

```python
from sklearn.calibration import calibration_curve
p_des_rl = modelos_clasicos["Regresión logística"].predict_proba(X_pru_cl)[:, 1]
for nombre, p in [("red", p_pru), ("regresión logística", p_des_rl)]:
    frac, media = calibration_curve(y_pru, p, n_bins=8, strategy="quantile")
    plt.plot(media, frac, "o-", label=nombre)
plt.plot([0, 1], [0, 1], "k--", lw=1, label="calibración perfecta")
plt.xlabel("Probabilidad predicha (promedio del grupo)"); plt.ylabel("Fracción real de enfermos"); plt.legend(); plt.show()
print("Puntuación de Brier (menor es mejor): red", round(metrics.brier_score_loss(y_pru, p_pru), 4),
      "| logística", round(metrics.brier_score_loss(y_pru, p_des_rl), 4))
```

Las redes entrenadas con entropía cruzada suelen estar razonablemente calibradas cuando son pequeñas y se detienen a tiempo; las redes muy grandes tienden a ser **demasiado confiadas**. Si hace falta, se puede recalibrar en validación con el **escalado de temperatura** ($\hat p = \sigma(z/T)$, eligiendo $T$) o con regresión isotónica.

## 8.6 Caso de estudio: abandono de clientes y desbalance

El archivo `telco.csv` contiene 6 932 clientes de una compañía telefónica y si abandonaron el servicio (`Churn`). Solo el 26.5 % lo hizo: las clases están **desbalanceadas**.

```python
telco = pd.read_csv("data/telco.csv")
print(telco.shape, "— tasa de abandono:", round(telco["Churn"].mean(), 3))
categoricas_t = [c for c in telco.columns if telco[c].dtype != "float64" and telco[c].dtype != "int64"]
numericas_t = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
print("Categóricas:", categoricas_t)
telco.groupby("Contract")["Churn"].agg(["mean", "size"]).round(3)
```

Con desbalance, la exactitud engaña: un modelo que dice "nadie abandona" acierta el 73.5 %. Usaremos el **AUC PR** (área bajo la curva precisión–sensibilidad) y el F1 de la clase minoritaria.

Esta vez usamos un preprocesamiento más directo: *one-hot* con pandas y normalización dentro de la red.

```python
Xt = pd.get_dummies(telco.drop(columns="Churn"), columns=categoricas_t, dtype="float32")
yt = telco["Churn"].to_numpy("float32")
Xt_des, Xt_pru, yt_des, yt_pru = train_test_split(Xt, yt, test_size=0.2, stratify=yt, random_state=0)
Xt_ent, Xt_val, yt_ent, yt_val = train_test_split(Xt_des, yt_des, test_size=0.2, stratify=yt_des, random_state=0)
norm_t = keras.layers.Normalization(); norm_t.adapt(Xt_ent.to_numpy())
print("Variables tras one-hot:", Xt.shape[1])
```

Probamos tres estrategias:

1. **Nada especial.**
2. **Inicializar el sesgo de salida** en $b_0 = \log\frac{p}{1-p}$, donde $p$ es la proporción de positivos. Así la red **empieza** prediciendo la tasa base en lugar de 0.5, lo que evita que las primeras épocas se gasten aprendiendo el desbalance.
3. **Pesos por clase** $w_c = \frac{n}{2\,n_c}$: cada abandono pesa en la pérdida unas 1.9 veces lo que pesa un cliente que se queda.

```python
p_pos = yt_ent.mean()
pesos_clase = {0: float(len(yt_ent) / (2 * (yt_ent == 0).sum())), 1: float(len(yt_ent) / (2 * (yt_ent == 1).sum()))}
print("Sesgo inicial log(p/(1-p)) =", round(np.log(p_pos / (1 - p_pos)), 3), "  pesos por clase:", {k: round(v, 2) for k, v in pesos_clase.items()})

def red_telco(sesgo_inicial=None, semilla=0):
    keras.utils.set_random_seed(semilla)
    m = keras.Sequential([keras.layers.Input(shape=(Xt.shape[1],)), norm_t,
                          keras.layers.Dense(64, activation="relu"), keras.layers.Dropout(0.3),
                          keras.layers.Dense(32, activation="relu"), keras.layers.Dropout(0.3),
                          keras.layers.Dense(1, activation="sigmoid",
                                             bias_initializer=keras.initializers.Constant(sesgo_inicial) if sesgo_inicial is not None else "zeros")])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[keras.metrics.AUC(curve="PR", name="auc_pr")])
    return m

estrategias = {"nada especial": ({}, None), "sesgo inicial": ({}, np.log(p_pos / (1 - p_pos))),
               "pesos por clase": ({"class_weight": pesos_clase}, None)}
filas, probas = [], {}
for nombre, (extra, sesgo) in estrategias.items():
    m = red_telco(sesgo)
    perdida_inicial = m.evaluate(Xt_ent, yt_ent, verbose=0)[0]
    m.fit(Xt_ent, yt_ent, validation_data=(Xt_val, yt_val), epochs=200, batch_size=64, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc_pr", mode="max", patience=15, restore_best_weights=True)], **extra)
    p = m.predict(Xt_pru, verbose=0).ravel(); probas[nombre] = p
    yh = p >= 0.5
    filas.append({"estrategia": nombre, "pérdida inicial": perdida_inicial, "AUC PR": metrics.average_precision_score(yt_pru, p),
                  "AUC ROC": metrics.roc_auc_score(yt_pru, p), "sensibilidad (t=0.5)": metrics.recall_score(yt_pru, yh),
                  "precisión (t=0.5)": metrics.precision_score(yt_pru, yh), "F1 (t=0.5)": metrics.f1_score(yt_pru, yh)})
print(pd.DataFrame(filas).set_index("estrategia").round(3))
```

Observa:

* El **sesgo inicial** reduce la pérdida al empezar (de ≈0.66, cerca de $\log2\approx0.69$, a ≈0.59, muy cerca de la entropía de la tasa base, $-[p\log p+(1-p)\log(1-p)]\approx0.58$): un arranque más limpio. El resultado final es prácticamente el mismo.
* Los **pesos por clase** casi no cambian el AUC (la capacidad de **ordenar** a los clientes por riesgo) pero desplazan las probabilidades hacia arriba: con el umbral 0.5 detectan muchos más abandonos (mayor sensibilidad) a costa de precisión. Es, en buena medida, equivalente a **mover el umbral**.

Por eso, con desbalance, a menudo basta con entrenar normalmente y **elegir bien el umbral**. Supongamos que retener a un cliente con una oferta cuesta 100 y que perder a un cliente cuesta 500, y que la oferta funciona siempre (un supuesto optimista). El umbral óptimo teórico es $t^* = 100/(100+500)\approx0.17$:

```python
p = probas["nada especial"]
umbrales = np.linspace(0.05, 0.95, 91)
costo = [((p >= t) & (yt_pru == 0)).sum() * 100 + ((p < t) & (yt_pru == 1)).sum() * 500 for t in umbrales]
plt.plot(umbrales, costo); plt.axvline(100 / 600, color="r", ls="--", label="t* teórico = 1/6")
mejor = umbrales[int(np.argmin(costo))]
plt.axvline(mejor, color="g", ls=":", label=f"mejor en prueba ≈ {mejor:.2f}")
plt.xlabel("Umbral"); plt.ylabel("Costo total en el conjunto de prueba"); plt.legend(); plt.show()
print(f"Costo con umbral 0.5: {costo[45]:,}   con t* = 1/6: {costo[int(np.argmin(np.abs(umbrales - 1/6)))]:,}   sin hacer nada: {int(yt_pru.sum()) * 500:,}")
```

Con el mismo modelo, sin reentrenar nada, pasar del umbral 0.5 al umbral de costos $t^*=1/6$ reduce el costo total en más de un tercio (de ≈89 000 a ≈57 000), y ambos están muy por debajo de no hacer nada (184 000). Compara en la gráfica el mínimo empírico con el teórico: cuanto más cerca estén, mejor calibradas están las probabilidades. Elegir el umbral con los costos del negocio suele valer más que cualquier ajuste fino de la arquitectura.

### Predicciones para clientes nuevos

```python
nuevos = pd.read_csv("data/telco_nuevos.csv", encoding="utf-8-sig")
X_nuevos = pd.get_dummies(nuevos, columns=categoricas_t, dtype="float32").reindex(columns=Xt.columns, fill_value=0)
m_final = red_telco()
m_final.fit(Xt_ent, yt_ent, validation_data=(Xt_val, yt_val), epochs=200, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc_pr", mode="max", patience=15, restore_best_weights=True)])
nuevos["prob_abandono"] = m_final.predict(X_nuevos, verbose=0).ravel().round(3)
nuevos["ofrecer_retencion"] = nuevos["prob_abandono"] >= 1 / 6
print(nuevos[["tenure", "Contract", "MonthlyCharges", "InternetService", "prob_abandono", "ofrecer_retencion"]]
      .sort_values("prob_abandono", ascending=False).head(8).to_string(index=False))
print(f"\nSe recomienda ofrecer retención a {nuevos['ofrecer_retencion'].sum()} de {len(nuevos)} clientes nuevos.")
```

Observa el `reindex`: los datos nuevos deben tener **exactamente** las mismas columnas *one-hot*, en el mismo orden, que el entrenamiento. Es justo el tipo de detalle que el preprocesamiento dentro del modelo (sección 8.2) evita.

## Resumen

* Clasificación binaria: **1 neurona sigmoide** + **entropía cruzada binaria**. La red da probabilidades; el **umbral** convierte probabilidades en decisiones.
* Revisa los datos: valores faltantes **disfrazados** (colesterol = 0) pueden crear patrones espurios. Imputa con estadísticas del entrenamiento y añade indicadores.
* Métricas: matriz de confusión, precisión, sensibilidad, especificidad, F1, AUC ROC y AUC PR. Con desbalance, la exactitud engaña.
* Elige el umbral **en validación** según los costos: $t^* = c_{FP}/(c_{FP}+c_{FN})$ si las probabilidades están calibradas.
* Revisa la **calibración** con diagramas de confiabilidad.
* Desbalance: inicializa el sesgo con $\log\frac{p}{1-p}$; los **pesos por clase** desplazan las probabilidades (parecido a mover el umbral).
* En datos tabulares pequeños, compara siempre con regresión logística y bosques aleatorios.

## Ejercicios

1. Un modelo tiene sensibilidad 0.9 y especificidad 0.9 en una enfermedad con prevalencia 1 %. ¿Cuál es su precisión? Comenta.
2. Demuestra la fórmula del umbral óptimo $t^* = c_{FP}/(c_{FP}+c_{FN})$.
3. ¿Por qué la pérdida inicial de una red con sesgo 0 en la salida es $\approx\log2$?
4. ¿Qué pasaría si eligieras el umbral directamente en el conjunto de prueba?
5. Explica por qué el AUC ROC no cambia si aplicas una función creciente a todas las probabilidades.
6. **Práctica.** En el caso del corazón, deja el colesterol 0 sin tratar. ¿Mejora la exactitud de prueba? ¿Por qué eso no significa que el modelo sea mejor?
7. **Práctica.** Aplica escalado de temperatura a la red de abandono: busca en validación la $T$ que minimiza la entropía cruzada y compara los diagramas de confiabilidad.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. En 10 000 personas: 100 enfermos (90 detectados) y 9 900 sanos (990 falsos positivos). Precisión $= 90/1080\approx8.3\%$. Con prevalencias bajas, incluso modelos buenos producen muchos falsos positivos.
2. Predecir positivo cuesta en promedio $(1-p)c_{FP}$ y predecir negativo $p\,c_{FN}$; conviene positivo cuando $p\,c_{FN}>(1-p)c_{FP}$, es decir, $p>c_{FP}/(c_{FP}+c_{FN})$.
3. Con sesgo 0 y pesos pequeños, $z\approx0$ y $\hat p\approx0.5$: $-\log0.5 = \log2$.
4. El umbral quedaría ajustado a la prueba y la estimación del desempeño sería optimista.
5. El AUC solo depende del **orden** de las puntuaciones.
6. Puede mejorar en este conjunto porque el 0 delata el hospital de origen, pero el modelo aprendería un artefacto que no se generaliza.
7. Normalmente $T$ cercano a 1 para redes pequeñas; mayor que 1 si la red estaba sobreconfiada.
</details>
