# Capítulo 7. Redes para regresión y regularización

En este capítulo construimos redes para **predecir números**: el rendimiento de combustible de un auto, el gasto de un cliente. Por el camino estudiamos las herramientas para combatir el sobreajuste, el gran enemigo de las redes neuronales:

* la anatomía de una red de **regresión** y su flujo de trabajo completo con Keras;
* la API **funcional** para combinar variables numéricas y categóricas;
* la **regularización L2** (decaimiento de pesos) y L1;
* el ***dropout*** y su interpretación como ensamble;
* la **parada temprana**;
* la **incertidumbre** de las predicciones con *Monte Carlo dropout*;
* guardar, cargar y usar el modelo con datos nuevos.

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

## 7.1 Anatomía de una red de regresión

| Componente | Elección típica |
|---|---|
| Entrada | Variables numéricas **normalizadas**; categóricas en *one-hot* o *embeddings* |
| Capas ocultas | `Dense` con ReLU (u otra activación del capítulo 4) |
| Capa de salida | Una neurona **lineal** por variable a predecir (sin activación) |
| Pérdida | MSE (o MAE / Huber si hay atípicos) |
| Métricas | MAE, RMSE (en las unidades del problema) |

Dos detalles que suelen olvidarse:

* **Escala del objetivo.** Si $y$ toma valores grandes (miles de pesos), los gradientes iniciales son enormes. Ayuda estandarizar $y$ (y deshacer la transformación al predecir) o, al menos, inicializar el sesgo de salida en $\bar y$.
* **Activación de salida.** Si $y$ es siempre positivo, una salida `softplus` o una transformación logarítmica de $y$ pueden ayudar; si está acotado, una sigmoide reescalada.

## 7.2 Caso de estudio: rendimiento de combustible

El archivo `mpg.csv` contiene 393 autos de 1970–1982 con su rendimiento en millas por galón y sus características. Queremos predecir `mpg`.

```python
autos = pd.read_csv("data/mpg.csv", encoding="utf-8-sig")
print(autos.shape); print(autos.isna().sum()[autos.isna().sum() > 0])
autos.describe().round(1)
```

```python
fig, ejes = plt.subplots(1, 4, figsize=(15, 3.5), sharey=True)
for eje, col in zip(ejes, ["displacement", "horsepower", "weight", "model_year"]):
    for origen, grupo in autos.groupby("origin"):
        eje.scatter(grupo[col], grupo["mpg"], s=8, alpha=0.6, label=origen)
    eje.set_xlabel(col)
ejes[0].set_ylabel("mpg"); ejes[0].legend(); plt.tight_layout(); plt.show()
```

Las relaciones son claramente **no lineales** (curvas decrecientes con el peso, la potencia y la cilindrada) y hay una tendencia creciente con el año del modelo (las regulaciones de eficiencia de los años 70).

### Preparación

Hay 6 autos sin `horsepower`; por simplicidad los eliminamos (son el 1.5 %). Separamos prueba y validación:

```python
from sklearn.model_selection import train_test_split

autos = autos.dropna()
numericas = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
desarrollo, prueba = train_test_split(autos, test_size=0.2, random_state=42)
entrenamiento, validacion = train_test_split(desarrollo, test_size=0.2, random_state=42)

def entradas(df):
    return {"numericas": tf.constant(df[numericas].to_numpy("float32")), "origen": tf.constant(df["origin"].astype(str).tolist())[:, None]}

print(len(entrenamiento), len(validacion), len(prueba))
```

### La API funcional: entradas de distinto tipo

En lugar de preprocesar fuera de la red, construiremos un modelo que **recibe los datos crudos** (números y el texto del origen) y hace él mismo la normalización y la codificación *one-hot*. Así, el modelo guardado es autosuficiente: no hay que recordar cómo se preprocesó.

La API funcional trata cada capa como una función que se aplica a tensores, lo que permite varias entradas, varias salidas y ramas:

```python
def red_mpg(ocultas=(64, 64), dropout=0.0, l2=0.0, semilla=0):
    keras.utils.set_random_seed(semilla)
    entrada_num = keras.Input(shape=(len(numericas),), name="numericas")
    entrada_org = keras.Input(shape=(1,), dtype="string", name="origen")

    norm = keras.layers.Normalization(name="normalizacion")
    norm.adapt(entrenamiento[numericas].to_numpy("float32"))
    codifica = keras.layers.StringLookup(vocabulary=sorted(entrenamiento["origin"].unique()),
                                         output_mode="one_hot", num_oov_indices=0, name="one_hot_origen")

    x = keras.layers.Concatenate()([norm(entrada_num), codifica(entrada_org)])
    for n in ocultas:
        x = keras.layers.Dense(n, activation="relu", kernel_regularizer=keras.regularizers.l2(l2) if l2 else None)(x)
        if dropout:
            x = keras.layers.Dropout(dropout)(x)
    salida = keras.layers.Dense(1, name="mpg")(x)
    modelo = keras.Model([entrada_num, entrada_org], salida)
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return modelo

modelo = red_mpg()
modelo.summary()
```

```python
parada = keras.callbacks.EarlyStopping(monitor="val_mae", patience=40, restore_best_weights=True)
historia = modelo.fit(entradas(entrenamiento), entrenamiento["mpg"].to_numpy("float32"),
                      validation_data=(entradas(validacion), validacion["mpg"].to_numpy("float32")),
                      epochs=1000, batch_size=32, callbacks=[parada], verbose=0).history
plt.plot(historia["mae"], label="entrenamiento"); plt.plot(historia["val_mae"], label="validación")
plt.ylim(1, 6); plt.xlabel("Época"); plt.ylabel("MAE (mpg)"); plt.legend(); plt.show()
print(f"Épocas: {len(historia['loss'])}, mejor MAE de validación: {min(historia['val_mae']):.2f} mpg")
```

### Comparación con modelos clásicos

Una red solo vale la pena si mejora a alternativas más simples. Comparamos en la **prueba** con una regresión lineal y un bosque aleatorio (mismas variables):

```python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def matriz(df):
    return pd.get_dummies(df[numericas + ["origin"]], columns=["origin"], dtype=float).to_numpy()

y_des, y_pru = desarrollo["mpg"].to_numpy(), prueba["mpg"].to_numpy()
comparacion = {
    "Media (línea base)": np.abs(y_pru - y_des.mean()).mean(),
    "Regresión lineal": np.abs(LinearRegression().fit(matriz(desarrollo), y_des).predict(matriz(prueba)) - y_pru).mean(),
    "Bosque aleatorio": np.abs(RandomForestRegressor(500, random_state=0).fit(matriz(desarrollo), y_des).predict(matriz(prueba)) - y_pru).mean(),
    "Red neuronal (64, 64)": modelo.evaluate(entradas(prueba), y_pru.astype("float32"), verbose=0)[1],
}
print(pd.Series(comparacion, name="MAE de prueba (mpg)").round(2))
```

En este problema no lineal la red supera claramente a la regresión lineal y compite con el bosque aleatorio. En datos tabulares pequeños, los ensambles de árboles son rivales muy duros; las redes brillan sobre todo con datos **no estructurados** (imágenes, texto, audio) y con muchos datos.

## 7.3 Regularización

**Regularizar** es restringir la capacidad efectiva del modelo para que no memorice el ruido. Las tres técnicas más usadas en redes densas son L2, *dropout* y parada temprana. Las estudiaremos con los clientes del antro, donde en el capítulo 1 vimos que una red sin regularizar se sobreajustaba y perdía contra la regresión lineal.

```python
clientes = pd.read_csv("data/clientes.csv")
Xc = clientes.drop(columns="gasto_total").to_numpy("float32")
yc = clientes["gasto_total"].to_numpy("float32")
Xc_des, Xc_pru, yc_des, yc_pru = train_test_split(Xc, yc, test_size=0.2, random_state=0)
Xc_ent, Xc_val, yc_ent, yc_val = train_test_split(Xc_des, yc_des, test_size=0.25, random_state=0)
print(f"Entrenamiento {len(Xc_ent)}, validación {len(Xc_val)}, prueba {len(Xc_pru)}; gasto medio ${yc.mean():.0f}")
```

### Regularización L2 (decaimiento de pesos)

Añadimos a la función de costo una penalización por el tamaño de los pesos (no de los sesgos):

$$J_{L2}(\boldsymbol\theta) = J(\boldsymbol\theta) + \lambda\sum_{r}\|W_r\|_F^2.$$

Su gradiente añade $2\lambda W$, así que la actualización queda

$$W\leftarrow W - \eta(\nabla_WJ + 2\lambda W) = (1-2\eta\lambda)\,W - \eta\nabla_WJ:$$

en cada paso, los pesos se **encogen** un factor constante antes de moverse según el gradiente (de ahí el nombre *weight decay*). Pesos pequeños implican funciones más suaves: un cambio pequeño en la entrada produce un cambio pequeño en la salida. Desde el punto de vista bayesiano, L2 equivale a una **distribución a priori gaussiana** sobre los pesos.

La **L1**, $\lambda\sum|w|$, empuja muchos pesos a exactamente cero (pesos dispersos); en redes se usa menos.

### *Dropout*

En cada paso de entrenamiento, cada neurona de una capa se **apaga** (su salida se pone a cero) con probabilidad $p$, de forma independiente. Para que la escala de las activaciones no cambie, las que sobreviven se multiplican por $\frac{1}{1-p}$ (*inverted dropout*):

$$\tilde a_j = \frac{m_j}{1-p}\,a_j,\qquad m_j\sim\text{Bernoulli}(1-p),\qquad\mathbb{E}[\tilde a_j] = a_j.$$

Al predecir, el *dropout* se desactiva. En el antro: cada noche, algunos porteros faltan al azar, así que nadie puede depender de un compañero concreto; cada portero aprende criterios **útiles por sí mismos** y redundantes. Dos interpretaciones:

* evita las **coadaptaciones** frágiles entre neuronas;
* entrena un **ensamble** de $2^n$ subredes que comparten pesos; al predecir sin *dropout* se aproxima su promedio.

Valores típicos: $p = 0.1$–$0.5$ en capas densas.

```python
x = np.ones((1, 10), dtype="float32")
capa = keras.layers.Dropout(0.4, seed=1)
print("Entrenamiento:", capa(x, training=True).numpy().round(3))
print("Predicción:   ", capa(x, training=False).numpy())
```

### Parada temprana

Ya la vimos en el capítulo 6: detener el entrenamiento cuando la validación deja de mejorar. Se puede demostrar que, para modelos lineales con pérdida cuadrática, la parada temprana tras $t$ pasos con tasa $\eta$ equivale aproximadamente a una regularización L2 con $\lambda\approx\frac{1}{2\eta t}$: entrenar menos es regularizar más.

### El experimento

Comparamos la misma red (3 capas de 128) con distintas regularizaciones. Para que la comparación sea justa, todas usan el mismo normalizador, el mismo optimizador y 200 épocas; reportamos la pérdida de validación al final:

```python
norm_c = keras.layers.Normalization(); norm_c.adapt(Xc_ent)
media_y, desv_y = yc_ent.mean(), yc_ent.std()

def red_clientes(l2=0.0, dropout=0.0, semilla=0):
    keras.utils.set_random_seed(semilla)
    capas = [keras.layers.Input(shape=(13,)), norm_c]
    for _ in range(3):
        capas.append(keras.layers.Dense(128, activation="relu",
                                        kernel_regularizer=keras.regularizers.l2(l2) if l2 else None))
        if dropout: capas.append(keras.layers.Dropout(dropout))
    capas.append(keras.layers.Dense(1))
    red = keras.Sequential(capas)
    red.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return red

# Estandarizamos el objetivo para que λ tenga una escala razonable
yz_ent, yz_val = (yc_ent - media_y) / desv_y, (yc_val - media_y) / desv_y
configuraciones = {"sin regularizar": {}, "L2 (λ=0.01)": {"l2": 0.01}, "dropout 0.3": {"dropout": 0.3},
                   "L2 + dropout": {"l2": 0.005, "dropout": 0.3}}
historias = {}
for nombre, cfg in configuraciones.items():
    red = red_clientes(**cfg)
    historias[nombre] = red.fit(Xc_ent, yz_ent, validation_data=(Xc_val, yz_val), epochs=200, batch_size=32, verbose=0).history

fig, ejes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for nombre, h in historias.items():
    ejes[0].plot(np.array(h["mae"]) * desv_y, label=nombre)
    ejes[1].plot(np.array(h["val_mae"]) * desv_y, label=nombre)
ejes[0].set_title("MAE de entrenamiento ($)"); ejes[1].set_title("MAE de validación ($)")
ejes[0].set_ylim(0, 80); ejes[0].legend()
for e in ejes: e.set_xlabel("Época")
plt.tight_layout(); plt.show()

lineal = LinearRegression().fit(Xc_ent, yc_ent)
tabla = pd.DataFrame({nombre: {"MAE entrenamiento": h["mae"][-1] * desv_y, "MAE validación (final)": h["val_mae"][-1] * desv_y,
                               "MAE validación (mejor)": min(h["val_mae"]) * desv_y} for nombre, h in historias.items()}).T
tabla.loc["regresión lineal"] = [np.abs(lineal.predict(Xc_ent) - yc_ent).mean(), np.abs(lineal.predict(Xc_val) - yc_val).mean(), np.nan]
print(tabla.round(1))
```

Lo que muestran las curvas y la tabla:

* **Sin regularizar**, la red memoriza: su error de entrenamiento cae a unos pocos pesos, mientras que el de validación es siete veces mayor y empeora con las épocas.
* **L2** y ***dropout*** cumplen su papel de **cerrar la brecha**: el error de entrenamiento sube (la red ya no puede memorizar) y la curva de validación se vuelve más estable. Pero, con estas intensidades moderadas, el error de validación apenas mejora (de ≈37 a ≈35 pesos).
* La **regresión lineal** sigue ganando (≈31 pesos). El gasto depende casi linealmente de las variables (consumo de bebidas, comida, tamaño del grupo…), y una red de 35 000 parámetros con 342 ejemplos tiene demasiada libertad para encontrar esa estructura simple.

La lección es importante: la regularización no hace milagros si el problema no tiene la estructura no lineal que las redes saben explotar. Veamos qué pasa si subimos mucho la intensidad.

### Efecto de la intensidad de L2

```python
filas = []
for lam in [0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
    red = red_clientes(l2=lam)
    h = red.fit(Xc_ent, yz_ent, validation_data=(Xc_val, yz_val), epochs=150, batch_size=32, verbose=0).history
    pesos = np.concatenate([c.kernel.numpy().ravel() for c in red.layers if isinstance(c, keras.layers.Dense)])
    filas.append({"λ": lam, "MAE entrenamiento": h["mae"][-1] * desv_y, "MAE validación": h["val_mae"][-1] * desv_y,
                  "‖W‖ (norma de los pesos)": np.linalg.norm(pesos)})
curva = pd.DataFrame(filas).set_index("λ")
print(curva.round(2))
ax = curva[["MAE entrenamiento", "MAE validación"]].plot(marker="o", logx=True)
ax.set_xscale("symlog", linthresh=1e-4); ax.set_ylabel("MAE ($)"); ax.set_title("Curva de validación para λ"); plt.show()
```

Es la curva sesgo-varianza en acción. Con $\lambda$ pequeño, el error de entrenamiento es bajo y el de validación alto (varianza); la curva es ruidosa en esa zona, porque cada entrenamiento sobreajusta a su manera. Al aumentar $\lambda$, los pesos se encogen, el error de entrenamiento sube y el de validación **baja**: con $\lambda = 0.1$–$0.3$ la red llega a ≈31–32 pesos, prácticamente lo mismo que la regresión lineal. No es casualidad: una penalización fuerte obliga a la red a usar pesos pequeños, y una red ReLU con pesos pequeños y entradas normalizadas se comporta de forma casi lineal. La regularización ha llevado a la red **hacia el modelo simple que los datos piden**. Con $\lambda$ aún mayor, aparecería el subajuste (sesgo): ni el entrenamiento podría ajustarse.

## 7.4 Incertidumbre con *Monte Carlo dropout*

Una predicción puntual ("este auto rinde 28.3 mpg") no dice cuánto debemos confiar en ella. Un truco elegante (Gal y Ghahramani, 2016): dejar el *dropout* **activo al predecir** y repetir la predicción muchas veces. Cada repetición usa una subred distinta; la dispersión de las predicciones es una estimación de la **incertidumbre del modelo**.

```python
modelo_dropout = red_mpg(ocultas=(128, 128), dropout=0.2)
modelo_dropout.fit(entradas(entrenamiento), entrenamiento["mpg"].to_numpy("float32"),
                   validation_data=(entradas(validacion), validacion["mpg"].to_numpy("float32")),
                   epochs=1000, batch_size=32, verbose=0,
                   callbacks=[keras.callbacks.EarlyStopping(monitor="val_mae", patience=40, restore_best_weights=True)])

muestras = np.stack([modelo_dropout(entradas(prueba), training=True).numpy().ravel() for _ in range(200)])
media_mc, desv_mc = muestras.mean(axis=0), muestras.std(axis=0)
print(f"MAE de prueba con la media MC: {np.abs(media_mc - y_pru).mean():.2f} mpg")

orden = np.argsort(media_mc)
plt.errorbar(np.arange(len(orden)), media_mc[orden], yerr=2 * desv_mc[orden], fmt="o", ms=3, alpha=0.5, label="media ± 2 desv. (MC dropout)")
plt.scatter(np.arange(len(orden)), y_pru[orden], s=10, color="k", zorder=3, label="valor real")
plt.xlabel("Autos de prueba (ordenados por predicción)"); plt.ylabel("mpg"); plt.legend(); plt.show()

errores = np.abs(media_mc - y_pru)
print("Correlación entre la incertidumbre estimada y el error real:", round(np.corrcoef(desv_mc, errores)[0, 1], 2))
```

El promedio de las 200 pasadas predice tan bien como la red normal (≈2 mpg de error), y la correlación entre la desviación estimada y el error real es positiva y moderada (≈0.5): los autos sobre los que la red "duda" más son, en promedio, aquellos en los que más se equivoca. No es un indicador perfecto, pero sí útil para señalar predicciones que conviene revisar.

Esta incertidumbre refleja sobre todo lo que el modelo **no sabe** (incertidumbre *epistémica*: zonas con pocos datos), no el ruido inherente de los datos. Para capturar este último se puede entrenar la red para predecir también una varianza, o usar pérdidas cuantílicas (capítulo 5).

## 7.5 Guardar el modelo y predecir datos nuevos

Como el modelo de `mpg` incluye su propio preprocesamiento, guardarlo y usarlo es trivial:

```python
modelo.save("modelo_mpg.keras")
cargado = keras.models.load_model("modelo_mpg.keras")

nuevos = pd.read_csv("data/mpg_nuevos.csv", encoding="utf-8-sig").dropna()
nuevos["mpg predicho"] = cargado.predict(entradas(nuevos), verbose=0).ravel().round(1)
print(nuevos[["cylinders", "horsepower", "weight", "model_year", "origin", "mpg", "mpg predicho"]].head(10).to_string(index=False))
print(f"\nMAE en {len(nuevos)} autos nuevos: {np.abs(nuevos['mpg'] - nuevos['mpg predicho']).mean():.2f} mpg")
```

El formato `.keras` guarda la arquitectura, los pesos, el estado del optimizador y las capas de preprocesamiento (incluidas las medias del normalizador y el vocabulario del origen).

## Resumen

* Una red de regresión termina en una neurona **lineal** y se entrena con MSE/MAE; normalizar entradas (y a veces el objetivo) es esencial.
* La **API funcional** permite entradas de distinto tipo y meter el preprocesamiento dentro del modelo (`Normalization`, `StringLookup`), lo que hace al modelo autosuficiente.
* Compara siempre con líneas base: media, regresión lineal, bosques aleatorios.
* **L2** encoge los pesos en cada paso; ***dropout*** apaga neuronas al azar y entrena un ensamble implícito; la **parada temprana** limita el número de pasos. Las tres reducen la brecha entre entrenamiento y validación.
* La intensidad de la regularización se elige con una **curva de validación**.
* ***MC dropout*** da una medida de la incertidumbre del modelo.

## Ejercicios

1. Demuestra que la actualización con L2 es $W\leftarrow(1-2\eta\lambda)W-\eta\nabla J$. ¿Qué pasa si $2\eta\lambda>1$?
2. Con *dropout* $p = 0.5$ en una capa de 4 neuronas, ¿cuántas subredes distintas hay? ¿Por qué se multiplican las salidas por 2 durante el entrenamiento?
3. ¿Por qué las curvas de entrenamiento con *dropout* suelen quedar **por encima** de las de validación al principio?
4. ¿Por qué el normalizador debe ajustarse solo con el entrenamiento?
5. **Práctica.** Añade a `red_mpg` una regularización L2 y busca el mejor $\lambda$ con una curva de validación.
6. **Práctica.** En los clientes del antro, entrena la red para predecir $\log(\text{gasto})$ en lugar del gasto. ¿Mejora el MAE (en pesos)?
7. **Práctica.** Calcula el porcentaje de autos de prueba cuyo valor real cae dentro de media ± 2 desviaciones del MC dropout. ¿Se acerca al 95 %? ¿Qué conclusión sacas?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\nabla(J+\lambda\|W\|^2) = \nabla J+2\lambda W$. Si $2\eta\lambda>1$, el factor es negativo: los pesos cambian de signo en cada paso (inestable).
2. $2^4 = 16$. Porque, en promedio, solo sobrevive la mitad: multiplicar por $1/(1-p) = 2$ mantiene el valor esperado.
3. Porque la métrica de entrenamiento se calcula **con** *dropout* (una red "debilitada"), y la de validación sin él.
4. Para no filtrar información de validación o prueba al modelo.
5. Depende del conjunto; usa la misma técnica de la sección 7.3.
6. Si el gasto es aproximadamente aditivo, el logaritmo puede empeorar; compruébalo.
7. Normalmente es menor que el 95 %: MC dropout captura solo la incertidumbre del modelo, no el ruido de los datos, así que sus intervalos son demasiado estrechos.
</details>
