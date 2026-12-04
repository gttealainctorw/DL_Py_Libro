# Capítulo 12. Redes neuronales recurrentes

Hasta ahora, cada cliente llegaba al antro **solo**, sin historia: la decisión dependía únicamente de lo que traía en ese momento. Pero muchos datos son **secuencias**: las ventas mes a mes, las palabras de una frase, los latidos de un electrocardiograma. En una secuencia, el **orden importa** y lo que ocurrió antes condiciona lo que viene. Las **redes recurrentes** (RNN) son antros con porteros que **tienen memoria**: recuerdan lo que vieron de los clientes anteriores de la fila.

En este capítulo:

* la RNN simple: ecuaciones, implementación a mano y conteo de parámetros;
* la **retropropagación a través del tiempo** y el problema de la **memoria corta**;
* las celdas **LSTM** y **GRU** y sus compuertas;
* un experimento de memoria, el **problema de la suma**: ¿quién recuerda mejor?;
* **pronóstico de series de tiempo**: pasajeros de avión;
* **clasificación de texto**: noticias, con vectorización, *embeddings* y RNN bidireccionales;
* redes profundas, bidireccionales, *seq2seq* y el camino hacia la atención y los Transformers.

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

## 12.1 Secuencias y memoria

Una secuencia es $\mathbf{x}_1,\mathbf{x}_2,\dots,\mathbf{x}_T$, donde cada $\mathbf{x}_t$ es un vector (el número de pasajeros de un mes, la representación de una palabra…). Podríamos aplanar la secuencia y dársela a una red densa, pero:

* las secuencias tienen **longitud variable** (frases cortas y largas);
* la red densa no compartiría lo aprendido entre posiciones: "no" significa lo mismo en la palabra 3 que en la 30;
* el número de parámetros crecería con la longitud.

La solución recurrente: procesar la secuencia **paso a paso** con la **misma** red, que mantiene un **estado oculto** $\mathbf{h}_t$ (su memoria) y lo actualiza con cada nuevo elemento:

$$\boxed{\mathbf{h}_t = \tanh\big(W_x\mathbf{x}_t + W_h\mathbf{h}_{t-1} + \mathbf{b}\big)},\qquad\mathbf{h}_0 = \mathbf{0}.$$

En el antro: el portero recibe al cliente $t$ ($\mathbf{x}_t$) **y** su propia nota mental de lo visto hasta ahora ($\mathbf{h}_{t-1}$), y escribe una nota nueva ($\mathbf{h}_t$). Los pesos $W_x$, $W_h$, $\mathbf{b}$ son los mismos en todos los pasos (**pesos compartidos en el tiempo**, igual que la CNN comparte pesos en el espacio).

Según lo que queramos predecir:

| Tipo | Entrada → salida | Ejemplo |
|---|---|---|
| **Muchos a uno** | secuencia → un valor (usamos $\mathbf{h}_T$) | Clasificar una reseña; predecir el próximo mes |
| **Muchos a muchos** (sincronizado) | secuencia → una salida por paso | Etiquetar cada palabra (verbo, sustantivo…) |
| **Uno a muchos** | un vector → secuencia | Describir una imagen con una frase |
| **Secuencia a secuencia** (*seq2seq*) | secuencia → otra secuencia de distinta longitud | Traducción automática |

### Una RNN a mano

```python
def rnn_adelante(X, Wx, Wh, b):
    """X: (T, d) una secuencia. Devuelve todos los estados ocultos (T, n)."""
    h = np.zeros(Wh.shape[0]); estados = []
    for x_t in X:
        h = np.tanh(Wx @ x_t + Wh @ h + b)
        estados.append(h)
    return np.array(estados)

rng = np.random.default_rng(0)
d, n, T = 3, 4, 5
Wx, Wh, b = rng.normal(0, 0.5, (n, d)), rng.normal(0, 0.5, (n, n)), np.zeros(n)
X = rng.normal(size=(T, d)).astype("float32")
estados = rnn_adelante(X, Wx, Wh, b)

capa = keras.layers.SimpleRNN(n, return_sequences=True)
capa.build((None, T, d))
capa.set_weights([Wx.T, Wh.T, b])                    # Keras guarda las matrices transpuestas
print("¿Coincide con Keras?", np.allclose(capa(X[None]).numpy()[0], estados, atol=1e-5))
print("Parámetros: n·d + n·n + n =", n * d + n * n + n, "| Keras:", capa.count_params())
```

## 12.2 Retropropagación a través del tiempo

Para entrenar, se **desenrolla** la red en el tiempo: una RNN que procesa $T$ pasos es una red profunda de $T$ capas que comparten pesos. La retropropagación sobre esa red desenrollada se llama **BPTT** (*backpropagation through time*). El gradiente de la pérdida respecto a un estado lejano en el pasado involucra un **producto** de jacobianos:

$$\frac{\partial\mathbf{h}_T}{\partial\mathbf{h}_t} = \prod_{s=t+1}^{T}\frac{\partial\mathbf{h}_s}{\partial\mathbf{h}_{s-1}} = \prod_{s=t+1}^{T}\text{diag}\big(1-\mathbf{h}_s^2\big)\,W_h.$$

Es el mismo problema del capítulo 4, ahora a lo largo del tiempo: si las normas de esos factores son menores que 1, el producto **se desvanece** exponencialmente con la distancia $T-t$ y la red no puede aprender dependencias de largo plazo (olvida). Si son mayores que 1, **explota** (la solución práctica para esto es el **recorte del gradiente**, `clipnorm` en los optimizadores de Keras).

Medimos cuánto "llega" del gradiente a cada paso de una secuencia de 50 pasos:

```python
X_largo = tf.constant(rng.normal(size=(1, 50, 3)).astype("float32"))
fig, eje = plt.subplots()
for nombre, capa in [("SimpleRNN", keras.layers.SimpleRNN(32)), ("LSTM", keras.layers.LSTM(32)), ("GRU", keras.layers.GRU(32))]:
    keras.utils.set_random_seed(0)
    with tf.GradientTape() as cinta:
        cinta.watch(X_largo)
        salida = tf.reduce_sum(capa(X_largo))
    g = cinta.gradient(salida, X_largo)[0]
    eje.semilogy(range(1, 51), tf.norm(g, axis=1).numpy(), label=nombre)
eje.set_xlabel("Paso t de la secuencia (50 = el más reciente)"); eje.set_ylabel("‖∂salida/∂x_t‖ (escala log)")
eje.set_title("¿Cuánto influye cada paso en la salida final?"); eje.legend(); plt.show()
```

Con pesos aleatorios, en las **tres** celdas la influencia de los primeros pasos sobre la salida es varios órdenes de magnitud menor que la de los últimos: recién inicializadas, todas tienen **memoria corta**. La diferencia está en lo que pueden **aprender**. En la RNN simple, la única forma de conservar la señal es que el producto de jacobianos tenga norma cercana a 1 en todos los pasos, un equilibrio frágil entre desvanecerse y explotar. Las LSTM y GRU, en cambio, tienen un camino **aditivo** controlado por compuertas (sección siguiente): si aprenden a dejar la compuerta "abierta", la información y el gradiente fluyen casi intactos durante muchos pasos. El experimento de la sección 12.4 lo muestra en acción.

## 12.3 LSTM y GRU: porteros con libreta

### LSTM

La **LSTM** (*Long Short-Term Memory*, Hochreiter y Schmidhuber, 1997) añade una **celda de memoria** $\mathbf{c}_t$ —una libreta— separada del estado $\mathbf{h}_t$, y tres **compuertas** que deciden qué borrar, qué escribir y qué mostrar. Cada compuerta es una capa sigmoide (valores entre 0 y 1) que actúa como un "grifo":

$$\begin{aligned}
\mathbf{f}_t &= \sigma(W_f[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_f) &&\text{compuerta de olvido: ¿qué borro de la libreta?}\\
\mathbf{i}_t &= \sigma(W_i[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_i) &&\text{compuerta de entrada: ¿qué escribo?}\\
\tilde{\mathbf{c}}_t &= \tanh(W_c[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_c) &&\text{contenido candidato}\\
\mathbf{c}_t &= \mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t &&\text{nueva libreta}\\
\mathbf{o}_t &= \sigma(W_o[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_o) &&\text{compuerta de salida: ¿qué muestro?}\\
\mathbf{h}_t &= \mathbf{o}_t\odot\tanh(\mathbf{c}_t)
\end{aligned}$$

La clave es la actualización **aditiva** de la celda: $\mathbf{c}_t = \mathbf{f}_t\odot\mathbf{c}_{t-1}+\dots$ Si la compuerta de olvido vale $\approx1$, la información (y el gradiente: $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1} = \text{diag}(\mathbf{f}_t)$) fluye intacta durante muchos pasos: es la misma idea que las conexiones residuales de las ResNet. Por eso Keras inicializa el sesgo de olvido en 1 (`unit_forget_bias=True`).

Con 4 bloques (3 compuertas + candidato), una LSTM de $n$ unidades sobre entradas de dimensión $d$ tiene $4\,(n\,d+n^2+n)$ parámetros.

### GRU

La **GRU** (*Gated Recurrent Unit*, Cho et al., 2014) simplifica la LSTM: fusiona celda y estado, y usa dos compuertas:

$$\begin{aligned}
\mathbf{z}_t &= \sigma(W_z[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_z) &&\text{actualización: ¿cuánto renuevo la memoria?}\\
\mathbf{r}_t &= \sigma(W_r[\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_r) &&\text{reinicio: ¿cuánto pasado uso para el candidato?}\\
\tilde{\mathbf{h}}_t &= \tanh(W_h[\mathbf{r}_t\odot\mathbf{h}_{t-1},\mathbf{x}_t]+\mathbf{b}_h)\\
\mathbf{h}_t &= (1-\mathbf{z}_t)\odot\mathbf{h}_{t-1}+\mathbf{z}_t\odot\tilde{\mathbf{h}}_t
\end{aligned}$$

Tiene unos $3\,(n\,d+n^2+n)$ parámetros (Keras añade un segundo sesgo por bloque, `reset_after=True`, de ahí la pequeña diferencia). Suele rendir parecido a la LSTM, con menos cómputo.

```python
d, n = 10, 32
for capa in [keras.layers.SimpleRNN(n), keras.layers.LSTM(n), keras.layers.GRU(n)]:
    capa.build((None, None, d))
    print(f"{capa.__class__.__name__:<10} parámetros: {capa.count_params():>6,}")
print("Fórmulas: simple", n * d + n * n + n, "| LSTM", 4 * (n * d + n * n + n), "| GRU", 3 * (n * d + n * n + 2 * n))
```

## 12.4 Un experimento de memoria: el problema de la suma

Para comparar la memoria de las tres celdas usamos un clásico de la literatura de LSTM, el **problema de la suma** (*adding problem*). Cada secuencia tiene $T$ pasos y dos canales:

* canal 1: números aleatorios entre 0 y 1;
* canal 2: un **marcador** que vale 1 en exactamente dos posiciones (una en la primera mitad y otra en la segunda) y 0 en las demás.

La respuesta es la **suma de los dos números marcados**. Para resolverlo, la red tiene que notar el primer marcador, **guardar** ese número en su memoria, ignorar decenas de distractores y sumarlo al segundo. Un modelo que no recuerda nada solo puede predecir el promedio (≈1), con un error cuadrático igual a la varianza de la respuesta (≈0.17). Medimos el $R^2 = 1-\text{MSE}/\text{Var}(y)$: 1 es perfecto y 0 equivale a no haber aprendido nada.

```python
def problema_suma(n, T, semilla):
    r = np.random.default_rng(semilla)
    valores = r.uniform(0, 1, (n, T))
    marcas = np.zeros((n, T))
    i, j = r.integers(0, T // 2, n), r.integers(T // 2, T, n)
    marcas[np.arange(n), i] = 1; marcas[np.arange(n), j] = 1
    X = np.stack([valores, marcas], axis=-1).astype("float32")
    y = (valores[np.arange(n), i] + valores[np.arange(n), j]).astype("float32")
    return X, y

X_s, y_s = problema_suma(3, 8, 0)
print("Una secuencia de ejemplo (T = 8):\n", X_s[0].T.round(2), "\nRespuesta:", y_s[0].round(2))

filas = []
for T in [10, 50, 100]:
    X_m, y_m = problema_suma(3000, T, 0); X_mv, y_mv = problema_suma(500, T, 1)
    fila = {"T (longitud)": T}
    for tipo in [keras.layers.SimpleRNN, keras.layers.LSTM, keras.layers.GRU]:
        keras.utils.set_random_seed(0)
        m = keras.Sequential([keras.layers.Input(shape=(T, 2)), tipo(16), keras.layers.Dense(1)])
        m.compile(optimizer=keras.optimizers.Adam(5e-3), loss="mse")
        m.fit(X_m, y_m, epochs=20, batch_size=64, verbose=0)
        fila[tipo.__name__] = 1 - m.evaluate(X_mv, y_mv, verbose=0) / y_mv.var()
    filas.append(fila)
print("\nR² de validación (1 = perfecto, 0 = no recuerda nada):")
print(pd.DataFrame(filas).set_index("T (longitud)").round(3))
```

Con secuencias cortas ($T = 10$), las tres celdas resuelven el problema. Con $T = 50$, la RNN simple ya no logra conectar el primer marcador con la respuesta ($R^2$ cercano a 0), mientras que la LSTM y la GRU lo resuelven casi a la perfección. Con $T = 100$, en solo 20 épocas, también la LSTM se atasca y solo la GRU lo consigue. (Con más épocas, o con más unidades, la LSTM suele lograrlo también: aprender dependencias tan largas es difícil incluso para las celdas con compuertas, y los resultados dependen de la semilla y del entrenamiento).

## 12.5 Pronóstico de series de tiempo: pasajeros de avión

El archivo `passengers.csv` (dentro de `passengers.zip`) contiene el número mensual de pasajeros de una aerolínea internacional, en miles, de 1949 a 1959: una serie clásica con **tendencia** creciente y **estacionalidad** anual (picos en verano) cuya amplitud crece con el nivel.

```python
pasajeros = pd.read_csv("data/series/passengers.zip", encoding="utf-8-sig", parse_dates=["Month"], index_col="Month")["passengers"]
print(len(pasajeros), "meses, de", pasajeros.index[0].strftime("%Y-%m"), "a", pasajeros.index[-1].strftime("%Y-%m"))
pasajeros.plot(title="Pasajeros mensuales (miles)"); plt.show()
```

### Preparación: transformar, ventanas y una partición temporal

1. **Logaritmo**: como la amplitud estacional crece con el nivel, $\log y$ la vuelve aproximadamente constante (multiplicativa → aditiva).
2. **Partición temporal**: con series de tiempo **nunca** se baraja: entrenamos con el pasado y evaluamos con el futuro. Reservamos los últimos 24 meses para prueba.
3. **Escalado** con estadísticas del entrenamiento.
4. **Ventanas**: cada ejemplo es una ventana de los últimos $w = 12$ meses (entrada, forma $12\times1$) y el mes siguiente (objetivo). Esto convierte la serie en un problema supervisado "muchos a uno".

```python
serie = np.log(pasajeros.to_numpy("float32"))
n_prueba, w = 24, 12
media, desv = serie[:-n_prueba].mean(), serie[:-n_prueba].std()
z = (serie - media) / desv

def ventanas(z, w):
    X = np.stack([z[i:i + w] for i in range(len(z) - w)])[..., None]
    return X, z[w:]

X_todo, y_todo = ventanas(z, w)
corte = len(z) - n_prueba - w                          # los objetivos de prueba son los últimos 24 meses
X_ent, y_ent, X_pru, y_pru = X_todo[:corte], y_todo[:corte], X_todo[corte:], y_todo[corte:]
print("Ventanas de entrenamiento:", X_ent.shape, " de prueba:", X_pru.shape)

def a_pasajeros(z_pred):
    return np.exp(z_pred * desv + media)
reales = pasajeros.to_numpy()[-n_prueba:]
```

### Líneas base

Antes de cualquier red, dos pronósticos ingenuos:

* **Ingenuo**: el mes siguiente será igual al último observado.
* **Ingenuo estacional**: será igual al mismo mes del año anterior, multiplicado por el crecimiento anual reciente.

```python
def mape(pred):
    return 100 * np.mean(np.abs(pred - reales) / reales)

completo = pasajeros.to_numpy()
ingenuo = completo[-n_prueba - 1:-1]
crecimiento = completo[-n_prueba - 12:-12] / completo[-n_prueba - 24:-24]
estacional = completo[-n_prueba - 12:-12] * crecimiento
resultados = {"ingenuo (mes anterior)": mape(ingenuo), "ingenuo estacional × crecimiento": mape(estacional)}
print({k: f"{v:.2f} %" for k, v in resultados.items()})
```

Ojo: estos pronósticos son **a un paso** (para cada mes usan los datos reales hasta el mes anterior), igual que los de las redes que siguen.

### Redes recurrentes y convolucionales 1D

Comparamos una LSTM, una GRU y una **convolución 1D** (una CNN que desliza filtros a lo largo del tiempo en lugar del espacio; es rápida y a menudo muy competitiva en series):

```python
def entrena_serie(construye, semilla=0):
    keras.utils.set_random_seed(semilla)
    m = keras.Sequential([keras.layers.Input(shape=(w, 1))] + construye() + [keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(3e-3), loss="mse")
    m.fit(X_ent, y_ent, epochs=300, batch_size=16, verbose=0, validation_split=0.15, shuffle=True,
          callbacks=[keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])
    return m

arquitecturas = {
    "LSTM(32)": lambda: [keras.layers.LSTM(32)],
    "GRU(32)": lambda: [keras.layers.GRU(32)],
    "Conv1D + densa": lambda: [keras.layers.Conv1D(32, 3, activation="relu"), keras.layers.Flatten(), keras.layers.Dense(16, activation="relu")],
    "densa (ventana aplanada)": lambda: [keras.layers.Flatten(), keras.layers.Dense(32, activation="relu")],
}
predicciones = {}
for nombre, construye in arquitecturas.items():
    m = entrena_serie(construye)
    predicciones[nombre] = a_pasajeros(m.predict(X_pru, verbose=0).ravel())
    resultados[nombre] = mape(predicciones[nombre])
print(pd.Series(resultados, name="MAPE en los 24 meses de prueba (%)").round(2).sort_values())
```

(La `validation_split` toma el **último** 15 % de las ventanas de entrenamiento, así que también respeta el orden temporal; el barajado solo afecta al orden de los lotes **dentro** del entrenamiento, lo cual es correcto porque cada ventana es un ejemplo independiente).

```python
fechas = pasajeros.index[-n_prueba:]
plt.plot(pasajeros.index[-60:], pasajeros.to_numpy()[-60:], "k", lw=2, label="real")
for nombre in ["LSTM(32)", "Conv1D + densa"]:
    plt.plot(fechas, predicciones[nombre], "--", label=nombre)
plt.plot(fechas, estacional, ":", label="ingenuo estacional")
plt.axvline(fechas[0], color="gray", lw=1); plt.legend(); plt.title("Pronóstico a un paso en el periodo de prueba"); plt.show()
```

Las redes aprenden la estacionalidad y la tendencia a partir de las ventanas. Fíjate en lo exigente de la línea base estacional: en una serie tan regular, un método ingenuo bien pensado es difícil de superar. Aquí, las redes **más simples** (la convolucional y la densa sobre la ventana aplanada) la superan con claridad; la GRU apenas la mejora y la LSTM ni siquiera la iguala. Con solo 96 ventanas de entrenamiento, las celdas recurrentes, con más parámetros y un entrenamiento más delicado, no tienen ventaja: la memoria larga no hace falta cuando toda la información relevante cabe en una ventana de 12 meses. Además, con tan pocos datos estos números cambian bastante de una semilla a otra. En series reales conviene comparar siempre con líneas base y con métodos estadísticos clásicos (ARIMA, suavizamiento exponencial).

### Pronóstico a varios pasos

Para pronosticar **varios meses hacia adelante** sin conocer los valores intermedios, hay dos estrategias:

* **Recursiva**: predecir el mes siguiente, añadirlo a la ventana como si fuera real y repetir. Los errores se acumulan.
* **Directa (muchos a muchos)**: entrenar la red para producir los $H$ meses siguientes de una vez (capa de salida con $H$ neuronas).

```python
m_lstm = entrena_serie(arquitecturas["LSTM(32)"])
ventana = list(z[-n_prueba - w:-n_prueba])
recursivo = []
for _ in range(n_prueba):
    siguiente = float(m_lstm.predict(np.array(ventana[-w:])[None, :, None], verbose=0)[0, 0])
    recursivo.append(siguiente); ventana.append(siguiente)
recursivo = a_pasajeros(np.array(recursivo))
print(f"MAPE recursivo a 24 meses (sin ver ningún dato real del periodo de prueba): {mape(recursivo):.2f} %")
plt.plot(pasajeros.index[-60:], pasajeros.to_numpy()[-60:], "k", lw=2, label="real")
plt.plot(fechas, recursivo, "--", label="LSTM recursiva (24 meses)"); plt.legend(); plt.show()
```

## 12.6 Clasificación de texto: noticias

El archivo `ag_news.zip` contiene 127 600 titulares y resúmenes de noticias en inglés de cuatro categorías: 1 = mundo, 2 = deportes, 3 = negocios, 4 = ciencia y tecnología. Para que el ejemplo corra rápido en una CPU usaremos una muestra de 20 000 noticias para entrenar y 4 000 para prueba.

```python
noticias = pd.read_csv("data/textos/ag_news.zip", encoding="utf-8-sig")
noticias["texto"] = (noticias["Title"] + ". " + noticias["Description"]).str.replace("\\", " ", regex=False)
noticias["clase"] = noticias["Class Index"] - 1
categorias = ["mundo", "deportes", "negocios", "ciencia/tecnología"]
muestra = noticias.sample(24000, random_state=0)
txt_ent, y_txt_ent = muestra["texto"].to_numpy()[:20000], muestra["clase"].to_numpy()[:20000]
txt_pru, y_txt_pru = muestra["texto"].to_numpy()[20000:], muestra["clase"].to_numpy()[20000:]
for c in range(4):
    print(f"[{categorias[c]}] {muestra.loc[muestra['clase'] == c, 'texto'].iloc[0][:110]}…")
```

### De palabras a números

Una red no lee texto: hay que convertirlo en números en dos pasos.

1. **Tokenización y vocabulario**: `TextVectorization` pasa a minúsculas, quita la puntuación, separa en palabras (*tokens*), construye un vocabulario con las $V$ palabras más frecuentes **del entrenamiento** y reemplaza cada palabra por su índice (0 = relleno, 1 = palabra desconocida). Las secuencias se cortan o rellenan a una longitud fija.
2. ***Embedding***: una capa que asigna a cada índice un **vector denso** aprendible de dimensión $m$ (por ejemplo 64). Es equivalente a multiplicar un vector *one-hot* de tamaño $V$ por una matriz $V\times m$, pero mucho más eficiente. Durante el entrenamiento, palabras que se usan en contextos parecidos terminan con vectores parecidos.

```python
V, L = 15000, 60
vectorizador = keras.layers.TextVectorization(max_tokens=V, output_sequence_length=L)
vectorizador.adapt(txt_ent)
vocabulario = [str(p) for p in vectorizador.get_vocabulary()]
print("Primeras palabras del vocabulario:", vocabulario[:15])
ejemplo = txt_ent[0]
print("\nTexto:", ejemplo[:100], "…\nÍndices:", vectorizador([ejemplo]).numpy()[0][:20])
largos = pd.Series([len(t.split()) for t in txt_ent])
print(f"\nLongitud de los textos (palabras): mediana {largos.median():.0f}, percentil 95 {largos.quantile(0.95):.0f}")
```

Vectorizamos una sola vez fuera del modelo (más rápido de entrenar) y comparamos tres modelos:

* **Bolsa de *embeddings***: promedia los vectores de todas las palabras (`GlobalAveragePooling1D`). **Ignora el orden**.
* **GRU bidireccional**: lee la secuencia de izquierda a derecha **y** de derecha a izquierda, y concatena ambos estados finales. Así cada palabra se interpreta con el contexto de ambos lados.
* **Conv1D**: filtros que detectan **n-gramas** (frases de 3–5 palabras) en cualquier posición, seguidos de *max pooling* global.

```python
S_ent, S_pru = vectorizador(txt_ent), vectorizador(txt_pru)

def clasificador_texto(cuerpo, semilla=0):
    keras.utils.set_random_seed(semilla)
    m = keras.Sequential([keras.layers.Input(shape=(L,), dtype="int64"),
                          keras.layers.Embedding(V, 64, mask_zero=False)] + cuerpo +
                         [keras.layers.Dropout(0.3), keras.layers.Dense(4, activation="softmax")])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

modelos_texto = {
    "bolsa de embeddings": [keras.layers.GlobalAveragePooling1D()],
    "GRU bidireccional": [keras.layers.Bidirectional(keras.layers.GRU(32))],
    "Conv1D (n-gramas)": [keras.layers.Conv1D(64, 5, activation="relu"), keras.layers.GlobalMaxPooling1D()],
}
filas, entrenados = [], {}
import time
for nombre, cuerpo in modelos_texto.items():
    m = clasificador_texto(cuerpo)
    t0 = time.perf_counter()
    h = m.fit(S_ent, y_txt_ent, validation_split=0.1, epochs=6, batch_size=64, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)]).history
    entrenados[nombre] = m
    filas.append({"modelo": nombre, "parámetros": m.count_params(), "épocas": len(h["loss"]),
                  "segundos": time.perf_counter() - t0, "exactitud de prueba": m.evaluate(S_pru, y_txt_pru, verbose=0)[1]})
print(pd.DataFrame(filas).set_index("modelo").round(3))
```

Una lección importante: en **clasificación de temas**, la simple bolsa de *embeddings* —que ni siquiera mira el orden— es tan buena como la GRU bidireccional (aquí incluso un poco mejor) y más de dos veces más rápida; la convolución 1D queda en medio. El tema de una noticia se delata por **qué** palabras aparecen ("match", "goal" → deportes; "stocks", "profit" → negocios), no tanto por su orden. Las RNN brillan cuando el orden es esencial: negaciones ("not good"), dependencias largas, generación de texto, traducción.

### Matriz de confusión y noticias nuevas

```python
from sklearn import metrics
mejor = entrenados["GRU bidireccional"]
pred = mejor.predict(S_pru, verbose=0).argmax(1)
metrics.ConfusionMatrixDisplay.from_predictions(y_txt_pru, pred, display_labels=categorias, cmap="Blues", xticks_rotation=30)
plt.grid(False); plt.show()

titulares = ["The central bank raised interest rates to fight inflation as markets fell",
             "Striker scores twice as the home team wins the championship final",
             "New smartphone chip promises faster artificial intelligence on device",
             "Peace talks resume between the two countries after border clashes",
             "Shares of the chip maker jumped after the company unveiled a new processor"]
probas = mejor.predict(vectorizador(titulares), verbose=0)
for t, p in zip(titulares, probas):
    print(f"{categorias[p.argmax()]:<19} ({p.max():.0%})  {t}")
```

Las confusiones más frecuentes son entre **negocios** y **ciencia/tecnología** (noticias sobre empresas tecnológicas), una ambigüedad real del problema: el último titular de la lista es un buen ejemplo.

### ¿Qué aprendieron los *embeddings*?

Buscamos las palabras más parecidas (similitud coseno) a algunas palabras de consulta en el espacio de *embeddings* de la bolsa:

```python
E = entrenados["bolsa de embeddings"].layers[0].get_weights()[0]
E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
indice = {p: i for i, p in enumerate(vocabulario)}
for palabra in ["soccer", "oil", "microsoft", "iraq"]:
    if palabra in indice:
        similitudes = E_norm @ E_norm[indice[palabra]]
        vecinas = [vocabulario[i] for i in np.argsort(-similitudes)[1:8]]
        print(f"{palabra:<10} → {', '.join(vecinas)}")
```

Sin que nadie le explicara nada, la red agrupó palabras del mismo tema. Estos *embeddings* son específicos de la tarea; los *embeddings* generales (word2vec, GloVe) y, sobre todo, los modelos de lenguaje preentrenados llevan esta idea mucho más lejos.

## 12.7 Más allá: RNN profundas, *seq2seq* y atención

* **RNN apiladas**: varias capas recurrentes una sobre otra; todas menos la última necesitan `return_sequences=True` para pasar la secuencia completa de estados a la siguiente.
* **Bidireccionales**: `Bidirectional(LSTM(...))`, útiles cuando toda la secuencia está disponible (clasificación, etiquetado), no para pronosticar el futuro.
* ***Seq2seq***: un **codificador** RNN resume la secuencia de entrada en un vector y un **decodificador** RNN genera la secuencia de salida (traducción). Su cuello de botella: comprimir toda una frase en un solo vector.
* **Atención** (Bahdanau, 2014): el decodificador "mira" en cada paso **todos** los estados del codificador y pondera los más relevantes.
* **Transformers** (Vaswani et al., 2017, *Attention is all you need*): eliminan la recurrencia y usan solo atención; procesan toda la secuencia **en paralelo** y capturan dependencias largas directamente. Son la base de los grandes modelos de lenguaje (BERT, GPT, Claude…) y hoy dominan el procesamiento de texto; las RNN siguen siendo útiles en series de tiempo, dispositivos con pocos recursos y flujos de datos en tiempo real.

```python
# Una RNN profunda y bidireccional (solo la definición)
profunda = keras.Sequential([
    keras.layers.Input(shape=(None, 8)),                                   # secuencias de longitud variable
    keras.layers.Bidirectional(keras.layers.LSTM(64, return_sequences=True)),
    keras.layers.Bidirectional(keras.layers.LSTM(32)),
    keras.layers.Dense(1),
])
profunda.summary()
```

## Resumen

* Una **RNN** procesa secuencias paso a paso con pesos compartidos en el tiempo y un **estado oculto** que actúa como memoria: $\mathbf{h}_t = \tanh(W_x\mathbf{x}_t+W_h\mathbf{h}_{t-1}+\mathbf{b})$.
* Se entrena con **BPTT**; los gradientes son productos de jacobianos que se **desvanecen** (memoria corta) o **explotan** (recorte del gradiente).
* **LSTM** (celda + 3 compuertas) y **GRU** (2 compuertas) actualizan la memoria de forma **aditiva** y recuerdan dependencias largas.
* En **series de tiempo**: transforma (log), parte en el tiempo (sin barajar el futuro con el pasado), escala con el entrenamiento, crea **ventanas** y compara con líneas base ingenuas; Conv1D es una alternativa rápida.
* En **texto**: `TextVectorization` + `Embedding`; para temas, una bolsa de *embeddings* rinde casi igual que una RNN; las RNN y los Transformers ganan cuando el orden importa.
* La atención y los **Transformers** son la evolución natural de las RNN.

## Ejercicios

1. ¿Cuántos parámetros tiene una `LSTM(64)` sobre entradas de dimensión 100? ¿Y una `GRU(64)`?
2. Explica por qué en la LSTM el gradiente puede fluir sin desvanecerse a través de la celda $\mathbf{c}_t$.
3. ¿Por qué no se debe barajar una serie de tiempo antes de separar entrenamiento y prueba? ¿Por qué sí se pueden barajar las **ventanas** de entrenamiento?
4. ¿Qué devuelve `LSTM(32, return_sequences=True)` para una entrada de forma `(lote, 50, 8)`? ¿Y sin `return_sequences`?
5. ¿Por qué una red bidireccional no sirve para pronosticar el mes siguiente?
6. **Práctica.** Entrena una red de pronóstico **directa** que produzca los 12 meses siguientes de una vez (`Dense(12)`) y compárala con la estrategia recursiva.
7. **Práctica.** Escribe frases con negaciones ("the team did not win") y compara las predicciones de la bolsa de *embeddings* y de la GRU bidireccional.

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. LSTM: $4(64\cdot100+64^2+64) = 42\,240$. GRU (Keras, `reset_after=True`): $3(64\cdot100+64^2+2\cdot64) = 31\,872$.
2. Porque $\partial\mathbf{c}_t/\partial\mathbf{c}_{t-1} = \text{diag}(\mathbf{f}_t)$, que vale $\approx1$ si la compuerta de olvido está abierta: no hay multiplicación por $W$ ni por derivadas de $\tanh$ en ese camino.
3. Para no usar el futuro para predecir el pasado (fuga de información). Las ventanas de entrenamiento ya contienen su propio contexto, así que su orden dentro del entrenamiento no importa.
4. Con `return_sequences=True`: `(lote, 50, 32)`; sin él, `(lote, 32)` (solo el último estado).
5. Porque la parte "hacia atrás" necesitaría conocer los valores futuros, que no tenemos al pronosticar.
6. La directa evita la acumulación de errores, pero necesita más datos de entrenamiento (cada ejemplo necesita 12 meses de objetivo).
7. La bolsa de *embeddings* no distingue el orden ni la negación; la GRU puede hacerlo si los datos de entrenamiento contienen suficientes ejemplos.
</details>
