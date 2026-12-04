# Capítulo 3. El modelo matemático y la retropropagación

En el capítulo anterior describimos con palabras el sistema de porteros. Ahora le pondremos números. Este es el capítulo más matemático del libro, y también el más importante: todo lo demás (activaciones, pérdidas, optimizadores, convoluciones, recurrencia) son variaciones sobre las dos ideas que veremos aquí: la **propagación hacia adelante** y la **retropropagación**.

En este capítulo:

* escribiremos la red como una **composición de funciones** con notación matricial;
* calcularemos a mano (y con NumPy) la salida de una red 3-2-3-4;
* **derivaremos la retropropagación** en general con la regla de la cadena;
* calcularemos todos los gradientes de ese ejemplo y los verificaremos con **diferenciación automática**;
* estudiaremos el aprendizaje con **varios clientes**: gradiente descendente por lotes, estocástico y por mini-lotes;
* y reproduciremos un paso de entrenamiento de Keras "a mano", número por número.

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
tf.get_logger().setLevel("ERROR")

np.set_printoptions(precision=4, suppress=True)
keras.utils.set_random_seed(42)
plt.rcParams.update({"figure.figsize": (7, 4.5), "axes.grid": True, "grid.alpha": 0.3})
```

## 3.1 Notación

Consideremos una red con capa de entrada de $n_0$ neuronas, capas ocultas $1,\dots,R$ con $n_1,\dots,n_R$ neuronas, y una capa de salida (que llamaremos capa $R+1$ u "out") con $n_{out}$ neuronas.

**Capa de entrada.** Un cliente llega con sus características $\mathbf{x} = (x_1,\dots,x_{n_0})$. Por comodidad, escribimos $\mathbf{a}_0 = \mathbf{x}$.

**Una neurona.** La neurona $j$ de la capa $r$ tiene pesos $\mathbf{w}_r^{(j)} = (w_{r,1}^{(j)},\dots,w_{r,n_{r-1}}^{(j)})$ —uno por cada neurona de la capa anterior— y un sesgo $b_r^{(j)}$. Su **juicio crudo** es

$$z_r^{(j)} = \mathbf{w}_r^{(j)}\cdot\mathbf{a}_{r-1} + b_r^{(j)} = \sum_{s=1}^{n_{r-1}}w_{r,s}^{(j)}a_{r-1}^{(s)} + b_r^{(j)},$$

y lo que comunica a la siguiente capa es su **activación** $a_r^{(j)} = f_r(z_r^{(j)})$.

**Una capa.** Apilando los pesos de las $n_r$ neuronas como **filas** de una matriz $W_r\in\mathbb{R}^{n_r\times n_{r-1}}$ y los sesgos en un vector $\mathbf{b}_r\in\mathbb{R}^{n_r}$:

$$\boxed{\mathbf{z}_r = W_r\,\mathbf{a}_{r-1} + \mathbf{b}_r,\qquad \mathbf{a}_r = f_r(\mathbf{z}_r)}$$

donde $f_r$ se aplica elemento a elemento. El flujo de información en cada capa es:

$$\text{entrada}\ \mathbf{a}_{r-1}\ \xrightarrow{\ \text{pesos y sesgo}\ }\ \text{juicio crudo}\ \mathbf{z}_r\ \xrightarrow{\ \text{activación}\ }\ \mathbf{a}_r\ \longrightarrow\ \text{siguiente capa}$$

**La red completa** es una composición de funciones:

$$\hat{\mathbf{y}} = f_{out}\Big(W_{out}\,f_R\big(W_R\cdots f_1(W_1\mathbf{x}+\mathbf{b}_1)\cdots+\mathbf{b}_R\big)+\mathbf{b}_{out}\Big).$$

Por muy complicada que parezca, es solo eso: multiplicar por una matriz, sumar un vector, aplicar una función; repetir.

## 3.2 Propagación hacia adelante: un ejemplo completo

Tomemos una red 3-2-3-4 con estos parámetros y activaciones (deliberadamente poco usuales, para que todas las cuentas sean "visibles"):

* **Capa 1** (2 neuronas), $f_1(t) = t^2$: $W_1 = \begin{pmatrix}0.5&-0.2&0.8\\-0.3&0.7&0.4\end{pmatrix}$, $\mathbf{b}_1 = (0.1,-0.5)$.
* **Capa 2** (3 neuronas), $f_2(t) = \cos t$: $W_2 = \begin{pmatrix}0.9&-0.6\\-0.1&0.3\\0.5&-0.8\end{pmatrix}$, $\mathbf{b}_2 = (0.2,-0.4,-0.3)$.
* **Salida** (4 neuronas), $f_{out}(t) = 100t$: $W_{out} = \begin{pmatrix}0.7&-0.4&0.1\\-0.2&0.5&-0.6\\0.4&0.8&-0.9\\-0.5&0.2&0.6\end{pmatrix}$, $\mathbf{b}_{out} = (0,0.3,-0.1,0.7)$.

Llega el cliente $\mathbf{x} = (2,1,5)$.

**Capa 1.** $\mathbf{z}_1 = W_1\mathbf{x}+\mathbf{b}_1 = (0.5\cdot2-0.2\cdot1+0.8\cdot5+0.1,\ -0.3\cdot2+0.7\cdot1+0.4\cdot5-0.5) = (4.9,\ 1.6)$, y $\mathbf{a}_1 = (4.9^2, 1.6^2) = (24.01,\ 2.56)$.

**Capa 2.** $\mathbf{z}_2 = W_2\mathbf{a}_1+\mathbf{b}_2 = (20.273,\ -2.033,\ 9.657)$ y $\mathbf{a}_2 = \cos(\mathbf{z}_2) = (0.1468,\ -0.4459,\ -0.9732)$.

**Salida.** $\mathbf{z}_{out} = W_{out}\mathbf{a}_2+\mathbf{b}_{out} = (0.1838,\ 0.6316,\ 0.4778,\ -0.0465)$ y $\hat{\mathbf{y}} = 100\,\mathbf{z}_{out} = (18.38,\ 63.16,\ 47.78,\ -4.65)$.

Cuidado con redondear a mano: si redondeas $\mathbf{a}_2$ a tres decimales, $(0.148, -0.448, -0.973)$, obtienes $\hat y_1\approx18.6$ en lugar de $18.38$. La activación $100t$ multiplica por cien cualquier error de redondeo: un primer aviso de que las redes pueden **amplificar** pequeñas perturbaciones.

Con NumPy:

```python
W1 = np.array([[0.5, -0.2, 0.8], [-0.3, 0.7, 0.4]]);                     b1 = np.array([0.1, -0.5])
W2 = np.array([[0.9, -0.6], [-0.1, 0.3], [0.5, -0.8]]);                  b2 = np.array([0.2, -0.4, -0.3])
Wo = np.array([[0.7, -0.4, 0.1], [-0.2, 0.5, -0.6], [0.4, 0.8, -0.9], [-0.5, 0.2, 0.6]]); bo = np.array([0.0, 0.3, -0.1, 0.7])
f1, df1 = (lambda t: t**2), (lambda t: 2 * t)
f2, df2 = np.cos, (lambda t: -np.sin(t))
fo, dfo = (lambda t: 100 * t), (lambda t: 100 * np.ones_like(t))

x = np.array([2.0, 1.0, 5.0])
z1 = W1 @ x + b1;  a1 = f1(z1)
z2 = W2 @ a1 + b2; a2 = f2(z2)
zo = Wo @ a2 + bo; y_hat = fo(zo)
for nombre, v in [("z1", z1), ("a1", a1), ("z2", z2), ("a2", a2), ("z_out", zo), ("ŷ", y_hat)]:
    print(f"{nombre:<6}= {v}")
```

### Número de parámetros

Cada capa aporta $n_r(n_{r-1}+1)$ parámetros: aquí $2\cdot4 + 3\cdot3 + 4\cdot4 = 8+9+16 = 33$. En general, $P = \sum_{k=0}^{R}n_{k+1}(n_k+1)$.

## 3.3 La función de pérdida

Supongamos que, para este cliente, la respuesta correcta era $\mathbf{y} = (20, 60, 40, 0)$. Medimos el error con

$$\mathcal{L}(\mathbf{y},\hat{\mathbf{y}}) = \frac12\sum_{i=1}^{4}(y_i-\hat y_i)^2,\qquad\text{cuya derivada es}\qquad\frac{\partial\mathcal{L}}{\partial\hat y_i} = \hat y_i - y_i.$$

(El $\frac12$ es solo para que la derivada quede limpia).

```python
y = np.array([20.0, 60.0, 40.0, 0.0])
perdida = 0.5 * np.sum((y - y_hat) ** 2)
print(f"ŷ − y = {y_hat - y},   pérdida = {perdida:.4f}")
```

Entrenar la red significa encontrar los 33 parámetros que hacen pequeña la pérdida, en promedio, sobre todos los clientes. Para eso usaremos el **descenso de gradiente**: mover cada parámetro un poco en la dirección que más reduce la pérdida,

$$w\leftarrow w - \eta\,\frac{\partial\mathcal{L}}{\partial w},\qquad b\leftarrow b-\eta\,\frac{\partial\mathcal{L}}{\partial b},$$

donde $\eta>0$ es la **tasa de aprendizaje**. El problema es calcular esas 33 derivadas (o 33 millones, en una red real) de forma eficiente.

## 3.4 ¿Quién tuvo la culpa? Retropropagación

La decisión final fue incorrecta. ¿Fue culpa del gerente? ¿De algún portero intermedio? ¿De uno del inicio que exageró la importancia de la estatura? La red necesita **repartir la responsabilidad** del error entre todos sus parámetros. La herramienta matemática es la **regla de la cadena**.

### La salida

Empecemos por la neurona $j$ de la capa de salida. Su peso $w_{out,s}^{(j)}$ afecta a la pérdida solo a través de $z_{out}^{(j)}$ y de $\hat y_j$:

$$\frac{\partial\mathcal{L}}{\partial w_{out,s}^{(j)}} = \underbrace{\frac{\partial\mathcal{L}}{\partial\hat y_j}\,\frac{\partial\hat y_j}{\partial z_{out}^{(j)}}}_{\displaystyle\delta_{out}^{(j)}}\ \frac{\partial z_{out}^{(j)}}{\partial w_{out,s}^{(j)}} = \delta_{out}^{(j)}\,a_R^{(s)},\qquad\frac{\partial\mathcal{L}}{\partial b_{out}^{(j)}} = \delta_{out}^{(j)}.$$

La cantidad $\delta = \partial\mathcal{L}/\partial z$ (la sensibilidad de la pérdida al juicio crudo de una neurona) es la **"señal de error"** de la neurona. Para la salida:

$$\boldsymbol\delta_{out} = f_{out}'(\mathbf{z}_{out})\odot\frac{\partial\mathcal{L}}{\partial\hat{\mathbf{y}}},$$

donde $\odot$ es el producto elemento a elemento.

**En el ejemplo**, para la neurona 2 de salida: $\delta_{out}^{(2)} = 100\cdot(63.157-60) = 315.7$, así que

$$\frac{\partial\mathcal{L}}{\partial w_{out,s}^{(2)}} = 315.7\,a_2^{(s)} = (315.7\cdot0.1468,\ 315.7\cdot(-0.4459),\ 315.7\cdot(-0.9732)) = (46.35,\ -140.78,\ -307.22),\qquad\frac{\partial\mathcal{L}}{\partial b_{out}^{(2)}} = 315.7.$$

### Las capas ocultas

Ahora una neurona $j$ de la capa oculta $r$. Su juicio crudo $z_r^{(j)}$ influye en la pérdida a través de **todas** las neuronas de la capa siguiente (cada una recibe $a_r^{(j)}$). Por la regla de la cadena multivariable, sumamos sobre todos esos caminos:

$$\delta_r^{(j)} = \frac{\partial\mathcal{L}}{\partial z_r^{(j)}} = \sum_{k=1}^{n_{r+1}}\frac{\partial\mathcal{L}}{\partial z_{r+1}^{(k)}}\,\frac{\partial z_{r+1}^{(k)}}{\partial a_r^{(j)}}\,\frac{\partial a_r^{(j)}}{\partial z_r^{(j)}} = f_r'(z_r^{(j)})\sum_{k=1}^{n_{r+1}}w_{r+1,j}^{(k)}\,\delta_{r+1}^{(k)}.$$

En forma matricial, esto es la **ecuación de la retropropagación**:

$$\boxed{\boldsymbol\delta_r = f_r'(\mathbf{z}_r)\odot\big(W_{r+1}^T\boldsymbol\delta_{r+1}\big)}$$

Y con la señal de error de cada capa, los gradientes de sus parámetros son inmediatos:

$$\boxed{\frac{\partial\mathcal{L}}{\partial W_r} = \boldsymbol\delta_r\,\mathbf{a}_{r-1}^T,\qquad\frac{\partial\mathcal{L}}{\partial\mathbf{b}_r} = \boldsymbol\delta_r}$$

(El gradiente respecto a $W_r$ es un producto exterior: el elemento $(j,s)$ es $\delta_r^{(j)}a_{r-1}^{(s)}$, "error de la neurona × lo que recibió").

### El algoritmo

1. **Hacia adelante**: calcula y **guarda** $\mathbf{z}_r$ y $\mathbf{a}_r$ para todas las capas, y la pérdida.
2. **Hacia atrás**: calcula $\boldsymbol\delta_{out}$; luego, para $r = R, R-1, \dots, 1$, calcula $\boldsymbol\delta_r$ a partir de $\boldsymbol\delta_{r+1}$.
3. **Gradientes**: $\partial\mathcal{L}/\partial W_r = \boldsymbol\delta_r\mathbf{a}_{r-1}^T$ y $\partial\mathcal{L}/\partial\mathbf{b}_r = \boldsymbol\delta_r$.
4. **Actualiza** todos los parámetros con descenso de gradiente.

La clave de su eficiencia: cada $\boldsymbol\delta_r$ **reutiliza** $\boldsymbol\delta_{r+1}$. Calcular todos los gradientes cuesta aproximadamente lo mismo que una pasada hacia adelante (unas dos o tres veces), sin importar cuántos parámetros haya. Calcular cada derivada por separado (por ejemplo, con diferencias finitas) costaría una pasada **por parámetro**.

```python
# Retropropagación para el ejemplo 3-2-3-4
d_out = dfo(zo) * (y_hat - y)              # δ_out
d2 = df2(z2) * (Wo.T @ d_out)              # δ_2
d1 = df1(z1) * (W2.T @ d2)                 # δ_1

gWo, gbo = np.outer(d_out, a2), d_out
gW2, gb2 = np.outer(d2, a1), d2
gW1, gb1 = np.outer(d1, x), d1
print("δ_out =", d_out); print("δ_2   =", d2); print("δ_1   =", d1)
print("\n∂L/∂W_out (fila 2, neurona 2 de salida):", gWo[1], "  ∂L/∂b_out(2):", gbo[1])
print("∂L/∂W_2 (fila 1, neurona 1 de la capa 2):", gW2[0], "  ∂L/∂b_2(1):", gb2[0])
```

La neurona 2 de salida reproduce los valores calculados a mano. Para la neurona 1 de la capa 2:

$$\delta_2^{(1)} = -\sin(z_2^{(1)})\,\big(0.7(-161.73) + (-0.2)(315.70) + 0.4(778.32) + (-0.5)(-464.89)\big) = -\sin(20.273)\cdot368.39\approx-363.4,$$

y sus gradientes son $\delta_2^{(1)}\mathbf{a}_1 = -363.4\cdot(24.01,\ 2.56)\approx(-8726,\ -930)$, con $\partial\mathcal{L}/\partial b_2^{(1)}\approx-363.4$.

### Verificación con diferenciación automática

Nunca confíes en un gradiente calculado a mano sin verificarlo. TensorFlow puede calcular todas estas derivadas automáticamente:

```python
parametros = [tf.Variable(p) for p in [W1, b1, W2, b2, Wo, bo]]
with tf.GradientTape() as cinta:
    tW1, tb1, tW2, tb2, tWo, tbo = parametros
    ta1 = (tf.linalg.matvec(tW1, x) + tb1) ** 2
    ta2 = tf.cos(tf.linalg.matvec(tW2, ta1) + tb2)
    ty = 100 * (tf.linalg.matvec(tWo, ta2) + tbo)
    tL = 0.5 * tf.reduce_sum((y - ty) ** 2)
gradientes_tf = cinta.gradient(tL, parametros)
for nombre, manual, auto in zip(["W1", "b1", "W2", "b2", "W_out", "b_out"], [gW1, gb1, gW2, gb2, gWo, gbo], gradientes_tf):
    print(f"{nombre:<6} diferencia máxima manual vs. automática: {np.abs(manual - auto.numpy()).max():.2e}")
```

### Un paso de descenso de gradiente

Con $\eta = 0.001$:

```python
eta = 0.001
nuevos = {nombre: p - eta * g for nombre, p, g in
          zip(["W1", "b1", "W2", "b2", "W_out", "b_out"], [W1, b1, W2, b2, Wo, bo], [gW1, gb1, gW2, gb2, gWo, gbo])}
for nombre, valor in nuevos.items():
    print(f"nuevo {nombre}:\n{valor}\n")
```

¡Los pesos de la capa 1 saltaron de valores como 0.5 a valores como 10.9! El gradiente es enorme porque las activaciones $t^2$ y $100t$ **amplifican** las señales: los errores se multiplican al propagarse hacia atrás. Con un paso así, la red queda peor de lo que estaba:

```python
def adelante(params, x):
    W1_, b1_, W2_, b2_, Wo_, bo_ = params
    return fo(Wo_ @ f2(W2_ @ f1(W1_ @ x + b1_) + b2_) + bo_)
y_nuevo = adelante(list(nuevos.values()), x)
print(f"Antes: ŷ = {y_hat}, pérdida = {perdida:.2f}")
print(f"Después de un paso: ŷ = {y_nuevo.round(1)}, pérdida = {0.5 * np.sum((y - y_nuevo) ** 2):,.2f}")
```

Esta es una lección central del aprendizaje profundo: en la retropropagación, la señal de error de cada capa es un **producto** de derivadas de activaciones y pesos de las capas posteriores. Si esos factores son grandes, el gradiente **explota**; si son pequeños (como la derivada de la sigmoide, que nunca pasa de 0.25), el gradiente **se desvanece**. Elegir bien las activaciones (capítulo 4), la inicialización de los pesos, la escala de los datos y la tasa de aprendizaje (capítulo 6) es lo que hace entrenable una red.

## 3.5 Grafos computacionales y diferenciación automática

Las bibliotecas modernas no implementan la retropropagación capa por capa como lo hicimos. En su lugar, representan cualquier cálculo como un **grafo computacional**: un grafo dirigido donde los nodos son operaciones elementales (sumas, productos, $\cos$, $t^2$…) cuyas derivadas locales se conocen. Para obtener los gradientes:

1. Se recorre el grafo **hacia adelante**, guardando los valores intermedios.
2. Se recorre **hacia atrás**, multiplicando cada gradiente que llega por la derivada local de la operación y acumulando (sumando) cuando un valor se usa en varios lugares.

Esto se llama **diferenciación automática en modo inverso**, y la retropropagación es su caso particular para redes neuronales. Es exacta (no es una aproximación numérica, como las diferencias finitas) y es eficiente cuando hay **una salida** (la pérdida) y **muchas entradas** (los parámetros), justo nuestra situación. Con `tf.GradientTape` (o `loss.backward()` en PyTorch) podemos derivar **cualquier** programa, incluso con bucles y condiciones.

```python
w = tf.Variable(2.0)
with tf.GradientTape() as cinta:
    resultado = w
    for _ in range(3):                       # un "programa", no solo una fórmula
        resultado = tf.sin(resultado) * w if resultado > 0 else resultado ** 2
print("Derivada de un pequeño programa respecto a w:", cinta.gradient(resultado, w).numpy())
```

## 3.6 Más de un cliente: lotes, épocas y variantes del descenso de gradiente

Con $n$ clientes $(\mathbf{x}^{(1)},\mathbf{y}^{(1)}),\dots,(\mathbf{x}^{(n)},\mathbf{y}^{(n)})$, la red comete $n$ errores $\mathcal{L}^{(k)} = \mathcal{L}(\mathbf{y}^{(k)},\hat{\mathbf{y}}^{(k)})$, y buscamos minimizar el **error promedio**

$$\mathcal{L}_{prom} = \frac1n\sum_{k=1}^n\mathcal{L}^{(k)},\qquad\text{cuyo gradiente es}\qquad\nabla\mathcal{L}_{prom} = \frac1n\sum_{k=1}^n\nabla\mathcal{L}^{(k)}.$$

Hay tres variantes clásicas. La diferencia **no** está en las derivadas, sino en **cuántos gradientes individuales se promedian antes de actualizar**:

| Variante | Gradiente usado en cada actualización | Características |
|---|---|---|
| **Por lotes** (*batch*) | Promedio de los $n$ clientes | Dirección exacta; estable, pero cada paso es caro |
| **Estocástico** (SGD) | Un cliente $k$ al azar | Muy barato y ruidoso; el ruido puede ayudar a escapar de malos puntos |
| **Por mini-lotes** | Promedio de un subconjunto $B$ al azar | El estándar en la práctica: estable, eficiente y vectorizable en GPU |

Con mini-lotes de tamaño $|B|$ (típicamente 32, 64, 128 o 256):

$$w\leftarrow w - \eta\,\frac{1}{|B|}\sum_{k\in B}\frac{\partial\mathcal{L}^{(k)}}{\partial w}.$$

Una **época** es una pasada completa por los datos de entrenamiento: con $n$ ejemplos y lotes de tamaño $|B|$, cada época tiene $\lceil n/|B|\rceil$ **iteraciones** (actualizaciones).

### Forma matricial para un lote

En la práctica no se procesa un cliente a la vez, sino un **lote completo** como una matriz $X$ con una instancia **por fila** (forma $|B|\times n_0$). Las ecuaciones se transponen (esta es la convención de Keras):

$$Z_r = A_{r-1}W_r^T + \mathbf{b}_r^T,\qquad A_r = f_r(Z_r),$$
$$\Delta_r = f_r'(Z_r)\odot(\Delta_{r+1}W_{r+1}),\qquad\frac{\partial\mathcal{L}_B}{\partial W_r} = \frac{1}{|B|}\Delta_r^TA_{r-1},\qquad\frac{\partial\mathcal{L}_B}{\partial\mathbf{b}_r} = \frac1{|B|}\sum_{\text{filas}}\Delta_r.$$

Todo el lote se procesa con unas cuantas multiplicaciones de matrices, que es exactamente lo que las GPU hacen de maravilla.

## 3.7 Ejemplo: la red 3-4-1, a mano y en Keras

Tomemos una red 3-4-1 con activación $\tanh$ en la capa oculta y salida lineal, pérdida $\mathcal{L} = \frac12(y-\hat y)^2$, $\eta = 0.1$, estos parámetros iniciales:

$$W_1 = \begin{pmatrix}0.2&-0.1&0\\-0.3&0.1&0.2\\0&0.2&-0.2\\0.1&0&0.3\end{pmatrix},\ \mathbf{b}_1 = \begin{pmatrix}0\\0.1\\-0.1\\0.05\end{pmatrix},\qquad W_{out} = (0.1,\ -0.2,\ 0,\ 0.3),\ b_{out} = 0.05,$$

y cuatro clientes: $((1,0,1),\ 0.5)$, $((0,1,1),\ 0)$, $((1,1,0),\ 0.4)$, $((-1,1,0.5),\ -0.3)$.

```python
X4 = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0], [-1, 1, 0.5]], dtype=float)
y4 = np.array([0.5, 0.0, 0.4, -0.3])
W1_0 = np.array([[0.2, -0.1, 0], [-0.3, 0.1, 0.2], [0, 0.2, -0.2], [0.1, 0, 0.3]]); b1_0 = np.array([0, 0.1, -0.1, 0.05])
Wo_0 = np.array([[0.1, -0.2, 0, 0.3]]);                                          bo_0 = np.array([0.05])

def gradientes_cliente(W1, b1, Wo, bo, x, y):
    z1 = W1 @ x + b1; a1 = np.tanh(z1)
    y_hat = (Wo @ a1 + bo)[0]
    d_out = np.array([y_hat - y])                         # f_out lineal: f' = 1
    d1 = (1 - np.tanh(z1) ** 2) * (Wo.T @ d_out)          # tanh' = 1 − tanh²
    return y_hat, 0.5 * (y - y_hat) ** 2, np.outer(d1, x), d1, np.outer(d_out, a1), d_out

resultados = [gradientes_cliente(W1_0, b1_0, Wo_0, bo_0, xk, yk) for xk, yk in zip(X4, y4)]
tabla = pd.DataFrame({"y": y4, "ŷ": [r[0] for r in resultados], "pérdida": [r[1] for r in resultados]},
                     index=[f"cliente {k}" for k in range(1, 5)])
print(tabla.round(6)); print(f"\nPérdida promedio: {tabla['pérdida'].mean():.8f}")
```

Cada cliente produce 21 derivadas (16 pesos y 5 sesgos): 84 en total. Las tres variantes de actualización:

```python
eta = 0.1
def actualiza(indices):
    gW1 = np.mean([resultados[k][2] for k in indices], axis=0); gb1 = np.mean([resultados[k][3] for k in indices], axis=0)
    gWo = np.mean([resultados[k][4] for k in indices], axis=0); gbo = np.mean([resultados[k][5] for k in indices], axis=0)
    return W1_0 - eta * gW1, b1_0 - eta * gb1, Wo_0 - eta * gWo, bo_0 - eta * gbo

for nombre, indices in [("Por lotes (los 4 clientes)", [0, 1, 2, 3]), ("Estocástico (cliente 1)", [0]),
                        ("Mini-lote (clientes 1 y 3)", [0, 2])]:
    W1n, b1n, Won, bon = actualiza(indices)
    print(f"--- {nombre} ---\nW1 =\n{W1n.round(6)}\nb1 = {b1n.round(6)}\nW_out = {Won.round(6)}, b_out = {bon.round(6)}\n")
```

Ahora hagamos lo mismo con Keras: construimos la red, le asignamos **exactamente** esos pesos (recordando que Keras usa la matriz transpuesta), y entrenamos **un solo paso** con SGD sobre el lote completo. La pérdida `"mse"` de Keras es $\frac{1}{|B|}\sum(y-\hat y)^2$, sin el $\frac12$; para usar nuestra misma pérdida, la definimos explícitamente:

```python
red = keras.Sequential([keras.layers.Input(shape=(3,)),
                        keras.layers.Dense(4, activation="tanh"),
                        keras.layers.Dense(1, activation="linear")])
red.layers[0].set_weights([W1_0.T, b1_0]); red.layers[1].set_weights([Wo_0.T, bo_0])

def medio_mse(y_true, y_pred):
    return 0.5 * tf.reduce_mean(tf.square(y_true - y_pred))

red.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1), loss=medio_mse)
print("Pérdida inicial según Keras:", round(float(red.evaluate(X4, y4, verbose=0)), 8))
red.fit(X4, y4, epochs=1, batch_size=4, shuffle=False, verbose=0)         # un paso con el lote completo

W1_keras, b1_keras = red.layers[0].get_weights()
W1_mano, b1_mano, Wo_mano, bo_mano = actualiza([0, 1, 2, 3])
print("¿W1 de Keras coincide con el cálculo a mano?", np.allclose(W1_keras.T, W1_mano, atol=1e-6))
print("¿W_out coincide?", np.allclose(red.layers[1].get_weights()[0].T, Wo_mano, atol=1e-6))
```

Keras hace exactamente las cuentas que hicimos a mano. Ya no hay magia: `fit` repite este paso para cada mini-lote, durante muchas épocas.

### Entrenamiento completo y las tres variantes

Comparemos la trayectoria de la pérdida con las tres variantes en un problema más grande (los clientes del antro):

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

clientes = pd.read_csv("data/clientes.csv")
Xc = StandardScaler().fit_transform(clientes.drop(columns="gasto_total")).astype("float32")
yc = ((clientes["gasto_total"] - clientes["gasto_total"].mean()) / clientes["gasto_total"].std()).to_numpy("float32")

curvas = {}
for nombre, lote, lr in [("Por lotes (B = n)", len(Xc), 0.1), ("Mini-lotes (B = 32)", 32, 0.01), ("Estocástico (B = 1)", 1, 0.001)]:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input(shape=(13,)), keras.layers.Dense(16, activation="tanh"), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.SGD(learning_rate=lr), loss="mse")
    curvas[f"{nombre}, η = {lr}"] = m.fit(Xc, yc, epochs=40, batch_size=lote, verbose=0).history["loss"]
pd.DataFrame(curvas).plot(logy=True)
plt.xlabel("Época"); plt.ylabel("MSE (objetivo estandarizado)"); plt.title("Tres variantes del descenso de gradiente"); plt.show()
```

En una época, el descenso por lotes da **un** paso; el de mini-lotes, $\lceil570/32\rceil = 18$; el estocástico, ¡570! Por eso los dos últimos avanzan mucho más rápido por época, aunque cada paso sea más ruidoso.

## Resumen

* Cada capa calcula $\mathbf{z}_r = W_r\mathbf{a}_{r-1}+\mathbf{b}_r$ y $\mathbf{a}_r = f_r(\mathbf{z}_r)$; la red completa es una **composición** de estas funciones.
* La **retropropagación** calcula la señal de error de cada capa hacia atrás: $\boldsymbol\delta_{out} = f_{out}'\odot\partial\mathcal{L}/\partial\hat{\mathbf{y}}$ y $\boldsymbol\delta_r = f_r'(\mathbf{z}_r)\odot W_{r+1}^T\boldsymbol\delta_{r+1}$; los gradientes son $\boldsymbol\delta_r\mathbf{a}_{r-1}^T$ y $\boldsymbol\delta_r$.
* Cuesta aproximadamente lo mismo que una pasada hacia adelante; es un caso de la **diferenciación automática en modo inverso**, que `tf.GradientTape` aplica a cualquier programa.
* Los gradientes son **productos** de derivadas: pueden **explotar** o **desvanecerse**, lo que motiva buenas activaciones, inicializaciones y tasas de aprendizaje.
* El descenso de gradiente puede ser **por lotes**, **estocástico** o por **mini-lotes** (el estándar); una época tiene $\lceil n/|B|\rceil$ iteraciones.
* Keras hace exactamente estas cuentas: lo verificamos número por número.

## Ejercicios

1. Para la red 3-2-3-4 del ejemplo, calcula a mano $\delta_{out}^{(1)}$ y $\partial\mathcal{L}/\partial b_{out}^{(1)}$.
2. Demuestra que, si todas las activaciones son la identidad, $\partial\mathcal{L}/\partial W_1$ es el mismo que el de una regresión lineal con matriz $W = W_{out}W_R\cdots W_1$ (salvo el factor de la regla de la cadena).
3. ¿Por qué es necesario guardar los $\mathbf{z}_r$ y $\mathbf{a}_r$ de la pasada hacia adelante?
4. Con 10 000 ejemplos y lotes de 64, ¿cuántas actualizaciones de los pesos hay en 20 épocas?
5. ¿Qué pasaría con la retropropagación si una activación tuviera derivada cero en todas partes (como el escalón)?
6. **Práctica.** Escribe una función `retropropagacion(capas, x, y)` genérica (cualquier número de capas, con activaciones y sus derivadas como argumentos) y verifícala contra `tf.GradientTape` en una red 5-8-8-3 con pesos aleatorios.
7. **Práctica.** Entrena la red 3-4-1 del ejemplo durante 200 épocas con cada variante (lotes, estocástico, mini-lotes de 2) y grafica la pérdida promedio. ¿Cuál llega más bajo?

<details>
<summary><b>Respuestas sugeridas</b></summary>

1. $\delta_{out}^{(1)} = 100\,(\hat y_1-y_1) = 100\cdot(18.383-20)\approx-161.7$; $\partial\mathcal{L}/\partial b_{out}^{(1)} = \delta_{out}^{(1)}\approx-161.7$.
2. Con activaciones identidad, $f_r' = 1$ y $\boldsymbol\delta_1 = W_2^T\cdots W_{out}^T\,\partial\mathcal{L}/\partial\hat{\mathbf{y}}$; la red es la función lineal $W\mathbf{x}$ + constante.
3. Porque las derivadas locales ($f_r'(\mathbf{z}_r)$) y los gradientes de los pesos ($\boldsymbol\delta_r\mathbf{a}_{r-1}^T$) dependen de ellos. Por eso entrenar requiere más memoria que predecir.
4. $\lceil10\,000/64\rceil = 157$ iteraciones por época; $157\times20 = 3\,140$.
5. Todas las señales de error de las capas anteriores serían cero: la red no podría aprender.
6. Guarda una lista de `(W, b, f, df)` y recórrela hacia adelante y hacia atrás.
7. El estocástico y el de mini-lotes hacen más actualizaciones por época y suelen llegar más bajo con la misma tasa de aprendizaje.
</details>
