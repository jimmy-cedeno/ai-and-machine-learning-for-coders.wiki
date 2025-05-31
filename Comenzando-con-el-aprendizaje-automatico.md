El aprendizaje automático es un paradigma donde tienes datos, etiquetas, y deseas descubrir las reglas que relacionan ambos. El escenario más simple para mostrar esto en código es el siguiente:

`X = –1, 0, 1, 2, 3, 4`

`Y = –3, –1, 1, 3, 5, 7`



Hay una relación entre los valores `X e Y: Y = 2X – 1`

Vamos a ver un ejemplo de código TensorFlow que le permite a una red neuronal aprender esta relación:

`import tensorflow as tf
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

model = Sequential([Dense(units=1, input_shape=[1])])
model.compile(optimizer='sgd', loss='mean_squared_error')

xs = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
ys = np.array([-3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=float)

model.fit(xs, ys, epochs=500)

print(model.predict([10.0]))`



**Viendo qué aprendió la red**
Para ver los pesos y sesgos (biases) aprendidos por el modelo, podemos hacer esto:

`l0 = Dense(units=1, input_shape=[1])
model = Sequential([l0])
...
print("Aquí está lo que aprendí: {}".format(l0.get_weights()))
`

El resultado sería algo como:

`Aquí está lo que aprendí: [array([[1.9967953]], dtype=float32), array([-0.9900647], dtype=float32)]
`


Lo cual significa que la red aprendió que la relación es aproximadamente Y = 1.9967953X – 0.9900647, que está muy cerca de Y = 2X – 1.