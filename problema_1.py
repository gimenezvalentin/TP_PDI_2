import cv2
import numpy as np
import matplotlib.pyplot as plt

'''
Solucion propuesta:
1. Utilizar el cv2.connectedComponentWithStats para la deteccion de objetos
VENTAJA: ya obtenemos el area que nos permitira diferenciar los objetos
2. Utilizar la deteccion de contornos

Problemas que fui encontrando:
1. Cuando cargamos la imagen con 3 canales, si le ponemos un umbral no sirve
para distingir del fondo
2. Tampoco serviria el umbralado por el fondo es degradado de negro a blanco
3. La funcion de deteccion de componentes no funciona con 3 canales
'''

img = cv2.imread('monedas.jpg')
img_color = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
plt.figure(), plt.imshow(img_color), plt.show(block=False)

img_gris = cv2.imread('monedas.jpg',cv2.IMREAD_GRAYSCALE)
img_th = img_gris > 150
plt.figure(), plt.imshow(img_th), plt.show(block=False)

num_labels, labels, st, cen = cv2.connectedComponentsWithStats(img_color, connectivity=8, ltype=cv2.CV_32S)

plt.figure(), plt.imshow(labels), plt.show(block=False)
