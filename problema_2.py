import cv2
import numpy as np
import matplotlib.pyplot as plt

'''
CONSULTA DOCENTE:
1. Debemos restaurar primero antes de segmentar la patente?
2. 
'''

img = cv2.imread('img01.png')
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_th = (gris > 50).astype(np.uint8)
blur = cv2.GaussianBlur(img_th, (9,9), 0)
bordes = cv2.Canny(blur, 0.1*255, 0.1*255)

plt.figure(), plt.imshow(img_th,cmap='gray'), plt.show(block=False)

plt.figure(), plt.imshow(blur, cmap='gray'), plt.show(block=False)
plt.figure(), plt.imshow(bordes, cmap='gray'), plt.show(block=False)
