
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------------
# --- Problema 2: detección de patentes y segmentación de caracteres --------------
# ---------------------------------------------------------------------------------

# --- Parámetros ------------------------------------------------------------------
REL_PATENTE = (1.5, 5.0)    # ancho/alto del bloque candidato a patente
ANCHO_PATENTE = (40, 150)   # ancho en píxeles del candidato (imágenes de 640x360)
REL_CARACTER = (1.2, 3.5)   # alto/ancho de un caracter (info_patentes.txt dice 1.5-3.0; dejo margen)


def candidatos_patente(gris):
    """Punto A (1): zonas con muchos bordes verticales --> posibles patentes."""
    blur = cv2.GaussianBlur(gris, (3, 3), 0)                                    # suavizado
    grad_x = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=3)                         # gradiente en x (bordes verticales)
    grad_x = cv2.convertScaleAbs(grad_x)                                        # abs() + casting a uint8
    _, bordes = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # umbral de Otsu

    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))                    # rectángulo HORIZONTAL...
    cerrada = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, k_h)                    # ...une los caracteres en un bloque
    k_o = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    limpia = cv2.morphologyEx(cerrada, cv2.MORPH_OPEN, k_o)                     # saco líneas finas y ruido

    n, labels, stats, _ = cv2.connectedComponentsWithStats(limpia, 8, cv2.CV_32S)  
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if REL_PATENTE[0] <= w/h <= REL_PATENTE[1] and ANCHO_PATENTE[0] <= w <= ANCHO_PATENTE[1]:
            cands.append((x, y, w, h))
    return cands, grad_x, bordes, cerrada, limpia


