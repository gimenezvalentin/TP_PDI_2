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
plt.figure(), plt.imshow(img), plt.show(block=False)

img_gris = cv2.imread('monedas.jpg',cv2.IMREAD_GRAYSCALE)
img_th = img_gris > 150
plt.figure(), plt.imshow(img_th), plt.show(block=False)

num_labels, labels, st, cen = cv2.connectedComponentsWithStats(img_color, connectivity=8, ltype=cv2.CV_32S)

plt.figure(), plt.imshow(labels), plt.show(block=False)

# ----------------------

def imfillhole_v2(img):
    img_flood_fill = img.copy().astype("uint8")             # Genero la imagen de salida
    h, w = img.shape[:2]                                    # Genero una máscara necesaria para cv2.floodFill()
    mask = np.zeros((h+2, w+2), np.uint8)
    cv2.floodFill(img_flood_fill, mask, (0,0), 255)         # Relleno o inundo la imagen.
    img_flood_fill_inv = cv2.bitwise_not(img_flood_fill)    # Tomo el complemento de la imagen inundada --> Obtengo SOLO los huecos rellenos.
    img_fh = img | img_flood_fill_inv                       # La salida es un OR entre la imagen original y los huecos rellenos.
    return img_fh

img = cv2.imread('monedas.jpg')
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gris, (9,9), 0)
bordes = cv2.Canny(blur, 0.1*255, 0.3*255)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21,21))
dilatada = cv2.dilate(bordes, k)
rellena = imfillhole_v2(dilatada)

k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (131,131))
k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11,11))
limpia = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, k_open)    # saca restos chicos de fondo (lo que ya hacés)
limpia = cv2.morphologyEx(limpia, cv2.MORPH_CLOSE, k_close)    # opcional: tapa huecos o muescas en el borde de las monedas

n, labels, stats, cent = cv2.connectedComponentsWithStats(limpia, 8, cv2.CV_32S)

plt.figure(), plt.imshow(bordes, cmap='gray'), plt.show(block=False)
plt.figure(), plt.imshow(rellena, cmap='gray'), plt.show(block=False)
plt.figure(), plt.imshow(limpia, cmap='gray'), plt.show(block=False)

# --- Bounding boxes sobre la imagen original ---------------------------------
img_bb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)        # copia en RGB para dibujar y mostrar con matplotlib

for i in range(1, n):                                # arranco en 1: la etiqueta 0 es el fondo
    x, y, w, h, area = stats[i]
    cv2.rectangle(img_bb, (x, y), (x+w, y+h), color=(0,255,0), thickness=10)
    cv2.putText(img_bb, str(i), (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 3, (255,0,0), 8)
    print(f"Objeto {i:2d} --> area: {area}")

plt.figure(), plt.imshow(img_bb), plt.title(f"Objetos detectados: {n-1}"), plt.show(block=False)

# --- Clasificación ---------------------------------------------------------------
FP_TH = 0.068       # Fp = A/P^2 --> círculo teórico 0.0796 | cuadrado teórico 0.0625
TOL = 0.10          # tolerancia relativa para agrupar monedas por área (10%)

img_clasif = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
dados = []          # bounding boxes de los dados, para el punto C
monedas = []        # una entrada por moneda: [indice, area]
grupos = []         # una entrada por grupo: lista de áreas de las monedas del grupo

# --- Pasada 1: separo dados y agrupo monedas por área ---------------------------
for i in range(1, n):
    x, y, w, h, area = stats[i]
    obj = (labels == i).astype(np.uint8)
    cnts, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    A = cv2.contourArea(cnts[0])                 #area
    P = cv2.arcLength(cnts[0], True)             # perimetro
    fp = A / P**2                                # factor de forma
    print(f"Objeto {i:2d} --> area: {A:8.0f}  perimetro: {P:6.0f}  Fp: {fp:.4f}")

    if fp < FP_TH:                               # --- Dado (más cerca de 0.0625) ---
        dados.append((x, y, w, h))
        continue

    for grupo in grupos:                         # --- Moneda: busco un grupo con área parecida ---
        area_media = np.mean(grupo)
        if abs(A - area_media) / area_media <= TOL:
            grupo.append(A)
            break
    else:                                        # ningún grupo la aceptó --> grupo nuevo
        grupos.append([A])
    monedas.append([i, A])

# --- Nombro los grupos: ordenados de menor a mayor área --------------------------
grupos.sort(key=np.mean)
nombres = ['10 centavos', '1 peso', '50 centavos']
colores = [(0, 255, 0), (0, 0, 255), (255, 255, 0)]
print(f"\nGrupos encontrados: {len(grupos)}")
for k, grupo in enumerate(grupos):
    print(f"Grupo {k+1}: {len(grupo)} monedas  |  area media: {np.mean(grupo):.0f}  ({min(grupo):.0f} - {max(grupo):.0f})")

# --- Pasada 2: asigno cada moneda a su grupo y dibujo ----------------------------
conteo = {nombre: 0 for nombre in nombres}
for i, A in monedas:
    k = np.argmin([abs(A - np.mean(g)) for g in grupos])    # grupo con área media más cercana
    tipo, color = nombres[k], colores[k]
    conteo[tipo] += 1
    x, y, w, h, _ = stats[i]
    cv2.rectangle(img_clasif, (x, y), (x+w, y+h), color, 10)
    cv2.putText(img_clasif, tipo, (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 6)

for x, y, w, h in dados:
    cv2.rectangle(img_clasif, (x, y), (x+w, y+h), (255, 0, 0), 10)
    cv2.putText(img_clasif, 'dado', (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)

print(f"\nDados: {len(dados)}")
for tipo, cant in conteo.items():
    print(f"{tipo}: {cant}")
print(f"Total monedas: {sum(conteo.values())}")

plt.figure(), plt.imshow(img_clasif), plt.title("Clasificación de monedas y dados"), plt.show(block=False)


#---Conteo cara superior dados --------------------------------------------------------