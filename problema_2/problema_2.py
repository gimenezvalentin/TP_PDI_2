import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Rutas de entrada y salida ---------------------------------------------------
if "__file__" in globals():
    base_dir = os.path.dirname(os.path.abspath(__file__))
else:
    base_dir = os.path.abspath("problema_2") if os.path.exists("problema_2") else os.getcwd()

input_dir = os.path.join(base_dir, "input")
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)

def ruta_input(nombre_imagen: str) -> str:
    """Devuelve la ruta completa de una imagen dentro de la carpeta 'input'."""
    return os.path.join(input_dir, nombre_imagen)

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

    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))                    # rectángulo HORIZONTAL -> une los caracteres en un bloque
    cerrada = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, k_h)                    
    k_o = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    limpia = cv2.morphologyEx(cerrada, cv2.MORPH_OPEN, k_o)                     # sacamos líneas finas y ruido

    n, labels, stats, _ = cv2.connectedComponentsWithStats(limpia, 8, cv2.CV_32S)  
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if REL_PATENTE[0] <= w/h <= REL_PATENTE[1] and ANCHO_PATENTE[0] <= w <= ANCHO_PATENTE[1]:
            cands.append((x, y, w, h))
    return cands, grad_x, bordes, cerrada, limpia


# Visualizamos los candidatos
img = cv2.imread(ruta_input('img01.png'))
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cands, grad_x, bordes, cerrada, limpia = candidatos_patente(gris)

img_cands = cv2.cvtColor(gris, cv2.COLOR_BGR2RGB)
for (x, y, w, h) in cands:
    cv2.rectangle(img_cands, (x, y), (x+w, y+h), (255, 0, 0), 2)

plt.figure()
ax = plt.subplot(231); plt.imshow(gris, cmap='gray'), plt.title('Gris'), plt.axis('off')
plt.subplot(232, sharex=ax, sharey=ax), plt.imshow(grad_x, cmap='gray'), plt.title('Sobel x'), plt.axis('off')
plt.subplot(233, sharex=ax, sharey=ax), plt.imshow(bordes, cmap='gray'), plt.title('Otsu'), plt.axis('off')
plt.subplot(234, sharex=ax, sharey=ax), plt.imshow(cerrada, cmap='gray'), plt.title('Clausura horizontal'), plt.axis('off')
plt.subplot(235, sharex=ax, sharey=ax), plt.imshow(limpia, cmap='gray'), plt.title('Apertura'), plt.axis('off')
plt.subplot(236, sharex=ax, sharey=ax), plt.imshow(img_cands, cmap='gray'), plt.title('Rojo: candidatos'), plt.axis('off')
plt.suptitle('Deteccion de candidatos para patente')
plt.show(block=False)

def segmentar_caracteres(recorte, escala=1, k_tophat=5, alinear=True, kernels_apertura=(3, 5)):
    """Busca caracteres (claros sobre fondo oscuro) dentro de un recorte.
    escala:            agranda el recorte antes de procesar (separa mejor caracteres pegados).
    alinear:           exige que los caracteres estén a la misma altura (útil para descartar ruido en el punto A).
    kernels_apertura:  se prueban de menor a mayor; se corta apenas se encuentran los 6 caracteres de la patente."""
    if escala != 1:
        recorte = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)  # resize

    k_th = cv2.getStructuringElement(cv2.MORPH_RECT, (k_tophat, k_tophat))
    tophat = cv2.morphologyEx(recorte, cv2.MORPH_TOPHAT, k_th)                          # resalta lo claro y chico
    _, binaria = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)     # Otsu

    H = recorte.shape[0]
    mejor, mejor_apertura = [], binaria
    for k in kernels_apertura:
        # Apertura: separa caracteres pegados entre sí o al marco.
        # Kernel chico primero: uno grande rompe los trazos finos de las placas chicas (ej: img12).
        k_o = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        apertura = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, k_o)               

        n, labels, stats, _ = cv2.connectedComponentsWithStats(apertura, 4, cv2.CV_32S)
        chars = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if REL_CARACTER[0] <= h/w <= REL_CARACTER[1] and 0.25*H <= h <= 0.8*H and area >= 10 * escala**2:
                chars.append((x, y, w, h))

        # NO ESTÁ EN LAS UNIDADES: agrupamiento de caracteres (altura parecida ±20%, y opcionalmente alineados).
        grupo_max = []
        for c in chars:
            grupo = [d for d in chars
                     if abs(d[3] - c[3]) <= 0.2*c[3]
                     and (not alinear or abs((d[1] + d[3]/2) - (c[1] + c[3]/2)) <= 0.3*c[3])]
            if len(grupo) > len(grupo_max):
                grupo_max = grupo

        if len(grupo_max) > len(mejor):
            mejor, mejor_apertura = grupo_max, apertura
        if len(mejor) == 6:                                                     # info_patentes.txt: 6 caracteres --> listo
            break

    mejor = sorted(mejor, key=lambda c: c[0])                                   # ordeno de izquierda a derecha
    return mejor, recorte, tophat, binaria, mejor_apertura

# Probamos en una patente seleccionada

## Patente 1
img = cv2.imread(ruta_input('img01.png'))
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cands, grad_x, bordes, cerrada, limpia = candidatos_patente(gris)

patente_1 = cands[3] # seleccionamos patente
x,y,w,h = patente_1

## Patente 3
img = cv2.imread(ruta_input('img03.png'))
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cands, grad_x, bordes, cerrada, limpia = candidatos_patente(gris)

patente_3 = cands[2] # seleccionamos patente
x,y,w,h = patente_3

## Visualizamos

chars, placa_esc, tophat, binaria, apertura = segmentar_caracteres(gris[y:y+h,x:x+w], escala=3, k_tophat=15, alinear=False)
placa_chars = cv2.cvtColor(placa_esc, cv2.COLOR_GRAY2RGB)
for (cx, cy, cw, ch) in chars:
    cv2.rectangle(placa_chars, (cx, cy), (cx+cw, cy+ch), (255, 0, 0), 2)

plt.figure()
ax = plt.subplot(231); plt.imshow(placa_esc, cmap='gray'), plt.title('Placa (x3)'), plt.axis('off')
plt.subplot(232, sharex=ax, sharey=ax), plt.imshow(tophat, cmap='gray'), plt.title('Top-hat'), plt.axis('off')
plt.subplot(233, sharex=ax, sharey=ax), plt.imshow(binaria, cmap='gray'), plt.title('Otsu'), plt.axis('off')
plt.subplot(234, sharex=ax, sharey=ax), plt.imshow(apertura, cmap='gray'), plt.title('Apertura'), plt.axis('off')
plt.subplot(235, sharex=ax, sharey=ax), plt.imshow(placa_chars), plt.title(f'Caracteres: {len(chars)}'), plt.axis('off')
plt.suptitle('Segmentación de caracteres')
plt.show(block=False)

def detectar_patente(gris):
    """Punto A (2): elige, entre los candidatos, el que tiene más caracteres alineados."""
    cands, *_ = candidatos_patente(gris)
    mejor_bbox, mejor_n = None, 0
    for (x, y, w, h) in cands:
        chars, *_ = segmentar_caracteres(gris[y:y+h, x:x+w], escala=3, k_tophat=15, alinear=True)
        if len(chars) == 6:
            return (x, y, w, h), cands
            
        if len(chars) > mejor_n:
            mejor_bbox, mejor_n = (x, y, w, h), len(chars)
    return mejor_bbox, cands

# Visualizamos
plt.figure()
for k in range(1, 13):
    img = cv2.imread(ruta_input(f'img{k:02d}.png'))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    (x, y, w, h), _ = detectar_patente(gris)
    plt.subplot(3, 4, k), plt.imshow(gris[y:y+h, x:x+w], cmap='gray'), plt.title(f"Patente {k:02d}")
plt.suptitle("Mejores candidatos")
plt.show(block=False)

# ---------------------------------------------------------------------------------
# --- PRUEBAS (BORRAR) ------------------------------------------
# ---------------------------------------------------------------------------------

# Imagen donde falla letra M
img = cv2.imread(ruta_input('img08.png'))
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
(x, y, w, h), _ = detectar_patente(gris)

chars, placa_esc, tophat, binaria, apertura = segmentar_caracteres(gris[y:y+h,x:x+w], escala=3, k_tophat=15, alinear=False)
placa_chars = cv2.cvtColor(placa_esc, cv2.COLOR_GRAY2RGB)
for (cx, cy, cw, ch) in chars:
    cv2.rectangle(placa_chars, (cx, cy), (cx+cw, cy+ch), (255, 0, 0), 2)

plt.figure()
ax = plt.subplot(231); plt.imshow(placa_esc, cmap='gray'), plt.title('Placa (x3)'), plt.axis('off')
plt.subplot(232, sharex=ax, sharey=ax), plt.imshow(tophat, cmap='gray'), plt.title('Top-hat'), plt.axis('off')
plt.subplot(233, sharex=ax, sharey=ax), plt.imshow(binaria, cmap='gray'), plt.title('Otsu'), plt.axis('off')
plt.subplot(234, sharex=ax, sharey=ax), plt.imshow(apertura, cmap='gray'), plt.title('Apertura'), plt.axis('off')
plt.subplot(235, sharex=ax, sharey=ax), plt.imshow(placa_chars), plt.title(f'Caracteres: {len(chars)}'), plt.axis('off')
plt.suptitle('Segmentación de caracteres')
plt.show(block=False)


# --- Etapas paso a paso para UNA imagen ------------------------------------------

img = cv2.imread(ruta_input('img01.png'))
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- Punto A ---
cands, grad_x, bordes, cerrada, limpia = candidatos_patente(gris)
bbox, _ = detectar_patente(gris)

img_cands = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
for (x, y, w, h) in cands:
    cv2.rectangle(img_cands, (x, y), (x+w, y+h), (255, 0, 0), 2)
x, y, w, h = bbox
cv2.rectangle(img_cands, (x, y), (x+w, y+h), (0, 255, 0), 3)

plt.figure()
ax = plt.subplot(231); plt.imshow(gris, cmap='gray'), plt.title('Gris'), plt.axis('off')
plt.subplot(232, sharex=ax, sharey=ax), plt.imshow(grad_x, cmap='gray'), plt.title('Sobel x'), plt.axis('off')
plt.subplot(233, sharex=ax, sharey=ax), plt.imshow(bordes, cmap='gray'), plt.title('Otsu'), plt.axis('off')
plt.subplot(234, sharex=ax, sharey=ax), plt.imshow(cerrada, cmap='gray'), plt.title('Clausura horizontal'), plt.axis('off')
plt.subplot(235, sharex=ax, sharey=ax), plt.imshow(limpia, cmap='gray'), plt.title('Apertura'), plt.axis('off')
plt.subplot(236, sharex=ax, sharey=ax), plt.imshow(img_cands), plt.title('Rojo: candidatos | Verde: patente'), plt.axis('off')
plt.suptitle('Punto A - Detección de la patente')
plt.show(block=False)

# --- Punto B ---
placa = gris[y:y+h, x:x+w]
chars, placa_esc, tophat, binaria, apertura = segmentar_caracteres(placa, escala=3, k_tophat=15, alinear=False)
placa_chars = cv2.cvtColor(placa_esc, cv2.COLOR_GRAY2RGB)
for (cx, cy, cw, ch) in chars:
    cv2.rectangle(placa_chars, (cx, cy), (cx+cw, cy+ch), (255, 0, 0), 2)

plt.figure()
ax = plt.subplot(231); plt.imshow(placa_esc, cmap='gray'), plt.title('Placa (x3)'), plt.axis('off')
plt.subplot(232, sharex=ax, sharey=ax), plt.imshow(tophat, cmap='gray'), plt.title('Top-hat'), plt.axis('off')
plt.subplot(233, sharex=ax, sharey=ax), plt.imshow(binaria, cmap='gray'), plt.title('Otsu'), plt.axis('off')
plt.subplot(234, sharex=ax, sharey=ax), plt.imshow(apertura, cmap='gray'), plt.title('Apertura'), plt.axis('off')
plt.subplot(235, sharex=ax, sharey=ax), plt.imshow(placa_chars), plt.title(f'Caracteres: {len(chars)}'), plt.axis('off')
plt.suptitle('Punto B - Segmentación de caracteres')
plt.show(block=False)

# --- Resultado sobre las 12 imágenes ---------------------------------------------

fig_a = plt.figure()
fig_b = plt.figure()
for k in range(1, 13):
    img = cv2.imread(ruta_input(f'img{k:02d}.png'))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Punto A ---
    bbox, _ = detectar_patente(gris)
    if bbox is None:
        print(f"img{k:02d}: no se encontró la patente")
        continue
    x, y, w, h = bbox
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cv2.rectangle(img_rgb, (x, y), (x+w, y+h), (0, 255, 0), 3)

    # --- Punto B ---
    chars, placa_esc, *_ = segmentar_caracteres(gris[y:y+h, x:x+w], escala=3, k_tophat=15, alinear=False)
    placa_chars = cv2.cvtColor(placa_esc, cv2.COLOR_GRAY2RGB)
    for (cx, cy, cw, ch) in chars:
        cv2.rectangle(placa_chars, (cx, cy), (cx+cw, cy+ch), (255, 0, 0), 2)

    print(f"img{k:02d}: patente en {bbox}  |  caracteres segmentados: {len(chars)}")

    plt.figure(fig_a.number)
    plt.subplot(3, 4, k), plt.imshow(img_rgb), plt.title(f"img{k:02d}"), plt.axis('off')
    plt.figure(fig_b.number)
    plt.subplot(3, 4, k), plt.imshow(placa_chars), plt.title(f"img{k:02d} ({len(chars)} car.)"), plt.axis('off')

plt.figure(fig_a.number), plt.suptitle('Punto A - Patentes detectadas')
plt.figure(fig_b.number), plt.suptitle('Punto B - Caracteres segmentados')
plt.show(block=False)

# ---------------------------------------------------------------------------------
# --- Guardamos imágenes resultantes en 'problema_2/output' ---------------------
# ---------------------------------------------------------------------------------

# Etapas paso a paso de UNA imagen (img01)
img = cv2.imread(ruta_input('img01.png'))
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cands, grad_x, bordes, cerrada, limpia = candidatos_patente(gris)
bbox, _ = detectar_patente(gris)
x, y, w, h = bbox

img_cands = img.copy()                                                          # BGR: se guarda directo con cv2
for (cx, cy, cw, ch) in cands:
    cv2.rectangle(img_cands, (cx, cy), (cx+cw, cy+ch), (0, 0, 255), 2)          
cv2.rectangle(img_cands, (x, y), (x+w, y+h), (0, 255, 0), 3)                    

chars, placa_esc, tophat, binaria, apertura = segmentar_caracteres(gris[y:y+h, x:x+w], escala=3, k_tophat=15, alinear=False)

cv2.imwrite(os.path.join(output_dir, "img01_A1_sobel_x.png"), grad_x)
cv2.imwrite(os.path.join(output_dir, "img01_A2_otsu.png"), bordes)
cv2.imwrite(os.path.join(output_dir, "img01_A3_clausura.png"), cerrada)
cv2.imwrite(os.path.join(output_dir, "img01_A4_apertura.png"), limpia)
cv2.imwrite(os.path.join(output_dir, "img01_A5_candidatos.png"), img_cands)
cv2.imwrite(os.path.join(output_dir, "img01_B1_tophat.png"), tophat)
cv2.imwrite(os.path.join(output_dir, "img01_B2_otsu.png"), binaria)
cv2.imwrite(os.path.join(output_dir, "img01_B3_apertura.png"), apertura)

# Resultado final de cada una de las 12 imágenes
for k in range(1, 13):
    img = cv2.imread(ruta_input(f'img{k:02d}.png'))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    bbox, _ = detectar_patente(gris)
    if bbox is None:
        print(f"img{k:02d}: no se encontró la patente, no se guarda")
        continue
    x, y, w, h = bbox

    # Punto A: patente detectada sobre la imagen original
    img_patente = img.copy()
    cv2.rectangle(img_patente, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.imwrite(os.path.join(output_dir, f"img{k:02d}_A_patente.png"), img_patente)

    # Punto B: caracteres segmentados sobre la placa (x3)
    chars, placa_esc, *_ = segmentar_caracteres(gris[y:y+h, x:x+w], escala=3, k_tophat=15, alinear=False)
    placa_chars = cv2.cvtColor(placa_esc, cv2.COLOR_GRAY2BGR)
    for (cx, cy, cw, ch) in chars:
        cv2.rectangle(placa_chars, (cx, cy), (cx+cw, cy+ch), (0, 0, 255), 2)    # rojo en BGR
    cv2.imwrite(os.path.join(output_dir, f"img{k:02d}_B_caracteres.png"), placa_chars)

# Figuras resumen de las 12 imágenes (las de matplotlib)
fig_a.savefig(os.path.join(output_dir, "resumen_A_patentes.png"), dpi=150, bbox_inches='tight')
fig_b.savefig(os.path.join(output_dir, "resumen_B_caracteres.png"), dpi=150, bbox_inches='tight')

print(f"\nImágenes guardadas en: {output_dir}")