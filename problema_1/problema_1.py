import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------------------------------
# --- Problema 1: Detección y clasificación de monedas y dados --------------------
# ---------------------------------------------------------------------------------

# --- Rutas de entrada y salida ---------------------------------------------------
if "__file__" in globals():
    base_dir = os.path.dirname(os.path.abspath(__file__))
else:
    base_dir = os.path.abspath("problema_1") if os.path.exists("problema_1") else os.getcwd()

input_dir = os.path.join(base_dir, "input")
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)

ruta_imagen = os.path.join(input_dir, "monedas.jpg")

# Funcion auxiliar
def imfillhole_v2(img):
    img_flood_fill = img.copy().astype("uint8")             # Genero la imagen de salida
    h, w = img.shape[:2]                                    # Genero una máscara necesaria para cv2.floodFill()
    mask = np.zeros((h+2, w+2), np.uint8)
    cv2.floodFill(img_flood_fill, mask, (0,0), 255)         # Relleno o inundo la imagen.
    img_flood_fill_inv = cv2.bitwise_not(img_flood_fill)    # Tomo el complemento de la imagen inundada --> Obtengo SOLO los huecos rellenos.
    img_fh = img | img_flood_fill_inv                       # La salida es un OR entre la imagen original y los huecos rellenos.
    return img_fh

# --- Punto A: Deteccion de objetos automatica -----------------------------------

def obtener_objetos(imagen:np.array):
    """
    Detecta automáticamente los objetos (monedas y dados) de la imagen.

    Pasos: escala de grises --> suavizado Gaussiano --> bordes con Canny --> dilatación
    (cierra los contornos) --> relleno de huecos --> apertura con un kernel grande
    (elimina restos del fondo) --> componentes conectadas.

    imagen: imagen original en BGR.

    Devuelve: n (cantidad de etiquetas, incluido el fondo), labels, stats y un
    diccionario 'etapas' con las imágenes intermedias para visualizar.
    """

    img_gris = cv2.cvtColor(imagen.copy(), cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(img_gris, (9,9), 0)
    bordes = cv2.Canny(blur, 0.1*255, 0.3*255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21,21))
    dilatada = cv2.dilate(bordes, k)
    rellena = imfillhole_v2(dilatada)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (131,131))
    apertura = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, k_open)    # saca restos chicos de fondo

    n, labels, stats, cent = cv2.connectedComponentsWithStats(apertura, 8, cv2.CV_32S)

    etapas = {
        "img": img_gris,
        "bordes": bordes,
        "rellena": rellena,
        "apertura": apertura
    }

    return n, labels, stats, etapas

# --- Resultados A ----------------------------------------------------------------

img = cv2.imread(ruta_imagen)
if img is None:
    raise FileNotFoundError(f"No se encontró la imagen en: {ruta_imagen}.\nVerifica que esté dentro de 'problema_1/input/'.")

n, labels, stats, etapas = obtener_objetos(img)

# Etapas detección de objetos
plt.figure()
ax = plt.subplot(221); plt.imshow(etapas["img"], cmap='gray'), plt.title(f"Imagen Original"), plt.axis('off')
plt.subplot(222, sharex=ax, sharey=ax); plt.imshow(etapas["bordes"], cmap='gray'), plt.title(f"ETAPA 1: Canny"), plt.axis('off')
plt.subplot(223, sharex=ax, sharey=ax); plt.imshow(etapas["rellena"], cmap='gray'), plt.title(f"ETAPA 2: Método 'imfillhole'"), plt.axis('off')
plt.subplot(224, sharex=ax, sharey=ax); plt.imshow(etapas["apertura"], cmap='gray'), plt.title(f"ETAPA 3: Apertura"), plt.axis('off')
plt.suptitle("Etapas detección de objetos")
plt.show(block=False)

# Bounding boxes sobre la imagen original
img_bb = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB)        # copia en RGB para dibujar y mostrar con matplotlib

for i in range(1, n):                                       # la etiqueta 0 es el fondo
    x, y, w, h, area = stats[i]
    cv2.rectangle(img_bb, (x, y), (x+w, y+h), color=(0,255,0), thickness=10)
    cv2.putText(img_bb, str(i), (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 3, (255,0,0), 8)
    print(f"Objeto {i} --> area: {area}")

plt.figure(), plt.imshow(img_bb), plt.title(f"Objetos detectados: {n-1}"), plt.show(block=False)

# --- Punto B: separamos dados y clasificamos monedas -----------------------------------
def separar_dado_moneda(n_labels: int, labels: np.array, stats: np.array):
    """
    Separa los dados de las monedas y agrupa las monedas por área.

    Cada moneda se suma al grupo cuya área media difiera menos del TOL (10%);
    si ningún grupo la acepta, arranca un grupo nuevo.

    Devuelve: lista de dados (etiqueta, bbox), lista de monedas (etiqueta, bbox, área)
    y la lista de grupos (áreas de las monedas de cada grupo).
    """

    FP_TH = 0.068       # Fp = A/P^2 --> círculo teórico 0.0796 | cuadrado teórico 0.0625
    TOL = 0.10          # tolerancia relativa para agrupar monedas por área (10%)

    dados = []          # cada dado:    {'etiqueta', 'bbox'}
    monedas = []        # cada moneda:  {'etiqueta', 'bbox', 'area', 'tipo'}
    grupos = []         # cada grupo:   lista de áreas de las monedas del grupo

    # separamos dados y agrupo monedas por área
    for i in range(1, n_labels):                            # i = etiqueta del objeto en 'labels'
        x, y, w, h, area = stats[i]
        obj = (labels == i).astype(np.uint8)
        
        cnts, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        A = cv2.contourArea(cnts[0])
        P = cv2.arcLength(cnts[0], True)             # perimetro
        fp = A / P**2                                # factor de forma
        print(f"Objeto {i:2d} --> area: {A:8.0f}  perimetro: {P:6.0f}  Fp: {fp:.4f}")

        if fp < FP_TH:                               # --- Dado (más cerca de 0.0625) ---
            dados.append({'etiqueta': i, 'bbox': (x, y, w, h)})     # <-- guardo la etiqueta
            continue

        for grupo in grupos:                         # --- Moneda: busco un grupo con área parecida ---
            area_media = np.mean(grupo)
            if abs(A - area_media) / area_media <= TOL:
                grupo.append(A)
                break
        else:                                        # ningún grupo la aceptó --> grupo nuevo
            grupos.append([A])
        monedas.append({'etiqueta': i, 'bbox': (x, y, w, h), 'area': A})

    return dados, monedas, grupos

# --- Nombramos los grupos: ordenados de menor a mayor área --------------------------
def clasificar_monedas(grupos: list,monedas: list):
    """
    Asigna un tipo a cada moneda y cuenta cuántas hay de cada uno.

    Ordena los grupos por área media (de menor a mayor) y los nombra
    10 centavos, 1 peso y 50 centavos.

    Devuelve: conteo por tipo de moneda y el diccionario de colores para dibujar.
    """
    grupos.sort(key=np.mean)
    nombres = ['10 centavos', '1 peso', '50 centavos']
    colores = {'10 centavos': (0, 255, 0), '1 peso': (0, 0, 255), '50 centavos': (255, 255, 0)}

    print(f"\nGrupos encontrados: {len(grupos)}")
    for k, grupo in enumerate(grupos):
        print(f"Grupo {k+1}: {len(grupo)} monedas  |  area media: {np.mean(grupo):.0f}  ({min(grupo):.0f} - {max(grupo):.0f})")
    if len(grupos) != len(nombres):
        print(f"ATENCION: se esperaban {len(nombres)} grupos y se encontraron {len(grupos)}. Revisar TOL.")

    # asignamos cada moneda al grupo de área media más cercana
    conteo = {nombre: 0 for nombre in nombres}
    for moneda in monedas:
        k = np.argmin([abs(moneda['area'] - np.mean(g)) for g in grupos])
        moneda['tipo'] = nombres[k]
        conteo[moneda['tipo']] += 1

    return conteo, colores

# --- Resultados B ----------------------------------------------------------------
img = cv2.imread(ruta_imagen)
n, labels, stats, _ = obtener_objetos(img)

dados, monedas, grupos = separar_dado_moneda(n,labels,stats)
conteo, colores = clasificar_monedas(grupos, monedas)

# Resumen
print(f"\nDados: {len(dados)}")
for tipo, cant in conteo.items():
    print(f"{tipo}: {cant}")
print(f"Total monedas: {sum(conteo.values())}")

# Visualizamos dados y tipos de monedas segmentadas.
img_clasif = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
for moneda in monedas:
    x, y, w, h = moneda['bbox']
    color = colores[moneda['tipo']]
    cv2.rectangle(img_clasif, (x, y), (x+w, y+h), color, 10)
    cv2.putText(img_clasif, moneda['tipo'], (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 6)
for dado in dados:
    x, y, w, h = dado['bbox']
    cv2.rectangle(img_clasif, (x, y), (x+w, y+h), (255, 0, 0), 10)
    cv2.putText(img_clasif, 'dado', (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)

plt.figure(), plt.imshow(img_clasif), plt.title("Clasificación de monedas y dados"), plt.show(block=False)


# --- Punto C: valor de la cara superior de cada dado -----------------------------
def analisis_dado(img: np.array, dados: list[dict]):
    """
    Determina el valor de la cara superior de cada dado.
    
    Muestra las etapas de cada dado y guarda el resultado en dado['valor'].
    
    Devuelve: la lista de dados con su valor y la imagen RGB con los dados marcados.
    """

    FP_PUNTO = 0.06     # Fp = A/P^2: punto visto de frente ~0.071 | punto lateral (elipse/raya) < 0.05
    AREA_MIN = 200      # descartamos manchitas de ruido

    k_borde = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_ruido = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    img_dados = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB)   # imagen de salida final
    img_gris = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2GRAY)   # imagen escala de grises para trabajar

    for d, dado in enumerate(dados):
        i = dado['etiqueta']                                         # etiqueta guardada en el punto B
        x, y, w, h = dado['bbox']

        recorte = img_gris[y:y+h, x:x+w]                             # recortamos el dado
        mascara = (labels[y:y+h, x:x+w] == i).astype(np.uint8)       # solo los píxeles de ESTE dado (sin mesa)
        mascara = cv2.erode(mascara, k_borde).astype(bool)           # nos alejamos del borde (sombra/mesa)
        recorte_blur = cv2.GaussianBlur(recorte, (9, 9), 0)

        # Umbral de Otsu calculado con los píxeles del dado: separa puntos negros del fondo blanco
        T, _ = cv2.threshold(recorte_blur[mascara], 0, 255, cv2.THRESH_OTSU)
        puntos = np.uint8((recorte_blur < T) & mascara) * 255
        puntos = cv2.morphologyEx(puntos, cv2.MORPH_OPEN, k_ruido)   # sacamos ruido
        puntos = imfillhole_v2(puntos)                               # rellenamos los brillos dentro de cada punto


        # Nos quedamos con los puntos circulares (cara superior)
        cnts, _ = cv2.findContours(puntos, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        recorte_rgb = cv2.cvtColor(recorte, cv2.COLOR_GRAY2RGB)
        valor = 0
        for cnt in cnts:
            A = cv2.contourArea(cnt)
            P = cv2.arcLength(cnt, True)
            if A < AREA_MIN:
                continue
            fp = A / P**2
            es_superior = fp > FP_PUNTO
            print(f"Dado {d+1} - mancha: area {A:6.0f}  Fp {fp:.4f}  --> {'cara superior' if es_superior else 'lateral'}")
            cv2.drawContours(recorte_rgb, [cnt], -1, (0, 255, 0) if es_superior else (255, 0, 0), 3)
            if es_superior:
                valor += 1

        dado['valor'] = valor                                        # guardamos el resultado en el mismo dado
        print(f"Dado {d+1} (etiqueta {i}): umbral Otsu = {T:.0f}  -->  valor = {valor}\n")

        # Etapas de este dado
        plt.figure()
        ax = plt.subplot(221); plt.imshow(recorte, cmap='gray'), plt.title(f"Dado {d+1}"), plt.axis('off')
        plt.subplot(222, sharex=ax, sharey=ax); plt.imshow(mascara, cmap='gray'), plt.title(f"Máscara"), plt.axis('off')
        plt.subplot(223, sharex=ax, sharey=ax); plt.imshow(puntos, cmap='gray'), plt.title(f"Otsu (T={T:.0f}) + relleno"), plt.axis('off')
        plt.subplot(224, sharex=ax, sharey=ax); plt.imshow(recorte_rgb), plt.title(f"Verde: superior | Rojo: lateral --> {valor}"), plt.axis('off')
        plt.suptitle("Etapas de Análisis dado")
        plt.show(block=False)

        cv2.rectangle(img_dados, (x, y), (x+w, y+h), (255, 0, 0), 10)
        cv2.putText(img_dados, f"Dado: {valor}", (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)

    return dados, img_dados

# --- Resultados C ----------------------------------------------------------------
img = cv2.imread(ruta_imagen)
n, labels, stats, _ = obtener_objetos(img)
dados, monedas, grupos = separar_dado_moneda(n,labels,stats)

dados, img_dados = analisis_dado(img, dados)

valores = [dado['valor'] for dado in dados]
print(f"Valores de los dados: {valores}")
plt.figure(), plt.imshow(img_dados), plt.title("Valor de la cara superior de cada dado"), plt.show(block=False)

# ---------------------------------------------------------------------------------
# --- Guardamos imágenes resultantes en 'problema_1/output' -----------------------
# ---------------------------------------------------------------------------------

# Punto A: etapas de detección (escala de grises, se guardan directo)
cv2.imwrite(os.path.join(output_dir, "A_imagen_gris.png"), etapas["img"])
cv2.imwrite(os.path.join(output_dir, "A_etapa1_canny.png"), etapas["bordes"])
cv2.imwrite(os.path.join(output_dir, "A_etapa2_rellena.png"), etapas["rellena"])
cv2.imwrite(os.path.join(output_dir, "A_etapa3_apertura.png"), etapas["apertura"])

# Imágenes en RGB (matplotlib) --> se convierten a BGR para cv2.imwrite
cv2.imwrite(os.path.join(output_dir, "A_objetos_detectados.png"), cv2.cvtColor(img_bb, cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_dir, "B_clasificacion_monedas_dados.png"), cv2.cvtColor(img_clasif, cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_dir, "C_valor_dados.png"), cv2.cvtColor(img_dados, cv2.COLOR_RGB2BGR))

print(f"\nImágenes guardadas en: {output_dir}")