# Trabajo Práctico N°2 - Procesamiento de Imágenes I

Repositorio con las resoluciones del segundo trabajo práctico de la materia Procesamiento de Imágenes I (IA 4.4) de la Tecnicatura Universitaria en Inteligencia Artificial (FCEIA - UNR).

El trabajo se divide en dos problemas principales:
1. **Detección y clasificación de monedas y dados:** Algoritmo que segmenta automáticamente las monedas y los dados de la imagen `monedas.jpg` mediante análisis morfológico. Luego separa dados de monedas por su factor de forma (A/P²), clasifica las monedas por área (10 centavos, 50 centavos y 1 peso) con su conteo, y determina el valor de la cara superior de cada dado contando sus puntos con umbralado de Otsu y factor de forma.
2. **Detección de patentes:** Algoritmo que, sobre las doce imágenes de vehículos (`img01.png` a `img12.png`), detecta y segmenta automáticamente la placa patente buscando zonas con alta concentración de bordes verticales (Sobel en x, Otsu y operaciones morfológicas) y eligiendo el candidato con más caracteres. Luego segmenta los caracteres de la placa mediante top-hat, umbralado de Otsu, apertura y componentes conectadas, filtrando por relación de aspecto y altura.

## Requisitos e Instalación

La versión de Python requerida es **>3.15**. Los paquetes necesarios para ejecutar los scripts se encuentran listados en el archivo `requirements.txt`:

*   `matplotlib==3.11.1`
*   `numpy==2.5.2`
*   `opencv-contrib-python==5.0.0.93`

Se recomienda crear un entorno virtual antes de instalar las dependencias:

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno (Windows)
.\venv\Scripts\activate
# Activar entorno (Linux/Mac)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```
## Uso y Ejecución de Programas
Las resoluciones están organizadas en carpetas separadas para cada problema, conteniendo sus propios scripts (problema_1.py y problema_2.py) junto con sus respectivas subcarpetas de entrada y salida (input/ y output/).

Estructura general de los directorios:

```bash
  problema_1/
    input/
      monedas.jpg
    output/
    problema_1.py
  problema_2/
    input/
      img01.png ... img12.png
    output/
    problema_2.py
```
Para ejecutar las resoluciones, ubicarse en la carpeta del problema elegido y correr el script correspondiente:

```bash
# Para ejecutar el Problema 1
cd problema_1
python problema_1.py

# Para ejecutar el Problema 2
cd problema_2
python problema_2.py
```

> Nota: Ambos scripts despliegan ventanas de Matplotlib con cada etapa del procesamiento e informan los resultados por terminal (áreas, factores de forma, conteo de monedas y valor de los dados en el Problema 1; ubicación de la patente y cantidad de caracteres segmentados en el Problema 2). Las imágenes resultantes se guardan en la carpeta `output/` de cada problema, que se crea automáticamente al ejecutar el script y no se sube al repositorio.

Los enunciados detallados se encuentran en el archivo TUIA_PDI_TP2_2026_C2.pdf dentro de la raíz del directorio.

### Integrantes:

* Arias, Federico
* Bousoño, Guillermina
* Gimenez, Valentin
