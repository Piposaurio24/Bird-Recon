# Chile Bird ID

*[Read in English](README.md)*

[![tests](https://github.com/Piposaurio24/Bird-Recon/actions/workflows/tests.yml/badge.svg)](https://github.com/Piposaurio24/Bird-Recon/actions/workflows/tests.yml)

Sube una foto de un ave vista en Chile y obtén la especie, su nombre en Chile, su estado de conservación, un dato breve y su canto. La app está en español e inglés: sigue el idioma del navegador y tiene un selector arriba.

**Pruébala: [piposaurio24-chile-bird-id.static.hf.space](https://piposaurio24-chile-bird-id.static.hf.space)** (gratis, sin registrarse). Los modelos corren en tu navegador, así que la foto nunca sale de tu dispositivo. La primera visita descarga 107 MB de modelos; después cada foto toma cerca de 1,5 s en un notebook.

![La app identificando un carpintero negro medio oculto entre ramas, agregando región y mes, y cambiando a español](docs/demo.gif)

<sub>Foto de la demo: (c) Jorge Herreros de Lartundo, CC BY, vía iNaturalist (una foto del conjunto de prueba que el modelo nunca vio al entrenar). Foto de referencia y canto en la app: contribuyentes de iNaturalist, acreditados en la app.</sub>

El proyecto cubre el flujo completo de aprendizaje automático: recolección de datos desde iNaturalist, una división sin filtraciones, aprendizaje por transferencia, un detector antes del clasificador, una evaluación honesta en un conjunto de prueba reservado y una demo que se puede usar.

## Resultados

Todos los modelos se evalúan una sola vez, sobre las mismas **4.362 fotos de prueba de 3.373 avistamientos** que nunca vieron. Los ajustes, como el peso de región y mes, la regularización de la sonda, la mejor época del ajuste fino y la mezcla WiSE-FT, se eligen con el conjunto de validación.

| Modelo | Entrada | Top-1 | Top-5 | Top-1 + región y mes |
|---|---|---|---|---|
| BioCLIP zero-shot (sin entrenar) | foto completa | 73,6% | 89,2% | 76,6% |
| BioCLIP zero-shot (sin entrenar) | recortada al ave | 78,6% | 91,1% | 80,8% |
| EfficientNet-B0, ajuste fino | foto completa | 77,7% | 90,4% | 79,4% |
| EfficientNet-B0, ajuste fino | recortada al ave | 83,5% | 92,3% | 84,8% |
| BioCLIP + sonda lineal | foto completa | 84,3% | 95,2% | 85,9% |
| BioCLIP + sonda lineal | recortada al ave | 86,9% | 95,4% | 88,5% |
| **BioCLIP, ajuste fino completo** | **recortada al ave** | **90,7%** | **96,3%** | **91,7%** |

Top-1 es el porcentaje de fotos en que la primera respuesta es la correcta; top-5, en que la especie correcta está entre las cinco primeras. La demo usa la última fila. La ganancia del ajuste fino es real: un bootstrap que remuestrea avistamientos completos la sitúa entre +3,0 y +4,7 puntos (intervalo del 95%), y el top-1 final entre 89,7% y 91,7%.

**Lo que aprendí**

- **Elegir el modelo preentrenado fue lo que más importó.** Una regresión logística sobre las características congeladas de [BioCLIP](https://imageomics.github.io/bioclip/) supera por 7 puntos al ajuste fino completo de una EfficientNet de ImageNet. La sonda se ajusta en 5 segundos tras una pasada de BioCLIP por las fotos, frente a 30 minutos de ajuste fino en GPU. BioCLIP vio 10 millones de imágenes de seres vivos; ImageNet tiene apenas unas decenas de clases de aves.
- **Luego, ajustarlo con cuidado.** Entrenar todos los pesos de BioCLIP suma otros 3,8 puntos (86,9% → 90,7%), sobre todo en especies parecidas: peuco 74% → 89%, cometocino de Gay 62% → 76%. La receta protege lo que BioCLIP ya sabe: partir de la sonda lineal (LP-FT), dar tasas de aprendizaje menores a las capas bajas y probar en validación una mezcla con los pesos originales (WiSE-FT; aquí ganó el modelo sin mezclar). Las 8 épocas toman unos 45 minutos en una RTX 4050 de notebook. Mejoraron 58 especies y empeoraron 7: seis por una sola foto de prueba, y el cometocino patagónico por 10 puntos, mientras su doble, el cometocino de Gay, ganó 14.
- **Que la confianza sea honesta.** El suavizado de etiquetas dejó al modelo demasiado modesto: cuando decía 70%, acertaba más seguido que eso. Dividir sus puntajes por una temperatura de 0,77, ajustada en validación, baja el error de calibración (ECE) de 9,3% a 1,2% en prueba sin cambiar ninguna respuesta. La app avisa "No estoy seguro" bajo 40% de confianza: eso marca el 3,9% de las fotos de prueba, y solo un cuarto de esas primeras respuestas es correcta. En el otro 96% acierta el 93,4% de las veces. Promediar cada foto con su imagen espejo sumó apenas 0,25 puntos en validación, así que no vale el doble de tiempo de CPU.
- **Primero encontrar el ave.** Las fotos de ciencia ciudadana muchas veces muestran un punto en el cielo o una gaviota lejos en el mar. Un Faster R-CNN preentrenado en COCO encuentra un ave en el 94% de las fotos; recortar a ella suma de 2,6 a 5,8 puntos a todos los modelos. Pero en CPU el detector se llevaba la mayor parte de los 8 segundos de la app. Un detector MobileNet es 11 veces más rápido pero cuesta 2 puntos; usarlo primero y llamar al detector grande solo cuando MobileNet duda cuesta 0,16 puntos en prueba, una diferencia dentro del ruido (intervalo del 95%: −0,55 a +0,25), en una quinta parte del tiempo.
- **Dónde y cuándo ayuda un poco.** Un prior simple, p(especie | franja de latitud, estación), suma de 1 a 3 puntos. Por sí solo acierta apenas el 5,8%, pero desempata especies parecidas.
- **Los errores que quedan son sobre todo casos difíciles**: pares que también confunden los observadores de aves (cometocino patagónico vs. de Gay, tordo vs. mirlo, los aguiluchos y peucos grandes), más fotos sin una vista útil del ave (una pluma, huellas, una foto a través de binoculares). Son evidencia válida en iNaturalist, pero injustas para un clasificador.
- **Revisar los datos, no solo el código.** 13 fotos estaban asociadas a más de un avistamiento en iNaturalist, a veces de especies distintas, y 6 quedaron en dos conjuntos a la vez. Ahora se descartan, y un test verifica la división.

- **La versión para el navegador mantiene la precisión.** Exportados a ONNX con pesos de 8 bits, los tres modelos bajan de 598 MB a 151 MB, y la página acierta el 90,5% en el conjunto de prueba, lo mismo que la app en Python (90,5%). En 1.000 fotos de validación, los pesos de 8 bits corrigieron 4 respuestas y equivocaron 2, comparados con la precisión completa. Imitar exactamente en JavaScript el redimensionado de imágenes de Pillow hace que la página responda lo mismo que Python (40 de 40 revisadas).

Las métricas de cada experimento, la precisión por especie, las matrices de confusión y las curvas de entrenamiento están en [results/](results/), y los resúmenes en PDF en [reports/](reports/).

## Cómo funciona

1. **Datos.** Las 75 especies de aves con más observaciones de grado investigación en iNaturalist en Chile, hasta 300 observaciones cada una y hasta 2 fotos Creative Commons por observación: 29.046 fotos en total. Cada foto conserva su licencia y su crédito.
2. **Dividir por observación, no por imagen.** Dos fotos de una misma observación suelen ser la misma ave con la misma luz. Cada observación va completa a entrenamiento, validación o prueba (70 / 15 / 15 por especie).
3. **Detectar.** Faster R-CNN (ResNet-50 FPN v2, COCO) encuentra la caja de "ave" más confiable. En la app corre primero un Faster R-CNN MobileNet-v3, más liviano, y el ResNet-50 solo cuando MobileNet está menos de 70% seguro de haber encontrado un ave. El recorte es un cuadrado alrededor de la caja con un margen del 25%, para conservar algo de contexto. Si no encuentra ave, se usa la foto completa.
4. **Clasificar.** El codificador de imágenes de BioCLIP (ViT-B/16) convierte el recorte en un vector de 512 números, y una capa lineal lo lleva a las 75 especies. La capa parte como una regresión logística ajustada sobre los vectores congelados; luego codificador y capa se ajustan juntos con los 20.353 recortes de entrenamiento (AdamW, tasa de aprendizaje decreciente por capa 0,75, calendario coseno, suavizado de etiquetas, 8 épocas; la mejor se elige en validación).
5. **Dónde y cuándo.** Chile mide 4.300 km de largo y 180 km de ancho, así que la latitud resume la mayor parte de su geografía. Los conteos de observaciones de entrenamiento por franja de 3° de latitud y estación dan p(especie | lugar, estación), que se suma a las log-probabilidades del clasificador con un peso elegido en validación.
6. **Demo.** La app en línea es una página web estática: [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) corre los mismos tres modelos en el dispositivo de quien la visita, así que el hosting es gratis y la foto nunca se sube. Entrega las 5 especies más probables, el nombre en Chile, el estado de conservación (UICN y el de Chile), un dato breve, una foto de referencia y una grabación, y muestra el recorte que miró. Región y mes son opcionales; si la foto trae GPS y fecha, se leen de ella. En Edge, en un notebook, toma cerca de 1,5 s por foto, tras una descarga única de 107 MB (el detector lento, 44 MB más, se descarga la primera vez que se necesita). La versión en Gradio de `app/` hace lo mismo en Python: con 2 núcleos de CPU toma cerca de 1 s en la mayoría de las fotos y 7 s en más o menos el cuarto que necesita el detector lento (1,6 s en promedio, antes 8 s).

## Repositorio

```
src/
  paths.py                    rutas compartidas (las imágenes pueden estar fuera del repo)
  data/pick_species.py        1. elegir especies
  data/download_photos.py     2. descargar fotos + manifiesto (reanudable)
  data/make_splits.py         3. entrenamiento / validación / prueba por observación
  data/build_species_info.py  4. nombres, estado, datos, cantos (español e inglés)
  data/avesdechile_links.py      enlazar cada especie a su página en avesdechile.cl
  data/mapuche_candidates.py     nombres en mapudungun citados en Wikipedia en español, para revisar
  data/detect_birds.py        5. cajas de ave para cada foto
  model/birdcrop.py              detector + recorte, compartido con la app
  model/bioclip_baselines.py  6. BioCLIP zero-shot y sonda lineal
  model/finetune_bioclip.py   6. ajuste fino completo de BioCLIP (el modelo de la demo)
  model/train.py              6. ajuste fino de un modelo timm (EfficientNet-B0)
  model/evaluate.py           7. métricas de prueba, ablación del prior, matriz de confusión
  model/analyze_final.py      7. intervalos de confianza, calibración, prueba de espejo
  model/prior.py                 el prior de lugar + estación
  model/detector_speed.py        detectores más rápidos para la app en CPU (MobileNet primero, ResNet-50 de respaldo)
  export_app.py               8. copiar un experimento a app/
  deploy_space.py             9. subir app/ a un Space de Hugging Face (Gradio; requiere un Space pagado)
  web/export_onnx.py         10. exportar los tres modelos a ONNX (pesos fp16 u 8 bits)
  web/export_data.py         10. datos de especies, prior y textos para la página web
  web/make_check_data.py         listas de fotos y salidas de referencia de Python para las pruebas
  web/deploy_web.py          11. subir web/ a un Space estático de Hugging Face (gratis)
app/                          la app en Gradio (autocontenida; i18n.py tiene los textos en español e inglés)
web/                          la app en línea para el navegador (index.html, app.js, pipeline.js)
web/check/accuracy.mjs        corre el pipeline del navegador en Node sobre un conjunto completo
results/                      métricas de cada experimento
reports/                      resúmenes en PDF y los scripts que los generan
tests/                        tests de división, prior, recorte, detector, ajuste fino y calibración (corren en cada push)
tools/serve_web.py            sirve web/ localmente con los encabezados que la página necesita
tools/check_web.py            abre la página en Edge e identifica 27 fotos
tools/record_demo.py          graba docs/demo.gif desde la página en línea
```

## Reproducir

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash en Windows (PowerShell: .venv\Scripts\activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132

export BIRD_IMAGES_DIR=C:/bird-images   # ~2 GB de imágenes, fuera del repo

python src/data/pick_species.py --top 75
python src/data/download_photos.py --images-dir "$BIRD_IMAGES_DIR"   # ~1 hora
python src/data/make_splits.py
python src/data/build_species_info.py
python src/data/avesdechile_links.py
python src/data/detect_birds.py                    # ~45 min en una RTX 4050
python src/model/bioclip_baselines.py --crop       # zero-shot + sonda lineal
python src/model/finetune_bioclip.py --crop        # el modelo de la demo, ~45 min en una RTX 4050
python src/model/analyze_final.py                  # intervalos bootstrap, temperatura para la app
python src/model/train.py --name effnet_b0_crop --crop && python src/model/evaluate.py --name effnet_b0_crop
python src/model/detector_speed.py --split val     # detectores más rápidos (ver el docstring)
python src/export_app.py --name bioclip_ft_crop
python app/app.py                                  # http://127.0.0.1:7860
python src/deploy_space.py                         # requiere un token de Hugging Face (hf auth login)

python src/web/export_onnx.py --weights int8 --out web/models
python src/web/export_data.py
cd web/check && npm ci && cd ../..
python src/web/make_check_data.py --split val
node web/check/accuracy.mjs web/models runs/web/val_photos.json --reference runs/web/val_reference.json
python tools/serve_web.py 8765 & python tools/check_web.py --url http://localhost:8765
python src/web/deploy_web.py                       # un Space estático gratis

pytest -q
```

`data/processed/splits.csv` está en el repositorio, así que la misma división se puede reutilizar sin volver a descargar los metadatos. Ojo: `pick_species.py` lee los conteos actuales de iNaturalist y podría elegir una lista algo distinta.

## Limitaciones

Ver la [ficha del modelo](MODEL_CARD.md) (en inglés). En resumen: el modelo conoce solo 75 especies comunes y nombrará una de ellas aunque le muestren otra cosa; las fotos de iNaturalist sobrerrepresentan la zona central de Chile (43% de los avistamientos, frente a 6% del Norte Grande) y las aves fáciles de fotografiar; y la precisión es más baja para los aguiluchos y peucos grandes vistos a contraluz.

## Créditos y licencias

El código se publica bajo la [licencia MIT](LICENSE). Eso cubre solo el código: las fotos, grabaciones y textos de Wikipedia mantienen sus propias licencias (abajo), y el modelo entrenado aprendió de fotos mayormente CC BY-NC, así que sus pesos deben usarse sin fines comerciales.

Las fotos y grabaciones son de contribuyentes de [iNaturalist](https://www.inaturalist.org) bajo licencias Creative Commons, acreditadas por foto en `data/processed/splits.csv` y en la app. La mayoría son CC BY-NC, por lo que este proyecto no es comercial. Los resúmenes de especies vienen de Wikipedia (CC BY-SA): la Wikipedia en español para la vista en español y la en inglés para la otra. Cada especie además enlaza a su página en [avesdechile.cl](https://www.avesdechile.cl/), la guía de aves de Chile de Juan Tassara; los textos y fotos de ese sitio no tienen licencia abierta, por eso la app enlaza en vez de copiar. BioCLIP: Stevens et al., *BioCLIP: A Vision Foundation Model for the Tree of Life*, CVPR 2024 (licencia MIT).
