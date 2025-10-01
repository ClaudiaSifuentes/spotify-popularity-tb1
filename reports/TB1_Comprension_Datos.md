# TB1 – Comprensión de los Datos (Informe Actualizado)

## Enlace de repositorio
- **GitHub (pendiente de subir):** https://github.com/<TU_USUARIO>/spotify-popularity-tb1
- **Backup (ZIP de entrega):** (adjuntar archivo .zip enviado)

## Asignación de roles y tareas
- **Data Analyst:** EDA, calidad de datos, visualizaciones explicativas.
- **Data Engineer:** Ingesta, estandarización de esquemas, control de duplicados, versionado de datos.
- **Data Scientist:** Definición de etiqueta binaria, particionado, baseline y métricas (Accuracy, F1).

## EDA — Hallazgos y visualizaciones (ejemplos/guía)
1) **Distribución de Popularidad**  
   - *Insight:* identificar sesgo de clase (e.g., mayoría de canciones con popularidad < 60).
2) **Relación `danceability` vs `popularity`** (scatter)  
   - *Insight:* asociación positiva moderada; segmentos de alta bailabilidad tienden a mayor popularidad.
3) **Correlación de variables numéricas** (matriz de correlación)  
   - *Insight:* `energy` y `loudness` correlacionan alto; `acousticness` correlaciona negativo con `energy`.

> *Las figuras exportadas deben guardarse en `figures/` con nombres autoexplicativos.*

## Calidad de datos
- **Valores faltantes:** reportar % por columna; decidir imputación (media/mediana/moda) o eliminación si el faltante es alto.
- **Duplicados:** eliminar duplicados exactos (ver `src/utils.drop_strict_duplicates`); resolver duplicados por `track_id` reteniendo el registro más reciente/completo.
- **Outliers:** detectar con regla IQR; revisar si son plausibles (e.g., `tempo`, `duration_ms`). Winsorización o recorte según justificación.

## Adecuación de datos al problema y limitaciones
- **Adecuación:** Las features de audio de Spotify son pertinentes para aproximar popularidad.
- **Limitaciones:**  
  1) Popularidad es dependiente del **tiempo** (tendencias) pero el dataset no incorpora una dimensión temporal clara.  
  2) No se incluyen **factores externos** (marketing, virality, playlists editoriales) que explican mucha varianza.  

## Próximos pasos
- Ingeniería de características (bucketización de `tempo`, binarización de `explicit`, one-hot de `key`, `mode`).  
- Particionado temporal si hay marcas de tiempo.  
- Baseline (Regresión Logística) y modelos de ensamble (Random Forest, Gradient Boosting).