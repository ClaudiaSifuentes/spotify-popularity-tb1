# Spotify Track Popularity – TB1 (Comprensión de los Datos)

**Curso:** Metodología para Data Science (UPC)  
**Entregable:** TB1 – Comprensión de los Datos  
**Fecha:** 2025-09-28

## Tema elegido
Predicción de la popularidad de canciones en Spotify usando atributos de audio y metadatos.

## Problema a resolver
Dado un conjunto de características de audio (e.g., `danceability`, `energy`, `valence`, `tempo`), 
¿podemos predecir si una canción será **popular** (popularidad ≥ 60) o **no popular** (popularidad < 60)?

## Miembros del grupo y roles
- **Claudia Letizia Sifuentes Mendieta** — Data Analyst (EDA, visualizaciones)
- **Mauricio Alberto Salas Pujay** — Data Engineer (adquisición/limpieza de datos, pipelines)
- **Ariana Vargas Revollé** — Data Scientist (modelado inicial, baseline y métricas)

> *Los roles son flexibles y podrán rotar en siguientes entregables.*

## Estructura de carpetas
```
.
├── data/                         # Dataset o enlace a la fuente (no versionar datos pesados)
├── figures/                      # Gráficos exportados del EDA
├── notebooks/
│   └── 01_eda_spotify.ipynb      # Notebook de exploración de datos (EDA)
├── reports/
│   └── TB1_Comprension_Datos.md  # Informe TB1 (plantilla actualizada)
├── src/
│   └── utils.py                  # Funciones auxiliares de EDA / limpieza
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset
- **Nombre / Fuente:** Spotify Tracks Dataset — Kaggle  
- **URL:** https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db  
- **Descripción breve:** ~114k canciones con >19 variables de audio/metadata incluido `popularity`.

> **Nota:** Coloca el/los CSV(s) dentro de `data/` o ajusta la ruta en el notebook. Por política del repo, los datos crudos no se versionan (ver `.gitignore`).

## Cómo replicar
```bash
# 1) Crear entorno e instalar dependencias
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

# 2) Abrir el notebook
jupyter notebook notebooks/01_eda_spotify.ipynb
```

## Objetivo de desempeño (baseline futuro)
Entrenar un clasificador que logre **Accuracy ≥ 0.75** (validación) y reportar también **F1-score**.

## Licencia
Uso académico.