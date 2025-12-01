import sys

try:
    from flask import Flask, request, jsonify, render_template_string
except ImportError:
    print(" Missing dependency: flask. Install with: pip install flask")
    sys.exit(1)

try:
    from flask_cors import CORS
except ImportError:
    print(" Missing dependency: flask-cors. Install with: pip install flask-cors")
    sys.exit(1)
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import json

app = Flask(__name__)
CORS(app)  # Permitir requests desde HTML local

# Configuración
MODELS_PATH = Path('./models')
MODEL_FILE = 'logistic_regression.pkl'  # Usar modelo disponible
SCALER_FILE = 'scaler.pkl'
FEATURES_FILE = 'feature_names.pkl'

# Variables globales
model = None
scaler = None
feature_names = None

def load_model():
    """Cargar modelo entrenado, scaler y feature names"""
    global model, scaler, feature_names
    
    try:
        # Cargar modelo
        model_path = MODELS_PATH / MODEL_FILE
        model = joblib.load(model_path)
        print(f"✅ Modelo cargado: {model_path}")
        
        # Cargar scaler
        scaler_path = MODELS_PATH / SCALER_FILE
        scaler = joblib.load(scaler_path)
        print(f"✅ Scaler cargado: {scaler_path}")
        
        # Cargar feature names
        features_path = MODELS_PATH / FEATURES_FILE
        feature_names = joblib.load(features_path)
        print(f"✅ Features cargadas: {len(feature_names)} características")
        
        return True
    except FileNotFoundError as e:
        print(f" Error: {e}")
        print(" Ejecuta primero el notebook para entrenar el modelo")
        return False
    except Exception as e:
        print(f" Error inesperado: {e}")
        return False

@app.route('/')
def home():
    """Página principal con información de la API"""
    return jsonify({
        "message": " Spotify Popularity Prediction API",
        "status": "active",
        "endpoints": {
            "/predict": "POST - Predecir popularidad de canción",
            "/features": "GET - Obtener lista de features requeridas",
            "/health": "GET - Estado de la API"
        },
        "example": {
            "url": "/predict",
            "method": "POST",
            "body": {
                "danceability": 0.735,
                "energy": 0.578,
                "loudness": -11.840,
                "speechiness": 0.0461,
                "acousticness": 0.514,
                "instrumentalness": 0.0,
                "liveness": 0.127,
                "valence": 0.624,
                "tempo": 98.002,
                "duration_ms": 205200
            }
        }
    })

@app.route('/features', methods=['GET'])
def get_features():
    """Obtener lista de features requeridas"""
    if feature_names is None:
        return jsonify({"error": "Modelo no cargado"}), 500
    
    # Features básicas que necesita el usuario
    basic_features = [
        'danceability', 'energy', 'loudness', 'speechiness',
        'acousticness', 'instrumentalness', 'liveness', 'valence',
        'tempo', 'duration_ms'
    ]
    
    return jsonify({
        "basic_features": basic_features,
        "all_features": feature_names,
        "total_features": len(feature_names)
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predecir popularidad de una canción"""
    try:
        # Verificar que el modelo esté cargado
        if model is None or scaler is None:
            return jsonify({"error": "Modelo no disponible"}), 500
        
        # Obtener datos del request
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No se enviaron datos"}), 400
        
        # Features básicas requeridas
        required_features = [
            'danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness', 'valence',
            'tempo', 'duration_ms'
        ]
        
        # Validar que estén todas las features
        missing = [f for f in required_features if f not in data]
        if missing:
            return jsonify({
                "error": f"Features faltantes: {missing}",
                "required": required_features
            }), 400
        
        # Extraer valores en el orden correcto
        basic_values = [float(data[f]) for f in required_features]
        
        # Crear features engineered (como en el notebook)
        energy_dance = basic_values[1] * basic_values[0]  # energy * danceability
        positivity = (basic_values[7] + basic_values[6]) / 2  # (valence + liveness) / 2
        acoustic_index = basic_values[4] - basic_values[3]  # acousticness - speechiness
        loudness_energy = basic_values[2] / (basic_values[1] + 0.1)  # loudness / energy
        duration_min = basic_values[9] / 60000  # duration_ms / 60000
        
        # Combinar todas las features
        all_features = basic_values + [energy_dance, positivity, acoustic_index, loudness_energy, duration_min]
        
        # Convertir a DataFrame con nombres de columnas
        X_df = pd.DataFrame([all_features], columns=feature_names)
        
        # Aplicar scaling
        X_scaled = scaler.transform(X_df)
        
        # Predicción
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]
        confidence = max(probability)
        
        # Interpretación
        popularity_label = "Popular" if prediction == 1 else "No Popular"
        confidence_pct = confidence * 100
        
        # Feature importance (solo para modelos basados en árboles)
        try:
            # Intentar obtener feature_importances_ (Random Forest, etc.)
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        except AttributeError:
            # Para Logistic Regression, usar coeficientes absolutos
            feature_coefs = abs(model.coef_[0])
            feature_importance = dict(zip(feature_names, feature_coefs))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        
        return jsonify({
            "prediction": {
                "class": int(prediction),
                "label": popularity_label,
                "confidence": round(confidence_pct, 2),
                "threshold": "≥ 60 puntos de popularidad"
            },
            "probabilities": {
                "no_popular": round(probability[0] * 100, 2),
                "popular": round(probability[1] * 100, 2)
            },
            "input_features": dict(zip(required_features, basic_values)),
            "engineered_features": {
                "energy_dance": round(energy_dance, 4),
                "positivity": round(positivity, 4),
                "acoustic_index": round(acoustic_index, 4),
                "loudness_energy": round(loudness_energy, 4),
                "duration_min": round(duration_min, 4)
            },
            "top_features": [{"name": name, "importance": round(imp, 4)} for name, imp in top_features],
            "model_info": {
                "algorithm": "Random Forest",
                "features_count": len(feature_names),
                "trained_on": "Spotify Tracks Dataset (SMOTE balanced)"
            }
        })
        
    except ValueError as e:
        return jsonify({"error": f"Datos inválidos: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Error interno: {str(e)}"}), 500

@app.route('/health', methods=['GET'])
def health():
    """Estado de la API"""
    model_status = "loaded" if model is not None else "not_loaded"
    scaler_status = "loaded" if scaler is not None else "not_loaded"
    
    return jsonify({
        "status": "healthy",
        "model": model_status,
        "scaler": scaler_status,
        "features_count": len(feature_names) if feature_names else 0
    })

if __name__ == '__main__':
    print(" Iniciando Spotify Popularity API...")
    
    # Cargar modelo al iniciar
    if load_model():
        print(" Todos los componentes cargados exitosamente")
        print("\n" + "="*60)
        print(" API ENDPOINTS DISPONIBLES:")
        print("  GET  http://localhost:5000/         → Info general")
        print("  GET  http://localhost:5000/health   → Estado API")
        print("  GET  http://localhost:5000/features → Lista features")
        print("  POST http://localhost:5000/predict  → Predicción")
        print("="*60)
        print("\n Abrir app_model.html en navegador para usar interfaz")
        print(" La API estará disponible en: http://localhost:5000")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print(" No se pudo iniciar la API - falta modelo entrenado")
        print(" Ejecuta el notebook primero para entrenar el modelo")