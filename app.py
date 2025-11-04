from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'ML Prediction Service',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint para generar predicciones de consumo de agua.
    
    Request JSON:
    {
        "userId": "123",
        "historicalData": [
            {"date": "2025-10-01", "consumption": 45.5},
            {"date": "2025-10-02", "consumption": 50.2}
        ],
        "currentWaterLevel": 850.0
    }
    """
    try:
        # 1. Recibir datos
        data = request.json
        print(f"📥 Received prediction request for user: {data.get('userId')}")
        
        historical_data = data.get('historicalData', [])
        current_water_level = data.get('currentWaterLevel', 1000)
        user_id = data.get('userId', 'unknown')
        
        # 2. Validar datos mínimos
        if len(historical_data) < 7:
            return jsonify({
                'error': 'Se necesitan al menos 7 días de datos históricos'
            }), 400
        
        print(f"📊 Processing {len(historical_data)} days of historical data")
        
        # 3. Preparar datos para el modelo
        df = pd.DataFrame(historical_data)
        df['date'] = pd.to_datetime(df['date'])
        
        # Feature engineering
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Promedio móvil de últimos 3 días
        df = df.sort_values('date')
        df['consumption_ma3'] = df['consumption'].rolling(window=3, min_periods=1).mean()
        
        # 4. Entrenar modelo
        features = ['day_of_week', 'month', 'day', 'is_weekend', 'consumption_ma3']
        X = df[features].fillna(0)
        y = df['consumption']
        
        print(f"🧠 Training model with {len(X)} samples")
        model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
        model.fit(X, y)
        
        # 5. Hacer predicciones para próximos 7 días
        predictions = []
        today = datetime.now()
        recent_consumption = df['consumption'].tail(3).mean()
        
        for i in range(1, 8):
            future_date = today + timedelta(days=i)
            future_features = pd.DataFrame([{
                'day_of_week': future_date.weekday(),
                'month': future_date.month,
                'day': future_date.day,
                'is_weekend': 1 if future_date.weekday() in [5, 6] else 0,
                'consumption_ma3': recent_consumption
            }])
            
            pred = model.predict(future_features)[0]
            predictions.append({
                'date': future_date.strftime('%Y-%m-%d'),
                'predictedConsumption': round(float(pred), 2),
                'dayOfWeek': future_date.strftime('%A')
            })
            
            # Actualizar promedio móvil
            recent_consumption = (recent_consumption * 2 + pred) / 3
        
        # 6. Calcular métricas
        avg_daily_consumption = float(df['consumption'].mean())
        total_predicted = sum(p['predictedConsumption'] for p in predictions)
        
        # Calcular día de agotamiento
        if avg_daily_consumption > 0:
            days_until_runout = int(current_water_level / avg_daily_consumption)
            runout_date = (today + timedelta(days=days_until_runout)).strftime('%Y-%m-%d')
        else:
            days_until_runout = 999
            runout_date = "No estimado"
        
        # Calcular confianza
        consumption_std = float(df['consumption'].std())
        consumption_mean = float(df['consumption'].mean())
        coefficient_of_variation = consumption_std / consumption_mean if consumption_mean > 0 else 1
        confidence_score = max(0.5, min(0.95, 1 - coefficient_of_variation))
        
        # 7. Preparar respuesta
        response = {
            'userId': user_id,
            'dailyAverageConsumption': round(avg_daily_consumption, 2),
            'next7DaysPredictions': predictions,
            'waterRunoutDate': runout_date,
            'daysUntilRunout': days_until_runout,
            'confidenceScore': round(confidence_score, 2),
            'currentWaterLevel': current_water_level,
            'totalPredictedConsumption7Days': round(total_predicted, 2)
        }
        
        print(f"✅ Prediction generated successfully for user: {user_id}")
        print(f"   Average consumption: {avg_daily_consumption:.2f}L/day")
        print(f"   Confidence: {confidence_score:.2f}")
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/retrain', methods=['POST'])
def retrain():
    """Endpoint para reentrenar el modelo (placeholder)"""
    return jsonify({
        'status': 'success',
        'message': 'Model retrain triggered (simulated)',
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("🚀 Starting ML Prediction Service on http://localhost:5000")
    print("📍 Endpoints:")
    print("   GET  /health  - Health check")
    print("   POST /predict - Generate predictions")
    print("   POST /retrain - Trigger model retrain")
    app.run(host='0.0.0.0', port=5000, debug=True)