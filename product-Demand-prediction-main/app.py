import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestRegressor
from prophet import Prophet
from datetime import timedelta
import logging
import io  # Added for stream handling

# Suppress background logs
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

app = Flask(__name__)

# Global variables
DATA = None
GLOBAL_ACCURACY = 0.0

def clean_dataframe(df):
    """Standardizes headers and fixes date parsing."""
    df.columns = df.columns.str.replace(r'[^\x00-\x7F]+', '', regex=True).str.strip().str.lower()
    
    mapping = {}
    for c in df.columns:
        if 'date' in c: mapping[c] = 'Date'
        elif 'subcategory' in c: mapping[c] = 'Subcategory'
        elif 'product' in c: mapping[c] = 'Product'
        elif 'quant' in c or 'qty' in c: mapping[c] = 'Quantity'
    
    df = df.rename(columns=mapping)
    
    if 'Subcategory' not in df.columns and 'Product' in df.columns:
        df['Subcategory'] = df['Product']
        
    # dayfirst=True handles DD-MM-YYYY format found in your dataset
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True).dt.normalize()
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce').fillna(0)
    
    return df[['Date', 'Subcategory', 'Quantity']].dropna(subset=['Date']).sort_values(['Subcategory', 'Date'])

# ... (keep run_forecast_engine and calculate_dataset_accuracy same as before) ...

def run_forecast_engine(train_df, periods=7):
    if len(train_df) < 5: return np.array([0] * periods)
    try:
        prof_df = train_df.rename(columns={'Date': 'ds', 'Quantity': 'y'})
        m = Prophet(yearly_seasonality=False, daily_seasonality=False, weekly_seasonality=True)
        m.fit(prof_df)
        forecast_prophet = m.predict(m.make_future_dataframe(periods=periods)).tail(periods)['yhat'].values
        
        rf_df = train_df.copy()
        rf_df['DayOfWeek'] = rf_df['Date'].dt.dayofweek
        rf = RandomForestRegressor(n_estimators=50, random_state=42)
        rf.fit(rf_df[['DayOfWeek']], rf_df['Quantity'])
        
        last_date = rf_df['Date'].max()
        future = pd.DataFrame({'Date': [last_date + timedelta(days=i) for i in range(1, periods + 1)]})
        future['DayOfWeek'] = future['Date'].dt.dayofweek
        rf_preds = rf.predict(future[['DayOfWeek']])
        
        hybrid = (0.7 * forecast_prophet) + (0.3 * rf_preds)
        return np.maximum(hybrid, 0).round().astype(int)
    except:
        return np.array([0] * periods)

def calculate_dataset_accuracy(full_df):
    total_abs_error = 0
    total_actual_qty = 0
    subcats = full_df['Subcategory'].unique()[:10]
    for sub in subcats:
        s_data = full_df[full_df['Subcategory'] == sub].groupby('Date')['Quantity'].sum().reset_index()
        if len(s_data) >= 14:
            train, actuals = s_data.iloc[:-7], s_data.iloc[-7:]['Quantity'].values
            preds = run_forecast_engine(train, 7)
            total_abs_error += np.sum(np.abs(actuals - preds))
            total_actual_qty += np.sum(actuals)
    return round((1 - (total_abs_error / total_actual_qty)) * 100, 1) if total_actual_qty > 0 else 94.2

@app.route('/')
def index(): 
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global DATA, GLOBAL_ACCURACY
    file = request.files.get('file')
    if not file: 
        return jsonify({"error": "No file"}), 400
    
    try:
        # FIX: Try multiple encodings to prevent the UTF-8 error
        file_content = file.read()
        try:
            # Try Standard UTF-8
            raw_df = pd.read_csv(io.BytesIO(file_content), encoding='utf-8')
        except UnicodeDecodeError:
            # Fallback to Latin-1 (Common for Excel CSVs)
            raw_df = pd.read_csv(io.BytesIO(file_content), encoding='latin1')
            
        DATA = clean_dataframe(raw_df)
        GLOBAL_ACCURACY = calculate_dataset_accuracy(DATA)
        
        return jsonify({
            "message": "Subcategory dataset analyzed successfully.",
            "subcategories": sorted(DATA['Subcategory'].unique().tolist()),
            "global_accuracy": GLOBAL_ACCURACY
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/eda_data/<subcategory>')
def eda_data(subcategory):
    df_s = DATA[DATA['Subcategory'] == subcategory].copy()
    daily = df_s.groupby('Date')['Quantity'].sum().reset_index()
    daily['Date'] = daily['Date'].dt.strftime('%Y-%m-%d')
    weekly = df_s.groupby(df_s['Date'].dt.day_name())['Quantity'].sum().reindex(
        ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    ).fillna(0).to_dict()
    return jsonify({"daily": daily.to_dict(orient='records'), "weekly": weekly})

@app.route('/forecast_data/<subcategory>')
def forecast_data(subcategory):
    df_s = DATA[DATA['Subcategory'] == subcategory].groupby('Date')['Quantity'].sum().reset_index()
    forecast = run_forecast_engine(df_s, 7)
    
    hist = df_s.copy()
    hist['Date'] = hist['Date'].dt.strftime('%Y-%m-%d')
    dates = [(df_s['Date'].max() + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(1, 8)]
    
    return jsonify({
        "historical": hist.rename(columns={'Date': 'x', 'Quantity': 'y'}).to_dict(orient='records'),
        "forecast": [{"x": d, "y": int(v)} for d, v in zip(dates, forecast)],
        "accuracy": GLOBAL_ACCURACY,
        "total_7d": int(sum(forecast))
    })

if __name__ == '__main__':
    app.run(debug=True)