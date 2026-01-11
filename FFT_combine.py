import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
import pyproj
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Libraries for Signal Processing & AI
from scipy.fft import fft, fftfreq
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
FILE_RAIN = os.path.join('weather', 'yahata_merged_hourly_final.xlsx')
FILE_SEWER_ATTR = 'Sewer_Processed_Phase1.xlsx'
FILE_COORDS = 'sewer_clean_shinmachi.xlsx' # Hoặc .csv

# Tên các file đầu ra
OUTPUT_MAP = 'Kitakyushu_Flood_Risk_Map_AI.html'
OUTPUT_AI_CHART = 'AI_Feature_Importance.png'
OUTPUT_FFT_CHART = 'Rainfall_Signal_Analysis.png' # <--- MỚI: Biểu đồ FFT
# ======================================================

# Hằng số
MANNING_N = 0.013
RUNOFF_C = 0.6
K_CALIBRATED = 6.0e-6

def read_smart(filepath):
    """Đọc file đa năng"""
    if not os.path.exists(filepath): return None
    if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        try: return pd.read_excel(filepath)
        except: pass
    encodings = ['utf-8', 'shift_jis', 'cp932']
    for enc in encodings:
        try: return pd.read_csv(filepath, encoding=enc)
        except: continue
    print(f"[ERROR] Không đọc được file: {filepath}")
    return None

def load_data():
    print("\n=== PHASE 1: DATA LOADING ===")
    df_rain = read_smart(FILE_RAIN)
    df_sewer = read_smart(FILE_SEWER_ATTR)
    if df_sewer is None: df_sewer = read_smart(FILE_SEWER_ATTR.replace('.xlsx', '.csv'))
    
    # Xử lý header thừa
    if df_sewer is not None and len(df_sewer) > 0 and '施設番号' in str(df_sewer.iloc[0, 0]):
        df_sewer = df_sewer.drop(index=0).reset_index(drop=True)
        
    df_coords = read_smart(FILE_COORDS)
    if df_coords is None: df_coords = read_smart(FILE_COORDS.replace('.xlsx', '.csv'))

    return df_rain, df_sewer, df_coords

def perform_fft_analysis(df_rain):
    """
    PHASE 1.5: FOURIER TRANSFORM ANALYSIS
    Phân tích chuỗi thời gian mưa sang miền tần số
    """
    print("\n=== PHASE 1.5: FOURIER TRANSFORM (SIGNAL PROCESSING) ===")
    
    # 1. Lấy dữ liệu mưa
    rain_cols = [c for c in df_rain.columns if 'precip' in str(c).lower() or 'rain' in str(c).lower()]
    rain_col = rain_cols[0] if rain_cols else df_rain.columns[2]
    
    precipitation = pd.to_numeric(df_rain[rain_col], errors='coerce').fillna(0).values
    N = len(precipitation)
    
    print(f"-> Analyzing rainfall signal length: {N} hours")
    
    # 2. Thực hiện FFT
    yf = fft(precipitation)
    xf = fftfreq(N, 1) # Chu kỳ lấy mẫu 1 giờ
    
    # Tính phổ năng lượng (Power Spectrum)
    power_spectrum = 2.0/N * np.abs(yf[0:N//2])
    frequencies = xf[0:N//2]
    
    # Tính đặc trưng phổ (Spectral Feature) để dùng cho AI hoặc Báo cáo
    spectral_energy = np.mean(np.abs(yf))
    dominant_freq = frequencies[np.argmax(power_spectrum[1:]) + 1] # Bỏ qua thành phần DC tại 0
    
    print(f"-> Spectral Energy (Total): {spectral_energy:.2f}")
    print(f"-> Dominant Frequency: {dominant_freq:.4f} cycles/hour (Period: {1/dominant_freq:.1f} hours)")

    # 3. Vẽ biểu đồ phân tích (Lưu lại để báo cáo)
    plt.figure(figsize=(12, 10))
    
    # Subplot 1: Miền thời gian
    plt.subplot(2, 1, 1)
    plt.plot(precipitation, color='steelblue', label='Original Rainfall')
    plt.title(f'Time Domain: Rainfall Series (Max: {np.max(precipitation)} mm/h)')
    plt.ylabel('Precipitation (mm/h)')
    plt.xlabel('Time (Hours)')
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Miền tần số
    plt.subplot(2, 1, 2)
    plt.plot(frequencies, power_spectrum, color='purple')
    plt.title('Frequency Domain: FFT Power Spectrum')
    plt.ylabel('Amplitude (Energy)')
    plt.xlabel('Frequency (Cycles/Hour)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_FFT_CHART)
    print(f"-> Saved Signal Analysis Chart: {OUTPUT_FFT_CHART}")
    
    return np.max(precipitation) # Trả về mưa cực đại để chạy mô phỏng vật lý

def run_physical_simulation(df_sewer, target_rain):
    print("\n=== PHASE 2: PHYSICAL SIMULATION ===")
    print(f"-> Using Max Rainfall Scenario: {target_rain} mm/h")

    # Chuẩn hóa & Imputation
    num_cols = ['Diameter_Height_mm', 'Width_mm', 'Slope_permil', 'Drainage_Area_ha']
    for c in num_cols:
        df_sewer[c] = pd.to_numeric(df_sewer.get(c, 0), errors='coerce').fillna(0)

    # Imputation diện tích
    df_sewer['Calc_Area_ha'] = df_sewer.apply(
        lambda r: r['Drainage_Area_ha'] if r['Drainage_Area_ha'] > 0 else K_CALIBRATED * (r['Diameter_Height_mm']**2), 
        axis=1
    )

    # Manning
    def calculate(row):
        try:
            s = max(row['Slope_permil'] / 1000.0, 0.001)
            d = row['Diameter_Height_mm'] / 1000.0
            if d <= 0: return 0, 9999
            
            if 'rectangular' in str(row.get('Shape', '')).lower():
                w = row['Width_mm'] / 1000.0 if row['Width_mm'] > 0 else d
                A = w * d; P = 2 * (w + d); R = A / P if P > 0 else 0
            else:
                A = np.pi * (d / 2)**2; R = d / 4
            
            Q = (1/MANNING_N) * A * (R**(2/3)) * np.sqrt(s)
            I_crit = (Q * 360) / (RUNOFF_C * row['Calc_Area_ha']) if row['Calc_Area_ha'] > 1e-4 else 9999
            return Q, I_crit
        except: return 0, 9999

    res = df_sewer.apply(lambda r: calculate(r), axis=1, result_type='expand')
    df_sewer['Max_Capacity_m3s'] = res[0]
    df_sewer['Critical_Intensity_mmh'] = res[1]
    df_sewer['Load_Ratio'] = target_rain / df_sewer['Critical_Intensity_mmh']
    
    return df_sewer

def train_ai_model(df_sewer):
    print("\n=== PHASE 3: AI MODEL TRAINING (RANDOM FOREST) ===")
    
    features = ['Diameter_Height_mm', 'Slope_permil', 'Year_Built', 'Calc_Area_ha', 'Material', 'Shape']
    data = df_sewer[[f for f in features if f in df_sewer.columns]].copy()
    
    # Encoding
    for col in ['Material', 'Shape']:
        if col in data.columns:
            le = LabelEncoder()
            data[f'{col}_Code'] = le.fit_transform(data[col].astype(str))
            data = data.drop(columns=[col])

    # Labeling (Thử nghiệm ngưỡng 0.9 để bắt các ca sắp ngập)
    labels = (df_sewer['Load_Ratio'] >= 0.9).astype(int)
    
    if sum(labels) < 5:
        print("[WARNING] Not enough flood samples for AI. Skipping training.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)
    
    print("-> Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    
    print(f"-> Accuracy: {accuracy_score(y_test, y_pred := rf_model.predict(X_test))*100:.2f}%")
    print(classification_report(y_test, y_pred))
    
    # Feature Importance Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x=rf_model.feature_importances_, y=data.columns, palette='viridis')
    plt.title('AI Analysis: Top Factors Contributing to Flooding')
    plt.tight_layout()
    plt.savefig(OUTPUT_AI_CHART)
    print(f"-> Saved AI Chart: {OUTPUT_AI_CHART}")
    
    return rf_model

def generate_map(df_sewer, df_coords):
    print("\n=== PHASE 4: MAPPING ===")
    try:
        trans = pyproj.Transformer.from_crs("EPSG:6670", "EPSG:4326", always_xy=True)
        df_coords[['Lat', 'Lon']] = df_coords.apply(
            lambda r: pd.Series(trans.transform(r['X_first'], r['Y_first'])[::-1]), axis=1
        )
    except: 
        print("-> Coord transform error/skipped.")
        return

    df_merged = pd.merge(df_sewer, df_coords[['Fac_No', 'Lat', 'Lon']], left_on='Pipe_ID', right_on='Fac_No')
    valid = df_merged.dropna(subset=['Lat', 'Lon'])
    
    m = folium.Map(location=[valid['Lat'].mean(), valid['Lon'].mean()], zoom_start=15, tiles='CartoDB positron')
    
    # Heatmap
    HeatMap(valid[valid['Load_Ratio']>0.5][['Lat','Lon','Load_Ratio']].values.tolist(), radius=15).add_to(m)
    
    # Markers
    for _, row in valid.sort_values('Load_Ratio').iterrows():
        r = row['Load_Ratio']
        if r < 0.5: continue
        col = '#d32f2f' if r >= 1.0 else ('#f57c00' if r >= 0.8 else '#fbc02d')
        
        folium.CircleMarker(
            [row['Lat'], row['Lon']], radius=5, color=col, fill=True, fill_color=col, fill_opacity=0.6,
            popup=f"ID: {row['Pipe_ID']}<br>Load: {r*100:.0f}%"
        ).add_to(m)
        
    m.save(OUTPUT_MAP)
    print(f"-> Map saved: {os.path.abspath(OUTPUT_MAP)}")

def main():
    # 1. Load
    df_rain, df_sewer, df_coords = load_data()
    if df_rain is None: return

    # 1.5. Signal Processing (FFT)
    target_rain = perform_fft_analysis(df_rain)

    # 2. Physics
    df_sewer = run_physical_simulation(df_sewer, target_rain)

    # 3. AI
    train_ai_model(df_sewer)

    # 4. Map
    if df_coords is not None: generate_map(df_sewer, df_coords)
    print("\n=== ALL TASKS COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()