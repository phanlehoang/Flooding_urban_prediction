import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
import pyproj
import os
import matplotlib.pyplot as plt
import seaborn as sns

# AI / Machine Learning Libraries
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
# 1. File Mưa
FILE_RAIN = os.path.join('weather', 'yahata_merged_hourly_final.xlsx')

# 2. File Thông số Cống (Output Giai đoạn 1)
FILE_SEWER_ATTR = 'Sewer_Processed_Phase1.xlsx'

# 3. File Tọa độ
FILE_COORDS = 'sewer_clean_shinmachi.xlsx'
# Nếu không tìm thấy xlsx thì tự động tìm csv trong code

# 4. Tên các file đầu ra
OUTPUT_MAP = 'Kitakyushu_Flood_Risk_Map_AI.html'
OUTPUT_AI_CHART = 'AI_Feature_Importance.png'
# ======================================================

# Hằng số Thủy lực
MANNING_N = 0.013      # Hệ số nhám (Bê tông)
RUNOFF_C = 0.6         # Hệ số dòng chảy
K_CALIBRATED = 6.0e-6  # Hệ số diện tích điều chỉnh (để tạo áp lực giả định)

def read_smart(filepath):
    """Đọc file thông minh (tự động xử lý Excel/CSV và Encoding)"""
    if not os.path.exists(filepath): return None
    
    # Ưu tiên đọc Excel
    if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        try: return pd.read_excel(filepath)
        except: pass
    
    # Đọc CSV với nhiều bảng mã
    encodings = ['utf-8', 'shift_jis', 'cp932']
    for enc in encodings:
        try: return pd.read_csv(filepath, encoding=enc)
        except: continue
            
    print(f"[ERROR] Không thể đọc file: {filepath}")
    return None

def load_data():
    print("\n=== PHASE 1: DATA LOADING ===")
    
    # 1. Load Rain
    df_rain = read_smart(FILE_RAIN)
    if df_rain is None: 
        print("-> Lỗi: Không tìm thấy file mưa.")
        return None, None, None
        
    # 2. Load Sewer Attributes
    df_sewer = read_smart(FILE_SEWER_ATTR)
    if df_sewer is None:
        # Thử tìm file csv nếu xlsx không có
        csv_path = FILE_SEWER_ATTR.replace('.xlsx', '.csv')
        df_sewer = read_smart(csv_path)
    
    if df_sewer is not None and len(df_sewer) > 0:
        # Xóa dòng header tiếng Nhật thừa nếu có
        if '施設番号' in str(df_sewer.iloc[0, 0]):
            df_sewer = df_sewer.drop(index=0).reset_index(drop=True)
            
    # 3. Load Coordinates
    df_coords = read_smart(FILE_COORDS)
    if df_coords is None:
        csv_path = FILE_COORDS.replace('.xlsx', '.csv')
        df_coords = read_smart(csv_path)

    print(f"-> Rain Data: {len(df_rain)} rows")
    print(f"-> Sewer Data: {len(df_sewer) if df_sewer is not None else 0} rows")
    print(f"-> Coords Data: {len(df_coords) if df_coords is not None else 0} rows")
    
    return df_rain, df_sewer, df_coords

def run_physical_simulation(df_rain, df_sewer):
    print("\n=== PHASE 2: PHYSICAL SIMULATION (HYDRAULICS) ===")
    
    # 1. Xác định lượng mưa cực đại (Target Rain)
    # Tìm cột chứa chữ 'precip' hoặc 'rain'
    rain_cols = [c for c in df_rain.columns if 'precip' in str(c).lower() or 'rain' in str(c).lower()]
    rain_col = rain_cols[0] if rain_cols else df_rain.columns[2]
    
    df_rain[rain_col] = pd.to_numeric(df_rain[rain_col], errors='coerce').fillna(0)
    target_rain = df_rain[rain_col].max()
    print(f"-> Max Historical Rainfall: {target_rain} mm/h")

    # 2. Chuẩn hóa dữ liệu cống
    num_cols = ['Diameter_Height_mm', 'Width_mm', 'Slope_permil', 'Drainage_Area_ha']
    for c in num_cols:
        if c in df_sewer.columns:
            df_sewer[c] = pd.to_numeric(df_sewer[c], errors='coerce').fillna(0)
        else:
            df_sewer[c] = 0

    # 3. Điền khuyết diện tích (Imputation)
    # Dùng hệ số K đã hiệu chỉnh để tạo ra kịch bản stress-test
    df_sewer['Calc_Area_ha'] = df_sewer.apply(
        lambda r: r['Drainage_Area_ha'] if r['Drainage_Area_ha'] > 0 else K_CALIBRATED * (r['Diameter_Height_mm']**2), 
        axis=1
    )

    # 4. Tính toán Manning & Rational
    def calculate_hydraulics(row):
        try:
            s = max(row['Slope_permil'] / 1000.0, 0.001)
            d_m = row['Diameter_Height_mm'] / 1000.0
            if d_m <= 0: return 0, 9999
            
            # Xử lý hình dạng
            if 'rectangular' in str(row.get('Shape', '')).lower():
                w_m = row['Width_mm'] / 1000.0 if row['Width_mm'] > 0 else d_m
                A = w_m * d_m
                P = 2 * (w_m + d_m)
                R = A / P if P > 0 else 0
            else:
                A = np.pi * (d_m / 2)**2
                R = d_m / 4
            
            Q = (1/MANNING_N) * A * (R**(2/3)) * np.sqrt(s)
            
            # Ngưỡng mưa giới hạn
            I_crit = (Q * 360) / (RUNOFF_C * row['Calc_Area_ha']) if row['Calc_Area_ha'] > 1e-4 else 9999
            return Q, I_crit
        except: return 0, 9999

    results = df_sewer.apply(lambda r: calculate_hydraulics(r), axis=1, result_type='expand')
    df_sewer['Max_Capacity_m3s'] = results[0]
    df_sewer['Critical_Intensity_mmh'] = results[1]
    
    # 5. Tính Tỷ lệ Tải (Load Ratio)
    # Ratio > 1.0 => NGẬP
    df_sewer['Load_Ratio'] = target_rain / df_sewer['Critical_Intensity_mmh']
    
    return df_sewer, target_rain

def train_ai_model(df_sewer):
    print("\n=== PHASE 3: AI MODEL TRAINING (RANDOM FOREST) ===")
    
    # 1. Feature Engineering
    # Chọn các đặc trưng ảnh hưởng đến ngập lụt
    features = ['Diameter_Height_mm', 'Slope_permil', 'Year_Built', 'Calc_Area_ha', 'Material', 'Shape']
    
    # Kiểm tra cột tồn tại
    available_features = [f for f in features if f in df_sewer.columns]
    data = df_sewer[available_features].copy()
    
    # Mã hóa dữ liệu chữ (Categorical) thành số
    label_encoders = {}
    for col in ['Material', 'Shape']:
        if col in data.columns:
            le = LabelEncoder()
            data[col] = data[col].astype(str)
            data[f'{col}_Code'] = le.fit_transform(data[col])
            data = data.drop(columns=[col])
            label_encoders[col] = le

    # 2. Tạo Nhãn (Labeling)
    # 1: Ngập (Load_Ratio >= 1.0), 0: An toàn
    # Để cân bằng dữ liệu cho AI học tốt hơn, ta có thể hạ ngưỡng cảnh báo xuống 0.8
    labels = (df_sewer['Load_Ratio'] >= 0.9).astype(int)
    
    # Kiểm tra số lượng mẫu
    print(f"-> Total Samples: {len(data)}")
    print(f"-> Flooded Samples (Class 1): {sum(labels)}")
    print(f"-> Safe Samples (Class 0): {len(labels) - sum(labels)}")
    
    if sum(labels) < 10:
        print("[WARNING] Quá ít mẫu ngập để train AI. Hãy tăng hệ số K_CALIBRATED.")
        return None

    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)
    
    # 4. Model Training
    print("-> Training Random Forest Model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    
    # 5. Evaluation
    y_pred = rf_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"-> Model Accuracy: {acc*100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # 6. Feature Importance Visualization
    importances = rf_model.feature_importances_
    feature_names = data.columns
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances, y=feature_names, palette='viridis')
    plt.title('AI Analysis: Top Factors Contributing to Flooding')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(OUTPUT_AI_CHART)
    print(f"-> Saved Feature Importance Chart to: {OUTPUT_AI_CHART}")
    
    return rf_model

def process_coords_and_map(df_sewer, df_coords, target_rain):
    print("\n=== PHASE 4: GEOSPATIAL MAPPING ===")
    
    # 1. Coordinate Transformation (Zone 2 -> GPS)
    try:
        transformer = pyproj.Transformer.from_crs("EPSG:6670", "EPSG:4326", always_xy=True)
        
        def trans(r):
            try: return pd.Series(transformer.transform(r['X_first'], r['Y_first'])[::-1])
            except: return pd.Series([None, None])
            
        df_coords[['Lat', 'Lon']] = df_coords.apply(trans, axis=1)
    except Exception as e:
        print(f"[ERROR] Coordinate transform failed: {e}")
        return

    # 2. Merge Data
    df_merged = pd.merge(df_sewer, df_coords[['Fac_No', 'Lat', 'Lon']], 
                         left_on='Pipe_ID', right_on='Fac_No', how='inner')
    print(f"-> Mapped {len(df_merged)} pipes successfully.")
    
    valid = df_merged.dropna(subset=['Lat', 'Lon'])
    if valid.empty: return

    # 3. Generate Map
    m = folium.Map(location=[valid['Lat'].mean(), valid['Lon'].mean()], zoom_start=15, tiles='CartoDB positron')

    # Heatmap (Load > 50%)
    heat_data = valid[valid['Load_Ratio'] > 0.5][['Lat', 'Lon', 'Load_Ratio']].values.tolist()
    HeatMap(heat_data, radius=15, blur=10, gradient={0.5: 'lime', 0.8: 'orange', 1.0: 'red'}).add_to(m)

    # Highlight Markers (High Risk only)
    valid = valid.sort_values('Load_Ratio', ascending=True)
    count = 0
    
    for _, row in valid.iterrows():
        ratio = row['Load_Ratio']
        if ratio < 0.5: continue # Skip safe pipes
        
        count += 1
        if ratio >= 1.0:
            col, status, rad = '#d32f2f', 'OVERFLOW', 6
        elif ratio >= 0.8:
            col, status, rad = '#f57c00', 'HIGH RISK', 5
        else:
            col, status, rad = '#fbc02d', 'WARNING', 4

        popup = f"""
        <div style="font-family:sans-serif; width:200px">
            <h4 style="color:{col}; margin:0">{status}</h4>
            <b>ID:</b> {row['Pipe_ID']}<br>
            <b>Load:</b> {ratio*100:.0f}%<br>
            <b>Capacity:</b> {row['Critical_Intensity_mmh']:.1f} mm/h
        </div>
        """
        folium.CircleMarker(
            location=[row['Lat'], row['Lon']], radius=rad, color=col, fill=True, fill_color=col, fill_opacity=0.6,
            popup=folium.Popup(popup, max_width=250)
        ).add_to(m)

    m.save(OUTPUT_MAP)
    print(f"-> Map saved to: {os.path.abspath(OUTPUT_MAP)}")

def main():
    # 1. Load
    df_rain, df_sewer, df_coords = load_data()
    if df_rain is None or df_sewer is None: return

    # 2. Physics Sim
    df_sewer, target_rain = run_physical_simulation(df_rain, df_sewer)
    
    # 3. AI Training
    train_ai_model(df_sewer)
    
    # 4. Mapping
    if df_coords is not None:
        process_coords_and_map(df_sewer, df_coords, target_rain)
    
    print("\n=== COMPLETE! ===")

if __name__ == "__main__":
    main()