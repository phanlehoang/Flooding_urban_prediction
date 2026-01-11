import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from folium.plugins import HeatMap
import pyproj
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import fft, fftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import requests
import datetime
import os
import pydeck as pdk
# --- CẤU HÌNH HỆ THỐNG ---
st.set_page_config(page_title="Kitakyushu Flood AI System", layout="wide", page_icon="🌊")

# Đường dẫn file mặc định (Nếu chạy local)
BASE_DIR = "weather"
FILE_RAIN = os.path.join(BASE_DIR, 'yahata_merged_hourly_final.xlsx')
# JMA Config
JMA_STATION_ID = '82181' # Yahata (Kitakyushu)

# --- MODULE 1: AUTOMATION (JMA CRAWLER) ---
# --- COPY ĐOẠN NÀY ĐÈ LÊN HÀM fetch_jma_realtime CŨ ---

# --- CẤU HÌNH TRẠM JMA (SỬA ĐỔI) ---
# Ưu tiên Yahata (82181), nếu lỗi thì dùng Sân bay Kitakyushu (82056)
# --- CẤU HÌNH TỌA ĐỘ YAHATA, KITAKYUSHU ---
YAHATA_LAT = 33.8624
YAHATA_LON = 130.8066

def fetch_jma_realtime():
    """
    Hàm lấy dữ liệu Mưa Tự động qua Open-Meteo (Nguồn JMA)
    Giải pháp thay thế ổn định 100% cho JMA direct scraping.
    """
    # URL API lấy dữ liệu lịch sử 3 ngày gần nhất + dự báo hôm nay
    url = "https://api.open-meteo.com/v1/forecast"
    
    params = {
        "latitude": YAHATA_LAT,
        "longitude": YAHATA_LON,
        "hourly": "rain",           # Lấy dữ liệu mưa
        "timezone": "Asia/Tokyo",   # Múi giờ Nhật
        "past_days": 2,             # Lấy cả 2 ngày trước để có lịch sử
        "forecast_days": 1          # Lấy cả dự báo hôm nay
    }
    
    try:
        # Gọi API
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code != 200:
            return None, f"Lỗi API Open-Meteo: {response.status_code}"
            
        data = response.json()
        
        # Xử lý dữ liệu trả về
        hourly = data.get('hourly', {})
        times = hourly.get('time', [])
        rains = hourly.get('rain', [])
        
        if not times:
            return None, "API trả về dữ liệu rỗng."
            
        # Tạo DataFrame
        records = []
        for t, r in zip(times, rains):
            # Format time: "2023-12-29T00:00" -> datetime object
            dt = datetime.datetime.strptime(t, '%Y-%m-%dT%H:%M')
            # Chỉ lấy dữ liệu đến thời điểm hiện tại (bỏ qua tương lai quá xa)
            if dt <= datetime.datetime.now() + datetime.timedelta(hours=24):
                records.append({'datetime': dt, 'precipitation(mm)': float(r)})
                
        df_new = pd.DataFrame(records)
        df_new = df_new.sort_values('datetime')
        
        # Lọc bỏ những dòng mưa = 0 để database gọn hơn (tùy chọn)
        # df_new = df_new[df_new['precipitation(mm)'] >= 0] 
        
        print(f"✅ Đã tải thành công {len(df_new)} dòng dữ liệu từ Open-Meteo (Yahata Coordinate).")
        return df_new, None

    except Exception as e:
        return None, str(e)

# --- COPY ĐÈ ĐOẠN NÀY LÊN HÀM update_rain_database CŨ ---

def update_rain_database(df_new):
    """Gộp dữ liệu mới vào Database chính (Đã sửa lỗi KeyError)"""
    if not os.path.exists(BASE_DIR): os.makedirs(BASE_DIR)
    
    df_old = pd.DataFrame()
    
    # 1. Đọc file cũ an toàn
    if os.path.exists(FILE_RAIN):
        try:
            df_old = pd.read_excel(FILE_RAIN)
        except:
            try: df_old = pd.read_csv(FILE_RAIN)
            except: pass
            
    # 2. KIỂM TRA VÀ SỬA TÊN CỘT (FIX LỖI KEYERROR)
    if not df_old.empty:
        # Chuẩn hóa tên cột: bỏ khoảng trắng, chuyển về chữ thường
        df_old.columns = [str(c).strip().lower() for c in df_old.columns]
        
        # Nếu chưa có cột 'datetime', thử tìm cột tương đương
        if 'datetime' not in df_old.columns:
            # Tìm xem có cột nào chứa chữ 'date' hoặc 'time' không
            found = False
            for col in df_old.columns:
                if 'date' in col or 'time' in col:
                    df_old.rename(columns={col: 'datetime'}, inplace=True)
                    found = True
                    break
            
            # Tìm cột chứa chữ 'precip' hoặc 'rain'
            for col in df_old.columns:
                if 'precip' in col or 'rain' in col:
                    df_old.rename(columns={col: 'precipitation(mm)'}, inplace=True)
                    break
            
            # Nếu vẫn không tìm thấy cột datetime, coi như file cũ hỏng -> Tạo mới
            if not found:
                print("⚠️ File cũ không đúng định dạng cột. Sẽ khởi tạo file mới.")
                df_old = pd.DataFrame()

    # 3. Chuẩn hóa dữ liệu cũ
    if not df_old.empty and 'datetime' in df_old.columns:
        try:
            df_old['datetime'] = pd.to_datetime(df_old['datetime'])
        except:
            df_old = pd.DataFrame() # Nếu lỗi convert ngày tháng thì bỏ file cũ
    else:
        df_old = pd.DataFrame(columns=['datetime', 'precipitation(mm)'])
        
    # 4. Gộp và Xóa trùng
    # Đảm bảo df_new cũng đúng tên cột
    if 'datetime' not in df_new.columns:
         df_new.rename(columns={df_new.columns[0]: 'datetime'}, inplace=True)

    df_merged = pd.concat([df_old, df_new])
    
    # Xử lý datetime để drop duplicates
    df_merged['datetime'] = pd.to_datetime(df_merged['datetime'])
    df_merged = df_merged.drop_duplicates(subset=['datetime'], keep='last')
    df_merged = df_merged.sort_values('datetime').reset_index(drop=True)
    
    # 5. Lưu lại
    try:
        df_merged.to_excel(FILE_RAIN, index=False)
    except Exception as e:
        # Fallback to CSV if Excel fails
        df_merged.to_csv(FILE_RAIN.replace('.xlsx', '.csv'), index=False)
        
    return df_merged

# --- MODULE 2: DATA PROCESSING ---
@st.cache_data
def load_data(rain_file, sewer_file, coords_file):
    # Helper đọc file thông minh
    def read_smart(f):
        try: return pd.read_excel(f)
        except: 
            try: return pd.read_csv(f, encoding='utf-8')
            except: return pd.read_csv(f, encoding='shift_jis')

    df_rain = read_smart(rain_file)
    df_sewer = read_smart(sewer_file)
    df_coords = read_smart(coords_file)
    
    # Clean Sewer Header
    if len(df_sewer) > 0 and '施設番号' in str(df_sewer.iloc[0, 0]):
        df_sewer = df_sewer.drop(index=0).reset_index(drop=True)
        
    # Standardize IDs (Quan trọng cho việc Merge)
    df_sewer['Pipe_ID'] = df_sewer['Pipe_ID'].astype(str).str.strip()
    if 'Fac_No' in df_coords.columns:
        df_coords['Fac_No'] = df_coords['Fac_No'].astype(str).str.strip()

    return df_rain, df_sewer, df_coords

# --- MODULE 3: PHYSICS ENGINE ---
def run_simulation(df_sewer, target_rain, k_factor):
    # Copy để không ảnh hưởng dữ liệu gốc
    df = df_sewer.copy()
    
    # 1. Cleaning
    cols = ['Diameter_Height_mm', 'Width_mm', 'Slope_permil', 'Drainage_Area_ha']
    for c in cols:
        df[c] = pd.to_numeric(df.get(c, 0), errors='coerce').fillna(0)
        
    # 2. Imputation
    df['Calc_Area_ha'] = df.apply(
        lambda r: r['Drainage_Area_ha'] if r['Drainage_Area_ha'] > 0 else k_factor * (r['Diameter_Height_mm']**2), axis=1
    )
    
    # 3. Hydraulics (Manning)
    MANNING_N = 0.013
    RUNOFF_C = 0.6
    
    def calc(row):
        try:
            s = max(row['Slope_permil']/1000.0, 0.001)
            d = row['Diameter_Height_mm']/1000.0
            if d <= 0: return 0, 9999
            
            # Shape logic
            if 'rectangular' in str(row.get('Shape', '')).lower():
                w = row['Width_mm']/1000.0 if row['Width_mm'] > 0 else d
                A = w*d; P = 2*(w+d); R = A/P if P>0 else 0
            else:
                A = np.pi*(d/2)**2; R = d/4
            
            Q = (1/MANNING_N) * A * (R**(2/3)) * np.sqrt(s)
            I_crit = (Q * 360) / (RUNOFF_C * row['Calc_Area_ha']) if row['Calc_Area_ha'] > 1e-4 else 9999
            return Q, I_crit
        except: return 0, 9999
        
    res = df.apply(lambda r: calc(r), axis=1, result_type='expand')
    df['Max_Capacity_m3s'] = res[0]
    df['Critical_Intensity_mmh'] = res[1]
    df['Load_Ratio'] = target_rain / df['Critical_Intensity_mmh']
    
    return df

# --- MODULE 4: AI ENGINE ---
def train_ai_model(df_sim):
    features = ['Diameter_Height_mm', 'Slope_permil', 'Year_Built', 'Calc_Area_ha', 'Material', 'Shape']
    data = df_sim[[f for f in features if f in df_sim.columns]].copy()
    
    # Encode
    for c in ['Material', 'Shape']:
        if c in data.columns:
            le = LabelEncoder()
            data[c] = le.fit_transform(data[c].astype(str))
            
    # Label (0.9 threshold)
    labels = (df_sim['Load_Ratio'] >= 0.9).astype(int)
    
    if sum(labels) < 5: return None, 0, None # Không đủ dữ liệu ngập
    
    # Train
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42, stratify=labels)
    model = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    acc = model.score(X_test, y_test)
    
    # Feature Importance
    imp = pd.DataFrame({'Feature': data.columns, 'Importance': model.feature_importances_}).sort_values('Importance', ascending=False)
    
    return model, acc, imp

# --- MODULE 5: DASHBOARD UI ---
def main():
    st.title("🌧️ Kitakyushu Real-time Flood Forecasting System")
    st.markdown("Hệ thống tích hợp: **JMA Automation** + **Physics Simulation** + **AI Prediction**")

    # --- SIDEBAR: CONTROLS ---
    st.sidebar.header("1. Data Pipeline")
    
    # AUTOMATION BUTTON
    if st.sidebar.button("📡 Cập nhật dữ liệu JMA (Real-time)"):
        with st.spinner("Đang kết nối vệ tinh JMA..."):
            df_new, err = fetch_jma_realtime()
            if df_new is not None:
                df_merged = update_rain_database(df_new)
                st.sidebar.success(f"Đã cập nhật! Mưa mới nhất: {df_new['precipitation(mm)'].iloc[-1]} mm/h lúc {df_new['datetime'].iloc[-1].strftime('%H:%M')}")
            else:
                st.sidebar.error(f"Lỗi: {err}")

    # File Uploaders
    st.sidebar.markdown("---")
    st.sidebar.subheader("Input Files")
    u_rain = st.sidebar.file_uploader("Rain Data", type=['xlsx', 'csv'])
    u_sewer = st.sidebar.file_uploader("Sewer Data", type=['xlsx', 'csv'])
    u_coords = st.sidebar.file_uploader("Coords Data", type=['xlsx', 'csv'])
    
    # Load Data Logic
    if u_rain and u_sewer and u_coords:
        df_rain, df_sewer, df_coords = load_data(u_rain, u_sewer, u_coords)
        
        # --- TAB LAYOUT ---
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Tín hiệu Mưa", "⚙️ Mô phỏng", "🧠 AI Phân tích", "🗺️ Bản đồ Rủi ro"])
        
        # TAB 1: SIGNAL PROCESSING
        with tab1:
            st.subheader("Phân tích Tín hiệu Mưa (FFT)")
            # Lấy dữ liệu mưa
            rain_col = [c for c in df_rain.columns if 'precip' in str(c).lower() or 'rain' in str(c).lower()][0]
            rain_vals = pd.to_numeric(df_rain[rain_col], errors='coerce').fillna(0).values
            
            col1, col2 = st.columns(2)
            with col1:
                st.line_chart(rain_vals)
                st.caption("Chuỗi thời gian mưa (Time Domain)")
            with col2:
                # FFT Calculation
                N = len(rain_vals)
                yf = fft(rain_vals)
                xf = fftfreq(N, 1)
                power = 2.0/N * np.abs(yf[0:N//2])
                
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(xf[0:N//2], power, color='purple')
                ax.set_title("Phổ năng lượng (Frequency Domain)")
                ax.set_xlabel("Frequency (1/h)")
                st.pyplot(fig)

        # TAB 2: SIMULATION
        with tab2:
            st.subheader("Cấu hình Mô phỏng")
            max_hist_rain = np.max(rain_vals)
            
            c1, c2 = st.columns(2)
            target_rain = c1.slider("Lượng mưa Kịch bản (mm/h)", 0, 150, int(max_hist_rain))
            k_factor = c2.number_input("Hệ số K (Calibration)", value=6.0e-6, format="%.1e")
            
            if st.button("🚀 CHẠY MÔ PHỎNG"):
                with st.spinner("Đang tính toán thủy lực (Manning Eq.)..."):
                    df_sim = run_simulation(df_sewer, target_rain, k_factor)
                    st.session_state['sim_result'] = df_sim # Save state
                    
                    n_flood = len(df_sim[df_sim['Load_Ratio'] >= 1.0])
                    st.metric("Điểm ngập dự báo", n_flood, delta="Critical" if n_flood > 0 else "Safe")
                    st.dataframe(df_sim.sort_values('Load_Ratio', ascending=False).head(5))

        # TAB 3: AI
        with tab3:
            st.subheader("AI 'Bác sĩ' Chẩn đoán Hệ thống")
            if 'sim_result' in st.session_state:
                if st.button("🤖 Huấn luyện AI ngay"):
                    model, acc, imp = train_ai_model(st.session_state['sim_result'])
                    if model:
                        st.success(f"AI đã học xong! Độ chính xác: {acc*100:.1f}%")
                        fig, ax = plt.subplots()
                        sns.barplot(data=imp, x='Importance', y='Feature', palette='viridis', ax=ax)
                        st.pyplot(fig)
                    else:
                        st.warning("Chưa đủ dữ liệu ngập để AI học.")
            else:
                st.info("Vui lòng chạy mô phỏng trước.")

        # TAB 4: MAP (FIXED)
        with tab4: # MAP (PYDECK - SIÊU MƯỢT)
            if 'df_sim' in st.session_state:
                df_sim = st.session_state['df_sim']
                
                # --- Xử lý dữ liệu ---
                trans = pyproj.Transformer.from_crs("EPSG:6670", "EPSG:4326", always_xy=True)
                lons, lats = trans.transform(df_coords['X_first'].values, df_coords['Y_first'].values)
                df_coords['Lat'] = lats
                df_coords['Lon'] = lons
                
                df_map = pd.merge(df_sim, df_coords[['Fac_No', 'Lat', 'Lon']], left_on='Pipe_ID', right_on='Fac_No')
                valid = df_map.dropna(subset=['Lat', 'Lon']).copy()
                
                # Tạo cột màu sắc (R, G, B, Alpha) cho PyDeck
                def get_color(ratio):
                    if ratio >= 1.0: return [200, 30, 30, 200]    # Đỏ (Ngập)
                    elif ratio >= 0.8: return [255, 140, 0, 180]  # Cam (Nguy cơ)
                    elif ratio >= 0.5: return [255, 215, 0, 150]  # Vàng (Cảnh báo)
                    return [0, 200, 0, 50]                        # Xanh (An toàn - mờ đi)
                
                valid['color'] = valid['Load_Ratio'].apply(get_color)
                # Tạo cột bán kính dựa trên rủi ro (Nguy hiểm thì to hơn)
                valid['radius'] = valid['Load_Ratio'].apply(lambda x: 30 if x >= 0.8 else 10)

                st.subheader("Bản đồ 3D Hiệu năng cao (GPU Accelerated)")
                
                # --- CẤU HÌNH PYDECK ---
                view_state = pdk.ViewState(
                    latitude=valid['Lat'].mean(),
                    longitude=valid['Lon'].mean(),
                    zoom=13,
                    pitch=45, # Góc nhìn nghiêng 3D
                )

                # Layer 1: Điểm cống (Scatterplot)
                layer = pdk.Layer(
                    "ScatterplotLayer",
                    data=valid,
                    get_position='[Lon, Lat]',
                    get_color='color',
                    get_radius='radius',
                    pickable=True, # Cho phép click chuột
                    opacity=0.8,
                    stroked=True,
                    filled=True,
                    radius_scale=1,
                    radius_min_pixels=3,
                    radius_max_pixels=30,
                )

                # Render Map
                r = pdk.Deck(
                    layers=[layer],
                    initial_view_state=view_state,
                    tooltip={"text": "ID: {Pipe_ID}\nLoad: {Load_Ratio}\nCap: {Max_Capacity_m3s}"},
                    map_style="mapbox://styles/mapbox/light-v9"
                )
                
                st.pydeck_chart(r)
                
            else:
                st.info("Chờ kết quả mô phỏng...")

    else:
        st.info("👈 Vui lòng tải file đầu vào hoặc dùng nút Cập nhật JMA.")

if __name__ == "__main__":
    main()