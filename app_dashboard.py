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
from sklearn.linear_model import LinearRegression
import os

# --- CẤU HÌNH TRANG WEB ---
st.set_page_config(page_title="Urban Flood Risk AI System", layout="wide")

st.title("🌊 Hệ thống AI Dự báo & Đánh giá Rủi ro Ngập lụt Đô thị")
st.markdown("""
**Hệ thống lai (Hybrid System):** Kết hợp Mô phỏng Thủy lực (Physics-based) và Trí tuệ Nhân tạo (Machine Learning).
""")

# --- CÁC HÀM XỬ LÝ DỮ LIỆU (BACKEND) ---

@st.cache_data # Cache để không phải load lại dữ liệu mỗi lần bấm nút
def load_data(rain_file, sewer_file, coords_file):
    # 1. Load Rain
    try:
        df_rain = pd.read_excel(rain_file)
    except:
        df_rain = pd.read_csv(rain_file, encoding='shift_jis')
        
    # 2. Load Sewer
    try:
        df_sewer = pd.read_excel(sewer_file)
    except:
        df_sewer = pd.read_csv(sewer_file, encoding='shift_jis')
    
    if len(df_sewer) > 0 and '施設番号' in str(df_sewer.iloc[0, 0]):
        df_sewer = df_sewer.drop(index=0).reset_index(drop=True)

    # 3. Load Coords
    try:
        df_coords = pd.read_excel(coords_file)
    except:
        df_coords = pd.read_csv(coords_file, encoding='shift_jis')

    return df_rain, df_sewer, df_coords

def run_fft_analysis(df_rain):
    # Tìm cột mưa
    cols = [c for c in df_rain.columns if 'precip' in str(c).lower() or 'rain' in str(c).lower()]
    rain_col = cols[0] if cols else df_rain.columns[2]
    
    data = pd.to_numeric(df_rain[rain_col], errors='coerce').fillna(0).values
    N = len(data)
    
    # FFT
    yf = fft(data)
    xf = fftfreq(N, 1)
    power = 2.0/N * np.abs(yf[0:N//2])
    freqs = xf[0:N//2]
    
    return data, freqs, power, np.max(data)

def run_simulation(df_sewer, target_rain, k_factor):
    # Chuẩn hóa
    cols = ['Diameter_Height_mm', 'Width_mm', 'Slope_permil', 'Drainage_Area_ha']
    for c in cols:
        df_sewer[c] = pd.to_numeric(df_sewer.get(c, 0), errors='coerce').fillna(0)
        
    # Imputation
    df_sewer['Calc_Area_ha'] = df_sewer.apply(
        lambda r: r['Drainage_Area_ha'] if r['Drainage_Area_ha'] > 0 else k_factor * (r['Diameter_Height_mm']**2), 
        axis=1
    )
    
    # Manning
    manning_n = 0.013
    runoff_c = 0.6
    
    def calc(row):
        try:
            s = max(row['Slope_permil']/1000.0, 0.001)
            d = row['Diameter_Height_mm']/1000.0
            if d <= 0: return 0, 9999
            
            if 'rectangular' in str(row.get('Shape', '')).lower():
                w = row['Width_mm']/1000.0 if row['Width_mm']>0 else d
                A = w*d; P=2*(w+d); R=A/P if P>0 else 0
            else:
                A = np.pi*(d/2)**2; R=d/4
                
            Q = (1/manning_n)*A*(R**(2/3))*np.sqrt(s)
            I_crit = (Q*360)/(runoff_c*row['Calc_Area_ha']) if row['Calc_Area_ha']>1e-4 else 9999
            return Q, I_crit
        except: return 0, 9999
        
    res = df_sewer.apply(lambda r: calc(r), axis=1, result_type='expand')
    df_sewer['Max_Capacity_m3s'] = res[0]
    df_sewer['Critical_Intensity_mmh'] = res[1]
    df_sewer['Load_Ratio'] = target_rain / df_sewer['Critical_Intensity_mmh']
    
    return df_sewer

def train_ai(df_sewer):
    features = ['Diameter_Height_mm', 'Slope_permil', 'Year_Built', 'Calc_Area_ha', 'Material', 'Shape']
    data = df_sewer[[f for f in features if f in df_sewer.columns]].copy()
    
    # Encode
    for c in ['Material', 'Shape']:
        if c in data.columns:
            le = LabelEncoder()
            data[c] = le.fit_transform(data[c].astype(str))
            
    # Label (Ngưỡng 0.9 để bắt nhạy hơn)
    labels = (df_sewer['Load_Ratio'] >= 0.9).astype(int)
    
    if sum(labels) < 5:
        return None, None, None
        
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    acc = model.score(X_test, y_test)
    importances = pd.DataFrame({'Feature': data.columns, 'Importance': model.feature_importances_})
    importances = importances.sort_values(by='Importance', ascending=False)
    
    return model, acc, importances

# --- GIAO DIỆN NGƯỜI DÙNG (FRONTEND) ---

# 1. Sidebar: Upload Data
st.sidebar.header("1. Nhập Dữ Liệu")
uploaded_rain = st.sidebar.file_uploader("File Mưa (Excel/CSV)", type=['xlsx', 'csv'])
uploaded_sewer = st.sidebar.file_uploader("File Cống (Output Phase 1)", type=['xlsx', 'csv'])
uploaded_coords = st.sidebar.file_uploader("File Tọa độ (Shinmachi)", type=['xlsx', 'csv'])

if uploaded_rain and uploaded_sewer and uploaded_coords:
    df_rain, df_sewer, df_coords = load_data(uploaded_rain, uploaded_sewer, uploaded_coords)
    st.sidebar.success("Đã tải dữ liệu thành công!")
    
    # TABS CHỨC NĂNG
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Phân tích Mưa (FFT)", "⚙️ Mô phỏng Thủy lực", "🧠 Trí tuệ Nhân tạo (AI)", "🗺️ Bản đồ Rủi ro"])

    # --- TAB 1: FFT ---
    with tab1:
        st.header("Phân tích Tín hiệu Mưa (Signal Processing)")
        if st.button("Chạy phân tích FFT"):
            raw_rain, freqs, power, max_rain = run_fft_analysis(df_rain)
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Miền Thời gian (Time Domain)")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(raw_rain, color='steelblue', alpha=0.7)
                ax.set_title(f"Chuỗi lượng mưa (Max: {max_rain} mm/h)")
                ax.set_ylabel("mm/h")
                st.pyplot(fig)
            
            with col2:
                st.subheader("Miền Tần số (Frequency Domain)")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(freqs, power, color='purple')
                ax.set_title("Phổ năng lượng (Power Spectrum)")
                ax.set_xlabel("Cycles/Hour")
                ax.set_xlim(0, 0.1) # Zoom vào tần số thấp
                st.pyplot(fig)
            
            st.info(f"**Nhận định:** Phân tích FFT giúp phát hiện các chu kỳ lặp lại của cơn mưa, từ đó giúp AI học được đặc tính của các trận mưa gây ngập.")

    # --- TAB 2: MÔ PHỎNG ---
    with tab2:
        st.header("Mô phỏng Vật lý (Physical Simulation)")
        
        col_input1, col_input2 = st.columns(2)
        with col_input1:
            target_rain = st.slider("Kịch bản mưa (mm/h)", min_value=10, max_value=150, value=73)
        with col_input2:
            k_factor = st.number_input("Hệ số K (Diện tích giả định)", value=6.0e-6, format="%.1e")

        if st.button("Chạy Mô phỏng"):
            df_sim = run_simulation(df_sewer.copy(), target_rain, k_factor)
            st.session_state['df_sim'] = df_sim # Lưu vào session để dùng cho tab khác
            
            flooded_count = len(df_sim[df_sim['Load_Ratio'] >= 1.0])
            risk_count = len(df_sim[(df_sim['Load_Ratio'] >= 0.8) & (df_sim['Load_Ratio'] < 1.0)])
            
            st.metric("Số điểm Ngập (Overload)", f"{flooded_count} cống", delta_color="inverse")
            st.metric("Số điểm Nguy cơ cao", f"{risk_count} cống", delta_color="off")
            
            st.dataframe(df_sim[['Pipe_ID', 'Diameter_Height_mm', 'Slope_permil', 'Critical_Intensity_mmh', 'Load_Ratio']].sort_values('Load_Ratio', ascending=False).head(10))

    # --- TAB 3: AI TRAINING ---
    with tab3:
        st.header("Huấn luyện AI (Random Forest)")
        
        if 'df_sim' in st.session_state:
            if st.button("Train Model AI"):
                with st.spinner("Đang huấn luyện Robot..."):
                    model, acc, importances = train_ai(st.session_state['df_sim'])
                
                if model:
                    st.success(f"Training hoàn tất! Độ chính xác: {acc*100:.2f}%")
                    
                    st.subheader("Yếu tố nào gây ngập chính? (Feature Importance)")
                    fig, ax = plt.subplots(figsize=(8, 5))
                    sns.barplot(data=importances, x='Importance', y='Feature', palette='viridis', ax=ax)
                    st.pyplot(fig)
                    
                    st.markdown("""
                    **Giải thích:** Biểu đồ trên cho thấy AI đánh giá yếu tố nào quan trọng nhất. 
                    Nếu **Diameter** hoặc **Slope** đứng đầu, điều đó phù hợp với lý thuyết thủy lực.
                    """)
                else:
                    st.warning("Chưa đủ số liệu mẫu ngập để train AI. Hãy tăng Kịch bản mưa ở Tab 2.")
        else:
            st.warning("Vui lòng chạy Mô phỏng ở Tab 2 trước.")

    # --- TAB 4: BẢN ĐỒ (ĐÃ SỬA LỖI HIỂN THỊ) ---
    with tab4:
        st.header("Bản đồ Rủi ro Tương tác (GIS)")
        
        if 'df_sim' in st.session_state:
            df_sim = st.session_state['df_sim']
            
            # --- BƯỚC 1: XỬ LÝ DỮ LIỆU ---
            with st.status("Đang xử lý dữ liệu bản đồ...", expanded=True) as status:
                
                # 1.1. Chuẩn hóa ID để Merge (Quan trọng!)
                # Chuyển hết về dạng Chuỗi (String) để đảm bảo ghép nối được
                df_sim['Pipe_ID'] = df_sim['Pipe_ID'].astype(str).str.strip()
                df_coords['Fac_No'] = df_coords['Fac_No'].astype(str).str.strip()
                
                # 1.2. Chuyển đổi tọa độ
                st.write("🔄 Đang chuyển đổi hệ tọa độ...")
                transformer = pyproj.Transformer.from_crs("EPSG:6670", "EPSG:4326", always_xy=True)
                
                def trans(r):
                    try: 
                        # X_first (Easting), Y_first (Northing)
                        x, y = r['X_first'], r['Y_first']
                        # Transform trả về (Lon, Lat) -> Folium cần (Lat, Lon)
                        lon, lat = transformer.transform(x, y)
                        return pd.Series([lat, lon])
                    except: return pd.Series([None, None])
                
                df_coords_proc = df_coords.copy()
                df_coords_proc[['Lat', 'Lon']] = df_coords_proc.apply(trans, axis=1)
                
                # 1.3. Ghép bảng (Merge)
                st.write("🔗 Đang ghép dữ liệu mô phỏng với tọa độ...")
                df_map = pd.merge(df_sim, df_coords_proc[['Fac_No', 'Lat', 'Lon']], 
                                  left_on='Pipe_ID', right_on='Fac_No', how='inner')
                
                # Lọc bỏ dòng không có tọa độ
                valid_map = df_map.dropna(subset=['Lat', 'Lon'])
                
                status.update(label="Xử lý xong!", state="complete", expanded=False)

            # --- BƯỚC 2: KIỂM TRA LỖI (DEBUG) ---
            col_check1, col_check2 = st.columns(2)
            col_check1.metric("Tổng số cống mô phỏng", len(df_sim))
            col_check2.metric("Số cống vẽ được lên bản đồ", len(valid_map))
            
            if len(valid_map) == 0:
                st.error("⚠️ LỖI: Không tìm thấy điểm nào để vẽ!")
                st.warning("""
                Nguyên nhân có thể:
                1. Mã cống (Pipe_ID) và Fac_No không khớp nhau (Ví dụ: 'K123' khác ' K123').
                2. File tọa độ Shinmachi không chứa các cống trong file mô phỏng.
                -> Hãy kiểm tra lại file Excel đầu vào.
                """)
                st.stop() # Dừng lại, không vẽ nữa

            # --- BƯỚC 3: VẼ BẢN ĐỒ ---
            # Lấy trung tâm bản đồ
            center_lat = valid_map['Lat'].mean()
            center_lon = valid_map['Lon'].mean()
            
            # Tạo map nền
            m = folium.Map(location=[center_lat, center_lon], zoom_start=15, tiles='CartoDB positron')
            
            # Layer Heatmap
            heat_data = valid_map[valid_map['Load_Ratio'] > 0.5][['Lat', 'Lon', 'Load_Ratio']].values.tolist()
            if heat_data:
                HeatMap(heat_data, radius=15, blur=10, 
                        gradient={0.4: 'blue', 0.65: 'lime', 1: 'red'}, name="Heatmap").add_to(m)
            
            # Layer Markers (Chỉ vẽ 500 điểm nặng nhất để tránh lag)
            top_risk = valid_map.sort_values('Load_Ratio', ascending=False).head(500)
            
            fg = folium.FeatureGroup(name="Cảnh báo")
            
            for _, row in top_risk.iterrows():
                r = row['Load_Ratio']
                if r < 0.5: continue
                
                # Màu sắc
                if r >= 1.0:
                    col, status_txt = '#d32f2f', 'NGẬP (OVERFLOW)'
                elif r >= 0.8:
                    col, status_txt = '#f57c00', 'NGUY CƠ CAO'
                else:
                    col, status_txt = '#fbc02d', 'CẢNH BÁO'
                
                popup_html = f"""
                <div style='width:150px'>
                    <b>ID:</b> {row['Pipe_ID']}<br>
                    <b>Trạng thái:</b> <span style='color:{col}'>{status_txt}</span><br>
                    <b>Tải:</b> {r*100:.0f}%
                </div>
                """
                
                folium.CircleMarker(
                    location=[row['Lat'], row['Lon']],
                    radius=5,
                    color=col,
                    fill=True,
                    fill_color=col,
                    fill_opacity=0.7,
                    popup=folium.Popup(popup_html, max_width=200),
                    tooltip=f"{status_txt}: {r*100:.0f}%"
                ).add_to(fg)
            
            fg.add_to(m)
            folium.LayerControl().add_to(m)
            
            # --- QUAN TRỌNG: LỆNH HIỂN THỊ LÊN STREAMLIT ---
            st_folium(m, width=1000, height=600)
            
        else:
            st.info("👈 Vui lòng quay lại Tab 2 và bấm nút 'Chạy Mô phỏng' trước.")

else:
    st.info("👈 Vui lòng tải lên 3 file dữ liệu ở thanh bên trái để bắt đầu.")
    st.markdown("1. `yahata_merged_hourly_final.xlsx` (Mưa)\n2. `Sewer_Processed_Phase1.xlsx` (Cống)\n3. `sewer_clean_shinmachi.xlsx` (Tọa độ)")