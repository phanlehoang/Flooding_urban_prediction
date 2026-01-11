import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# --- CẤU HÌNH ---
INPUT_FILE = 'Sewer_Processed_Phase1.xlsx'
OUTPUT_FILE = 'Kitakyushu_Sewer_Defense_Analysis.xlsx'

# Hằng số Manning (n)
MANNING_N = 0.013  # Bê tông
# Hệ số dòng chảy (C) cho công thức Rational (Khu vực đô thị hỗn hợp)
RUNOFF_COEFF_C = 0.6 

def calculate_manning_capacity(row):
    """Tính khả năng tải nước Q (m3/s) dựa trên hình dạng và độ dốc"""
    try:
        # Chuyển đổi độ dốc từ phần nghìn sang số thập phân
        # Nếu độ dốc < 1‰ (gần như bằng phẳng), gán tối thiểu 1‰ để nước chảy được
        slope_val = row['Slope_permil']
        if slope_val <= 0: slope_val = 1.0
        S = slope_val / 1000.0

        Q = 0
        
        # --- TRƯỜNG HỢP 1: CỐNG TRÒN (Circular) ---
        if 'circular' in str(row['Shape']).lower():
            # Đường kính D (m)
            D_m = row['Diameter_Height_mm'] / 1000.0
            if D_m <= 0: return 0
            
            # Diện tích mặt cắt A = pi * r^2
            A = np.pi * (D_m / 2)**2
            # Bán kính thủy lực R = D / 4 (khi chảy đầy)
            R = D_m / 4
            
            # Manning: Q = (1/n) * A * R^(2/3) * S^(1/2)
            Q = (1/MANNING_N) * A * np.power(R, 2/3) * np.sqrt(S)

        # --- TRƯỜNG HỢP 2: CỐNG HỘP (Rectangular/Box) ---
        elif 'rectangular' in str(row['Shape']).lower() or 'box' in str(row['Shape']).lower():
            H_m = row['Diameter_Height_mm'] / 1000.0
            W_m = row['Width_mm'] / 1000.0
            
            # Nếu thiếu chiều rộng, giả định là hình vuông (W = H)
            if W_m == 0: W_m = H_m
            
            if H_m <= 0 or W_m <= 0: return 0

            # Diện tích A
            A = W_m * H_m
            # Chu vi ướt P (khi chảy đầy) = 2*(W + H)
            P = 2 * (W_m + H_m)
            # Bán kính thủy lực R = A / P
            R = A / P if P > 0 else 0
            
            Q = (1/MANNING_N) * A * np.power(R, 2/3) * np.sqrt(S)
            
        # --- CÁC TRƯỜNG HỢP KHÁC ---
        else:
            # Tạm tính như cống tròn nếu hình dạng không xác định
            D_m = row['Diameter_Height_mm'] / 1000.0
            if D_m > 0:
                A = np.pi * (D_m / 2)**2
                R = D_m / 4
                Q = (1/MANNING_N) * A * np.power(R, 2/3) * np.sqrt(S)
        
        return Q

    except Exception as e:
        return 0

def main():
    print(f"1. Đang đọc dữ liệu từ {INPUT_FILE}...")
    try:
        df = pd.read_excel(INPUT_FILE)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file đầu vào!")
        return

    # --- BƯỚC 1: LÀM SẠCH DỮ LIỆU ---
    # Chuyển đổi các cột số
    numeric_cols = ['Diameter_Height_mm', 'Width_mm', 'Slope_permil', 'Drainage_Area_ha']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    print("2. Đang xử lý dữ liệu thiếu (Drainage Area Imputation)...")
    # Lấy dữ liệu mẫu chuẩn (những cống có đủ thông tin Diện tích & Đường kính) để học quy luật
    valid_data = df[(df['Drainage_Area_ha'] > 0) & (df['Diameter_Height_mm'] > 0)]
    
    k_coeff = 0
    if len(valid_data) > 10:
        # Hồi quy tuyến tính: Area = k * (Diameter)^2
        # (Cống càng to, diện tích phục vụ càng lớn theo hàm bậc 2)
        X = valid_data['Diameter_Height_mm'].values.reshape(-1, 1) ** 2
        y = valid_data['Drainage_Area_ha'].values
        model = LinearRegression(fit_intercept=False)
        model.fit(X, y)
        k_coeff = model.coef_[0]
        print(f"   -> Đã tìm thấy hệ số hồi quy k = {k_coeff:.2e}")
    else:
        k_coeff = 4.0e-7 # Giá trị mặc định nếu không đủ dữ liệu
        print("   -> Không đủ dữ liệu mẫu, sử dụng hệ số mặc định.")

    # Hàm điền khuyết
    def impute_area(row):
        if row['Drainage_Area_ha'] > 0:
            return row['Drainage_Area_ha']
        else:
            return k_coeff * (row['Diameter_Height_mm'] ** 2)

    df['Drainage_Area_Calc_ha'] = df.apply(impute_area, axis=1)

    # --- BƯỚC 2: TÍNH TOÁN THỦY LỰC (MANNING) ---
    print("3. Đang tính toán năng lực thoát nước (Manning Formula)...")
    df['Max_Capacity_m3s'] = df.apply(calculate_manning_capacity, axis=1)

    # --- BƯỚC 3: TÍNH NGƯỠNG MƯA GIỚI HẠN (CRITICAL RAINFALL) ---
    print("4. Đang xác định ngưỡng mưa gây ngập (Critical Intensity)...")
    # Công thức Rational đảo ngược: I = (Q * 360) / (C * A)
    # Q: m3/s, A: ha, I: mm/h
    # (Hệ số 360 là hằng số chuyển đổi đơn vị chuẩn)
    
    def get_critical_rain(row):
        Q = row['Max_Capacity_m3s']
        A = row['Drainage_Area_Calc_ha']
        
        if A <= 0.001: return 9999 # Diện tích quá nhỏ -> Coi như không bao giờ ngập
        
        I_crit = (Q * 360) / (RUNOFF_COEFF_C * A)
        return I_crit

    df['Critical_Intensity_mmh'] = df.apply(get_critical_rain, axis=1)

    # --- BƯỚC 4: XUẤT KẾT QUẢ ---
    # Chọn các cột quan trọng để xuất
    final_cols = [
        'Pipe_ID', 'Location', 'Shape', 'Diameter_Height_mm', 'Slope_permil',
        'Drainage_Area_Calc_ha', 'Max_Capacity_m3s', 'Critical_Intensity_mmh',
        'Year_Built', 'History_Flood_1', 'History_Flood_2'
    ]
    
    df_final = df[final_cols].copy()
    
    # Làm tròn số cho đẹp
    df_final['Max_Capacity_m3s'] = df_final['Max_Capacity_m3s'].round(3)
    df_final['Critical_Intensity_mmh'] = df_final['Critical_Intensity_mmh'].round(1)
    df_final['Drainage_Area_Calc_ha'] = df_final['Drainage_Area_Calc_ha'].round(4)

    print(f"5. Đang lưu kết quả vào {OUTPUT_FILE}...")
    df_final.to_excel(OUTPUT_FILE, index=False)
    print("HOÀN TẤT! File đã sẵn sàng.")

if __name__ == "__main__":
    main()