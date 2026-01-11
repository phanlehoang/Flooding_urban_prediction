import pandas as pd

# --- CẤU HÌNH ---
FILE_RAIN = 'Kitakyushu_Rain_Risk_Analysis.xlsx'       # Output của Phase 1
FILE_SEWER = 'Kitakyushu_Sewer_Defense_Analysis.xlsx'  # Output của Phase 2
OUTPUT_FILE = 'Kitakyushu_Flood_Simulation_WorstCase.xlsx'

# Kịch bản mô phỏng: Chọn trận mưa lớn nhất lịch sử
# (Bạn có thể sửa số này thành 59.5 nếu muốn mô phỏng trận lụt năm 2018)
TARGET_RAIN_INTENSITY = 73.0 

def main():
    print("1. Đang tải dữ liệu...")
    try:
        df_sewer = pd.read_excel(FILE_SEWER)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file dữ liệu Cống (Phase 2).")
        return

    print(f"2. Đang chạy mô phỏng với cường độ mưa: {TARGET_RAIN_INTENSITY} mm/h")
    
    # --- BƯỚC 1: XÁC ĐỊNH CỐNG QUÁ TẢI ---
    # Điều kiện ngập: Ngưỡng chịu đựng (Critical) < Mưa thực tế (Target)
    # Lọc bỏ các cống có Critical Intensity quá lớn (9999 - do diện tích = 0)
    
    # Tạo bản sao để tính toán
    df_sim = df_sewer[df_sewer['Critical_Intensity_mmh'] < 9000].copy()
    
    # Tính độ quá tải (Overflow Magnitude)
    # Nếu Mưa > Sức chịu -> Dương (Ngập). Nếu Mưa < Sức chịu -> Âm (An toàn)
    df_sim['Overload_Gap_mmh'] = TARGET_RAIN_INTENSITY - df_sim['Critical_Intensity_mmh']
    
    # Lọc lấy những cống bị ngập (Overload > 0)
    df_flood = df_sim[df_sim['Overload_Gap_mmh'] > 0].copy()
    
    # --- BƯỚC 2: TÍNH ĐIỂM RỦI RO (RISK SCORING) ---
    # Risk Score = Mức độ quá tải * Hệ số tổn thương (V)
    # Tạm thời giả định V = 1 cho tất cả (sẽ cập nhật nếu có bản đồ Landuse)
    # Bạn có thể tăng V cho các khu vực quan trọng nếu biết tên phường (Location)
    
    def calculate_vulnerability(location):
        # Ví dụ đơn giản: Tobata Ward là trung tâm -> V cao hơn
        if 'Tobata' in str(location):
            return 1.5
        return 1.0

    df_flood['V_Score'] = df_flood['Location'].apply(calculate_vulnerability)
    
    # Công thức R = P * I * V
    # Ở đây: P = 1 (vì sự kiện ĐANG xảy ra trong kịch bản)
    # I (Intensity) ~ Overload_Gap
    df_flood['Risk_Score'] = df_flood['Overload_Gap_mmh'] * df_flood['V_Score']

    # --- BƯỚC 3: PHÂN LOẠI MỨC ĐỘ ---
    def classify_severity(score):
        if score > 50: return 'Catastrophic (Thảm họa)'
        if score > 20: return 'Severe (Nghiêm trọng)'
        return 'Moderate (Trung bình)'

    df_flood['Severity_Level'] = df_flood['Risk_Score'].apply(classify_severity)

    # --- BƯỚC 4: XUẤT BÁO CÁO ---
    # Sắp xếp theo rủi ro giảm dần
    df_flood = df_flood.sort_values(by='Risk_Score', ascending=False)
    
    cols_export = ['Pipe_ID', 'Location', 'Shape', 'Diameter_Height_mm', 
                   'Critical_Intensity_mmh', 'Overload_Gap_mmh', 'Risk_Score', 'Severity_Level']
    
    print(f"3. Kết quả mô phỏng:")
    print(f"   - Tổng số cống kiểm tra: {len(df_sewer)}")
    print(f"   - Số lượng cống bị QUÁ TẢI: {len(df_flood)}")
    print(f"   - Tỷ lệ thất bại của hệ thống: {(len(df_flood)/len(df_sewer)*100):.2f}%")
    
    print(f"4. Đang xuất file báo cáo: {OUTPUT_FILE}")
    df_flood[cols_export].to_excel(OUTPUT_FILE, index=False)
    print("HOÀN TẤT.")

if __name__ == "__main__":
    main()