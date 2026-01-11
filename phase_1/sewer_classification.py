import pandas as pd

def process_sewer_data(input_file, output_file):
    print(f"Đang đọc file: {input_file} ...")
    
    # 1. Đọc file Excel
    # Lưu ý: Nếu file gốc có dòng tiêu đề tiếng Nhật ở dòng 2, 
    # bạn có thể cần thêm tham số header=1 hoặc header=0 tùy thực tế.
    # Ở đây tôi giả định tiêu đề nằm ở dòng đầu tiên.
    try:
        df = pd.read_excel(input_file)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file '{input_file}'. Hãy chắc chắn file nằm cùng thư mục với code.")
        return

    # 2. Định nghĩa danh sách cột CẦN THIẾT (Mapping)
    # Bên trái: Tên cột trong file gốc của bạn (Tiếng Anh hoặc Nhật - dựa trên dữ liệu bạn cung cấp)
    # Bên phải: Tên cột chuẩn hóa để dùng cho code sau này
    column_mapping = {
        # --- Định danh ---
        'Facility Number': 'Pipe_ID',              # Mã cống (Khóa chính)
        'Facility location': 'Location',           # Vị trí
        
        # --- Thông số Kỹ thuật (Defense) ---
        'Flow Method': 'Flow_Type',                # Loại dòng chảy (Tự nhiên/Áp lực)
        'Cross-sectional shape': 'Shape',          # Hình dạng (Tròn/Hộp)
        'Inner diameter height': 'Diameter_Height_mm', # Đường kính hoặc Chiều cao
        'Inner diameter upper width': 'Width_mm',  # Chiều rộng (cho cống hộp)
        'Slope': 'Slope_permil',                   # Độ dốc (Đơn vị phần nghìn)
        'Pipe material': 'Material',               # Vật liệu (để tính độ nhám)
        
        # --- Thủy văn (Load) ---
        'Each line area': 'Drainage_Area_ha',      # Diện tích lưu vực phụ trách
        
        # --- Rủi ro & Kiểm chứng ---
        'Construction year': 'Year_Built',         # Năm xây dựng (tính tuổi thọ)
        'Accident History 1': 'History_Flood_1',   # Lịch sử sự cố 1
        'Accident History 2': 'History_Flood_2',   # Lịch sử sự cố 2
        'Risk assessment': 'Existing_Risk_Score'   # Điểm rủi ro hiện tại (nếu có)
    }

    # 3. Kiểm tra xem các cột này có tồn tại trong file gốc không
    # Nếu file gốc dùng tiếng Nhật (ví dụ: '流下方法'), bạn cần sửa lại key bên trái ở trên
    existing_cols = [col for col in column_mapping.keys() if col in df.columns]
    missing_cols = [col for col in column_mapping.keys() if col not in df.columns]

    if missing_cols:
        print("\nCẢNH BÁO: Các cột sau không tìm thấy trong file gốc (hãy kiểm tra lại tên cột):")
        for col in missing_cols:
            print(f" - {col}")
        print("\nChương trình sẽ tiếp tục với các cột tìm thấy...")

    # 4. Trích xuất và Đổi tên
    df_clean = df[existing_cols].copy()
    df_clean = df_clean.rename(columns=column_mapping)

    # 5. Làm sạch sơ bộ (Data Cleaning)
    
    # Lọc bỏ các dòng không phải cống tự chảy (nếu cần thiết ngay bước này)
    # Ví dụ: Loại bỏ 'Pressure Pipe'
    if 'Flow_Type' in df_clean.columns:
        original_count = len(df_clean)
        # Giữ lại các dòng KHÔNG chứa chữ 'Pressure' (không phân biệt hoa thường)
        # Chuyển sang string trước khi kiểm tra để tránh lỗi NaN
        df_clean = df_clean[~df_clean['Flow_Type'].astype(str).str.contains('Pressure', case=False, na=False)]
        print(f"\nĐã lọc bỏ {original_count - len(df_clean)} đoạn cống áp lực (Pressure Pipes).")

    # Điền giá trị 0 cho chiều rộng nếu là NaN (thường xảy ra với cống tròn)
    if 'Width_mm' in df_clean.columns:
        df_clean['Width_mm'] = df_clean['Width_mm'].fillna(0)

    # 6. Xuất file mới
    print(f"\nĐang lưu file mới: {output_file} ...")
    df_clean.to_excel(output_file, index=False)
    print("HOÀN TẤT! File đã sẵn sàng cho Giai đoạn 2.")
    print("-" * 30)
    print(df_clean.head()) # In thử 5 dòng đầu

# --- CHẠY CHƯƠNG TRÌNH ---
if __name__ == "__main__":
    # Đặt tên file của bạn ở đây
    INPUT_FILE = 'Sewer.xlsx' 
    OUTPUT_FILE = 'Sewer_Processed_Phase1.xlsx'
    
    process_sewer_data(INPUT_FILE, OUTPUT_FILE)