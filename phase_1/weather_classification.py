import pandas as pd
import numpy as np

# --- 1. Load và Tiền xử lý dữ liệu ---
file_path = 'weather/yahata_merged_hourly_final.xlsx'
df = pd.read_excel(file_path)

# Chuyển đổi cột Datetime sang định dạng chuẩn và sắp xếp
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.sort_values('Datetime')

# Điền giá trị 0 cho dữ liệu mưa bị thiếu (giả định không mưa)
df['precipitation(mm)'] = df['precipitation(mm)'].fillna(0)

# --- 2. Feature Engineering: Tạo biến Mưa 24h trước (Antecedent Rain) ---
# Biến này rất quan trọng để đánh giá độ bão hòa của đất
df['rain_last_24h'] = df['precipitation(mm)'].rolling(window=24, closed='left').sum().fillna(0)

# --- 3. Thuật toán Tách Sự kiện Mưa (Event Separation) ---
# Quy tắc: Nếu tạnh mưa liên tục 6 tiếng (IETD) thì kết thúc sự kiện
IETD_HOURS = 6 

events = []
current_event = None
dry_hours_counter = 0

for index, row in df.iterrows():
    rain = row['precipitation(mm)']
    timestamp = row['Datetime']
    rain_24h = row['rain_last_24h']
    
    if rain > 0:
        if current_event is None:
            # Bắt đầu sự kiện mới
            current_event = {
                'start_time': timestamp,
                'end_time': None,
                'total_precipitation': rain,
                'max_hourly_intensity': rain, # Quan trọng nhất cho việc ngập tức thời
                'duration_hours': 1,
                'antecedent_rain_24h': rain_24h 
            }
            dry_hours_counter = 0
        else:
            # Tiếp tục sự kiện đang diễn ra
            current_event['total_precipitation'] += rain
            current_event['max_hourly_intensity'] = max(current_event['max_hourly_intensity'], rain)
            current_event['duration_hours'] += 1 + dry_hours_counter
            dry_hours_counter = 0 
            
    else: # Trời không mưa
        if current_event is not None:
            dry_hours_counter += 1
            if dry_hours_counter >= IETD_HOURS:
                # Kết thúc sự kiện
                current_event['end_time'] = timestamp - pd.Timedelta(hours=dry_hours_counter)
                events.append(current_event)
                current_event = None
                dry_hours_counter = 0

# Tạo DataFrame kết quả
events_df = pd.DataFrame(events)

# --- 4. Phân loại Mức độ Rủi ro (Risk Categorization) ---
# Tính ngưỡng dựa trên dữ liệu lịch sử 20 năm
threshold_extreme = events_df['max_hourly_intensity'].quantile(0.99) # Top 1% (Khoảng 34.7 mm/h)
threshold_heavy = events_df['max_hourly_intensity'].quantile(0.95)   # Top 5% (Khoảng 17.0 mm/h)

def classify_risk(intensity):
    if intensity >= threshold_extreme:
        return 'Extreme (Nguy cơ cao nhất)'
    elif intensity >= threshold_heavy:
        return 'Heavy (Nguy cơ cao)'
    else:
        return 'Normal (Bình thường)'

events_df['Risk_Level'] = events_df['max_hourly_intensity'].apply(classify_risk)

# --- 5. Xuất kết quả ---
print(f"Tổng số sự kiện mưa tách được: {len(events_df)}")
print(f"Ngưỡng Extreme (>99%): {threshold_extreme:.2f} mm/h")
print("\nTop 5 sự kiện mưa lớn nhất lịch sử:")
print(events_df.sort_values(by='max_hourly_intensity', ascending=False).head(10))
# save to xlsx
events_df.to_excel('rainfall_events_classified.xlsx', index=False)

# Bạn có thể lưu file này để dùng cho bước tiếp theo
# events_df.to_csv('processed_rainfall_events.csv', index=False)