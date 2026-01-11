import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
import pyproj
from sklearn.linear_model import LinearRegression
import os

# ================= CONFIGURATION =================
FILE_RAIN = os.path.join('weather', 'yahata_merged_hourly_final.xlsx')
FILE_SEWER_ATTR = 'Sewer_Processed_Phase1.xlsx'
FILE_COORDS = 'sewer_clean_shinmachi.xlsx' # Assuming you saved as xlsx based on previous context, if csv change extension
# Fallback to csv if xlsx not found handled in read_smart
if not os.path.exists(FILE_COORDS):
    FILE_COORDS = 'sewer_clean_shinmachi.csv'
    
OUTPUT_MAP = 'Kitakyushu_Flood_Risk_Map_Relatived.html'

# Constants
MANNING_N = 0.013 # Roughness coefficient (Concrete)
RUNOFF_C = 0.6    # Runoff coefficient (Urban mixed)

# --- CALIBRATION FACTOR ---
# Increase default k to reflect realistic drainage area for smaller pipes
# Old k ~ 4e-7. Adjusted k ~ 6e-6 (D300 -> 0.54ha)
K_DEFAULT_ADJUSTED = 6.0e-6 

def read_smart(filepath):
    """Smart read function (Excel/CSV, Encoding detection)"""
    if not os.path.exists(filepath): return None
    if filepath.endswith('.xlsx'): return pd.read_excel(filepath)
    for enc in ['utf-8', 'shift_jis', 'cp932']:
        try: return pd.read_csv(filepath, encoding=enc)
        except: continue
    return None

def load_data():
    print("\n1. --- READING DATA ---")
    df_rain = read_smart(FILE_RAIN)
    df_sewer = read_smart(FILE_SEWER_ATTR)
    df_coords = read_smart(FILE_COORDS)
    
    # Handle redundant Japanese headers if present
    if df_sewer is not None and len(df_sewer)>0 and '施設番号' in str(df_sewer.iloc[0,0]):
        df_sewer = df_sewer.drop(index=0).reset_index(drop=True)
        
    return df_rain, df_sewer, df_coords

def run_simulation_calibrated(df_rain, df_sewer):
    print("\n2. --- RUNNING HYDRAULIC SIMULATION (CALIBRATED) ---")
    
    # 1. Process Rainfall Data
    cols_rain = [c for c in df_rain.columns if 'precip' in c.lower() or 'rain' in c.lower() or 'mm' in c.lower()]
    rain_col = cols_rain[0] if cols_rain else df_rain.columns[2]
    df_rain[rain_col] = pd.to_numeric(df_rain[rain_col], errors='coerce').fillna(0)
    target_rain = df_rain[rain_col].max()
    print(f"   -> Max Rainfall Scenario: {target_rain} mm/h")

    # 2. Sewer Data Cleaning & Type Conversion
    num_cols = ['Diameter_Height_mm', 'Width_mm', 'Slope_permil', 'Drainage_Area_ha']
    for c in num_cols:
        if c in df_sewer.columns:
            df_sewer[c] = pd.to_numeric(df_sewer[c], errors='coerce').fillna(0)
        else: df_sewer[c] = 0

    # 3. Area Imputation - Using adjusted k factor
    # Logic: Impute missing drainage area to stress-test the network
    df_sewer['Calc_Area_ha'] = df_sewer.apply(
        lambda r: r['Drainage_Area_ha'] if r['Drainage_Area_ha'] > 0 else K_DEFAULT_ADJUSTED * (r['Diameter_Height_mm']**2), 
        axis=1
    )

    # 4. Hydraulic Calculations (Manning & Rational Method)
    def calc_metrics(row):
        try:
            s = max(row['Slope_permil']/1000.0, 0.001) # Min slope 0.1%
            d_m = row['Diameter_Height_mm']/1000.0
            if d_m <= 0: return 0, 9999
            
            # Cross-section Geometry
            if 'rectangular' in str(row.get('Shape','')).lower():
                w = row['Width_mm']/1000.0 if row['Width_mm']>0 else d_m
                A = w*d_m; P = 2*(w+d_m); R = A/P if P>0 else 0
            else: # Circular
                A = np.pi*(d_m/2)**2; R = d_m/4
            
            # Manning Equation: Q = (1/n) * A * R^(2/3) * S^(1/2)
            Q = (1/MANNING_N)*A*(R**(2/3))*np.sqrt(s)
            
            # Critical Rainfall Intensity (Rational Method Inverted)
            # I_crit = (360 * Q) / (C * Area)
            I_crit = (Q*360)/(RUNOFF_C*row['Calc_Area_ha']) if row['Calc_Area_ha']>1e-4 else 9999
            return Q, I_crit
        except: return 0, 9999

    res = df_sewer.apply(lambda r: calc_metrics(r), axis=1, result_type='expand')
    df_sewer['Max_Capacity_m3s'] = res[0]
    df_sewer['Critical_Intensity_mmh'] = res[1]
    
    # 5. Calculate Load Ratio
    # Load Ratio = Actual Rain / Critical Rain
    # Ratio >= 1.0 implies Hydraulic Failure (Overflow)
    df_sewer['Load_Ratio'] = target_rain / df_sewer['Critical_Intensity_mmh']
    
    return df_sewer, target_rain

def process_coords(df_coords):
    print("\n3. --- PROCESSING GEOSPATIAL DATA ---")
    try:
        # Transform from Japan Plane Rectangular CS Zone 2 (EPSG:6670) to WGS84 (EPSG:4326)
        transformer = pyproj.Transformer.from_crs("EPSG:6670", "EPSG:4326", always_xy=True)
    except: return df_coords
    
    def trans(r):
        try: 
            # Input: X (Easting), Y (Northing) -> Output: Lat, Lon
            return pd.Series(transformer.transform(r['X_first'], r['Y_first'])[::-1]) 
        except: return pd.Series([None, None])
        
    df_coords[['Lat', 'Lon']] = df_coords.apply(trans, axis=1)
    return df_coords

def generate_risk_map(df_merged, target_rain):
    print("\n4. --- GENERATING RISK MAP ---")
    valid = df_merged.dropna(subset=['Lat', 'Lon'])
    if valid.empty: return

    m = folium.Map(location=[valid['Lat'].mean(), valid['Lon'].mean()], zoom_start=15, tiles='CartoDB positron')

    # Visualization Logic
    
    # 1. Heatmap (Based on Hydraulic Load)
    # Filter: Load Ratio > 0.5
    heat_data = valid[valid['Load_Ratio'] > 0.5][['Lat', 'Lon', 'Load_Ratio']].values.tolist()
    HeatMap(heat_data, radius=18, blur=12, gradient={0.5: 'lime', 0.8: 'orange', 1.0: 'red'}).add_to(m)

    # 2. Markers (Risk Points)
    # Sort to show highest risk on top
    valid = valid.sort_values('Load_Ratio', ascending=True) 
    
    count_risk = 0
    for _, row in valid.iterrows():
        ratio = row['Load_Ratio']
        
        # Filter: Only show points with significant load (>50%)
        if ratio < 0.5: continue 
        
        count_risk += 1
        
        # Classification Logic
        if ratio >= 1.0:
            color = '#d32f2f' # Dark Red
            radius = 6
            status = f"OVERFLOW (Load: {ratio*100:.0f}%)"
            opacity = 0.5
        elif ratio >= 0.8:
            color = "#F37F13" # Orange
            radius = 5
            status = "HIGH RISK (>80%)"
            opacity = 0.4
        else: # 0.5 - 0.8
            color = "#fbe62d" # Yellow
            radius = 4
            status = "WARNING (>50%)"
            opacity = 0.3              

        # Popup Content (English Technical Terms)
        popup = f"""
        <div style="font-family: Arial, sans-serif; width: 250px;">
            <h4 style="color:{color}; margin:0; border-bottom:1px solid #ddd; padding-bottom:5px;">{status}</h4>
            <table style="width:100%; font-size:12px; margin-top:5px;">
                <tr>
                    <td><b>Pipe ID:</b></td>
                    <td style="text-align:right;">{row['Pipe_ID']}</td>
                </tr>
                <tr>
                    <td><b>Hydraulic Load:</b></td>
                    <td style="text-align:right;"><b>{ratio*100:.1f}%</b></td>
                </tr>
                <tr>
                    <td><b>Critical Intensity:</b></td>
                    <td style="text-align:right;">{row['Critical_Intensity_mmh']:.1f} mm/h</td>
                </tr>
            </table>
            <div style="margin-top:5px; font-size:11px; color:#666; text-align:center;">
                <i>Scenario: {target_rain} mm/h</i>
            </div>
        </div>
        """
        
        folium.CircleMarker(
            location=[row['Lat'], row['Lon']],
            radius=radius, color=color, fill=True, fill_color=color, fill_opacity=opacity,
            popup=folium.Popup(popup, max_width=300),
            tooltip=f"{status}"
        ).add_to(m)

    m.save(OUTPUT_MAP)
    print(f"   -> Plotted {count_risk} risk points (Load > 50%).")
    print(f"   -> Map saved to: {os.path.abspath(OUTPUT_MAP)}")

def main():
    df_rain, df_sewer, df_coords = load_data()
    if df_rain is None: return

    df_sewer, target_rain = run_simulation_calibrated(df_rain, df_sewer)
    df_coords = process_coords(df_coords)

    print("\n--- MERGING DATASETS ---")
    df_merged = pd.merge(df_sewer, df_coords[['Fac_No', 'Lat', 'Lon']], 
                         left_on='Pipe_ID', right_on='Fac_No', how='inner')
    print(f"   -> Number of mapped pipes: {len(df_merged)}")
    
    generate_risk_map(df_merged, target_rain)

if __name__ == "__main__":
    main()