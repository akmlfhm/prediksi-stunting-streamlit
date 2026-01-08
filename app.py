import streamlit as st
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Load Model dan Data
model = pickle.load(open('stunting_model.pkl', 'rb'))
le_gender = pickle.load(open('le_gender.pkl', 'rb'))
le_status = pickle.load(open('le_status.pkl', 'rb'))

# Pastikan file CSV ada untuk referensi grafik
file_path = 'data_balita.csv'
if os.path.exists(file_path):
    df_ref = pd.read_csv(file_path)
    df_ref.columns = df_ref.columns.str.strip()
else:
    df_ref = None

st.set_page_config(page_title="Sistem Pakar Stunting", layout="wide")

st.title("👶 Sistem Pakar Deteksi Stunting Balita")
st.markdown("---")

# Sidebar untuk input
st.sidebar.header("📝 Input Data Balita")
age = st.sidebar.number_input("Umur (Bulan)", 0, 60, 12)
gender = st.sidebar.selectbox("Jenis Kelamin", ["laki-laki", "perempuan"])
height = st.sidebar.number_input("Tinggi Badan (cm)", 30.0, 120.0, 70.0)

if st.sidebar.button("Proses Prediksi"):
    # --- LOGIKA PREDIKSI ---
    gender_encoded = le_gender.transform([gender])[0]
    input_data = np.array([[age, gender_encoded, height]])
    prediction = model.predict(input_data)
    res_label = le_status.inverse_transform(prediction)[0]

    # Kolom utama: Hasil dan Grafik
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Hasil Analisis AI")
        if "stunted" in res_label.lower():
            st.error(f"Status Gizi: {res_label.upper()}")
        else:
            st.success(f"Status Gizi: {res_label.upper()}")
        
        st.write(f"Berdasarkan data: Umur {age} bulan, {gender}, tinggi {height} cm.")
        
        # --- FITUR DOWNLOAD LAPORAN ---
        st.write("---")
        report_data = pd.DataFrame([{
            'Umur (Bulan)': age,
            'Jenis Kelamin': gender,
            'Tinggi (cm)': height,
            'Hasil Diagnosa': res_label
        }])
        csv = report_data.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Laporan (CSV)",
            data=csv,
            file_name=f'laporan_stunting_{age}bln.csv',
            mime='text/csv',
        )

    with col2:
        st.subheader("📈 Grafik Perbandingan")
        if df_ref is not None:
            normal_data = df_ref[df_ref['Status Gizi'] == 'normal'].groupby('Umur (bulan)')['Tinggi Badan (cm)'].mean()
            fig, ax = plt.subplots()
            ax.plot(normal_data.index, normal_data.values, label='Rata-rata Normal', color='green', linestyle='--')
            ax.scatter(age, height, color='red', label='Posisi Anak', s=100, zorder=5)
            ax.set_xlabel('Umur (Bulan)')
            ax.set_ylabel('Tinggi Badan (cm)')
            ax.legend()
            st.pyplot(fig)

    st.markdown("---")
    
    # --- VISUALISASI PENTINGNYA FITUR (FEATURE IMPORTANCE) ---
    st.subheader("🧠 Transparansi Model: Variabel Penentu")
    importance = model.feature_importances_
    features = ['Umur', 'Jenis Kelamin', 'Tinggi Badan']
    fi_df = pd.DataFrame({'Fitur': features, 'Kepentingan': importance}).sort_values('Kepentingan', ascending=True)
    
    fig_fi, ax_fi = plt.subplots(figsize=(8, 3))
    ax_fi.barh(fi_df['Fitur'], fi_df['Kepentingan'], color='skyblue')
    ax_fi.set_title("Variabel yang Paling Mempengaruhi Prediksi Sistem")
    st.pyplot(fig_fi)
    st.caption("Semakin panjang batang, semakin besar pengaruh variabel tersebut terhadap hasil diagnosa.")

# --- PENJELASAN PROSES PERHITUNGAN ALGORITMA ---
st.markdown("---")
with st.expander("🔍 Tahapan perhitungan dari hasil tersebut (Proses Algoritma)"):
    st.write("""
    Sistem ini menggunakan algoritma **Random Forest Classifier**. Berikut adalah tahapan perhitungannya:
    
    1. **Pembentukan Decision Trees:** Model terdiri dari 100 pohon keputusan (Trees). Setiap pohon mempelajari pola dari data historis (121.000 data).
    2. **Gini Impurity:** Di setiap cabang pohon, algoritma menghitung tingkat kemurnian data. Ia mencari pemisah terbaik (misal: 'Apakah tinggi badan < 65cm?') untuk mengelompokkan balita ke kategori status gizi yang tepat.
    3. **Bootstrap Aggregating (Bagging):** Setiap pohon dilatih pada sampel data yang berbeda secara acak untuk menghindari kesalahan prediksi (overfitting).
    4. **Majority Voting (Pemungutan Suara):** Saat Anda memasukkan data, ke-100 pohon akan memberikan jawaban masing-masing. Hasil akhir yang Anda lihat adalah **suara terbanyak** dari seluruh pohon tersebut.
    5. **Feature Importance (MDI):** Nilai kepentingan fitur dihitung berdasarkan seberapa banyak variabel tersebut (Umur/Tinggi) mampu mengurangi ketidakpastian (impurity) dalam seluruh pohon.
    """)