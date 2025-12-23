import streamlit as st
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Model dan Data (Load dataset juga untuk referensi grafik)
model = pickle.load(open('stunting_model.pkl', 'rb'))
le_gender = pickle.load(open('le_gender.pkl', 'rb'))
le_status = pickle.load(open('le_status.pkl', 'rb'))

# Load dataset asli untuk mengambil nilai rata-rata (Pastikan file csv ada di folder yang sama)
df_ref = pd.read_csv('data_balita.csv')
df_ref.columns = df_ref.columns.str.strip()

st.set_page_config(page_title="Prediksi Stunting", layout="wide")

st.title("👶 Sistem Pakar Deteksi Stunting Balita")

# Sidebar untuk input
st.sidebar.header("Input Data Balita")
age = st.sidebar.number_input("Umur (Bulan)", 0, 60, 12)
gender = st.sidebar.selectbox("Jenis Kelamin", ["laki-laki", "perempuan"])
height = st.sidebar.number_input("Tinggi Badan (cm)", 30.0, 120.0, 70.0)

if st.sidebar.button("Proses Prediksi"):
    # Logika Prediksi
    gender_encoded = le_gender.transform([gender])[0]
    input_data = np.array([[age, gender_encoded, height]])
    prediction = model.predict(input_data)
    res_label = le_status.inverse_transform(prediction)[0]

    # Layout kolom untuk hasil dan grafik
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Hasil Analisis AI")
        if "stunted" in res_label.lower():
            st.error(f"Status: {res_label}")
        else:
            st.success(f"Status: {res_label}")
        
        st.write(f"Berdasarkan input: Umur {age} bulan, {gender}, dengan tinggi {height} cm.")

    with col2:
        st.subheader("Grafik Perbandingan")
        # Mengambil data rata-rata tinggi badan normal dari dataset sebagai referensi
        normal_data = df_ref[df_ref['Status Gizi'] == 'normal'].groupby('Umur (bulan)')['Tinggi Badan (cm)'].mean()
        
        fig, ax = plt.subplots()
        ax.plot(normal_data.index, normal_data.values, label='Rata-rata Normal', color='green', linestyle='--')
        ax.scatter(age, height, color='red', label='Input Balita', s=100)
        ax.set_xlabel('Umur (Bulan)')
        ax.set_ylabel('Tinggi Badan (cm)')
        ax.legend()
        st.pyplot(fig)

#python -m streamlit run app.py