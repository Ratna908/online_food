import streamlit as st
import pandas as pd
import joblib

# Load model dan preprocessor
model = joblib.load('model_uas.pkl')
preprocessor = joblib.load('preprocessor.pkl')

# Daftar fitur sesuai preprocessor
numerical_features = ['Age', 'Family size', 'latitude', 'longitude']
categorical_features = ['Gender', 'Marital Status', 'Occupation', 'Monthly Income', 'Educational Qualifications', 'Feedback']

# Input user numerik
age = st.number_input('Umur', min_value=18, max_value=100, value=30)
family_size = st.number_input('Jumlah Anggota Keluarga', min_value=1, max_value=20, value=3)
latitude = st.number_input('Latitude', format="%.6f", value=0.0)
longitude = st.number_input('Longitude', format="%.6f", value=0.0)

# Input user kategorikal (beri pilihan manual atau bisa ambil dari data asli)
gender = st.selectbox('Jenis Kelamin', ['Male', 'Female'])  # ganti sesuai data asli
marital_status = st.selectbox('Status Pernikahan', ['Single', 'Married', 'Divorced'])  # ganti sesuai data asli
occupation = st.selectbox('Pekerjaan', ['Job1', 'Job2', 'Job3'])  # ganti sesuai data asli
monthly_income = st.selectbox('Pendapatan Bulanan', ['Low', 'Medium', 'High'])  # ganti sesuai data asli
educational_qualifications = st.selectbox('Tingkat Pendidikan', ['High School', 'Bachelor', 'Master'])  # ganti sesuai data asli
feedback = st.selectbox('Feedback', ['Positive', 'Neutral', 'Negative'])  # ganti sesuai data asli

# Buat dict input
input_dict = {
    'Age': age,
    'Family size': family_size,
    'latitude': latitude,
    'longitude': longitude,
    'Gender': gender,
    'Marital Status': marital_status,
    'Occupation': occupation,
    'Monthly Income': monthly_income,
    'Educational Qualifications': educational_qualifications,
    'Feedback': feedback
}

input_df = pd.DataFrame([input_dict])

# Tombol prediksi
if st.button('Prediksi'):
    try:
        # Transform input dengan preprocessor
        X_processed = preprocessor.transform(input_df)
        prediction = model.predict(X_processed)
        st.success(f'Hasil Prediksi: {prediction[0]}')
    except Exception as e:
        st.error(f"Terjadi error saat prediksi: {e}")
