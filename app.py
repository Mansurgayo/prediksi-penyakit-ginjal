import streamlit as st
import joblib
import pandas as pd

from model_utils import build_input_frame, FEATURE_COLUMNS

# ==========================
# Konfigurasi Halaman
# ==========================
st.set_page_config(
    page_title="Prediksi CKD",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================
# Load Model
# ==========================
@st.cache_resource(show_spinner=False)
def load_model():
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("svm_model.pkl")
    return scaler, model

scaler, model = load_model()

# ==========================
# Sidebar
# ==========================
menu = st.sidebar.radio(
    "Menu",
    [
        "🏠 Beranda",
        "🩺 Prediksi CKD",
        "📊 Informasi Model",
        "👨‍💻 Tentang"
    ],
    key="menu_selection"
)

# ==========================
# Beranda
# ==========================
if menu == "🏠 Beranda":
    st.title("🩺 Sistem Prediksi Chronic Kidney Disease (CKD)")
    st.write("""
    Selamat datang di aplikasi prediksi **Chronic Kidney Disease (CKD)** menggunakan
    algoritma **Support Vector Machine (SVM)**.

    Melalui aplikasi ini pengguna dapat memasukkan data pasien
    kemudian sistem akan memprediksi apakah pasien termasuk
    **CKD** atau **Non CKD**.
    """)
    st.info("Silakan pilih menu **Prediksi CKD** pada sidebar.")

# ==========================
# Prediksi
# ==========================
elif menu == "🩺 Prediksi CKD":
    st.title("🩺 Prediksi Chronic Kidney Disease (CKD)")
    st.write("Masukkan data pasien di bawah ini. Setelah menekan tombol prediksi, sistem akan menampilkan hasil klasifikasi.")


    if "show_result" not in st.session_state:
        st.session_state.show_result = False

    with st.form("prediction_form", clear_on_submit=False):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=0, max_value=120, value=45)
            bp = st.number_input("Blood Pressure", value=80)
            sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025])
            al = st.selectbox("Albumin", [0, 1, 2, 3, 4, 5])
            su = st.selectbox("Sugar", [0, 1, 2, 3, 4, 5])
            rbc = st.selectbox("Red Blood Cells", ["Normal", "Abnormal"], help="Normal / Abnormal")
            pc = st.selectbox("Pus Cell", ["Normal", "Abnormal"], help="Normal / Abnormal")
            pcc = st.selectbox("Pus Cell Clumps", ["Not Present", "Present"])
            ba = st.selectbox("Bacteria", ["Not Present", "Present"])
            bgr = st.number_input("Blood Glucose Random", value=121.0)
            bu = st.number_input("Blood Urea", value=36.0)
            sc = st.number_input("Serum Creatinine", value=1.2)

        with col2:
            sod = st.number_input("Sodium", value=138.0)
            pot = st.number_input("Potassium", value=4.5)
            hemo = st.number_input("Hemoglobin", value=15.0)
            pcv = st.number_input("Packed Cell Volume", value=44.0)
            wbcc = st.number_input("White Blood Cell Count", value=7800.0)
            rbcc = st.number_input("Red Blood Cell Count", value=5.2)
            htn = st.selectbox("Hypertension", ["No", "Yes"], help="No / Yes")
            dm = st.selectbox("Diabetes Mellitus", ["No", "Yes"], help="No / Yes")
            cad = st.selectbox("Coronary Artery Disease", ["No", "Yes"], help="No / Yes")
            appet = st.selectbox("Appetite", ["Good", "Poor"], help="Good / Poor")
            pe = st.selectbox("Pedal Edema", ["No", "Yes"], help="No / Yes")
            ane = st.selectbox("Anemia", ["No", "Yes"], help="No / Yes")

        col_submit, col_clear = st.columns([1, 1])
        with col_submit:
            submitted = st.form_submit_button("🔍 Prediksi", use_container_width=True)
        with col_clear:
            clear_result = st.form_submit_button("🗑️ Hapus Hasil", use_container_width=True)

    if clear_result:
        st.session_state.show_result = False
        st.rerun()

    if submitted:
        st.session_state.show_result = True
        input_df = build_input_frame(
            age,
            bp,
            sg,
            al,
            su,
            rbc,
            pc,
            pcc,
            ba,
            bgr,
            bu,
            sc,
            sod,
            pot,
            hemo,
            pcv,
            wbcc,
            rbcc,
            htn,
            dm,
            cad,
            appet,
            pe,
            ane,
        )

        input_scaled = scaler.transform(input_df[FEATURE_COLUMNS])
        prediction = model.predict(input_scaled)[0]

        try:
            proba = model.predict_proba(input_scaled)[0]
            if prediction == 0:
                confidence = proba[0] * 100
            else:
                confidence = proba[1] * 100
        except Exception:
            confidence = None

        if st.session_state.show_result:
            st.markdown("---")
            if prediction == 0:
                st.error("## 🩺 Hasil Prediksi: CKD (Chronic Kidney Disease)")
            else:
                st.success("## ✅ Hasil Prediksi: NON CKD")

            if confidence is not None:
                st.write(f"Confidence: {confidence:.2f}%")

                hasil = pd.DataFrame({
                    "Kelas": ["CKD", "NON CKD"],
                    "Probabilitas (%)": [
                        round(proba[0] * 100, 2),
                        round(proba[1] * 100, 2)
                    ]
                })

                st.write(hasil)

# ==========================
# Informasi Model
# ==========================
elif menu == "📊 Informasi Model":
    st.title("📊 Informasi Model")
    st.write("""
    - Support Vector Machine (SVM)
    - Data dinormalisasi menggunakan StandardScaler
    - Model disimpan dalam file:
        - scaler.pkl
        - svm_model.pkl
    """)

# ==========================
# Tentang
# ==========================
elif menu == "👨‍💻 Tentang":
    st.title("👨‍💻 Tentang")
    st.write("""
    ### Sistem Prediksi Chronic Kidney Disease (CKD)

    Aplikasi ini dibuat untuk membantu melakukan prediksi
    penyakit Chronic Kidney Disease menggunakan
    algoritma Support Vector Machine (SVM).

    **Program Studi**
    Sistem Informasi

    **Universitas**
    Universitas Abulyatama
    """)

