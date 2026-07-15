import pickle
import pandas as pd
import streamlit as st

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Prediksi Customer Churn E-Commerce",
    page_icon="🛒",
    layout="centered"
)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    with open("best_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# ============================================================
# HEADER
# ============================================================
st.title("🛒 Prediksi Customer Churn E-Commerce")
st.markdown(
    """
    Aplikasi ini memprediksi apakah seorang pelanggan **berpotensi churn**
    (berhenti berlangganan/bertransaksi) berdasarkan profil dan perilaku
    transaksinya, menggunakan model machine learning yang telah dilatih
    pada dataset E-Commerce Customer Churn.

    Isi data pelanggan di bawah ini, lalu klik **Prediksi**.
    """
)

st.divider()

# ============================================================
# FORM INPUT
# ============================================================
with st.form("churn_form"):

    st.subheader("📋 Profil Pelanggan")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        marital_status = st.selectbox("Status Pernikahan", ["Single", "Married", "Divorced"])
        preferred_login_device = st.selectbox("Perangkat Login Favorit", ["Mobile Phone", "Computer"])
        city_tier = st.selectbox("City Tier", [1, 2, 3], index=0)

    with col2:
        preferred_payment_mode = st.selectbox(
            "Metode Pembayaran Favorit",
            ["Debit Card", "Credit Card", "E wallet", "UPI", "Cash on Delivery"]
        )
        prefered_order_cat = st.selectbox(
            "Kategori Pesanan Favorit",
            ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"]
        )
        number_of_address = st.number_input("Jumlah Alamat Terdaftar", min_value=1, max_value=30, value=3)
        number_of_device = st.number_input("Jumlah Perangkat Terdaftar", min_value=1, max_value=10, value=4)

    st.subheader("📊 Perilaku & Transaksi")
    col3, col4 = st.columns(2)

    with col3:
        tenure = st.slider("Tenure - Lama Berlangganan (bulan)", 0, 61, 9)
        warehouse_to_home = st.slider("Jarak Gudang ke Rumah (km)", 5, 130, 14)
        hour_spend_on_app = st.slider("Jam Penggunaan Aplikasi per Hari", 0.0, 5.0, 3.0, step=0.5)
        satisfaction_score = st.slider("Skor Kepuasan (1-5)", 1, 5, 3)
        day_since_last_order = st.slider("Hari Sejak Pesanan Terakhir", 0, 46, 3)

    with col4:
        order_amount_hike = st.slider("Kenaikan Nilai Pesanan dari Tahun Lalu (%)", 11, 26, 15)
        coupon_used = st.slider("Jumlah Kupon Digunakan (bulan lalu)", 0, 16, 1)
        order_count = st.slider("Jumlah Pesanan (bulan lalu)", 1, 16, 2)
        cashback_amount = st.slider("Rata-rata Cashback", 0.0, 325.0, 163.0)
        complain = st.radio("Pernah Mengajukan Komplain?", ["Tidak", "Ya"], horizontal=True)

    submitted = st.form_submit_button("🔍 Prediksi", use_container_width=True)

# ============================================================
# PREDIKSI
# ============================================================
if submitted:
    input_data = pd.DataFrame([{
        "Tenure": tenure,
        "PreferredLoginDevice": preferred_login_device,
        "CityTier": city_tier,
        "WarehouseToHome": warehouse_to_home,
        "PreferredPaymentMode": preferred_payment_mode,
        "Gender": gender,
        "HourSpendOnApp": hour_spend_on_app,
        "NumberOfDeviceRegistered": number_of_device,
        "PreferedOrderCat": prefered_order_cat,
        "SatisfactionScore": satisfaction_score,
        "MaritalStatus": marital_status,
        "NumberOfAddress": number_of_address,
        "Complain": 1 if complain == "Ya" else 0,
        "OrderAmountHikeFromlastYear": order_amount_hike,
        "CouponUsed": coupon_used,
        "OrderCount": order_count,
        "DaySinceLastOrder": day_since_last_order,
        "CashbackAmount": cashback_amount,
    }])

    prediction = model.predict(input_data)[0]

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_data)[0][1]
    elif hasattr(model, "decision_function"):
        proba = model.decision_function(input_data)[0]

    st.divider()
    st.subheader("📌 Hasil Prediksi")

    if prediction == 1:
        st.error("⚠️ Pelanggan ini **BERPOTENSI CHURN**")
        st.markdown(
            "Disarankan tim **Marketing/CRM** memberikan perhatian retensi "
            "khusus, misalnya penawaran diskon, cashback tambahan, atau "
            "komunikasi personal kepada pelanggan ini."
        )
    else:
        st.success("✅ Pelanggan ini **DIPREDIKSI TETAP LOYAL** (tidak churn)")
        st.markdown(
            "Pelanggan menunjukkan perilaku yang cenderung stabil. "
            "Tetap pertahankan kualitas layanan yang sudah baik."
        )

    if proba is not None:
        st.metric("Probabilitas Churn", f"{proba*100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))

    with st.expander("Lihat data input yang digunakan"):
        st.dataframe(input_data.T.rename(columns={0: "Nilai"}))

st.divider()
st.caption(
    "Model: dilatih menggunakan pipeline preprocessing (imputer, scaler, "
    "encoder) dan algoritma klasifikasi terbaik hasil benchmarking pada "
    "notebook *Tugas Kelompok - Prediksi Customer Churn E-Commerce*."
)
