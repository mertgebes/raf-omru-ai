import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Raf Ömrü Tahmin Sistemi", layout="wide")
st.title("Yapay Zekâ Destekli Raf Ömrü Tahmin Sistemi")
st.caption("Akademik karar destek prototipi — yöntem gösterimi amaçlıdır.")

PRODUCTS = {
    "Ayran": (4.5, 1.5, 60),
    "Yoğurt": (4.2, 2.5, 90),
    "Süt": (6.7, 1.0, 14),
    "Kefir": (4.4, 1.8, 45),
    "Meyve Suyu": (3.8, 1.2, 120),
    "Gazlı İçecek": (3.2, 0.9, 180),
    "Sos": (4.3, 2.0, 120),
    "Ketçap": (3.6, 2.8, 365),
    "Mayonez": (4.0, 3.5, 180),
    "Salata Sosu": (4.1, 2.2, 150),
    "Smoothie": (4.0, 1.6, 7),
}

@st.cache_data
def generate_data(product: str, days: int) -> pd.DataFrame:
    base_pH, base_visc, shelf_base = PRODUCTS[product]
    rng = np.random.default_rng(42)
    t = np.arange(days)

    pH = base_pH - 0.002 * t + rng.normal(0, 0.02, days)
    viscosity = base_visc + 0.003 * t + rng.normal(0, 0.04, days)
    temperature = 4 + rng.normal(0, 0.5, days)
    humidity = 70 + rng.normal(0, 3, days)

    degradation = (base_pH - pH) * 4 + np.maximum(temperature - 4, 0) * 1.5
    shelf_life = np.maximum(0, shelf_base - t - degradation)

    return pd.DataFrame({
        "pH": pH,
        "Viskozite": viscosity,
        "Sıcaklık": temperature,
        "Nem": humidity,
        "Raf_Omru": shelf_life
    })

st.sidebar.header("Sistem Ayarları")
product = st.sidebar.selectbox("Ürün Seçimi", list(PRODUCTS.keys()))
days = st.sidebar.slider("Gözlem Süresi (gün)", 30, 200, 90)
model_type = st.sidebar.radio("Model Seçimi", ["Linear Regression", "SVR", "ANN"])

df = generate_data(product, days)
X = df.drop("Raf_Omru", axis=1)
y = df["Raf_Omru"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

if model_type == "Linear Regression":
    model = LinearRegression()
elif model_type == "SVR":
    model = SVR(C=2.0, gamma=0.1)
else:
    model = MLPRegressor(
        hidden_layer_sizes=(60,),
        max_iter=4000,
        early_stopping=True,
        learning_rate_init=0.001,
        solver="adam",
        random_state=42,
        n_iter_no_change=20
    )

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("model", model)
])

pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
r2 = float(r2_score(y_test, preds))

st.subheader("📊 Sistem Özeti")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Ürün", product)
c2.metric("Model", model_type)
c3.metric("MAE", f"{mae:.2f} gün")
c4.metric("R²", f"{r2:.3f}")

st.divider()
st.subheader("📈 Sensör Verilerinin Zamana Bağlı Değişimi")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(df["pH"], color="green", linewidth=2)
ax[0].set_title("pH Değişimi")
ax[0].set_xlabel("Gün")
ax[0].set_ylabel("pH")

ax[1].plot(df["Viskozite"], color="purple", linewidth=2)
ax[1].set_title("Viskozite Değişimi")
ax[1].set_xlabel("Gün")
ax[1].set_ylabel("Viskozite")

st.pyplot(fig)

st.subheader("🔍 Son Ölçümler")
st.dataframe(df.tail(10), use_container_width=True)

st.info(
    "Bu arayüz, sensör verileri kullanılarak raf ömrü tahminini "
    "farklı makine öğrenmesi modelleriyle karşılaştırmalı olarak sunan "
    "akademik bir karar destek prototipidir."
)
