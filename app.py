import joblib
import pandas as pd
import streamlit as st

FEATURES = [
    'Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength',
    'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter',
    'Extent', 'Solidity', 'roundness', 'Compactness',
    'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4'
]

CIRI_CLUSTER = {
    0: "Ukuran kecil, bentuk paling bulat",
    1: "Ukuran sangat besar (didominasi varietas BOMBAY)",
    2: "Ukuran menengah, bentuk paling lonjong",
}


@st.cache_resource
def muat_model():
    scaler = joblib.load('scaler_drybean.joblib')
    kmeans = joblib.load('kmeans_drybean.joblib')
    return scaler, kmeans


scaler, kmeans = muat_model()

st.title("Segmentasi Biji Kacang Kering (K-Means)")
st.write(
    "Masukkan ukuran dan bentuk biji hasil pengolahan citra. "
    "Model K-Means akan menentukan biji tersebut masuk cluster yang mana."
)

nilai = {}
kolom_kiri, kolom_kanan = st.columns(2)
for i, fitur in enumerate(FEATURES):
    kolom = kolom_kiri if i % 2 == 0 else kolom_kanan
    nilai[fitur] = kolom.number_input(
        fitur,
        value=float(scaler.mean_[i]),
        format="%.6f"
    )

if st.button("Prediksi cluster"):
    data_baru = pd.DataFrame([nilai], columns=FEATURES)
    cluster = int(kmeans.predict(scaler.transform(data_baru))[0])

    st.success(f"Biji ini masuk Cluster {cluster}")
    st.write(CIRI_CLUSTER.get(cluster, ""))

    st.subheader("Centroid tiap cluster (satuan asli)")
    centroid = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=FEATURES
    ).round(4)
    centroid.index.name = 'Cluster'
    st.dataframe(centroid)
