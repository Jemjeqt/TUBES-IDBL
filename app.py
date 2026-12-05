import joblib
import pandas as pd
import streamlit as st

FITUR_UKURAN = {
    'Area': 'Luas biji',
    'Perimeter': 'Keliling biji',
    'MajorAxisLength': 'Panjang sumbu terpanjang',
    'MinorAxisLength': 'Panjang sumbu terpendek',
    'ConvexArea': 'Luas bidang cembung terkecil yang membungkus biji',
    'EquivDiameter': 'Diameter lingkaran dengan luas yang sama dengan biji',
}

FITUR_BENTUK = {
    'AspectRation': 'Panjang dibagi lebar. Makin besar, biji makin lonjong',
    'Eccentricity': 'Tingkat kelonjongan bentuk elips biji',
    'Extent': 'Perbandingan luas biji dengan kotak pembatasnya',
    'Solidity': 'Luas biji dibagi luas bidang cembung. Makin dekat 1, tepi makin halus',
    'roundness': 'Tingkat kebulatan. Makin dekat 1, biji makin bulat',
    'Compactness': 'Tingkat kepadatan bentuk biji',
    'ShapeFactor1': 'Faktor bentuk 1',
    'ShapeFactor2': 'Faktor bentuk 2',
    'ShapeFactor3': 'Faktor bentuk 3',
    'ShapeFactor4': 'Faktor bentuk 4',
}

FITUR = list(FITUR_UKURAN) + list(FITUR_BENTUK)
URUTAN_MODEL = [
    'Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength',
    'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter',
    'Extent', 'Solidity', 'roundness', 'Compactness',
    'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4'
]

CIRI_CLUSTER = {
    0: "Biji berukuran kecil dengan bentuk paling bulat.",
    1: "Biji berukuran sangat besar. Pada data latih, cluster ini hampir seluruhnya varietas BOMBAY.",
    2: "Biji berukuran menengah dengan bentuk paling lonjong.",
}

PILIHAN_AWAL = "Nilai rata-rata seluruh biji"


@st.cache_resource
def muat_model():
    scaler = joblib.load('scaler_drybean.joblib')
    kmeans = joblib.load('kmeans_drybean.joblib')
    return scaler, kmeans


def hitung_contoh(scaler, kmeans):
    centroid = scaler.inverse_transform(kmeans.cluster_centers_)
    contoh = {PILIHAN_AWAL: dict(zip(URUTAN_MODEL, scaler.mean_))}
    for nomor, baris in enumerate(centroid):
        contoh[f"Biji khas Cluster {nomor}"] = dict(zip(URUTAN_MODEL, baris))
    return contoh


def terapkan_contoh():
    for fitur, nilai in CONTOH[st.session_state['pilihan_contoh']].items():
        st.session_state[fitur] = float(nilai)


def kolom_input(daftar_fitur):
    for fitur, keterangan in daftar_fitur.items():
        rata = float(scaler.mean_[URUTAN_MODEL.index(fitur)])
        st.number_input(
            fitur,
            key=fitur,
            help=keterangan,
            format="%.2f" if rata >= 100 else "%.6f",
        )


scaler, kmeans = muat_model()
CONTOH = hitung_contoh(scaler, kmeans)

for fitur, nilai in CONTOH[PILIHAN_AWAL].items():
    st.session_state.setdefault(fitur, float(nilai))

st.title("Segmentasi Biji Kacang Kering")
st.write(
    "Aplikasi ini menentukan sebuah biji kacang kering masuk ke kelompok (cluster) yang mana, "
    "berdasarkan ukuran dan bentuknya. Modelnya K-Means dengan 3 cluster."
)

st.subheader("Cara memakai")
st.markdown(
    "1. Pilih contoh biji di bawah, atau isi sendiri 16 nilai ukuran dan bentuk.\n"
    "2. Klik **Tentukan cluster**.\n"
    "3. Baca hasilnya di bagian bawah."
)

st.subheader("1. Isi data biji")
st.selectbox(
    "Mulai dari contoh",
    list(CONTOH),
    key='pilihan_contoh',
    on_change=terapkan_contoh,
    help="Memilih contoh akan mengisi semua kolom di bawah. Setelah itu nilainya bisa diubah.",
)

kiri, kanan = st.columns(2)
with kiri:
    st.markdown("**Ukuran biji**")
    kolom_input(FITUR_UKURAN)
with kanan:
    st.markdown("**Bentuk biji**")
    kolom_input(FITUR_BENTUK)

st.subheader("2. Tentukan cluster")
if st.button("Tentukan cluster", type="primary"):
    data_baru = pd.DataFrame(
        [{fitur: st.session_state[fitur] for fitur in URUTAN_MODEL}],
        columns=URUTAN_MODEL,
    )
    cluster = int(kmeans.predict(scaler.transform(data_baru))[0])

    st.subheader("3. Hasil")
    st.metric("Cluster biji ini", f"Cluster {cluster}")
    st.write(CIRI_CLUSTER.get(cluster, ""))

    with st.expander("Bandingkan dengan biji khas tiap cluster"):
        centroid = pd.DataFrame(
            scaler.inverse_transform(kmeans.cluster_centers_),
            columns=URUTAN_MODEL,
        ).round(4)
        centroid.index.name = 'Cluster'
        st.dataframe(centroid)
        st.caption("Tiap baris adalah nilai rata-rata biji pada cluster tersebut.")
