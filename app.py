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

BIJI_PER_VARIETAS = 50


@st.cache_resource
def muat_model():
    scaler = joblib.load('scaler_drybean.joblib')
    kmeans = joblib.load('kmeans_drybean.joblib')
    return scaler, kmeans


@st.cache_data
def muat_contoh():
    return pd.read_csv('contoh_biji.csv')


def isi_dari_contoh():
    biji = contoh[contoh['Class'] == st.session_state['varietas']].reset_index(drop=True)
    baris = biji.iloc[st.session_state['nomor_biji'] - 1]
    for fitur in URUTAN_MODEL:
        st.session_state[fitur] = float(baris[fitur])


def kolom_input(daftar_fitur):
    for fitur, keterangan in daftar_fitur.items():
        rata = float(scaler.mean_[URUTAN_MODEL.index(fitur)])
        st.number_input(
            fitur,
            key=fitur,
            help=keterangan,
            format="%.2f" if rata >= 100 else "%.6f",
        )


def baca_file(berkas):
    if berkas.name.lower().endswith('.csv'):
        return pd.read_csv(berkas)
    return pd.read_excel(berkas)


scaler, kmeans = muat_model()
contoh = muat_contoh()

if 'varietas' not in st.session_state:
    st.session_state['varietas'] = sorted(contoh['Class'].unique())[0]
    st.session_state['nomor_biji'] = 1
    isi_dari_contoh()

st.title("Segmentasi Biji Kacang Kering")
st.write(
    "Aplikasi ini menentukan biji kacang kering masuk ke kelompok (cluster) yang mana, "
    "berdasarkan ukuran dan bentuknya. Modelnya K-Means dengan 3 cluster."
)

tab_satu, tab_file = st.tabs(["Coba satu biji", "Unggah file"])

with tab_satu:
    st.markdown(
        "1. Pilih biji contoh dari dataset.\n"
        "2. Klik **Tentukan cluster**.\n"
        "3. Baca hasilnya. Nilai ukuran dan bentuk bisa diubah dulu lewat bagian di bawah."
    )

    kiri, kanan = st.columns(2)
    kiri.selectbox(
        "Varietas biji contoh",
        sorted(contoh['Class'].unique()),
        key='varietas',
        on_change=isi_dari_contoh,
        help="Varietas hanya dipakai untuk memilih biji contoh. Model tidak memakainya.",
    )
    kanan.number_input(
        f"Biji contoh ke- (1 sampai {BIJI_PER_VARIETAS})",
        min_value=1,
        max_value=BIJI_PER_VARIETAS,
        step=1,
        key='nomor_biji',
        on_change=isi_dari_contoh,
    )

    with st.expander("Lihat atau ubah 16 nilai ukuran dan bentuk biji"):
        kolom_ukuran, kolom_bentuk = st.columns(2)
        with kolom_ukuran:
            st.markdown("**Ukuran biji**")
            kolom_input(FITUR_UKURAN)
        with kolom_bentuk:
            st.markdown("**Bentuk biji**")
            kolom_input(FITUR_BENTUK)

    if st.button("Tentukan cluster", type="primary"):
        data_baru = pd.DataFrame(
            [{fitur: st.session_state[fitur] for fitur in URUTAN_MODEL}],
            columns=URUTAN_MODEL,
        )
        cluster = int(kmeans.predict(scaler.transform(data_baru))[0])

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

with tab_file:
    st.markdown(
        "1. Siapkan file CSV atau Excel dengan 16 kolom ukuran dan bentuk biji, "
        "dengan nama kolom yang sama seperti dataset. Kolom lain diabaikan.\n"
        "2. Unggah file di bawah.\n"
        "3. Lihat hasilnya, lalu unduh tabel yang sudah diberi kolom Cluster."
    )
    st.download_button(
        "Unduh contoh file",
        data=contoh.to_csv(index=False),
        file_name="contoh_biji.csv",
        mime="text/csv",
        help="Berisi 350 biji dari dataset. Kolom Class diabaikan oleh aplikasi.",
    )

    berkas = st.file_uploader("Unggah file CSV atau Excel", type=["csv", "xlsx"])
    if berkas is not None:
        try:
            tabel = baca_file(berkas)
        except Exception:
            st.error("File tidak bisa dibaca. Pastikan formatnya CSV atau Excel (.xlsx) yang valid.")
            st.stop()

        kolom_hilang = [fitur for fitur in URUTAN_MODEL if fitur not in tabel.columns]
        if kolom_hilang:
            st.error(
                "Kolom berikut tidak ditemukan: " + ", ".join(kolom_hilang)
                + ". Samakan nama kolom dengan contoh file, lalu unggah ulang."
            )
            st.stop()

        fitur_angka = tabel[URUTAN_MODEL].apply(pd.to_numeric, errors='coerce')
        baris_rusak = fitur_angka.isnull().any(axis=1)
        if baris_rusak.any():
            st.warning(
                f"{int(baris_rusak.sum())} baris dilewati karena ada nilai kosong atau bukan angka."
            )
        tabel = tabel[~baris_rusak].copy()
        fitur_angka = fitur_angka[~baris_rusak]

        if tabel.empty:
            st.error("Tidak ada baris yang valid. Periksa isi file, lalu unggah ulang.")
            st.stop()

        tabel['Cluster'] = kmeans.predict(scaler.transform(fitur_angka))

        st.subheader("Hasil")
        jumlah = tabel['Cluster'].value_counts().sort_index()
        kolom_jumlah = st.columns(len(jumlah))
        for kolom, (nomor, banyak) in zip(kolom_jumlah, jumlah.items()):
            kolom.metric(f"Cluster {nomor}", f"{banyak} biji")
        st.dataframe(tabel)
        st.download_button(
            "Unduh hasil (CSV)",
            data=tabel.to_csv(index=False),
            file_name="hasil_cluster_biji.csv",
            mime="text/csv",
        )
