import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

WARNA = {
    'Dangkal-lemah': '#6baed6',
    'Dangkal-kuat': '#d7301f',
    'Dalam-lemah': '#74a57f',
    'Dalam-kuat': '#6a3d9a',
}
WARNA_DBSCAN = {
    'Cluster utama': '#3fa88c',
    'Cluster kecil': '#e0a030',
    'Noise': '#8a9491',
}
NAMA_BULAN = [
    'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni',
    'Juli', 'Agustus', 'September', 'Oktober', 'November', 'Desember',
]
BATAS_TITIK_PETA = 5000


@st.cache_resource
def muat_model():
    scaler = joblib.load('scaler_gempa.joblib')
    paket = joblib.load('kmeans_gempa.joblib')
    return scaler, paket['model'], paket['nama']


@st.cache_data
def muat_riwayat():
    riwayat = pd.read_csv('riwayat_gempa.csv.gz', parse_dates=['datetime'])
    # Urutan baris dbscan_gempa.csv.gz sama dengan riwayat_gempa.csv.gz
    riwayat['cluster'] = pd.read_csv('dbscan_gempa.csv.gz')['cluster']
    riwayat['kelompok_dbscan'] = np.select(
        [riwayat['cluster'] == -1, riwayat['cluster'] == 0], ['Noise', 'Cluster utama'], 'Cluster kecil'
    )
    return riwayat


@st.cache_data
def muat_kota():
    return pd.read_csv('kota.csv', index_col='nama')


def jarak_km(lintang, bujur, titik):
    lat1, lon1 = np.radians(lintang), np.radians(bujur)
    lat2, lon2 = np.radians(titik['latitude']), np.radians(titik['longitude'])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def skala_warna():
    return alt.Scale(domain=list(WARNA), range=list(WARNA.values()))


scaler, kmeans, nama_cluster = muat_model()
riwayat = muat_riwayat()
kota = muat_kota()

st.title("Kelompok Gempa Indonesia")
st.write(
    "Gempa dikelompokkan berdasarkan kedalaman dan magnitudo. "
    "Aplikasi ini menampilkan gempa yang sudah tercatat, bukan memprediksi gempa."
)

model = st.selectbox("Model", ["K-Means", "DBSCAN"])
if model == "K-Means":
    kolom_kelompok, warna_kelompok = 'kelompok', WARNA
    kolom_tabel = {'kelompok': "Kelompok"}
    tab_riwayat, tab_cek = st.tabs(["Jelajah riwayat", "Cek kelompok"])
else:
    kolom_kelompok, warna_kelompok = 'kelompok_dbscan', WARNA_DBSCAN
    kolom_tabel = {'kelompok_dbscan': "Kelompok", 'cluster': "Nomor cluster"}
    tab_riwayat, tab_profil = st.tabs(["Jelajah riwayat", "Profil cluster"])

with tab_riwayat:
    kiri, kanan = st.columns(2)
    tempat = kiri.selectbox("Tempat", kota.index, index=kota.index.get_loc('Bandung'))
    radius = kanan.slider("Radius dari pusat kota (km)", 25, 300, 100, step=25)
    daftar_tahun = sorted(riwayat['datetime'].dt.year.unique(), reverse=True)
    tahun = kiri.selectbox("Tahun", daftar_tahun)
    bulan = kanan.selectbox("Bulan", ['Semua bulan'] + NAMA_BULAN)
    st.caption(
        f"Data {riwayat['datetime'].min():%d-%m-%Y} sampai {riwayat['datetime'].max():%d-%m-%Y}, "
        "waktu dalam WIB. Sumber: BMKG lewat Kaggle."
    )

    pilihan = riwayat[riwayat['datetime'].dt.year == tahun]
    if bulan != 'Semua bulan':
        pilihan = pilihan[pilihan['datetime'].dt.month == NAMA_BULAN.index(bulan) + 1]
    pusat = kota.loc[tempat]
    pilihan = pilihan.assign(jarak=jarak_km(pusat['latitude'], pusat['longitude'], pilihan).round(1))
    pilihan = pilihan[pilihan['jarak'] <= radius].sort_values('datetime', ascending=False)

    st.subheader(f"{len(pilihan):,} gempa dalam radius {radius} km dari {tempat}".replace(',', '.'))
    if pilihan.empty:
        st.info("Tidak ada gempa tercatat untuk pilihan ini. Perbesar radius atau ganti bulan.")
    else:
        jumlah = pilihan[kolom_kelompok].value_counts()
        for kolom, nama in zip(st.columns(len(warna_kelompok)), warna_kelompok):
            kolom.metric(nama, int(jumlah.get(nama, 0)))

        titik = pilihan.head(BATAS_TITIK_PETA)
        peta, legenda = st.columns([4, 1])
        peta.map(titik.assign(warna=titik[kolom_kelompok].map(warna_kelompok)), color='warna', size=1500)
        legenda.html("<div>Kelompok</div>" + "".join(
            '<div style="display:flex;align-items:center;gap:8px">'
            f'<span style="width:12px;height:12px;border-radius:50%;background:{warna}"></span>{nama}</div>'
            for nama, warna in warna_kelompok.items()
        ))
        if len(pilihan) > BATAS_TITIK_PETA:
            st.caption(f"Peta hanya menampilkan {BATAS_TITIK_PETA} gempa terbaru. Tabel memuat semuanya.")

        st.dataframe(
            pilihan[['datetime', 'location', 'jarak', 'depth', 'magnitude', *kolom_tabel]],
            hide_index=True,
            column_config={
                'datetime': st.column_config.DatetimeColumn("Waktu (WIB)", format="DD-MM-YYYY HH:mm"),
                'location': "Wilayah",
                'jarak': "Jarak (km)",
                'depth': "Kedalaman (km)",
                'magnitude': st.column_config.NumberColumn("Magnitudo", format="%.1f"),
                **kolom_tabel,
            },
        )

if model == "K-Means":
    with tab_cek:
        with st.form('cek'):
            kiri, kanan = st.columns(2)
            kedalaman = kiri.number_input("Kedalaman (km)", 0.0, 700.0, 10.0)
            magnitudo = kanan.number_input(
                "Magnitudo",
                float(riwayat['magnitude'].min()),
                float(riwayat['magnitude'].max()),
                5.0,
                step=0.1,
            )
            dikirim = st.form_submit_button("Cek kelompok", type="primary")

        if dikirim:
            data_baru = pd.DataFrame({'depth': [np.log1p(kedalaman)], 'magnitude': [magnitudo]})
            kelompok = nama_cluster[int(kmeans.predict(scaler.transform(data_baru))[0])]
            anggota = riwayat[riwayat['kelompok'] == kelompok]

            st.metric("Kelompok gempa ini", kelompok)
            st.write(
                f"Rata-rata kelompok ini: kedalaman {anggota['depth'].mean():.0f} km, "
                f"magnitudo {anggota['magnitude'].mean():.1f}."
            )

            contoh = riwayat.sample(4000, random_state=42)
            sumbu_x = alt.X('magnitude', title='Magnitudo')
            sumbu_y = alt.Y(
                'depth',
                title='Kedalaman (km)',
                scale=alt.Scale(type='symlog', reverse=True),
                axis=alt.Axis(values=[0, 5, 10, 30, 70, 150, 300, 700]),
            )
            latar = alt.Chart(contoh).mark_circle(size=18, opacity=0.4).encode(
                x=sumbu_x,
                y=sumbu_y,
                color=alt.Color('kelompok', scale=skala_warna(), title='Kelompok', legend=alt.Legend(symbolOpacity=1)),
            )
            masukan = alt.Chart(
                pd.DataFrame({'depth': [kedalaman], 'magnitude': [magnitudo]})
            ).mark_point(shape='diamond', size=250, filled=True, color='white').encode(x=sumbu_x, y=sumbu_y)
            st.altair_chart(latar + masukan)
            st.caption("Belah ketupat putih adalah input. Titik lain adalah sampel 4.000 gempa.")

        with st.expander("Arti tiap kelompok"):
            st.dataframe(
                riwayat.groupby('kelompok')[['depth', 'magnitude']].mean().round(1)
                .assign(jumlah=riwayat['kelompok'].value_counts())
                .rename(columns={'depth': 'Kedalaman rata-rata (km)', 'magnitude': 'Magnitudo rata-rata', 'jumlah': 'Jumlah gempa'})
            )
            st.caption(
                "Dangkal, dalam, lemah, dan kuat bersifat relatif antar kelompok pada data ini, "
                "bukan klasifikasi resmi BMKG."
            )
else:
    with tab_profil:
        persen = riwayat['kelompok_dbscan'].value_counts(normalize=True) * 100
        st.write(
            f"DBSCAN (eps 0,015 dan min_samples 20) membentuk {riwayat['cluster'].max() + 1} cluster. "
            f"Cluster utama memuat {persen['Cluster utama']:.0f}% gempa, "
            f"cluster kecil (gabungan {riwayat['cluster'].max()} cluster lainnya) {persen['Cluster kecil']:.0f}%, "
            f"dan noise {persen['Noise']:.0f}%. "
            "Noise adalah gempa yang tidak masuk kelompok padat mana pun, bukan data yang salah."
        )
        st.dataframe(
            riwayat.groupby('cluster').agg(
                jumlah=('depth', 'size'),
                kedalaman=('depth', 'mean'),
                magnitudo=('magnitude', 'mean'),
                magnitudo_min=('magnitude', 'min'),
                magnitudo_maks=('magnitude', 'max'),
            ).round(2).sort_values('jumlah', ascending=False),
            column_config={
                'cluster': "Nomor cluster",
                'jumlah': "Jumlah gempa",
                'kedalaman': "Kedalaman rata-rata (km)",
                'magnitudo': "Magnitudo rata-rata",
                'magnitudo_min': "Magnitudo terkecil",
                'magnitudo_maks': "Magnitudo terbesar",
            },
        )
        st.caption(
            "Nomor -1 adalah noise. Silhouette -0,71 pada sampel 5.000 gempa non-noise, "
            "jadi pemisahan antarcluster belum baik."
        )
