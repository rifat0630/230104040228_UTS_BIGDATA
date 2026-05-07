# 230104040228_UTS_BIGDATA

## Smart Energy Consumption Analytics
Project ini dibuat untuk Ujian Tengah Semester mata kuliah **Teknologi Big Data**.  
Sistem ini menerapkan pipeline Big Data untuk menganalisis konsumsi energi dari beberapa sektor menggunakan **PySpark**, **Parquet**, **Streamlit**, **Plotly**, dan **Linear Regression**.

## Identitas
- NIM: 230104040228
- Nama Project: UTS_BIGDATA_ENERGY_230104040228
- Tema: Smart Energy Consumption Analytics
- Studi Kasus: Monitoring konsumsi energi berbasis sensor digital

## Teknologi yang Digunakan
- Python
- PySpark
- Parquet
- Streamlit
- Plotly
- Pandas
- Scikit-Learn

## Struktur Project
230104040228_UTS_BIGDATA/
├── main_uts_230104040228.py
├── dashboard_230104040228.py
├── requirements.txt
├── README.md
├── output/
│   ├── energy_total/
│   ├── energy_time/
│   └── ml_energy/
└── screenshots/
```

## Deskripsi Project
Project ini membuat simulasi data konsumsi energi dari tiga sektor, yaitu:
- Industrial_A
- Industrial_B
- Residential_C
Data dibuat selama 150 menit dengan nilai konsumsi energi secara acak. Data tersebut kemudian diproses menggunakan PySpark untuk menghasilkan total konsumsi per sektor, agregasi konsumsi tiap 10 menit, dan dataset forecasting berdasarkan jam.

## Cara Menjalankan Program Utama
Jalankan perintah berikut:
```bash
python3 main_uts_230104040228.py

Program utama akan menjalankan proses berikut:
1. Generate dummy data konsumsi energi
2. Membuat SparkSession
3. Melakukan transformasi data dengan PySpark
4. Menghitung total konsumsi energi per sektor
5. Membuat agregasi konsumsi energi tiap 10 menit
6. Membuat dataset forecasting berdasarkan jam
7. Menyimpan hasil ke format Parquet

## Output Parquet
Hasil pemrosesan data disimpan ke folder berikut:
output/energy_total
output/energy_time
output/ml_energy
Setiap folder berisi file Parquet hasil pemrosesan Spark.

## Cara Menjalankan Dashboard
Jalankan perintah berikut:
```bash
python3 -m streamlit run dashboard_230104040228.py

Dashboard akan menampilkan:
- Filter sektor
- KPI total konsumsi energi
- Grafik tren konsumsi energi
- Grafik perbandingan konsumsi per sektor
- Forecasting konsumsi energi menggunakan Linear Regression
- Data hasil output Parquet

## Machine Learning
Model yang digunakan adalah **Linear Regression** dari Scikit-Learn.
Input model:
```text
hour

Output model:
```text
power_usage

Model digunakan untuk memprediksi konsumsi energi berdasarkan jam yang dipilih oleh pengguna pada dashboard.
## Analisis Singkat
Berdasarkan hasil pengolahan data, sistem berhasil menampilkan konsumsi energi dari tiga sektor, yaitu **Industrial_A**, **Industrial_B**, dan **Residential_C**. Data yang digunakan berjumlah 450 baris, berasal dari 150 menit pemantauan pada tiga sektor.
Hasil analisis menunjukkan bahwa konsumsi energi setiap sektor berbeda dan mengalami perubahan pada setiap interval waktu. Hal ini menunjukkan bahwa penggunaan energi tidak selalu stabil, tetapi dapat berubah sesuai aktivitas pada masing-masing sektor.
Selain menampilkan data konsumsi, sistem juga melakukan forecasting menggunakan **Linear Regression** berdasarkan jam. Secara keseluruhan, pipeline berhasil berjalan mulai dari pembuatan data, pemrosesan PySpark, penyimpanan Parquet, visualisasi dashboard, hingga prediksi konsumsi energi.

## Checklist Fitur
- PySpark berhasil dijalankan
- File Parquet berhasil dibuat
- Dashboard Streamlit berjalan
- Grafik Plotly tampil
- Forecasting Linear Regression berjalan
- Filter sektor berfungsi
