import os
import sys
import random
from datetime import datetime, timedelta

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    hour,
    sum as spark_sum,
    window
)

def create_spark_session():
    """
    Membuat SparkSession untuk menjalankan proses Big Data.
    local[1] digunakan agar lebih stabil di Windows/PowerShell.
    """
    spark = (
        SparkSession.builder
        .appName("UTS_BIGDATA_ENERGY_230104040228")
        .master("local[1]")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .config("spark.sql.shuffle.partitions", "1")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")
    return spark


def generate_dummy_energy_data():
    """
    Generate dummy data sensor energi.

    Field:
    - timestamp
    - sector
    - power_usage

    Ketentuan:
    - 3 sektor: Industrial_A, Industrial_B, Residential_C
    - Data selama 150 menit
    - power_usage random 100 sampai 1000 kWh
    """
    sectors = ["Industrial_A", "Industrial_B", "Residential_C"]
    start_time = datetime(2026, 5, 7, 9, 0, 0)

    data = []

    for minute in range(150):
        current_time = start_time + timedelta(minutes=minute)

        for sector in sectors:
            power_usage = random.randint(100, 1000)

            data.append({
                "timestamp": current_time,
                "sector": sector,
                "power_usage": power_usage
            })

    return data


def main():
    # ========================================================
    # Absolute path berdasarkan lokasi file Python
    # ========================================================
    base_dir = os.path.dirname(os.path.abspath(__file__))

    output_dir = os.path.join(base_dir, "output")
    energy_total_path = os.path.join(output_dir, "energy_total")
    energy_time_path = os.path.join(output_dir, "energy_time")
    ml_energy_path = os.path.join(output_dir, "ml_energy")

    os.makedirs(energy_total_path, exist_ok=True)
    os.makedirs(energy_time_path, exist_ok=True)
    os.makedirs(ml_energy_path, exist_ok=True)

    print("=" * 70)
    print("UTS BIG DATA - SMART ENERGY CONSUMPTION ANALYTICS")
    print("=" * 70)
    print(f"Python Executable   : {sys.executable}")
    print(f"Base Directory      : {base_dir}")
    print(f"Energy Total Path   : {energy_total_path}")
    print(f"Energy Time Path    : {energy_time_path}")
    print(f"ML Energy Path      : {ml_energy_path}")
    print("=" * 70)

    # ========================================================
    # Membuat Spark Session
    # ========================================================
    spark = create_spark_session()

    try:
        # ====================================================
        # Generate dummy data
        # ====================================================
        dummy_data = generate_dummy_energy_data()

        # Konversi dummy data menjadi Spark DataFrame
        df = spark.createDataFrame(dummy_data)

        # Pastikan tipe data sesuai
        df = df.withColumn("timestamp", col("timestamp").cast("timestamp"))
        df = df.withColumn("power_usage", col("power_usage").cast("double"))

        print("\n[1] Data sensor energi berhasil dibuat")
        print(f"Jumlah baris data: {df.count()}")
        df.show(10, truncate=False)

        # ====================================================
        # 1. Total konsumsi energi per sektor
        # ====================================================
        energy_total = (
            df.groupBy("sector")
            .agg(spark_sum("power_usage").alias("total_power_usage"))
            .orderBy("sector")
        )

        print("\n[2] Total konsumsi energi per sektor")
        energy_total.show(truncate=False)

        # ====================================================
        # 2. Agregasi konsumsi energi tiap 10 menit
        # ====================================================
        energy_time = (
            df.groupBy(
                window(col("timestamp"), "10 minutes"),
                col("sector")
            )
            .agg(spark_sum("power_usage").alias("total_power_usage"))
            .select(
                col("window.start").alias("window_start"),
                col("window.end").alias("window_end"),
                col("sector"),
                col("total_power_usage")
            )
            .orderBy("window_start", "sector")
        )

        print("\n[3] Agregasi konsumsi energi tiap 10 menit")
        energy_time.show(20, truncate=False)

        # ====================================================
        # 3. Dataset AI berdasarkan hour
        # ====================================================
        ml_energy = (
            df.withColumn("hour", hour(col("timestamp")))
            .groupBy("hour")
            .agg(spark_sum("power_usage").alias("power_usage"))
            .orderBy("hour")
        )

        print("\n[4] Dataset AI berdasarkan hour")
        ml_energy.show(truncate=False)

        # ====================================================
        # Analisis jam konsumsi tertinggi
        # ====================================================
        highest_hour_row = ml_energy.orderBy(col("power_usage").desc()).first()

        highest_hour = highest_hour_row["hour"]
        highest_power = highest_hour_row["power_usage"]

        print("\n[5] Analisis Jam Konsumsi Tertinggi")
        print(
            f"Jam konsumsi energi tertinggi adalah pukul {highest_hour}:00 "
            f"dengan total konsumsi sebesar {highest_power:.2f} kWh."
        )

        # ====================================================
        # Simpan ke Parquet
        # Ketentuan dosen:
        # - Format Parquet
        # - mode overwrite
        # - absolute path
        # ====================================================
        print("\n[6] Menyimpan hasil ke format Parquet...")

        energy_total.write.mode("overwrite").parquet(energy_total_path)
        energy_time.write.mode("overwrite").parquet(energy_time_path)
        ml_energy.write.mode("overwrite").parquet(ml_energy_path)

        print("\n[SUKSES] File Parquet berhasil dibuat:")
        print(f"- {energy_total_path}")
        print(f"- {energy_time_path}")
        print(f"- {ml_energy_path}")

        # ====================================================
        # Validasi baca ulang Parquet
        # ====================================================
        print("\n[7] Validasi baca ulang file Parquet")

        print("\nIsi energy_total:")
        spark.read.parquet(energy_total_path).show(truncate=False)

        print("\nIsi energy_time:")
        spark.read.parquet(energy_time_path).show(10, truncate=False)

        print("\nIsi ml_energy:")
        spark.read.parquet(ml_energy_path).show(truncate=False)

        print("\n" + "=" * 70)
        print("PROGRAM MAIN UTS BERHASIL DIJALANKAN")
        print("Spark berhasil, transformasi berhasil, Parquet berhasil dibuat.")
        print("=" * 70)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()