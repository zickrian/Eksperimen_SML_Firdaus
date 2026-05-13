import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_diabetes(file_path):
    print("="*60)
    print("MEMUAT DATASET")
    print("="*60)
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()
        print("Dataset berhasil dimuat.")
        print(f"Bentuk dataset: {df.shape}")
    except FileNotFoundError:
        print(f"File tidak ditemukan di '{file_path}'")
        return None
    except Exception as e:
        print(f"Error saat memuat dataset: {e}")
        return None

    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*60)
    print("Info dataset:")
    print(df.info())
    print("\n5 baris pertama:")
    print(df.head())
    print("\nDeskripsi statistik:")
    print(df.describe())
    print("\nMissing values per kolom:")
    missing = df.isnull().sum()
    print(missing)
    print(f"Total missing values: {missing.sum()}")
    print("\nDuplikat:", df.duplicated().sum())

    print("\n" + "="*60)
    print("DATA CLEANING & PREPROCESSING")
    print("="*60)

    # Isi missing value dengan median
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            median_value = df[col].median()
            df[col].fillna(median_value, inplace=True)
            print(f"  - {col}: missing value diisi dengan median ({median_value})")
    if df.isnull().sum().sum() == 0:
        print("Tidak ada missing values tersisa.")

    # Hapus duplikat
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"Duplikat dihapus: {before - after} baris." if before != after else "Tidak ada duplikat ditemukan.")

    # Tangani outlier (Winsorizing/IQR)
    print("\nMenangani outlier dengan IQR (Winsorizing)...")
    for column in df.columns:
        if column == 'Outcome':
            continue
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        out_before = ((df[column] < lower_bound) | (df[column] > upper_bound)).sum()
        df[column] = np.where(
            df[column] < lower_bound, lower_bound,
            np.where(df[column] > upper_bound, upper_bound, df[column])
        )
        out_after = ((df[column] < lower_bound) | (df[column] > upper_bound)).sum()
        print(f"  - {column}: outlier sebelum={out_before}, sesudah={out_after}")

    # Normalisasi fitur numerik
    print("\nNormalisasi fitur numerik (StandardScaler)...")
    fitur = df.drop('Outcome', axis=1)
    scaler = StandardScaler()
    fitur_scaled = scaler.fit_transform(fitur)
    df.loc[:, fitur.columns] = fitur_scaled
    print("Normalisasi selesai.")

    print("\n" + "="*60)
    print("MENYIMPAN HASIL")
    print("="*60)
    output_file = "diabetes_preprosesing.csv"
    df.to_csv(output_file, index=False)
    print(f"Data hasil preprocessing disimpan ke: {output_file}")
    print(f"Shape akhir: {df.shape}")
    print("="*60)
    print("DATA SIAP DILATIH")
    print("="*60)
    return df

# Contoh penggunaan:
if __name__ == "__main__":
    processed_df = preprocess_diabetes('diabetes.csv')
    if processed_df is not None:
        print("\nPreview 5 baris hasil preprocessing:")
        print(processed_df.head())