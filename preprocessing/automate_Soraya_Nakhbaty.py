import pandas as pd
import numpy as np
import os
import argparse

def preprocess_data(input_path, output_path):
    """
    Memuat, membersihkan, dan melakukan preprocessing data stroke
    berdasarkan logika dari notebook Template_Eksperimen_MSML.ipynb.
    """

    try:
        # Memuat data seperti di notebook (Cell 7)
        df = pd.read_csv(input_path, na_values='N/A')
        print(f"Data mentah berhasil dimuat dari: {input_path}")
    except FileNotFoundError:
        print(f"Error: File tidak ditemukan di {input_path}")
        return
    except Exception as e:
        print(f"Error saat memuat data: {e}")
        return

    print("Memulai preprocessing...")

    # 1. Menghapus 'id' (dilihat dari Cell 8)
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        print("- Kolom 'id' dihapus.")

    # 2. Menghapus gender 'Other' (dilihat dari Cell 8)
    if 'gender' in df.columns and (df['gender'] == 'Other').any():
        df = df[df['gender'] != 'Other']
        print("- Baris dengan gender 'Other' dihapus.")

    # 3. Imputasi BMI (dilihat dari Cell 9)
    if 'bmi' in df.columns:
        bmi_median = df['bmi'].median()
        df['bmi'].fillna(bmi_median, inplace=True)
        print(f"- Nilai BMI yang kosong diisi dengan median: {bmi_median}")

    # 4. One-Hot Encoding (dilihat dari Cell 9)
    categorical_cols_to_encode = df.select_dtypes(include='object').columns
    if len(categorical_cols_to_encode) > 0:
        df_processed = pd.get_dummies(df, columns=categorical_cols_to_encode, drop_first=True)
        print(f"- Kolom kategorikal di-encode: {list(categorical_cols_to_encode)}")
    else:
        df_processed = df

    # 5. Memastikan folder output ada (dilihat dari Cell 10)
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"- Membuat direktori: {output_dir}")

    # 6. Menyimpan data bersih (dilihat dari Cell 10)
    df_processed.to_csv(output_path, index=False)
    print(f"Data bersih telah disimpan di: {output_path}")
    print("Preprocessing selesai.")

if __name__ == '__main__':
    # Bagian ini membuat skrip bisa dijalankan dari terminal
    parser = argparse.ArgumentParser(description='Script otomatisasi preprocessing data stroke.')

    # Argumen untuk path input
    parser.add_argument('--input', 
                        type=str, 
                        required=True, 
                        help='healthcare-dataset-stroke-data.csv')

    # Argumen untuk path output
    parser.add_argument('--output', 
                        type=str, 
                        required=True, 
                        help='cleaned/healthcare-dataset-stroke-data_cleaned.csv')

    args = parser.parse_args()

    # Menjalankan fungsi preprocessing
    preprocess_data(args.input, args.output)