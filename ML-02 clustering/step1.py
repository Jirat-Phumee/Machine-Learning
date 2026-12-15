import os
import pandas as pd

CSV_PATH = "features_raw.csv"
OUT_DIR = "results"


def resolve_csv_file(path):
    # ถ้า path เป็นโฟลเดอร์ ให้ลองหาไฟล์ .csv ด้านในให้อัตโนมัติ
    if os.path.isdir(path):
        csv_files = [
            os.path.join(path, f)
            for f in sorted(os.listdir(path))
            if f.lower().endswith(".csv") and os.path.isfile(os.path.join(path, f))
        ]
        if not csv_files:
            raise FileNotFoundError(
                f"'{path}' เป็นโฟลเดอร์ แต่ไม่พบไฟล์ .csv ด้านใน กรุณาตรวจสอบที่อยู่ไฟล์"
            )
        if len(csv_files) > 1:
            print("พบไฟล์ .csv หลายไฟล์ในโฟลเดอร์ จะเลือกไฟล์แรก:", csv_files[0])
        return csv_files[0]

    if not os.path.isfile(path):
        raise FileNotFoundError(f"ไม่พบไฟล์ '{path}'")

    return path


def load_csv_data(csv_path):
    actual_csv = resolve_csv_file(csv_path)
    print("Reading CSV from:", actual_csv)

    df = pd.read_csv(actual_csv)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.insert(0, "sample_index", range(len(df)))
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_csv_data(CSV_PATH)
    print("Data shape:", df.shape)
    print("Channels:", [col for col in df.columns if col != "sample_index"])
    print("Missing values:", int(df.isna().sum().sum()))

    out_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)