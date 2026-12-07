import argparse
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)  # sembunyikan peringatan versi sklearn

# === KONFIGURASI ===
RAW_DIR = Path("Dataset")
PROCESSED_DIR = Path("Dataset_Processed")
FEATURES_CSV = Path("features/dataset_fitur.csv")
RESULT_XLSX = Path("features/hasil_klasifikasi.xlsx")
MODEL_2_PATH = Path("models/svm_banknote_model.pkl")
MODEL_4_PATH = Path("models/svm_banknote_4class_model.pkl")

FOLDERS = ["50_ASLI", "50_PALSU", "100_ASLI", "100_PALSU"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_SIZE, PADDING, GLCM_LEVELS = (256, 256), 20, 4
FEATURE_COLS = [
    "hsv_h_mean", "hsv_h_std", "hsv_s_mean", "hsv_s_std", "hsv_v_mean", "hsv_v_std",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
]


def list_images(folder: Path, recursive: bool = False) -> list[Path]:
    """Daftar file gambar di sebuah folder (urut nama)."""
    files = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in files if p.is_file() and p.suffix.lower() in EXTENSIONS)


# === 1. PREPROCESSING ===
def to_landscape(img: np.ndarray) -> np.ndarray:
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if img.shape[0] > img.shape[1] else img


def crop_bill(img: np.ndarray, pad: int = PADDING) -> np.ndarray:
    """Pisahkan uang kertas dari latar (threshold saturasi Otsu + tepi Canny)."""
    img = to_landscape(img)
    h, w = img.shape[:2]
    fallback = to_landscape(img[int(h * 0.2):int(h * 0.8), int(w * 0.15):int(w * 0.85)])

    sat = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1], (5, 5), 0)
    _, sat_mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    mask = cv2.morphologyEx(cv2.bitwise_or(sat_mask, edges), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if 0.08 <= cv2.contourArea(c) / float(h * w) <= 0.90]
    if not valid:
        return fallback

    x, y, bw, bh = cv2.boundingRect(max(valid, key=cv2.contourArea))
    if bw < 40 or bh < 40:
        return fallback
    crop = img[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)]
    return to_landscape(crop) if crop.size else fallback


def preprocess_image(img: np.ndarray) -> np.ndarray:
    return cv2.resize(crop_bill(img), TARGET_SIZE, interpolation=cv2.INTER_AREA)


def run_preprocessing() -> None:
    """Proses semua foto di Dataset/. Foto yang sudah ada hasilnya dilewati."""
    ok = skipped = fail = 0
    for folder in FOLDERS:
        in_dir, out_dir = RAW_DIR / folder, PROCESSED_DIR / folder
        if not in_dir.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in list_images(in_dir):
            out_path = out_dir / p.name
            if out_path.exists():
                skipped += 1
                continue
            img = cv2.imread(str(p))
            if img is None:
                fail += 1
                continue
            cv2.imwrite(str(out_path), preprocess_image(img))
            ok += 1
    print(f"[PREPROCESS] Baru: {ok} | Dilewati: {skipped} | Gagal: {fail}")


# === 2. EKSTRAKSI FITUR (6 HSV + 4 GLCM) ===
def extract_features(img_bgr: np.ndarray) -> dict[str, float]:
    feats = {}

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    for i, ch in enumerate("hsv"):
        feats[f"hsv_{ch}_mean"] = float(hsv[:, :, i].mean())
        feats[f"hsv_{ch}_std"] = float(hsv[:, :, i].std(ddof=1))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    quantized = (gray // (256 // GLCM_LEVELS)).astype(np.uint8)  # 256 -> 4 level abu-abu
    glcm = graycomatrix(quantized, distances=[1], angles=[0], levels=GLCM_LEVELS, symmetric=False, normed=True)
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        feats[f"glcm_{prop}"] = float(graycoprops(glcm, prop)[0, 0])
    return feats


def run_extraction() -> pd.DataFrame:
    rows = []
    for folder in FOLDERS:
        fdir = PROCESSED_DIR / folder
        if not fdir.exists():
            continue
        nominal, label = folder.split("_", maxsplit=1)
        for p in list_images(fdir):
            img = cv2.imread(str(p))
            if img is not None:
                rows.append({"filename": p.name, "folder": folder, "nominal": int(nominal),
                             "label": label, **extract_features(img)})
    if not rows:
        raise RuntimeError("Dataset_Processed kosong. Jalankan: python main.py preprocess")

    df = pd.DataFrame(rows)
    dups = df[df.duplicated(subset=FEATURE_COLS, keep=False)]
    if not dups.empty:
        print(f"[PERINGATAN] Foto duplikat identik: {dups[['folder', 'filename']].to_dict('records')}")

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False)
    print(f"[EXTRACT] Total data: {len(df)} -> {FEATURES_CSV}")
    return df


def get_features() -> pd.DataFrame:
    """Pakai CSV fitur jika sudah ada, kalau belum ekstrak dulu."""
    return pd.read_csv(FEATURES_CSV) if FEATURES_CSV.exists() else run_extraction()


# === 3. TRAINING & EVALUASI ===
def make_svm(probability: bool = False):
    svc = SVC(kernel="rbf", C=1.0, gamma="scale", probability=probability, random_state=42)
    return make_pipeline(StandardScaler(), svc)


def cross_val_accuracy(X: pd.DataFrame, y: pd.Series, strata: pd.Series) -> list[float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return [
        accuracy_score(y.iloc[va], make_svm().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va]))
        for tr, va in skf.split(X, strata)
    ]


def save_excel(df: pd.DataFrame, hasil: pd.DataFrame, ringkasan: pd.DataFrame,
               cm2: pd.DataFrame, cm4: pd.DataFrame) -> None:
    RESULT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    try:
        with pd.ExcelWriter(RESULT_XLSX, engine="openpyxl") as writer:
            ringkasan.to_excel(writer, sheet_name="Ringkasan", index=False)
            cm2.to_excel(writer, sheet_name="Confusion Matrix 2-Kelas")
            cm4.to_excel(writer, sheet_name="Confusion Matrix 4-Kelas")
            hasil.to_excel(writer, sheet_name="Hasil Uji", index=False)
            df.to_excel(writer, sheet_name="Data Fitur", index=False)
            for ws in writer.sheets.values():  # lebar kolom otomatis + header dibekukan
                ws.freeze_panes = "A2"
                for col in ws.columns:
                    ws.column_dimensions[col[0].column_letter].width = max(len(str(c.value or "")) for c in col) + 2
    except PermissionError:
        print(f"[GAGAL] {RESULT_XLSX} sedang dibuka di Excel. Tutup dulu lalu jalankan: python main.py train")


def train_and_evaluate(df: pd.DataFrame) -> None:
    df = df.drop_duplicates(subset=FEATURE_COLS).reset_index(drop=True)
    X, y2, y4 = df[FEATURE_COLS].astype(float), df["label"], df["folder"]
    X_tr, X_te, y2_tr, y2_te, y4_tr, y4_te = train_test_split(
        X, y2, y4, test_size=0.25, random_state=42, stratify=y4
    )

    m2 = make_svm(probability=True).fit(X_tr, y2_tr)  # ASLI / PALSU
    m4 = make_svm().fit(X_tr, y4_tr)                  # 50_ASLI, 50_PALSU, ...
    p2, p4 = m2.predict(X_te), m4.predict(X_te)
    cv_2, cv_4 = cross_val_accuracy(X, y2, y4), cross_val_accuracy(X, y4, y4)

    acc2, acc4 = accuracy_score(y2_te, p2), accuracy_score(y4_te, p4)
    print(f"[TRAIN] Data unik: {len(df)} (Train: {len(X_tr)}, Test: {len(X_te)})")
    print(f"[2-Kelas] Uji: {acc2 * 100:.2f}% | 5-Fold CV: {np.mean(cv_2) * 100:.2f}%")
    print(f"[4-Kelas] Uji: {acc4 * 100:.2f}% | 5-Fold CV: {np.mean(cv_4) * 100:.2f}%")
    print(classification_report(y2_te, p2, digits=4, zero_division=0))

    # Tabel hasil uji per gambar
    hasil = df.loc[X_te.index, ["filename", "folder", "nominal", "label"]].copy()
    hasil["prediksi_label"], hasil["prediksi_4kelas"] = p2, p4
    hasil["decision_score"] = m2.decision_function(X_te)
    proba = m2.predict_proba(X_te)
    for i, cname in enumerate(m2.classes_):
        hasil[f"prob_{cname.lower()}"] = proba[:, i]
    hasil["status_prediksi"] = np.where(hasil["label"] == p2, "BENAR", "SALAH")
    hasil["status_4kelas"] = np.where(hasil["folder"] == p4, "BENAR", "SALAH")

    ringkasan = pd.DataFrame({
        "Model": ["2-Kelas (ASLI/PALSU)", "4-Kelas (Nominal + Keaslian)"],
        "Akurasi Uji (%)": [round(acc2 * 100, 2), round(acc4 * 100, 2)],
        "5-Fold CV Rata-rata (%)": [round(np.mean(cv_2) * 100, 2), round(np.mean(cv_4) * 100, 2)],
        "Jumlah Data Latih": [len(X_tr)] * 2,
        "Jumlah Data Uji": [len(X_te)] * 2,
    })
    cm2 = pd.crosstab(y2_te.values, p2, rownames=["Aktual"], colnames=["Prediksi"])
    cm4 = pd.crosstab(y4_te.values, p4, rownames=["Aktual"], colnames=["Prediksi"])

    MODEL_2_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(m2, MODEL_2_PATH)
    joblib.dump(m4, MODEL_4_PATH)
    print(f"[SIMPAN] Model: {MODEL_2_PATH}, {MODEL_4_PATH}")
    save_excel(df, hasil, ringkasan, cm2, cm4)
    print(f"[SIMPAN] Excel: {RESULT_XLSX}")


# === 4. PREDIKSI GAMBAR BARU ===
def predict_target(target: Path) -> None:
    if not MODEL_2_PATH.exists():
        raise FileNotFoundError(f"Model belum ada di {MODEL_2_PATH}. Jalankan training dulu: python main.py")
    m2 = joblib.load(MODEL_2_PATH)
    m4 = joblib.load(MODEL_4_PATH) if MODEL_4_PATH.exists() else None

    paths = [target] if target.is_file() else list_images(target, recursive=True)
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name:35s} -> gagal dibaca")
            continue
        x = pd.DataFrame([extract_features(preprocess_image(img))])[FEATURE_COLS].astype(float)
        pred = m2.predict(x)[0]
        conf = m2.predict_proba(x)[0][list(m2.classes_).index(pred)]
        extra = f" | 4-Kelas: {m4.predict(x)[0]}" if m4 is not None else ""
        print(f"{p.name:35s} -> {pred:5s} (Keyakinan: {conf * 100:6.2f}%){extra}")


# === CLI ===
def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Klasifikasi Keaslian Uang Kertas")
    parser.add_argument("mode", nargs="?", default="all",
                        choices=["all", "preprocess", "extract", "train", "predict"])
    parser.add_argument("target", nargs="?", type=Path, help="Path gambar/folder untuk mode predict")
    args = parser.parse_args()

    if args.mode == "preprocess":
        run_preprocessing()
    elif args.mode == "extract":
        run_extraction()
    elif args.mode == "train":
        train_and_evaluate(get_features())
    elif args.mode == "predict":
        if not args.target:
            parser.error("Mode 'predict' butuh path gambar atau folder.")
        predict_target(args.target)
    else:  # all
        run_preprocessing()
        train_and_evaluate(run_extraction())


if __name__ == "__main__":
    main()