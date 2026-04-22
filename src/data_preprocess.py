from __future__ import annotations

import os
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from skimage.feature import hog
except ImportError as exc:
    raise ImportError("请先安装 scikit-image") from exc


TARGET_CANDIDATES = ["survived", "2urvived", "label", "target", "y"]
BASE_FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def detect_target_column(df: pd.DataFrame) -> str:
    cols = [str(c).strip().lower() for c in df.columns]
    for c in TARGET_CANDIDATES:
        if c in cols:
            return c

    last_col = cols[-1]
    values = pd.to_numeric(df[last_col], errors="coerce").dropna().unique()
    if len(values) <= 3:
        return last_col
    raise ValueError("未识别到标签列，请检查 Titanic CSV。")


def load_titanic_dataframe(csv_path: str) -> pd.DataFrame:
    return _normalize_columns(pd.read_csv(csv_path))


def _select_titanic_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    feature_cols = [c for c in BASE_FEATURES if c in df.columns]
    if not feature_cols:
        feature_cols = [
            c
            for c in df.columns
            if c != target_col and c != "passengerid" and not str(c).startswith("zero")
        ]
    return df[feature_cols].copy()


def build_titanic_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def preprocess_titanic_train(train_csv: str):
    df = load_titanic_dataframe(train_csv)
    target_col = detect_target_column(df)
    X_df = _select_titanic_features(df, target_col)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).to_numpy()

    preprocessor = build_titanic_preprocessor(X_df)
    X = preprocessor.fit_transform(X_df)
    return X, y, preprocessor


def preprocess_titanic_test(test_csv: str, preprocessor: ColumnTransformer):
    df = load_titanic_dataframe(test_csv)
    target_col = detect_target_column(df)
    X_df = _select_titanic_features(df, target_col)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).to_numpy()

    X = preprocessor.transform(X_df)
    return X, y


def load_house_data(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    y_col = "y" if "y" in df.columns else df.columns[-1]
    x_cols = [c for c in df.columns if c != y_col]
    X = df[x_cols].to_numpy(dtype=np.float64)
    y = df[y_col].to_numpy(dtype=np.float64)
    return X, y


def _infer_zip_prefix(zf: zipfile.ZipFile) -> str:
    for n in zf.namelist():
        parts = n.split("/")
        if len(parts) > 1 and parts[0]:
            return parts[0]
    raise ValueError("压缩包目录结构异常。")


def _load_images_from_zip(
    zip_path: str,
    split: str,
    selected_classes: Optional[Iterable[str]],
    image_size: Tuple[int, int],
    max_samples_per_class: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        prefix = _infer_zip_prefix(zf)
        class_names = set()

        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) >= 4 and parts[0] == prefix and parts[1] == split:
                if Path(parts[-1]).suffix.lower() in IMAGE_EXTS:
                    class_names.add(parts[2])

        classes = sorted(class_names)
        if selected_classes is not None:
            chosen = set(str(c) for c in selected_classes)
            classes = [c for c in classes if c in chosen]

        images: List[np.ndarray] = []
        labels: List[int] = []

        for idx, cls in enumerate(classes):
            files = [
                n
                for n in zf.namelist()
                if n.startswith(f"{prefix}/{split}/{cls}/")
                and Path(n).suffix.lower() in IMAGE_EXTS
            ]
            files = sorted(files)
            if max_samples_per_class is not None:
                files = files[:max_samples_per_class]

            for name in files:
                raw = zf.read(name)
                img = Image.open(BytesIO(raw)).convert("L").resize(image_size)
                arr = np.array(img, dtype=np.float32) / 255.0
                images.append(arr)
                labels.append(idx)

    if not images:
        raise ValueError(f"未从 {zip_path} 读取到图像。")

    X = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, classes


def _load_images_from_folder(
    root_dir: str,
    split: str,
    selected_classes: Optional[Iterable[str]],
    image_size: Tuple[int, int],
    max_samples_per_class: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    split_dir = Path(root_dir) / split
    classes = sorted([p.name for p in split_dir.iterdir() if p.is_dir()])
    if selected_classes is not None:
        chosen = set(str(c) for c in selected_classes)
        classes = [c for c in classes if c in chosen]

    images: List[np.ndarray] = []
    labels: List[int] = []

    for idx, cls in enumerate(classes):
        cls_dir = split_dir / cls
        files = [p for p in sorted(cls_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if max_samples_per_class is not None:
            files = files[:max_samples_per_class]

        for fp in files:
            img = Image.open(fp).convert("L").resize(image_size)
            arr = np.array(img, dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(idx)

    if not images:
        raise ValueError(f"未从 {split_dir} 读取到图像。")

    X = np.stack(images, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, classes


def load_image_dataset(
    root_dir: str,
    zip_path: str,
    split: str,
    selected_classes: Optional[Iterable[str]] = None,
    image_size: Tuple[int, int] = (32, 32),
    max_samples_per_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if os.path.isdir(root_dir):
        return _load_images_from_folder(
            root_dir=root_dir,
            split=split,
            selected_classes=selected_classes,
            image_size=image_size,
            max_samples_per_class=max_samples_per_class,
        )
    return _load_images_from_zip(
        zip_path=zip_path,
        split=split,
        selected_classes=selected_classes,
        image_size=image_size,
        max_samples_per_class=max_samples_per_class,
    )


def flatten_images(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1)


def hog_features(X: np.ndarray) -> np.ndarray:
    feats = []
    for img in X:
        feats.append(
            hog(
                img,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True,
            )
        )
    return np.asarray(feats, dtype=np.float32)
