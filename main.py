from __future__ import annotations

import argparse
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.KNN import knn_predict
from src.SVM import svm_predict, train_svm
from src.data_preprocess import (
    flatten_images,
    hog_features,
    load_house_data,
    load_image_dataset,
    preprocess_titanic_test,
    preprocess_titanic_train,
)
from src.linear_regression import linear_predict, train_linear_regression
from src.logistic_regression import logistic_predict, train_logistic_regression


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
MODELS_ROOT = PROJECT_ROOT / "models"
RESULTS_ROOT = MODELS_ROOT / "results"


def _today() -> str:
    return datetime.now().strftime("%Y%m%d")


def build_model_path(algo: str, data: str, date_tag: str, custom_path: Optional[str]) -> Path:
    if custom_path:
        return Path(custom_path)
    return MODELS_ROOT / f"{algo}_{data}_{date_tag}.pkl"


def append_accuracy_log(line: str) -> None:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = RESULTS_ROOT / "accuracy.txt"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_loss_plot(loss_history: np.ndarray, algo: str, data: str, date_tag: str) -> None:
    if loss_history is None or len(loss_history) == 0:
        return
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    fp = RESULTS_ROOT / f"{algo}_{data}_{date_tag}_loss.jpg"

    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.title(f"{algo}-{data} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(fp, dpi=180)
    plt.close()


def save_model(model_obj: Dict, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model_obj, f)


def load_model(model_path: Path) -> Dict:
    with open(model_path, "rb") as f:
        return pickle.load(f)


def _dataset_paths(data_name: str) -> Dict[str, Path]:
    if data_name == "titanic":
        return {
            "train": DATA_ROOT / "titanic" / "train.csv",
            "test": DATA_ROOT / "titanic" / "test.csv",
        }
    if data_name == "house":
        return {"csv": DATA_ROOT / "house" / "house_data.csv"}
    if data_name == "mnist":
        return {
            "root": DATA_ROOT / "mnist" / "mnist_split",
            "zip": DATA_ROOT / "mnist" / "mnist_split.zip",
        }
    if data_name == "cifar10":
        return {
            "root": DATA_ROOT / "cifar10" / "cifar10_images",
            "zip": DATA_ROOT / "cifar10" / "cifar10_images.zip",
        }
    raise ValueError("不支持的数据集")


def _binary_label(y: np.ndarray, classes: Iterable[str], class_a: str, class_b: str) -> np.ndarray:
    classes_list = list(classes)
    ia = classes_list.index(class_a)
    ib = classes_list.index(class_b)
    return np.where(y == ia, 0, 1)


def run_linear_house(args: argparse.Namespace, model_path: Path) -> None:
    paths = _dataset_paths("house")
    X, y = load_house_data(str(paths["csv"]))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    x_mean = np.mean(X_train, axis=0)
    x_std = np.std(X_train, axis=0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    X_train_scaled = (X_train - x_mean) / x_std
    X_test_scaled = (X_test - x_mean) / x_std

    if args.process in {"train", "train_test"}:
        model = train_linear_regression(
            X_train_scaled,
            y_train,
            method=args.solver,
            lr=args.lr,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        save_model({"model": model, "x_mean": x_mean, "x_std": x_std}, model_path)
        save_loss_plot(model.get("loss_history", np.array([])), "linear", "house", args.date)
        print(f"训练完成，模型保存到: {model_path}")

    if args.process in {"test", "train_test"}:
        obj = load_model(model_path)
        X_test_loaded = (X_test - obj["x_mean"]) / obj["x_std"]
        preds = linear_predict(obj["model"], X_test_loaded)
        rmse = mean_squared_error(y_test, preds) ** 0.5
        r2 = r2_score(y_test, preds)
        msg = f"linear-house RMSE={rmse:.4f}, R2={r2:.4f}, model={model_path.name}"
        print(msg)
        append_accuracy_log(msg)


def run_titanic(args: argparse.Namespace, model_path: Path) -> None:
    paths = _dataset_paths("titanic")
    X_train, y_train, preprocessor = preprocess_titanic_train(str(paths["train"]))
    X_test, y_test = preprocess_titanic_test(str(paths["test"]), preprocessor)

    if args.algo == "knn":
        if args.process in {"train", "train_test"}:
            obj = {"X_train": X_train, "y_train": y_train, "k": args.k, "preprocessor": preprocessor}
            save_model(obj, model_path)
            print(f"训练完成，模型保存到: {model_path}")
        if args.process in {"test", "train_test"}:
            obj = load_model(model_path)
            X_test_loaded, y_test_loaded = preprocess_titanic_test(str(paths["test"]), obj["preprocessor"])
            preds = knn_predict(obj["X_train"], obj["y_train"], X_test_loaded, k=int(obj["k"]))
            acc = accuracy_score(y_test_loaded, preds)
            msg = f"knn-titanic ACC={acc:.4f}, model={model_path.name}"
            print(msg)
            append_accuracy_log(msg)
        return

    if args.algo == "logistic":
        if args.process in {"train", "train_test"}:
            model = train_logistic_regression(
                X_train,
                y_train,
                lr=args.lr,
                epochs=args.epochs,
                batch_size=args.batch_size,
                l2=args.l2,
            )
            save_model({"model": model, "preprocessor": preprocessor}, model_path)
            save_loss_plot(model.get("loss_history", np.array([])), "logistic", "titanic", args.date)
            print(f"训练完成，模型保存到: {model_path}")
        if args.process in {"test", "train_test"}:
            obj = load_model(model_path)
            X_test_loaded, y_test_loaded = preprocess_titanic_test(str(paths["test"]), obj["preprocessor"])
            preds = logistic_predict(obj["model"], X_test_loaded)
            acc = accuracy_score(y_test_loaded, preds)
            msg = f"logistic-titanic ACC={acc:.4f}, model={model_path.name}"
            print(msg)
            append_accuracy_log(msg)
        return

    if args.algo == "svm":
        if args.process in {"train", "train_test"}:
            model = train_svm(X_train, y_train, c=args.c, kernel=args.kernel)
            save_model({"model": model, "preprocessor": preprocessor}, model_path)
            print(f"训练完成，模型保存到: {model_path}")
        if args.process in {"test", "train_test"}:
            obj = load_model(model_path)
            X_test_loaded, y_test_loaded = preprocess_titanic_test(str(paths["test"]), obj["preprocessor"])
            preds = svm_predict(obj["model"], X_test_loaded)
            acc = accuracy_score(y_test_loaded, preds)
            msg = f"svm-titanic ACC={acc:.4f}, model={model_path.name}"
            print(msg)
            append_accuracy_log(msg)
        return

    raise ValueError("Titanic 仅支持 knn/logistic/svm")


def _image_features(
    data_name: str,
    args: argparse.Namespace,
    selected_classes: Optional[Tuple[str, str]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Iterable[str]]:
    paths = _dataset_paths(data_name)
    classes = list(selected_classes) if selected_classes else None

    X_train_img, y_train, class_names = load_image_dataset(
        root_dir=str(paths["root"]),
        zip_path=str(paths["zip"]),
        split="train",
        selected_classes=classes,
        max_samples_per_class=args.max_train,
    )
    X_test_img, y_test, _ = load_image_dataset(
        root_dir=str(paths["root"]),
        zip_path=str(paths["zip"]),
        split="test",
        selected_classes=classes,
        max_samples_per_class=args.max_test,
    )

    if args.feature == "hog":
        X_train = hog_features(X_train_img)
        X_test = hog_features(X_test_img)
    else:
        X_train = flatten_images(X_train_img)
        X_test = flatten_images(X_test_img)

    return X_train, y_train, X_test, y_test, class_names


def run_image(args: argparse.Namespace, model_path: Path) -> None:
    data_name = args.data

    selected_classes = None
    if args.algo in {"logistic", "svm"}:
        selected_classes = (args.class_a, args.class_b)

    X_train, y_train, X_test, y_test, class_names = _image_features(data_name, args, selected_classes)

    if args.algo in {"logistic", "svm"}:
        y_train = _binary_label(y_train, class_names, args.class_a, args.class_b)
        y_test = _binary_label(y_test, class_names, args.class_a, args.class_b)

    if args.algo == "knn":
        if args.process in {"train", "train_test"}:
            obj = {"X_train": X_train, "y_train": y_train, "k": args.k}
            save_model(obj, model_path)
            print(f"训练完成，模型保存到: {model_path}")
        if args.process in {"test", "train_test"}:
            obj = load_model(model_path)
            preds = knn_predict(obj["X_train"], obj["y_train"], X_test, k=int(obj["k"]))
            acc = accuracy_score(y_test, preds)
            msg = f"knn-{data_name} ACC={acc:.4f}, model={model_path.name}"
            print(msg)
            append_accuracy_log(msg)
        return

    if args.algo == "logistic":
        if args.process in {"train", "train_test"}:
            model = train_logistic_regression(
                X_train,
                y_train,
                lr=args.lr,
                epochs=args.epochs,
                batch_size=args.batch_size,
                l2=args.l2,
            )
            save_model({"model": model}, model_path)
            save_loss_plot(model.get("loss_history", np.array([])), "logistic", data_name, args.date)
            print(f"训练完成，模型保存到: {model_path}")
        if args.process in {"test", "train_test"}:
            obj = load_model(model_path)
            preds = logistic_predict(obj["model"], X_test)
            acc = accuracy_score(y_test, preds)
            msg = f"logistic-{data_name} ACC={acc:.4f}, model={model_path.name}"
            print(msg)
            append_accuracy_log(msg)
        return

    if args.algo == "svm":
        if args.process in {"train", "train_test"}:
            model = train_svm(X_train, y_train, c=args.c, kernel=args.kernel)
            save_model({"model": model}, model_path)
            print(f"训练完成，模型保存到: {model_path}")
        if args.process in {"test", "train_test"}:
            obj = load_model(model_path)
            preds = svm_predict(obj["model"], X_test)
            acc = accuracy_score(y_test, preds)
            msg = f"svm-{data_name} ACC={acc:.4f}, model={model_path.name}"
            print(msg)
            append_accuracy_log(msg)
        return

    raise ValueError("图像任务仅支持 knn/logistic/svm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一入口：算法+数据+过程")
    parser.add_argument("--algo", required=True, choices=["linear", "knn", "logistic", "svm"])
    parser.add_argument("--data", required=True, choices=["house", "titanic", "mnist", "cifar10"])
    parser.add_argument("--process", default="train_test", choices=["train", "test", "train_test"])

    parser.add_argument("--model-path", default="")
    parser.add_argument("--date", default=_today())

    parser.add_argument("--solver", default="normal", choices=["normal", "gd"])
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--l2", type=float, default=0.0)

    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--c", type=float, default=2.0)
    parser.add_argument("--kernel", default="rbf")

    parser.add_argument("--feature", default="raw", choices=["raw", "hog"])
    parser.add_argument("--class-a", default="3")
    parser.add_argument("--class-b", default="8")
    parser.add_argument("--max-train", type=int, default=400)
    parser.add_argument("--max-test", type=int, default=200)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = build_model_path(args.algo, args.data, args.date, args.model_path or None)

    if args.data == "house":
        if args.algo != "linear":
            raise ValueError("house 数据仅支持 linear")
        run_linear_house(args, model_path)
        return

    if args.data == "titanic":
        if args.algo not in {"knn", "logistic", "svm"}:
            raise ValueError("titanic 数据仅支持 knn/logistic/svm")
        run_titanic(args, model_path)
        return

    if args.data in {"mnist", "cifar10"}:
        if args.algo in {"logistic", "svm"} and args.feature != "hog":
            print("提示: 逻辑回归/SVM 图像任务推荐使用 HOG 特征，已保持当前配置。")
        run_image(args, model_path)
        return

    raise ValueError("参数组合不支持")


if __name__ == "__main__":
    main()
