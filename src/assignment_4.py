import numpy as np
import pandas as pd
import os
import cv2 as cv
from feature_extraction import ExtractMergedFeature
from sklearn.linear_model import LinearRegression

BASE_DIR = r"E:\python_env_for_all\DS102\BTTH 03"

LABEL = {
    'art': 1,
    'architecture': 0
}

def get_data(split: str = "train", seed: int = 42, extract_feature: bool = False):
    images, labels = [], []
    for folder in sorted(os.listdir(os.path.join(BASE_DIR, "data", split))):
        label = LABEL[folder]
        for img_file in sorted(os.listdir(os.path.join(BASE_DIR, "data", split, folder))):
            img_path = os.path.join(BASE_DIR, "data", split, folder, img_file)
            img = cv.imread(img_path)
            img = cv.resize(img, (128, 128), interpolation=cv.INTER_NEAREST_EXACT)
            if extract_feature:
                images.append(ExtractMergedFeature(img, image_size=(128, 128)))
            else:
                images.append(img.reshape(-1))
            labels.append(label)

    X = np.stack(images)
    y = np.stack(labels)

    del images

    idx = np.random.RandomState(seed).permutation(len(X))
    X = X[idx]
    y = y[idx]

    return X, y

def Normalize(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1

    return (X_train - mean) / std, (X_test - mean) / std

def evaluate(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    y_hat = np.asarray(y_hat, dtype=np.float64).reshape(-1)
    mse = np.mean((y - y_hat) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y - y_hat))
    ss_res = np.sum((y - y_hat) ** 2)
    ss_total = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - (ss_res / ss_total) if ss_total != 0 else float("nan")

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2 score": r2,
    }

def evaluate_version(
    version: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict[str, object]]:
    model = LinearRegression()
    model.fit(X_train, y_train)

    rows = []
    for split, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        y_hat = model.predict(X)
        rows.append({"version": version, "split": split, **evaluate(y, y_hat)})
    return rows

if __name__ == "__main__":
    print("Getting data...")
    X_train, y_train = get_data(split="train")
    X_test, y_test = get_data(split="test")

    print('Modeling version 1...')
    rows = evaluate_version("none", X_train, y_train, X_test, y_test)

    print('Modeling version 2...')
    X_train_normalized, X_test_normalized = Normalize(X_train, X_test)
    rows.extend(
        evaluate_version(
            "normalization",
            X_train_normalized,
            y_train,
            X_test_normalized,
            y_test,
        )
    )
    del X_train_normalized, X_test_normalized, X_train, X_test

    print('Modeling version 3...')
    X_train, y_train = get_data(split="train", extract_feature=True)
    X_test, y_test = get_data(split="test", extract_feature=True)
    rows.extend(evaluate_version("feature", X_train, y_train, X_test, y_test))

    print("Saving results...")
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(BASE_DIR, "results", "result_4.csv"), index=False)
    print(results)