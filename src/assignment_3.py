import numpy as np
import pandas as pd
import os
import cv2 as cv

from feature_extraction import ExtractMergedFeature
from linear_regression import LinearRegression

BASE_DIR = r"E:\python_env_for_all\DS102\BTTH 03"

LABEL = {
    'art': 1,
    'architecture': 0
}

def get_data(split: str = "train", seed: int = 42):
    images, labels = [], []
    for folder in sorted(os.listdir(os.path.join(BASE_DIR, "data", split))):
        label = LABEL[folder]
        for img_file in sorted(os.listdir(os.path.join(BASE_DIR, "data", split, folder))):
            img_path = os.path.join(BASE_DIR, "data", split, folder, img_file)
            img = cv.imread(img_path)
            img = cv.resize(img, (128, 128), interpolation=cv.INTER_NEAREST_EXACT)
            images.append(ExtractMergedFeature(img, image_size=(128, 128)))
            labels.append(label)

    X = np.stack(images)
    y = np.stack(labels)

    del images

    idx = np.random.RandomState(seed).permutation(len(X))
    X = X[idx]
    y = y[idx]

    return X, y

if __name__ == "__main__":
    print("Getting data...")
    X_train, y_train = get_data(split="train")
    X_test, y_test = get_data(split="test")

    print("Modeling...")
    model = LinearRegression()
    model.fit(X_train, y_train)

    print("Saving results...")
    rows = []
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        y_hat = model.predict(X)
        rows.append({"split": name, **model.evaluate(y, y_hat)})

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(BASE_DIR, "results", "result_3.csv"), index=False)
    print(results)