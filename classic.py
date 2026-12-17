import random

import numpy as np
from imblearn.over_sampling import SMOTE
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import SEED, open_gray, random_copy


def shapes(image):
    """Describe an X-ray by the direction of its edges (HOG)."""
    small = image.resize((128, 128), Image.LANCZOS)
    return hog(np.asarray(small) / 255, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def read(paths, labels, copies=0):
    """Turn the images into numbers, with extra changed copies if asked."""
    features, targets = [], []
    for path, label in zip(paths, labels):
        image = open_gray(path)
        for version in [image] + [random_copy(image) for _ in range(copies)]:
            features.append(shapes(version))
            targets.append(label)
    return np.array(features), np.array(targets)


def build(name):
    """Best settings found during the project."""
    if name == "knn":
        return make_pipeline(StandardScaler(), PCA(71, random_state=SEED),
                             KNeighborsClassifier(n_neighbors=3, weights="distance"))
    return make_pipeline(PCA(100, random_state=SEED),
                         SVC(C=0.1, class_weight="balanced", probability=True, random_state=SEED))


def train(name, paths, labels):
    random.seed(SEED)
    features, targets = read(paths, labels, copies=2)
    # Create healthy examples, because there are three times fewer of them
    features, targets = SMOTE(sampling_strategy=0.8, random_state=SEED).fit_resample(features, targets)
    return build(name).fit(features, targets)


def predict(model, paths):
    """Chance of pneumonia for each image."""
    features, _ = read(paths, [0] * len(paths))
    return model.predict_proba(features)[:, 1]
