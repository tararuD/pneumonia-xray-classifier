import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.model_selection import train_test_split

CLASSES = ["NORMAL", "PNEUMONIA"]
SEED = 42


def official_split(folder):
    """Use the train, val and test folders of the dataset."""
    parts = {}
    for part in ["train", "val", "test"]:
        paths, labels = [], []
        for label, name in enumerate(CLASSES):
            found = sorted(Path(folder, part, name).glob("*.jpeg"))
            paths += found
            labels += [label] * len(found)
        parts[part] = (paths, labels)
    return parts


def new_split(folder):
    """Mix all the images, then keep 70% to train, 15% to validate, 15% to test."""
    parts = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for label, name in enumerate(CLASSES):
        paths = sorted(Path(folder).glob(f"*/{name}/*.jpeg"))
        train, rest = train_test_split(paths, test_size=0.30, random_state=SEED)
        val, test = train_test_split(rest, test_size=0.50, random_state=SEED)
        for part, found in [("train", train), ("val", val), ("test", test)]:
            parts[part][0].extend(found)
            parts[part][1].extend([label] * len(found))
    return parts


def random_copy(image):
    """Change an X-ray a little: angle, side, light, contrast."""
    if random.random() < 0.7:
        image = image.rotate(random.uniform(-20, 20))
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
    if random.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.5:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
    return image


def crop_and_pad(image):
    """Remove the black borders, then fill the empty space with the average gray."""
    gray = np.asarray(image, dtype=np.uint8).squeeze()
    size = gray.shape[0]

    bright = np.argwhere(gray > 10)
    if len(bright):
        top, left = bright.min(axis=0)
        bottom, right = bright.max(axis=0) + 1
        gray = gray[top:bottom, left:right]

    scale = size / max(gray.shape)
    width = max(1, int(gray.shape[1] * scale))
    height = max(1, int(gray.shape[0] * scale))
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)

    result = np.full((size, size), gray.mean(), dtype=np.float32)
    top, left = (size - height) // 2, (size - width) // 2
    result[top:top + height, left:left + width] = gray
    return result[:, :, np.newaxis]


def open_gray(path):
    return Image.open(path).convert("L")
