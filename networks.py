import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data import SEED, crop_and_pad

SIZE = (224, 224)


def build_mlp():
    model = keras.Sequential([layers.Input((*SIZE, 1)), layers.Flatten()])
    for neurons, dropout in [(1024, 0.5), (512, 0.5), (256, 0.3)]:
        model.add(layers.Dense(neurons, activation="relu", kernel_regularizer=keras.regularizers.L2(1e-4)))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(keras.optimizers.Adam(3e-4), "binary_crossentropy", metrics=["accuracy"])
    return model


def build_cnn():
    model = keras.Sequential([
        layers.Input((*SIZE, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(keras.optimizers.Adam(1e-4), "binary_crossentropy", metrics=["accuracy"])
    return model


def images(name, paths, labels=None, training=False):
    """Read the images in groups of 32, slightly changed during training."""
    changes = {}
    if training:
        changes = dict(width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1, horizontal_flip=True)
        if name == "cnn":
            changes["rotation_range"] = 10

    prepare = crop_and_pad if name == "mlp" else None
    reader = ImageDataGenerator(rescale=1 / 255, preprocessing_function=prepare, **changes)
    table = pd.DataFrame({"path": [str(path) for path in paths], "label": labels if labels is not None else 0})
    return reader.flow_from_dataframe(table, x_col="path", y_col="label", target_size=SIZE, color_mode="grayscale",
                                      class_mode="raw", shuffle=training, seed=SEED)


def train(name, parts, epochs=None):
    keras.utils.set_random_seed(SEED)
    train_set = images(name, *parts["train"], training=True)
    val_set = images(name, *parts["val"])

    if name == "cnn":
        model = build_cnn()
        model.fit(train_set, validation_data=val_set, epochs=epochs or 10)
        return model

    # Mistakes on healthy patients count more, because there are fewer of them
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=parts["train"][1])
    model = build_mlp()
    model.fit(train_set, validation_data=val_set, epochs=epochs or 30, class_weight=dict(enumerate(weights)),
              callbacks=[keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
                         keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True)])
    return model


def predict(name, model, paths):
    """Chance of pneumonia for each image."""
    return model.predict(images(name, paths), verbose=0).ravel()
