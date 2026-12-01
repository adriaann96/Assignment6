
import gzip
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

SEED = 42

DATA = Path(__file__).resolve().parents[1] / "data"

np.random.seed(SEED)


def cargar_imagenes(archivo):
    with gzip.open(DATA / archivo, "rb") as f:
        datos = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        return datos.reshape(-1, 784)


def cargar_etiquetas(archivo):
    with gzip.open(DATA / archivo, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def preparar_datos():
    imagenes = cargar_imagenes("train-images-idx3-ubyte.gz")
    etiquetas = cargar_etiquetas("train-labels-idx1-ubyte.gz")

    indices = np.arange(len(etiquetas))

    train_idx, val_idx = train_test_split(
        indices,
        train_size=50000,
        test_size=10000,
        stratify=etiquetas,
        random_state=SEED
    )

    x_train = imagenes[train_idx].astype(np.float32) / 255.0
    x_val = imagenes[val_idx].astype(np.float32) / 255.0

    y_train = etiquetas[train_idx]
    y_val = etiquetas[val_idx]

    media = x_train.mean()
    desviacion = x_train.std()

    x_train = (x_train - media) / desviacion
    x_val = (x_val - media) / desviacion

    np.savez(
        DATA / "split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        seed=SEED,
        mean=media,
        std=desviacion
    )

    return x_train, y_train, x_val, y_val


if __name__ == "__main__":
    x_train, y_train, x_val, y_val = preparar_datos()

    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Validation images:", x_val.shape)
    print("Validation labels:", y_val.shape)

    print("Training distribution:", np.bincount(y_train))
    print("Validation distribution:", np.bincount(y_val))

    print("Dataset prepared successfully!")
