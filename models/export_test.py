import gzip
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def cargar_imagenes(archivo):
    with gzip.open(DATA / archivo, "rb") as f:
        datos = np.frombuffer(
            f.read(), dtype=np.uint8, offset=16
        )
        return datos.reshape(-1, 784)


def cargar_etiquetas(archivo):
    with gzip.open(DATA / archivo, "rb") as f:
        return np.frombuffer(
            f.read(), dtype=np.uint8, offset=8
        )


def exportar():
    print("Loading test data...")

    imagenes = cargar_imagenes("t10k-images-idx3-ubyte.gz")
    etiquetas = cargar_etiquetas("t10k-labels-idx1-ubyte.gz")

    print("Loading normalization values...")

    config = np.load(DATA / "split_indices.npz")

    media = config["mean"]
    desviacion = config["std"]

    print("Normalizing images...")

    imagenes = imagenes.astype(np.float32) / 255.0
    imagenes = (imagenes - media) / desviacion

    print("Exporting binary files...")

    imagenes.astype("<f4").tofile(DATA / "test_images.bin")
    etiquetas.astype(np.uint8).tofile(DATA / "test_labels.bin")

    print("Test images:", imagenes.shape)
    print("Test labels:", etiquetas.shape)
    print("Mean:", media)
    print("Std:", desviacion)
    print("Test data exported successfully!")


if __name__ == "__main__":
    exportar()