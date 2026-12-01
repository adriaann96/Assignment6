
import torch
import numpy as np
import random
import csv

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import cargar_imagenes, cargar_etiquetas
from hierarchy import Router, Specialist, GRUPOS

SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parents[1]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def cargar_datos():

    split = np.load(ROOT / "data" / "split_indices.npz")

    imagenes = cargar_imagenes(
        "train-images-idx3-ubyte.gz"
    )

    etiquetas = cargar_etiquetas(
        "train-labels-idx1-ubyte.gz"
    )

    train_idx = split["train_idx"]
    val_idx = split["val_idx"]

    media = split["mean"]
    desviacion = split["std"]

    x_train = imagenes[train_idx].astype(np.float32) / 255.0
    x_val = imagenes[val_idx].astype(np.float32) / 255.0

    x_train = (x_train - media) / desviacion
    x_val = (x_val - media) / desviacion

    y_train = etiquetas[train_idx]
    y_val = etiquetas[val_idx]

    return x_train, y_train, x_val, y_val


def etiquetas_router(etiquetas):

    resultado = np.zeros(len(etiquetas), dtype=np.int64)

    for grupo, clases in GRUPOS.items():

        resultado[np.isin(etiquetas, clases)] = grupo

    return resultado


def datos_especialista(imagenes, etiquetas, grupo):

    clases = GRUPOS[grupo]

    mascara = np.isin(etiquetas, clases)

    x = imagenes[mascara]
    y = etiquetas[mascara]

    mapa = {
        clase: indice
        for indice, clase in enumerate(clases)
    }

    y_local = np.array(
        [mapa[clase] for clase in y],
        dtype=np.int64
    )

    return x, y_local


def crear_loader(x, y, shuffle):

    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED)
    )


def entrenar_modelo(
    model, nombre,
    x_train, y_train,
    x_val, y_val
):

    print("\nTraining:", nombre)

    print("Training samples:", len(y_train))
    print("Validation samples:", len(y_val))

    model = model.to(device)

    train_loader = crear_loader(
        x_train, y_train, True
    )

    val_loader = crear_loader(
        x_val, y_val, False
    )

    criterio = nn.CrossEntropyLoss()

    optimizador = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    mejor_accuracy = -1.0
    mejor_epoch = 0

    historial = []

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0
        train_correct = 0
        train_total = 0

        for imagenes, etiquetas in train_loader:

            imagenes = imagenes.to(device)
            etiquetas = etiquetas.to(device)

            optimizador.zero_grad()

            salidas = model(imagenes)

            loss = criterio(salidas, etiquetas)

            loss.backward()
            optimizador.step()

            train_loss += loss.item() * etiquetas.size(0)

            train_correct += (
                salidas.argmax(dim=1) == etiquetas
            ).sum().item()

            train_total += etiquetas.size(0)

        train_accuracy = train_correct / train_total
        train_loss /= train_total

        model.eval()

        val_correct = 0
        val_total = 0
        val_loss = 0

        with torch.inference_mode():

            for imagenes, etiquetas in val_loader:

                imagenes = imagenes.to(device)
                etiquetas = etiquetas.to(device)

                salidas = model(imagenes)

                loss = criterio(salidas, etiquetas)

                val_loss += loss.item() * etiquetas.size(0)

                val_correct += (
                    salidas.argmax(dim=1) == etiquetas
                ).sum().item()

                val_total += etiquetas.size(0)

        val_accuracy = val_correct / val_total
        val_loss /= val_total

        historial.append([
            epoch + 1,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy
        ])

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_accuracy > mejor_accuracy:

            mejor_accuracy = val_accuracy
            mejor_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                ROOT / "checkpoints" / f"{nombre}.pt"
            )

    with open(
        ROOT / "results" / f"{nombre}_training.csv",
        "w",
        newline=""
    ) as archivo:

        writer = csv.writer(archivo)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        writer.writerows(historial)

    print("Best epoch:", mejor_epoch)
    print("Best validation accuracy:", mejor_accuracy)
    print("Checkpoint saved:", nombre + ".pt")


def entrenar_jerarquia():

    print("Device:", device)

    x_train, y_train, x_val, y_val = cargar_datos()

    entrenar_modelo(
        Router(),
        "router",
        x_train,
        etiquetas_router(y_train),
        x_val,
        etiquetas_router(y_val)
    )

    configuraciones = [
        (0, 64, "upper"),
        (1, 32, "lower"),
        (2, 32, "footwear")
    ]

    for grupo, ocultas, nombre in configuraciones:

        x_train_g, y_train_g = datos_especialista(
            x_train, y_train, grupo
        )

        x_val_g, y_val_g = datos_especialista(
            x_val, y_val, grupo
        )

        model = Specialist(
            ocultas,
            len(GRUPOS[grupo])
        )

        entrenar_modelo(
            model,
            nombre,
            x_train_g,
            y_train_g,
            x_val_g,
            y_val_g
        )

    print("\nHierarchy training completed!")


if __name__ == "__main__":
    entrenar_jerarquia()
