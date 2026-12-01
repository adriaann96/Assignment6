
import torch
import numpy as np
import random
import csv

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import cargar_imagenes, cargar_etiquetas
from reference import ReferenceMLP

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

    imagenes = cargar_imagenes("train-images-idx3-ubyte.gz")
    etiquetas = cargar_etiquetas("train-labels-idx1-ubyte.gz")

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

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    val_dataset = TensorDataset(
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader


def entrenar():
    print("Device:", device)

    train_loader, val_loader = cargar_datos()

    model = ReferenceMLP().to(device)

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

            predicciones = salidas.argmax(dim=1)

            train_correct += (
                predicciones == etiquetas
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

                predicciones = salidas.argmax(dim=1)

                val_correct += (
                    predicciones == etiquetas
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
                ROOT / "checkpoints" / "flat.pt"
            )

    with open(
        ROOT / "results" / "flat_training.csv",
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

    print("\nTraining completed!")
    print("Best epoch:", mejor_epoch)
    print("Best validation accuracy:", mejor_accuracy)
    print("Checkpoint saved: checkpoints/flat.pt")


if __name__ == "__main__":
    entrenar()
