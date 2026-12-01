
import torch
import numpy as np
import json
import hashlib

from pathlib import Path
from reference import ReferenceMLP
from hierarchy import Router, Specialist, GRUPOS

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS = ROOT / "checkpoints"
WEIGHTS = ROOT / "weights"

WEIGHTS.mkdir(exist_ok=True)


def exportar_modelo(nombre, modelo):

    ruta = CHECKPOINTS / f"{nombre}.pt"

    pesos = torch.load(
        ruta,
        map_location="cpu",
        weights_only=True
    )

    modelo.load_state_dict(pesos)

    modelo.eval()
    modelo.requires_grad_(False)

    carpeta = WEIGHTS / nombre
    carpeta.mkdir(exist_ok=True)

    informacion = {
        "model": nombre,
        "dtype": "float32",
        "parameters": 0,
        "checkpoint_sha256": hashlib.sha256(
            ruta.read_bytes()
        ).hexdigest(),
        "tensors": []
    }

    for nombre_tensor, tensor in modelo.state_dict().items():

        datos = tensor.detach().cpu().numpy()

        datos = np.ascontiguousarray(
            datos, dtype="<f4"
        )

        archivo = nombre_tensor.replace(".", "_") + ".bin"

        datos.tofile(carpeta / archivo)

        informacion["parameters"] += datos.size

        informacion["tensors"].append({
            "name": nombre_tensor,
            "file": archivo,
            "shape": list(datos.shape),
            "elements": int(datos.size),
            "bytes": int(datos.nbytes)
        })

    with open(carpeta / "metadata.json", "w") as archivo:

        json.dump(informacion, archivo, indent=4)

    print(
        f"{nombre}: "
        f"{informacion['parameters']} parameters exported"
    )

    return informacion["parameters"]


def exportar():

    modelos = {
        "flat": ReferenceMLP(),
        "router": Router(),
        "upper": Specialist(64, 4),
        "lower": Specialist(32, 2),
        "footwear": Specialist(32, 3)
    }

    total = 0

    for nombre, modelo in modelos.items():

        total += exportar_modelo(nombre, modelo)

    split = np.load(
        ROOT / "data" / "split_indices.npz"
    )

    configuracion = {
        "input_size": 784,
        "dtype": "float32",
        "byte_order": "little",
        "mean": split["mean"].tolist(),
        "std": split["std"].tolist(),
        "pixel_scale": 255.0,
        "groups": GRUPOS
    }

    with open(WEIGHTS / "config.json", "w") as archivo:

        json.dump(configuracion, archivo, indent=4)

    print("\nTotal exported parameters:", total)
    print("Total weight bytes:", total * 4)
    print("Export completed successfully!")


if __name__ == "__main__":
    exportar()
