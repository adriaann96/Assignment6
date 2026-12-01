import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def cargar(nombre):
    with open(RESULTS / f"predictions_{nombre}.csv") as archivo:
        return list(csv.DictReader(archivo))


sequential = cargar("sequential")
openmp = cargar("openmp")
simd = cargar("simd")
cuda = cargar("cuda")

resultados = []

for nombre, datos in [("OpenMP", openmp),("SIMD NEON", simd),("CUDA", cuda)]:

    if len(datos) != len(sequential) or len(datos) != 10000:
        raise ValueError("Incorrect number of predictions")

    for a, b in zip(sequential, datos):
        if a["image"] != b["image"] or a["label"] != b["label"]:
            raise ValueError("Images or labels do not match")

    for modelo in ["flat", "hierarchy"]:

        coincidencias = 0

        for a, b in zip(sequential, datos):
            if a[modelo] == b[modelo]:
                coincidencias += 1

        total = len(sequential)
        diferencias = total - coincidencias
        porcentaje = coincidencias * 100 / total

        print(f"\nSequential vs {nombre}")
        print(f"Model: {modelo}")
        print(f"Total images: {total}")
        print(f"Matching predictions: {coincidencias}")
        print(f"Different predictions: {diferencias}")
        print(f"Agreement: {porcentaje:.2f}%")

        resultados.append([
            nombre,
            modelo,
            total,
            coincidencias,
            diferencias,
            porcentaje
        ])

with open(RESULTS / "prediction_validation.csv", "w", newline="") as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "backend",
        "model",
        "total_images",
        "matches",
        "differences",
        "agreement"
    ])

    escritor.writerows(resultados)

print("\nValidation results saved successfully!")