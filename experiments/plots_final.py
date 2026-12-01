import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"

with open(RESULTS / "benchmark_statistics.csv") as archivo:
    datos = list(csv.DictReader(archivo))

configuraciones = [
    ("Sequential", 1),
    ("OpenMP", 4),
    ("SIMD NEON", 1),
    ("CUDA", 0)
]

nombres = [
    "Sequential",
    "OpenMP (4)",
    "SIMD NEON",
    "CUDA"
]

modelos = ["Flat", "Hierarchy"]


def buscar(backend, hilos, modelo):
    for fila in datos:
        if (
            fila["backend"] == backend
            and int(fila["threads"]) == hilos
            and fila["model"] == modelo
        ):
            return fila

    raise ValueError("Configuration not found")


def guardar(nombre):
    plt.tight_layout()
    plt.savefig(RESULTS / nombre, dpi=300)
    plt.close()
    print(f"Saved: {nombre}")


def barras(campo, error, titulo, unidad, archivo):
    plt.figure(figsize=(10, 6))

    posiciones = list(range(len(nombres)))
    ancho = 0.35

    for i, modelo in enumerate(modelos):

        filas = [
            buscar(backend, hilos, modelo)
            for backend, hilos in configuraciones
        ]

        valores = [
            float(fila[campo]) for fila in filas
        ]

        errores = None

        if error:
            errores = [
                float(fila[error]) for fila in filas
            ]

        x = [
            p + (i - 0.5) * ancho
            for p in posiciones
        ]

        plt.bar(
            x,
            valores,
            width=ancho,
            yerr=errores,
            capsize=4,
            label=modelo
        )

    plt.xticks(posiciones, nombres)
    plt.ylabel(unidad)
    plt.title(titulo)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    guardar(archivo)


# 1. Tiempo total
barras(
    "mean_total_ms",
    "std_total_ms",
    "Mean Execution Time",
    "Time (ms)",
    "final_execution_time.png"
)

# 2. Latencia
barras(
    "mean_latency_ms",
    "std_latency_ms",
    "Mean Inference Latency",
    "Latency (ms/image)",
    "final_latency.png"
)

# 3. Throughput
barras(
    "mean_throughput",
    "std_throughput",
    "Mean Throughput",
    "Images per second",
    "final_throughput.png"
)

# 4. Accuracy
barras(
    "mean_accuracy",
    None,
    "Classification Accuracy",
    "Accuracy (%)",
    "final_accuracy.png"
)

# 5. Speedup
plt.figure(figsize=(10, 6))

posiciones = list(range(len(nombres)))
ancho = 0.35

for i, modelo in enumerate(modelos):

    referencia = float(
        buscar("Sequential", 1, modelo)["mean_total_ms"]
    )

    valores = []

    for backend, hilos in configuraciones:

        tiempo = float(
            buscar(backend, hilos, modelo)["mean_total_ms"]
        )

        valores.append(referencia / tiempo)

    x = [
        p + (i - 0.5) * ancho
        for p in posiciones
    ]

    plt.bar(x, valores, width=ancho, label=modelo)

plt.xticks(posiciones, nombres)
plt.ylabel("Speedup (x)")
plt.title("Speedup Relative to Sequential")
plt.axhline(1, linestyle="--")
plt.legend()
plt.grid(axis="y", alpha=0.25)

guardar("final_speedup.png")


# 6. Escalabilidad OpenMP
plt.figure(figsize=(10, 6))

hilos = [1, 2, 4, 8]

for modelo in modelos:

    tiempos = [
        float(
            buscar("OpenMP", n, modelo)["mean_total_ms"]
        )
        for n in hilos
    ]

    errores = [
        float(
            buscar("OpenMP", n, modelo)["std_total_ms"]
        )
        for n in hilos
    ]

    plt.errorbar(
        hilos,
        tiempos,
        yerr=errores,
        marker="o",
        capsize=4,
        label=modelo
    )

plt.xticks(hilos)
plt.xlabel("Number of threads")
plt.ylabel("Execution time (ms)")
plt.title("OpenMP Scalability")
plt.legend()
plt.grid(alpha=0.25)

guardar("final_scalability.png")

print("\nAll final plots generated successfully!")