import csv
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

with open(RESULTS / "benchmark.csv") as archivo:
    datos = list(csv.DictReader(archivo))

modelos = ["Flat", "Hierarchy"]

configuraciones = [
    ("Sequential", "1"),
    ("OpenMP", "4"),
    ("SIMD NEON", "1")
]

nombres = ["Sequential", "OpenMP (4)", "SIMD NEON"]


def obtener(backend, hilos, modelo, metrica):
    for fila in datos:
        if (
            fila["backend"] == backend
            and fila["threads"] == hilos
            and fila["model"] == modelo
        ):
            return float(fila[metrica])

    raise ValueError("Missing benchmark data")


def guardar(nombre):
    plt.tight_layout()
    plt.savefig(RESULTS / nombre, dpi=300)
    plt.close()
    print("Created:", nombre)


# 1. Latency
plt.figure(figsize=(9, 5))

for modelo in modelos:
    valores = [
        obtener(b, h, modelo, "latency_ms")
        for b, h in configuraciones
    ]

    plt.plot(nombres, valores, marker="o", label=modelo)

plt.title("Inference Latency")
plt.ylabel("Latency (ms)")
plt.legend()
plt.grid(alpha=0.3)
guardar("latency.png")


# 2. Throughput
plt.figure(figsize=(9, 5))

for modelo in modelos:
    valores = [
        obtener(b, h, modelo, "throughput")
        for b, h in configuraciones
    ]

    plt.plot(nombres, valores, marker="o", label=modelo)

plt.title("Inference Throughput")
plt.ylabel("Inferences per second")
plt.legend()
plt.grid(alpha=0.3)
guardar("throughput.png")


# 3. Speedup
plt.figure(figsize=(9, 5))

for modelo in modelos:
    base = obtener("Sequential", "1", modelo, "total_ms")

    valores = [
        base / obtener(b, h, modelo, "total_ms")
        for b, h in configuraciones
    ]

    plt.plot(nombres, valores, marker="o", label=modelo)

plt.title("Speedup vs Sequential")
plt.ylabel("Speedup (x)")
plt.axhline(1, linestyle="--")
plt.legend()
plt.grid(alpha=0.3)
guardar("speedup.png")


# 4. OpenMP scalability
plt.figure(figsize=(9, 5))

hilos = [1, 2, 4, 8]

for modelo in modelos:
    valores = [
        obtener("OpenMP", str(h), modelo, "total_ms")
        for h in hilos
    ]

    plt.plot(hilos, valores, marker="o", label=modelo)

plt.title("OpenMP Scalability")
plt.xlabel("Requested threads")
plt.ylabel("Execution time (ms)")
plt.xticks(hilos)
plt.legend()
plt.grid(alpha=0.3)
guardar("scalability.png")

print("All plots generated successfully!")