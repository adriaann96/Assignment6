import subprocess
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

pruebas = [
    ("Sequential", "sequential", 1),
    ("OpenMP", "openmp", 1),
    ("OpenMP", "openmp", 2),
    ("OpenMP", "openmp", 4),
    ("OpenMP", "openmp", 8),
    ("SIMD NEON", "simd", 1)
]

resultados = []

for nombre, archivo, hilos in pruebas:

    print(f"Running {nombre} - {hilos} threads...", flush=True)

    entorno = os.environ.copy()
    entorno["OMP_NUM_THREADS"] = str(hilos)

    proceso = subprocess.run(
        [str(ROOT / "backends" / archivo)],
        cwd=ROOT,
        env=entorno,
        capture_output=True,
        text=True,
        check=True,
        timeout=120
    )

    print(proceso.stdout)

    datos = {}

    for linea in proceso.stdout.splitlines():
        if ":" in linea:
            clave, valor = linea.split(":", 1)
            datos[clave.strip()] = valor.strip()

    for modelo in ["Flat", "Hierarchy"]:

        resultados.append({
            "backend": nombre,
            "model": modelo,
            "threads": hilos,
            "iterations": datos["Iterations"],
            "total_ms": datos[f"{modelo} total ms"],
            "latency_ms": datos[f"{modelo} latency ms"],
            "throughput": datos[f"{modelo} throughput"],
            "checksum": datos[f"Checksum {modelo}"]
        })

ruta = ROOT / "results" / "benchmark.csv"
ruta.parent.mkdir(exist_ok=True)

with open(ruta, "w", newline="") as archivo:

    escritor = csv.DictWriter(
        archivo,
        fieldnames=resultados[0].keys()
    )

    escritor.writeheader()
    escritor.writerows(resultados)

print("Benchmark completed successfully!")
print(f"Results saved in: {ruta}")