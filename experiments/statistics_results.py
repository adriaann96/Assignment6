import csv
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
REPETITIONS = RESULTS / "repetitions"

configuraciones = [
    ("Sequential", 1, "sequential"),
    ("OpenMP", 1, "openmp_1"),
    ("OpenMP", 2, "openmp_2"),
    ("OpenMP", 4, "openmp_4"),
    ("OpenMP", 8, "openmp_8"),
    ("SIMD NEON", 1, "simd"),
    ("CUDA", 0, "cuda")
]

resultados = []

for backend, hilos, nombre in configuraciones:

    for modelo in ["Flat", "Hierarchy"]:

        tiempos = []
        latencias = []
        throughputs = []
        accuracies = []

        for i in range(1, 6):

            ruta = REPETITIONS / f"{nombre}_{i}.txt"
            contenido = ruta.read_text()

            if "Predictions saved successfully!" not in contenido:
                raise ValueError(f"Incomplete execution: {ruta}")

            datos = {}

            for linea in contenido.splitlines():
                if ":" in linea:
                    clave, valor = linea.split(":", 1)
                    datos[clave.strip()] = valor.strip()

            if int(datos["Iterations"]) != 10000:
                raise ValueError(f"Incorrect iterations: {ruta}")

            if backend == "OpenMP":
                if int(datos["Effective threads"]) != hilos:
                    raise ValueError(f"Incorrect threads: {ruta}")

            tiempos.append(float(datos[f"{modelo} total ms"]))
            latencias.append(float(datos[f"{modelo} latency ms"]))
            throughputs.append(float(datos[f"{modelo} throughput"]))
            accuracies.append(
                float(datos[f"{modelo} accuracy"].replace("%", ""))
            )

        promedio = statistics.mean(tiempos)
        desviacion = statistics.stdev(tiempos)

        resultados.append([
            backend,
            hilos,
            modelo,
            5,
            promedio,
            desviacion,
            statistics.mean(latencias),
            statistics.stdev(latencias),
            statistics.mean(throughputs),
            statistics.stdev(throughputs),
            statistics.mean(accuracies)
        ])

        print(f"\n{backend} - {hilos} threads - {modelo}")
        print(f"Mean time: {promedio:.4f} ms")
        print(f"Standard deviation: {desviacion:.4f} ms")
        print(f"Mean accuracy: {statistics.mean(accuracies):.2f}%")

with open(RESULTS / "benchmark_statistics.csv", "w", newline="") as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "backend",
        "threads",
        "model",
        "repetitions",
        "mean_total_ms",
        "std_total_ms",
        "mean_latency_ms",
        "std_latency_ms",
        "mean_throughput",
        "std_throughput",
        "mean_accuracy"
    ])

    escritor.writerows(resultados)

print("\nStatistics saved successfully!")