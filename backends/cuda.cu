#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <chrono>
#include <cuda_runtime.h>
#include <unordered_map>

using namespace std;

// Cargar pesos y bias desde archivos binarios
vector<float> cargar(string ruta, int cantidad) {
    ifstream archivo(ruta, ios::binary);

    if (!archivo) {
        throw runtime_error("Error opening: " + ruta);
    }

    vector<float> datos(cantidad);

    if (!archivo.read(
        reinterpret_cast<char*>(datos.data()),
        cantidad * sizeof(float))) {
        throw runtime_error("Error reading: " + ruta);
    }

    return datos;
}

// Operacion de una capa lineal

// Verificar errores de CUDA
void verificar(cudaError_t error) {
    if (error != cudaSuccess) {
        throw runtime_error(cudaGetErrorString(error));
    }
}

// Kernel CUDA para una capa lineal
__global__ void kernel_lineal(
    const float* entrada,
    const float* pesos,
    const float* bias,
    float* resultado,
    int entradas,
    int salidas
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < salidas) {
        float suma = bias[i];

        for (int j = 0; j < entradas; j++) {
            suma += pesos[i * entradas + j] * entrada[j];
        }

        resultado[i] = suma;
    }
}

// Mantener los pesos y bias en la GPU
unordered_map<const float*, float*> memoria_gpu;

float* obtener_gpu(const vector<float>& datos) {
    const float* clave = datos.data();

    if (memoria_gpu.count(clave)) {
        return memoria_gpu.at(clave);
    }

    float* dispositivo;

    verificar(cudaMalloc(
        &dispositivo,
        datos.size() * sizeof(float)
    ));

    verificar(cudaMemcpy(
        dispositivo,
        datos.data(),
        datos.size() * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    memoria_gpu[clave] = dispositivo;

    return dispositivo;
}

// Operacion de una capa lineal con CUDA
vector<float> lineal(
    const vector<float>& entrada,
    const vector<float>& pesos,
    const vector<float>& bias,
    int entradas,
    int salidas
) {
    vector<float> resultado(salidas);

    static float* d_entrada = nullptr;
    static float* d_resultado = nullptr;

    if (d_entrada == nullptr) {
        verificar(cudaMalloc(
            &d_entrada, 784 * sizeof(float)
        ));

        verificar(cudaMalloc(
            &d_resultado, 256 * sizeof(float)
        ));
    }

    float* d_pesos = obtener_gpu(pesos);
    float* d_bias = obtener_gpu(bias);

    verificar(cudaMemcpy(
        d_entrada,
        entrada.data(),
        entradas * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    int hilos = 128;
    int bloques = (salidas + hilos - 1) / hilos;

    kernel_lineal<<<bloques, hilos>>>(
        d_entrada,
        d_pesos,
        d_bias,
        d_resultado,
        entradas,
        salidas
    );

    verificar(cudaGetLastError());

    verificar(cudaMemcpy(
        resultado.data(),
        d_resultado,
        salidas * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    return resultado;
}

// Funcion de activacion ReLU
void relu(vector<float>& datos) {
    for (int i = 0; i < datos.size(); i++) {
        if (datos[i] < 0) {
            datos[i] = 0;
        }
    }
}

// Obtener la clase con mayor valor
int argmax(const vector<float>& datos) {
    int posicion = 0;

    for (int i = 1; i < datos.size(); i++) {
        if (datos[i] > datos[posicion]) {
            posicion = i;
        }
    }

    return posicion;
}

// Modelo Flat MLP
class FlatMLP {
private:
    vector<float> w1, b1;
    vector<float> w2, b2;
    vector<float> w3, b3;

public:
    FlatMLP(string ruta) {
        w1 = cargar(ruta + "/network_1_weight.bin", 256 * 784);
        b1 = cargar(ruta + "/network_1_bias.bin", 256);

        w2 = cargar(ruta + "/network_3_weight.bin", 128 * 256);
        b2 = cargar(ruta + "/network_3_bias.bin", 128);

        w3 = cargar(ruta + "/network_5_weight.bin", 10 * 128);
        b3 = cargar(ruta + "/network_5_bias.bin", 10);
    }

    vector<float> forward(const vector<float>& entrada) {
        vector<float> x;

        x = lineal(entrada, w1, b1, 784, 256);
        relu(x);

        x = lineal(x, w2, b2, 256, 128);
        relu(x);

        x = lineal(x, w3, b3, 128, 10);

        return x;
    }

    int predecir(const vector<float>& entrada) {
        return argmax(forward(entrada));
    }
};

// Modelo para el Router y los especialistas
class SmallMLP {
private:
    vector<float> w1, b1;
    vector<float> w2, b2;

    int ocultas;
    int clases;

public:
    SmallMLP(string ruta, int ocultas, int clases) {
        this->ocultas = ocultas;
        this->clases = clases;

        w1 = cargar(ruta + "/network_1_weight.bin", ocultas * 784);
        b1 = cargar(ruta + "/network_1_bias.bin", ocultas);

        w2 = cargar(ruta + "/network_3_weight.bin", clases * ocultas);
        b2 = cargar(ruta + "/network_3_bias.bin", clases);
    }

    vector<float> forward(const vector<float>& entrada) {
        vector<float> x;

        x = lineal(entrada, w1, b1, 784, ocultas);
        relu(x);

        x = lineal(x, w2, b2, ocultas, clases);

        return x;
    }

    int predecir(const vector<float>& entrada) {
        return argmax(forward(entrada));
    }
};

// Modelo jerarquico
class Hierarchy {
private:
    SmallMLP router;
    SmallMLP upper;
    SmallMLP lower;
    SmallMLP footwear;

public:
    Hierarchy() :
        router("weights/router", 64, 4),
        upper("weights/upper", 64, 4),
        lower("weights/lower", 32, 2),
        footwear("weights/footwear", 32, 3) {
    }

    int predecir(const vector<float>& entrada) {
        int grupo = router.predecir(entrada);

        if (grupo == 0) {
            vector<int> clases = {0, 2, 4, 6};
            return clases[upper.predecir(entrada)];
        }

        if (grupo == 1) {
            vector<int> clases = {1, 3};
            return clases[lower.predecir(entrada)];
        }

        if (grupo == 2) {
            vector<int> clases = {5, 7, 9};
            return clases[footwear.predecir(entrada)];
        }

        return 8;
    }
};


int main() {
    try {
        FlatMLP flat("weights/flat");
        Hierarchy hierarchy;

        cout << "Weights loaded successfully!" << endl;

        int repeticiones = 10000;

        // Cargar imagenes de prueba
        vector<float> imagenes = cargar(
            "data/test_images.bin",
            repeticiones * 784
        );

        // Cargar etiquetas
        ifstream archivo(
            "data/test_labels.bin",
            ios::binary
        );

        vector<unsigned char> etiquetas(repeticiones);

        if (!archivo.read(
            reinterpret_cast<char*>(etiquetas.data()),
            repeticiones
        )) {
            throw runtime_error("Error reading labels");
        }

        cout << "Test data loaded successfully!" << endl;

        vector<float> imagen(784);
        vector<int> prediccionesFlat(repeticiones);
        vector<int> prediccionesHierarchy(repeticiones);

        int correctasFlat = 0;
        int correctasHierarchy = 0;

        long long sumaFlat = 0;
        long long sumaHierarchy = 0;

        // Calentamiento
        for (int i = 0; i < 10; i++) {
            copy_n(
                imagenes.begin() + i * 784,
                784,
                imagen.begin()
            );

            flat.predecir(imagen);
            hierarchy.predecir(imagen);
        }

        // Benchmark Flat
        auto inicioFlat = chrono::steady_clock::now();

        for (int i = 0; i < repeticiones; i++) {
            copy_n(
                imagenes.begin() + i * 784,
                784,
                imagen.begin()
            );

            int prediccion = flat.predecir(imagen);
            prediccionesFlat[i] = prediccion;

            sumaFlat += prediccion;

            if (prediccion == etiquetas[i]) {
                correctasFlat++;
            }
        }

        auto finFlat = chrono::steady_clock::now();

        double tiempoFlat =
            chrono::duration<double, milli>(
                finFlat - inicioFlat
            ).count();

        // Benchmark Hierarchy
        auto inicioHierarchy = chrono::steady_clock::now();

        for (int i = 0; i < repeticiones; i++) {
            copy_n(
                imagenes.begin() + i * 784,
                784,
                imagen.begin()
            );

            int prediccion = hierarchy.predecir(imagen);
            prediccionesHierarchy[i] = prediccion;

            sumaHierarchy += prediccion;

            if (prediccion == etiquetas[i]) {
                correctasHierarchy++;
            }
        }

        auto finHierarchy = chrono::steady_clock::now();

        double tiempoHierarchy =
            chrono::duration<double, milli>(
                finHierarchy - inicioHierarchy
            ).count();

        // Resultados
        cout << "Backend: CUDA" << endl;
        cout << "Iterations: " << repeticiones << endl;

        cout << "Flat total ms: "
             << tiempoFlat << endl;

        cout << "Flat latency ms: "
             << tiempoFlat / repeticiones << endl;

        cout << "Flat throughput: "
             << repeticiones * 1000.0 / tiempoFlat << endl;

        cout << "Flat accuracy: "
             << correctasFlat * 100.0 / repeticiones
             << "%" << endl;

        cout << "Hierarchy total ms: "
             << tiempoHierarchy << endl;

        cout << "Hierarchy latency ms: "
             << tiempoHierarchy / repeticiones << endl;

        cout << "Hierarchy throughput: "
             << repeticiones * 1000.0 / tiempoHierarchy << endl;

        cout << "Hierarchy accuracy: "
             << correctasHierarchy * 100.0 / repeticiones
             << "%" << endl;

        cout << "Checksum Flat: "
             << sumaFlat << endl;

        cout << "Checksum Hierarchy: "
             << sumaHierarchy << endl;
                     // Guardar predicciones individuales
        ofstream salida("results/predictions_cuda.csv");

        if (!salida) {
            throw runtime_error("Error opening predictions file");
        }

        salida << "image,label,flat,hierarchy\n";

        for (int i = 0; i < repeticiones; i++) {
            salida << i << ","
                   << static_cast<int>(etiquetas[i]) << ","
                   << prediccionesFlat[i] << ","
                   << prediccionesHierarchy[i] << "\n";
        }

        salida.close();

        if (!salida) {
            throw runtime_error("Error writing predictions file");
        }

        cout << "Predictions saved successfully!" << endl;
    } catch (const exception& error) {
        cerr << error.what() << endl;
        return 1;
    }

    return 0;
}