#include <iostream>
#include <omp.h>

int main() {
    std::cout << "OpenMP working!" << std::endl;
    std::cout << "Available threads: "
              << omp_get_max_threads() << std::endl;

    return 0;
}