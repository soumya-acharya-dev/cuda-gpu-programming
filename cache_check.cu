#include <stdio.h>
#include <cuda_runtime.h>

int main(void) {
    int l2_bytes = 0;
    cudaError_t err = cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0);

    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("L2 Cache Size: %d bytes (%.2f MB)\n", l2_bytes, l2_bytes / (1024.0 * 1024.0));
    return 0;
}
