#include<stdio.h>

int main()
{
    int deviceId = 0;
    cudaDeviceProp prop;

    //fetch all specs for our GPU (4070ti)
    cudaGetDeviceProperties(&prop, deviceId);

    printf("=== GPU Hardware Report ===\n");
    printf("GPU Name:  %s\n", prop.name);
    printf("Compute Capability:  %d.%d (sm_%d%d)\n", prop.major, prop.minor, prop.major, prop.minor);
    //Printing Streaming Multiprocessors using prop.multiProcesorCount
    printf("Streaming Multiprocessors (SMs): %d\n", prop.multiProcessorCount);
    //printing warp size using prop.warpSize
    printf("Warp Size:  %d threads  \n", prop.warpSize);
    printf("Max blocks per SM:   %d\n", prop.maxBlocksPerMultiProcessor);
    printf("Max threads per block:    %d\n", prop.maxThreadsPerBlock);
    printf("Max warps per MultiProcessor:   %d\n", prop.maxThreadsPerMultiProcessor/32);
    printf("Shared Memory per block:   %zu KB\n", prop.sharedMemPerBlock/1024);
    printf("L2 cache size:   %d MB\n", prop.l2CacheSize / (1024 * 1024));
    printf("Total Global VRAM:   %.2f GB \n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    return 0;
}