#include<stdio.h>

__global__ void helloFromGPU()
{
	printf("Hello from Rtx 4070 TI, Thread %d and Block %d \n",threadIdx.x, blockIdx.x);
}

int main()
{
	//launch one block with 35 threads
	helloFromGPU<<<1, 37>>>();
	
	//wait for the GPU to finish before exiting
	cudaDeviceSynchronize();
	return 0;
}
