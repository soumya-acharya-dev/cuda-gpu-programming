//gpu kernel doubles every number in the array

#include<stdio.h>
__global__ void doubleNumbers(int *d_arr, int n)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if(id<n)
	{
		d_arr[id] = d_arr[id]*2;
	}
}

int main()
{
	int n = 5;
	int bytes = n*sizeof(int);
	
	//CPU (Host) array
	int h_arr[5] = {10,20,30,40,50};
	
	//allocate memory
	int *d_arr;
	cudaMalloc(&d_arr, bytes);
	
	//copy data CPU->GPU
	cudaMemcpy(d_arr, h_arr, bytes, cudaMemcpyHostToDevice);
	
	//Run kernel on GPU (1 block, 5 threads)
	doubleNumbers<<<1, 5>>>(d_arr, n);

	//copy result back from GPU to the CPU
	cudaMemcpy(h_arr, d_arr, bytes, cudaMemcpyDeviceToHost);

	//print results on CPU
	for(int i=0; i<n; i++)
	{
		printf("%d ", h_arr[i]);
	}
	printf("\n");

	//free the memory
	cudaFree(d_arr);
	return 0;
}
	