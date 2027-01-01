#pragma once
#include "cuda_runtime.h"

class Intersection {
public:
	float t;
	int shapeIndex;
	int triangleIndex;
	float u = 0, v = 0;

	__host__ __device__ Intersection() : t(0), shapeIndex(-1), triangleIndex(-1) {};
	__host__ __device__ Intersection(float t, int index) : t(t), shapeIndex(index), triangleIndex(-1) {}
	__host__ __device__ Intersection(float t, int index, int triangle) : t(t), shapeIndex(index), triangleIndex(triangle) {}
};