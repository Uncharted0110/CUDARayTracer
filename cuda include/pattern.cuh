#pragma once

#include "color.cuh"
#include "math.cuh"
#include "matrices.cuh"

#include <cmath>

enum PatternType {
	PATTERN_NONE = 0,
	PATTERN_STRIPE = 1,
	PATTERN_GRADIENT = 2,
	PATTERN_RING = 3,
	PATTERN_CHECKERED = 4,
	PATTERN_RADIAL_GRADIENT = 5,
	PATTERN_CHECKERED_STRIPS = 6,
	PATTERN_TEST = 7
};

enum RingAxes {
	RING_XY = 1,
	RING_YZ = 2,
	RING_XZ = 3
};

struct StripePattern {
	Color a;
	Color b;
	Matrix4x4 transform;
	Matrix4x4 inverse;
};

struct Pattern {
	PatternType type;
	Color a;
	Color b;
	Color stripe2_a;
	Color stripe2_b;
	Matrix4x4 transform;
	Matrix4x4 inverse;
	Matrix4x4 stripe1_inverse;
	Matrix4x4 stripe2_inverse;
	int axes;

	__host__ __device__
	Pattern() :
		type(PATTERN_NONE),
		a(1.0f, 1.0f, 1.0f),
		b(0.0f, 0.0f, 0.0f),
		stripe2_a(1.0f, 1.0f, 1.0f),
		stripe2_b(0.0f, 0.0f, 0.0f),
		axes(RING_XY)
	{}
};

__host__ __device__
inline bool PatternBandEven(float value) {
	return (static_cast<int>(floorf(value)) % 2) == 0;
}

__host__ __device__
inline float RingRadius(const Entity& point, int axes) {
	float sum = 0.0f;
	switch (axes) {
	case RING_XY:
		sum = point.x * point.x + point.y * point.y;
		break;
	case RING_YZ:
		sum = point.y * point.y + point.z * point.z;
		break;
	case RING_XZ:
		sum = point.z * point.z + point.x * point.x;
		break;
	default:
		sum = point.x * point.x + point.y * point.y;
		break;
	}
	return sqrtf(sum);
}

// Port of StripePattern::PatternAt from TheRayTracerChallenge/Patterns.cpp
__host__ __device__
inline Color StripePatternAt(const StripePattern& pattern, const Entity& point) {
	return PatternBandEven(point.x) ? pattern.a : pattern.b;
}

// Port of Gradient::PatternAt
__host__ __device__
inline Color GradientPatternAt(const Pattern& pattern, const Entity& point) {
	const float t = point.x - floorf(point.x);
	return pattern.a + (pattern.b - pattern.a) * t;
}

// Port of RingPattern::PatternAt
__host__ __device__
inline Color RingPatternAt(const Pattern& pattern, const Entity& point) {
	const float radius = RingRadius(point, pattern.axes);
	return PatternBandEven(radius) ? pattern.a : pattern.b;
}

// Port of CheckeredPattern::PatternAt
__host__ __device__
inline Color CheckeredPatternAt(const Pattern& pattern, const Entity& point) {
	const float exp = floorf(point.x) + floorf(point.y) + floorf(point.z);
	return PatternBandEven(exp) ? pattern.a : pattern.b;
}

// Port of RadialGradient::PatternAt
__host__ __device__
inline Color RadialGradientPatternAt(const Pattern& pattern, const Entity& point) {
	const float radius = RingRadius(point, pattern.axes);
	const float t = radius - floorf(radius);
	return pattern.a + (pattern.b - pattern.a) * t;
}

// Port of CheckeredStrips::PatternAt
__host__ __device__
inline Color CheckeredStripsPatternAt(const Pattern& pattern, Entity point) {
	const float exp = floorf(point.x) + floorf(point.y) + floorf(point.z);
	point = MultiplyMatrixEntity(pattern.transform, point);

	StripePattern stripe;
	if (PatternBandEven(exp)) {
		stripe.a = pattern.a;
		stripe.b = pattern.b;
		stripe.inverse = pattern.stripe1_inverse;
		return StripePatternAt(stripe, MultiplyMatrixEntity(pattern.stripe1_inverse, point));
	}

	stripe.a = pattern.stripe2_a;
	stripe.b = pattern.stripe2_b;
	stripe.inverse = pattern.stripe2_inverse;
	return StripePatternAt(stripe, MultiplyMatrixEntity(pattern.stripe2_inverse, point));
}

// Port of Test_Pattern::PatternAt
__host__ __device__
inline Color TestPatternAt(const Entity& point) {
	return Color(point.x, point.y, point.z);
}

__host__ __device__
inline Color PatternAt(const Pattern& pattern, Entity point) {
	if (pattern.type == PATTERN_NONE) {
		return pattern.a;
	}

	point = MultiplyMatrixEntity(pattern.inverse, point);

	switch (pattern.type) {
	case PATTERN_STRIPE:
		return PatternBandEven(point.x) ? pattern.a : pattern.b;
	case PATTERN_GRADIENT:
		return GradientPatternAt(pattern, point);
	case PATTERN_RING:
		return RingPatternAt(pattern, point);
	case PATTERN_CHECKERED:
		return CheckeredPatternAt(pattern, point);
	case PATTERN_RADIAL_GRADIENT:
		return RadialGradientPatternAt(pattern, point);
	case PATTERN_CHECKERED_STRIPS:
		return CheckeredStripsPatternAt(pattern, point);
	case PATTERN_TEST:
		return TestPatternAt(point);
	case PATTERN_NONE:
	default:
		return pattern.a;
	}
}
