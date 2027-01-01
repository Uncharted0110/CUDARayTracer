#pragma once

#include "math.cuh"
#include "color.cuh"
#include "material.cuh"
#include "shape.cuh"

#define BLACK Color(0.0f, 0.0f, 0.0f)

enum LightType {
    LIGHT_POINT = 0,
    LIGHT_SPOT = 1
};

struct Light {
    int type;
    Entity position;
    Entity direction;
    Color intensity;
    float falloff;
    float inner_cos;
    float outer_cos;
};

__device__ Entity Reflect(Entity in, Entity normal) {
    return Subtract(in, Multiply(normal, 2.0f * DotProduct(in, normal)));
}

__device__ inline float Saturate(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

__device__ inline float DistanceFalloff(float falloff, float distance) {
    if (falloff <= 0.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + falloff * distance * distance);
}

__device__ inline float SpotConeFactor(const Light& light, const Entity& pointPos) {
    Entity toPoint = Subtract(pointPos, light.position);
    if (Magnitude(toPoint) <= 1.0e-6f) {
        return 1.0f;
    }
    toPoint = Normalize(toPoint);
    const float cosine = DotProduct(toPoint, Normalize(light.direction));
    if (cosine <= light.outer_cos) {
        return 0.0f;
    }
    if (cosine >= light.inner_cos) {
        return 1.0f;
    }
    const float t = (cosine - light.outer_cos) / fmaxf(light.inner_cos - light.outer_cos, 1.0e-5f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ Color ShadeLightSample(
    const Material& mat,
    const Color& surfaceColor,
    const Entity& pointPos,
    const Entity& eye_v,
    const Entity& normal_v,
    const Entity& lightPos,
    const Color& intensity,
    float attenuation)
{
    Entity toLight = Subtract(lightPos, pointPos);
    const float distance = Magnitude(toLight);
    if (distance <= 1.0e-6f || attenuation <= 0.0f) {
        return BLACK;
    }

    const Entity light_v = Multiply(toLight, 1.0f / distance);
    const float lightv_dot_normalv = DotProduct(light_v, normal_v);
    if (lightv_dot_normalv < 0.0f) {
        return BLACK;
    }

    const Color effective = surfaceColor * intensity * attenuation;
    Color diffuse = effective * mat.diffuse * lightv_dot_normalv;
    Color specular = BLACK;

    const Entity reflect_v = Reflect(Negate(light_v), normal_v);
    const float reflectv_dot_eyev = DotProduct(reflect_v, eye_v);
    if (reflectv_dot_eyev > 0.0f) {
        const float factor = powf(reflectv_dot_eyev, mat.shininess);
        specular = intensity * (mat.specular * factor * attenuation);
    }
    return diffuse + specular;
}
