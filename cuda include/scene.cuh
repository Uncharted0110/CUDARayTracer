#pragma once

#include "canvas.cuh"
#include "shape.cuh"
#include "ray.cuh"
#include "color.cuh"
#include "matrices.cuh"
#include "lighting.cuh"

struct GPUCamera {
	int hsize, vsize;
	float field_of_view, half_width, half_height, pixel_size;
	Matrix4x4 transform;
	Matrix4x4 inverse;  // Add inverse for ray transformation
};

#define MAX_LIGHTS 16

struct World {
	Light* lights;
	int numLights;
	Shape* objects;
	int numObjects;
	int selectedIndex;
	Color background;
	Color ambient;
	float ambient_strength;
	float gamma;
};

__host__ __device__
inline Ray RayForPixel_device(GPUCamera cam, int x, int y) {
    float xoffset = (x + 0.5f) * cam.pixel_size;
    float yoffset = (y + 0.5f) * cam.pixel_size;

    float world_x = cam.half_width - xoffset;
    float world_y = cam.half_height - yoffset;

    Entity pixelPoint = CreatePoint(world_x, world_y, -1.0f);
    Entity origin = CreatePoint(0.0f, 0.0f, 0.0f);
    
    // Transform ray by camera's inverse transform
    Entity worldPixel = MultiplyMatrixEntity(cam.inverse, pixelPoint);
    Entity worldOrigin = MultiplyMatrixEntity(cam.inverse, origin);
    Entity direction = Normalize(Subtract(worldPixel, worldOrigin));

    return Ray(worldOrigin, direction);
}

__device__
inline bool IsShadowed(const World& world, const Entity& point, const Entity& lightPosition) {
    Entity v = Subtract(lightPosition, point);
    float distance = Magnitude(v);
    if (distance <= 1.0e-6f) {
        return false;
    }
    Entity direction = Normalize(v);
    Ray shadowRay(point, direction);

    for (int s = 0; s < world.numObjects; ++s) {
        if (world.objects[s].type == MESH) {
            if (MeshOccluded(world.objects[s], shadowRay, distance)) {
                return true;
            }
            continue;
        }
        Intersection h = IntersectShape(world.objects[s], shadowRay, s);
        if (h.t > 0.007f && h.t < distance) {
            return true;
        }
    }

    return false;
}

#define MAX_WORLD_HITS 64
#define TRACE_EPSILON 0.001f
#define MAX_TRACE_DEPTH 5

struct Computation {
    float t;
    float n1;
    float n2;
    int objectIndex;
    Entity point;
    Entity eye_v;
    Entity normal_v;
    Entity over_point;
    Entity under_point;
    Entity reflectv;
    bool inside;
};

__device__
inline void SortHits(Intersection* hits, int count) {
    for (int i = 1; i < count; ++i) {
        Intersection key = hits[i];
        int j = i - 1;
        while (j >= 0 && hits[j].t > key.t) {
            hits[j + 1] = hits[j];
            --j;
        }
        hits[j + 1] = key;
    }
}

__device__
inline int IntersectWorld(const World& world, const Ray& ray, Intersection* hits, int maxHits) {
    int count = 0;
    for (int s = 0; s < world.numObjects; ++s) {
        if (count >= maxHits) {
            break;
        }
        const int localCount = IntersectShapeAll(world.objects[s], ray, s, hits + count, maxHits - count);
        count += localCount;
    }
    SortHits(hits, count);
    return count;
}

__device__
inline int FindHit(const Intersection* hits, int count) {
    for (int i = 0; i < count; ++i) {
        if (hits[i].t > TRACE_EPSILON) {
            return i;
        }
    }
    return -1;
}

// Port of Computation from TheRayTracerChallenge/Scene.cpp, including n1/n2.
__device__
inline Computation PrepareComputations(const World& world, const Intersection& hit, const Ray& ray, const Intersection* hits, int hitCount) {
    Computation comps;
    comps.t = hit.t;
    comps.objectIndex = hit.shapeIndex;
    comps.point = ray.Position_At_t(hit.t);
    comps.eye_v = Negate(ray.direction);
    comps.normal_v = NormalAtShape(world.objects[hit.shapeIndex], comps.point, hit.triangleIndex);
    comps.inside = false;
    if (DotProduct(comps.normal_v, comps.eye_v) < 0.0f) {
        comps.inside = true;
        comps.normal_v = Negate(comps.normal_v);
    }
    comps.reflectv = Reflect(ray.direction, comps.normal_v);
    comps.over_point = Add(comps.point, Multiply(comps.normal_v, TRACE_EPSILON));
    comps.under_point = Subtract(comps.point, Multiply(comps.normal_v, TRACE_EPSILON));

    int containers[16];
    int containerCount = 0;
    comps.n1 = 1.0f;
    comps.n2 = 1.0f;

    for (int i = 0; i < hitCount; ++i) {
        const bool isHit = hits[i].t == hit.t && hits[i].shapeIndex == hit.shapeIndex;
        if (isHit) {
            comps.n1 = (containerCount == 0) ? 1.0f : world.objects[containers[containerCount - 1]].mat.refractive_index;
        }

        int found = -1;
        for (int c = 0; c < containerCount; ++c) {
            if (containers[c] == hits[i].shapeIndex) {
                found = c;
                break;
            }
        }
        if (found >= 0) {
            for (int c = found; c < containerCount - 1; ++c) {
                containers[c] = containers[c + 1];
            }
            --containerCount;
        }
        else if (containerCount < 16) {
            containers[containerCount++] = hits[i].shapeIndex;
        }

        if (isHit) {
            comps.n2 = (containerCount == 0) ? 1.0f : world.objects[containers[containerCount - 1]].mat.refractive_index;
            break;
        }
    }

    return comps;
}

__device__ Color Color_At(const World& world, const Ray& ray, int remaining);

// Port of Schlick from TheRayTracerChallenge/Scene.cpp
__device__
inline float Schlick(const Computation& comps) {
    float cosine = DotProduct(comps.eye_v, comps.normal_v);

    if (comps.n1 > comps.n2) {
        const float n_ratio = comps.n1 / comps.n2;
        const float sin2_t = n_ratio * n_ratio * (1.0f - cosine * cosine);
        if (sin2_t > 1.0f) {
            return 1.0f;
        }
        cosine = sqrtf(1.0f - sin2_t);
    }

    const float r0 = powf((comps.n1 - comps.n2) / (comps.n1 + comps.n2), 2.0f);
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// Port of ReflectedColor from TheRayTracerChallenge/Scene.cpp
__device__
inline Color ReflectedColor(const World& world, const Computation& comps, int remaining) {
    if (remaining <= 0 || world.objects[comps.objectIndex].mat.reflective == 0.0f) {
        return Color(0.0f, 0.0f, 0.0f);
    }
    Ray reflected_ray(comps.over_point, Normalize(comps.reflectv));
    return Color_At(world, reflected_ray, remaining - 1) * world.objects[comps.objectIndex].mat.reflective;
}

// Port of RefractedColor from TheRayTracerChallenge/Scene.cpp
__device__
inline Color RefractedColor(const World& world, const Computation& comps, int remaining) {
    const Material& material = world.objects[comps.objectIndex].mat;
    if (remaining <= 0 || material.transparency == 0.0f) {
        return Color(0.0f, 0.0f, 0.0f);
    }

    const float n_ratio = comps.n1 / comps.n2;
    const float cos_i = DotProduct(comps.eye_v, comps.normal_v);
    const float sin2_t = (n_ratio * n_ratio) * (1.0f - cos_i * cos_i);
    if (sin2_t > 1.0f) {
        return Color(0.0f, 0.0f, 0.0f);
    }

    const float cos_t = sqrtf(1.0f - sin2_t);
    Entity direction = Subtract(Multiply(comps.normal_v, n_ratio * cos_i - cos_t), Multiply(comps.eye_v, n_ratio));
    Ray refracted_ray(comps.under_point, Normalize(direction));
    return Color_At(world, refracted_ray, remaining - 1) * material.transparency;
}

// Port of ShadeHit from TheRayTracerChallenge/Scene.cpp
__device__
inline Color ShadeHit(const World& world, const Computation& comps, int remaining) {
    const Shape& object = world.objects[comps.objectIndex];
    const Color surfaceColor = PatternAtShape(object, comps.point);
    Color surface = surfaceColor * world.ambient * (world.ambient_strength * object.mat.ambient);

    const int lightCount = world.lights ? world.numLights : 0;
    for (int lightIndex = 0; lightIndex < lightCount; ++lightIndex) {
        Light light = world.lights[lightIndex];
        float atten = DistanceFalloff(light.falloff, Magnitude(Subtract(light.position, comps.over_point)));
        if (light.type == LIGHT_SPOT) {
            atten *= SpotConeFactor(light, comps.over_point);
        }
        if (atten <= 0.0f || IsShadowed(world, comps.over_point, light.position)) {
            continue;
        }
        surface = surface + ShadeLightSample(
            object.mat, surfaceColor, comps.over_point, comps.eye_v, comps.normal_v,
            light.position, light.intensity, atten);
    }

    Color reflected = ReflectedColor(world, comps, remaining);
    Color refracted = RefractedColor(world, comps, remaining);

    if (object.mat.reflective > 0.0f && object.mat.transparency > 0.0f) {
        const float reflectance = Schlick(comps);
        return surface + reflected * reflectance + refracted * (1.0f - reflectance);
    }
    return surface + reflected + refracted;
}

// Port of Color_At from TheRayTracerChallenge/Scene.cpp
__device__
Color Color_At(const World& world, const Ray& ray, int remaining) {
    Intersection hits[MAX_WORLD_HITS];
    const int hitCount = IntersectWorld(world, ray, hits, MAX_WORLD_HITS);
    const int hitIndex = FindHit(hits, hitCount);
    if (hitIndex < 0) {
        return world.background;
    }
    Computation comps = PrepareComputations(world, hits[hitIndex], ray, hits, hitCount);
    return ShadeHit(world, comps, remaining);
}

__device__
inline Color EncodeGamma(Color color, float gamma) {
    color.clamp();
    if (gamma > 0.01f && fabsf(gamma - 1.0f) > 0.001f) {
        const float inv = 1.0f / gamma;
        color.red = powf(color.red, inv);
        color.green = powf(color.green, inv);
        color.blue = powf(color.blue, inv);
    }
    return color;
}

__global__ 
inline void RenderKernel(World world, GPUCamera cam, Color* pixels, int* objectIds, float* depths) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= cam.hsize || py >= cam.vsize) return;
    int idx = py * cam.hsize + px;

    Ray ray = RayForPixel_device(cam, px, py);
    Intersection hits[MAX_WORLD_HITS];
    const int hitCount = IntersectWorld(world, ray, hits, MAX_WORLD_HITS);
    const int hitIndex = FindHit(hits, hitCount);
    Color pixelColor = world.background;
    int objectId = -1;
    float depth = 0.0f;
    if (hitIndex >= 0) {
        Computation comps = PrepareComputations(world, hits[hitIndex], ray, hits, hitCount);
        pixelColor = ShadeHit(world, comps, MAX_TRACE_DEPTH);
        objectId = hits[hitIndex].shapeIndex;
        depth = hits[hitIndex].t;
    }

    pixels[idx] = EncodeGamma(pixelColor, world.gamma);
    if (objectIds) {
        objectIds[idx] = objectId;
    }
    if (depths) {
        depths[idx] = depth;
    }
}

__global__
inline void OutlineKernel(Color* pixels, const int* objectIds, const float* depths, int width, int height, int selectedIndex, int thickness) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height || selectedIndex < 0 || objectIds == nullptr || depths == nullptr) {
        return;
    }

    const int idx = py * width + px;
    if (objectIds[idx] != selectedIndex) {
        return;
    }

    const float depth = depths[idx];
    const float depthJump = fmaxf(0.12f, 0.08f * depth);
    bool edge = false;
    for (int dy = -thickness; dy <= thickness && !edge; ++dy) {
        for (int dx = -thickness; dx <= thickness; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const int nx = px + dx;
            const int ny = py + dy;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
                edge = true;
                break;
            }
            const int neighbor = ny * width + nx;
            if (objectIds[neighbor] != selectedIndex) {
                edge = true;
                break;
            }
            if (fabsf(depths[neighbor] - depth) > depthJump) {
                edge = true;
                break;
            }
        }
    }

    if (edge) {
        pixels[idx] = Color(0.15f, 0.55f, 1.0f);
    }
}
