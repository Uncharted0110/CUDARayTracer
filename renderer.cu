#include "renderer.cuh"

#include "cuda include/canvas.cuh"
#include "cuda include/scene.cuh"
#include "cuda include/shape.cuh"
#include "cuda include/matrices.cuh"
#include "cuda include/lighting.cuh"
#include "cuda include/material.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
Canvas* g_canvas = nullptr;
Shape* g_objects = nullptr;
Light* g_lights = nullptr;
int g_lightCapacity = 0;
GpuTriangle* g_triangles = nullptr;
BvhNode* g_bvhNodes = nullptr;
int* g_triangleIndices = nullptr;
int* g_objectIds = nullptr;
float* g_depths = nullptr;
int g_idWidth = 0;
int g_idHeight = 0;
int g_objectCapacity = 0;
int g_triangleCapacity = 0;
int g_bvhCapacity = 0;
int g_indexCapacity = 0;
int g_width = 0;
int g_height = 0;
std::string g_error;
std::vector<GpuTriangle> g_hostTriangles;
std::vector<BvhNode> g_hostBvh;
std::vector<int> g_hostIndices;
std::uint64_t g_meshFingerprint = 0;
bool g_meshCacheValid = false;

struct MeshBindCache {
    int triangleOffset = 0;
    int triangleCount = 0;
    int bvhOffset = 0;
    int bvhCount = 0;
    int indexOffset = 0;
    float boundsMin[3] = { 0.0f, 0.0f, 0.0f };
    float boundsMax[3] = { 0.0f, 0.0f, 0.0f };
};
std::vector<MeshBindCache> g_meshBindCache;

void SetError(const char* message) {
    g_error = message ? message : "";
}

void SetCudaError(const char* prefix, cudaError_t err) {
    g_error = std::string(prefix) + ": " + cudaGetErrorString(err);
}

ShapeType ToGpuType(EditorShapeType type) {
    switch (type) {
    case EditorShapeType::Plane: return PLANE;
    case EditorShapeType::Cube: return CUBE;
    case EditorShapeType::Cylinder: return CYLINDER;
    case EditorShapeType::Mesh: return MESH;
    case EditorShapeType::Sphere:
    default: return SPHERE;
    }
}

GpuTriangle ToGpuTriangle(const MeshTriangle& source) {
    GpuTriangle triangle;
    triangle.p1[0] = source.p1[0]; triangle.p1[1] = source.p1[1]; triangle.p1[2] = source.p1[2];
    triangle.p2[0] = source.p2[0]; triangle.p2[1] = source.p2[1]; triangle.p2[2] = source.p2[2];
    triangle.p3[0] = source.p3[0]; triangle.p3[1] = source.p3[1]; triangle.p3[2] = source.p3[2];
    triangle.e1[0] = source.p2[0] - source.p1[0];
    triangle.e1[1] = source.p2[1] - source.p1[1];
    triangle.e1[2] = source.p2[2] - source.p1[2];
    triangle.e2[0] = source.p3[0] - source.p1[0];
    triangle.e2[1] = source.p3[1] - source.p1[1];
    triangle.e2[2] = source.p3[2] - source.p1[2];
    const float nx = triangle.e2[1] * triangle.e1[2] - triangle.e2[2] * triangle.e1[1];
    const float ny = triangle.e2[2] * triangle.e1[0] - triangle.e2[0] * triangle.e1[2];
    const float nz = triangle.e2[0] * triangle.e1[1] - triangle.e2[1] * triangle.e1[0];
    const float mag = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (mag > 1e-8f) {
        triangle.normal[0] = nx / mag;
        triangle.normal[1] = ny / mag;
        triangle.normal[2] = nz / mag;
    }
    else {
        triangle.normal[0] = 0.0f;
        triangle.normal[1] = 1.0f;
        triangle.normal[2] = 0.0f;
    }
    return triangle;
}

void ExpandBounds(Shape& shape, const float point[3], bool& initialized) {
    if (!initialized) {
        shape.boundsMin[0] = shape.boundsMax[0] = point[0];
        shape.boundsMin[1] = shape.boundsMax[1] = point[1];
        shape.boundsMin[2] = shape.boundsMax[2] = point[2];
        initialized = true;
        return;
    }
    for (int i = 0; i < 3; ++i) {
        shape.boundsMin[i] = std::min(shape.boundsMin[i], point[i]);
        shape.boundsMax[i] = std::max(shape.boundsMax[i], point[i]);
    }
}

Shape ToGpuShape(const EditorObject& object) {
    Shape shape;
    shape.type = ToGpuType(object.type);
    shape.transform = Translation(object.position[0], object.position[1], object.position[2])
        * Rotation_Z(DegToRad(object.rotation_deg[2]))
        * Rotation_Y(DegToRad(object.rotation_deg[1]))
        * Rotation_X(DegToRad(object.rotation_deg[0]))
        * Scaling(object.scale[0], object.scale[1], object.scale[2]);
    shape.inverse = InvertMatrix(shape.transform);
    shape.inv_transpose = Transpose(shape.inverse);
    shape.mat.color = Color(object.color[0], object.color[1], object.color[2]);
    shape.mat.pattern.type = static_cast<PatternType>(object.pattern);
    shape.mat.pattern.a = shape.mat.color;
    shape.mat.pattern.b = Color(object.pattern_color[0], object.pattern_color[1], object.pattern_color[2]);
    shape.mat.pattern.stripe2_a = Color(object.pattern_color2[0], object.pattern_color2[1], object.pattern_color2[2]);
    shape.mat.pattern.stripe2_b = Color(object.pattern_color3[0], object.pattern_color3[1], object.pattern_color3[2]);
    shape.mat.pattern.axes = object.pattern_axes;
    shape.mat.pattern.transform = Rotation_Z(DegToRad(object.pattern_rotation_deg[2]))
        * Rotation_Y(DegToRad(object.pattern_rotation_deg[1]))
        * Rotation_X(DegToRad(object.pattern_rotation_deg[0]))
        * Scaling(
            object.pattern_scale[0] == 0.0f ? 1.0e-4f : object.pattern_scale[0],
            object.pattern_scale[1] == 0.0f ? 1.0e-4f : object.pattern_scale[1],
            object.pattern_scale[2] == 0.0f ? 1.0e-4f : object.pattern_scale[2]);
    shape.mat.pattern.inverse = InvertMatrix(shape.mat.pattern.transform);
    shape.mat.pattern.stripe1_inverse = IdentityMatrix();
    shape.mat.pattern.stripe2_inverse = InvertMatrix(Rotation_Y(DegToRad(90.0f)));
    shape.mat.ambient = object.ambient;
    shape.mat.diffuse = object.diffuse;
    shape.mat.specular = object.specular;
    shape.mat.shininess = object.shininess;
    shape.mat.reflective = object.reflective;
    shape.mat.transparency = object.transparency;
    shape.mat.refractive_index = object.refractive_index;
    shape.minimum = object.minimum;
    shape.maximum = object.maximum;
    shape.closed = object.closed;
    shape.triangleOffset = 0;
    shape.triangleCount = 0;
    shape.triangles = nullptr;
    shape.bvh = nullptr;
    shape.triangleIndices = nullptr;
    shape.bvhOffset = 0;
    shape.bvhCount = 0;
    shape.indexOffset = 0;
    shape.hasWorldBounds = false;
    return shape;
}

Light ToGpuLight(const EditorLight& source) {
    Light light = {};
    light.type = static_cast<int>(source.type);
    light.position = CreatePoint(source.position[0], source.position[1], source.position[2]);
    float direction[3] = { source.direction[0], source.direction[1], source.direction[2] };
    const float dirMag = std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    if (dirMag > 1.0e-6f) {
        direction[0] /= dirMag;
        direction[1] /= dirMag;
        direction[2] /= dirMag;
    }
    else {
        direction[0] = 0.0f;
        direction[1] = -1.0f;
        direction[2] = 0.0f;
    }
    light.direction = CreateVector(direction[0], direction[1], direction[2]);
    light.intensity = Color(source.intensity[0], source.intensity[1], source.intensity[2]);
    light.falloff = source.falloff;
    const float inner = DegToRad(std::max(0.0f, std::min(source.inner_angle, 89.0f)));
    const float outer = DegToRad(std::max(source.inner_angle, std::min(source.outer_angle, 89.5f)));
    light.inner_cos = std::cos(inner);
    light.outer_cos = std::cos(outer);
    return light;
}

bool EnsureLightCapacity(int count) {
    if (count <= g_lightCapacity && g_lights != nullptr) {
        return true;
    }
    if (g_lights) {
        cudaFree(g_lights);
        g_lights = nullptr;
    }
    g_lightCapacity = count > 0 ? count : 1;
    const cudaError_t err = cudaMallocManaged(&g_lights, g_lightCapacity * sizeof(Light));
    if (err != cudaSuccess) {
        SetCudaError("cudaMallocManaged lights", err);
        g_lightCapacity = 0;
        return false;
    }
    return true;
}

void ExpandWorldPoint(Shape& shape, const Entity& point, bool& initialized) {
    const float coords[3] = { point.x, point.y, point.z };
    if (!initialized) {
        shape.worldMin[0] = shape.worldMax[0] = coords[0];
        shape.worldMin[1] = shape.worldMax[1] = coords[1];
        shape.worldMin[2] = shape.worldMax[2] = coords[2];
        initialized = true;
        return;
    }
    for (int i = 0; i < 3; ++i) {
        shape.worldMin[i] = std::min(shape.worldMin[i], coords[i]);
        shape.worldMax[i] = std::max(shape.worldMax[i], coords[i]);
    }
}

void ComputeWorldBounds(Shape& shape) {
    if (shape.type == PLANE) {
        shape.hasWorldBounds = false;
        return;
    }

    float localMin[3] = { -1.0f, -1.0f, -1.0f };
    float localMax[3] = { 1.0f, 1.0f, 1.0f };
    if (shape.type == CYLINDER) {
        localMin[1] = shape.minimum;
        localMax[1] = shape.maximum;
    }
    else if (shape.type == MESH) {
        for (int i = 0; i < 3; ++i) {
            localMin[i] = shape.boundsMin[i];
            localMax[i] = shape.boundsMax[i];
        }
    }

    bool initialized = false;
    for (int x = 0; x < 2; ++x) {
        for (int y = 0; y < 2; ++y) {
            for (int z = 0; z < 2; ++z) {
                const Entity corner = CreatePoint(
                    x ? localMax[0] : localMin[0],
                    y ? localMax[1] : localMin[1],
                    z ? localMax[2] : localMin[2]);
                ExpandWorldPoint(shape, MultiplyMatrixEntity(shape.transform, corner), initialized);
            }
        }
    }
    const float pad = 1e-3f;
    for (int i = 0; i < 3; ++i) {
        shape.worldMin[i] -= pad;
        shape.worldMax[i] += pad;
    }
    shape.hasWorldBounds = initialized;
}

std::uint64_t HashMix(std::uint64_t hash, std::uint64_t value) {
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    return hash;
}

std::uint64_t MeshFingerprint(const EditorScene& scene) {
    std::uint64_t hash = 1469598103934665603ULL;
    hash = HashMix(hash, scene.objects.size());
    for (const EditorObject& object : scene.objects) {
        hash = HashMix(hash, static_cast<std::uint64_t>(object.type));
        if (object.type != EditorShapeType::Mesh) {
            continue;
        }
        hash = HashMix(hash, object.triangles.size());
        for (const MeshTriangle& triangle : object.triangles) {
            const float* values[3] = { triangle.p1, triangle.p2, triangle.p3 };
            for (const float* point : values) {
                for (int i = 0; i < 3; ++i) {
                    std::uint32_t bits = 0;
                    std::memcpy(&bits, &point[i], sizeof(bits));
                    hash = HashMix(hash, bits);
                }
            }
        }
    }
    return hash;
}

void ExpandNodeBounds(BvhNode& node, const GpuTriangle& triangle, bool& initialized) {
    const float* points[3] = { triangle.p1, triangle.p2, triangle.p3 };
    for (const float* point : points) {
        if (!initialized) {
            node.boundsMin[0] = node.boundsMax[0] = point[0];
            node.boundsMin[1] = node.boundsMax[1] = point[1];
            node.boundsMin[2] = node.boundsMax[2] = point[2];
            initialized = true;
        }
        else {
            for (int axis = 0; axis < 3; ++axis) {
                node.boundsMin[axis] = std::min(node.boundsMin[axis], point[axis]);
                node.boundsMax[axis] = std::max(node.boundsMax[axis], point[axis]);
            }
        }
    }
}

int BuildBvhRecursive(std::vector<BvhNode>& nodes, std::vector<int>& indices, const GpuTriangle* triangles, int triangleOffset, int start, int count) {
    const int nodeIndex = static_cast<int>(nodes.size());
    nodes.push_back(BvhNode{});
    BvhNode& node = nodes[nodeIndex];
    node.left = -1;
    node.right = -1;
    node.start = start;
    node.count = 0;

    bool initialized = false;
    float centroidMin[3] = { 0.0f, 0.0f, 0.0f };
    float centroidMax[3] = { 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < count; ++i) {
        const GpuTriangle& triangle = triangles[triangleOffset + indices[start + i]];
        ExpandNodeBounds(node, triangle, initialized);
        const float centroid[3] = {
            (triangle.p1[0] + triangle.p2[0] + triangle.p3[0]) / 3.0f,
            (triangle.p1[1] + triangle.p2[1] + triangle.p3[1]) / 3.0f,
            (triangle.p1[2] + triangle.p2[2] + triangle.p3[2]) / 3.0f
        };
        for (int axis = 0; axis < 3; ++axis) {
            if (i == 0) {
                centroidMin[axis] = centroidMax[axis] = centroid[axis];
            }
            else {
                centroidMin[axis] = std::min(centroidMin[axis], centroid[axis]);
                centroidMax[axis] = std::max(centroidMax[axis], centroid[axis]);
            }
        }
    }
    const float pad = 1e-4f;
    for (int axis = 0; axis < 3; ++axis) {
        node.boundsMin[axis] -= pad;
        node.boundsMax[axis] += pad;
    }

    if (count <= BVH_LEAF_SIZE) {
        node.count = count;
        return nodeIndex;
    }

    int axis = 0;
    float extent = centroidMax[0] - centroidMin[0];
    if (centroidMax[1] - centroidMin[1] > extent) {
        axis = 1;
        extent = centroidMax[1] - centroidMin[1];
    }
    if (centroidMax[2] - centroidMin[2] > extent) {
        axis = 2;
    }

    const int mid = start + count / 2;
    std::nth_element(indices.begin() + start, indices.begin() + mid, indices.begin() + start + count,
        [&](int a, int b) {
            const GpuTriangle& ta = triangles[triangleOffset + a];
            const GpuTriangle& tb = triangles[triangleOffset + b];
            const float ca = (ta.p1[axis] + ta.p2[axis] + ta.p3[axis]) / 3.0f;
            const float cb = (tb.p1[axis] + tb.p2[axis] + tb.p3[axis]) / 3.0f;
            return ca < cb;
        });

    const int left = BuildBvhRecursive(nodes, indices, triangles, triangleOffset, start, mid - start);
    const int right = BuildBvhRecursive(nodes, indices, triangles, triangleOffset, mid, start + count - mid);
    nodes[nodeIndex].left = left;
    nodes[nodeIndex].right = right;
    nodes[nodeIndex].count = 0;
    return nodeIndex;
}

void BindMeshBvh(Shape& shape, GpuTriangle* triangles, BvhNode* nodes, int* indices, int& nodeOffset, int& indexOffset, std::vector<BvhNode>& nodeScratch, std::vector<int>& indexScratch) {
    if (shape.type != MESH || shape.triangleCount <= 0 || triangles == nullptr || nodes == nullptr || indices == nullptr) {
        return;
    }
    indexScratch.resize(static_cast<size_t>(shape.triangleCount));
    for (int i = 0; i < shape.triangleCount; ++i) {
        indexScratch[i] = i;
    }
    nodeScratch.clear();
    BuildBvhRecursive(nodeScratch, indexScratch, triangles, shape.triangleOffset, 0, shape.triangleCount);
    shape.bvh = nodes;
    shape.triangleIndices = indices;
    shape.bvhOffset = nodeOffset;
    shape.bvhCount = static_cast<int>(nodeScratch.size());
    shape.indexOffset = indexOffset;
    for (const BvhNode& node : nodeScratch) {
        nodes[nodeOffset++] = node;
    }
    for (int index : indexScratch) {
        indices[indexOffset++] = index;
    }
}

void BindMeshTriangles(Shape& shape, const EditorObject& object, GpuTriangle* triangles, int& offset) {
    if (object.type != EditorShapeType::Mesh || object.triangles.empty() || triangles == nullptr) {
        return;
    }
    shape.triangleOffset = offset;
    shape.triangleCount = static_cast<int>(object.triangles.size());
    shape.triangles = triangles;
    bool initialized = false;
    for (const MeshTriangle& source : object.triangles) {
        triangles[offset] = ToGpuTriangle(source);
        ExpandBounds(shape, source.p1, initialized);
        ExpandBounds(shape, source.p2, initialized);
        ExpandBounds(shape, source.p3, initialized);
        ++offset;
    }
    const float pad = 1e-4f;
    for (int i = 0; i < 3; ++i) {
        shape.boundsMin[i] -= pad;
        shape.boundsMax[i] += pad;
    }
}

int CountSceneTriangles(const EditorScene& scene) {
    int count = 0;
    for (const EditorObject& object : scene.objects) {
        if (object.type == EditorShapeType::Mesh) {
            count += static_cast<int>(object.triangles.size());
        }
    }
    return count;
}

GPUCamera BuildCamera(const EditorScene& scene, int width, int height) {
    GPUCamera camera;
    camera.hsize = width;
    camera.vsize = height;
    camera.field_of_view = DegToRad(scene.camera.fov_degrees);

    const float half_view = tanf(camera.field_of_view / 2.0f);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    if (aspect >= 1.0f) {
        camera.half_width = half_view;
        camera.half_height = half_view / aspect;
    }
    else {
        camera.half_width = half_view * aspect;
        camera.half_height = half_view;
    }
    camera.pixel_size = (camera.half_width * 2.0f) / static_cast<float>(width);

    float eye[3];
    CameraEye(scene.camera, eye);
    camera.transform = View_Transform(
        CreatePoint(eye[0], eye[1], eye[2]),
        CreatePoint(scene.camera.target[0], scene.camera.target[1], scene.camera.target[2]),
        CreateVector(0.0f, 1.0f, 0.0f));
    camera.inverse = InvertMatrix(camera.transform);
    return camera;
}

bool EnsureCapacity(int count) {
    if (count <= g_objectCapacity && g_objects != nullptr) {
        return true;
    }
    if (g_objects) {
        cudaFree(g_objects);
        g_objects = nullptr;
    }
    g_objectCapacity = count > 0 ? count : 1;
    const cudaError_t err = cudaMallocManaged(&g_objects, g_objectCapacity * sizeof(Shape));
    if (err != cudaSuccess) {
        SetCudaError("cudaMallocManaged objects", err);
        g_objectCapacity = 0;
        return false;
    }
    return true;
}

bool EnsureTriangleCapacity(int count) {
    if (count <= 0) {
        return true;
    }
    if (count <= g_triangleCapacity && g_triangles != nullptr) {
        return true;
    }
    if (g_triangles) {
        cudaFree(g_triangles);
        g_triangles = nullptr;
    }
    g_triangleCapacity = count;
    const cudaError_t err = cudaMallocManaged(&g_triangles, g_triangleCapacity * sizeof(GpuTriangle));
    if (err != cudaSuccess) {
        SetCudaError("cudaMallocManaged triangles", err);
        g_triangleCapacity = 0;
        return false;
    }
    return true;
}

bool EnsureBvhCapacity(int nodeCount, int indexCount) {
    if (nodeCount > 0 && (nodeCount > g_bvhCapacity || g_bvhNodes == nullptr)) {
        if (g_bvhNodes) {
            cudaFree(g_bvhNodes);
            g_bvhNodes = nullptr;
        }
        g_bvhCapacity = nodeCount;
        const cudaError_t err = cudaMallocManaged(&g_bvhNodes, g_bvhCapacity * sizeof(BvhNode));
        if (err != cudaSuccess) {
            SetCudaError("cudaMallocManaged bvh", err);
            g_bvhCapacity = 0;
            return false;
        }
    }
    if (indexCount > 0 && (indexCount > g_indexCapacity || g_triangleIndices == nullptr)) {
        if (g_triangleIndices) {
            cudaFree(g_triangleIndices);
            g_triangleIndices = nullptr;
        }
        g_indexCapacity = indexCount;
        const cudaError_t err = cudaMallocManaged(&g_triangleIndices, g_indexCapacity * sizeof(int));
        if (err != cudaSuccess) {
            SetCudaError("cudaMallocManaged triangle indices", err);
            g_indexCapacity = 0;
            return false;
        }
    }
    return true;
}

bool EnsureSelectionBuffers(int width, int height) {
    if (width == g_idWidth && height == g_idHeight && g_objectIds != nullptr && g_depths != nullptr) {
        return true;
    }
    cudaDeviceSynchronize();
    if (g_objectIds) {
        cudaFree(g_objectIds);
        g_objectIds = nullptr;
    }
    if (g_depths) {
        cudaFree(g_depths);
        g_depths = nullptr;
    }
    g_idWidth = 0;
    g_idHeight = 0;
    const size_t count = static_cast<size_t>(width) * static_cast<size_t>(height);
    cudaError_t err = cudaMallocManaged(&g_objectIds, count * sizeof(int));
    if (err != cudaSuccess) {
        SetCudaError("cudaMallocManaged object ids", err);
        return false;
    }
    err = cudaMallocManaged(&g_depths, count * sizeof(float));
    if (err != cudaSuccess) {
        SetCudaError("cudaMallocManaged depths", err);
        cudaFree(g_objectIds);
        g_objectIds = nullptr;
        return false;
    }
    g_idWidth = width;
    g_idHeight = height;
    return true;
}

bool UploadScene(const EditorScene& scene) {
    const int count = static_cast<int>(scene.objects.size());
    const int triangleCount = CountSceneTriangles(scene);
    const std::uint64_t fingerprint = MeshFingerprint(scene);
    const bool reuseMeshes = g_meshCacheValid && fingerprint == g_meshFingerprint &&
        static_cast<int>(g_meshBindCache.size()) == count;
    if (!EnsureCapacity(count)) {
        return false;
    }
    if (!reuseMeshes && (!EnsureTriangleCapacity(triangleCount) || !EnsureBvhCapacity(triangleCount * 2, triangleCount))) {
        g_meshCacheValid = false;
        return false;
    }

    int offset = 0;
    int nodeOffset = 0;
    int indexOffset = 0;
    std::vector<BvhNode> nodeScratch;
    std::vector<int> indexScratch;
    if (!reuseMeshes) {
        g_meshBindCache.assign(static_cast<size_t>(count), MeshBindCache{});
    }
    for (int i = 0; i < count; ++i) {
        g_objects[i] = ToGpuShape(scene.objects[i]);
        if (reuseMeshes) {
            const MeshBindCache& cache = g_meshBindCache[i];
            if (scene.objects[i].type == EditorShapeType::Mesh && cache.triangleCount > 0) {
                g_objects[i].triangles = g_triangles;
                g_objects[i].triangleOffset = cache.triangleOffset;
                g_objects[i].triangleCount = cache.triangleCount;
                g_objects[i].bvh = g_bvhNodes;
                g_objects[i].triangleIndices = g_triangleIndices;
                g_objects[i].bvhOffset = cache.bvhOffset;
                g_objects[i].bvhCount = cache.bvhCount;
                g_objects[i].indexOffset = cache.indexOffset;
                for (int axis = 0; axis < 3; ++axis) {
                    g_objects[i].boundsMin[axis] = cache.boundsMin[axis];
                    g_objects[i].boundsMax[axis] = cache.boundsMax[axis];
                }
            }
        }
        else {
            BindMeshTriangles(g_objects[i], scene.objects[i], g_triangles, offset);
            BindMeshBvh(g_objects[i], g_triangles, g_bvhNodes, g_triangleIndices, nodeOffset, indexOffset, nodeScratch, indexScratch);
            MeshBindCache& cache = g_meshBindCache[i];
            cache.triangleOffset = g_objects[i].triangleOffset;
            cache.triangleCount = g_objects[i].triangleCount;
            cache.bvhOffset = g_objects[i].bvhOffset;
            cache.bvhCount = g_objects[i].bvhCount;
            cache.indexOffset = g_objects[i].indexOffset;
            for (int axis = 0; axis < 3; ++axis) {
                cache.boundsMin[axis] = g_objects[i].boundsMin[axis];
                cache.boundsMax[axis] = g_objects[i].boundsMax[axis];
            }
        }
        ComputeWorldBounds(g_objects[i]);
    }
    g_meshFingerprint = fingerprint;
    g_meshCacheValid = true;
    return true;
}
}

bool RendererInit() {
    g_error.clear();
    if (!g_canvas) {
        g_canvas = new Canvas(64, 64);
        g_width = 64;
        g_height = 64;
    }
    cudaDeviceSetLimit(cudaLimitStackSize, 32 * 1024);
    return EnsureCapacity(8);
}

void RendererShutdown() {
    if (g_objects) {
        cudaFree(g_objects);
        g_objects = nullptr;
    }
    if (g_lights) {
        cudaFree(g_lights);
        g_lights = nullptr;
    }
    g_lightCapacity = 0;
    if (g_triangles) {
        cudaFree(g_triangles);
        g_triangles = nullptr;
    }
    if (g_bvhNodes) {
        cudaFree(g_bvhNodes);
        g_bvhNodes = nullptr;
    }
    if (g_triangleIndices) {
        cudaFree(g_triangleIndices);
        g_triangleIndices = nullptr;
    }
    if (g_objectIds) {
        cudaFree(g_objectIds);
        g_objectIds = nullptr;
    }
    if (g_depths) {
        cudaFree(g_depths);
        g_depths = nullptr;
    }
    g_idWidth = 0;
    g_idHeight = 0;
    g_objectCapacity = 0;
    g_triangleCapacity = 0;
    g_bvhCapacity = 0;
    g_indexCapacity = 0;
    g_hostTriangles.clear();
    g_hostBvh.clear();
    g_hostIndices.clear();
    g_meshBindCache.clear();
    g_meshCacheValid = false;
    g_meshFingerprint = 0;
    delete g_canvas;
    g_canvas = nullptr;
    g_width = 0;
    g_height = 0;
}

bool RendererRender(const EditorScene& scene, int width, int height, int selectedIndex) {
    g_error.clear();
    if (width < 1 || height < 1) {
        SetError("Invalid render resolution.");
        return false;
    }
    if (!g_canvas && !RendererInit()) {
        return false;
    }

    g_canvas->Resize(width, height);
    g_width = width;
    g_height = height;
    if (!EnsureSelectionBuffers(width, height)) {
        return false;
    }

    const int count = static_cast<int>(scene.objects.size());
    if (!UploadScene(scene)) {
        return false;
    }

    const GPUCamera camera = BuildCamera(scene, width, height);

    const int lightCount = std::min(static_cast<int>(scene.lights.size()), MAX_LIGHTS);
    if (!EnsureLightCapacity(lightCount)) {
        return false;
    }
    for (int i = 0; i < lightCount; ++i) {
        g_lights[i] = ToGpuLight(scene.lights[i]);
    }

    World world;
    world.lights = g_lights;
    world.numLights = lightCount;
    world.objects = g_objects;
    world.numObjects = count;
    world.selectedIndex = selectedIndex;
    world.background = Color(scene.background[0], scene.background[1], scene.background[2]);
    world.ambient = Color(scene.ambient[0], scene.ambient[1], scene.ambient[2]);
    world.ambient_strength = scene.ambient_strength;
    world.gamma = scene.gamma;

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);
    RenderKernel<<<blocks, threads>>>(world, camera, g_canvas->pixels, g_objectIds, g_depths);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        SetCudaError("RenderKernel launch", err);
        return false;
    }
    if (selectedIndex >= 0) {
        const int thickness = (width >= 256 && height >= 256) ? 2 : 1;
        OutlineKernel<<<blocks, threads>>>(g_canvas->pixels, g_objectIds, g_depths, width, height, selectedIndex, thickness);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            SetCudaError("OutlineKernel launch", err);
            return false;
        }
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        SetCudaError("cudaDeviceSynchronize", err);
        return false;
    }
    return true;
}

int RendererPick(const EditorScene& scene, int width, int height, int pixelX, int pixelY) {
    if (width < 1 || height < 1 || scene.objects.empty()) {
        return -1;
    }
    if (pixelX < 0 || pixelY < 0 || pixelX >= width || pixelY >= height) {
        return -1;
    }

    const GPUCamera camera = BuildCamera(scene, width, height);
    const Ray ray = RayForPixel_device(camera, pixelX, pixelY);

    const int triangleCount = CountSceneTriangles(scene);
    g_hostTriangles.clear();
    g_hostTriangles.resize(static_cast<size_t>(triangleCount));
    g_hostBvh.clear();
    g_hostBvh.resize(static_cast<size_t>(triangleCount * 2));
    g_hostIndices.clear();
    g_hostIndices.resize(static_cast<size_t>(triangleCount));
    int offset = 0;
    int nodeOffset = 0;
    int indexOffset = 0;
    std::vector<BvhNode> nodeScratch;
    std::vector<int> indexScratch;
    float closestT = 1e30f;
    int hitIdx = -1;
    for (int i = 0; i < static_cast<int>(scene.objects.size()); ++i) {
        Shape shape = ToGpuShape(scene.objects[i]);
        if (!g_hostTriangles.empty()) {
            BindMeshTriangles(shape, scene.objects[i], g_hostTriangles.data(), offset);
            BindMeshBvh(shape, g_hostTriangles.data(), g_hostBvh.data(), g_hostIndices.data(), nodeOffset, indexOffset, nodeScratch, indexScratch);
        }
        ComputeWorldBounds(shape);
        const Intersection hit = IntersectShape(shape, ray, i);
        if (hit.t > 0.0f && hit.t < closestT) {
            closestT = hit.t;
            hitIdx = i;
        }
    }
    return hitIdx;
}

int RendererWidth() {
    return g_width;
}

int RendererHeight() {
    return g_height;
}

bool RendererCopyRGBA(unsigned char* dst, int dst_stride_bytes) {
    if (!g_canvas || !g_canvas->pixels || !dst) {
        SetError("No render target to copy.");
        return false;
    }
    for (int y = 0; y < g_height; ++y) {
        unsigned char* row = dst + y * dst_stride_bytes;
        for (int x = 0; x < g_width; ++x) {
            Color col = g_canvas->pixels[y * g_width + x];
            col.clamp();
            row[x * 4 + 0] = static_cast<unsigned char>(col.red * 255.0f + 0.5f);
            row[x * 4 + 1] = static_cast<unsigned char>(col.green * 255.0f + 0.5f);
            row[x * 4 + 2] = static_cast<unsigned char>(col.blue * 255.0f + 0.5f);
            row[x * 4 + 3] = 255;
        }
    }
    return true;
}

const char* RendererLastError() {
    return g_error.c_str();
}

bool RendererSavePPM(const std::string& path) {
    if (!g_canvas || !g_canvas->pixels) {
        SetError("Nothing to export.");
        return false;
    }
    SaveCanvasToPPM(*g_canvas, path);
    return true;
}
