#pragma once

#include <string>
#include <vector>

enum class EditorShapeType {
    Sphere = 0,
    Plane = 1,
    Cube = 2,
    Cylinder = 3,
    Mesh = 4
};

struct MeshTriangle {
    float p1[3] = { 0.0f, 0.0f, 0.0f };
    float p2[3] = { 0.0f, 0.0f, 0.0f };
    float p3[3] = { 0.0f, 0.0f, 0.0f };
};

enum class EditorPatternType {
    None = 0,
    Stripe = 1,
    Gradient = 2,
    Ring = 3,
    Checkered = 4,
    RadialGradient = 5,
    CheckeredStripes = 6,
    Test = 7
};

enum class EditorLightType {
    Point = 0,
    Spot = 1
};

struct EditorObject {
    std::string name;
    EditorShapeType type = EditorShapeType::Sphere;
    float position[3] = { 0.0f, 0.0f, 0.0f };
    float rotation_deg[3] = { 0.0f, 0.0f, 0.0f };
    float scale[3] = { 1.0f, 1.0f, 1.0f };
    float color[3] = { 1.0f, 1.0f, 1.0f };
    EditorPatternType pattern = EditorPatternType::None;
    float pattern_color[3] = { 0.0f, 0.0f, 0.0f };
    float pattern_color2[3] = { 1.0f, 1.0f, 1.0f };
    float pattern_color3[3] = { 0.0f, 0.0f, 0.0f };
    float pattern_scale[3] = { 1.0f, 1.0f, 1.0f };
    float pattern_rotation_deg[3] = { 0.0f, 0.0f, 0.0f };
    int pattern_axes = 1;
    float ambient = 0.1f;
    float diffuse = 0.9f;
    float specular = 0.9f;
    float shininess = 200.0f;
    float reflective = 0.0f;
    float transparency = 0.0f;
    float refractive_index = 1.0f;
    std::string material_preset;
    float minimum = -1.0e6f;
    float maximum = 1.0e6f;
    bool closed = false;
    std::string mesh_source;
    std::vector<MeshTriangle> triangles;
};

struct EditorLight {
    std::string name;
    EditorLightType type = EditorLightType::Point;
    float position[3] = { -10.0f, 10.0f, -10.0f };
    float direction[3] = { 0.0f, -1.0f, 0.0f };
    float intensity[3] = { 1.0f, 1.0f, 1.0f };
    float falloff = 0.0f;
    float inner_angle = 20.0f;
    float outer_angle = 35.0f;
};

struct OrbitCamera {
    float target[3] = { 0.0f, 1.0f, 0.0f };
    float yaw = 3.14159265359f;
    float pitch = 0.099668652f;
    float distance = 5.02493781f;
    float fov_degrees = 60.0f;
};

struct EditorScene {
    std::vector<EditorObject> objects;
    std::vector<EditorLight> lights;
    OrbitCamera camera;
    float ambient[3] = { 1.0f, 1.0f, 1.0f };
    float ambient_strength = 1.0f;
    float gamma = 2.2f;
    float background[3] = { 0.1f, 0.1f, 0.2f };
    int width = 512;
    int height = 512;
};

void ResetDefaultScene(EditorScene& scene);
void ResetEmptyScene(EditorScene& scene);
EditorObject MakeDefaultObject(EditorShapeType type, int index);
EditorLight MakeDefaultLight(EditorLightType type, int index);
const char* ShapeTypeName(EditorShapeType type);
const char* PatternTypeName(EditorPatternType type);
const char* LightTypeName(EditorLightType type);

void CameraEye(const OrbitCamera& camera, float out_eye[3]);
void CameraBasis(const OrbitCamera& camera, float out_right[3], float out_up[3], float out_forward[3]);

bool SaveSceneFile(const EditorScene& scene, const std::string& path, std::string& error);
bool LoadSceneFile(EditorScene& scene, const std::string& path, std::string& error);
