#include "scene.h"

#include "materials.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace {
void Normalize3(float v[3]) {
    const float mag = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (mag <= 1e-8f) {
        return;
    }
    v[0] /= mag;
    v[1] /= mag;
    v[2] /= mag;
}

void Cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

const char* TypeToken(EditorShapeType type) {
    switch (type) {
    case EditorShapeType::Sphere: return "SPHERE";
    case EditorShapeType::Plane: return "PLANE";
    case EditorShapeType::Cube: return "CUBE";
    case EditorShapeType::Cylinder: return "CYLINDER";
    case EditorShapeType::Mesh: return "MESH";
    }
    return "SPHERE";
}

EditorShapeType ParseType(const std::string& token) {
    if (token == "PLANE") return EditorShapeType::Plane;
    if (token == "CUBE") return EditorShapeType::Cube;
    if (token == "CYLINDER") return EditorShapeType::Cylinder;
    if (token == "MESH") return EditorShapeType::Mesh;
    return EditorShapeType::Sphere;
}

const char* PatternToken(EditorPatternType type) {
    switch (type) {
    case EditorPatternType::Stripe: return "STRIPE";
    case EditorPatternType::Gradient: return "GRADIENT";
    case EditorPatternType::Ring: return "RING";
    case EditorPatternType::Checkered: return "CHECKERED";
    case EditorPatternType::RadialGradient: return "RADIAL_GRADIENT";
    case EditorPatternType::CheckeredStripes: return "CHECKERED_STRIPS";
    case EditorPatternType::Test: return "TEST";
    case EditorPatternType::None:
    default: return "NONE";
    }
}

EditorPatternType ParsePattern(const std::string& token) {
    if (token == "STRIPE") return EditorPatternType::Stripe;
    if (token == "GRADIENT") return EditorPatternType::Gradient;
    if (token == "RING") return EditorPatternType::Ring;
    if (token == "CHECKERED") return EditorPatternType::Checkered;
    if (token == "RADIAL_GRADIENT") return EditorPatternType::RadialGradient;
    if (token == "CHECKERED_STRIPS") return EditorPatternType::CheckeredStripes;
    if (token == "TEST") return EditorPatternType::Test;
    return EditorPatternType::None;
}

const char* LightToken(EditorLightType type) {
    switch (type) {
    case EditorLightType::Spot: return "SPOT";
    case EditorLightType::Point:
    default: return "POINT";
    }
}

EditorLightType ParseLightType(const std::string& token) {
    if (token == "SPOT") return EditorLightType::Spot;
    return EditorLightType::Point;
}

std::string ReadRest(std::istringstream& stream) {
    std::string rest;
    std::getline(stream, rest);
    if (!rest.empty() && rest[0] == ' ') {
        rest.erase(rest.begin());
    }
    return rest;
}
}

const char* ShapeTypeName(EditorShapeType type) {
    switch (type) {
    case EditorShapeType::Sphere: return "Sphere";
    case EditorShapeType::Plane: return "Plane";
    case EditorShapeType::Cube: return "Cube";
    case EditorShapeType::Cylinder: return "Cylinder";
    case EditorShapeType::Mesh: return "Mesh";
    }
    return "Sphere";
}

const char* PatternTypeName(EditorPatternType type) {
    switch (type) {
    case EditorPatternType::Stripe: return "Stripe";
    case EditorPatternType::Gradient: return "Gradient";
    case EditorPatternType::Ring: return "Ring";
    case EditorPatternType::Checkered: return "Checkered";
    case EditorPatternType::RadialGradient: return "Radial Gradient";
    case EditorPatternType::CheckeredStripes: return "Checkered Stripes";
    case EditorPatternType::Test: return "Test";
    case EditorPatternType::None:
    default: return "None";
    }
}

const char* LightTypeName(EditorLightType type) {
    switch (type) {
    case EditorLightType::Spot: return "Spot";
    case EditorLightType::Point:
    default: return "Point";
    }
}

EditorObject MakeDefaultObject(EditorShapeType type, int index) {
    EditorObject object;
    object.type = type;
    object.name = std::string(ShapeTypeName(type)) + " " + std::to_string(index);
    object.position[1] = (type == EditorShapeType::Plane || type == EditorShapeType::Mesh) ? 0.0f : 1.0f;
    if (type == EditorShapeType::Plane) {
        object.scale[0] = 10.0f;
        object.scale[2] = 10.0f;
        object.color[0] = 0.8f;
        object.color[1] = 0.8f;
        object.color[2] = 0.8f;
        object.specular = 0.0f;
    }
    if (type == EditorShapeType::Cylinder) {
        object.minimum = -1.0f;
        object.maximum = 1.0f;
        object.closed = true;
    }
    return object;
}

EditorLight MakeDefaultLight(EditorLightType type, int index) {
    EditorLight light;
    light.type = type;
    light.name = std::string(LightTypeName(type)) + " Light " + std::to_string(index);
    if (type == EditorLightType::Point) {
        light.position[0] = -10.0f;
        light.position[1] = 10.0f;
        light.position[2] = -10.0f;
    }
    else if (type == EditorLightType::Spot) {
        light.position[0] = 0.0f;
        light.position[1] = 8.0f;
        light.position[2] = 4.0f;
        light.direction[0] = 0.0f;
        light.direction[1] = -1.0f;
        light.direction[2] = -0.35f;
        Normalize3(light.direction);
        light.inner_angle = 18.0f;
        light.outer_angle = 32.0f;
        light.falloff = 0.02f;
    }
    return light;
}

void ResetEmptyScene(EditorScene& scene) {
    scene = EditorScene{};
    EditorObject floor = MakeDefaultObject(EditorShapeType::Plane, 1);
    floor.name = "Floor";
    scene.objects.push_back(floor);
    scene.lights.push_back(MakeDefaultLight(EditorLightType::Point, 1));
}

void ResetDefaultScene(EditorScene& scene) {
    scene = EditorScene{};

    EditorObject floor;
    floor.name = "Floor";
    floor.type = EditorShapeType::Sphere;
    floor.scale[0] = 6.0f;
    floor.scale[1] = 0.01f;
    floor.scale[2] = 6.0f;
    floor.color[0] = 1.0f;
    floor.color[1] = 0.9f;
    floor.color[2] = 0.9f;
    floor.ambient = 0.1f;
    floor.diffuse = 0.9f;
    floor.specular = 0.0f;
    floor.shininess = 200.0f;
    floor.pattern = EditorPatternType::Checkered;
    floor.color[0] = 0.95f;
    floor.color[1] = 0.95f;
    floor.color[2] = 0.95f;
    floor.pattern_color[0] = 0.15f;
    floor.pattern_color[1] = 0.15f;
    floor.pattern_color[2] = 0.15f;
    floor.pattern_scale[0] = 0.08f;
    floor.pattern_scale[1] = 0.08f;
    floor.pattern_scale[2] = 0.08f;

    EditorObject leftWall = floor;
    leftWall.name = "Left Wall";
    leftWall.position[2] = 5.0f;
    leftWall.rotation_deg[0] = 90.0f;
    leftWall.rotation_deg[1] = -45.0f;
    leftWall.scale[0] = 10.0f;
    leftWall.scale[1] = 0.01f;
    leftWall.scale[2] = 10.0f;
    leftWall.pattern = EditorPatternType::None;
    leftWall.color[0] = 1.0f;
    leftWall.color[1] = 0.9f;
    leftWall.color[2] = 0.9f;

    EditorObject rightWall = leftWall;
    rightWall.name = "Right Wall";
    rightWall.rotation_deg[1] = 45.0f;

    EditorObject middle;
    middle.name = "Middle Sphere";
    middle.position[0] = -0.5f;
    middle.position[1] = 1.0f;
    middle.position[2] = 0.5f;
    middle.color[0] = 0.1f;
    middle.color[1] = 1.0f;
    middle.color[2] = 0.5f;
    middle.ambient = 0.1f;
    middle.diffuse = 0.7f;
    middle.specular = 0.3f;
    middle.shininess = 200.0f;
    middle.pattern = EditorPatternType::Stripe;
    middle.color[0] = 0.85f;
    middle.color[1] = 0.12f;
    middle.color[2] = 0.12f;
    middle.pattern_color[0] = 0.35f;
    middle.pattern_color[1] = 0.02f;
    middle.pattern_color[2] = 0.02f;
    middle.pattern_scale[0] = 0.18f;
    middle.pattern_scale[1] = 0.18f;
    middle.pattern_scale[2] = 0.18f;

    EditorObject right = middle;
    right.name = "Right Sphere";
    right.position[0] = 1.5f;
    right.position[1] = 0.5f;
    right.position[2] = -0.5f;
    right.scale[0] = 0.5f;
    right.scale[1] = 0.5f;
    right.scale[2] = 0.5f;
    right.color[0] = 0.5f;
    right.color[1] = 1.0f;
    right.color[2] = 0.1f;
    right.pattern = EditorPatternType::None;
    right.reflective = 0.9f;
    right.diffuse = 0.2f;
    right.specular = 0.9f;

    EditorObject left = middle;
    left.name = "Left Sphere";
    left.position[0] = -1.5f;
    left.position[1] = 0.33f;
    left.position[2] = -0.75f;
    left.scale[0] = 0.33f;
    left.scale[1] = 0.33f;
    left.scale[2] = 0.33f;
    left.color[0] = 1.0f;
    left.color[1] = 0.8f;
    left.color[2] = 0.1f;
    left.pattern = EditorPatternType::None;

    EditorObject glass;
    glass.name = "Glass Sphere";
    glass.type = EditorShapeType::Sphere;
    glass.position[0] = 0.15f;
    glass.position[1] = 0.45f;
    glass.position[2] = -1.15f;
    glass.scale[0] = 0.45f;
    glass.scale[1] = 0.45f;
    glass.scale[2] = 0.45f;
    glass.color[0] = 1.0f;
    glass.color[1] = 1.0f;
    glass.color[2] = 1.0f;
    glass.ambient = 0.0f;
    glass.diffuse = 0.1f;
    glass.specular = 0.9f;
    glass.shininess = 300.0f;
    glass.reflective = 0.1f;
    glass.transparency = 1.0f;
    glass.refractive_index = 1.5f;
    glass.material_preset = "Glass";

    scene.objects = { floor, leftWall, rightWall, middle, right, left, glass };
    scene.lights.push_back(MakeDefaultLight(EditorLightType::Point, 1));
    scene.lights[0].name = "Key Light";
}

void CameraEye(const OrbitCamera& camera, float out_eye[3]) {
    const float cp = std::cos(camera.pitch);
    const float sp = std::sin(camera.pitch);
    const float cy = std::cos(camera.yaw);
    const float sy = std::sin(camera.yaw);
    out_eye[0] = camera.target[0] + camera.distance * cp * sy;
    out_eye[1] = camera.target[1] + camera.distance * sp;
    out_eye[2] = camera.target[2] + camera.distance * cp * cy;
}

void CameraBasis(const OrbitCamera& camera, float out_right[3], float out_up[3], float out_forward[3]) {
    float eye[3];
    CameraEye(camera, eye);
    out_forward[0] = camera.target[0] - eye[0];
    out_forward[1] = camera.target[1] - eye[1];
    out_forward[2] = camera.target[2] - eye[2];
    Normalize3(out_forward);

    const float world_up[3] = { 0.0f, 1.0f, 0.0f };
    Cross3(out_forward, world_up, out_right);
    Normalize3(out_right);
    if (std::fabs(out_right[0]) + std::fabs(out_right[1]) + std::fabs(out_right[2]) < 1e-5f) {
        out_right[0] = 1.0f;
        out_right[1] = 0.0f;
        out_right[2] = 0.0f;
    }
    Cross3(out_right, out_forward, out_up);
    Normalize3(out_up);
}

bool SaveSceneFile(const EditorScene& scene, const std::string& path, std::string& error) {
    std::ofstream file(path);
    if (!file) {
        error = "Could not write scene file.";
        return false;
    }

    file << "CUDARayTracerScene 1\n";
    file << "resolution " << scene.width << " " << scene.height << "\n";
    file << "background " << scene.background[0] << " " << scene.background[1] << " " << scene.background[2] << "\n";
    file << "camera "
         << scene.camera.target[0] << " " << scene.camera.target[1] << " " << scene.camera.target[2] << " "
         << scene.camera.yaw << " " << scene.camera.pitch << " " << scene.camera.distance << " "
         << scene.camera.fov_degrees << "\n";
    file << "ambient " << scene.ambient[0] << " " << scene.ambient[1] << " " << scene.ambient[2] << "\n";
    file << "ambient_strength " << scene.ambient_strength << "\n";
    file << "gamma " << scene.gamma << "\n";
    file << "light_count " << scene.lights.size() << "\n";
    for (const EditorLight& light : scene.lights) {
        file << "light_begin\n";
        file << "name " << light.name << "\n";
        file << "light_type " << LightToken(light.type) << "\n";
        file << "position " << light.position[0] << " " << light.position[1] << " " << light.position[2] << "\n";
        file << "direction " << light.direction[0] << " " << light.direction[1] << " " << light.direction[2] << "\n";
        file << "intensity " << light.intensity[0] << " " << light.intensity[1] << " " << light.intensity[2] << "\n";
        file << "falloff " << light.falloff << "\n";
        file << "cone " << light.inner_angle << " " << light.outer_angle << "\n";
        file << "light_end\n";
    }
    file << "object_count " << scene.objects.size() << "\n";

    for (const EditorObject& object : scene.objects) {
        file << "object\n";
        file << "name " << object.name << "\n";
        file << "type " << TypeToken(object.type) << "\n";
        file << "position " << object.position[0] << " " << object.position[1] << " " << object.position[2] << "\n";
        file << "rotation " << object.rotation_deg[0] << " " << object.rotation_deg[1] << " " << object.rotation_deg[2] << "\n";
        file << "scale " << object.scale[0] << " " << object.scale[1] << " " << object.scale[2] << "\n";
        file << "color " << object.color[0] << " " << object.color[1] << " " << object.color[2] << "\n";
        file << "pattern " << PatternToken(object.pattern) << "\n";
        file << "pattern_color " << object.pattern_color[0] << " " << object.pattern_color[1] << " " << object.pattern_color[2] << "\n";
        file << "pattern_color2 " << object.pattern_color2[0] << " " << object.pattern_color2[1] << " " << object.pattern_color2[2] << "\n";
        file << "pattern_color3 " << object.pattern_color3[0] << " " << object.pattern_color3[1] << " " << object.pattern_color3[2] << "\n";
        file << "pattern_scale " << object.pattern_scale[0] << " " << object.pattern_scale[1] << " " << object.pattern_scale[2] << "\n";
        file << "pattern_rotation " << object.pattern_rotation_deg[0] << " " << object.pattern_rotation_deg[1] << " " << object.pattern_rotation_deg[2] << "\n";
        file << "pattern_axes " << object.pattern_axes << "\n";
        file << "material " << object.ambient << " " << object.diffuse << " " << object.specular << " " << object.shininess << "\n";
        file << "optics " << object.reflective << " " << object.transparency << " " << object.refractive_index << "\n";
        if (!object.material_preset.empty() && object.material_preset != "Custom") {
            file << "preset " << object.material_preset << "\n";
        }
        file << "cylinder " << object.minimum << " " << object.maximum << " " << (object.closed ? 1 : 0) << "\n";
        if (object.type == EditorShapeType::Mesh) {
            file << "mesh_source " << object.mesh_source << "\n";
            file << "triangle_count " << object.triangles.size() << "\n";
            for (const MeshTriangle& triangle : object.triangles) {
                file << "triangle "
                     << triangle.p1[0] << " " << triangle.p1[1] << " " << triangle.p1[2] << " "
                     << triangle.p2[0] << " " << triangle.p2[1] << " " << triangle.p2[2] << " "
                     << triangle.p3[0] << " " << triangle.p3[1] << " " << triangle.p3[2] << "\n";
            }
        }
        file << "end\n";
    }
    return true;
}

bool LoadSceneFile(EditorScene& scene, const std::string& path, std::string& error) {
    std::ifstream file(path);
    if (!file) {
        error = "Could not open scene file.";
        return false;
    }

    EditorScene loaded;
    loaded.objects.clear();
    loaded.lights.clear();
    std::string line;
    EditorObject current;
    EditorLight currentLight;
    bool in_object = false;
    bool in_light = false;
    bool saw_header = false;
    bool saw_legacy_light = false;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream stream(line);
        std::string key;
        stream >> key;
        if (key == "CUDARayTracerScene") {
            saw_header = true;
        }
        else if (key == "resolution") {
            stream >> loaded.width >> loaded.height;
        }
        else if (key == "background") {
            stream >> loaded.background[0] >> loaded.background[1] >> loaded.background[2];
        }
        else if (key == "camera") {
            stream >> loaded.camera.target[0] >> loaded.camera.target[1] >> loaded.camera.target[2]
                   >> loaded.camera.yaw >> loaded.camera.pitch >> loaded.camera.distance
                   >> loaded.camera.fov_degrees;
        }
        else if (key == "ambient") {
            stream >> loaded.ambient[0] >> loaded.ambient[1] >> loaded.ambient[2];
        }
        else if (key == "ambient_strength") {
            stream >> loaded.ambient_strength;
        }
        else if (key == "gamma") {
            stream >> loaded.gamma;
        }
        else if (key == "light") {
            EditorLight legacy = MakeDefaultLight(EditorLightType::Point, static_cast<int>(loaded.lights.size()) + 1);
            stream >> legacy.position[0] >> legacy.position[1] >> legacy.position[2]
                   >> legacy.intensity[0] >> legacy.intensity[1] >> legacy.intensity[2];
            loaded.lights.push_back(legacy);
            saw_legacy_light = true;
        }
        else if (key == "light_begin") {
            currentLight = MakeDefaultLight(EditorLightType::Point, static_cast<int>(loaded.lights.size()) + 1);
            in_light = true;
        }
        else if (key == "name" && in_light) {
            currentLight.name = ReadRest(stream);
            if (currentLight.name.empty()) {
                currentLight.name = "Light";
            }
        }
        else if (key == "light_type" && in_light) {
            std::string token;
            stream >> token;
            currentLight.type = ParseLightType(token);
        }
        else if (key == "position" && in_light) {
            stream >> currentLight.position[0] >> currentLight.position[1] >> currentLight.position[2];
        }
        else if (key == "direction" && in_light) {
            stream >> currentLight.direction[0] >> currentLight.direction[1] >> currentLight.direction[2];
        }
        else if (key == "intensity" && in_light) {
            stream >> currentLight.intensity[0] >> currentLight.intensity[1] >> currentLight.intensity[2];
        }
        else if (key == "falloff" && in_light) {
            stream >> currentLight.falloff;
        }
        else if (key == "cone" && in_light) {
            stream >> currentLight.inner_angle >> currentLight.outer_angle;
        }
        else if (key == "light_end" && in_light) {
            loaded.lights.push_back(currentLight);
            in_light = false;
        }
        else if (key == "object") {
            current = EditorObject{};
            in_object = true;
        }
        else if (key == "name" && in_object) {
            std::string rest;
            std::getline(stream, rest);
            if (!rest.empty() && rest[0] == ' ') {
                rest.erase(rest.begin());
            }
            current.name = rest.empty() ? "Object" : rest;
        }
        else if (key == "type" && in_object) {
            std::string token;
            stream >> token;
            current.type = ParseType(token);
        }
        else if (key == "position" && in_object) {
            stream >> current.position[0] >> current.position[1] >> current.position[2];
        }
        else if (key == "rotation" && in_object) {
            stream >> current.rotation_deg[0] >> current.rotation_deg[1] >> current.rotation_deg[2];
        }
        else if (key == "scale" && in_object) {
            stream >> current.scale[0] >> current.scale[1] >> current.scale[2];
        }
        else if (key == "color" && in_object) {
            stream >> current.color[0] >> current.color[1] >> current.color[2];
        }
        else if (key == "pattern" && in_object) {
            std::string token;
            stream >> token;
            current.pattern = ParsePattern(token);
        }
        else if (key == "pattern_color" && in_object) {
            stream >> current.pattern_color[0] >> current.pattern_color[1] >> current.pattern_color[2];
        }
        else if (key == "pattern_color2" && in_object) {
            stream >> current.pattern_color2[0] >> current.pattern_color2[1] >> current.pattern_color2[2];
        }
        else if (key == "pattern_color3" && in_object) {
            stream >> current.pattern_color3[0] >> current.pattern_color3[1] >> current.pattern_color3[2];
        }
        else if (key == "pattern_scale" && in_object) {
            stream >> current.pattern_scale[0] >> current.pattern_scale[1] >> current.pattern_scale[2];
        }
        else if (key == "pattern_rotation" && in_object) {
            stream >> current.pattern_rotation_deg[0] >> current.pattern_rotation_deg[1] >> current.pattern_rotation_deg[2];
        }
        else if (key == "pattern_axes" && in_object) {
            stream >> current.pattern_axes;
        }
        else if (key == "material" && in_object) {
            stream >> current.ambient >> current.diffuse >> current.specular >> current.shininess;
        }
        else if (key == "optics" && in_object) {
            stream >> current.reflective >> current.transparency >> current.refractive_index;
        }
        else if (key == "preset" && in_object) {
            std::string rest;
            std::getline(stream, rest);
            if (!rest.empty() && rest[0] == ' ') {
                rest.erase(rest.begin());
            }
            current.material_preset = rest;
        }
        else if (key == "cylinder" && in_object) {
            int closed = 0;
            stream >> current.minimum >> current.maximum >> closed;
            current.closed = closed != 0;
        }
        else if (key == "mesh_source" && in_object) {
            std::string rest;
            std::getline(stream, rest);
            if (!rest.empty() && rest[0] == ' ') {
                rest.erase(rest.begin());
            }
            current.mesh_source = rest;
        }
        else if (key == "triangle" && in_object) {
            MeshTriangle triangle;
            stream >> triangle.p1[0] >> triangle.p1[1] >> triangle.p1[2]
                   >> triangle.p2[0] >> triangle.p2[1] >> triangle.p2[2]
                   >> triangle.p3[0] >> triangle.p3[1] >> triangle.p3[2];
            current.triangles.push_back(triangle);
        }
        else if (key == "end" && in_object) {
            loaded.objects.push_back(current);
            in_object = false;
        }
    }

    if (!saw_header) {
        error = "File is not a CUDA ray tracer scene.";
        return false;
    }

    loaded.width = std::max(64, std::min(loaded.width, 1920));
    loaded.height = std::max(64, std::min(loaded.height, 1080));
    loaded.gamma = std::max(0.1f, std::min(loaded.gamma, 4.0f));
    loaded.ambient_strength = std::max(0.0f, loaded.ambient_strength);
    if (loaded.lights.empty() && !saw_legacy_light) {
        loaded.lights.push_back(MakeDefaultLight(EditorLightType::Point, 1));
    }
    scene = loaded;
    return true;
}
