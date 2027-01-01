#pragma once

#include <string>
#include <vector>

struct EditorObject;

enum class MaterialKind {
    Opaque = 0,
    Metal,
    Plastic,
    Rubber,
    Glass,
    Gem,
    Liquid,
    Gas
};

struct MaterialPreset {
    std::string name;
    MaterialKind kind = MaterialKind::Opaque;
    bool from_phong = false;
    bool from_ior = false;
    float color[3] = { 0.8f, 0.8f, 0.8f };
    float ambient = 0.1f;
    float diffuse = 0.9f;
    float specular = 0.9f;
    float shininess = 200.0f;
    float reflective = 0.0f;
    float transparency = 0.0f;
    float refractive_index = 1.0f;
    float ior_max = 0.0f;
};

const std::vector<MaterialPreset>& MaterialLibrary();
const MaterialPreset* FindMaterialPreset(const std::string& name);
void ApplyMaterialPreset(EditorObject& object, const MaterialPreset& preset);
const char* MaterialKindName(MaterialKind kind);
