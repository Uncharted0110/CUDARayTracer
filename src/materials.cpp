#include "materials.h"

#include "scene.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
struct IorRow {
    const char* name;
    float ior;
    float ior_max;
};

struct PhongRow {
    const char* name;
    float ambient[3];
    float diffuse[3];
    float specular[3];
    float shininess;
};

#include "materials_data.inc"

const PhongRow kPhongRows[] = {
    { "Emerald", { 0.0215f, 0.1745f, 0.0215f }, { 0.07568f, 0.61424f, 0.07568f }, { 0.633f, 0.727811f, 0.633f }, 0.6f },
    { "Jade", { 0.135f, 0.2225f, 0.1575f }, { 0.54f, 0.89f, 0.63f }, { 0.316228f, 0.316228f, 0.316228f }, 0.1f },
    { "Obsidian", { 0.05375f, 0.05f, 0.06625f }, { 0.18275f, 0.17f, 0.22525f }, { 0.332741f, 0.328634f, 0.346435f }, 0.3f },
    { "Pearl", { 0.25f, 0.20725f, 0.20725f }, { 1.0f, 0.829f, 0.829f }, { 0.296648f, 0.296648f, 0.296648f }, 0.088f },
    { "Ruby", { 0.1745f, 0.01175f, 0.01175f }, { 0.61424f, 0.04136f, 0.04136f }, { 0.727811f, 0.626959f, 0.626959f }, 0.6f },
    { "Turquoise", { 0.1f, 0.18725f, 0.1745f }, { 0.396f, 0.74151f, 0.69102f }, { 0.297254f, 0.30829f, 0.306678f }, 0.1f },
    { "Brass", { 0.329412f, 0.223529f, 0.027451f }, { 0.780392f, 0.568627f, 0.113725f }, { 0.992157f, 0.941176f, 0.807843f }, 0.21794872f },
    { "Bronze", { 0.2125f, 0.1275f, 0.054f }, { 0.714f, 0.4284f, 0.18144f }, { 0.393548f, 0.271906f, 0.166721f }, 0.2f },
    { "Chrome", { 0.25f, 0.25f, 0.25f }, { 0.4f, 0.4f, 0.4f }, { 0.774597f, 0.774597f, 0.774597f }, 0.6f },
    { "Copper", { 0.19125f, 0.0735f, 0.0225f }, { 0.7038f, 0.27048f, 0.0828f }, { 0.256777f, 0.137622f, 0.086014f }, 0.1f },
    { "Gold", { 0.24725f, 0.1995f, 0.0745f }, { 0.75164f, 0.60648f, 0.22648f }, { 0.628281f, 0.555802f, 0.366065f }, 0.4f },
    { "Silver", { 0.19225f, 0.19225f, 0.19225f }, { 0.50754f, 0.50754f, 0.50754f }, { 0.508273f, 0.508273f, 0.508273f }, 0.4f },
    { "Black Plastic", { 0.0f, 0.0f, 0.0f }, { 0.01f, 0.01f, 0.01f }, { 0.50f, 0.50f, 0.50f }, 0.25f },
    { "Cyan Plastic", { 0.0f, 0.1f, 0.06f }, { 0.0f, 0.50980392f, 0.50980392f }, { 0.50196078f, 0.50196078f, 0.50196078f }, 0.25f },
    { "Green Plastic", { 0.0f, 0.0f, 0.0f }, { 0.1f, 0.35f, 0.1f }, { 0.45f, 0.55f, 0.45f }, 0.25f },
    { "Red Plastic", { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.0f, 0.0f }, { 0.7f, 0.6f, 0.6f }, 0.25f },
    { "White Plastic", { 0.0f, 0.0f, 0.0f }, { 0.55f, 0.55f, 0.55f }, { 0.70f, 0.70f, 0.70f }, 0.25f },
    { "Yellow Plastic", { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.5f, 0.0f }, { 0.60f, 0.60f, 0.50f }, 0.25f },
    { "Black Rubber", { 0.02f, 0.02f, 0.02f }, { 0.01f, 0.01f, 0.01f }, { 0.4f, 0.4f, 0.4f }, 0.078125f },
    { "Cyan Rubber", { 0.0f, 0.05f, 0.05f }, { 0.4f, 0.5f, 0.5f }, { 0.04f, 0.7f, 0.7f }, 0.078125f },
    { "Green Rubber", { 0.0f, 0.05f, 0.0f }, { 0.4f, 0.5f, 0.4f }, { 0.04f, 0.7f, 0.04f }, 0.078125f },
    { "Red Rubber", { 0.05f, 0.0f, 0.0f }, { 0.5f, 0.4f, 0.4f }, { 0.7f, 0.04f, 0.04f }, 0.078125f },
    { "White Rubber", { 0.05f, 0.05f, 0.05f }, { 0.5f, 0.5f, 0.5f }, { 0.7f, 0.7f, 0.7f }, 0.078125f },
    { "Yellow Rubber", { 0.05f, 0.05f, 0.0f }, { 0.5f, 0.5f, 0.4f }, { 0.7f, 0.7f, 0.04f }, 0.078125f },
};

std::string Lower(const std::string& text) {
    std::string out = text;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

bool Contains(const std::string& text, const char* needle) {
    return text.find(needle) != std::string::npos;
}

bool EqualsAny(const std::string& name, const char* const* values, int count) {
    for (int i = 0; i < count; ++i) {
        if (name == values[i]) {
            return true;
        }
    }
    return false;
}

float Clamp01(float value) {
    return std::max(0.0f, std::min(1.0f, value));
}

float Max3(const float v[3]) {
    return std::max(v[0], std::max(v[1], v[2]));
}

float Luminance(const float v[3]) {
    return 0.212671f * v[0] + 0.715160f * v[1] + 0.072169f * v[2];
}

bool IsGas(const std::string& name) {
    static const char* names[] = {
        "air", "argon", "carbon dioxide", "chlorine (gas)", "helium",
        "hydrogen (gas)", "nitrogen (gas)", "oxygen (gas)", "vacuum", "water (gas)"
    };
    return EqualsAny(name, names, 10);
}

bool IsMetal(const std::string& name) {
    static const char* names[] = {
        "aluminum", "brass", "bronze", "chrome", "chromium", "copper", "gold",
        "iron", "lead", "mercury (liquid)", "nickel", "platinum", "pyrite",
        "silver", "steel", "titanium"
    };
    return EqualsAny(name, names, 16);
}

bool IsLiquid(const std::string& name) {
    if (Contains(name, "water") && name != "water (gas)" && name != "water ice") {
        return true;
    }
    static const char* keys[] = {
        "alcohol", "beer", "vodka", "whisky", "rum", "milk", "honey", "oil",
        "shampoo", "shower gel", "glycer", "acetone", "benzene", "bromine",
        "chlorine (liquid)", "cranberry", "carbonated", "cleaner", "sugar solution",
        "turpentine", "methanol", "ethanol", "hydrogen (liquid)", "nitrogen (liq)",
        "oxygen (liquid)", "liquid carbon", "eye, aqueous", "eye, vitreous",
        "carbon disulfide", "carbon tetrachloride"
    };
    for (const char* key : keys) {
        if (Contains(name, key)) {
            return true;
        }
    }
    return false;
}

bool IsGlass(const std::string& name) {
    if (name == "pet" || name == "petg" || name == "quartz" || name == "diamond") {
        return true;
    }
    if (name == "iodine crystal") {
        return false;
    }
    static const char* keys[] = {
        "glass", "crystal", "acrylic", "lucite", "plexiglas", "pmma",
        "polycarbonate", "polystyrene", "fused quartz", "quartz, fused",
        "ice", "water ice", "mylar", "cubic zirconia", "zirconia, cubic",
        "moissanite", "fabulite", "strontium titanate"
    };
    for (const char* key : keys) {
        if (Contains(name, key)) {
            return true;
        }
    }
    return false;
}

bool IsOpaqueGem(const std::string& name) {
    static const char* names[] = {
        "jade", "jade, jadeite", "jade, nephrite", "jadeite", "nephrite",
        "turquoise", "pearl", "lapis gem", "lapis lazuli", "malachite", "jet",
        "coral", "ivory", "onyx", "onyx marble", "howlite", "variscite",
        "jasper", "shell", "meerschaum", "agate", "agate, moss", "chalcedony",
        "chrysocolla", "sodalite", "obsidian", "tiger eye", "labradorite",
        "moonstone", "moonstone, adularia", "moonstone, albite", "opal",
        "opal, black", "opal, fire", "opal, white"
    };
    return EqualsAny(name, names, 35);
}

bool IsGem(const std::string& name) {
    if (IsOpaqueGem(name) || IsGlass(name) || IsMetal(name) || IsLiquid(name) || IsGas(name)) {
        return false;
    }
    static const char* keys[] = {
        "emerald", "ruby", "sapphire", "topaz", "amethyst", "aquamarine", "beryl",
        "garnet", "tourmaline", "spinel", "zircon", "tanzanite", "citrine",
        "alexandrite", "morganite", "iolite", "kunzite", "hiddenite", "peridot",
        "olivine", "quartz", "amber", "moldavite", "benitoite", "painite",
        "taaffeite", "euclase", "phenakite", "danburite", "kornerupine",
        "kyanite", "sinhalite", "sphene", "sillimanite", "spodumene", "star ruby",
        "padparadja", "chrome tourmaline", "corundum", "chrysoberyl", "crysoberyl",
        "andradite", "pyrope", "almandine", "almandite", "iodine crystal"
    };
    for (const char* key : keys) {
        if (Contains(name, key)) {
            return true;
        }
    }
    return false;
}

bool IsPlastic(const std::string& name) {
    return Contains(name, "plastic") || name == "nylon" || name == "teflon" ||
           name == "formica" || name == "styrofoam" || name == "styrene" ||
           name == "ebonite";
}

bool IsRubber(const std::string& name) {
    return Contains(name, "rubber");
}

void TintFromName(const std::string& name, float color[3]) {
    color[0] = 0.78f;
    color[1] = 0.78f;
    color[2] = 0.78f;
    if (Contains(name, "ruby") || Contains(name, "red") || Contains(name, "garnet") ||
        Contains(name, "cuprite") || Contains(name, "cinnabar") || Contains(name, "chrome red")) {
        color[0] = 0.72f; color[1] = 0.08f; color[2] = 0.10f;
    }
    else if (Contains(name, "emerald") || Contains(name, "green") || Contains(name, "jade") ||
             Contains(name, "malachite") || Contains(name, "chrome green") || Contains(name, "tsavorite")) {
        color[0] = 0.10f; color[1] = 0.55f; color[2] = 0.22f;
    }
    else if (Contains(name, "sapphire") || Contains(name, "blue") || Contains(name, "azurite") ||
             Contains(name, "lapis") || Contains(name, "tanzanite") || Contains(name, "lazulite")) {
        color[0] = 0.12f; color[1] = 0.22f; color[2] = 0.72f;
    }
    else if (Contains(name, "gold") || Contains(name, "yellow") || Contains(name, "citrine") ||
             Contains(name, "amber") || Contains(name, "honey") || Contains(name, "sulphur") ||
             Contains(name, "chrome yellow") || Contains(name, "topaz, yellow") || Contains(name, "brass")) {
        color[0] = 0.86f; color[1] = 0.72f; color[2] = 0.18f;
    }
    else if (Contains(name, "copper") || Contains(name, "bronze") || Contains(name, "orange") ||
             Contains(name, "padparadja") || Contains(name, "hessonite") || Contains(name, "mandarin")) {
        color[0] = 0.80f; color[1] = 0.42f; color[2] = 0.16f;
    }
    else if (Contains(name, "amethyst") || Contains(name, "violet") || Contains(name, "kunzite") ||
             Contains(name, "purpurite")) {
        color[0] = 0.55f; color[1] = 0.22f; color[2] = 0.72f;
    }
    else if (Contains(name, "turquoise") || Contains(name, "aquamarine") || Contains(name, "cyan") ||
             Contains(name, "paraiba")) {
        color[0] = 0.18f; color[1] = 0.68f; color[2] = 0.66f;
    }
    else if (Contains(name, "pink") || Contains(name, "morganite") || Contains(name, "rhodolite") ||
             Contains(name, "pearl")) {
        color[0] = 0.92f; color[1] = 0.72f; color[2] = 0.74f;
    }
    else if (Contains(name, "silver") || Contains(name, "chrome") || Contains(name, "platinum") ||
             Contains(name, "aluminum") || Contains(name, "steel") || Contains(name, "nickel") ||
             Contains(name, "titanium") || Contains(name, "iron") || Contains(name, "lead")) {
        color[0] = 0.78f; color[1] = 0.80f; color[2] = 0.82f;
    }
    else if (Contains(name, "milk") || Contains(name, "ivory") || Contains(name, "chalk") ||
             Contains(name, "opal, white") || Contains(name, "howlite")) {
        color[0] = 0.93f; color[1] = 0.91f; color[2] = 0.86f;
    }
    else if (Contains(name, "asphalt") || Contains(name, "obsidian") || Contains(name, "jet") ||
             Contains(name, "black")) {
        color[0] = 0.08f; color[1] = 0.08f; color[2] = 0.09f;
    }
    else if (IsLiquid(name) || IsGlass(name) || IsGas(name) || name == "diamond" || name == "quartz") {
        color[0] = 0.95f; color[1] = 0.97f; color[2] = 1.0f;
    }
}

MaterialKind Classify(const std::string& raw_name) {
    const std::string name = Lower(raw_name);
    if (IsGas(name)) return MaterialKind::Gas;
    if (IsMetal(name)) return MaterialKind::Metal;
    if (IsRubber(name)) return MaterialKind::Rubber;
    if (IsPlastic(name)) return MaterialKind::Plastic;
    if (IsLiquid(name)) return MaterialKind::Liquid;
    if (IsGlass(name)) return MaterialKind::Glass;
    if (IsOpaqueGem(name) || IsGem(name)) return MaterialKind::Gem;
    return MaterialKind::Opaque;
}

void ApplyKindDefaults(MaterialPreset& preset) {
    TintFromName(Lower(preset.name), preset.color);
    preset.ambient = 0.1f;
    preset.diffuse = 0.9f;
    preset.specular = 0.35f;
    preset.shininess = 40.0f;
    preset.reflective = 0.05f;
    preset.transparency = 0.0f;

    switch (preset.kind) {
    case MaterialKind::Metal:
        preset.ambient = 0.18f;
        preset.diffuse = 0.45f;
        preset.specular = 0.9f;
        preset.shininess = 80.0f;
        preset.reflective = 0.85f;
        preset.transparency = 0.0f;
        break;
    case MaterialKind::Glass:
        preset.color[0] = 1.0f;
        preset.color[1] = 1.0f;
        preset.color[2] = 1.0f;
        preset.ambient = 0.0f;
        preset.diffuse = 0.1f;
        preset.specular = 0.9f;
        preset.shininess = 300.0f;
        preset.reflective = 0.1f;
        preset.transparency = 1.0f;
        break;
    case MaterialKind::Liquid:
        preset.ambient = 0.0f;
        preset.diffuse = 0.08f;
        preset.specular = 0.7f;
        preset.shininess = 180.0f;
        preset.reflective = 0.08f;
        preset.transparency = 0.95f;
        break;
    case MaterialKind::Gem:
        if (IsOpaqueGem(Lower(preset.name))) {
            preset.ambient = 0.12f;
            preset.diffuse = 0.75f;
            preset.specular = 0.35f;
            preset.shininess = 50.0f;
            preset.reflective = 0.12f;
            preset.transparency = 0.0f;
        }
        else {
            preset.ambient = 0.05f;
            preset.diffuse = 0.18f;
            preset.specular = 0.9f;
            preset.shininess = 220.0f;
            preset.reflective = 0.18f;
            preset.transparency = 0.82f;
        }
        break;
    case MaterialKind::Plastic:
        preset.ambient = 0.05f;
        preset.diffuse = 0.7f;
        preset.specular = 0.55f;
        preset.shininess = 32.0f;
        preset.reflective = 0.04f;
        break;
    case MaterialKind::Rubber:
        preset.ambient = 0.08f;
        preset.diffuse = 0.8f;
        preset.specular = 0.15f;
        preset.shininess = 10.0f;
        preset.reflective = 0.0f;
        break;
    case MaterialKind::Gas:
        preset.color[0] = 1.0f;
        preset.color[1] = 1.0f;
        preset.color[2] = 1.0f;
        preset.ambient = 0.0f;
        preset.diffuse = 0.0f;
        preset.specular = 0.0f;
        preset.shininess = 1.0f;
        preset.reflective = 0.0f;
        preset.transparency = 1.0f;
        break;
    case MaterialKind::Opaque:
    default:
        break;
    }

    if (Lower(preset.name) == "milk") {
        preset.transparency = 0.35f;
        preset.diffuse = 0.55f;
        preset.reflective = 0.04f;
    }
}

void ApplyPhong(MaterialPreset& preset, const PhongRow& row) {
    const float max_diffuse = Max3(row.diffuse);
    if (max_diffuse > 1e-4f) {
        preset.color[0] = Clamp01(row.diffuse[0] / max_diffuse);
        preset.color[1] = Clamp01(row.diffuse[1] / max_diffuse);
        preset.color[2] = Clamp01(row.diffuse[2] / max_diffuse);
        preset.diffuse = Clamp01(max_diffuse);
    }
    else {
        preset.color[0] = 0.02f;
        preset.color[1] = 0.02f;
        preset.color[2] = 0.02f;
        preset.diffuse = 0.02f;
    }

    const float diffuse_luma = std::max(Luminance(row.diffuse), 1e-4f);
    preset.ambient = Clamp01(Luminance(row.ambient) / diffuse_luma);
    preset.specular = Clamp01(Max3(row.specular));
    preset.shininess = std::max(1.0f, row.shininess * 128.0f);
    preset.from_phong = true;

    const std::string name = Lower(preset.name);
    if (IsMetal(name) || name == "brass" || name == "chrome") {
        preset.kind = MaterialKind::Metal;
        preset.reflective = std::max(preset.reflective, 0.75f);
        preset.transparency = 0.0f;
    }
    else if (Contains(name, "plastic")) {
        preset.kind = MaterialKind::Plastic;
    }
    else if (Contains(name, "rubber")) {
        preset.kind = MaterialKind::Rubber;
    }
    else {
        preset.kind = MaterialKind::Gem;
        preset.reflective = std::max(preset.reflective, 0.12f);
    }
}

const PhongRow* FindPhongForIorName(const std::string& ior_name) {
    const std::string name = Lower(ior_name);
    const char* phong_name = nullptr;
    if (name == "emerald") phong_name = "Emerald";
    else if (name == "jade, jadeite" || name == "jade, nephrite" || name == "jadeite" || name == "nephrite") phong_name = "Jade";
    else if (name == "obsidian") phong_name = "Obsidian";
    else if (name == "pearl") phong_name = "Pearl";
    else if (name == "ruby") phong_name = "Ruby";
    else if (name == "turquoise") phong_name = "Turquoise";
    else if (name == "bronze") phong_name = "Bronze";
    else if (name == "copper") phong_name = "Copper";
    else if (name == "gold") phong_name = "Gold";
    else if (name == "silver") phong_name = "Silver";
    else if (name == "plastic") phong_name = "White Plastic";
    else if (name == "rubber, natural") phong_name = "White Rubber";

    if (!phong_name) {
        return nullptr;
    }
    for (const PhongRow& row : kPhongRows) {
        if (std::strcmp(row.name, phong_name) == 0) {
            return &row;
        }
    }
    return nullptr;
}

float ExtraIorForPhong(const std::string& phong_name) {
    if (phong_name == "Chrome") return 2.970f;
    if (phong_name == "Brass") return 1.180f;
    if (Contains(Lower(phong_name), "plastic")) return 1.460f;
    if (Contains(Lower(phong_name), "rubber")) return 1.519f;
    if (phong_name == "Jade") return 1.640f;
    return 1.0f;
}

std::vector<MaterialPreset> BuildLibrary() {
    std::vector<MaterialPreset> library;
    std::unordered_map<std::string, bool> used_names;

    for (const IorRow& row : kIorRows) {
        MaterialPreset preset;
        preset.name = row.name;
        preset.kind = Classify(row.name);
        preset.from_ior = true;
        preset.refractive_index = row.ior;
        preset.ior_max = row.ior_max;
        ApplyKindDefaults(preset);
        if (const PhongRow* phong = FindPhongForIorName(row.name)) {
            ApplyPhong(preset, *phong);
        }
        library.push_back(preset);
        used_names[Lower(preset.name)] = true;
    }

    for (const PhongRow& row : kPhongRows) {
        if (used_names[Lower(row.name)]) {
            continue;
        }
        MaterialPreset preset;
        preset.name = row.name;
        preset.kind = Classify(row.name);
        preset.refractive_index = ExtraIorForPhong(row.name);
        preset.from_ior = preset.refractive_index > 1.001f;
        ApplyKindDefaults(preset);
        ApplyPhong(preset, row);
        library.push_back(preset);
        used_names[Lower(preset.name)] = true;
    }

    std::sort(library.begin(), library.end(), [](const MaterialPreset& a, const MaterialPreset& b) {
        return Lower(a.name) < Lower(b.name);
    });
    return library;
}

const std::vector<MaterialPreset>& MutableLibrary() {
    static std::vector<MaterialPreset> library = BuildLibrary();
    return library;
}
}

const std::vector<MaterialPreset>& MaterialLibrary() {
    return MutableLibrary();
}

const MaterialPreset* FindMaterialPreset(const std::string& name) {
    if (name.empty() || name == "Custom") {
        return nullptr;
    }
    const std::string key = Lower(name);
    for (const MaterialPreset& preset : MaterialLibrary()) {
        if (Lower(preset.name) == key) {
            return &preset;
        }
    }
    return nullptr;
}

void ApplyMaterialPreset(EditorObject& object, const MaterialPreset& preset) {
    object.material_preset = preset.name;
    object.color[0] = preset.color[0];
    object.color[1] = preset.color[1];
    object.color[2] = preset.color[2];
    object.ambient = preset.ambient;
    object.diffuse = preset.diffuse;
    object.specular = preset.specular;
    object.shininess = preset.shininess;
    object.reflective = preset.reflective;
    object.transparency = preset.transparency;
    object.refractive_index = preset.refractive_index;
    object.pattern = EditorPatternType::None;
}

const char* MaterialKindName(MaterialKind kind) {
    switch (kind) {
    case MaterialKind::Metal: return "Metal";
    case MaterialKind::Plastic: return "Plastic";
    case MaterialKind::Rubber: return "Rubber";
    case MaterialKind::Glass: return "Glass";
    case MaterialKind::Gem: return "Gem";
    case MaterialKind::Liquid: return "Liquid";
    case MaterialKind::Gas: return "Gas";
    case MaterialKind::Opaque:
    default: return "Opaque";
    }
}
