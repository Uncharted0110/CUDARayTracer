#include "editor.h"

#include "imgui.h"
#include "materials.h"
#include "obj_import.h"
#include "scene.h"
#include "../renderer.cuh"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <windows.h>
#include <commdlg.h>
#include <d3d11.h>

namespace {
ID3D11Device* g_device = nullptr;
ID3D11DeviceContext* g_context = nullptr;
HWND g_hwnd = nullptr;
ID3D11Texture2D* g_texture = nullptr;
ID3D11ShaderResourceView* g_srv = nullptr;
int g_texWidth = 0;
int g_texHeight = 0;
std::vector<unsigned char> g_rgba;

EditorScene g_scene;
int g_selected = 0;
int g_selectedLight = -1;
bool g_dirty = true;
bool g_unsaved = false;
bool g_wantClose = false;
bool g_draggingView = false;
bool g_previewShown = false;
bool g_viewportPress = false;
bool g_viewportMoved = false;
ImVec2 g_viewportPressPos = ImVec2(0.0f, 0.0f);
float g_lastRenderMs = 0.0f;
std::string g_status = "Ready";
std::string g_scenePath;
std::wstring g_scenePathW;
std::wstring g_pendingExportPath;
std::wstring g_windowTitle;

std::wstring Utf8ToWide(const std::string& text) {
    if (text.empty()) {
        return L"";
    }
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    std::wstring wide(size > 0 ? size - 1 : 0, L'\0');
    if (size > 1) {
        MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, wide.data(), size);
    }
    return wide;
}

std::string WideToUtf8(const std::wstring& text) {
    if (text.empty()) {
        return "";
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string utf8(size > 0 ? size - 1 : 0, '\0');
    if (size > 1) {
        WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, utf8.data(), size, nullptr, nullptr);
    }
    return utf8;
}

void ReleaseTexture() {
    if (g_srv) {
        g_srv->Release();
        g_srv = nullptr;
    }
    if (g_texture) {
        g_texture->Release();
        g_texture = nullptr;
    }
    g_texWidth = 0;
    g_texHeight = 0;
}

bool EnsureTexture(int width, int height) {
    if (g_texture && g_texWidth == width && g_texHeight == height) {
        return true;
    }
    ReleaseTexture();

    D3D11_TEXTURE2D_DESC desc = {};
    desc.Width = static_cast<UINT>(width);
    desc.Height = static_cast<UINT>(height);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DYNAMIC;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(g_device->CreateTexture2D(&desc, nullptr, &g_texture))) {
        g_status = "Failed to create viewport texture.";
        return false;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC srv = {};
    srv.Format = desc.Format;
    srv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D.MipLevels = 1;
    if (FAILED(g_device->CreateShaderResourceView(g_texture, &srv, &g_srv))) {
        g_status = "Failed to create viewport resource view.";
        ReleaseTexture();
        return false;
    }

    g_texWidth = width;
    g_texHeight = height;
    return true;
}

bool UploadPixels() {
    if (!g_texture || g_texWidth <= 0 || g_texHeight <= 0) {
        return false;
    }

    const int stride = g_texWidth * 4;
    g_rgba.resize(static_cast<size_t>(stride) * static_cast<size_t>(g_texHeight));
    if (!RendererCopyRGBA(g_rgba.data(), stride)) {
        return false;
    }

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (FAILED(g_context->Map(g_texture, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        g_status = "Failed to map viewport texture.";
        return false;
    }

    auto* dst = static_cast<unsigned char*>(mapped.pData);
    for (int y = 0; y < g_texHeight; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * mapped.RowPitch, g_rgba.data() + static_cast<size_t>(y) * stride, static_cast<size_t>(stride));
    }
    g_context->Unmap(g_texture, 0);
    return true;
}

int PreviewSize(int full, bool interactive) {
    if (!interactive) {
        return full;
    }
    return std::max(96, full / 3);
}

bool RenderScene(bool interactive) {
    const int width = PreviewSize(g_scene.width, interactive);
    const int height = PreviewSize(g_scene.height, interactive);
    const auto start = std::chrono::steady_clock::now();
    const int outlineIndex = g_selectedLight >= 0 ? -1 : g_selected;
    if (!RendererRender(g_scene, width, height, outlineIndex)) {
        g_status = RendererLastError();
        return false;
    }
    if (!EnsureTexture(width, height) || !UploadPixels()) {
        return false;
    }
    const auto end = std::chrono::steady_clock::now();
    g_lastRenderMs = std::chrono::duration<float, std::milli>(end - start).count();
    g_dirty = false;
    g_previewShown = interactive;
    g_status = interactive ? "Preview render" : "Render complete";
    return true;
}

bool BrowseFile(bool save, const wchar_t* filter, const wchar_t* defExt, std::wstring& outPath) {
    wchar_t file[MAX_PATH] = L"";
    if (!g_scenePathW.empty() && save) {
        wcsncpy_s(file, g_scenePathW.c_str(), _TRUNCATE);
    }
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_hwnd;
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = defExt;
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | (save ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
    const BOOL ok = save ? GetSaveFileNameW(&ofn) : GetOpenFileNameW(&ofn);
    if (!ok) {
        return false;
    }
    outPath = file;
    return true;
}

bool SaveSceneTo(const std::wstring& path) {
    std::string error;
    if (!SaveSceneFile(g_scene, WideToUtf8(path), error)) {
        g_status = error;
        return false;
    }
    g_scenePathW = path;
    g_scenePath = WideToUtf8(path);
    g_unsaved = false;
    g_status = "Scene saved";
    return true;
}

void MarkDirty() {
    g_dirty = true;
}

void MarkUnsaved() {
    g_unsaved = true;
    MarkDirty();
}

std::string LowerAscii(const std::string& text) {
    std::string out = text;
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return out;
}

void SetLabeledControlWidth(const char* label) {
    const char* hidden = std::strstr(label, "##");
    const std::string shown = hidden ? std::string(label, hidden) : std::string(label);
    float width = ImGui::GetContentRegionAvail().x;
    if (!shown.empty()) {
        width -= ImGui::CalcTextSize(shown.c_str()).x + ImGui::GetStyle().ItemInnerSpacing.x;
    }
    ImGui::SetNextItemWidth(std::max(48.0f, width));
}

bool MaterialMatchesFilter(const MaterialPreset& preset, int filter) {
    switch (filter) {
    case 1: return preset.from_phong;
    case 2: return preset.from_ior;
    case 3: return preset.kind == MaterialKind::Metal;
    case 4: return preset.kind == MaterialKind::Plastic;
    case 5: return preset.kind == MaterialKind::Rubber;
    case 6: return preset.kind == MaterialKind::Glass;
    case 7: return preset.kind == MaterialKind::Gem;
    case 8: return preset.kind == MaterialKind::Liquid;
    case 9: return preset.kind == MaterialKind::Gas;
    case 10: return preset.kind == MaterialKind::Opaque;
    default: return true;
    }
}

std::string FileStem(const std::string& path) {
    const std::size_t slash = path.find_last_of("\\/");
    std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const std::size_t dot = name.find_last_of('.');
    if (dot != std::string::npos) {
        name = name.substr(0, dot);
    }
    return name.empty() ? "Mesh" : name;
}

std::string SceneDisplayName() {
    if (!g_scenePath.empty()) {
        return FileStem(g_scenePath);
    }
    return "Untitled";
}

void UpdateWindowTitle() {
    if (!g_hwnd) {
        return;
    }
    std::string title = SceneDisplayName();
    if (g_unsaved) {
        title += "*";
    }
    title += " - CUDA Ray Tracer Editor";
    const std::wstring wide = Utf8ToWide(title);
    if (wide != g_windowTitle) {
        g_windowTitle = wide;
        ::SetWindowTextW(g_hwnd, g_windowTitle.c_str());
    }
}

void FitImportedMesh(EditorObject& object) {
    if (object.triangles.empty()) {
        return;
    }

    float minB[3] = { object.triangles[0].p1[0], object.triangles[0].p1[1], object.triangles[0].p1[2] };
    float maxB[3] = { minB[0], minB[1], minB[2] };
    auto expand = [&](const float p[3]) {
        for (int i = 0; i < 3; ++i) {
            minB[i] = std::min(minB[i], p[i]);
            maxB[i] = std::max(maxB[i], p[i]);
        }
    };
    for (const MeshTriangle& triangle : object.triangles) {
        expand(triangle.p1);
        expand(triangle.p2);
        expand(triangle.p3);
    }

    const float extent = std::max(maxB[0] - minB[0], std::max(maxB[1] - minB[1], maxB[2] - minB[2]));
    float scale = 1.0f;
    if (extent > 8.0f || (extent > 0.0f && extent < 0.25f)) {
        scale = 2.0f / extent;
    }
    object.scale[0] = object.scale[1] = object.scale[2] = scale;
    object.position[0] = -0.5f * (minB[0] + maxB[0]) * scale;
    object.position[1] = -minB[1] * scale;
    object.position[2] = -0.5f * (minB[2] + maxB[2]) * scale;
}

bool ImportObjFromDialog() {
    std::wstring path;
    if (!BrowseFile(false, L"OBJ Model (*.obj)\0*.obj\0All Files\0*.*\0", L"obj", path)) {
        return false;
    }

    std::vector<ObjMeshGroup> groups;
    std::string error;
    const std::string utf8Path = WideToUtf8(path);
    if (!ImportObjFile(utf8Path, groups, error)) {
        g_status = error;
        return false;
    }

    const std::string stem = FileStem(utf8Path);
    const int firstIndex = static_cast<int>(g_scene.objects.size());
    for (const ObjMeshGroup& group : groups) {
        EditorObject object = MakeDefaultObject(EditorShapeType::Mesh, static_cast<int>(g_scene.objects.size()) + 1);
        object.type = EditorShapeType::Mesh;
        object.name = (groups.size() == 1) ? stem : (stem + " " + group.name);
        object.mesh_source = utf8Path;
        object.triangles = group.triangles;
        object.color[0] = 0.85f;
        object.color[1] = 0.0f;
        object.color[2] = 0.0f;
        FitImportedMesh(object);
        g_scene.objects.push_back(object);
    }
    g_selected = firstIndex;
    g_selectedLight = -1;
    MarkUnsaved();
    g_status = "Imported " + stem + " (" + std::to_string(groups.size()) + " mesh group" + (groups.size() == 1 ? "" : "s") + ")";
    return true;
}

bool HasObjectSelection() {
    return g_selected >= 0 && g_selected < static_cast<int>(g_scene.objects.size());
}

bool HasLightSelection() {
    return g_selectedLight >= 0 && g_selectedLight < static_cast<int>(g_scene.lights.size());
}

bool HasSelection() {
    return HasObjectSelection() || HasLightSelection();
}

void SelectObject(int index) {
    g_selected = index;
    g_selectedLight = -1;
}

void SelectLight(int index) {
    g_selectedLight = index;
    g_selected = -1;
}

void ClearSelection() {
    g_selected = -1;
    g_selectedLight = -1;
}

void ClampSelection() {
    if (HasLightSelection()) {
        g_selected = -1;
        return;
    }
    g_selectedLight = -1;
    if (g_scene.objects.empty()) {
        g_selected = -1;
        return;
    }
    if (g_selected >= static_cast<int>(g_scene.objects.size())) {
        g_selected = static_cast<int>(g_scene.objects.size()) - 1;
    }
}

bool SaveCurrentScene() {
    if (g_scenePathW.empty()) {
        std::wstring path;
        if (!BrowseFile(true, L"Scene (*.rts)\0*.rts\0All Files\0*.*\0", L"rts", path)) {
            return false;
        }
        return SaveSceneTo(path);
    }
    return SaveSceneTo(g_scenePathW);
}

bool ConfirmDiscardChanges() {
    if (!g_unsaved) {
        return true;
    }
    const int result = MessageBoxW(
        g_hwnd,
        L"The scene has unsaved changes. Save them before continuing?",
        L"Unsaved Changes",
        MB_YESNOCANCEL | MB_ICONWARNING);
    if (result == IDCANCEL) {
        return false;
    }
    if (result == IDYES) {
        return SaveCurrentScene();
    }
    return true;
}

void NewScene() {
    if (!ConfirmDiscardChanges()) {
        return;
    }
    ResetEmptyScene(g_scene);
    SelectObject(0);
    g_scenePath.clear();
    g_scenePathW.clear();
    g_unsaved = false;
    MarkDirty();
    g_status = "New scene";
}

void OpenScene() {
    if (!ConfirmDiscardChanges()) {
        return;
    }
    std::wstring path;
    if (!BrowseFile(false, L"Scene (*.rts)\0*.rts\0All Files\0*.*\0", L"rts", path)) {
        return;
    }
    std::string error;
    if (LoadSceneFile(g_scene, WideToUtf8(path), error)) {
        g_scenePathW = path;
        g_scenePath = WideToUtf8(path);
        if (!g_scene.objects.empty()) {
            SelectObject(0);
        }
        else if (!g_scene.lights.empty()) {
            SelectLight(0);
        }
        else {
            ClearSelection();
        }
        g_unsaved = false;
        MarkDirty();
        g_status = "Scene loaded";
    }
    else {
        g_status = error;
    }
}

void SaveSceneAs() {
    std::wstring path;
    if (BrowseFile(true, L"Scene (*.rts)\0*.rts\0All Files\0*.*\0", L"rts", path)) {
        SaveSceneTo(path);
    }
}

void ResetSampleScene() {
    if (!ConfirmDiscardChanges()) {
        return;
    }
    ResetDefaultScene(g_scene);
    SelectObject(3);
    g_scenePath.clear();
    g_scenePathW.clear();
    g_unsaved = false;
    MarkDirty();
    g_status = "Sample scene restored";
}

void ExportPpm() {
    std::wstring path;
    if (BrowseFile(true, L"PPM Image (*.ppm)\0*.ppm\0All Files\0*.*\0", L"ppm", path)) {
        g_pendingExportPath = path;
    }
}

void AddObject(EditorShapeType type) {
    g_scene.objects.push_back(MakeDefaultObject(type, static_cast<int>(g_scene.objects.size()) + 1));
    SelectObject(static_cast<int>(g_scene.objects.size()) - 1);
    MarkUnsaved();
}

void AddLight(EditorLightType type) {
    if (static_cast<int>(g_scene.lights.size()) >= 16) {
        g_status = "Light limit reached";
        return;
    }
    g_scene.lights.push_back(MakeDefaultLight(type, static_cast<int>(g_scene.lights.size()) + 1));
    SelectLight(static_cast<int>(g_scene.lights.size()) - 1);
    MarkUnsaved();
}

void DuplicateSelected() {
    if (HasLightSelection()) {
        if (static_cast<int>(g_scene.lights.size()) >= 16) {
            g_status = "Light limit reached";
            return;
        }
        EditorLight copy = g_scene.lights[g_selectedLight];
        copy.name += " Copy";
        g_scene.lights.push_back(copy);
        SelectLight(static_cast<int>(g_scene.lights.size()) - 1);
        MarkUnsaved();
        return;
    }
    if (!HasObjectSelection()) {
        return;
    }
    EditorObject copy = g_scene.objects[g_selected];
    copy.name += " Copy";
    g_scene.objects.push_back(copy);
    SelectObject(static_cast<int>(g_scene.objects.size()) - 1);
    MarkUnsaved();
}

void DeleteSelected() {
    if (HasLightSelection()) {
        g_scene.lights.erase(g_scene.lights.begin() + g_selectedLight);
        if (g_scene.lights.empty()) {
            ClearSelection();
        }
        else {
            SelectLight(std::min(g_selectedLight, static_cast<int>(g_scene.lights.size()) - 1));
        }
        MarkUnsaved();
        return;
    }
    if (!HasObjectSelection()) {
        return;
    }
    g_scene.objects.erase(g_scene.objects.begin() + g_selected);
    ClampSelection();
    MarkUnsaved();
}

void FrameSelected() {
    if (HasLightSelection()) {
        const EditorLight& light = g_scene.lights[g_selectedLight];
        g_scene.camera.target[0] = light.position[0];
        g_scene.camera.target[1] = light.position[1];
        g_scene.camera.target[2] = light.position[2];
        MarkUnsaved();
        g_status = "Framed " + light.name;
        return;
    }
    if (!HasObjectSelection()) {
        return;
    }
    const EditorObject& object = g_scene.objects[g_selected];
    g_scene.camera.target[0] = object.position[0];
    g_scene.camera.target[1] = object.position[1];
    g_scene.camera.target[2] = object.position[2];
    MarkUnsaved();
    g_status = "Framed " + object.name;
}

void DrawMenuBar() {
    if (!ImGui::BeginMainMenuBar()) {
        return;
    }
    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("New", "Ctrl+N")) {
            NewScene();
        }
        if (ImGui::MenuItem("Open...", "Ctrl+O")) {
            OpenScene();
        }
        if (ImGui::MenuItem("Save", "Ctrl+S")) {
            SaveCurrentScene();
        }
        if (ImGui::MenuItem("Save As...", "Ctrl+Shift+S")) {
            SaveSceneAs();
        }
        if (ImGui::MenuItem("Import OBJ...", "Ctrl+I")) {
            ImportObjFromDialog();
        }
        if (ImGui::MenuItem("Export PPM...", "Ctrl+E")) {
            ExportPpm();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Reset Sample Scene")) {
            ResetSampleScene();
        }
        if (ImGui::MenuItem("Exit", "Alt+F4")) {
            EditorRequestClose();
        }
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Edit")) {
        if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, HasSelection())) {
            DuplicateSelected();
        }
        if (ImGui::MenuItem("Delete", "Del", false, HasSelection())) {
            DeleteSelected();
        }
        if (ImGui::MenuItem("Frame Selected", "F", false, HasSelection())) {
            FrameSelected();
        }
        ImGui::EndMenu();
    }
    ImGui::EndMainMenuBar();
}

void DrawHierarchy(const ImVec2& pos, const ImVec2& size) {
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::Begin("Scene", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);

    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float half = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
    if (ImGui::Button("Sphere", ImVec2(half, 0.0f))) {
        AddObject(EditorShapeType::Sphere);
    }
    ImGui::SameLine();
    if (ImGui::Button("Plane", ImVec2(half, 0.0f))) {
        AddObject(EditorShapeType::Plane);
    }
    if (ImGui::Button("Cube", ImVec2(half, 0.0f))) {
        AddObject(EditorShapeType::Cube);
    }
    ImGui::SameLine();
    if (ImGui::Button("Cylinder", ImVec2(half, 0.0f))) {
        AddObject(EditorShapeType::Cylinder);
    }
    if (ImGui::Button("Import OBJ", ImVec2(-1.0f, 0.0f))) {
        ImportObjFromDialog();
    }
    if (ImGui::Button("Point", ImVec2(half, 0.0f))) {
        AddLight(EditorLightType::Point);
    }
    ImGui::SameLine();
    if (ImGui::Button("Spot", ImVec2(half, 0.0f))) {
        AddLight(EditorLightType::Spot);
    }

    ImGui::BeginDisabled(!HasSelection());
    if (ImGui::Button("Duplicate", ImVec2(half, 0.0f))) {
        DuplicateSelected();
    }
    ImGui::SameLine();
    if (ImGui::Button("Delete", ImVec2(half, 0.0f))) {
        DeleteSelected();
    }
    ImGui::EndDisabled();

    ImGui::Separator();
    ImGui::BeginChild("object_list", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
    for (int i = 0; i < static_cast<int>(g_scene.objects.size()); ++i) {
        const EditorObject& object = g_scene.objects[i];
        ImGui::PushID(i);
        const ImVec2 rowMin = ImGui::GetCursorScreenPos();
        const std::string label = "      " + object.name + "   " + ShapeTypeName(object.type);
        if (ImGui::Selectable(label.c_str(), g_selectedLight < 0 && g_selected == i)) {
            SelectObject(i);
            MarkDirty();
        }
        const ImU32 swatch = IM_COL32(
            static_cast<int>(object.color[0] * 255.0f + 0.5f),
            static_cast<int>(object.color[1] * 255.0f + 0.5f),
            static_cast<int>(object.color[2] * 255.0f + 0.5f),
            255);
        ImGui::GetWindowDrawList()->AddRectFilled(
            ImVec2(rowMin.x + 6.0f, rowMin.y + 4.0f),
            ImVec2(rowMin.x + 18.0f, rowMin.y + 16.0f),
            swatch,
            2.0f);
        ImGui::PopID();
    }
    if (!g_scene.lights.empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("Lights");
        for (int i = 0; i < static_cast<int>(g_scene.lights.size()); ++i) {
            const EditorLight& light = g_scene.lights[i];
            ImGui::PushID(1000 + i);
            const ImVec2 rowMin = ImGui::GetCursorScreenPos();
            const std::string label = "      " + light.name + "   " + LightTypeName(light.type);
            if (ImGui::Selectable(label.c_str(), g_selectedLight == i)) {
                SelectLight(i);
                MarkDirty();
            }
            const ImU32 swatch = IM_COL32(
                static_cast<int>(std::min(light.intensity[0], 1.0f) * 255.0f + 0.5f),
                static_cast<int>(std::min(light.intensity[1], 1.0f) * 255.0f + 0.5f),
                static_cast<int>(std::min(light.intensity[2], 1.0f) * 255.0f + 0.5f),
                255);
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(rowMin.x + 6.0f, rowMin.y + 4.0f),
                ImVec2(rowMin.x + 18.0f, rowMin.y + 16.0f),
                swatch,
                2.0f);
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    ImGui::End();
}

void DrawInspector(const ImVec2& pos, const ImVec2& size) {
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::Begin("Inspector", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);

    ClampSelection();
    ImGui::PushID("object");
    if (HasLightSelection()) {
        EditorLight& light = g_scene.lights[g_selectedLight];
        ImGui::SetNextItemOpen(true, ImGuiCond_Once);
        if (ImGui::CollapsingHeader("Light")) {
            char nameBuf[128];
            std::snprintf(nameBuf, sizeof(nameBuf), "%s", light.name.c_str());
            if (ImGui::InputText("Name", nameBuf, sizeof(nameBuf))) {
                light.name = nameBuf;
                MarkUnsaved();
            }
            int type = static_cast<int>(light.type);
            const char* types[] = { "Point", "Spot" };
            if (ImGui::Combo("Type", &type, types, 2)) {
                light.type = static_cast<EditorLightType>(type);
                MarkUnsaved();
            }
            if (ImGui::DragFloat3("Position", light.position, 0.1f)) MarkUnsaved();
            if (ImGui::ColorEdit3("Intensity", light.intensity)) MarkUnsaved();
            if (ImGui::SliderFloat("Falloff", &light.falloff, 0.0f, 0.25f)) MarkUnsaved();
            if (light.type == EditorLightType::Spot) {
                if (ImGui::DragFloat3("Direction", light.direction, 0.05f)) MarkUnsaved();
                if (ImGui::SliderFloat("Inner Cone", &light.inner_angle, 1.0f, 80.0f)) MarkUnsaved();
                if (ImGui::SliderFloat("Outer Cone", &light.outer_angle, 1.0f, 89.0f)) MarkUnsaved();
                if (light.outer_angle < light.inner_angle) {
                    light.outer_angle = light.inner_angle;
                }
            }
        }
    }
    else if (HasObjectSelection()) {
        EditorObject& object = g_scene.objects[g_selected];
        ImGui::SetNextItemOpen(true, ImGuiCond_Once);
        if (ImGui::CollapsingHeader("Object")) {
            char nameBuf[128];
            std::snprintf(nameBuf, sizeof(nameBuf), "%s", object.name.c_str());
            if (ImGui::InputText("Name", nameBuf, sizeof(nameBuf))) {
                object.name = nameBuf;
                MarkUnsaved();
            }

            if (object.type == EditorShapeType::Mesh) {
                ImGui::BeginDisabled();
                ImGui::TextUnformatted("Type");
                ImGui::SameLine();
                ImGui::TextUnformatted("Mesh");
                ImGui::EndDisabled();
                ImGui::Text("Triangles: %d", static_cast<int>(object.triangles.size()));
                if (!object.mesh_source.empty()) {
                    ImGui::TextWrapped("Source: %s", object.mesh_source.c_str());
                }
            }
            else {
                int type = static_cast<int>(object.type);
                const char* types[] = { "Sphere", "Plane", "Cube", "Cylinder" };
                if (ImGui::Combo("Type", &type, types, 4)) {
                    object.type = static_cast<EditorShapeType>(type);
                    MarkUnsaved();
                }
            }
            if (ImGui::DragFloat3("Position", object.position, 0.05f)) MarkUnsaved();
            if (ImGui::DragFloat3("Rotation", object.rotation_deg, 0.5f)) MarkUnsaved();
            if (ImGui::DragFloat3("Scale", object.scale, 0.05f)) MarkUnsaved();
            if (object.type == EditorShapeType::Cylinder) {
                if (ImGui::DragFloat("Min Y", &object.minimum, 0.05f)) MarkUnsaved();
                if (ImGui::DragFloat("Max Y", &object.maximum, 0.05f)) MarkUnsaved();
                if (ImGui::Checkbox("Closed", &object.closed)) MarkUnsaved();
            }
        }

        ImGui::SetNextItemOpen(true, ImGuiCond_Once);
        if (ImGui::CollapsingHeader("Material")) {
            bool materialApplied = false;
            auto MarkCustomMaterial = [&object, &materialApplied]() {
                if (materialApplied) {
                    return;
                }
                object.material_preset = "Custom";
                MarkUnsaved();
            };

            static char materialFilter[64] = "";
            static int materialKind = 0;
            const char* kindFilters[] = {
                "All", "OpenGL", "IOR", "Metal", "Plastic", "Rubber", "Glass", "Gem", "Liquid", "Gas", "Opaque"
            };
            ImGui::PushID("materialPicker");
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::InputTextWithHint("##materialFilter", "Search materials", materialFilter, sizeof(materialFilter));
            SetLabeledControlWidth("Kind");
            ImGui::Combo("Kind", &materialKind, kindFilters, IM_ARRAYSIZE(kindFilters));

            std::vector<int> visible;
            const std::string filter = LowerAscii(materialFilter);
            const std::vector<MaterialPreset>& library = MaterialLibrary();
            visible.reserve(library.size());
            for (int i = 0; i < static_cast<int>(library.size()); ++i) {
                const MaterialPreset& preset = library[i];
                if (!filter.empty() && LowerAscii(preset.name).find(filter) == std::string::npos) {
                    continue;
                }
                if (!MaterialMatchesFilter(preset, materialKind)) {
                    continue;
                }
                visible.push_back(i);
            }

            const char* preview = object.material_preset.empty() ? "Custom" : object.material_preset.c_str();
            SetLabeledControlWidth("Preset");
            if (ImGui::BeginCombo("Preset", preview, ImGuiComboFlags_HeightLarge)) {
                const bool customSelected = object.material_preset.empty() || object.material_preset == "Custom";
                if (ImGui::Selectable("Custom", customSelected)) {
                    object.material_preset = "Custom";
                    MarkUnsaved();
                    ImGui::CloseCurrentPopup();
                }
                if (customSelected) {
                    ImGui::SetItemDefaultFocus();
                }

                for (int presetIndex : visible) {
                    const MaterialPreset& preset = library[presetIndex];
                    ImGui::PushID(presetIndex);
                    const bool selected = object.material_preset == preset.name;
                    if (ImGui::Selectable(preset.name.c_str(), selected)) {
                        ApplyMaterialPreset(object, preset);
                        materialApplied = true;
                        MarkUnsaved();
                        ImGui::CloseCurrentPopup();
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::BeginTooltip();
                        ImGui::Text("%s", MaterialKindName(preset.kind));
                        if (preset.from_phong && preset.from_ior) {
                            ImGui::TextUnformatted("OpenGL Phong + IOR");
                        }
                        else if (preset.from_phong) {
                            ImGui::TextUnformatted("OpenGL / VRML Phong");
                        }
                        else {
                            ImGui::TextUnformatted("Pixel and Poly IOR");
                        }
                        if (preset.ior_max > preset.refractive_index) {
                            ImGui::Text("IOR %.3f - %.3f", preset.refractive_index, preset.ior_max);
                        }
                        else {
                            ImGui::Text("IOR %.3f", preset.refractive_index);
                        }
                        ImGui::EndTooltip();
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            ImGui::SetItemTooltip("Choose a combined OpenGL Phong and IOR material. Applying a preset replaces the current pattern.");
            ImGui::PopID();

            if (ImGui::ColorEdit3("Color", object.color)) MarkCustomMaterial();
            if (ImGui::SliderFloat("Ambient", &object.ambient, 0.0f, 1.0f)) MarkCustomMaterial();
            if (ImGui::SliderFloat("Diffuse", &object.diffuse, 0.0f, 1.0f)) MarkCustomMaterial();
            if (ImGui::SliderFloat("Specular", &object.specular, 0.0f, 1.0f)) MarkCustomMaterial();
            if (ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 500.0f)) MarkCustomMaterial();
            if (ImGui::SliderFloat("Reflective", &object.reflective, 0.0f, 1.0f)) MarkCustomMaterial();
            if (ImGui::SliderFloat("Transparency", &object.transparency, 0.0f, 1.0f)) MarkCustomMaterial();
            if (ImGui::SliderFloat("IOR", &object.refractive_index, 0.05f, 4.50f)) MarkCustomMaterial();
            ImGui::SetItemTooltip("Index of refraction. Metals such as gold and silver can be below 1.");
        }

        ImGui::SetNextItemOpen(true, ImGuiCond_Once);
        if (ImGui::CollapsingHeader("Pattern")) {
            ImGui::PushID("patternControls");
            int pattern = static_cast<int>(object.pattern);
            const char* patterns[] = {
                "None", "Stripe", "Gradient", "Ring", "Checkered",
                "Radial Gradient", "Checkered Stripes", "Test"
            };
            SetLabeledControlWidth("Pattern Type");
            if (ImGui::Combo("Pattern Type", &pattern, patterns, IM_ARRAYSIZE(patterns))) {
                object.pattern = static_cast<EditorPatternType>(pattern);
                MarkUnsaved();
            }
            if (object.pattern != EditorPatternType::None && object.pattern != EditorPatternType::Test) {
                if (ImGui::ColorEdit3("Color B", object.pattern_color)) MarkUnsaved();
                if (object.pattern == EditorPatternType::CheckeredStripes) {
                    if (ImGui::ColorEdit3("Stripe 2 A", object.pattern_color2)) MarkUnsaved();
                    if (ImGui::ColorEdit3("Stripe 2 B", object.pattern_color3)) MarkUnsaved();
                }
                if (ImGui::DragFloat3("Pattern Scale", object.pattern_scale, 0.01f, 0.01f, 20.0f)) MarkUnsaved();
                if (ImGui::DragFloat3("Pattern Rotate", object.pattern_rotation_deg, 0.5f)) MarkUnsaved();
                if (object.pattern == EditorPatternType::Ring || object.pattern == EditorPatternType::RadialGradient) {
                    const char* axes[] = { "XY", "YZ", "XZ" };
                    int axesIndex = object.pattern_axes - 1;
                    if (axesIndex < 0 || axesIndex > 2) {
                        axesIndex = 0;
                    }
                    if (ImGui::Combo("Ring Axes", &axesIndex, axes, 3)) {
                        object.pattern_axes = axesIndex + 1;
                        MarkUnsaved();
                    }
                }
            }
            ImGui::PopID();
        }
    }
    else {
        ImGui::TextDisabled("No object or light selected.");
    }
    ImGui::PopID();

    ImGui::PushID("camera");
    if (ImGui::CollapsingHeader("Camera")) {
        if (ImGui::DragFloat3("Target", g_scene.camera.target, 0.05f)) MarkUnsaved();
        if (ImGui::SliderFloat("Distance", &g_scene.camera.distance, 0.5f, 80.0f)) MarkUnsaved();
        if (ImGui::SliderFloat("FOV", &g_scene.camera.fov_degrees, 20.0f, 120.0f)) MarkUnsaved();
    }
    ImGui::PopID();

    ImGui::PushID("lighting");
    if (ImGui::CollapsingHeader("Lighting")) {
        if (ImGui::ColorEdit3("Ambient", g_scene.ambient)) MarkUnsaved();
        if (ImGui::SliderFloat("Ambient Strength", &g_scene.ambient_strength, 0.0f, 2.0f)) MarkUnsaved();
        if (ImGui::SliderFloat("Gamma", &g_scene.gamma, 1.0f, 3.0f)) MarkUnsaved();
    }
    ImGui::PopID();

    ImGui::PushID("render");
    if (ImGui::CollapsingHeader("Render")) {
        if (ImGui::ColorEdit3("Background", g_scene.background)) MarkUnsaved();
        int resolution[2] = { g_scene.width, g_scene.height };
        if (ImGui::InputInt2("Resolution", resolution)) {
            g_scene.width = std::max(64, std::min(resolution[0], 1920));
            g_scene.height = std::max(64, std::min(resolution[1], 1080));
            MarkUnsaved();
        }
    }
    ImGui::PopID();
    ImGui::End();
}

void PickViewportObject(const ImVec2& imageMin, const ImVec2& imageMax) {
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float width = imageMax.x - imageMin.x;
    const float height = imageMax.y - imageMin.y;
    if (width <= 1.0f || height <= 1.0f || g_texWidth < 1 || g_texHeight < 1) {
        return;
    }

    const float u = (mouse.x - imageMin.x) / width;
    const float v = (mouse.y - imageMin.y) / height;
    int pixelX = static_cast<int>(u * static_cast<float>(g_texWidth));
    int pixelY = static_cast<int>(v * static_cast<float>(g_texHeight));
    pixelX = std::max(0, std::min(pixelX, g_texWidth - 1));
    pixelY = std::max(0, std::min(pixelY, g_texHeight - 1));

    const int picked = RendererPick(g_scene, g_texWidth, g_texHeight, pixelX, pixelY);
    if (picked >= 0) {
        SelectObject(picked);
        g_status = "Selected " + g_scene.objects[g_selected].name;
    }
    else {
        ClearSelection();
        g_status = "No object selected";
    }
    MarkDirty();
}

void HandleViewportInput(const ImVec2& imageMin, const ImVec2& imageMax) {
    ImGuiIO& io = ImGui::GetIO();
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    if (hovered && io.MouseWheel != 0.0f) {
        g_scene.camera.distance *= (io.MouseWheel > 0.0f) ? 0.9f : 1.1f;
        g_scene.camera.distance = std::max(0.4f, std::min(g_scene.camera.distance, 80.0f));
        MarkUnsaved();
    }

    if (ImGui::IsItemActivated() && ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
        !ImGui::IsMouseDown(ImGuiMouseButton_Right) && !ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
        g_viewportPress = true;
        g_viewportMoved = false;
        g_viewportPressPos = io.MousePos;
    }

    if (g_viewportPress && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const float dx = io.MousePos.x - g_viewportPressPos.x;
        const float dy = io.MousePos.y - g_viewportPressPos.y;
        if ((dx * dx + dy * dy) > 16.0f) {
            g_viewportMoved = true;
        }
    }

    const bool orbit = active && g_viewportPress && g_viewportMoved && ImGui::IsMouseDown(ImGuiMouseButton_Left);
    const bool pan = active && (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    g_draggingView = orbit || pan;

    if (orbit && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
        g_scene.camera.yaw -= io.MouseDelta.x * 0.005f;
        g_scene.camera.pitch -= io.MouseDelta.y * 0.005f;
        const float limit = 1.553343f;
        g_scene.camera.pitch = std::max(-limit, std::min(g_scene.camera.pitch, limit));
        MarkUnsaved();
    }
    if (pan && (io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f)) {
        float right[3], up[3], forward[3];
        CameraBasis(g_scene.camera, right, up, forward);
        const float scale = g_scene.camera.distance * 0.0025f;
        for (int i = 0; i < 3; ++i) {
            g_scene.camera.target[i] -= right[i] * io.MouseDelta.x * scale;
            g_scene.camera.target[i] += up[i] * io.MouseDelta.y * scale;
        }
        MarkUnsaved();
    }

    if (g_viewportPress && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        if (!g_viewportMoved && hovered) {
            PickViewportObject(imageMin, imageMax);
        }
        g_viewportPress = false;
        g_viewportMoved = false;
    }

    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
        !ImGui::IsMouseDown(ImGuiMouseButton_Right) &&
        !ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
        if (g_draggingView) {
            g_draggingView = false;
            MarkDirty();
        }
    }
}

void DrawViewport(const ImVec2& pos, const ImVec2& size) {
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.035f, 0.038f, 0.048f, 1.0f));
    ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoScrollbar);

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (g_srv && g_texWidth > 0 && g_texHeight > 0 && avail.x > 1.0f && avail.y > 1.0f) {
        const float imageAspect = static_cast<float>(g_texWidth) / static_cast<float>(g_texHeight);
        const float viewAspect = avail.x / avail.y;
        ImVec2 draw = avail;
        if (viewAspect > imageAspect) {
            draw.x = avail.y * imageAspect;
        }
        else {
            draw.y = avail.x / imageAspect;
        }
        const ImVec2 cursor = ImGui::GetCursorPos();
        ImGui::SetCursorPos(ImVec2(cursor.x + (avail.x - draw.x) * 0.5f, cursor.y + (avail.y - draw.y) * 0.5f));
        ImGui::Image(ImTextureRef(static_cast<ImTextureID>(reinterpret_cast<uintptr_t>(g_srv))), draw);
        const ImVec2 imageMin = ImGui::GetItemRectMin();
        const ImVec2 imageMax = ImGui::GetItemRectMax();
        ImGui::SetCursorScreenPos(imageMin);
        ImGui::InvisibleButton("viewport_input", ImVec2(imageMax.x - imageMin.x, imageMax.y - imageMin.y),
            ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
        HandleViewportInput(imageMin, imageMax);

        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImU32 hintColor = IM_COL32(210, 220, 235, 170);
        const ImU32 badgeColor = IM_COL32(38, 140, 255, 220);
        drawList->AddText(ImVec2(imageMin.x + 10.0f, imageMax.y - 24.0f), hintColor, "Click select   Drag orbit   Right/middle pan   Wheel zoom");
        if (g_previewShown) {
            drawList->AddRectFilled(ImVec2(imageMin.x + 10.0f, imageMin.y + 10.0f), ImVec2(imageMin.x + 78.0f, imageMin.y + 30.0f), badgeColor, 4.0f);
            drawList->AddText(ImVec2(imageMin.x + 18.0f, imageMin.y + 13.0f), IM_COL32(255, 255, 255, 255), "Preview");
        }
    }
    else {
        ImGui::TextUnformatted("Waiting for first render...");
    }
    ImGui::End();
    ImGui::PopStyleColor();
}

void DrawStatusBar(const ImVec2& pos, const ImVec2& size) {
    ImGui::SetNextWindowPos(pos);
    ImGui::SetNextWindowSize(size);
    ImGui::Begin("Status", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar);
    const char* selectedName = "None";
    if (HasLightSelection()) {
        selectedName = g_scene.lights[g_selectedLight].name.c_str();
    }
    else if (HasObjectSelection()) {
        selectedName = g_scene.objects[g_selected].name.c_str();
    }
    ImGui::Text("Objects  %d", static_cast<int>(g_scene.objects.size()));
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::Text("Lights  %d", static_cast<int>(g_scene.lights.size()));
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::Text("Selected  %s", selectedName);
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::Text("Render  %.1f ms", g_lastRenderMs);
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::TextUnformatted(g_previewShown ? "Preview" : "Full");
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    if (g_unsaved) {
        ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.28f, 1.0f), "Unsaved");
    }
    else {
        ImGui::TextDisabled("Saved");
    }
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::TextUnformatted(g_status.c_str());
    ImGui::End();
}
}

bool EditorInit(ID3D11Device* device, ID3D11DeviceContext* context, HWND hwnd) {
    g_device = device;
    g_context = context;
    g_hwnd = hwnd;
    ResetDefaultScene(g_scene);
    SelectObject(3);
    g_unsaved = false;
    if (!RendererInit()) {
        MessageBoxA(hwnd, RendererLastError(), "CUDA init failed", MB_ICONERROR);
        return false;
    }
    g_dirty = true;
    UpdateWindowTitle();
    return true;
}

void EditorShutdown() {
    ReleaseTexture();
    RendererShutdown();
}

void EditorDraw() {
    const bool mouseDown =
        ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
        ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
        ImGui::IsMouseDown(ImGuiMouseButton_Middle);
    if (!mouseDown && g_draggingView) {
        g_draggingView = false;
        MarkDirty();
    }

    UpdateWindowTitle();

    // Rebuild the viewport texture before ImGui records Image() commands.
    // Recreating or releasing the SRV after DrawViewport leaves the DX11
    // backend holding a dangling ID3D11ShaderResourceView during Present.
    if (!g_pendingExportPath.empty()) {
        RenderScene(false);
        if (RendererSavePPM(WideToUtf8(g_pendingExportPath))) {
            g_status = "Exported PPM";
        }
        else {
            g_status = RendererLastError();
        }
        g_pendingExportPath.clear();
    }
    else if (g_dirty) {
        RenderScene(g_draggingView);
    }
    else if (g_previewShown && !g_draggingView) {
        RenderScene(false);
    }

    DrawMenuBar();

    const ImGuiIO& io = ImGui::GetIO();
    const float menu = ImGui::GetFrameHeight();
    const float statusH = 36.0f;
    const float leftW = 272.0f;
    const float rightW = 428.0f;
    const ImVec2 origin(0.0f, menu);
    const ImVec2 work = io.DisplaySize;
    const float bodyH = work.y - menu - statusH;

    DrawHierarchy(origin, ImVec2(leftW, bodyH));
    DrawViewport(ImVec2(origin.x + leftW, origin.y), ImVec2(work.x - leftW - rightW, bodyH));
    DrawInspector(ImVec2(origin.x + work.x - rightW, origin.y), ImVec2(rightW, bodyH));
    DrawStatusBar(ImVec2(origin.x, origin.y + bodyH), ImVec2(work.x, statusH));

    ImGuiIO& ioKeys = ImGui::GetIO();
    const bool typing = ioKeys.WantTextInput;
    if (ioKeys.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_S, false)) {
        if (ioKeys.KeyShift) {
            SaveSceneAs();
        }
        else {
            SaveCurrentScene();
        }
    }
    if (!typing && ioKeys.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_N, false)) {
        NewScene();
    }
    if (!typing && ioKeys.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O, false)) {
        OpenScene();
    }
    if (!typing && ioKeys.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_I, false)) {
        ImportObjFromDialog();
    }
    if (!typing && ioKeys.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_E, false)) {
        ExportPpm();
    }
    if (!typing && ioKeys.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_D, false)) {
        DuplicateSelected();
    }
    if (!typing && ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
        DeleteSelected();
    }
    if (!typing && ImGui::IsKeyPressed(ImGuiKey_F, false)) {
        FrameSelected();
    }
    if (!typing && ImGui::IsKeyPressed(ImGuiKey_Escape, false) && HasSelection()) {
        ClearSelection();
        MarkDirty();
        g_status = "Nothing selected";
    }

    UpdateWindowTitle();
}

bool EditorWantsClose() {
    return g_wantClose;
}

bool EditorRequestClose() {
    if (!ConfirmDiscardChanges()) {
        return false;
    }
    g_wantClose = true;
    return true;
}
