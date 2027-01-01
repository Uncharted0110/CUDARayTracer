#include "obj_import.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <fstream>
#include <map>
#include <sstream>
#include <windows.h>

namespace {
struct ObjVertex {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

int ParseFaceIndex(const std::string& token, int vertexCount) {
    if (token.empty()) {
        return 0;
    }
    const std::size_t slash = token.find('/');
    const std::string indexText = (slash == std::string::npos) ? token : token.substr(0, slash);
    if (indexText.empty()) {
        return 0;
    }
    int index = 0;
    try {
        index = std::stoi(indexText);
    }
    catch (...) {
        return 0;
    }
    if (index < 0) {
        index = vertexCount + index + 1;
    }
    return index;
}

bool ValidIndex(int index, int vertexCount) {
    return index >= 1 && index <= vertexCount;
}

MeshTriangle MakeTriangle(const ObjVertex& a, const ObjVertex& b, const ObjVertex& c) {
    MeshTriangle triangle;
    triangle.p1[0] = a.x; triangle.p1[1] = a.y; triangle.p1[2] = a.z;
    triangle.p2[0] = b.x; triangle.p2[1] = b.y; triangle.p2[2] = b.z;
    triangle.p3[0] = c.x; triangle.p3[1] = c.y; triangle.p3[2] = c.z;
    return triangle;
}
}

bool ImportObjFile(const std::string& path, std::vector<ObjMeshGroup>& groups, std::string& error) {
    groups.clear();
    std::ifstream file;
    const int wideSize = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wideSize > 1) {
        std::wstring wide(static_cast<size_t>(wideSize - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide.data(), wideSize);
        file.open(wide);
    }
    else {
        file.open(path);
    }
    if (!file) {
        error = "Could not open OBJ file.";
        return false;
    }

    // Parser layout follows TheRayTracerChallenge/OBJFiles.cpp:
    // vertices are 1-based, faces are fan-triangulated, and g starts a group.
    std::vector<ObjVertex> vertices(1);
    std::map<std::string, ObjMeshGroup> groupMap;
    std::string groupName = "default";
    groupMap[groupName].name = groupName;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::istringstream stream(line);
        if (line[0] == 'v' && line.size() > 1 && (line[1] == ' ' || line[1] == '\t')) {
            stream.ignore(1);
            ObjVertex vertex;
            if (stream >> vertex.x >> vertex.y >> vertex.z) {
                vertices.push_back(vertex);
            }
        }
        else if (line[0] == 'f' && line.size() > 1 && (line[1] == ' ' || line[1] == '\t')) {
            stream.ignore(1);
            std::vector<int> face;
            std::string token;
            const int vertexCount = static_cast<int>(vertices.size()) - 1;
            while (stream >> token) {
                const int index = ParseFaceIndex(token, vertexCount);
                if (ValidIndex(index, vertexCount)) {
                    face.push_back(index);
                }
            }
            if (face.size() >= 3) {
                ObjMeshGroup& group = groupMap[groupName];
                group.name = groupName;
                for (std::size_t i = 1; i + 1 < face.size(); ++i) {
                    group.triangles.push_back(MakeTriangle(
                        vertices[face[0]],
                        vertices[face[i]],
                        vertices[face[i + 1]]));
                }
            }
        }
        else if (line[0] == 'g' && line.size() > 1 && (line[1] == ' ' || line[1] == '\t')) {
            stream.ignore(1);
            std::string part;
            groupName.clear();
            while (stream >> part) {
                if (!groupName.empty()) {
                    groupName += " ";
                }
                groupName += part;
            }
            if (groupName.empty()) {
                groupName = "default";
            }
            if (groupMap.find(groupName) == groupMap.end()) {
                groupMap[groupName].name = groupName;
            }
        }
    }

    for (const auto& entry : groupMap) {
        if (!entry.second.triangles.empty()) {
            groups.push_back(entry.second);
        }
    }

    if (groups.empty()) {
        error = "OBJ file has no triangles.";
        return false;
    }
    return true;
}
