#pragma once

#include "scene.h"

#include <string>
#include <vector>

struct ObjMeshGroup {
    std::string name;
    std::vector<MeshTriangle> triangles;
};

bool ImportObjFile(const std::string& path, std::vector<ObjMeshGroup>& groups, std::string& error);
