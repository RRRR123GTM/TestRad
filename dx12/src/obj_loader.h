#pragma once

#include "bvh.h"

#include <string>
#include <vector>

namespace dx12 {

struct ParsedMeshData {
    std::string name;
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;
    MeshBvhData bvh;
};

bool loadObjFromFile(const std::string& path, ParsedMeshData& out, std::string& outError);
bool parseObjText(const std::string& name, const std::string& objText, ParsedMeshData& out, std::string& outError);
ParsedMeshData createProceduralTorusMesh(float majR = 0.24f, float minR = 0.08f, int segU = 40, int segV = 20);
ParsedMeshData createProceduralTeapotDiamondMesh();

} // namespace dx12
