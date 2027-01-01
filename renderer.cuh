#pragma once

#include "src/scene.h"

#include <string>

bool RendererInit();
void RendererShutdown();
bool RendererRender(const EditorScene& scene, int width, int height, int selectedIndex = -1);
int RendererPick(const EditorScene& scene, int width, int height, int pixelX, int pixelY);
int RendererWidth();
int RendererHeight();
const char* RendererLastError();
bool RendererCopyRGBA(unsigned char* dst, int dst_stride_bytes);
bool RendererSavePPM(const std::string& path);
