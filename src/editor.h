#pragma once

struct ID3D11Device;
struct ID3D11DeviceContext;
struct HWND__;
typedef HWND__* HWND;

bool EditorInit(ID3D11Device* device, ID3D11DeviceContext* context, HWND hwnd);
void EditorShutdown();
void EditorDraw();
bool EditorWantsClose();
bool EditorRequestClose();
