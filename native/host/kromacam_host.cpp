// kromacam_host.exe: registers the "KROMA Camera" virtual camera (Windows 11, MFCreateVirtualCamera)
// and copies raw frames received on stdin (960x540 RGBA) into the shared section read by the camera source DLL.
// stdout: "READY" or "ERROR <reason>". Exits (and removes the camera) when stdin closes.
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfvirtualcamera.h>
#include <wrl/client.h>
#include <cstdio>
#include <vector>
#include "SharedFrame.h"
using Microsoft::WRL::ComPtr;

// must match CLSID_VCam in native/source/dllmain.cpp
static const wchar_t* kClsid = L"{d15ae62d-38d7-4ffc-a274-185bb3be0cfc}";

static HANDLE gMap = nullptr;
static BYTE* gView = nullptr;
static ULONGLONG gLastTry = 0;

static bool ReadExact(HANDLE h, BYTE* buf, DWORD n)
{
	DWORD got = 0;
	while (got < n)
	{
		DWORD r = 0;
		if (!ReadFile(h, buf + got, n - got, &r, nullptr) || r == 0) return false;
		got += r;
	}
	return true;
}

static void TryOpenSection()
{
	ULONGLONG now = GetTickCount64();
	if (gLastTry && now - gLastTry < 250) return;
	gLastTry = now;
	gMap = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, KROMA_SECTION);
	if (!gMap) return; // created by the camera source once an app opens the camera
	gView = (BYTE*)MapViewOfFile(gMap, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0);
	if (!gView) { CloseHandle(gMap); gMap = nullptr; }
}

int wmain()
{
	HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
	CoInitializeEx(nullptr, COINIT_MULTITHREADED);
	HRESULT hr = MFStartup(MF_VERSION);
	if (FAILED(hr)) { printf("ERROR MFStartup 0x%08X\n", (unsigned)hr); fflush(stdout); return 1; }

	ComPtr<IMFVirtualCamera> vcam;
	hr = MFCreateVirtualCamera(MFVirtualCameraType_SoftwareCameraSource, MFVirtualCameraLifetime_Session,
		MFVirtualCameraAccess_CurrentUser, L"KROMA Camera", kClsid, nullptr, 0, &vcam);
	if (FAILED(hr)) { printf("ERROR create-camera 0x%08X (is VCamSampleSource.dll registered, and are you on Windows 11?)\n", (unsigned)hr); fflush(stdout); return 2; }
	hr = vcam->Start(nullptr);
	if (FAILED(hr)) { printf("ERROR start-camera 0x%08X (access denied usually means the DLL is not in a folder readable by LocalService)\n", (unsigned)hr); fflush(stdout); return 3; }
	printf("READY\n"); fflush(stdout);

	std::vector<BYTE> buf(KROMA_FRAME_BYTES);
	while (ReadExact(in, buf.data(), KROMA_FRAME_BYTES))
	{
		if (!gView) TryOpenSection();
		if (!gView) continue; // nobody has opened the camera yet: drop the frame
		auto* h = (KromaHeader*)gView;
		LONG c = h->counter;
		BYTE* dst = gView + KROMA_HEADER_BYTES + (size_t)((c + 1) & 1) * KROMA_FRAME_BYTES;
		const UINT32* s = (const UINT32*)buf.data();
		UINT32* d = (UINT32*)dst;
		for (size_t i = 0; i < (size_t)KROMA_W * KROMA_H; i++) // RGBA -> BGRA, opaque
		{
			UINT32 p = s[i];
			d[i] = 0xFF000000u | ((p & 0xFFu) << 16) | (p & 0xFF00u) | ((p >> 16) & 0xFFu);
		}
		h->magic = KROMA_MAGIC;
		InterlockedExchange(&h->counter, c + 1);
	}

	vcam->Remove();
	vcam.Reset();
	if (gView) UnmapViewOfFile(gView);
	if (gMap) CloseHandle(gMap);
	MFShutdown();
	CoUninitialize();
	return 0;
}
