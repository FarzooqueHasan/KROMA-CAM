#pragma once
// Shared by the camera source DLL (runs inside Windows' Frame Server) and kromacam_host.exe.
// A named memory section holds two frame slots; the host writes, the DLL reads.
#include <windows.h>
#include <sddl.h>
#include <vector>
#include <cstring>

#define KROMA_W 960
#define KROMA_H 540
#define KROMA_FRAME_BYTES (KROMA_W * KROMA_H * 4)   // BGRA
#define KROMA_MAGIC 0x4D41524B
#define KROMA_HEADER_BYTES 64
#define KROMA_SECTION_BYTES (KROMA_HEADER_BYTES + 2 * KROMA_FRAME_BYTES)
#define KROMA_SECTION L"Global\\KromaCamFrame"

struct KromaHeader { volatile LONG magic; volatile LONG counter; };

class KromaFrameReader
{
	HANDLE _map = nullptr;
	BYTE* _view = nullptr;
	ULONGLONG _lastTry = 0, _lastChange = 0;
	LONG _lastCounter = 0, _copied = 0;
	std::vector<BYTE> _pixels, _tmp;

	void Open()
	{
		SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, FALSE };
		PSECURITY_DESCRIPTOR sd = nullptr;
		// SYSTEM, LocalService, Administrators: full. Signed-in users: read/write. App packages: read.
		if (ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:(A;;GA;;;SY)(A;;GA;;;LS)(A;;GA;;;BA)(A;;GRGW;;;AU)(A;;GR;;;AC)", SDDL_REVISION_1, &sd, nullptr))
			sa.lpSecurityDescriptor = sd;
		_map = CreateFileMappingW(INVALID_HANDLE_VALUE, &sa, PAGE_READWRITE, 0, KROMA_SECTION_BYTES, KROMA_SECTION);
		if (sd) LocalFree(sd);
		if (!_map) _map = OpenFileMappingW(FILE_MAP_READ, FALSE, KROMA_SECTION);
		if (_map)
		{
			_view = (BYTE*)MapViewOfFile(_map, FILE_MAP_READ, 0, 0, 0);
			if (!_view) { CloseHandle(_map); _map = nullptr; }
		}
	}

public:
	~KromaFrameReader() { if (_view) UnmapViewOfFile(_view); if (_map) CloseHandle(_map); }
	const BYTE* Pixels() const { return _pixels.data(); }

	// true when a fresh-enough frame is available in Pixels()
	bool Read()
	{
		ULONGLONG now = GetTickCount64();
		if (!_view)
		{
			if (_lastTry && now - _lastTry < 1000) return false;
			_lastTry = now;
			Open();
			if (!_view) return false;
		}
		auto* h = (KromaHeader*)_view;
		LONG c = h->counter;
		if (h->magic != KROMA_MAGIC || c == 0) return false;
		if (c != _lastCounter) { _lastCounter = c; _lastChange = now; }
		else if (now - _lastChange > 1500) return false; // writer stopped
		if (c == _copied && !_pixels.empty()) return true;

		_tmp.resize(KROMA_FRAME_BYTES);
		memcpy(_tmp.data(), _view + KROMA_HEADER_BYTES + (size_t)(c & 1) * KROMA_FRAME_BYTES, KROMA_FRAME_BYTES);
		LONG c2 = h->counter;
		if ((ULONG)(c2 - c) >= 2) return !_pixels.empty(); // torn copy: keep previous frame
		_pixels.swap(_tmp);
		_copied = c;
		return true;
	}
};
