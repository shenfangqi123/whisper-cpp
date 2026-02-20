#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>

typedef int CUresult;
typedef CUresult (WINAPI *PFN_cuInit)(unsigned int);
typedef CUresult (WINAPI *PFN_cuDeviceGetCount)(int *);
typedef CUresult (WINAPI *PFN_cuGetErrorString)(CUresult, const char **);

int main() {
    HMODULE h = LoadLibraryA("nvcuda.dll");
    if (!h) {
        printf("LoadLibrary(nvcuda.dll) failed: %lu\n", GetLastError());
        return 1;
    }

    PFN_cuInit cuInit = (PFN_cuInit)GetProcAddress(h, "cuInit");
    PFN_cuDeviceGetCount cuDeviceGetCount = (PFN_cuDeviceGetCount)GetProcAddress(h, "cuDeviceGetCount");
    PFN_cuGetErrorString cuGetErrorString = (PFN_cuGetErrorString)GetProcAddress(h, "cuGetErrorString");

    if (!cuInit || !cuDeviceGetCount || !cuGetErrorString) {
        printf("GetProcAddress failed: cuInit=%p cuDeviceGetCount=%p cuGetErrorString=%p\n",
               (void*)cuInit, (void*)cuDeviceGetCount, (void*)cuGetErrorString);
        return 2;
    }

    CUresult r = cuInit(0);
    const char *s = NULL;
    cuGetErrorString(r, &s);
    printf("cuInit -> %d (%s)\n", r, s ? s : "null");

    int n = -1;
    CUresult r2 = cuDeviceGetCount(&n);
    const char *s2 = NULL;
    cuGetErrorString(r2, &s2);
    printf("cuDeviceGetCount -> %d (%s), count=%d\n", r2, s2 ? s2 : "null", n);

    return 0;
}
