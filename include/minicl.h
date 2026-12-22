#ifndef SAMNPU_MINICL_H
#define SAMNPU_MINICL_H

#include <stddef.h>
#include <stdint.h>

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef intptr_t cl_context_properties;

typedef struct _cl_platform_id*   cl_platform_id;
typedef struct _cl_device_id*     cl_device_id;
typedef struct _cl_context*       cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*           cl_mem;
typedef struct _cl_program*       cl_program;
typedef struct _cl_kernel*        cl_kernel;
typedef struct _cl_event*         cl_event;

#define CL_SUCCESS                      0
#define CL_TRUE                         1
#define CL_FALSE                        0
#define CL_DEVICE_TYPE_GPU              (1 << 2)
#define CL_DEVICE_NAME                  0x102B
#define CL_DEVICE_MAX_COMPUTE_UNITS     0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE   0x1004
#define CL_DEVICE_GLOBAL_MEM_SIZE       0x101F
#define CL_MEM_READ_WRITE               (1 << 0)
#define CL_MEM_WRITE_ONLY               (1 << 1)
#define CL_MEM_READ_ONLY                (1 << 2)
#define CL_MEM_COPY_HOST_PTR            (1 << 5)
#define CL_PROGRAM_BUILD_LOG            0x1183

typedef cl_int (*pfn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (*pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (*pfn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_context (*pfn_clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void(*)(const char*, const void*, size_t, void*), void*, cl_int*);
typedef cl_command_queue (*pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
typedef cl_mem (*pfn_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
typedef cl_program (*pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (*pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void(*)(cl_program, void*), void*);
typedef cl_int (*pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_kernel (*pfn_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (*pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_int (*pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (*pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (*pfn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (*pfn_clFinish)(cl_command_queue);
typedef cl_int (*pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (*pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (*pfn_clReleaseProgram)(cl_program);
typedef cl_int (*pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (*pfn_clReleaseContext)(cl_context);

typedef struct {
    void* handle;
    pfn_clGetPlatformIDs getPlatformIDs;
    pfn_clGetDeviceIDs getDeviceIDs;
    pfn_clGetDeviceInfo getDeviceInfo;
    pfn_clCreateContext createContext;
    pfn_clCreateCommandQueue createCommandQueue;
    pfn_clCreateBuffer createBuffer;
    pfn_clCreateProgramWithSource createProgramWithSource;
    pfn_clBuildProgram buildProgram;
    pfn_clGetProgramBuildInfo getProgramBuildInfo;
    pfn_clCreateKernel createKernel;
    pfn_clSetKernelArg setKernelArg;
    pfn_clEnqueueNDRangeKernel enqueueNDRangeKernel;
    pfn_clEnqueueReadBuffer enqueueReadBuffer;
    pfn_clEnqueueWriteBuffer enqueueWriteBuffer;
    pfn_clFinish finish;
    pfn_clReleaseMemObject releaseMemObject;
    pfn_clReleaseKernel releaseKernel;
    pfn_clReleaseProgram releaseProgram;
    pfn_clReleaseCommandQueue releaseCommandQueue;
    pfn_clReleaseContext releaseContext;
} MiniCL;

#endif
