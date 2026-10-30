#pragma once
#include "rl_exceptions.hh"

#include <cstdint>
#include <iostream>
#include <sstream>

// Status message (for debugging/logging)
#define RandLAPACK_CUDA_STATUS(_msg)                                                \
    std::cout << "STATUS: " _msg << std::endl;

// Error message (non-fatal)
#define RandLAPACK_CUDA_ERROR(_msg)                                                \
    std::cerr << "ERROR: " << __FILE__ << ":" << __LINE__ << std::endl  \
        << "" _msg << std::endl;

// The checks below throw RandLAPACK::Error rather than abort: the library may run inside a host
// process (MATLAB, Python) that must survive a device error. A sticky error still poisons the context.

// Throws RandLAPACK::Error with the message _msg.
#define RandLAPACK_CUDA_FATAL_ERROR(_msg)                                          \
{                                                                       \
    std::ostringstream rl_cuda_ss;                                      \
    rl_cuda_ss << "" _msg << " (" << __FILE__ << ":" << __LINE__ << ")"; \
    throw RandLAPACK::Error(rl_cuda_ss.str());                          \
}

// Throws RandLAPACK::Error if the CUDA runtime call _call fails, with _context_msg and CUDA's message.
#define RandLAPACK_CUDA_CHECK(_call, _context_msg)                      \
{                                                                       \
    cudaError_t rl_cuda_ierr = (_call);                                 \
    if (rl_cuda_ierr != cudaSuccess)                                    \
    {                                                                   \
        RandLAPACK_CUDA_FATAL_ERROR(_context_msg << " CUDA error: " << cudaGetErrorString(rl_cuda_ierr)) \
    }                                                                   \
}

// Check for CUDA errors with device synchronization (use sparingly - expensive!)
#define check_cuda_error                                                \
{                                                                       \
    cudaError_t rl_cuda_sync_ierr = cudaDeviceSynchronize();            \
    cudaError_t rl_cuda_last_ierr = cudaGetLastError();                 \
    RandLAPACK_CUDA_CHECK(rl_cuda_sync_ierr != cudaSuccess ? rl_cuda_sync_ierr : rl_cuda_last_ierr, "Device synchronization failed.") \
}

// Check for CUDA errors WITHOUT synchronization (fast check after kernel launches)
// Use this after kernel launches instead of check_cuda_error for better performance
#define check_cuda_error_nosync(_context_msg)                           \
    RandLAPACK_CUDA_CHECK(cudaGetLastError(), _context_msg)
