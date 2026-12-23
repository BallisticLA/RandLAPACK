#pragma once

#include "rl_exceptions.hh"
#include "rl_status.hh"

#include <blas.hh>

#include <cstdint>
#include <type_traits>
#include <utility>

// Device memory and queue completion over BLAS++ (docs/CONVENTIONS.md, "GPU code"). Neither type
// throws from its destructor: that would end the host process (a MATLAB or Python session), and a
// failed release of one buffer must not keep the others from being released.

#ifdef RandLAPACK_POISON_WORKSPACE
namespace RandLAPACK::test_hooks {
/// Test builds fill new device memory with this byte: all ones by default, which is NaN in floating
/// types and -1 in integers, as rl_memory.hh poisons host memory. A test may set another.
inline int device_poison_byte = 0xFF;
} // namespace RandLAPACK::test_hooks
#endif

namespace RandLAPACK::util {

namespace internal {

// Enqueued on the queue, ahead of the work that uses the memory.
template <typename T>
void poison_device(T* p, int64_t n, blas::Queue& queue) {
#ifdef RandLAPACK_POISON_WORKSPACE
    int byte = RandLAPACK::test_hooks::device_poison_byte;
    if constexpr (std::is_same_v<T, bool>)
        byte = byte != 0;
    blas::device_memset(p, byte, n, queue);
#else
    (void) p;
    (void) n;
    (void) queue;
#endif
}

} // namespace internal

/// n uninitialized elements (poisoned in test builds) of device memory from blas::device_malloc, freed
/// through blas::device_free with errors dropped. The queue must outlive the buffer, and work on the
/// memory must finish before it is freed (see CompletionGuard). Move-only.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(int64_t n, blas::Queue& queue) : queue_(&queue) {
        randlapack_require(n >= 0) << "device buffer size must be nonnegative, got " << n;
        if (n > 0) {
            ptr_ = blas::device_malloc<T>(n, queue);
            try {
                internal::poison_device(ptr_, n, queue);
            } catch (...) {
                release();
                throw;
            }
        }
    }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), queue_(other.queue_) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            queue_ = other.queue_;
        }
        return *this;
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const noexcept { return ptr_; }

    /// Frees the memory now.
    void release() noexcept {
        T* p = std::exchange(ptr_, nullptr);
        if (p == nullptr)
            return;
        try {
            blas::device_free(p, *queue_);
            if (RL_TEST_FAULT("DeviceBuffer.release"))
                throw blas::Error("injected device_free failure");
        } catch (...) {
            // Dropped, as the file comment says.
        }
    }

private:
    T* ptr_ = nullptr;
    blas::Queue* queue_ = nullptr;
};

/// Drains a queue on every exit from the scope that enqueued work on it. Declare it after the device
/// buffers that work uses, so that it runs before they are freed. finish() syncs and throws on a device
/// error; without finish(), as on an exception, the destructor syncs and drops errors.
class CompletionGuard {
public:
    explicit CompletionGuard(blas::Queue& queue) noexcept : queue_(&queue) {}
    ~CompletionGuard() {
        if (queue_ == nullptr)
            return;
        try {
            queue_->sync();
            if (RL_TEST_FAULT("CompletionGuard.sync"))
                throw blas::Error("injected Queue::sync failure");
        } catch (...) {
            // Dropped, as the file comment says.
        }
    }
    CompletionGuard(const CompletionGuard&) = delete;
    CompletionGuard& operator=(const CompletionGuard&) = delete;

    /// Synchronizes the queue once its last work is enqueued; the destructor then does nothing.
    void finish() {
        if (queue_ != nullptr)
            queue_->sync();
        queue_ = nullptr;
    }

private:
    blas::Queue* queue_;
};

} // namespace RandLAPACK::util
