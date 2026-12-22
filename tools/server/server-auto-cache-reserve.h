// Private auto-cache writer locking. The lock file is never a checkpoint unit.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// OS-released lock covering one store transaction: parent validation, quota/free-space
// reservation, write, atomic publication and post-write cleanup. Separate processes
// using the same directory serialize writers without stale lock-file deletion races.
class slot_save_store_lock {
#ifdef _WIN32
    HANDLE fd = INVALID_HANDLE_VALUE;
    OVERLAPPED ov = {};
#else
    int fd = -1;
#endif
    bool acquired = false;

public:
    explicit slot_save_store_lock(const std::string & dir) {
        const auto path = std::filesystem::path(dir) / ".llama-auto-cache.lock";
#ifdef _WIN32
        fd = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fd != INVALID_HANDLE_VALUE) {
            acquired = LockFileEx(fd, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov) != 0;
        }
#else
        fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd >= 0) {
            int ret;
            do { ret = flock(fd, LOCK_EX); } while (ret < 0 && errno == EINTR);
            acquired = ret == 0;
        }
#endif
    }

    slot_save_store_lock(const slot_save_store_lock &) = delete;
    slot_save_store_lock & operator=(const slot_save_store_lock &) = delete;
    bool ok() const { return acquired; }

    ~slot_save_store_lock() {
#ifdef _WIN32
        if (fd != INVALID_HANDLE_VALUE) {
            if (acquired) { UnlockFileEx(fd, 0, 1, 0, &ov); }
            CloseHandle(fd);
        }
#else
        if (fd >= 0) {
            if (acquired) { flock(fd, LOCK_UN); }
            close(fd);
        }
#endif
    }
};
