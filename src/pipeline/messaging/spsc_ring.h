#pragma once

#include <atomic>
#include <vector>
#include <cstddef>

template <typename T>
class SPSCRingBuffer {
public:
    explicit SPSCRingBuffer(size_t capacity)
        : capacity_(capacity + 1),
          buffer_(capacity + 1),
          head_(0),
          tail_(0) {}

    bool push(const T& item) {
        size_t next_head = (head_.load(std::memory_order_relaxed) + 1) % capacity_;
        if (next_head == tail_.load(std::memory_order_acquire)) {
            return false; // full
        }
        buffer_[head_.load(std::memory_order_relaxed)] = item;
        head_.store(next_head, std::memory_order_release);
        return true;
    }

    bool pop(T& item) {
        size_t current_tail = tail_.load(std::memory_order_relaxed);
        if (current_tail == head_.load(std::memory_order_acquire)) {
            return false; // empty
        }
        item = std::move(buffer_[current_tail]);
        tail_.store((current_tail + 1) % capacity_, std::memory_order_release);
        return true;
    }

    size_t size() const {
        size_t h = head_.load(std::memory_order_acquire);
        size_t t = tail_.load(std::memory_order_acquire);
        if (h >= t) {
            return h - t;
        }
        return capacity_ + h - t;
    }

    size_t capacity() const {
        return capacity_ - 1;
    }

private:
    size_t capacity_;
    std::vector<T> buffer_;
    alignas(64) std::atomic<size_t> head_;
    alignas(64) std::atomic<size_t> tail_;
};
