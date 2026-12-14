#pragma once
#include <condition_variable>

#include "core/move_only_function.hpp"

#include <algorithm>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

class ThreadPool {
   public:
    explicit ThreadPool(unsigned threads = std::max(1U, std::thread::hardware_concurrency())) {
        threads = std::max(1U, threads);
        workers_.reserve(threads);
        for (unsigned i = 0; i < threads; ++i) {
            workers_.emplace_back([this](const std::stop_token& stop) { run(stop); });
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    auto operator=(const ThreadPool&) -> ThreadPool& = delete;
    ThreadPool(ThreadPool&&) = delete;
    auto operator=(ThreadPool&&) -> ThreadPool& = delete;

    ~ThreadPool() {
        for (auto& w : workers_) {
            w.request_stop();
        }
        cv_.notify_all();
    }

    template <typename Fn>
    auto submit(Fn&& fn) -> std::future<std::invoke_result_t<std::decay_t<Fn>>> {
        using R = std::invoke_result_t<std::decay_t<Fn>>;
        std::packaged_task<R()> task{std::forward<Fn>(fn)};
        auto future = task.get_future();
        {
            const std::lock_guard lock{mutex_};
            queue_.emplace_back(std::move(task));
        }
        cv_.notify_one();
        return future;
    }

    auto size() const -> size_t {
        return workers_.size();
    }

   private:
    void run(const std::stop_token& stop) {
        while (true) {
            MoveOnlyFunction<void()> job;
            {
                std::unique_lock lock{mutex_};
                if (!cv_.wait(lock, stop, [this] { return !queue_.empty(); })) {
                    return;  // stop requested and nothing to do
                }
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            job();
        }
    }

    std::mutex mutex_;
    std::condition_variable_any cv_;
    std::deque<MoveOnlyFunction<void()>> queue_;
    std::vector<std::jthread> workers_;  // last member: joined first on destruction, while the rest is alive
};
