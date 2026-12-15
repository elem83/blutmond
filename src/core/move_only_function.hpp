#pragma once

#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>

template <typename Signature>
class MoveOnlyFunction;

template <>
class MoveOnlyFunction<void()> {
    struct Concept {
        virtual ~Concept() = default;
        virtual void call() = 0;
    };

    template <typename Fn>
    struct Model final : Concept {
        Fn fn;
        explicit Model(Fn&& stored) : fn(std::move(stored)) {}
        void call() override { fn(); }
    };

    std::unique_ptr<Concept> impl_;

   public:
    MoveOnlyFunction() = default;
    MoveOnlyFunction(MoveOnlyFunction&&) noexcept = default;
    auto operator=(MoveOnlyFunction&&) noexcept -> MoveOnlyFunction& = default;
    MoveOnlyFunction(const MoveOnlyFunction&) = delete;
    auto operator=(const MoveOnlyFunction&) -> MoveOnlyFunction& = delete;

    template <typename Fn>
        requires(!std::same_as<std::decay_t<Fn>, MoveOnlyFunction>)
    MoveOnlyFunction(Fn&& fn) : impl_(std::make_unique<Model<std::decay_t<Fn>>>(std::forward<Fn>(fn))) {}

    explicit operator bool() const { return impl_ != nullptr; }

    void operator()() { impl_->call(); }
};
