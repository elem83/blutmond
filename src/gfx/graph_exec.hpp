#pragma once
#include <cstdint>

#include "gfx/api/command_encoder.hpp"
#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/graph.hpp"

#include <memory>

namespace rg {

struct ExecuteResult {
    std::unordered_map<uint32_t, ResourceState> finalStates;
};

class GraphExecutor {
   public:
    GraphExecutor(const Context& ctx, Bindless& bindless);
    ~GraphExecutor();
    void releaseCached();
    GraphExecutor(const GraphExecutor&) = delete;
    auto operator=(const GraphExecutor&) -> GraphExecutor& = delete;
    GraphExecutor(GraphExecutor&&) noexcept;
    auto operator=(GraphExecutor&&) noexcept -> GraphExecutor&;

    void execute(const CompiledGraph& graph, gfx::CommandEncoder& cmd, uint32_t frameSlot, uint64_t frameIndex);

    // `partition` splits the per-slot transient pool: one renderer serving several views passes the
    // view id, so each view reuses its own images instead of evicting another view's.
    auto execute(const CompiledGraph& graph, gfx::CommandEncoder& cmd, uint32_t frameSlot, uint64_t frameIndex,
                 const ImportBindings& imports, const void* runtime, const void* tooling = nullptr,
                 uint32_t partition = 0) -> ExecuteResult;

    void flushRetired();

    void setAliasingEnabled(bool enabled);
    [[nodiscard]] auto aliasingEnabled() const -> bool;

    // Bytes currently owned by cached transients (not counting retired ones).
    [[nodiscard]] auto transientBytes() const -> uint64_t;
    // Resources waiting for their retire delay to expire.
    [[nodiscard]] auto retiredCount() const -> uint32_t;
    // Active alias blocks and their total bytes (0 when aliasing is disabled).
    [[nodiscard]] auto aliasBlocks() const -> uint32_t;
    [[nodiscard]] auto aliasBytes() const -> uint64_t;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rg
