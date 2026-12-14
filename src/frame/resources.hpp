#pragma once
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "frame/frame.hpp"
#include "frame/history.hpp"
#include "gfx/graph.hpp"

#include <volk.h>

namespace frame {

enum class ResourceShape : uint8_t { PersistentTexture, PersistentBuffer, Parity, History };
enum class ResourceScope : uint8_t { View, Scene };

// One physical instance of a named resource: what the owner created and what this frame binds.
struct ResourceSlot {
    const gfx::Image* image = nullptr;
    gfx::ImageView view;
    const gfx::Buffer* buffer = nullptr;
    gfx::DeviceAddress address = 0;
    uint32_t sampledSlot = rg::kInvalidHandle;
    uint32_t storageSlot = rg::kInvalidHandle;
};

struct TemporalFrame {
    rg::TextureHandle read{};
    rg::TextureHandle write{};
};
using HistoryFrame = TemporalFrame;
using ParityFrame = TemporalFrame;

struct TemporalBuffers {
    rg::BufferHandle read{};
    rg::BufferHandle write{};
};

enum class TemporalRole : uint8_t { Read, Write };

class FrameResources {
   public:
    explicit FrameResources(ResourceScope scope);

    [[nodiscard]] auto scope() const -> ResourceScope {
        return scope_;
    }
    [[nodiscard]] auto size() const -> size_t {
        return entries_.size();
    }
    [[nodiscard]] auto empty() const -> bool {
        return entries_.empty();
    }
    [[nodiscard]] auto contains(std::string_view key) const -> bool;

    void addTexture(std::string_view key, const rg::TextureDesc& desc, const ResourceSlot& slot,
                    const ResourceState& state = {}, uint32_t instances = 1);
    void addBuffer(std::string_view key, const rg::BufferDesc& desc, const ResourceSlot& slot,
                   const ResourceState& state = {}, uint32_t instances = 1);
    void addParity(std::string_view key, const rg::TextureDesc& desc, const ResourceSlot& a, const ResourceSlot& b);
    void addHistory(std::string_view key, const rg::TextureDesc& desc, const ResourceSlot& a, const ResourceSlot& b);
    void addBufferParity(std::string_view key, const rg::BufferDesc& desc, const ResourceSlot& a,
                         const ResourceSlot& b);

    // Re-bind one instance (resize / scene swap) without touching the key or the description.
    void setSlot(std::string_view key, uint32_t instance, const ResourceSlot& slot);
    void remove(std::string_view key);

    template <typename Key>
        requires requires { Key::name; }
    void addTexture(Key, const rg::TextureDesc& desc, const ResourceSlot& slot, const ResourceState& state = {},
                    uint32_t instances = 1) {
        addTexture(Key::name, desc, slot, state, instances);
    }
    template <typename Key>
        requires requires { Key::name; }
    void addBuffer(Key, const rg::BufferDesc& desc, const ResourceSlot& slot, const ResourceState& state = {},
                   uint32_t instances = 1) {
        addBuffer(Key::name, desc, slot, state, instances);
    }
    template <typename Key>
        requires requires { Key::name; }
    void addParity(Key, const rg::TextureDesc& desc, const ResourceSlot& a, const ResourceSlot& b) {
        addParity(Key::name, desc, a, b);
    }
    template <typename Key>
        requires requires { Key::name; }
    void addHistory(Key, const rg::TextureDesc& desc, const ResourceSlot& a, const ResourceSlot& b) {
        addHistory(Key::name, desc, a, b);
    }
    template <typename Key>
        requires requires { Key::name; }
    void addBufferParity(Key, const rg::BufferDesc& desc, const ResourceSlot& a, const ResourceSlot& b) {
        addBufferParity(Key::name, desc, a, b);
    }
    template <typename Key>
        requires requires { Key::name; }
    [[nodiscard]] auto temporalAddress(Key, TemporalRole role) const -> gfx::DeviceAddress {
        return temporalAddress(Key::name, role);
    }
    template <typename Key>
        requires requires { Key::name; }
    [[nodiscard]] auto temporalBuffer(Key, TemporalRole role) const -> const gfx::Buffer* {
        return temporalBuffer(Key::name, role);
    }
    template <typename Key>
        requires requires { Key::name; }
    [[nodiscard]] auto layout(Key, TemporalRole role) const -> gfx::ImageState {
        return layout(Key::name, role);
    }
    template <typename Key>
        requires requires { Key::name; }
    [[nodiscard]] auto state(Key) const -> ResourceState {
        return state(Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    [[nodiscard]] auto contains(Key) const -> bool {
        return contains(Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    void remove(Key) {
        remove(Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    void setSlot(Key, uint32_t instance, const ResourceSlot& slot) {
        setSlot(Key::name, instance, slot);
    }
    template <typename Key>
        requires requires { Key::name; }
    [[nodiscard]] auto historyValid(Key) const -> bool {
        return historyValid(Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    void invalidate(Key) {
        invalidate(Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    void setValidForTest(Key, bool valid) {
        setValidForTest(Key::name, valid);
    }
    template <typename Key>
        requires requires { Key::name; }
    void flipForTest(Key) {
        flipForTest(Key::name);
    }

    template <typename Key>
        requires requires { Key::name; }
    auto texture(GraphBuilder& builder, Key) -> rg::TextureHandle {
        return texture(builder, Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    auto buffer(GraphBuilder& builder, Key) -> rg::BufferHandle {
        return buffer(builder, Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    auto history(GraphBuilder& builder, Key) -> HistoryFrame {
        return history(builder, Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    auto parity(GraphBuilder& builder, Key) -> ParityFrame {
        return parity(builder, Key::name);
    }
    template <typename Key>
        requires requires { Key::name; }
    auto bufferParity(GraphBuilder& builder, Key) -> TemporalBuffers {
        return bufferParity(builder, Key::name);
    }

    auto texture(GraphBuilder& builder, std::string_view key) -> rg::TextureHandle;
    auto buffer(GraphBuilder& builder, std::string_view key) -> rg::BufferHandle;
    auto history(GraphBuilder& builder, std::string_view key) -> HistoryFrame;
    auto parity(GraphBuilder& builder, std::string_view key) -> ParityFrame;
    auto bufferParity(GraphBuilder& builder, std::string_view key) -> TemporalBuffers;

    void commit(const rg::FinalStates& states);

    [[nodiscard]] auto historyValid(std::string_view key) const -> bool;
    void invalidate(std::string_view key);
    void invalidateAll();

    [[nodiscard]] auto temporalAddress(std::string_view key, TemporalRole role) const -> gfx::DeviceAddress;
    [[nodiscard]] auto state(std::string_view key) const -> ResourceState;
    [[nodiscard]] auto layout(std::string_view key, TemporalRole role) const -> gfx::ImageState;
    [[nodiscard]] auto temporalBuffer(std::string_view key, TemporalRole role) const -> const gfx::Buffer*;

    // Test hooks: flip roles / set validity without a device or an execute().
    void flipForTest(std::string_view key);
    void setValidForTest(std::string_view key, bool valid);

    // Frame slot used to resolve ring instances (set by the renderer once per frame).
    void setFrameSlot(uint32_t frameSlot) {
        frameSlot_ = frameSlot;
    }
    [[nodiscard]] auto frameSlot() const -> uint32_t {
        return frameSlot_;
    }

    void writeOwnership(std::ostream& out) const;

   private:
    struct Entry {
        std::string key;
        ResourceShape shape = ResourceShape::PersistentTexture;
        rg::TextureDesc texture;
        rg::BufferDesc buffer;
        uint32_t instances = 1;
        std::vector<ResourceSlot> slots;   // Persistent*: `instances`; Parity/History: 2
        std::vector<ResourceState> states;
        std::unique_ptr<HistoryTarget> temporal;  // Parity/History (Parity ignores validity())
        bool bufferPair = false;
        bool pairDeclared = false;
        uint32_t pairWriteSlot = 0;
        rg::BufferHandle pairRead{};
        rg::BufferHandle pairWrite{};
        std::vector<rg::TextureHandle> lastTexture;  // persistent: handle imported this frame
        std::vector<rg::BufferHandle> lastBuffer;
    };

    [[nodiscard]] auto findEntry(std::string_view key) const -> const Entry&;
    auto findEntryMut(std::string_view key) -> Entry&;
    static void describe(const Entry& entry, std::ostream& out);
    [[nodiscard]] auto instanceOf(const Entry& entry) const -> uint32_t;

    ResourceScope scope_;
    std::vector<std::unique_ptr<Entry>> entries_;
    uint32_t frameSlot_ = 0;
};

}  // namespace frame
