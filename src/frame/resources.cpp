#include "frame/resources.hpp"

#include <algorithm>
#include <cassert>
#include <iomanip>
#include <string>
#include <utility>

namespace frame {
namespace {

auto shapeName(const ResourceShape shape) -> const char* {
    switch (shape) {
        case ResourceShape::PersistentTexture:
            return "texture";
        case ResourceShape::PersistentBuffer:
            return "buffer";
        case ResourceShape::Parity:
            return "parity";
        case ResourceShape::History:
            return "history";
    }
    return "unknown";
}

auto scopeName(const ResourceScope scope) -> const char* {
    return scope == ResourceScope::View ? "view" : "scene";
}

auto isTemporal(const ResourceShape shape) -> bool {
    return shape == ResourceShape::Parity || shape == ResourceShape::History;
}

}  // namespace

FrameResources::FrameResources(const ResourceScope scope) : scope_(scope) {}


void FrameResources::addTexture(const std::string_view key, const rg::TextureDesc& desc,
                                const ResourceSlot& slot, const ResourceState& state, const uint32_t instances) {
    assert(!key.empty() && "FrameResources: empty key");
    assert(instances > 0 && "FrameResources: a persistent entry needs at least one instance");
    for (const auto& existing : entries_) {
        assert(existing->key != key && "FrameResources: duplicate key (use setSlot() to re-bind)");
    }
    auto entry = std::make_unique<Entry>();
    entry->key = std::string{key};
    entry->shape = ResourceShape::PersistentTexture;
    entry->texture = desc;
    entry->instances = instances;
    entry->slots.assign(instances, slot);
    entry->states.assign(instances, state);
    entry->lastTexture.assign(instances, rg::TextureHandle{});
    entries_.push_back(std::move(entry));
}

namespace {

void checkAddressUsage(const rg::BufferDesc& desc, const ResourceSlot& slot) {
    assert((slot.address == 0 || (desc.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0) &&
           "FrameResources: slot has a device address, declare SHADER_DEVICE_ADDRESS in the desc");
}

}  // namespace

void FrameResources::addBuffer(const std::string_view key, const rg::BufferDesc& desc, const ResourceSlot& slot,
                               const ResourceState& state, const uint32_t instances) {
    assert(!key.empty() && "FrameResources: empty key");
    checkAddressUsage(desc, slot);
    assert(instances > 0 && "FrameResources: a persistent entry needs at least one instance");
    for (const auto& existing : entries_) {
        assert(existing->key != key && "FrameResources: duplicate key (use setSlot() to re-bind)");
    }
    auto entry = std::make_unique<Entry>();
    entry->key = std::string{key};
    entry->shape = ResourceShape::PersistentBuffer;
    entry->buffer = desc;
    entry->instances = instances;
    entry->slots.assign(instances, slot);
    entry->states.assign(instances, state);
    entry->lastBuffer.assign(instances, rg::BufferHandle{});
    entries_.push_back(std::move(entry));
}

void FrameResources::addParity(const std::string_view key, const rg::TextureDesc& desc, const ResourceSlot& a,
                               const ResourceSlot& b) {
    assert(!key.empty() && "FrameResources: empty key");
    for (const auto& existing : entries_) {
        assert(existing->key != key && "FrameResources: duplicate key (use setSlot() to re-bind)");
    }
    assert(desc.size.mode == rg::SizeSpec::Mode::Absolute &&
           "FrameResources: a temporal entry needs an absolute size (resolve it before registering)");
    auto entry = std::make_unique<Entry>();
    entry->key = std::string{key};
    entry->shape = ResourceShape::Parity;
    entry->texture = desc;
    entry->instances = 2;
    entry->slots = {a, b};
    entry->temporal = std::make_unique<HistoryTarget>(entry->key, desc, desc.size.resolve({}));
    for (uint32_t i = 0; i < 2; ++i) {
        const ResourceSlot& bound = entry->slots[i];
        entry->temporal->setSlot(i, {.image = bound.image, .view = bound.view,
                                     .sampledSlot = bound.sampledSlot, .storageSlot = bound.storageSlot});
    }
    entries_.push_back(std::move(entry));
}

void FrameResources::addHistory(const std::string_view key, const rg::TextureDesc& desc, const ResourceSlot& a,
                                const ResourceSlot& b) {
    addParity(key, desc, a, b);
    entries_.back()->shape = ResourceShape::History;
}

auto FrameResources::contains(const std::string_view key) const -> bool {
    for (const auto& entry : entries_) {
        if (entry->key == key) {
            return true;
        }
    }
    return false;
}

void FrameResources::addBufferParity(const std::string_view key, const rg::BufferDesc& desc, const ResourceSlot& a,
                                     const ResourceSlot& b) {
    assert(!key.empty() && "FrameResources: empty key");
    checkAddressUsage(desc, a);
    checkAddressUsage(desc, b);
    for (const auto& existing : entries_) {
        assert(existing->key != key && "FrameResources: duplicate key (use setSlot() to re-bind)");
    }
    auto entry = std::make_unique<Entry>();
    entry->key = std::string{key};
    entry->shape = ResourceShape::Parity;
    entry->bufferPair = true;
    entry->buffer = desc;
    entry->instances = 2;
    entry->slots = {a, b};
    entry->states.assign(2, ResourceState{});
    entry->lastBuffer.assign(2, rg::BufferHandle{});
    entries_.push_back(std::move(entry));
}

void FrameResources::setSlot(const std::string_view key, const uint32_t instance, const ResourceSlot& slot) {
    Entry& entry = findEntryMut(key);
    assert(instance < entry.slots.size() && "FrameResources: instance out of range");
    entry.slots[instance] = slot;
    if (isTemporal(entry.shape)) {
        entry.temporal->setSlot(instance, {.image = slot.image, .view = slot.view,
                                           .sampledSlot = slot.sampledSlot, .storageSlot = slot.storageSlot});
    }
}

void FrameResources::remove(const std::string_view key) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if ((*it)->key == key) {
            entries_.erase(it);
            return;
        }
    }
    assert(false && "FrameResources: removing an unknown key");
}


auto FrameResources::texture(GraphBuilder& builder, const std::string_view key) -> rg::TextureHandle {
    Entry& entry = findEntryMut(key);
    assert(entry.shape == ResourceShape::PersistentTexture &&
           "FrameResources: texture() needs a PersistentTexture entry");
    const uint32_t instance = instanceOf(entry);
    const ResourceSlot& slot = entry.slots[instance];
    rg::TextureImport binding;
    binding.view = slot.view;
    binding.sampledSlot = slot.sampledSlot;
    binding.storageSlot = slot.storageSlot;
    const std::string name =
        entry.instances == 1 ? entry.key : entry.key + ".i" + std::to_string(instance);
    const rg::TextureHandle handle =
        builder.importTexture(slot.image, entry.texture, binding, entry.states[instance], name);
    entry.lastTexture[instance] = handle;
    return handle;
}

auto FrameResources::buffer(GraphBuilder& builder, const std::string_view key) -> rg::BufferHandle {
    Entry& entry = findEntryMut(key);
    assert(entry.shape == ResourceShape::PersistentBuffer &&
           "FrameResources: buffer() needs a PersistentBuffer entry");
    const uint32_t instance = instanceOf(entry);
    const std::string name =
        entry.instances == 1 ? entry.key : entry.key + ".i" + std::to_string(instance);
    const rg::BufferHandle handle =
        builder.importBuffer(entry.slots[instance].buffer, entry.buffer, entry.states[instance], name);
    entry.lastBuffer[instance] = handle;
    return handle;
}

auto FrameResources::history(GraphBuilder& builder, const std::string_view key) -> HistoryFrame {
    Entry& entry = findEntryMut(key);
    assert(entry.shape == ResourceShape::History && "FrameResources: history() needs a History entry");
    const HistoryTarget::Frame frame = entry.temporal->declare(builder);
    return {.read = frame.read, .write = frame.write};
}

auto FrameResources::parity(GraphBuilder& builder, const std::string_view key) -> ParityFrame {
    Entry& entry = findEntryMut(key);
    assert(entry.shape == ResourceShape::Parity && "FrameResources: parity() needs a Parity entry");
    const HistoryTarget::Frame frame = entry.temporal->declare(builder);
    return {.read = frame.read, .write = frame.write};
}

auto FrameResources::bufferParity(GraphBuilder& builder, const std::string_view key) -> TemporalBuffers {
    Entry& entry = findEntryMut(key);
    assert(entry.shape == ResourceShape::Parity && entry.bufferPair &&
           "FrameResources: bufferParity() needs a buffer Parity entry");
    const uint32_t write = entry.pairWriteSlot;
    const uint32_t read = write ^ 1U;
    const auto import = [&](const uint32_t index, const char* role) {
        const std::string name = entry.key + role;
        const rg::BufferHandle handle = builder.importBuffer(entry.slots[index].buffer, entry.buffer,
                                                            entry.states[index], name);
        entry.lastBuffer[index] = handle;
        return handle;
    };
    entry.pairRead = import(read, ".read");
    entry.pairWrite = import(write, ".write");
    entry.pairDeclared = true;
    return {.read = entry.pairRead, .write = entry.pairWrite};
}

auto FrameResources::temporalAddress(const std::string_view key, const TemporalRole role) const
    -> VkDeviceAddress {
    const Entry& entry = findEntry(key);
    assert(isTemporal(entry.shape) && "FrameResources: temporalAddress() needs a temporal entry");
    if (entry.bufferPair) {
        const uint32_t index = role == TemporalRole::Read ? entry.pairWriteSlot ^ 1U : entry.pairWriteSlot;
        return entry.slots[index].address;
    }
    return 0;  // texture temporal entries have no device address
}

auto FrameResources::state(const std::string_view key) const -> ResourceState {
    const Entry& entry = findEntry(key);
    if (entry.bufferPair) {
        return entry.states[entry.pairWriteSlot];
    }
    if (isTemporal(entry.shape)) {
        return entry.temporal->state(entry.temporal->writeIndex());
    }
    return entry.states[instanceOf(entry)];
}

auto FrameResources::layout(const std::string_view key, const TemporalRole role) const -> VkImageLayout {
    const Entry& entry = findEntry(key);
    assert(isTemporal(entry.shape) && "FrameResources: layout() needs a temporal entry");
    if (entry.bufferPair) {
        const uint32_t index = role == TemporalRole::Read ? entry.pairWriteSlot ^ 1U : entry.pairWriteSlot;
        return entry.states[index].layout;
    }
    const uint32_t index = role == TemporalRole::Read ? entry.temporal->readIndex() : entry.temporal->writeIndex();
    return entry.temporal->state(index).layout;
}

auto FrameResources::temporalBuffer(const std::string_view key, const TemporalRole role) const -> VkBuffer {
    const Entry& entry = findEntry(key);
    assert(entry.bufferPair && "FrameResources: temporalBuffer() needs a buffer pair entry");
    const uint32_t index = role == TemporalRole::Read ? entry.pairWriteSlot ^ 1U : entry.pairWriteSlot;
    return entry.slots[index].buffer;
}


void FrameResources::commit(const rg::FinalStates& finalStates) {
    for (auto& entryPtr : entries_) {
        Entry& entry = *entryPtr;
        if (entry.bufferPair) {
            // Only a declared frame advances the pair (a skipped pass did not run).
            if (!entry.pairDeclared) {
                continue;
            }
            const uint32_t read = entry.pairWriteSlot ^ 1U;
            const uint32_t write = entry.pairWriteSlot;
            if (const ResourceState* state = rg::findFinalState(finalStates, entry.pairRead.id);
                state != nullptr) {
                entry.states[read] = *state;
            }
            if (const ResourceState* state = rg::findFinalState(finalStates, entry.pairWrite.id);
                state != nullptr) {
                entry.states[write] = *state;
            }
            entry.pairWriteSlot ^= 1U;
            entry.pairDeclared = false;
            continue;
        }
        if (isTemporal(entry.shape)) {
            entry.temporal->commit(finalStates);
            continue;
        }
        for (uint32_t i = 0; i < entry.instances; ++i) {
            // Only the binding kind of the shape populates its vector; the other one stays empty.
            if (i < entry.lastTexture.size() && entry.lastTexture[i]) {
                if (const ResourceState* state = rg::findFinalState(finalStates, entry.lastTexture[i].id);
                    state != nullptr) {
                    entry.states[i] = *state;
                }
                entry.lastTexture[i] = {};
            }
            if (i < entry.lastBuffer.size() && entry.lastBuffer[i]) {
                if (const ResourceState* state = rg::findFinalState(finalStates, entry.lastBuffer[i].id);
                    state != nullptr) {
                    entry.states[i] = *state;
                }
                entry.lastBuffer[i] = {};
            }
        }
    }
}


auto FrameResources::historyValid(const std::string_view key) const -> bool {
    const Entry& entry = findEntry(key);
    assert(entry.shape == ResourceShape::History && "FrameResources: historyValid() needs a History entry");
    return entry.temporal->valid();
}

void FrameResources::invalidate(const std::string_view key) {
    Entry& entry = findEntryMut(key);
    assert(isTemporal(entry.shape) && "FrameResources: invalidate() needs a temporal entry");
    entry.temporal->invalidate();
}

void FrameResources::invalidateAll() {
    for (auto& entryPtr : entries_) {
        Entry& entry = *entryPtr;
        if (entry.bufferPair) {
            entry.pairDeclared = false;
            entry.lastBuffer.assign(2, rg::BufferHandle{});
            entry.pairRead = {};
            entry.pairWrite = {};
            continue;
        }
        if (isTemporal(entry.shape)) {
            entry.temporal->invalidate();
            continue;
        }
        entry.lastTexture.assign(entry.instances, rg::TextureHandle{});
        entry.lastBuffer.assign(entry.instances, rg::BufferHandle{});
    }
}

void FrameResources::flipForTest(const std::string_view key) {
    Entry& entry = findEntryMut(key);
    assert(isTemporal(entry.shape) && "FrameResources: flipForTest() needs a temporal entry");
    entry.temporal->flipForTest();
}

void FrameResources::setValidForTest(const std::string_view key, const bool valid) {
    Entry& entry = findEntryMut(key);
    assert(entry.shape == ResourceShape::History && "FrameResources: setValidForTest() needs a History entry");
    entry.temporal->setValidForTest(valid);
}


void FrameResources::writeOwnership(std::ostream& out) const {
    out << "ownership " << scopeName(scope_) << " entries=" << entries_.size() << "\n";
    if (entries_.empty()) {
        out << "  (none)\n";
        return;
    }
    // Deterministic order: by key, independent of registration order.
    std::vector<const Entry*> sorted;
    sorted.reserve(entries_.size());
    for (const auto& entry : entries_) {
        sorted.push_back(entry.get());
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const Entry* a, const Entry* b) { return a->key < b->key; });
    for (const Entry* entry : sorted) {
        out << "  \"" << entry->key << "\" scope=" << scopeName(scope_) << " ";
        describe(*entry, out);
        out << "\n";
    }
}


auto FrameResources::findEntry(const std::string_view key) const -> const Entry& {
    for (const auto& entry : entries_) {
        if (entry->key == key) {
            return *entry;
        }
    }
    assert(false && "FrameResources: unknown key (registered by the owner before the builder ran?)");
    // Release fallback: keep the process alive with a stable empty entry.
    static const Entry kMissing{};
    return kMissing;
}

auto FrameResources::findEntryMut(const std::string_view key) -> Entry& {
    for (auto& entry : entries_) {
        if (entry->key == key) {
            return *entry;
        }
    }
    assert(false && "FrameResources: unknown key (registered by the owner before the builder ran?)");
    static Entry kMissing{};
    return kMissing;
}

void FrameResources::describe(const Entry& entry, std::ostream& out) {
    out << "shape=" << shapeName(entry.shape) << " ";
    if (entry.bufferPair || entry.shape == ResourceShape::PersistentBuffer) {
        out << "bytes=" << entry.buffer.size << " usage=0x" << std::hex << entry.buffer.usage << std::dec;
        if (entry.instances != 1) {
            out << " instances=" << entry.instances;
        }
        return;
    }
    out << "fmt=" << static_cast<uint32_t>(entry.texture.format) << " size=";
    const rg::SizeSpec& size = entry.texture.size;
    switch (size.mode) {
        case rg::SizeSpec::Mode::Absolute:
            out << "abs(" << size.width << "," << size.height << ")";
            break;
        case rg::SizeSpec::Mode::Relative:
            out << "rel(" << std::fixed << std::setprecision(3) << size.scaleX << "," << size.scaleY << ")"
                << std::defaultfloat << "/" << size.divisor;
            break;
    }
    out << " mips=" << entry.texture.mipLevels << " layers=" << entry.texture.arrayLayers
        << " samples=" << static_cast<uint32_t>(entry.texture.samples) << " usage=0x" << std::hex
        << entry.texture.usage << std::dec;
    // Temporal entries are always a two-slot pair: the shape says so, the count would be noise.
    if (!isTemporal(entry.shape) && entry.instances != 1) {
        out << " instances=" << entry.instances;
    }
}

auto FrameResources::instanceOf(const Entry& entry) const -> uint32_t {
    return entry.instances <= 1 ? 0 : frameSlot_ % entry.instances;
}

}  // namespace frame
