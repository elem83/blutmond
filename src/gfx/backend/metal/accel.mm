#include "gfx/backend/metal/mapping.hpp"
#include "gfx/api/command_encoder.hpp"

#include <algorithm>

namespace gfx {

auto createAccelerationStructure(const Context&, const Buffer&, DeviceSize, DeviceSize, AccelerationStructureType)
    -> AccelerationStructure {
    return {};
}

auto accelerationStructureBuildSizes(const Context&, const AccelerationStructureSizeQuery&) -> AccelerationStructureBuildSizes {
    return {};
}

auto accelerationStructureScratchAlignment(const Context&) -> uint64_t {
    return 16;
}

auto createAccelerationStructureSizePool(const Context& ctx, uint32_t count) -> TimestampPool {
    return createTimestampPool(ctx, count);
}

auto readAccelerationStructureSizes(const TimestampPool& pool, std::span<uint64_t> values) -> bool {
    return readTimestamps(pool, 0, values);
}

auto createTimestampPool(const Context&, uint32_t count) -> TimestampPool {
    TimestampPool pool;
    auto* impl = new backend::metal::MetalTimestampPoolImpl();
    impl->count = count;
    impl->values.assign(count, 0);
    pool.impl = std::shared_ptr<void>(impl, [](void* p) { delete static_cast<backend::metal::MetalTimestampPoolImpl*>(p); });
    return pool;
}

void destroyTimestampPool(const TimestampPool&) {}

auto readTimestamps(const TimestampPool& pool, uint32_t first, std::span<uint64_t> values) -> bool {
    if (!pool.impl) {
        std::fill(values.begin(), values.end(), 0);
        return true;
    }
    auto* impl = static_cast<backend::metal::MetalTimestampPoolImpl*>(pool.impl.get());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = first + i < impl->values.size() ? impl->values[first + i] : 0;
    }
    return true;
}

}  // namespace gfx
