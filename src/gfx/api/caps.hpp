#pragma once

#include "gfx/api/types.hpp"

#include <cstdint>

namespace gfx {

struct Caps {
    bool samplerAnisotropy = false;
    bool shaderInt64 = false;
    bool geometryShader = false;
    bool independentBlend = false;
    bool shaderDrawParameters = false;
    bool bufferDeviceAddress = false;
    bool shaderBufferInt64Atomics = false;
    bool scalarBlockLayout = false;
    bool runtimeDescriptorArray = false;
    bool descriptorBindingPartiallyBound = false;
    bool descriptorBindingSampledImageUpdateAfterBind = false;
    bool descriptorBindingStorageImageUpdateAfterBind = false;
    bool descriptorBindingStorageBufferUpdateAfterBind = false;
    bool descriptorBindingUpdateUnusedWhilePending = false;
    bool fragmentStoresAndAtomics = false;
    bool shaderSampledImageArrayNonUniformIndexing = false;
    bool shaderStorageImageArrayNonUniformIndexing = false;
    bool shaderStorageBufferArrayNonUniformIndexing = false;
    bool dynamicRendering = false;
    bool synchronization2 = false;
    bool subgroupSizeControl = false;
    bool computeFullSubgroups = false;
    bool shaderDemoteToHelperInvocation = false;
    uint32_t minSubgroupSize = 64;
    uint32_t maxSubgroupSize = 64;
    Stage requiredSubgroupSizeStages = Stage::None;
    bool csmShadow = true;
    bool meshShader = false;
    bool taskShader = false;
    bool rayQuery = false;
    bool accelerationStructure = false;
    bool descriptorBindingAccelerationStructureUpdateAfterBind = false;
    bool shaderImageInt64Atomics = false;
    bool shaderFloat16 = false;
    bool shaderInt8 = false;
    bool shaderInt16 = false;
    bool storageBuffer16BitAccess = false;
    bool vulkanMemoryModel = false;
    bool vulkanMemoryModelDeviceScope = false;
    bool variablePointers = false;
    bool variablePointersStorageBuffer = false;
    bool shaderStorageImageWriteWithoutFormat = false;
    bool shaderStorageImageExtendedFormats = false;
    bool shaderIntegerDotProduct = false;
    bool computeDerivativeGroupLinear = false;
    bool cooperativeMatrix = false;
    bool shaderFloat8 = false;
    bool shaderFloat8CooperativeMatrix = false;
    bool fsr4Supported = false;
};

}

using Caps = gfx::Caps;
