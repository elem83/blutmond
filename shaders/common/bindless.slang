#pragma once
[[vk::binding(0, 0)]] Texture2D<float4> tex[16384];
[[vk::binding(1, 0)]] SamplerState smp[64];
