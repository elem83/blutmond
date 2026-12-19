shader_type spatial;
render_mode standard;

uniform float flow_speed = 1.15;
uniform float wave_scale = 3.6;
uniform float displacement = 0.065;
uniform float pulse = 0.025;
uniform float roughness_amount = 0.12;
uniform float metal_amount = 0.92;
uniform float emission_power = 0.38;
uniform float clearcoat_amount = 0.9;
uniform float ripple_normal = 0.24;
uniform vec3 tint_a = vec3(0.16, 0.56, 0.95);
uniform vec3 tint_b = vec3(0.92, 0.3, 0.78);
uniform vec3 highlight = vec3(0.78, 0.86, 0.95);

float hash31(float3 p) {
    return frac(sin(dot(p, float3(127.1, 311.7, 74.7))) * 43758.5453);
}

float vnoise(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return lerp(
        lerp(lerp(hash31(i + float3(0.0, 0.0, 0.0)), hash31(i + float3(1.0, 0.0, 0.0)), f.x),
             lerp(hash31(i + float3(0.0, 1.0, 0.0)), hash31(i + float3(1.0, 1.0, 0.0)), f.x), f.y),
        lerp(lerp(hash31(i + float3(0.0, 0.0, 1.0)), hash31(i + float3(1.0, 0.0, 1.0)), f.x),
             lerp(hash31(i + float3(0.0, 1.0, 1.0)), hash31(i + float3(1.0, 1.0, 1.0)), f.x), f.y),
        f.z);
}

float fbm(float3 p) {
    float n = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        n += vnoise(p) * a;
        p *= 2.03;
        a *= 0.5;
    }
    return n;
}

void vertex(inout Vertex v) {
    float3 n = length(v.normal) > 1e-5 ? normalize(v.normal) : float3(0.0, 1.0, 0.0);
    float t = TIME * flow_speed;
    float w1 = sin(v.local_pos.y * wave_scale - t * 1.7 + sin(v.local_pos.x * wave_scale * 0.7 + t) * 1.1);
    float w2 = sin(v.local_pos.x * wave_scale * 1.2 + v.local_pos.z * wave_scale * 0.8 + t * 1.15);
    float w3 = sin(dot(v.local_pos, float3(3.2, 5.1, 4.3)) + t * 2.0);
    float droplet = pow(max(0.0, sin(dot(v.local_pos, float3(8.0, 11.0, 7.0)) - t * 2.6)), 4.0);
    float height = w1 * 0.5 + w2 * 0.32 + w3 * 0.22 + droplet * 0.75;
    float breath = sin(TIME * 2.1 + v.world_pos.y * 4.0) * pulse;
    v.world_pos += n * (height * displacement + breath);
    float3 tangent = normalize(cross(n, float3(0.0, 1.0, 0.0001)));
    float3 bitangent = cross(n, tangent);
    float gx = cos(v.local_pos.x * wave_scale * 1.2 + v.local_pos.z * wave_scale * 0.8 + t * 1.15) * 0.34;
    float gy = cos(v.local_pos.y * wave_scale - t * 1.7 + sin(v.local_pos.x * wave_scale * 0.7 + t) * 1.1) * 0.42;
    v.normal = normalize(n + tangent * gx + bitangent * gy * 0.65);
}

void surface(inout Surface s, in Fragment f) {
    float3 n = length(f.normal) > 1e-5 ? normalize(f.normal) : float3(0.0, 1.0, 0.0);
    float3 v = length(f.view_dir) > 1e-5 ? normalize(f.view_dir) : float3(0.0, 0.0, 1.0);
    float3 p = f.world_pos;
    float t = TIME * flow_speed;
    float warpA = sin(p.y * 4.2 + sin(p.x * 2.8 + t * 0.8) * 1.4 - t * 1.5);
    float warpB = sin(p.x * 5.4 + p.z * 3.6 + t * 1.25 + warpA * 0.8);
    float bands = 0.5 + 0.5 * warpB;
    float stream = pow(saturate(0.5 + 0.5 * sin(p.y * 11.0 + warpA * 2.4 - t * 2.4)), 3.0);
    float fres = pow(1.0 - saturate(dot(n, v)), 2.7);
    float3 flowCol = mix(tint_a, tint_b, smoothstep(0.15, 0.9, bands * 0.65 + 0.35 * (0.5 + 0.5 * warpA)));
    flowCol = mix(flowCol, highlight, saturate(fres * 0.32 + stream * 0.12));
    float3 cellG = p * 3.1;
    float3 cell = floor(cellG);
    float3 fp = frac(cellG) - 0.5;
    float3 off = float3(hash31(cell + float3(1.7, 5.3, 9.1)), hash31(cell + float3(4.1, 2.7, 7.3)), hash31(cell + float3(8.2, 6.4, 3.5))) - 0.5;
    off *= 0.42;
    float d = length(fp - off);
    float seed = hash31(cell + float3(3.3, 8.8, 1.9));
    float dropMask = smoothstep(0.42, 0.68, seed);
    float drop = (1.0 - smoothstep(0.15, 0.23, d)) * dropMask;
    float dropEdge = smoothstep(0.12, 0.18, d) * (1.0 - smoothstep(0.19, 0.27, d)) * dropMask;
    float bandMask = smoothstep(0.24, 0.78, bands);
    s.albedo = mix(flowCol * 0.16, flowCol * 0.72, bandMask);
    s.albedo = mix(s.albedo, float3(0.015, 0.02, 0.03), dropEdge * 0.9);
    s.albedo = mix(s.albedo, highlight * 0.86, drop * 0.85);
    s.metalness = metal_amount;
    s.roughness = mix(roughness_amount * 0.35, roughness_amount * 1.05, bands);
    s.roughness = mix(s.roughness, 0.06, drop);
    s.roughness = mix(s.roughness, 0.35, dropEdge * 0.6);
    s.clearcoat = clearcoat_amount;
    s.clearcoat_roughness = 0.075;
    float3 rippleN = float3(sin(p.y * 4.6 + t * 1.5 + warpA * 2.0), sin(p.x * 4.1 - t * 1.3 + warpB * 2.0), sin(p.z * 3.7 + t * 1.4));
    s.normal = normalize(n + rippleN * ripple_normal * (0.3 + 0.6 * bands));
    float3 glow = mix(tint_a, tint_b, bands) * fres * emission_power * 0.55;
    glow += highlight * stream * emission_power * 0.22;
    glow += mix(tint_a, highlight, drop) * drop * emission_power * 0.75;
    glow += mix(tint_a, tint_b, bands) * bandMask * 0.16 * emission_power;
    s.emission = glow;
    s.alpha = 1.0;
}
