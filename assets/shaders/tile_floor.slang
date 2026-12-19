shader_type spatial;
render_mode standard;

uniform float tile_scale = 0.72;
uniform float seam_width = 0.03;
uniform float emission_power = 0.24;
uniform float roughness_base = 0.3;
uniform float clearcoat_amount = 0.55;
uniform vec3 tone_dark = vec3(0.012, 0.012, 0.02);
uniform vec3 tone_light = vec3(0.03, 0.03, 0.05);
uniform vec3 seam_color = vec3(0.55, 0.58, 0.85);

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

void surface(inout Surface s, in Fragment f) {
    float3 n = length(f.normal) > 1e-5 ? normalize(f.normal) : float3(0.0, 1.0, 0.0);
    float3 v = length(f.view_dir) > 1e-5 ? normalize(f.view_dir) : float3(0.0, 0.0, 1.0);
    float3 p = f.world_pos;
    float2 g = p.xz * tile_scale;
    float2 cell = floor(g);
    float2 fr = frac(g);
    float2 edge = min(fr, 1.0 - fr);
    float seam = 1.0 - smoothstep(0.0, seam_width, min(edge.x, edge.y));
    float h = hash31(float3(cell, 4.3));
    float noise = fbm(float3(p.x * 1.2, 0.0, p.z * 1.2));
    float grain = fbm(p * 4.6);
    float3 base = mix(tone_dark, tone_light, h * 0.42 + noise * 0.36 + grain * 0.16);
    base *= 0.86 + 0.14 * smoothstep(0.07, 0.0, min(edge.x, edge.y));
    s.albedo = base;
    s.roughness = mix(roughness_base + 0.12, roughness_base - 0.12, seam * 0.5 + noise * 0.25);
    s.metalness = 0.18;
    s.specular_factor = 0.25;
    s.clearcoat = clearcoat_amount * (0.45 + 0.55 * seam);
    s.clearcoat_roughness = 0.12;
    s.normal = n;
    float fres = pow(1.0 - saturate(dot(n, v)), 3.0);
    float pulse = 0.86 + 0.14 * sin(TIME * 0.5 + p.z * 0.22);
    float3 glow = seam_color * seam * 0.5 * emission_power * pulse;
    glow += seam_color * seam * fres * 0.65 * emission_power;
    s.emission = glow;
    s.alpha = 1.0;
}
