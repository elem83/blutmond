shader_type spatial;
render_mode standard;

uniform float panel_scale = 0.55;
uniform float seam_width = 0.035;
uniform float emission_power = 0.36;
uniform float roughness_base = 0.58;
uniform float clearcoat_amount = 0.22;
uniform vec3 tone_dark = vec3(0.022, 0.026, 0.04);
uniform vec3 tone_light = vec3(0.07, 0.08, 0.115);
uniform vec3 seam_color = vec3(0.16, 0.55, 0.78);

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
    float3 an = abs(n);
    float2 uv = an.y > 0.55 ? p.xz : (an.x > an.z ? p.zy : p.xy);
    float2 g = uv * panel_scale;
    float2 cell = floor(g);
    float2 fr = frac(g);
    float2 edge = min(fr, 1.0 - fr);
    float seam = 1.0 - smoothstep(0.0, seam_width, min(edge.x, edge.y));
    float2 panelId = cell;
    float h = hash31(float3(panelId, 3.7));
    float noise = fbm(p * 1.35 + float3(0.0, 0.3, 0.0));
    float grain = fbm(p * 5.2);
    float3 base = mix(tone_dark, tone_light, h * 0.45 + noise * 0.4 + grain * 0.15);
    float bevel = smoothstep(0.08, 0.0, min(edge.x, edge.y)) * (1.0 - seam);
    base *= 0.82 + 0.18 * bevel;
    s.albedo = base;
    s.roughness = mix(roughness_base + 0.12, roughness_base - 0.18, seam * 0.5 + noise * 0.25);
    s.metalness = 0.12;
    s.specular_factor = 0.15;
    s.clearcoat = clearcoat_amount * (0.4 + 0.6 * seam);
    s.clearcoat_roughness = 0.2;
    s.normal = n;
    float fres = pow(1.0 - saturate(dot(n, v)), 3.2);
    float pulse = 0.85 + 0.15 * sin(TIME * 0.6 + p.z * 0.35);
    float3 glow = seam_color * seam * 0.55 * emission_power * pulse;
    glow += seam_color * seam * fres * 0.7 * emission_power;
    glow += seam_color * smoothstep(0.72, 0.95, noise) * 0.06 * emission_power;
    s.emission = glow;
    s.alpha = 1.0;
}
