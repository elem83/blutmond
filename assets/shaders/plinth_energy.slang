shader_type spatial;
render_mode standard;

uniform float flow_speed = 1.2;
uniform float vein_scale = 3.2;
uniform float vein_width = 0.055;
uniform float emission_power = 1.35;
uniform float gloss = 0.68;
uniform vec3 color_a = vec3(0.12, 0.75, 1.0);
uniform vec3 color_b = vec3(1.0, 0.2, 0.68);
uniform vec3 base_color = vec3(0.03, 0.035, 0.055);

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
        p *= 2.05;
        a *= 0.5;
    }
    return n;
}

void surface(inout Surface s, in Fragment f) {
    float3 n = length(f.normal) > 1e-5 ? normalize(f.normal) : float3(0.0, 1.0, 0.0);
    float3 v = length(f.view_dir) > 1e-5 ? normalize(f.view_dir) : float3(0.0, 0.0, 1.0);
    float3 p = f.world_pos * vein_scale;
    float t = TIME * flow_speed;
    float warp = fbm(p * 0.9 + float3(0.0, -t * 0.22, t * 0.16));
    float n1 = fbm(p + float3(warp * 1.6, -t * 0.35, warp * 0.7));
    float n2 = fbm(p * 2.2 - float3(t * 0.22, warp * 1.1, -t * 0.18));
    float ridge = abs(n1 * 1.18 - n2 * 0.92 - 0.13);
    float vein = pow(1.0 - smoothstep(0.0, vein_width, ridge), 2.6);
    float flow = 0.5 + 0.5 * sin(n1 * 7.0 + n2 * 3.6 + t * 1.35);
    float fres = pow(1.0 - saturate(dot(n, v)), 2.8);
    float3 tint = mix(color_a, color_b, saturate(flow * 0.7 + warp * 0.45));
    float3 base = mix(base_color, tint * 0.12, smoothstep(0.2, 0.85, n2));
    s.albedo = mix(base, tint * 0.55, vein * 0.45);
    s.metalness = 0.55;
    s.roughness = mix(0.28, 0.12, vein * 0.7 + gloss * 0.3);
    s.clearcoat = gloss;
    s.clearcoat_roughness = 0.07;
    s.normal = n;
    float pulse = 0.7 + 0.3 * sin(TIME * 1.7 + n1 * 8.0);
    float3 glow = tint * vein * emission_power * pulse;
    glow += tint * fres * (0.22 + vein * 0.55) * emission_power * 0.55;
    glow += tint * flow * 0.035 * emission_power;
    s.emission = glow;
    s.alpha = 1.0;
}
