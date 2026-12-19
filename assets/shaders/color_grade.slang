shader_type post;
render_mode standard;

uniform float bloom = 0.3;
uniform float bloom_radius = 0.014;
uniform float streak = 0.16;
uniform float aberration = 0.0008;
uniform float vignette = 0.32;
uniform float saturation = 1.12;
uniform float contrast = 1.06;
uniform float tint_amount = 0.28;
uniform vec3 cool_tint = vec3(0.92, 0.97, 1.08);
uniform vec3 warm_tint = vec3(1.08, 0.93, 1.02);

float hash21(float2 p) {
    return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
}

void post_process(inout vec4 color, in Screen s) {
    float aspect = s.size.x / max(s.size.y, 1.0);
    float2 uv = s.uv;
    float2 centered = uv - 0.5;
    float2 ca = centered * aberration * (0.6 + length(centered) * 1.8);
    float r = screen_color(clamp(uv + ca, float2(0.001, 0.001), float2(0.999, 0.999))).r;
    float g = screen_color(clamp(uv, float2(0.001, 0.001), float2(0.999, 0.999))).g;
    float b = screen_color(clamp(uv - ca, float2(0.001, 0.001), float2(0.999, 0.999))).b;
    float3 col = float3(r, g, b);
    float3 bright = max(col - 0.58, float3(0.0));
    float3 glow = float3(0.0);
    const float TAU = 6.2831853;
    for (int i = 0; i < 14; i++) {
        float fi = float(i);
        float ang = fi * 2.399963 + TIME * 0.06;
        float rad = sqrt((fi + 0.5) / 14.0);
        float2 off = float2(cos(ang), sin(ang)) * rad * bloom_radius * float2(1.0 / aspect, 1.0);
        float2 suv = clamp(uv + off, float2(0.001, 0.001), float2(0.999, 0.999));
        float3 tap = screen_color(suv).rgb;
        glow += max(tap - 0.58, float3(0.0));
    }
    glow /= 14.0;
    float3 anamorphic = float3(0.0);
    for (int j = -5; j <= 5; j++) {
        if (j == 0) {
            continue;
        }
        float fj = float(j);
        float2 off = float2(fj * bloom_radius * 0.95 / aspect, 0.0);
        float2 suv = clamp(uv + off, float2(0.001, 0.001), float2(0.999, 0.999));
        float3 tap = screen_color(suv).rgb;
        float w = 1.0 - abs(fj) / 6.0;
        anamorphic += max(tap - 0.62, float3(0.0)) * w * w;
    }
    anamorphic /= 10.0;
    col += glow * bloom * 1.6;
    col += anamorphic * float3(0.35, 0.55, 1.0) * streak * 1.8;
    col += bright * 0.08;
    float2 grainUv = uv * s.size * 0.75 + float2(TIME * 17.0, -TIME * 13.0);
    float grain = (hash21(floor(grainUv)) - 0.5) * 0.012;
    col += float3(grain, grain, grain);
    float lum = dot(col, float3(0.2126, 0.7152, 0.0722));
    col = mix(float3(lum, lum, lum), col, saturation);
    col = (col - 0.5) * contrast + 0.5;
    float3 tintMix = mix(cool_tint, warm_tint, smoothstep(0.2, 0.85, smoothstep(0.0, 1.0, 0.5 + centered.x)));
    col *= mix(float3(1.0), tintMix, tint_amount);
    float2 vuv = (centered * float2(aspect, 1.0));
    float vig = smoothstep(0.3, 1.05, length(vuv * float2(0.72, 1.0)));
    col *= 1.0 - vignette * vig;
    color = float4(saturate(col), 1.0);
}
