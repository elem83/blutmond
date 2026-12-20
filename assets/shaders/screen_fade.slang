shader_type post;
render_mode standard;

uniform float blur = 0.0;
uniform float fade = 0.0;

void post_process(inout vec4 color, in Screen s) {
    float b = saturate(blur);
    float f = saturate(fade);
    if (b < 0.001 && f < 0.001) {
        color = float4(color.rgb, 1.0);
        return;
    }
    float aspect = s.size.x / max(s.size.y, 1.0);
    float2 uv = s.uv;
    float3 col = color.rgb;
    if (b > 0.001) {
        float radius = 0.11 * b;
        float3 sum = float3(0.0);
        float weightSum = 0.0;
        for (int i = 0; i < 16; i++) {
            float fi = float(i);
            float ang = fi * 2.399963;
            float rad = sqrt((fi + 0.5) / 16.0);
            float2 off = float2(cos(ang) / aspect, sin(ang)) * rad * radius;
            float2 suv = clamp(uv + off, float2(0.001, 0.001), float2(0.999, 0.999));
            float w = 1.0 - (rad * 0.55);
            sum += screen_color(suv).rgb * w;
            weightSum += w;
        }
        float3 blurred = sum / weightSum;
        col = mix(col, blurred, saturate(b * 1.4));
    }
    col = mix(col, float3(0.0), f * f);
    color = float4(saturate(col), 1.0);
}
