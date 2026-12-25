// The frame halfway between the last one and this one, from the camera's movement alone
// (depth_warp.rs). Each pixel looks for the point of this frame that passes through it halfway,
// moves by its depth, and shows its colour; at the screen's edges, where this frame no longer
// has it, the last frame's.

struct Params {
    // This frame's unjittered clip space to the last frame's.
    reproject: mat4x4<f32>,
    // The depth's jitter, in its pixels, y down.
    jitter: vec2<f32>,
    depth_size: vec2<f32>,
}

@group(0) @binding(0) var now: texture_2d<f32>;
@group(0) @binding(1) var before: texture_2d<f32>;
// A depth view bound as unfilterable float, as in interpolation.wgsl.
@group(0) @binding(2) var depth: texture_2d<f32>;
@group(0) @binding(3) var linear_clamp: sampler;
@group(0) @binding(4) var<uniform> params: Params;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_warp(@builtin(vertex_index) i: u32) -> Varyings {
    let uv = vec2(f32((i << 1u) & 2u), f32(i & 2u));
    return Varyings(vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

// How far what this frame shows at `uv` was from there in the last frame.
fn motion(uv: vec2<f32>) -> vec2<f32> {
    let texel = clamp(uv * params.depth_size + params.jitter, vec2(0.0), params.depth_size - 1.0);
    let d = textureLoad(depth, vec2<i32>(texel), 0).r;
    let last = params.reproject * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    // Behind the last frame's camera: nowhere on it.
    if last.w <= 0.0 {
        return vec2(0.0);
    }
    return vec2(0.5, -0.5) * last.xy / last.w + 0.5 - uv;
}

fn on_screen(uv: vec2<f32>) -> bool {
    return all(uv >= vec2(0.0)) && all(uv <= vec2(1.0));
}

@fragment
fn fs_warp(in: Varyings) -> @location(0) vec4<f32> {
    // What is here halfway is half its motion away in this frame: each step looks that motion up
    // nearer to it.
    var at = in.uv;
    for (var i = 0; i < 3; i++) {
        at = in.uv - 0.5 * motion(at);
    }
    let last = in.uv + 0.5 * motion(at);
    if !on_screen(at) && on_screen(last) {
        return textureSampleLevel(before, linear_clamp, last, 0.0);
    }
    return textureSampleLevel(now, linear_clamp, at, 0.0);
}
