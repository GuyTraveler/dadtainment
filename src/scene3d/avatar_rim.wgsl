// The 3D avatar's look: Bevy's PBR lighting (sun, shadows, fog) on the
// baked vertex colours, plus a player-colour Fresnel rim, drawn in the
// game's finish (params.w; protocol AV3F_*):
// 0 realistic: PBR, a faint rim.
// 1 comic: cel bands, halftone dots in the shadows (black ink outline from
//   the hull).
// 2 low-poly: flat facets (the bake is coarse), matte.
// 3 starlight: see-through, glowing from within, twinkling motes.
// 4 neon: a dark body traced in a strong player-colour edge.
// 5 blocky: flat-shaded blocks.
// The core can be translucent (params.z) with the rim opaque, so an avatar
// seen from behind lets the world ahead show through. Vertex alpha marks
// classes (eyes, glow seams, plates, cloth).
#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::globals,
}

@group(2) @binding(100) var<uniform> rim: vec4<f32>;
// x rim power, y rim strength, z core alpha, w finish
@group(2) @binding(101) var<uniform> params: vec4<f32>;

// The Cartoon's live face (avatar2/life.rs drives it; avatar2/face.rs and
// kit.rs tag the head's vertices: uv.y 1 the canvas, 0.5 no rim; uv_b the
// direction from the head's centre as yaw, pitch in radians). The eyes,
// brows, mouth and cheeks are drawn here, sized to read from the sofa.
struct Face {
    // gaze x, y (eye radii), blink (0..1), widen (0..1)
    eyes: vec4<f32>,
    // happy squint, effort strain, flat upper lid (focus), droop (calm)
    lids: vec4<f32>,
    // smile (-1..1), open (0..1), the opening's share above the line, width
    mouth: vec4<f32>,
    // brow raise (-1..1), brow tilt (inner end up +), teeth (0..1), blush
    brows: vec4<f32>,
    // brow colour rgb, feminine (0/1)
    tone: vec4<f32>,
};
@group(2) @binding(102) var<uniform> face: Face;

// A face part's paint: its colour over the skin, and masks the finishes
// use (ink: dark lines; light: whites, teeth and catch-lights).
struct FacePaint {
    col: vec3<f32>,
    ink: f32,
    light: f32,
    gloss: f32,
};

// Coverage of a signed distance (negative inside) at `px` per pixel.
fn cover(d: f32, px: f32) -> f32 {
    return clamp(0.5 - d / max(px, 1e-5), 0.0, 1.0);
}

fn hump(x: f32) -> f32 {
    return sqrt(max(1.0 - x * x, 0.0));
}

// A band's signed distance: `sx` past its ends (negative within them),
// `v` off its centre line less its half width.
fn box_sd(sx: f32, v: f32) -> f32 {
    return length(max(vec2<f32>(sx, v), vec2<f32>(0.0))) + min(max(sx, v), 0.0);
}

fn segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

fn over(fp: ptr<function, FacePaint>, col: vec3<f32>, a: f32, ink: f32, light: f32, gloss: f32) {
    (*fp).col = mix((*fp).col, col, a);
    (*fp).ink = mix((*fp).ink, ink, a);
    (*fp).light = mix((*fp).light, light, a);
    (*fp).gloss = mix((*fp).gloss, gloss, a);
}

const INK: vec3<f32> = vec3<f32>(0.03, 0.02, 0.025);

fn face_paint(p: vec2<f32>, px: f32, skin: vec3<f32>) -> FacePaint {
    var fp = FacePaint(skin, 0.0, 0.0, 0.0);
    let fem = face.tone.w;
    let s = select(-1.0, 1.0, p.x >= 0.0);
    // Mirrored: x out from the nose.
    let q = vec2<f32>(abs(p.x), p.y);

    // Cheeks: a soft blush under the eyes.
    let ce = length((q - vec2<f32>(0.5, -0.3)) / vec2<f32>(0.12, 0.07));
    let blush = (1.0 - smoothstep(0.25, 1.0, ce)) * face.brows.w * 0.6;
    fp.col = mix(fp.col, vec3<f32>(0.92, 0.3, 0.34), blush);

    // Brows: thick, tapering outward; raised, tilted (inner end up +).
    let raise = face.brows.x;
    let tilt = face.brows.y;
    let bw = 0.155;
    let bx = (q.x - 0.335) / bw;
    let xc = clamp(bx, -1.0, 1.0);
    let yb = 0.25 + 0.075 * raise + 0.028 * (1.0 - xc * xc) * (1.0 + 0.6 * max(raise, 0.0)) - 0.05 * tilt * xc;
    let bt = mix(0.075, 0.052, fem) * (1.05 - 0.3 * (xc + 1.0) * 0.5);
    let bv = abs(q.y - yb) - bt * 0.5;
    let bsd = box_sd((abs(bx) - 1.0) * bw, bv);
    over(&fp, face.tone.rgb, cover(bsd, px), 1.0, 0.0, 0.0);

    // Eyes (in eye radii: x out from the nose, y up).
    let widen = face.eyes.w;
    let R = vec2<f32>(0.15, 0.18) * (1.0 + 0.06 * fem) * (1.0 + 0.14 * widen);
    let E = vec2<f32>(0.33, -0.04 + 0.012 * widen);
    let d = (q - E) / R;
    let apx = px / R.y;
    if (abs(d.x) < 1.6 && abs(d.y) < 1.8) {
        let x = clamp(d.x, -1.0, 1.0);
        let h = hump(x);
        let squint = face.lids.x;
        let strain = face.lids.y;
        let flat = face.lids.z;
        let droop = face.lids.w;
        // The lids' edges: a happy closed arc; a relaxed closed line.
        let arc = -0.38 + 0.82 * h;
        let shut = -0.12 - 0.16 * h;
        var yl = mix(-h, arc, squint);
        var yu = mix(h, arc, smoothstep(0.55, 1.0, squint));
        yu = mix(yu, shut, droop * 0.5);
        yu = min(yu, mix(1.2, 0.3, flat));
        let meet = mix(shut, arc, squint);
        let close = max(face.eyes.z, strain);
        yu = mix(yu, meet, close);
        yl = min(mix(yl, meet, close), yu);
        // The white, shaded under the upper lid.
        let vin = max(max(yl - d.y, d.y - yu), abs(d.x) - 1.0);
        let white = cover(vin, apx);
        let shade = mix(0.6, 0.97, smoothstep(0.0, 0.5, yu - d.y));
        over(&fp, vec3<f32>(0.93, 0.93, 0.95) * shade, white, 0.0, 1.0, 1.0);
        // Iris, pupil and two catch-lights, following the gaze.
        let g = clamp(vec2<f32>(face.eyes.x * s, face.eyes.y), vec2<f32>(-0.4), vec2<f32>(0.4));
        let ri = 0.68 * (1.0 - 0.3 * widen);
        let dg = d - g;
        let iris = cover(length(dg) - ri, apx) * white;
        let irc = mix(vec3<f32>(0.09, 0.05, 0.03), vec3<f32>(0.25, 0.14, 0.07), smoothstep(0.1, -0.7, dg.y / ri));
        over(&fp, irc, iris, 0.6, 0.0, 1.0);
        over(&fp, INK, cover(length(dg) - ri * 0.52, apx) * white, 1.0, 0.0, 1.0);
        let hl = cover(length(dg - vec2<f32>(-0.32 * s, 0.34) * ri) - ri * 0.3, apx) + cover(length(dg - vec2<f32>(0.34 * s, -0.36) * ri) - ri * 0.13, apx);
        over(&fp, vec3<f32>(1.0), min(hl, 1.0) * white, 0.0, 1.0, 1.0);
        // The upper lid's line (the closed eye's curve when shut), thick
        // for the sofa, with a flick at the outer corner.
        let lt = 0.28 * (0.6 + 0.4 * h);
        let lv = abs(d.y - (yu + lt * 0.35)) - lt * 0.5;
        var lid = cover(box_sd(abs(d.x) - 1.04, lv), apx);
        // The lower lid's line while squinting.
        let lo = abs(d.y - (yl - 0.05)) - 0.07;
        lid = max(lid, cover(max(lo, abs(d.x) - 0.9), apx) * squint * (1.0 - close));
        // Lashes (feminine build): two flicks at the outer corner.
        let c0 = vec2<f32>(0.82, mix(0.62, -0.1, close));
        let lash = min(segment(d, c0, c0 + vec2<f32>(0.4, 0.3)), segment(d, c0 - vec2<f32>(0.3, -0.12), c0 + vec2<f32>(0.0, 0.4))) - 0.07;
        lid = max(lid, cover(lash, apx) * fem * (1.0 - strain));
        // Effort: squeezed shut in chevrons, pointing in.
        let chev = min(segment(d, vec2<f32>(-0.75, 0.0), vec2<f32>(0.95, 0.5)), segment(d, vec2<f32>(-0.75, 0.0), vec2<f32>(0.95, -0.5))) - 0.12;
        lid = mix(lid, cover(chev, apx), strain);
        over(&fp, INK, lid, 1.0, 0.0, 0.0);
    }

    // The mouth: a curve that opens (a D-shaped grin, an O, gritted
    // teeth), outlined.
    let smile = face.mouth.x;
    let open = face.mouth.y;
    let up = face.mouth.z;
    let W = 0.21 * max(face.mouth.w, 0.1);
    // (Blocky: higher, on the head's flat front rather than its chin facet.)
    let my = select(-0.52, -0.42, u32(params.w + 0.5) == 5u);
    if (abs(p.x) < W + 0.06 && abs(p.y - my) < 0.28) {
        let xm = p.x / W;
        let xc = clamp(xm, -1.0, 1.0);
        let h = hump(xc);
        let B = my + smile * 0.095 * (xc * xc - 0.4);
        let D = 0.2 * open;
        let U = B + D * up * h;
        let L = B - D * (1.0 - up) * pow(h, 0.75);
        let vy = max(L - p.y, p.y - U);
        let sd = box_sd((abs(xm) - 1.0) * W, vy);
        let inside = cover(sd, px) * smoothstep(0.0, 0.08, open);
        var mc = vec3<f32>(0.24, 0.035, 0.06);
        // The tongue low in it; teeth from the top (all of it: gritted).
        let tongue = cover(length((p - vec2<f32>(0.0, L + 0.01)) / vec2<f32>(W * 0.55, 0.055)) - 1.0, px / 0.055);
        mc = mix(mc, vec3<f32>(0.86, 0.34, 0.38), tongue * (1.0 - face.brows.z));
        let teeth = face.brows.z;
        let tline = U - teeth * (U - L) * 1.02;
        var tw = cover(tline - p.y, px) * smoothstep(0.0, 0.1, teeth);
        // Gritted: the teeth's meeting line.
        tw = tw * (1.0 - cover(abs(p.y - (U + L) * 0.5) - 0.006, px) * smoothstep(0.8, 1.0, teeth));
        mc = mix(mc, vec3<f32>(0.96, 0.95, 0.92), tw);
        over(&fp, mc, inside, 0.0, tw, 0.4);
        // The line: thick, tapering to the corners when closed.
        let lw = mix(0.046, 0.028, smoothstep(0.0, 0.3, open)) * (0.65 + 0.35 * h);
        let lip = mix(vec3<f32>(0.13, 0.025, 0.03), vec3<f32>(0.4, 0.05, 0.1), fem);
        over(&fp, lip, cover(abs(sd) - lw * 0.5, px), 1.0, 0.0, 0.0);
    }
    return fp;
}

fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    let finish = u32(params.w + 0.5);
// Vertex alpha classes (avatar2/kit.rs Paint): < 0.125 eye gloss;
// < 0.375 glow; < 0.625 hard plate; < 0.875 cloth; else skin and plastic.
#ifdef VERTEX_COLORS
    let cls = in.color.a;
#else
    let cls = 1.0;
#endif
    let eye = cls < 0.125;
    let glow = cls >= 0.125 && cls < 0.375;
    pbr_input.material.base_color.a = 1.0;
    // The live face (derivatives first: uniform control flow).
    var tag = 0.0;
    var fp = FacePaint(vec3<f32>(0.0), 0.0, 0.0, 0.0);
    var painted = false;
#ifdef VERTEX_UVS_A
    tag = in.uv.y;
#endif
#ifdef VERTEX_UVS_B
    let fw = fwidth(in.uv_b);
    if (tag > 0.75) {
        fp = face_paint(in.uv_b, max(fw.x, fw.y) * 1.2, pbr_input.material.base_color.rgb);
        pbr_input.material.base_color = vec4<f32>(fp.col, 1.0);
        painted = true;
    }
#endif
    let no_rim = tag > 0.25 && tag < 0.75;
    if (finish == 2u || finish == 5u) {
        // Facets: the triangle's own normal.
        var n = normalize(cross(dpdx(in.world_position.xyz), dpdy(in.world_position.xyz)));
        if (dot(n, pbr_input.V) < 0.0) {
            n = -n;
        }
        pbr_input.N = n;
        pbr_input.world_normal = n;
        pbr_input.material.perceptual_roughness = 0.85;
        pbr_input.material.reflectance = 0.2;
    } else if (eye) {
        pbr_input.material.perceptual_roughness = 0.08;
        pbr_input.material.reflectance = 1.0;
    } else if (cls < 0.625 && !glow) {
        pbr_input.material.perceptual_roughness = 0.3;
        pbr_input.material.metallic = 0.55;
    } else if (cls < 0.875 && !glow) {
        pbr_input.material.perceptual_roughness = 0.88;
        pbr_input.material.reflectance = 0.3;
    }
    if (painted && fp.gloss > 0.5 && finish != 2u && finish != 5u) {
        // The eyes' gloss.
        pbr_input.material.perceptual_roughness = 0.12;
        pbr_input.material.reflectance = 0.8;
    }
    let base = pbr_input.material.base_color.rgb;
    let nv = clamp(dot(pbr_input.N, pbr_input.V), 0.0, 1.0);
    // (No rim on the nose: a small bump's edge would catch a bright ring.)
    let f = pow(1.0 - nv, params.x) * select(1.0, 0.0, no_rim);
    var c = apply_pbr_lighting(pbr_input);
    if (glow) {
        c = vec4<f32>(c.rgb + base * 2.5, c.a);
    }
    var a = mix(params.z, 1.0, smoothstep(0.0, 0.6, f));
    if (finish == 1u && !eye) {
        // Comic: how lit the surface is, in three flat bands; halftone
        // dots (screen space) darken the shadow band.
        let lit = luma(c.rgb) / max(luma(base), 0.02);
        var band = 1.0;
        if (lit < 0.22) {
            band = 0.42;
        } else if (lit < 0.6) {
            band = 0.72;
        }
        var col = base * band * 1.05;
        if (lit < 0.6) {
            let cell = in.position.xy / 5.0;
            let d = length(fract(cell) - vec2<f32>(0.5));
            let r = mix(0.42, 0.12, clamp(lit / 0.6, 0.0, 1.0));
            if (d < r) {
                col = col * 0.55;
            }
        }
        if (painted) {
            // The face's whites and ink stay clean (no dots, no dark band).
            col = mix(col, base * max(band, 0.9), fp.light);
            col = mix(col, base, fp.ink);
        }
        c = vec4<f32>(col, 1.0);
        a = 1.0;
    } else if (finish == 3u) {
        // Starlight: a pale inner glow, brighter at the edges, with motes
        // that twinkle (a few cells of the body's own space at a time).
        let tint = mix(vec3<f32>(0.75, 0.85, 1.0), normalize(rim.rgb + vec3<f32>(0.001)), 0.12);
        var col = tint * (0.35 + 1.4 * f) + c.rgb * 0.15;
        let cellp = floor(in.world_position.xyz * 28.0);
        let h = hash3(cellp);
        let tw = step(0.965, h) * (0.5 + 0.5 * sin(globals.time * 3.0 + h * 40.0));
        col = col + vec3<f32>(1.0, 0.95, 0.85) * tw * 2.0;
        a = clamp(params.z + 0.55 * f + tw, 0.0, 1.0);
        if (painted) {
            // The face in deep blue ink and bright starlight whites.
            col = mix(col, vec3<f32>(0.03, 0.04, 0.12), fp.ink);
            col = mix(col, vec3<f32>(1.2, 1.2, 1.3), fp.light * 0.9);
            a = max(a, max(fp.ink, fp.light));
        }
        c = vec4<f32>(col, 1.0);
    } else if (finish == 4u && !eye && !glow) {
        // Neon: the body itself dark; the edge carries the colour, and
        // the face is drawn in it (lines in the player's neon, whites
        // glowing softly).
        c = vec4<f32>(c.rgb * 0.18, c.a);
        if (painted) {
            c = vec4<f32>(mix(c.rgb, rim.rgb * 0.6, fp.ink), c.a);
            c = vec4<f32>(mix(c.rgb, base * 0.75, fp.light), c.a);
        }
    }
    if (eye || glow) {
        a = 1.0;
    }
    if (finish != 1u && finish != 3u) {
        c = vec4<f32>(c.rgb + rim.rgb * f * params.y, a);
    } else {
        c = vec4<f32>(c.rgb, a);
    }
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr_input, c);
    return out;
}
