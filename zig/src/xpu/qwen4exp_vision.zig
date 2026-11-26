//! Flash-Next's image tower on one XPU card (notes/flash-vision-xpu-design.md in the ops notes): the Qwen3-VL ViT from
//! the checkpoint's model.visual.* (attention MXFP8 as stored; the MLP and merger's NVFP4 widened exactly to fp16 as
//! e2m1 x its e4m3 scale, weight_scale_2 applied in f32 after the GEMM), the residual stream in f32, GEMM inputs fp16.
//! Q4_MODE=vision (Q4_VIS_DIR, default /models/runs/vision-ref): each imgN there (tools/fn_ref/vision_ref.py's
//! pixels, grid, positions and taps) through the tower, its rows against the fp32 reference's.
const std = @import("std");
const ze = @import("ze");
const dv = @import("qwen4exp_dev.zig");
const ck = @import("qwen4exp_ck.zig");
const img = @import("xpu_qwen4_kernels");

const gpa = std.heap.page_allocator;
const VD: usize = 1152;
const VI: usize = 4304;
const DEPTH: usize = 27;
const PATCH: usize = 1536;
const OUT: usize = 2560;
const MRG: usize = 4 * VD; // 4,608: a 2 x 2 window of patches
const P = "model.visual.";

const Nv = struct { w: *anyopaque, g: f32 }; // NVFP4 widened to bf16 [n][k], and its weight_scale_2
const Block = struct {
    n1w: *anyopaque, n1b: *anyopaque, n2w: *anyopaque, n2b: *anyopaque,
    qkv: dv.MxW, qkvb: *anyopaque, proj: dv.MxW, projb: *anyopaque,
    fc1: Nv, fc1b: *anyopaque, fc2: Nv, fc2b: *anyopaque,
};
pub const Tower = struct {
    patch_w: *anyopaque, patch_b: *anyopaque, pos: *anyopaque, inv: *anyopaque,
    blocks: [DEPTH]Block,
    mnw: *anyopaque, mnb: *anyopaque, mfc1: Nv, mfc1b: *anyopaque, mfc2: Nv, mfc2b: *anyopaque,
    k_bf: ze.H, k_bfh: ze.H, k_embed: ze.H, k_ln: ze.H, k_rope: ze.H, k_attn: ze.H, k_res: ze.H, k_gelu: ze.H, k_out: ze.H,
    spread: ?*const Spread = null, // TF_FLASH_TOWER_SPREAD (loadSpread): the blocks across cards; null: all on one card
};

/// TF_FLASH_TOWER_SPREAD=1 (off by default; or =a,b,c blocks a card, summing to 27): the tower across PARTS cards
/// instead of one. Part p holds blocks [first[p], first[p + 1]) with its own kernels (its card's module, the same
/// image) and inverse frequencies; the patch embedding and position table go with part 0, the merger with the last.
/// The launches are forward's, in its order, each on the card that holds its weights: the same kernels and per-block
/// math, the same bits. Default 10 / 10 / 7: with the patch embedding on part 0 and the merger on the last, 0.25 /
/// 0.24 / 0.23 GiB a card instead of 0.71 GiB on one.
pub const PARTS: usize = 3;
pub const SPREAD_DEFAULT = [PARTS]usize{ 10, 10, 7 };
pub const Kern = struct {
    k_bf: ze.H, k_bfh: ze.H, k_embed: ze.H, k_ln: ze.H, k_rope: ze.H, k_attn: ze.H, k_res: ze.H, k_gelu: ze.H, k_out: ze.H,
    inv: *anyopaque,
};
pub const Spread = struct {
    devs: [PARTS]*dv.Dev,
    first: [PARTS + 1]usize,
    kern: [PARTS]Kern,
};

/// TF_FLASH_TOWER_SPREAD: unset or "1": SPREAD_DEFAULT (on by default, Nov 26 vram window: rows, logits and ids
/// byte-identical to the one-card tower, the functional set 9 / 9; card 3 frees ~0.48 GiB, the pool +235 pages a card);
/// "0": the tower on one card; "a,b,c": those blocks a part.
pub fn spreadCounts() !?[PARTS]usize {
    const v = std.mem.span(std.c.getenv("TF_FLASH_TOWER_SPREAD") orelse return SPREAD_DEFAULT);
    if (std.mem.eql(u8, v, "0")) return null;
    if (std.mem.eql(u8, v, "1")) return SPREAD_DEFAULT;
    var out: [PARTS]usize = undefined;
    var it = std.mem.splitScalar(u8, v, ',');
    var sum: usize = 0;
    for (&out) |*o| {
        o.* = std.fmt.parseInt(usize, it.next() orelse return error.BadTowerSpread, 10) catch return error.BadTowerSpread;
        if (o.* == 0) return error.BadTowerSpread;
        sum += o.*;
    }
    if (it.next() != null or sum != DEPTH) return error.BadTowerSpread;
    return out;
}

fn bfUp(c: *ck.Ck, d: *dv.Dev, name: []const u8) !*anyopaque {
    errdefer std.debug.print("vision: loading {s} failed\n", .{name});
    const t = try c.get(name);
    if (!std.mem.eql(u8, t.dtype, "BF16")) return error.BadDtype;
    const v = try c.raw(name); // as stored (any rank: the patch embedding's weight is rank 5)
    defer c.gpa.free(v);
    return d.upload(v);
}

fn nm(comptime f: []const u8, args: anytype) ![]u8 {
    return std.fmt.allocPrint(gpa, P ++ f, args);
}

const E2M1 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
fn e4m3(b: u8) f32 {
    const s: f32 = if (b & 0x80 != 0) -1 else 1;
    const e: i32 = (b >> 3) & 15;
    const m: f32 = @floatFromInt(b & 7);
    if (e == 0) return s * m / 8.0 * 0x1p-6;
    return s * (1.0 + m / 8.0) * std.math.ldexp(@as(f32, 1.0), e - 7);
}

/// NVFP4 [n][k] (codes [n][k/2] low nibble first, e4m3 scales [n][ceil(k/16)], a global f32) as fp16 e2m1 x scale
/// (at most 6 significant bits within fp16's range: exact, checked), the global kept for after the GEMM.
fn nvUp(c: *ck.Ck, d: *dv.Dev, base: []const u8, n: usize, k: usize) !Nv {
    errdefer std.debug.print("vision: loading {s} (NVFP4 {d} x {d}) failed\n", .{ base, n, k });
    const wn = try std.fmt.allocPrint(gpa, "{s}.weight", .{base});
    const sn = try std.fmt.allocPrint(gpa, "{s}.weight_scale", .{base});
    const gn = try std.fmt.allocPrint(gpa, "{s}.weight_scale_2", .{base});
    const codes = try c.raw(wn);
    defer c.gpa.free(codes);
    const sc = try c.raw(sn);
    defer c.gpa.free(sc);
    const g4 = try c.raw(gn); // a rank-0 F32: its 4 bytes
    defer c.gpa.free(g4);
    if (g4.len != 4) return error.BadShape;
    const g = [1]f32{@bitCast(std.mem.readInt(u32, g4[0..4], .little))};
    const kc = (k + 15) / 16;
    if (codes.len != n * k / 2 or sc.len != n * kc) return error.BadShape;
    const out = try gpa.alloc(u16, n * k);
    defer gpa.free(out);
    for (0..n) |i| for (0..k) |j| {
        const b = codes[i * (k / 2) + j / 2];
        const q = E2M1[if (j % 2 == 0) b & 15 else b >> 4];
        const v = q * e4m3(sc[i * kc + j / 16]);
        const h: f16 = @floatCast(v);
        if (@as(f32, h) != v) return error.NotExactInFp16;
        out[i * k + j] = @bitCast(h);
    };
    return .{ .w = try d.upload(std.mem.sliceAsBytes(out)), .g = g[0] };
}

fn mxUp(c: *ck.Ck, d: *dv.Dev, name: []const u8, n: usize, k: usize) !dv.MxW {
    errdefer std.debug.print("vision: loading {s} (MXFP8 {d} x {d}) failed\n", .{ name, n, k });
    const m = try c.mxRaw(name, n, k);
    defer c.gpa.free(m.v);
    defer c.gpa.free(m.s);
    return .{ .v = try d.upload(m.v), .s = try d.upload(m.s) };
}

pub fn load(c: *ck.Ck, d: *dv.Dev) !Tower {
    var t: Tower = undefined;
    t.patch_w = try bfUp(c, d, P ++ "patch_embed.proj.weight"); // [1152][3][2][16][16]: the patch row's (C, T, y, x) order
    t.patch_b = try bfUp(c, d, P ++ "patch_embed.proj.bias");
    t.pos = try bfUp(c, d, P ++ "pos_embed.weight");
    var inv: [18]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * i)) / 36.0));
    t.inv = try d.upload(std.mem.sliceAsBytes(&inv));
    for (0..DEPTH) |b| try loadBlock(c, d, &t.blocks[b], b);
    try loadMerger(c, d, &t);
    t.spread = null;
    const m = try d.module(img.vision[0..]);
    t.k_bf = try d.kernel(m, "vis_to_bf16", 256);
    t.k_bfh = try d.kernel(m, "vis_bf_to_h", 256);
    {
        // the patch embedding's weights as fp16 on the card (from its bf16)
        const wb = t.patch_w;
        t.patch_w = try d.alloc(VD * PATCH * 2);
        try d.launch(t.k_bfh, g1(VD * PATCH), .{ wb, t.patch_w, @as(i32, @intCast(VD * PATCH)) });
        try d.sync();
        d.g.free(wb);
    }
    t.k_embed = try d.kernel(m, "vis_embed", 256);
    t.k_ln = try d.kernel(m, "vis_ln", 256);
    t.k_rope = try d.kernel(m, "vis_qkv_rope", 128); // a lane a dim: 72 of 128 (64 left dims 64-71 unset)
    t.k_attn = try d.kernel(m, "vis_attn", 16);
    t.k_res = try d.kernel(m, "vis_bias_res", 256);
    t.k_gelu = try d.kernel(m, "vis_bias_gelu", 256);
    t.k_out = try d.kernel(m, "vis_bias_out", 256);
    return t;
}

fn loadBlock(c: *ck.Ck, d: *dv.Dev, B: *Block, b: usize) !void {
    B.n1w = try bfUp(c, d, try nm("blocks.{d}.norm1.weight", .{b}));
    B.n1b = try bfUp(c, d, try nm("blocks.{d}.norm1.bias", .{b}));
    B.n2w = try bfUp(c, d, try nm("blocks.{d}.norm2.weight", .{b}));
    B.n2b = try bfUp(c, d, try nm("blocks.{d}.norm2.bias", .{b}));
    B.qkv = try mxUp(c, d, try nm("blocks.{d}.attn.qkv.weight", .{b}), 3 * VD, VD);
    B.qkvb = try bfUp(c, d, try nm("blocks.{d}.attn.qkv.bias", .{b}));
    B.proj = try mxUp(c, d, try nm("blocks.{d}.attn.proj.weight", .{b}), VD, VD);
    B.projb = try bfUp(c, d, try nm("blocks.{d}.attn.proj.bias", .{b}));
    B.fc1 = try nvUp(c, d, try nm("blocks.{d}.mlp.linear_fc1", .{b}), VI, VD);
    B.fc1b = try bfUp(c, d, try nm("blocks.{d}.mlp.linear_fc1.bias", .{b}));
    B.fc2 = try nvUp(c, d, try nm("blocks.{d}.mlp.linear_fc2", .{b}), VD, VI);
    B.fc2b = try bfUp(c, d, try nm("blocks.{d}.mlp.linear_fc2.bias", .{b}));
}

fn loadMerger(c: *ck.Ck, d: *dv.Dev, t: *Tower) !void {
    t.mnw = try bfUp(c, d, P ++ "merger.norm.weight");
    t.mnb = try bfUp(c, d, P ++ "merger.norm.bias");
    t.mfc1 = try nvUp(c, d, P ++ "merger.linear_fc1", MRG, MRG);
    t.mfc1b = try bfUp(c, d, P ++ "merger.linear_fc1.bias");
    t.mfc2 = try nvUp(c, d, P ++ "merger.linear_fc2", OUT, MRG);
    t.mfc2b = try bfUp(c, d, P ++ "merger.linear_fc2.bias");
}

/// A card's tower kernels (its own module of the vision image) and inverse frequencies, as load makes them.
fn kernels(d: *dv.Dev) !Kern {
    var inv: [18]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * i)) / 36.0));
    const m = try d.module(img.vision[0..]);
    return .{
        .k_bf = try d.kernel(m, "vis_to_bf16", 256),
        .k_bfh = try d.kernel(m, "vis_bf_to_h", 256),
        .k_embed = try d.kernel(m, "vis_embed", 256),
        .k_ln = try d.kernel(m, "vis_ln", 256),
        .k_rope = try d.kernel(m, "vis_qkv_rope", 128),
        .k_attn = try d.kernel(m, "vis_attn", 16),
        .k_res = try d.kernel(m, "vis_bias_res", 256),
        .k_gelu = try d.kernel(m, "vis_bias_gelu", 256),
        .k_out = try d.kernel(m, "vis_bias_out", 256),
        .inv = try d.upload(std.mem.sliceAsBytes(&inv)),
    };
}

/// TF_FLASH_TOWER_SPREAD: the tower over devs (part p's blocks per counts, the patch embedding and position table on
/// part 0, the merger on the last), each part's weights read and widened exactly as load does on one card.
pub fn loadSpread(c: *ck.Ck, devs: [PARTS]*dv.Dev, counts: [PARTS]usize) !Tower {
    const s = try gpa.create(Spread);
    s.devs = devs;
    s.first[0] = 0;
    for (0..PARTS) |p| s.first[p + 1] = s.first[p] + counts[p];
    if (s.first[PARTS] != DEPTH) return error.BadTowerSpread;
    for (0..PARTS) |p| s.kern[p] = try kernels(devs[p]);
    var t: Tower = undefined;
    const d0 = devs[0];
    t.patch_w = try bfUp(c, d0, P ++ "patch_embed.proj.weight");
    t.patch_b = try bfUp(c, d0, P ++ "patch_embed.proj.bias");
    t.pos = try bfUp(c, d0, P ++ "pos_embed.weight");
    {
        const wb = t.patch_w;
        t.patch_w = try d0.alloc(VD * PATCH * 2);
        try d0.launch(s.kern[0].k_bfh, g1(VD * PATCH), .{ wb, t.patch_w, @as(i32, @intCast(VD * PATCH)) });
        try d0.sync();
        d0.g.free(wb);
    }
    for (0..PARTS) |p| for (s.first[p]..s.first[p + 1]) |b| try loadBlock(c, devs[p], &t.blocks[b], b);
    try loadMerger(c, devs[PARTS - 1], &t);
    // the tower's own handles: the last part's (spread towers run forwardSpread, which reads s.kern)
    const kl = s.kern[PARTS - 1];
    t.inv = kl.inv;
    inline for (.{ "k_bf", "k_bfh", "k_embed", "k_ln", "k_rope", "k_attn", "k_res", "k_gelu", "k_out" }) |f| @field(t, f) = @field(kl, f);
    t.spread = s;
    return t;
}

fn g1(n: usize) ze.GroupCount {
    return .{ .x = @intCast((n + 255) / 256) };
}

/// One image: pixels f32 [n][1536], its patches' rotary positions (h, w) and 4 position-table taps, to the merged
/// rows f32 [n / 4][2560] in `rows` (device).
/// `stop` (debug, Q4_VIS_STOP): 1 the rows before block 0, 2 after it, 3 after the last, copied to `rows` ([n][1152]).
pub fn forward(t: *const Tower, d: *dv.Dev, pixels: *anyopaque, pos: *anyopaque, taps: *anyopaque, tapw: *anyopaque, n: usize, rows: *anyopaque, stop: u8) !void {
    // every GEMM runs over 2n rows: its input as fp16 hi rows then lo rows (vision.cl put2), its consumers add the halves
    dv.ran("vis_split");
    const pb = try d.alloc(2 * n * PATCH * 2);
    const y = try d.alloc(2 * n * VI * 4); // the widest GEMM output (fc1)
    const x = try d.alloc(n * VD * 4); // the residual stream
    const xb = try d.alloc(2 * n * VI * 2); // GEMM inputs (fp16 pairs): normed, attention out, the MLP's activation
    const q = try d.alloc(n * VD * 4);
    const k = try d.alloc(n * VD * 4);
    const v = try d.alloc(n * VD * 4);
    const ni: i32 = @intCast(n);
    try d.launch(t.k_bf, g1(n * PATCH), .{ pixels, pb, @as(i32, @intCast(n * PATCH)) });
    try dv.gemmF16(d, pb, t.patch_w, y, 2 * n, VD, PATCH, 0, VD);
    try d.launch(t.k_embed, .{ .x = @intCast(n) }, .{ y, t.patch_b, t.pos, taps, tapw, x });
    const scale: f32 = 1.0 / @sqrt(72.0);
    if (stop == 1) return stopAt(d, x, rows, n);
    for (t.blocks, 0..) |B, bi| {
        try d.launch(t.k_ln, .{ .x = @intCast(n) }, .{ x, B.n1w, B.n1b, xb, @as(i32, VD) });
        try dv.gemmMx(d, xb, B.qkv, y, 2 * n, 3 * VD, VD, 0, 3 * VD, true);
        try d.launch(t.k_rope, .{ .x = @intCast(n), .y = 16 }, .{ y, B.qkvb, pos, t.inv, q, k, v, ni });
        try d.launch(t.k_attn, .{ .x = @intCast(n), .y = 16 }, .{ q, k, v, xb, ni, scale });
        try dv.gemmMx(d, xb, B.proj, y, 2 * n, VD, VD, 0, VD, true);
        try d.launch(t.k_res, g1(n * VD), .{ y, B.projb, @as(f32, 1.0), x, @as(i32, VD), @as(i32, @intCast(n * VD)) });
        try d.launch(t.k_ln, .{ .x = @intCast(n) }, .{ x, B.n2w, B.n2b, xb, @as(i32, VD) });
        try dv.gemmF16(d, xb, B.fc1.w, y, 2 * n, VI, VD, 0, VI);
        try d.launch(t.k_gelu, g1(n * VI), .{ y, B.fc1b, B.fc1.g, xb, @as(i32, VI), @as(i32, @intCast(n * VI)), @as(i32, 0) });
        try dv.gemmF16(d, xb, B.fc2.w, y, 2 * n, VD, VI, 0, VD);
        try d.launch(t.k_res, g1(n * VD), .{ y, B.fc2b, B.fc2.g, x, @as(i32, VD), @as(i32, @intCast(n * VD)) });
        if (stop == 2 and bi == 0) return stopAt(d, x, rows, n);
    }
    if (stop == 3) return stopAt(d, x, rows, n);
    // merger: LayerNorm a patch, 4 consecutive patches (one 2 x 2 window, the processor's order) as one 4,608 row
    const nm4 = n / 4;
    try d.launch(t.k_ln, .{ .x = @intCast(n) }, .{ x, t.mnw, t.mnb, xb, @as(i32, VD) });
    try dv.gemmF16(d, xb, t.mfc1.w, y, 2 * nm4, MRG, MRG, 0, MRG);
    const xb2 = try d.alloc(2 * nm4 * MRG * 2);
    try d.launch(t.k_gelu, g1(nm4 * MRG), .{ y, t.mfc1b, t.mfc1.g, xb2, @as(i32, MRG), @as(i32, @intCast(nm4 * MRG)), @as(i32, 1) });
    try dv.gemmF16(d, xb2, t.mfc2.w, y, 2 * nm4, OUT, MRG, 0, OUT);
    try d.launch(t.k_out, g1(nm4 * OUT), .{ y, t.mfc2b, t.mfc2.g, rows, @as(i32, OUT), @as(i32, @intCast(nm4 * OUT)) });
    try d.sync();
    for ([_]*anyopaque{ pb, y, x, xb, q, k, v, xb2 }) |p| d.g.free(p);
}

fn stopAt(d: *dv.Dev, x: *anyopaque, rows: *anyopaque, n: usize) !void {
    try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, rows, x, n * VD * 4, null, 0, null));
    try d.sync();
}

/// TF_FLASH_TOWER_SPREAD: forward's launches in its order (stop 0), each part's on its card with its kernels. The
/// residual stream x is the only plane a block reads from the block before, so it alone crosses a part boundary:
/// copied to one pinned host plane on the finishing card's list, which is drained, then from it on the next card's
/// list ahead of its launches (n x 4,608 bytes a hop: 18.9 MB at 4,096 patches). Every other plane is the part's own,
/// freed once its card is drained. pixels, taps and tapw are on part 0's card, pos[p] on part p's (vis_qkv_rope reads
/// it every block), rows on the last part's.
fn forwardSpread(t: *const Tower, s: *const Spread, pixels: *anyopaque, pos: [PARTS]*anyopaque, taps: *anyopaque, tapw: *anyopaque, n: usize, rows: *anyopaque) !void {
    dv.ran("vis_split");
    dv.ran("vis_spread");
    const hx = try s.devs[0].g.hostAlloc(n * VD * 4); // the shared context's: every card copies through it
    defer s.devs[0].g.free(hx);
    const ni: i32 = @intCast(n);
    const scale: f32 = 1.0 / @sqrt(72.0);
    const nm4 = n / 4;
    for (0..PARTS) |p| {
        const d = s.devs[p];
        const K = &s.kern[p];
        const last = p == PARTS - 1;
        const y = try d.alloc(2 * n * VI * 4); // the widest GEMM output (fc1)
        const x = try d.alloc(n * VD * 4); // the residual stream
        const xb = try d.alloc(2 * n * VI * 2);
        const q = try d.alloc(n * VD * 4);
        const k = try d.alloc(n * VD * 4);
        const v = try d.alloc(n * VD * 4);
        const pb: ?*anyopaque = if (p == 0) try d.alloc(2 * n * PATCH * 2) else null;
        const xb2: ?*anyopaque = if (last) try d.alloc(2 * nm4 * MRG * 2) else null;
        if (p == 0) {
            try d.launch(K.k_bf, g1(n * PATCH), .{ pixels, pb.?, @as(i32, @intCast(n * PATCH)) });
            try dv.gemmF16(d, pb.?, t.patch_w, y, 2 * n, VD, PATCH, 0, VD);
            try d.launch(K.k_embed, .{ .x = @intCast(n) }, .{ y, t.patch_b, t.pos, taps, tapw, x });
        } else try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, x, hx, n * VD * 4, null, 0, null));
        for (t.blocks[s.first[p]..s.first[p + 1]]) |B| {
            try d.launch(K.k_ln, .{ .x = @intCast(n) }, .{ x, B.n1w, B.n1b, xb, @as(i32, VD) });
            try dv.gemmMx(d, xb, B.qkv, y, 2 * n, 3 * VD, VD, 0, 3 * VD, true);
            try d.launch(K.k_rope, .{ .x = @intCast(n), .y = 16 }, .{ y, B.qkvb, pos[p], K.inv, q, k, v, ni });
            try d.launch(K.k_attn, .{ .x = @intCast(n), .y = 16 }, .{ q, k, v, xb, ni, scale });
            try dv.gemmMx(d, xb, B.proj, y, 2 * n, VD, VD, 0, VD, true);
            try d.launch(K.k_res, g1(n * VD), .{ y, B.projb, @as(f32, 1.0), x, @as(i32, VD), @as(i32, @intCast(n * VD)) });
            try d.launch(K.k_ln, .{ .x = @intCast(n) }, .{ x, B.n2w, B.n2b, xb, @as(i32, VD) });
            try dv.gemmF16(d, xb, B.fc1.w, y, 2 * n, VI, VD, 0, VI);
            try d.launch(K.k_gelu, g1(n * VI), .{ y, B.fc1b, B.fc1.g, xb, @as(i32, VI), @as(i32, @intCast(n * VI)), @as(i32, 0) });
            try dv.gemmF16(d, xb, B.fc2.w, y, 2 * n, VD, VI, 0, VD);
            try d.launch(K.k_res, g1(n * VD), .{ y, B.fc2b, B.fc2.g, x, @as(i32, VD), @as(i32, @intCast(n * VD)) });
        }
        if (last) {
            try d.launch(K.k_ln, .{ .x = @intCast(n) }, .{ x, t.mnw, t.mnb, xb, @as(i32, VD) });
            try dv.gemmF16(d, xb, t.mfc1.w, y, 2 * nm4, MRG, MRG, 0, MRG);
            try d.launch(K.k_gelu, g1(nm4 * MRG), .{ y, t.mfc1b, t.mfc1.g, xb2.?, @as(i32, MRG), @as(i32, @intCast(nm4 * MRG)), @as(i32, 1) });
            try dv.gemmF16(d, xb2.?, t.mfc2.w, y, 2 * nm4, OUT, MRG, 0, OUT);
            try d.launch(K.k_out, g1(nm4 * OUT), .{ y, t.mfc2b, t.mfc2.g, rows, @as(i32, OUT), @as(i32, @intCast(nm4 * OUT)) });
        } else try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, hx, x, n * VD * 4, null, 0, null));
        try d.sync();
        for ([_]?*anyopaque{ pb, y, x, xb, q, k, v, xb2 }) |o| if (o) |b| d.g.free(b);
    }
}

fn readFile(path: []const u8) ![]u8 {
    const z = try std.fmt.allocPrintSentinel(gpa, "{s}", .{path}, 0);
    defer gpa.free(z);
    const fd = std.c.open(z.ptr, .{});
    if (fd < 0) return error.NoFile;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.ReadFailed;
    const size: usize = @intCast(end);
    const out = try gpa.alloc(u8, size);
    var done: usize = 0;
    while (done < size) {
        const n = std.c.pread(fd, out.ptr + done, size - done, @intCast(done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
    return out;
}

/// One prepared image (core/qwen_vl/geometry's patches, a gh x gw grid in merge order) through the tower on `d`:
/// its merged rows f32 [gh / 2 x gw / 2][2560] into `out` on the host.
pub fn encodePixels(t: *const Tower, d: *dv.Dev, pixels: []const f32, gh: u32, gw: u32, out: []f32) !void {
    if (t.spread) |s| return encodeSpread(t, s, pixels, gh, gw, out);
    const n: usize = @as(usize, gh) * gw;
    if (pixels.len != n * PATCH or out.len != n / 4 * OUT or gh % 2 != 0 or gw % 2 != 0) return error.BadImage;
    const tb = try tables(gh, gw, 48);
    defer {
        gpa.free(tb.pos);
        gpa.free(tb.taps);
        gpa.free(tb.tapw);
    }
    const dpx = try d.upload(std.mem.sliceAsBytes(pixels));
    defer d.g.free(dpx);
    const dpos = try d.upload(std.mem.sliceAsBytes(tb.pos));
    defer d.g.free(dpos);
    const dtaps = try d.upload(std.mem.sliceAsBytes(tb.taps));
    defer d.g.free(dtaps);
    const dtapw = try d.upload(std.mem.sliceAsBytes(tb.tapw));
    defer d.g.free(dtapw);
    const drows = try d.alloc(n * VD * 4);
    defer d.g.free(drows);
    try forward(t, d, dpx, dpos, dtaps, dtapw, n, drows, 0);
    try d.read(drows, std.mem.sliceAsBytes(out));
}

/// encodePixels on a spread tower (TF_FLASH_TOWER_SPREAD): the image's inputs on part 0's card, its positions on
/// every part's, its rows read back from the last part's.
fn encodeSpread(t: *const Tower, s: *const Spread, pixels: []const f32, gh: u32, gw: u32, out: []f32) !void {
    const n: usize = @as(usize, gh) * gw;
    if (pixels.len != n * PATCH or out.len != n / 4 * OUT or gh % 2 != 0 or gw % 2 != 0) return error.BadImage;
    const tb = try tables(gh, gw, 48);
    defer {
        gpa.free(tb.pos);
        gpa.free(tb.taps);
        gpa.free(tb.tapw);
    }
    const d0 = s.devs[0];
    const dl = s.devs[PARTS - 1];
    const dpx = try d0.upload(std.mem.sliceAsBytes(pixels));
    defer d0.g.free(dpx);
    var dpos: [PARTS]*anyopaque = undefined;
    for (0..PARTS) |p| dpos[p] = try s.devs[p].upload(std.mem.sliceAsBytes(tb.pos));
    defer for (0..PARTS) |p| s.devs[p].g.free(dpos[p]);
    const dtaps = try d0.upload(std.mem.sliceAsBytes(tb.taps));
    defer d0.g.free(dtaps);
    const dtapw = try d0.upload(std.mem.sliceAsBytes(tb.tapw));
    defer d0.g.free(dtapw);
    const drows = try dl.alloc(n * VD * 4);
    defer dl.g.free(drows);
    try forwardSpread(t, s, dpx, dpos, dtaps, dtapw, n, drows);
    try dl.read(drows, std.mem.sliceAsBytes(out));
}

/// One image of tools/fn_ref/vision_ref.py's dump (`prefix`.pixels.f32 / .pos / .taps / .tapw / .grid) through the
/// tower on `d`: its merged rows f32 [rows x cols][2560] on the host, and the merged grid (rows, cols).
pub const Encoded = struct { rows: []f32, grid: [2]usize };
pub fn encodeDump(t: *const Tower, d: *dv.Dev, prefix: []const u8) !Encoded {
    const px = try readFile(try std.fmt.allocPrint(gpa, "{s}.pixels.f32", .{prefix}));
    const pos = try readFile(try std.fmt.allocPrint(gpa, "{s}.pos", .{prefix}));
    const taps = try readFile(try std.fmt.allocPrint(gpa, "{s}.taps", .{prefix}));
    const tapw = try readFile(try std.fmt.allocPrint(gpa, "{s}.tapw", .{prefix}));
    const gb = try readFile(try std.fmt.allocPrint(gpa, "{s}.grid", .{prefix}));
    if (gb.len != 12) return error.BadGrid;
    const grid: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, gb));
    const n = px.len / (PATCH * 4);
    if (grid[0] != 1 or @as(usize, @intCast(grid[1] * grid[2])) != n) return error.BadGrid;
    const dpx = try d.upload(px);
    const dpos = try d.upload(pos);
    const dtaps = try d.upload(taps);
    const dtapw = try d.upload(tapw);
    const drows = try d.alloc(n * VD * 4);
    try forward(t, d, dpx, dpos, dtaps, dtapw, n, drows, 0);
    const out = try gpa.alloc(f32, n / 4 * OUT);
    try d.read(drows, std.mem.sliceAsBytes(out));
    for ([_]*anyopaque{ dpx, dpos, dtaps, dtapw, drows }) |p| d.g.free(p);
    return .{ .rows = out, .grid = .{ @intCast(@divExact(grid[1], 2)), @intCast(@divExact(grid[2], 2)) } };
}

const core = @import("core");
const vl = core.qwen_vl;

/// The checkpoint's vision config (config.json, preprocessor_config.json, processor_config.json).
pub fn config(dir: []const u8) !vl.Config {
    const l1 = @import("qwen4exp_l1.zig");
    const cj = try l1.readWhole(try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir}));
    const pp = l1.readWhole(try std.fmt.allocPrint(gpa, "{s}/preprocessor_config.json", .{dir})) catch null;
    const pc = l1.readWhole(try std.fmt.allocPrint(gpa, "{s}/processor_config.json", .{dir})) catch null;
    return (try vl.Config.parse(gpa, cj, pp, pc)) orelse error.NoVisionTower;
}

/// The tower's host inputs for a gh x gw patch grid in merge order: each patch's rotary (row, col) and its four
/// position-table taps (bilinear align_corners in fp32, the closed form transformers' vision_utils computes).
pub const Tables = struct { pos: []i32, taps: []i32, tapw: []f32 };
pub fn tables(gh: u32, gw: u32, side: u32) !Tables {
    const n: usize = @as(usize, gh) * gw;
    const t: Tables = .{ .pos = try gpa.alloc(i32, 2 * n), .taps = try gpa.alloc(i32, 4 * n), .tapw = try gpa.alloc(f32, 4 * n) };
    for (0..n) |i| {
        const rc = vl.grid.place(i, gw, 2);
        t.pos[2 * i] = @intCast(rc[0]);
        t.pos[2 * i + 1] = @intCast(rc[1]);
        const tp = vl.grid.taps(rc[0], rc[1], gh, gw, side);
        for (0..4) |k| {
            t.taps[4 * i + k] = @intCast(tp.index[k]);
            t.tapw[4 * i + k] = tp.weight[k];
        }
    }
    return t;
}

/// Q4_MODE=visprep (CPU only): the server's image path (core/picture's decode and patches, these tables) against
/// tools/fn_ref/vision_ref.py's dump of each imgN in Q4_VIS_DIR: pixels, positions, taps and weights.
pub fn runPrep() !void {
    const dir = if (std.c.getenv("Q4_VIS_DIR")) |v| std.mem.span(v) else "/models/runs/vision-ref";
    const c = try config(@import("qwen4exp_l1.zig").MODEL);
    const io = std.Io.Threaded.global_single_threaded.io();
    var i: usize = 0;
    var bad: usize = 0;
    while (true) : (i += 1) {
        const png = readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.png", .{ dir, i })) catch break;
        const p = try vl.geometry.prepare(io, gpa, png, c, 16384);
        const want_px: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.pixels.f32", .{ dir, i }))));
        const gb: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.grid", .{ dir, i }))));
        var maxd: f32 = 0;
        if (p.pixels.len == want_px.len) for (p.pixels, want_px) |a, b| {
            maxd = @max(maxd, @abs(a - b));
        };
        const t = try tables(p.gh, p.gw, 48);
        const wpos: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.pos", .{ dir, i }))));
        const wtaps: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.taps", .{ dir, i }))));
        const wtapw: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.tapw", .{ dir, i }))));
        const pos_ok = std.mem.eql(i32, t.pos, wpos);
        const taps_ok = std.mem.eql(i32, t.taps, wtaps);
        var wd: f32 = 0;
        if (t.tapw.len == wtapw.len) for (t.tapw, wtapw) |a, b| {
            wd = @max(wd, @abs(a - b));
        };
        const grid_ok = gb[1] == p.gh and gb[2] == p.gw;
        const ok = grid_ok and p.pixels.len == want_px.len and maxd <= 1e-6 and pos_ok and taps_ok and wd == 0;
        if (!ok) bad += 1;
        std.debug.print("visprep img{d}: grid {d} x {d} (ref {d} x {d}), {d} tokens; pixels max diff {e:.2}; positions {s}, taps {s}, tap weights max diff {e:.2}: {s}\n", .{ i, p.gh, p.gw, gb[1], gb[2], p.tokens, maxd, if (pos_ok) "equal" else "DIFFER", if (taps_ok) "equal" else "DIFFER", wd, if (ok) "OK" else "MISMATCH" });
    }
    std.debug.print("visprep: {d} images, {d} mismatched\n", .{ i, bad });
    if (bad > 0) return error.VisPrepMismatch;
}

/// Q4_MODE=vision: every imgN in Q4_VIS_DIR through the tower against the reference's rows.
pub fn run() !void {
    const dir = if (std.c.getenv("Q4_VIS_DIR")) |v| std.mem.span(v) else "/models/runs/vision-ref";
    var d = try dv.Dev.open();
    var c = try ck.Ck.open(gpa, @import("qwen4exp_l1.zig").MODEL);
    const t0 = @import("qwen4exp_l1.zig").nowNs();
    const tower = try load(&c, &d);
    std.debug.print("vision: tower resident on card 0 in {d:.1} s\n", .{@as(f64, @floatFromInt(@import("qwen4exp_l1.zig").nowNs() - t0)) / 1e9});
    var i: usize = 0;
    while (true) : (i += 1) {
        const pf = try std.fmt.allocPrint(gpa, "{s}/img{d}.pixels.f32", .{ dir, i });
        const px = readFile(pf) catch break;
        const pos = try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.pos", .{ dir, i }));
        const taps = try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.taps", .{ dir, i }));
        const tapw = try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.tapw", .{ dir, i }));
        const stop: u8 = if (std.c.getenv("Q4_VIS_STOP")) |v| (std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0) else 0;
        const refname: []const u8 = switch (stop) {
            1 => "embed",
            2 => "block0",
            3 => "blocklast",
            else => "rows",
        };
        const refb = try readFile(try std.fmt.allocPrint(gpa, "{s}/img{d}.{s}.f32", .{ dir, i, refname }));
        const W: usize = if (stop != 0) VD else OUT;
        const n = px.len / (PATCH * 4);
        const R: usize = if (stop != 0) n else n / 4;
        const dpx = try d.upload(px);
        const dpos = try d.upload(pos);
        const dtaps = try d.upload(taps);
        const dtapw = try d.upload(tapw);
        const drows = try d.alloc(n * VD * 4);
        const ts = @import("qwen4exp_l1.zig").nowNs();
        try forward(&tower, &d, dpx, dpos, dtaps, dtapw, n, drows, stop);
        const ms = @as(f64, @floatFromInt(@import("qwen4exp_l1.zig").nowNs() - ts)) / 1e6;
        const got = try gpa.alloc(f32, R * W);
        try d.read(drows, std.mem.sliceAsBytes(got));
        const ref: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, refb));
        var cmin: f64 = 1;
        var csum: f64 = 0;
        var maxabs: f64 = 0;
        var e2: f64 = 0;
        var r2: f64 = 0;
        for (0..R) |r| {
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            for (0..W) |j| {
                const a: f64 = got[r * W + j];
                const b: f64 = ref[r * W + j];
                dot += a * b;
                na += a * a;
                nb += b * b;
                maxabs = @max(maxabs, @abs(a - b));
                e2 += (a - b) * (a - b);
                r2 += b * b;
            }
            const cs = dot / @sqrt(na * nb);
            cmin = @min(cmin, cs);
            csum += cs;
        }
        std.debug.print("vision img{d} ({s}): {d} patches -> {d} rows in {d:.1} ms; vs the fp32 reference: cosine mean {d:.6} min {d:.6}, rel L2 {e:.3}, max abs {e:.3}\n", .{ i, refname, n, R, ms, csum / @as(f64, @floatFromInt(R)), cmin, @sqrt(e2 / r2), maxabs });
    }
    std.debug.print("vision: {d} images\n", .{i});
}
