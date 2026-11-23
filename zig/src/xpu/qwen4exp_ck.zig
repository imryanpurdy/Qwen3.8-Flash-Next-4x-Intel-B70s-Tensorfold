//! qwen4_exp's checkpoint reader for the XPU rungs: shard headers by tensor name, pread slices, and
//! the two weight formats the family stores (MXFP8 with e8m0 block scales, NVFP4 with CSF scale
//! planes) widened to bf16 on the host, so a fixture uploads exactly the bytes its reference reads.
const std = @import("std");
const core = @import("core");

pub const Error = error{ BadHeader, MissingTensor, BadDtype, BadShape, BadCsf, OpenFailed, ReadFailed } || std.mem.Allocator.Error;

pub const Tensor = struct {
    dtype: []const u8,
    shape: [4]usize,
    rank: usize,
    fd: c_int,
    off: u64,
    len: u64,

    pub fn numel(t: Tensor) usize {
        var n: usize = 1;
        for (t.shape[0..t.rank]) |d| n *= d;
        return n;
    }
};

fn preadExact(fd: c_int, buf: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(off + done));
        if (n <= 0) return error.ReadFailed;
        done += @intCast(n);
    }
}

fn openPath(a: std.mem.Allocator, dir: []const u8, name: []const u8) !c_int {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
    defer a.free(path);
    const fd = std.c.open(path.ptr, .{});
    if (fd < 0) return error.OpenFailed;
    return fd;
}

fn readWhole(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const fd = try openPath(a, dir, name);
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0 or end > 128 << 20) return error.BadHeader;
    const buf = try a.alloc(u8, @intCast(end));
    errdefer a.free(buf);
    try preadExact(fd, buf, 0);
    return buf;
}

pub const Ck = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    map: std.StringHashMapUnmanaged(Tensor) = .empty,
    fds: std.ArrayListUnmanaged(c_int) = .empty,

    pub fn open(gpa: std.mem.Allocator, dir: []const u8) !Ck {
        var ck: Ck = .{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer ck.deinit();
        const a = ck.arena.allocator();
        const index = try readWhole(gpa, dir, "model.safetensors.index.json");
        defer gpa.free(index);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, index, .{});
        defer parsed.deinit();
        var shards: std.StringArrayHashMapUnmanaged(void) = .empty;
        defer shards.deinit(gpa);
        var it = parsed.value.object.get("weight_map").?.object.iterator();
        while (it.next()) |e| try shards.put(gpa, e.value_ptr.string, {});
        std.debug.print("checkpoint: {d} shards\n", .{shards.count()});
        for (shards.keys()) |shard| try ck.addShard(a, dir, shard);
        std.debug.print("checkpoint: {d} tensors indexed\n", .{ck.map.count()});
        return ck;
    }

    fn addShard(ck: *Ck, a: std.mem.Allocator, dir: []const u8, shard: []const u8) !void {
        const fd = try openPath(a, dir, shard);
        try ck.fds.append(ck.gpa, fd);
        var len_buf: [8]u8 = undefined;
        try preadExact(fd, &len_buf, 0);
        const hlen = std.mem.readInt(u64, &len_buf, .little);
        if (hlen == 0 or hlen > 64 << 20) return error.BadHeader;
        const header = try a.alloc(u8, @intCast(hlen));
        try preadExact(fd, header, 8);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, header, .{});
        var it = parsed.value.object.iterator();
        while (it.next()) |e| {
            const v = e.value_ptr.object;
            const shv = v.get("shape") orelse continue; // `__metadata__` carries no tensor
            const offv = v.get("data_offsets") orelse continue;
            const dtv = v.get("dtype") orelse continue;
            const sh = shv.array.items;
            const off = offv.array.items;
            const base: u64 = @intCast(off[0].integer);
            var t: Tensor = .{
                .dtype = dtv.string,
                .shape = .{ 0, 0, 0, 0 },
                .rank = @min(sh.len, 4),
                .fd = fd,
                .off = base + 8 + hlen,
                .len = @intCast(off[1].integer - off[0].integer),
            };
            for (sh[0..t.rank], 0..) |d, i| t.shape[i] = @intCast(d.integer);
            try ck.map.put(a, try a.dupe(u8, e.key_ptr.*), t);
        }
    }

    pub fn deinit(ck: *Ck) void {
        for (ck.fds.items) |fd| _ = std.c.close(fd);
        ck.fds.deinit(ck.gpa);
        ck.map.deinit(ck.gpa);
        ck.arena.deinit();
    }

    pub fn get(ck: *Ck, name: []const u8) !Tensor {
        return ck.map.get(name) orelse {
            std.log.err("tensor missing: {s}", .{name});
            return error.MissingTensor;
        };
    }

    /// A tensor's raw bytes, whatever its dtype (the CSF exception plane is stored as u32 words).
    pub fn raw(ck: *Ck, name: []const u8) ![]u8 {
        const t = try ck.get(name);
        const out = try ck.gpa.alloc(u8, @intCast(t.len));
        errdefer ck.gpa.free(out);
        try preadExact(t.fd, out, t.off);
        return out;
    }

    pub fn readAt(ck: *Ck, t: Tensor, buf: []u8) !void {
        _ = ck;
        if (buf.len < t.len) return error.BadShape;
        try preadExact(t.fd, buf[0..@intCast(t.len)], t.off);
    }

    /// A BF16 tensor as stored, [n] u16.
    pub fn bf16(ck: *Ck, name: []const u8) ![]u16 {
        const t = try ck.get(name);
        if (!std.mem.eql(u8, t.dtype, "BF16")) return error.BadDtype;
        const out = try ck.gpa.alloc(u16, t.numel());
        errdefer ck.gpa.free(out);
        try ck.readAt(t, std.mem.sliceAsBytes(out));
        return out;
    }

    /// An F32 tensor, [n] f32.
    pub fn f32s(ck: *Ck, name: []const u8) ![]f32 {
        const t = try ck.get(name);
        if (!std.mem.eql(u8, t.dtype, "F32")) return error.BadDtype;
        const out = try ck.gpa.alloc(f32, t.numel());
        errdefer ck.gpa.free(out);
        try ck.readAt(t, std.mem.sliceAsBytes(out));
        return out;
    }

    /// An F32 or BF16 tensor widened to f32, [n] f32.
    pub fn floats(ck: *Ck, name: []const u8) ![]f32 {
        const t = try ck.get(name);
        if (std.mem.eql(u8, t.dtype, "F32")) return ck.f32s(name);
        const b = try ck.bf16(name);
        defer ck.gpa.free(b);
        const out = try ck.gpa.alloc(f32, b.len);
        for (b, out) |v, *o| o.* = bf16ToF32(v);
        return out;
    }

    /// Rows [row, row+rows) of a BF16 tensor, [rows * cols] u16.
    pub fn bf16Rows(ck: *Ck, name: []const u8, row: usize, rows: usize) ![]u16 {
        const t = try ck.get(name);
        if (!std.mem.eql(u8, t.dtype, "BF16") or t.rank != 2) return error.BadDtype;
        const cols = t.shape[1];
        const out = try ck.gpa.alloc(u16, rows * cols);
        errdefer ck.gpa.free(out);
        try preadExact(t.fd, std.mem.sliceAsBytes(out), t.off + row * cols * 2);
        return out;
    }

    /// MXFP8: F8_E4M3 [n, k] under U8 [n, k/32] e8m0 block scales, widened to bf16 [n, k].
    pub fn mxBf16(ck: *Ck, gpa: std.mem.Allocator, name: []const u8, n: usize, k: usize) ![]u16 {
        const w = try ck.raw(name);
        defer ck.gpa.free(w);
        const sname = try std.fmt.allocPrint(ck.gpa, "{s}_scale", .{name});
        defer ck.gpa.free(sname);
        const s = try ck.raw(sname);
        defer ck.gpa.free(s);
        if (w.len != n * k or s.len != n * (k / 32)) return error.BadShape;
        const out = try gpa.alloc(u16, n * k);
        errdefer gpa.free(out);
        for (0..n) |r| {
            const sr = s[r * (k / 32) ..][0 .. k / 32];
            for (0..k) |c| {
                const e: i32 = @intCast(sr[c / 32]);
                const v = core.quant.fp8.e4m3(w[r * k + c]) * std.math.ldexp(@as(f64, 1.0), e - 127);
                out[r * k + c] = toBf16(@floatCast(v));
            }
        }
        return out;
    }

    /// MXFP8 as stored: the F8_E4M3 values [n * k] and the e8m0 exponents [n * k / 32], both raw.
    pub fn mxRaw(ck: *Ck, name: []const u8, n: usize, k: usize) !struct { v: []u8, s: []u8 } {
        const w = try ck.raw(name);
        errdefer ck.gpa.free(w);
        const sname = try std.fmt.allocPrint(ck.gpa, "{s}_scale", .{name});
        defer ck.gpa.free(sname);
        const s = try ck.raw(sname);
        if (w.len != n * k or s.len != n * (k / 32)) {
            ck.gpa.free(s);
            return error.BadShape;
        }
        return .{ .v = w, .s = s };
    }

    /// NVFP4 with CSF scale planes: U8 codes [n, k/2], the e4m3 scales [n, k/16] under a
    /// byte-window4 fixed stream plus u24/u8 exceptions, and one global f32, widened to bf16 [n, k].
    pub fn nvBf16(ck: *Ck, gpa: std.mem.Allocator, name: []const u8, n: usize, k: usize) ![]u16 {
        const codes = try ck.raw(name);
        defer ck.gpa.free(codes);
        const fname = try std.fmt.allocPrint(ck.gpa, "{s}_scale.nvfp4_csf_fixed", .{name});
        defer ck.gpa.free(fname);
        const ename = try std.fmt.allocPrint(ck.gpa, "{s}_scale.nvfp4_csf_exceptions", .{name});
        defer ck.gpa.free(ename);
        const gname = try std.fmt.allocPrint(ck.gpa, "{s}_scale_2", .{name});
        defer ck.gpa.free(gname);
        const fixed = try ck.raw(fname);
        defer ck.gpa.free(fixed);
        const exc = try ck.raw(ename);
        defer ck.gpa.free(exc);
        const g = try ck.f32s(gname);
        defer ck.gpa.free(g);
        if (codes.len != n * (k / 2) or g.len != 1) return error.BadShape;
        const plane = core.nvfp4_csf.Plane.init(n, k / 16, fixed, exc) catch return error.BadCsf;
        const scales = try ck.gpa.alloc(u8, n * (k / 16));
        defer ck.gpa.free(scales);
        try plane.decode(scales, 0, n, 0, k / 16);
        const out = try gpa.alloc(u16, n * k);
        errdefer gpa.free(out);
        for (0..n) |r| {
            for (0..k) |c| {
                const byte = codes[r * (k / 2) + c / 2];
                const nib: u8 = if (c & 1 == 0) byte & 0xF else byte >> 4;
                const v = core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(scales[r * (k / 16) + c / 16]) * @as(f64, g[0]);
                out[r * k + c] = toBf16(@floatCast(v));
            }
        }
        return out;
    }
};

/// f32 -> bf16 round to nearest even, as __float2bfloat16_rn and intel_convert_bfloat16_as_ushort do.
pub fn toBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    const lsb = (bits >> 16) & 1;
    return @intCast((bits +% 0x7FFF +% lsb) >> 16);
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// f32 -> fp16 round to nearest even, as convert_half_rte does on the device.
pub fn f32ToF16(f: f32) u16 {
    const h: f16 = @floatCast(f);
    return @bitCast(h);
}

pub fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}
