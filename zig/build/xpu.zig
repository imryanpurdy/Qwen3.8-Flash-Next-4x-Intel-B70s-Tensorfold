//! XPU (Intel Xe2 over Level Zero): opt-in steps for the Qwen3.8-27B runner (`xpu-qwen27`) and Nemotron (`-Dxpu`).

const std = @import("std");
const exlr8_build = @import("exlr8.zig");
const xpu_contract = @import("xpu_contract.zig");

/// ze.zig as its own module: the Qwen27 runner and the Nemotron runtime share one Level Zero table.
fn zeModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = target, .optimize = optimize, .link_libc = true });
}

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options) void {
    const ocloc = b.option([]const u8, "ocloc", "Intel offline compiler") orelse "ocloc";
    const device = b.option([]const u8, "xpu-device", "ocloc device for the XPU kernels") orelse "bmg";
    const dpas = b.option(bool, "xpu-dpas", "The device has DPAS (XMX); off: plain fallbacks (default off for Gen12LP: tgllp, rkl, adl-*, dg1)") orelse hasDpas(device);
    const ngen_include = b.option([]const u8, "ngen-include", "nGEN header directory (oneDNN)") orelse "ngen";
    const q4_nly = b.option(usize, "nly", "qwen4_exp fixture depth: the first N layers of the interval-4 schedule (default 4)") orelse 4;
    const files = b.addWriteFiles();
    const opts = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread";
    // the Gemma 4 prompt-rows attention: 128 registers a thread, twice the resident threads to hide latency
    const opts_rows = "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread";
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "glue", "zig/kernels/xpu/qwen27/glue.cl", "" },
        .{ "decode", "zig/kernels/xpu/qwen27/decode.cl", "" },
        .{ "glue_tp2", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_TP=2" },
        .{ "decode_tp2", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_TP=2" },
        .{ "glue_tp4", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_TP=4" },
        .{ "decode_tp4", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_TP=4" },
        .{ "gemm", "zig/kernels/xpu/qwen27/gemm.cl", " -DGSZ=64" },
        .{ "gemm128", "zig/kernels/xpu/qwen27/gemm.cl", " -DGSZ=128" },
        .{ "gdn", "zig/kernels/xpu/qwen27/gdn_chunk.cl", "" },
        .{ "drafter", "zig/kernels/xpu/qwen27/drafter.cl", "" },
        // qwen4_exp: the HC kernels, and the 27B attention glue/decode recompiled at 2560/24q/2kv/6qpg
        .{ "hc_q4", "zig/kernels/xpu/qwen4exp/hc.cl", " -I zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2" },
        // the same at 128 registers a thread: the decode HC kernels only (Q4_HC_G128), the fused readout with fewer
        // loads in flight so that none spills (Q4_UPMIXF_PF / Q4_PMX_APF: the same values); fn-hcgemv's kernels with
        // fewer blocks in flight for the same reason (Q4_HCG_PF1 / PF2 / UPF / UPF2 / UJF / UJF2: the same values)
        .{ "rows_hc_q4", "zig/kernels/xpu/qwen4exp/hc.cl", " -I zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2 -DQ4_UPMIXF_PF=2 -DQ4_PMX_APF=0 -DQ4_HCG_PF1=2 -DQ4_HCG_PF2=1 -DQ4_HCG_UPF=3 -DQ4_HCG_UPF2=2 -DQ4_HCG_UJF=3 -DQ4_HCG_UJF2=1" },
        .{ "ple_q4", "zig/kernels/xpu/qwen4exp/ple.cl", " -I zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2" },
        .{ "glue_q4", "zig/kernels/xpu/qwen27/glue.cl", " -DQ27_GATE_SIGMOID -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2" },
        .{ "vision_q4", "zig/kernels/xpu/qwen4exp/vision.cl", "" },
        .{ "qsa_q4", "zig/kernels/xpu/qwen4exp/qsa.cl", " -I zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2" },
        // the same at 128 registers a thread (fn-qsasel): qsa_select3's 1,024-thread work-group (Q4_QSA_SEL=2) needs it
        // (256 registers: at most 512 threads a work-group); only qsa_select3 is taken from this image
        .{ "rows_qsa_q4", "zig/kernels/xpu/qwen4exp/qsa.cl", " -I zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2 -DQSA_SEL1024" },
        // the same at 128 registers with the split selection (fn-headsel, -DQSA_SPLIT: qsa_sp_part / qsa_sp_merge, 1,024
        // threads; Q4_QSA_SPLIT=1); only those two are taken from this image, and no other image sees QSA_SPLIT
        .{ "rows_qsasp_q4", "zig/kernels/xpu/qwen4exp/qsa.cl", " -I zig/kernels/xpu/qwen4exp -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2 -DQSA_SPLIT" },
        .{ "decode_q4", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_QSA -DQ27_SPLIT=256 -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=24 -DQ27_AKV=2 -DQ27_GQA=12 -DQ27_QPG=6 -DQ27_QPARTS=2" },
        // qwen4_exp at TP4: a card's slice is 6 query heads over 1 K/V head and 4 GDN key / 12 value heads
        .{ "glue_q4tp4", "zig/kernels/xpu/qwen27/glue.cl", " -DQ4_ROPE_MT -DQ27_GATE_SIGMOID -DQ27_TP=4 -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=6 -DQ27_AKV=1 -DQ27_GQA=6 -DQ27_QPG=6 -DQ27_QPARTS=1" },
        // QPG 2: a slice's 6 heads over 3 sub-groups (each head's sums are its own, so the bits do not move; QPG 1 and a 4-key-deep prefetch both measured slower)
        .{ "decode_q4tp4", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_QSA -DQ27_SPLIT=256 -DQ27_TP=4 -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=6 -DQ27_AKV=1 -DQ27_GQA=6 -DQ27_QPG=2 -DQ27_QPARTS=3" },
        // the same at 64-key slices (Q4_ATTN_S64: shorter serial chains, a different merge: CPU-gated)
        .{ "decode_q4tp4s64", "zig/kernels/xpu/qwen27/decode.cl", " -DQ27_QSA -DQ27_SPLIT=64 -DQ27_TP=4 -DQ27_D=2560 -DQ27_D512=5 -DQ27_AQ=6 -DQ27_AKV=1 -DQ27_GQA=6 -DQ27_QPG=2 -DQ27_QPARTS=3" },
        .{ "tp", "zig/kernels/xpu/tp.cl", "" },
        .{ "glue_g4s", "zig/kernels/xpu/gemma4/glue_g4.cl", " -I zig/kernels/xpu/gemma4" },
        .{ "glue_g4g", "zig/kernels/xpu/gemma4/glue_g4.cl", " -DHD=512 -I zig/kernels/xpu/gemma4" },
        .{ "rows_g4s", "zig/kernels/xpu/gemma4/glue_g4.cl", " -I zig/kernels/xpu/gemma4" },
        .{ "rows_g4g", "zig/kernels/xpu/gemma4/glue_g4.cl", " -DHD=512 -I zig/kernels/xpu/gemma4" },
    }) |k| {
        const c = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
        c.addFileArg(b.path(k[1]));
        c.addArgs(&.{ "-device", device, "-options", b.fmt("{s}{s} -I zig/kernels/xpu/qwen27", .{ if (std.mem.startsWith(u8, k[0], "rows_")) opts_rows else opts, k[2] }), "-output_no_suffix", "-output", k[0], "-out_dir" });
        c.setCwd(b.path("."));
        c.addFileInput(b.path("zig/kernels/xpu/gemma4/attn_rows_g4.cl"));
        for ([_][]const u8{ "glue.cl", "glue_attn.cl", "glue_quant.cl", "shape.h", "gdn_state_x.cl", "gdn_out_x.cl", "gdn_prep_x.cl" }) |part| c.addFileInput(b.path(b.fmt("zig/kernels/xpu/qwen27/{s}", .{part})));
        c.addFileInput(b.path("zig/kernels/xpu/qwen4exp/shape.h"));
        c.addFileInput(b.path("zig/kernels/xpu/qwen4exp/hc.cl"));
        const dir = c.addOutputDirectoryArg(b.fmt("ocloc-{s}", .{k[0]}));
        _ = files.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{k[0]})), b.fmt("{s}.bin", .{k[0]}));
    }
    // nGEN generator, built for the host and run at build time for the two prompt GEMM families (groups of 64 and 128).
    const gen = b.addSystemCommand(&.{ "c++", "-std=c++17", "-O1", "-fno-operator-names", b.fmt("-I{s}", .{ngen_include}), "-o" });
    const gen_bin = gen.addOutputFileArg("w4_ngen");
    gen.addFileArg(b.path("zig/tools/xpu/w4_ngen.cpp"));
    for ([_][]const u8{ "w4_prompt.hpp", "w4a8_prompt.hpp" }) |h| gen.addFileInput(b.path(b.fmt("zig/tools/xpu/{s}", .{h})));
    for ([_]struct { []const u8, []const u8, []const []const u8 }{
        .{ "ngen_wide", "64", &.{"b3"} },
        .{ "ngen_narrow", "64", &.{ "s4", "asplit" } },
        .{ "ngen_wide128", "128", &.{"b3"} },
        .{ "ngen_narrow128", "128", &.{ "s4", "asplit" } },
        .{ "ngen_swiglu", "64", &.{ "b3", "swiglu" } },
        .{ "ngen_swiglu128", "128", &.{ "b3", "swiglu" } },
        .{ "ngen_geglu", "64", &.{ "b3", "geglu" } },
        .{ "ngen_a8", "128", &.{"a8"} },
        .{ "ngen_a8_swiglu", "128", &.{ "a8", "swiglu" } },
        .{ "ngen_a4", "128", &.{"a4"} },
    }) |z| {
        const run = std.Build.Step.Run.create(b, b.fmt("nGEN {s}", .{z[0]}));
        run.addFileArg(gen_bin);
        run.addArgs(&.{ "xe2", z[1] });
        const out = run.addOutputFileArg(b.fmt("{s}.zebin", .{z[0]}));
        run.addArgs(z[2]);
        _ = files.addCopyFile(out, b.fmt("{s}.zebin", .{z[0]}));
    }
    const embedded = b.createModule(.{ .root_source_file = files.add("xpu_qwen27_kernels.zig",
        \\pub const glue align(8) = @embedFile("glue.bin").*;
        \\pub const decode align(8) = @embedFile("decode.bin").*;
        \\pub const glue_tp2 align(8) = @embedFile("glue_tp2.bin").*;
        \\pub const decode_tp2 align(8) = @embedFile("decode_tp2.bin").*;
        \\pub const glue_tp4 align(8) = @embedFile("glue_tp4.bin").*;
        \\pub const decode_tp4 align(8) = @embedFile("decode_tp4.bin").*;
        \\pub const gemm align(8) = @embedFile("gemm.bin").*;
        \\pub const gemm128 align(8) = @embedFile("gemm128.bin").*;
        \\pub const gdn align(8) = @embedFile("gdn.bin").*;
        \\pub const drafter align(8) = @embedFile("drafter.bin").*;
        \\pub const tp align(8) = @embedFile("tp.bin").*;
        \\pub const ngen_wide align(8) = @embedFile("ngen_wide.zebin").*;
        \\pub const ngen_narrow align(8) = @embedFile("ngen_narrow.zebin").*;
        \\pub const ngen_wide128 align(8) = @embedFile("ngen_wide128.zebin").*;
        \\pub const ngen_narrow128 align(8) = @embedFile("ngen_narrow128.zebin").*;
        \\pub const ngen_swiglu align(8) = @embedFile("ngen_swiglu.zebin").*;
        \\pub const ngen_swiglu128 align(8) = @embedFile("ngen_swiglu128.zebin").*;
        \\pub const ngen_a8 align(8) = @embedFile("ngen_a8.zebin").*;
        \\pub const ngen_a8_swiglu align(8) = @embedFile("ngen_a8_swiglu.zebin").*;
        \\pub const ngen_a4 align(8) = @embedFile("ngen_a4.zebin").*;
        \\
    ) });
    // Gemma 4 E4B: its glue, and the Qwen GEMMs (same files, same bits)
    const embedded_g4 = b.createModule(.{ .root_source_file = files.add("xpu_gemma4_kernels.zig",
        \\pub const glue align(8) = @embedFile("glue_g4s.bin").*; // head 256: the sliding layers
        \\pub const glue_g align(8) = @embedFile("glue_g4g.bin").*; // head 512: the global layers
        \\pub const rows align(8) = @embedFile("rows_g4s.bin").*; // the same at 128 registers: the prompt-rows attention only
        \\pub const rows_g align(8) = @embedFile("rows_g4g.bin").*;
        \\pub const gemm align(8) = @embedFile("gemm.bin").*;
        \\pub const ngen_wide align(8) = @embedFile("ngen_wide.zebin").*;
        \\pub const ngen_narrow align(8) = @embedFile("ngen_narrow.zebin").*;
        \\pub const ngen_geglu align(8) = @embedFile("ngen_geglu.zebin").*; // gate_up with the GeGLU epilogue
        \\
    ) });
    // qwen4_exp's device images: the HC + fixture glue, the recompiled attention pair, and the 27B
    // originals the S4 parity test compares against
    const embedded_q4 = b.createModule(.{ .root_source_file = files.add("xpu_qwen4_kernels.zig",
        \\pub const hc align(8) = @embedFile("hc_q4.bin").*;
        \\pub const hc128 align(8) = @embedFile("rows_hc_q4.bin").*; // hc.cl at 128 registers: the decode HC kernels (Q4_HC_G128)
        \\pub const glue align(8) = @embedFile("glue_q4.bin").*;
        \\pub const decode align(8) = @embedFile("decode_q4.bin").*;
        \\pub const gdn align(8) = @embedFile("gdn.bin").*;
        \\pub const glue27 align(8) = @embedFile("glue.bin").*;
        \\pub const ple align(8) = @embedFile("ple_q4.bin").*;
        \\pub const qsa align(8) = @embedFile("qsa_q4.bin").*;
        \\pub const qsa128 align(8) = @embedFile("rows_qsa_q4.bin").*; // qsa.cl at 128 registers: qsa_select3 (Q4_QSA_SEL=2)
        \\pub const qsasp align(8) = @embedFile("rows_qsasp_q4.bin").*; // the same with -DQSA_SPLIT: qsa_sp_part / qsa_sp_merge (Q4_QSA_SPLIT=1)
        \\pub const vision align(8) = @embedFile("vision_q4.bin").*;
        \\pub const glue_tp4 align(8) = @embedFile("glue_q4tp4.bin").*;
        \\pub const decode_tp4 align(8) = @embedFile("decode_q4tp4.bin").*;
        \\pub const decode_tp4s64 align(8) = @embedFile("decode_q4tp4s64.bin").*;
        \\
    ) });
    const ze_mod = zeModule(b, target, optimize);
    const tp_mod = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = target, .optimize = optimize, .link_libc = true });
    tp_mod.addImport("ze", ze_mod);
    // one `core` for these trees: the Gemma 4 config, the safetensors readers, Nemotron, the CLI and server
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    {
        const embedded_tp = b.createModule(.{ .root_source_file = files.add("xpu_tp_kernels.zig",
            \\pub const tp align(8) = @embedFile("tp.bin").*;
            \\
        ) });
        const tpb = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp_bench.zig"), .target = target, .optimize = optimize, .link_libc = true });
        tpb.addImport("xpu_tp_kernels", embedded_tp);
        tpb.addImport("ze", ze_mod);
        const tpb_exe = b.addExecutable(.{ .name = "tf-xpu-tp-bench", .root_module = tpb });
        b.step("xpu-tp-bench", "Build the multi-GPU Level Zero P2P TP=2/4 collective benchmark").dependOn(&b.addInstallArtifact(tpb_exe, .{}).step);
    }
    {
        const g4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
        g4.addImport("xpu_gemma4_kernels", embedded_g4);
        g4.addImport("core", core);
        g4.addImport("ze", ze_mod);
        const g4_exe = b.addExecutable(.{ .name = "xpu-gemma4", .root_module = g4 });
        b.step("xpu-gemma4", "Build the Gemma 4 E4B XPU runner (needs ocloc, a C++17 compiler and nGEN headers)").dependOn(&b.addInstallArtifact(g4_exe, .{}).step);
    }
    const module = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    module.addImport("xpu_qwen27_kernels", embedded);
    // the device runners' own `core` at `optimize` (Qwen27's FP64 references and headers, Nemotron's binaries)
    const runner_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner_core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    runner_core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .link_libc = true }));
    module.addImport("core", runner_core);
    module.addImport("ze", ze_mod);
    module.addImport("xpu_tp", tp_mod);
    const exe = b.addExecutable(.{ .name = "xpu-qwen27", .root_module = module });
    const install = b.addInstallArtifact(exe, .{});
    b.step("xpu-qwen27", "Build the Qwen3.8-27B XPU forward runner (needs ocloc, a C++17 compiler and nGEN headers)").dependOn(&install.step);
    {
        const q4 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen4exp_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
        q4Imports(b, target, optimize, ocloc, device, embedded_q4, ze_mod, runner_core, q4_nly, q4, "q4");
        const q4_layers_early = b.createModule(.{ .root_source_file = b.path("zig/src/core/qwen35_layers.zig"), .target = target });
        q4.addImport("qwen35_layers", q4_layers_early);
        const q4_exe = b.addExecutable(.{ .name = "xpu-qwen4exp", .root_module = q4 });
        b.step("xpu-qwen4exp", "qwen4_exp S3/S4: HC FP64 parity, the attention shape sibling, the 2-layer logits fixture").dependOn(&b.addInstallArtifact(q4_exe, .{}).step);
    }
    // device tests: a skip message and exit 0 without a Level Zero device or a model (`xpu-tests` is Nemotron's, -Dxpu)
    const tests_step = b.step("xpu-qwen27-tests", "Build the 27B XPU device tests (means, seam, close and tf-xpu-qwen27-tail-test)");
    for ([_][2][]const u8{
        .{ "tf-xpu-qwen27-means-test", "zig/src/xpu/means_test.zig" },
        .{ "tf-xpu-qwen27-seam-test", "zig/src/xpu/seam_test.zig" },
        .{ "tf-xpu-qwen27-close-test", "zig/src/xpu/close_test.zig" },
        .{ "tf-xpu-qwen27-tail-test", "zig/src/xpu/tail_test.zig" },
    }) |t| {
        const m = b.createModule(.{ .root_source_file = b.path(t[1]), .target = target, .optimize = optimize, .link_libc = true });
        m.addImport("xpu_qwen27_kernels", embedded);
        m.addImport("ze", ze_mod);
        m.addImport("xpu_tp", tp_mod);
        m.addImport("core", runner_core);
        tests_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = t[0], .root_module = m }), .{}).step);
    }

    // Flash-Next MoE stage S1: the NVFP4 routed-expert decode kernel (8- and 16-row tiles) and its
    // device tests — rung 3 (FP64 group means on real activations) and the per-layer roof table.
    const fn_s1_step = b.step("xpu-fn-moe-s1", "Build the Flash-Next NVFP4 expert decode test (needs ocloc)");
    {
        const files_s1 = b.addWriteFiles(); // its own: the qwen27 WriteFiles also carries the nGEN zebins
        const fn_csf_s1 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fn_csf.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = runner_core }} });
        const fn_tile_s1 = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/nvfp4_tile.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "csf", .module = fn_csf_s1 }} });
        const fn_st_s1 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/safetensors.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core", .module = runner_core }} });
        const s1_variants = [_]struct { name: []const u8, src: []const u8, grf: []const u8, defs: []const u8 }{
            // v0's decode tile: 8 rows a pass, 8 sub-groups (128 lanes)
            .{ .name = "fn_expert8", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8" },
            .{ .name = "fn_expert16", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=16" },
            // narrow n (gate|up at TP4 = 10 N16 blocks): 2 sub-groups per work-group keeps every
            // sub-group busy, where 8 sub-groups would idle 6 of 16 on the second work-group
            .{ .name = "fn_expert2", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8 -DSGW=2" },
            // v1: the fused gate|up launch (n=320 = 20 N16 blocks) at SGW=4 -> 5 full work-groups
            .{ .name = "fn_expertf4", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8 -DSGW=4" },
            .{ .name = "fn_expertf4p1", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=1 -DSGW=4" },
            .{ .name = "fn_expertf4p16", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=16 -DSGW=4" },
            .{ .name = "fn_expertf4k2", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8 -DSGW=4 -DKS=256" },
            .{ .name = "fn_expertf4k5", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8 -DSGW=4 -DKS=512" },
            .{ .name = "fn_expertf4k6", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8 -DSGW=4 -DKS=640" },
            .{ .name = "fn_expertf8k2", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "256", .defs = " -DPASSROWS=8 -DKS=256" },
            .{ .name = "fn_expertf4g128", .src = "zig/kernels/xpu/fn_expert.cl", .grf = "128", .defs = " -DPASSROWS=8 -DSGW=4" },
            // the frozen v0 source, for the "every new variant is byte-identical to v0" check
            .{ .name = "fn_expertv0", .src = "zig/kernels/xpu/fn_expert_v0.cl", .grf = "256", .defs = " -DPASSROWS=8" },
        };
        for (s1_variants) |k| {
            const c = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
            c.addFileArg(b.path(k.src));
            c.addArgs(&.{ "-device", device, "-options", b.fmt("-cl-std=CL3.0 -cl-intel-{s}-GRF-per-thread{s}", .{ k.grf, k.defs }), "-output_no_suffix", "-output", k.name, "-out_dir" });
            c.setCwd(b.path("."));
            const dir = c.addOutputDirectoryArg(b.fmt("ocloc-{s}", .{k.name}));
            _ = files_s1.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{k.name})), b.fmt("{s}.bin", .{k.name}));
        }
        const fn_embedded_s1 = b.createModule(.{ .root_source_file = files_s1.add("xpu_fn_moe_kernels.zig",
            \\pub const expert8 align(8) = @embedFile("fn_expert8.bin").*;
            \\pub const expert16 align(8) = @embedFile("fn_expert16.bin").*;
            \\pub const expert2 align(8) = @embedFile("fn_expert2.bin").*;
            \\pub const expertf4 align(8) = @embedFile("fn_expertf4.bin").*;
            \\pub const expertf4p1 align(8) = @embedFile("fn_expertf4p1.bin").*;
            \\pub const expertf4p16 align(8) = @embedFile("fn_expertf4p16.bin").*;
            \\pub const expertf4k2 align(8) = @embedFile("fn_expertf4k2.bin").*;
            \\pub const expertf4k5 align(8) = @embedFile("fn_expertf4k5.bin").*;
            \\pub const expertf4k6 align(8) = @embedFile("fn_expertf4k6.bin").*;
            \\pub const expertf8k2 align(8) = @embedFile("fn_expertf8k2.bin").*;
            \\pub const expertf4g128 align(8) = @embedFile("fn_expertf4g128.bin").*;
            \\pub const expertv0 align(8) = @embedFile("fn_expertv0.bin").*;
        ), .target = target });
        const fn_test_s1 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fn_expert_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
        fn_test_s1.addImport("fn_moe_kernels", fn_embedded_s1);
        fn_test_s1.addImport("ze", ze_mod);
        fn_test_s1.addImport("core", runner_core);
        fn_test_s1.addImport("csf", fn_csf_s1);
        fn_test_s1.addImport("nvfp4_tile", fn_tile_s1);
        fn_test_s1.addImport("safetensors", fn_st_s1);
        fn_s1_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-fn-expert-test", .root_module = fn_test_s1 }), .{}).step);
    }

    // Flash-Next MoE stage S2: the routing glue — router logits, top-k over the selected set, the
    // deterministic expert plan, the 11-slot combine fused with the residual + RMSNorm — and the
    // dequantized bf16 reference expert path, with the first end-to-end MoE block as a mode.
    const fn_s2_step = b.step("xpu-fn-moe-s2", "Build the Flash-Next MoE S2 routing-glue test (needs ocloc)");
    {
        const files_s2 = b.addWriteFiles(); // its own: the S1 WriteFiles carries the S1 zebins
        const fn_csf_s2 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fn_csf.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = runner_core }} });
        const fn_st_s2 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/safetensors.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core", .module = runner_core }} });
        const c = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
        c.addFileArg(b.path("zig/kernels/xpu/fn_route.cl"));
        c.addArgs(&.{ "-device", device, "-options", "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread", "-output_no_suffix", "-output", "fn_route", "-out_dir" });
        c.setCwd(b.path("."));
        const dir = c.addOutputDirectoryArg("ocloc-fn_route");
        _ = files_s2.addCopyFile(dir.path(b, "fn_route.bin"), "fn_route.bin");
        const fn_embedded_s2 = b.createModule(.{ .root_source_file = files_s2.add("xpu_fn_route_kernels.zig",
            \\pub const route align(8) = @embedFile("fn_route.bin").*;
        ), .target = target });
        const fn_test_s2 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fn_route_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
        fn_test_s2.addImport("fn_route_kernels", fn_embedded_s2);
        fn_test_s2.addImport("ze", ze_mod);
        fn_test_s2.addImport("core", runner_core);
        fn_test_s2.addImport("csf", fn_csf_s2);
        fn_test_s2.addImport("safetensors", fn_st_s2);
        fn_s2_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-fn-route-test", .root_module = fn_test_s2 }), .{}).step);
    }

    // tensorfold-native with the XPU engines (native/xpu.zig), as the CUDA build's `native` step makes it.
    const qwen27 = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = target, .optimize = optimize, .link_libc = true });
    qwen27.addImport("xpu_qwen27_kernels", embedded);
    qwen27.addImport("ze", ze_mod);
    qwen27.addImport("xpu_tp", tp_mod);
    qwen27.addImport("core", core);
    // the runner's open rules (one runner at a time, every option back to the process's own), run on this host
    const host = b.graph.host.result;
    if (target.result.cpu.arch == host.cpu.arch and target.result.os.tag == host.os.tag) tests_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen27 })).step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const nem = nemotronModules(b, target, optimize, ocloc, device, dpas, ze_mod, core, lanes);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const engines = b.createModule(.{ .root_source_file = b.path("zig/src/native/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes }, .{ .name = "xpu", .module = nem.xpu }, .{ .name = "nemotron_xpu", .module = nem.nemotron }, .{ .name = "lfm3_xpu", .module = lfm3Module(b, target, optimize, nem.xpu) } } });
    // qwen4_exp's admission: the family gate and the config.json/slice sibling, both std-only
    // qwen35_layers reaches it through zig/build/qwen35_layers.zig, as every other module of the binary
    const q4_cfg = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen4exp_config.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const q4_family = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen4exp_family.zig"), .target = target, .optimize = optimize });
    engines.addImport("qwen4exp_cfg", q4_cfg);
    engines.addImport("qwen4exp_family", q4_family);
    // the Qwen3.8-27B runner and Gemma 4 E4B (DPAS, nGEN) only with DPAS: a Gen12LP server serves Nemotron and LFM3
    const engine_options = b.addOptions();
    engine_options.addOption(bool, "qwen27", dpas);
    engine_options.addOption(bool, "gemma4", dpas);
    engines.addOptions("xpu_engine_options", engine_options);
    if (dpas) {
        engines.addImport("xpu_qwen27", qwen27);
        // Qwen3.8-Flash-Next's serving runner: the 48-layer qwen4exp engine behind the lane host
        const flash = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen4exp_runner.zig"), .target = target, .optimize = optimize, .link_libc = true });
        q4Imports(b, target, optimize, ocloc, device, embedded_q4, ze_mod, core, 48, flash, "flash");
        engines.addImport("xpu_flash", flash);
        const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = target, .optimize = optimize, .link_libc = true });
        gemma4.addImport("xpu_gemma4_kernels", embedded_g4);
        gemma4.addImport("core", core);
        gemma4.addImport("ze", ze_mod);
        engines.addImport("gemma4_xpu", gemma4);
    }
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const checkpoint_cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cli.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "native_engines", .module = engines }, exlr8_build.cliImport(b, target, .ReleaseSafe, core), .{ .name = "core", .module = core } } });
    const server = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engines }, .{ .name = "checkpoint_cli", .module = checkpoint_cli } },
    }) });
    server.root_module.addOptions("build_options", build_options);
    _ = @import("server.zig").addTo(b, server.root_module, target, .ReleaseSafe);
    const install_server = b.addInstallArtifact(server, .{ .dest_dir = .{ .override = .{ .custom = "xpu/bin" } } });
    b.step("xpu-native", "tensorfold-native with the XPU engines into zig-out/xpu/bin").dependOn(&install_server.step);
    // Nemotron's device binaries: the same modules over the runners' `core`, the SPIR-V images shared
    var runners = family(b, target, optimize, runtime(b, target, optimize, &nem.images, ze_mod, runner_core, dpas), runner_core, lanes);
    runners.images = nem.images;
    nemotronSteps(b, target, optimize, runners);
    const with_contract = b.option(bool, "xpu-contract", "Build the XPU kernel contract's limits audit (needs ocloc for the objects)") orelse false;
    const images = b.option([]const u8, "xpu-images", "A directory of zebins made on a host with ocloc: glue.bin, contract_controls.bin, contract_gate_controls.bin");
    if (with_contract) xpu_contract.steps(b, target, optimize, ocloc, device, images);
}

/// One SPIR-V image: the .cl in zig/kernels/xpu (`src`, else `name`) and its ocloc options (dot/matrix kernels: CL3.0).
const Kernel = struct { name: []const u8, src: ?[]const u8 = null, options: []const u8 = "", include: bool = false };

const cl3 = "-cl-std=CL3.0";

/// An explicit list: other files in the folder never join the build. The SPIR-V is device independent.
const kernels = [_]Kernel{
    .{ .name = "attn", .options = cl3 },
    .{ .name = "basic", .options = cl3 },
    .{ .name = "moe", .options = cl3 },
    .{ .name = "mamba" },
    .{ .name = "glue" },
    .{ .name = "qmv4" },
    .{ .name = "vadd" },
    .{ .name = "nem_rows", .options = cl3 },
    .{ .name = "nem_rows_r1", .src = "nem_rows", .options = cl3 ++ " -DMAXR=1" },
    .{ .name = "nem_rows_r2", .src = "nem_rows", .options = cl3 ++ " -DMAXR=2" },
    .{ .name = "nem_rows_r4", .src = "nem_rows", .options = cl3 ++ " -DMAXR=4" },
    .{ .name = "nem_rows_r8", .src = "nem_rows", .options = cl3 ++ " -DMAXR=8" },
    .{ .name = "nem_prow", .options = cl3 },
    .{ .name = "nem_prow_gen12", .src = "nem_prow", .options = cl3 ++ " -DPO=4" },
    .{ .name = "nem_attn_dec", .options = cl3 },
    .{ .name = "lfm3", .options = cl3 },
    .{ .name = "lfm3_mv", .options = cl3 },
};

/// The runtime module; `with_kernels` false builds it host-only (empty images).
fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const std.Build.LazyPath, ze: *std.Build.Module, core: *std.Build.Module, dpas: bool) *std.Build.Module {
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", images.len == kernels.len);
    options.addOption(bool, "dpas", dpas);
    const xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    xpu.addOptions("kernel_options", options);
    xpu.addImport("ze", ze);
    xpu.addImport("core", core);
    if (images.len == kernels.len) for (kernels, images) |k, image| xpu.addAnonymousImport(b.fmt("spv_{s}", .{k.name}), .{ .root_source_file = image });
    return xpu;
}

const Modules = struct { xpu: *std.Build.Module, core: *std.Build.Module, nemotron: *std.Build.Module, images: [kernels.len]std.Build.LazyPath = undefined };

fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) Modules {
    const nemotron = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    nemotron.addImport("xpu", xpu);
    nemotron.addImport("core", core);
    nemotron.addImport("lanes", lanes);
    return .{ .xpu = xpu, .core = core, .nemotron = nemotron };
}

/// Nemotron's SPIR-V images (built only when a step needs them), its runtime and its family module.
fn nemotronModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, dpas: bool, ze: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) Modules {
    var images: [kernels.len]std.Build.LazyPath = undefined;
    for (kernels, &images) |k, *image| image.* = spirv(b, ocloc, device, dpas, k);
    var m = family(b, target, optimize, runtime(b, target, optimize, &images, ze, core, dpas), core, lanes);
    m.images = images;
    return m;
}

fn cliModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module, mods: Modules) *std.Build.Module {
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/xpu_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cli.addImport("xpu", xpu);
    cli.addImport("core", mods.core);
    cli.addImport("nemotron_xpu", mods.nemotron);
    return cli;
}

/// ocloc -spv_only on one kernel source: `name`.spv in its own output directory.
fn spirv(b: *std.Build, ocloc: []const u8, device: []const u8, dpas: bool, k: Kernel) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-device", device, "-spv_only", "-output", k.name, "-output_no_suffix", "-q" });
    // ocloc builds from a copy of the source, so the header directory is named (the Run step's cwd is the build root)
    const options = if (dpas) k.options else b.fmt("{s} -DTF_XPU_NO_DPAS", .{k.options}); // Gen12LP: the kernels' plain fallbacks
    if (options.len > 0) run.addArgs(&.{ "-options", if (k.include) b.fmt("{s} -I zig/kernels/xpu", .{options}) else options });
    _ = k.include;
    run.addArg("-file");
    run.addFileArg(b.path(b.fmt("zig/kernels/xpu/{s}.cl", .{k.src orelse k.name})));
    run.addArg("-out_dir");
    const out = run.addOutputDirectoryArg(b.fmt("{s}_spirv", .{k.name}));
    return out.path(b, b.fmt("{s}.spv", .{k.name}));
}

/// Whether ocloc's `device` has DPAS (XMX): not Gen12LP (Tiger Lake, Rocket Lake, Alder Lake, DG1).
fn hasDpas(device: []const u8) bool {
    for ([_][]const u8{ "tgllp", "rkl", "adl", "dg1", "gen12lp" }) |p| if (std.mem.startsWith(u8, device, p)) return false;
    return true;
}

/// LFM3's forward and engine on the runtime module `xpu`.
fn lfm3Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("xpu", xpu);
    const core = xpu.import_table.get("core") orelse @panic("lfm3Module: the xpu module imports core");
    const wf = b.addWriteFiles();
    const rope = wf.add("rope_freq.zig", "const r = @import(\"core\").rope_freq;\npub const inverseFrequencies = r.inverseFrequencies;\npub const proportional = r.proportional;\n");
    m.addImport("rope_freq", b.createModule(.{ .root_source_file = rope, .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }));
    return m;
}

/// The standalone op and model tests, each its own program `tf-xpu-<name>-test` (step `xpu-tests`).
const test_programs = [_][]const u8{
    "panic", "nem_rows", "nem_prefill", "nem_gen", "nem_mtp", "nem_kl", "nem_norm_bench", "nem_mv_bench", "nem_slot", "nem_format", "nem_seam", "nem_attn_dec", "nem_fp64", "memory", "lfm3_conv", "lfm3_rope", "lfm3_attn", "lfm3_norm", "lfm3_fwd", "lfm3_bench", "lfm3_rows", "lfm3_streams", "lfm3_chunks", "lfm3_pgemm",
};

/// `-Dxpu` (Linux): Nemotron's SPIR-V images, `tensorfold-xpu` and `tf-xpu-test`; needs ocloc, not nvcc or CUDA.
fn nemotronSteps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, mods: Modules) void {
    const enabled = b.option(bool, "xpu", "Build Nemotron on the Intel GPU into the install step (needs ocloc)") orelse false;
    if (!enabled or target.result.os.tag != .linux) return;
    const spirv_step = b.step("xpu-spirv", "Compile the Intel GPU kernels to SPIR-V and install them");
    for (kernels, mods.images) |k, image| spirv_step.dependOn(&b.addInstallFile(image, b.fmt("spirv/{s}.spv", .{k.name})).step);
    const xpu = mods.xpu;
    b.installArtifact(b.addExecutable(.{ .name = "tensorfold-xpu", .root_module = cliModule(b, target, optimize, xpu, mods) }));
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner.addImport("xpu", xpu);
    runner.addImport("core", mods.core);
    runner.addImport("nemotron_xpu", mods.nemotron);
    b.installArtifact(b.addExecutable(.{ .name = "tf-xpu-test", .root_module = runner }));
    const tests_step = b.step("xpu-tests", "Build the standalone Intel GPU op and model tests (tf-xpu-<name>-test)");
    const lfm3 = lfm3Module(b, target, optimize, xpu);
    for (test_programs) |name| {
        const mod = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/xpu/{s}.zig", .{name})), .target = target, .optimize = optimize, .link_libc = true });
        mod.addImport("xpu", xpu);
        mod.addImport("core", mods.core);
        mod.addImport("nemotron_xpu", mods.nemotron);
        mod.addImport("lfm3_xpu", lfm3);
        tests_step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = b.fmt("tf-xpu-{s}-test", .{name}), .root_module = mod }), .{}).step);
    }
}

/// Host unit tests of the Intel GPU runtime, the Nemotron family on it and its CLI (no GPU, no ocloc), on any host.
pub fn hostTests(b: *std.Build, step: *std.Build.Step) void {
    const host = b.graph.host;
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .optimize = .debug, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    const xpu = runtime(b, host, .debug, &.{}, zeModule(b, host, .debug), core, true);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const mods = family(b, host, .debug, xpu, core, lanes);
    const ze = xpu.import_table.get("ze").?;
    const tp_host = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = host, .optimize = .debug, .link_libc = true });
    tp_host.addImport("ze", ze);
    const empty = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n") });
    const qwen = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "xpu", .module = xpu }, .{ .name = "xpu_qwen27", .module = qwen }, .{ .name = "nemotron_xpu", .module = mods.nemotron } } });
    const gemma_native = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = host, .link_libc = true });
    gemma_native.addImport("core", mods.core);
    gemma_native.addImport("ze", ze);
    gemma_native.addImport("xpu_gemma4_kernels", empty);
    sources.addImport("gemma4_xpu", gemma_native);
    sources.addImport("lfm3_xpu", lfm3Module(b, b.graph.host, .debug, xpu));
    // the host test checks every family's admission, so it builds with both DPAS engines
    const source_options = b.addOptions();
    source_options.addOption(bool, "qwen27", true);
    source_options.addOption(bool, "gemma4", true);
    sources.addOptions("xpu_engine_options", source_options);
    const inventory = b.step("test-xpu-refusal-host", "Unknown-model inventory with and without DPAS, without devices");
    inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"capability audit: XPU unknown-model"} })).step);
    const no_dpas = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .link_libc = true });
    var imports = sources.import_table.iterator();
    while (imports.next()) |entry| no_dpas.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const no_dpas_options = b.addOptions();
    no_dpas_options.addOption(bool, "qwen27", false);
    no_dpas_options.addOption(bool, "gemma4", false);
    no_dpas.addOptions("xpu_engine_options", no_dpas_options);
    inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = no_dpas, .filters = &.{"capability audit: XPU unknown-model"} })).step);
    const source_tests = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"draft sources:"} }));
    b.step("test-slide-xpu-host", "Unsupported XPU learning refuses before device or checkpoint access").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"slide admission:"} })).step);
    // the Gemma 4 runner's shard header reader on core (gemma4/xpu_dev.zig), so its malformed inputs run
    const dev = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_dev.zig"), .target = host, .optimize = .debug, .link_libc = true });
    dev.addImport("core", mods.core);
    dev.addImport("ze", ze);
    const dev_tests = b.addRunArtifact(b.addTest(.{ .root_module = dev }));
    const draft_step = b.step("test-draft-xpu-host", "XPU draft source metadata and the Gemma 4 shard reader without devices or kernel compilation");
    draft_step.dependOn(&source_tests.step);
    draft_step.dependOn(&dev_tests.step);
    step.dependOn(&source_tests.step);
    step.dependOn(&dev_tests.step);
    // xpu/safetensors.zig's own tests, on the same `core`
    const st_tests = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/safetensors.zig"), .target = host, .imports = &.{.{ .name = "core", .module = core }} });
    for ([_]*std.Build.Module{ xpu, mods.nemotron, cliModule(b, host, .debug, xpu, mods), zeModule(b, host, .debug), st_tests }) |m| step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    // the Gemma 4 E4B runner's admission, over the family config (which takes `core` by name)
    const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_config.zig"), .target = host, .optimize = .debug });
    gemma4.addImport("core", core);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gemma4 })).step);
    // the Qwen27 runner's GDN FP64 reference (xpu/fp64_gdn.zig), which only the device runner otherwise compiles
    const gdn = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fp64_gdn.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const gdn_tests = b.addRunArtifact(b.addTest(.{ .root_module = gdn }));
    b.step("test-fp64-gdn-xpu-host", "The XPU GDN FP64 reference's bf16 rounding without devices or ocloc").dependOn(&gdn_tests.step);
    step.dependOn(&gdn_tests.step);
    // the Qwen27 runner's config.json check (xpu/qwen27_config.zig), which Runner.init makes before any load
    const shape = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_config.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const shape_tests = b.addRunArtifact(b.addTest(.{ .root_module = shape }));
    b.step("test-qwen27-config-xpu-host", "The XPU 27B runner's config.json shape and layer pattern without devices or ocloc").dependOn(&shape_tests.step);
    step.dependOn(&shape_tests.step);
    const tail_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu prompt tail:"} }));
    b.step("test-qwen27-prompt-tail-xpu-host", "The XPU 27B layer-63 prompt-tail plan without devices").dependOn(&tail_tests.step);
    step.dependOn(&tail_tests.step);
    // the device seam check is compiled on the host too; running it needs a B70 and a checkpoint
    const tail_test = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const tail_exe = b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test-host", .root_module = tail_test });
    b.step("compile-xpu-qwen27-tail-host", "Compile the XPU 27B prompt-tail device check without devices").dependOn(&tail_exe.step);
    const linux = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const core_linux = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    core_linux.addImport("gpu_memory", @import("gpu_memory.zig").module(b, linux));
    const ze_linux = zeModule(b, linux, .ReleaseFast);
    const tp_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    tp_linux.addImport("ze", ze_linux);
    const empty_linux = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n"), .target = linux });
    const tail_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze_linux }, .{ .name = "xpu_tp", .module = tp_linux }, .{ .name = "core", .module = core_linux }, .{ .name = "xpu_qwen27_kernels", .module = empty_linux } } });
    b.step("compile-xpu-qwen27-tail-linux", "Cross-compile the XPU 27B prompt-tail device check for Linux").dependOn(&b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test", .root_module = tail_linux }).step);
    // qwen4_exp's L0 host tests: the config gate on the real config.json, the n-gram ids, PLE spans,
    // the loader inventory against the FP4 index, HC math and the TP allreduce. No device, no ocloc.
    const q4_layers_host = b.createModule(.{ .root_source_file = b.path("zig/src/core/qwen35_layers.zig"), .target = host });
    const q4_geom = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = host, .optimize = .debug });
    const q4_host = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen4exp_host_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "qwen35_layers", .module = q4_layers_host }, .{ .name = "ngram_geometry", .module = q4_geom } } });
    const q4_tests = b.addRunArtifact(b.addTest(.{ .root_module = q4_host }));
    b.step("test-qwen4exp-host", "qwen4_exp L0: config gate, n-gram ids, PLE spans, inventory, HC and TP allreduce, without devices").dependOn(&q4_tests.step);
    step.dependOn(&q4_tests.step);
    // fn-copyfix: prompt-lookup copies on the code prompt (the harness's Q4_COPY lookup and the lane core's
    // SuffixLookup) over the chat-templated prompt and the server's greedy reproduction, without devices
    const copy_tok = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const copy_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const copy_host = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen4exp_copy_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "tokenizer", .module = copy_tok }, .{ .name = "lanes", .module = copy_lanes } } });
    const copy_tests = b.addRunArtifact(b.addTest(.{ .root_module = copy_host }));
    copy_tests.has_side_effects = true; // Q4_TEST_TOKENIZER / Q4_TEST_PCODE name files the cache does not see
    b.step("test-copy-code-host", "Prompt-lookup copies on the code prompt: the harness's and the lane core's lookups, without devices").dependOn(&copy_tests.step);
    step.dependOn(&copy_tests.step);
}

/// qwen4_exp's device images and host modules, for the diagnostic binary and the serving runner alike:
/// the qwen4exp kernels, ze, core, the fixture depth, the MoE routing glue (fn_route.cl), the CSF plane,
/// the 272-B tile packer and the NVFP4 expert kernel (fn_expert.cl, 8-row DPAS tile).
fn q4Imports(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, embedded_q4: *std.Build.Module, ze_mod: *std.Build.Module, core: *std.Build.Module, nly: usize, m: *std.Build.Module, tag: []const u8) void {
    m.addImport("xpu_qwen4_kernels", embedded_q4);
    m.addImport("ze", ze_mod);
    m.addImport("core", core);
    const opts = b.addOptions();
    opts.addOption(usize, "nly", nly);
    m.addOptions("q4_build", opts);
    const files_moe = b.addWriteFiles();
    const c2 = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
    c2.addFileArg(b.path("zig/kernels/xpu/fn_route.cl"));
    c2.addArgs(&.{ "-device", device, "-options", "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread", "-output_no_suffix", "-output", "fn_route", "-out_dir" });
    c2.setCwd(b.path("."));
    const dir2 = c2.addOutputDirectoryArg(b.fmt("ocloc-fn_route-{s}", .{tag}));
    _ = files_moe.addCopyFile(dir2.path(b, "fn_route.bin"), "fn_route.bin");
    m.addImport("fn_route_kernels", b.createModule(.{ .root_source_file = files_moe.add("xpu_fn_route_kernels.zig",
        \\pub const route align(8) = @embedFile("fn_route.bin").*;
    ), .target = target }));
    const fn_csf = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fn_csf.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    const fn_tile = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/nvfp4_tile.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "csf", .module = fn_csf }} });
    m.addImport("csf", fn_csf);
    m.addImport("nvfp4_tile", fn_tile);
    const files_x = b.addWriteFiles();
    const c3 = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
    c3.addFileArg(b.path("zig/kernels/xpu/fn_expert.cl"));
    c3.addArgs(&.{ "-device", device, "-options", "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DPASSROWS=8", "-output_no_suffix", "-output", "fn_expert8", "-out_dir" });
    c3.setCwd(b.path("."));
    const dir3 = c3.addOutputDirectoryArg(b.fmt("ocloc-fn_expert8-{s}", .{tag}));
    _ = files_x.addCopyFile(dir3.path(b, "fn_expert8.bin"), "fn_expert8.bin");
    // prompt chunks: 32-row passes (an expert with ~20 rows of a 1,024-row chunk read and decoded once, not 3 times)
    const c3p = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
    c3p.addFileArg(b.path("zig/kernels/xpu/fn_expert.cl"));
    c3p.addArgs(&.{ "-device", device, "-options", "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DPASSROWS=32", "-output_no_suffix", "-output", "fn_expert32", "-out_dir" });
    c3p.setCwd(b.path("."));
    const dir3p = c3p.addOutputDirectoryArg(b.fmt("ocloc-fn_expert32-{s}", .{tag}));
    _ = files_x.addCopyFile(dir3p.path(b, "fn_expert32.bin"), "fn_expert32.bin");
    // prompt-chunk variants (Q4_EXP_PV): rows a pass x activations staged a slice; KS divides 640 and 2560
    const pvs = [_]struct { name: []const u8, defs: []const u8 }{
        .{ .name = "fn_expert_p32k320", .defs = " -DPASSROWS=32 -DKS=320" },
        .{ .name = "fn_expert_p32k640", .defs = " -DPASSROWS=32 -DKS=640" },
        .{ .name = "fn_expert_p24k128", .defs = " -DPASSROWS=24" },
        .{ .name = "fn_expert_p24k320", .defs = " -DPASSROWS=24 -DKS=320" },
        // attribution (Q4_EXP_SHADOW: launched on the real items before the served kernel, which overwrites them)
        .{ .name = "fn_expert_abl_nodpas", .defs = " -DPASSROWS=32 -DABL_NODPAS -DPASS_SPLIT" },
        .{ .name = "fn_expert_abl_now", .defs = " -DPASSROWS=32 -DABL_NOW -DPASS_SPLIT" },
        .{ .name = "fn_expert_abl_nostage", .defs = " -DPASSROWS=32 -DABL_NOSTAGE -DPASS_SPLIT" },
        .{ .name = "fn_expert_pre32", .defs = " -DPASSROWS=32 -DPRESCALE" },
        .{ .name = "fn_expert_pad40", .defs = " -DPASSROWS=32 -DAROWS_PAD=40" },
        // v2 (fn_expert_px: no activation staging, 2 blocks a sub-group, the item's m8 tiles only)
        .{ .name = "fn_expert_px", .defs = " -DPASSROWS=32 -DPX" },
        // the served kernel with each item's passes spread over a y grid of work-groups (Q4_EXP_PV=py)
        .{ .name = "fn_expert_py", .defs = " -DPASSROWS=32 -DPASS_SPLIT" },
        // the pass split over a contiguous activation plane, A by 2D block reads (Q4_EXP_GX)
        .{ .name = "fn_expert_gx", .defs = " -DPASSROWS=32 -DGX" },
        .{ .name = "fn_expert_gx64", .defs = " -DPASSROWS=32 -DGX -DGXR=64" },
        // fn_expert_gx2 / fn_expert_gxgu with B pre-scaled in fp16 and the fp32 fold once a k32 group (Q4_GX_PRE32)
        .{ .name = "fn_expert_gxp32", .defs = " -DPASSROWS=32 -DGX -DGXPRE32" },
        // ... with the next slice's weights and a k32 group's A tiles loaded ahead (Q4_GX_PF; same bits; with GXPRE32
        // fn_expert_gxgu spills 7 KB, so the two are not combined)
        .{ .name = "fn_expert_gxpf", .defs = " -DPASSROWS=32 -DGX -DGXPF" },
        // ... with B from a 256-entry byte -> half2 table in SLM (GXB) and/or the pass tiered by its live m8 tiles (GXTIER:
        // no branch between a k16's DPAS and folds); Q4_GX_B=1 / t / t0 / tr4; same bits
        .{ .name = "fn_expert_gxb", .defs = " -DPASSROWS=32 -DGX -DGXPF -DGXB" },
        .{ .name = "fn_expert_gxbt", .defs = " -DPASSROWS=32 -DGX -DGXPF -DGXB -DGXTIER" },
        .{ .name = "fn_expert_gxt", .defs = " -DPASSROWS=32 -DGX -DGXPF -DGXTIER" },
        .{ .name = "fn_expert_gxbtr4", .defs = " -DPASSROWS=32 -DGX -DGXPF -DGXB -DGXTIER -DGXB_REP=4" },
        // ... gxbt with the scales' uniform path (GXU), the first slice's weights prefetched before the barrier (GXP0) and
        // the next k32 group's A tiles prefetched (GXAP); and GXW: the weights one k32 group ahead in registers in place
        // of GXPF's next-slice buffers (gxgu's DPAS get their own destinations), w0 without GXAP; Q4_GX_B=ua / w / w0;
        // same bits
        .{ .name = "fn_expert_gxbtua", .defs = " -DPASSROWS=32 -DGX -DGXPF -DGXB -DGXTIER -DGXU -DGXP0 -DGXAP" },
        .{ .name = "fn_expert_gxbtw", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXAP -DGXW" },
        .{ .name = "fn_expert_gxbtw0", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXW" },
        // fn_expert_gx2 variants on w0 (Q4_GX2V; the same bits): A tiles one k32 group ahead (GXA1), two column blocks a
        // sub-group (GX2N), both, and w0 / w0 + GXA1 in 128-register mode (twice the resident threads; gx2 only is taken
        // from those, their gxgu is never loaded)
        .{ .name = "fn_expert_gxbtw0a", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXW -DGXA1" },
        .{ .name = "fn_expert_gxbtw0n", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXW -DGX2N" },
        .{ .name = "fn_expert_gxbtw0na", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXW -DGX2N -DGXA1" },
        .{ .name = "fn_expert_gxbtw0g", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXW -DGRF128" },
        .{ .name = "fn_expert_gxbtw0ag", .defs = " -DPASSROWS=32 -DGX -DGXB -DGXTIER -DGXU -DGXP0 -DGXW -DGXA1 -DGRF128" },
        // decode experts with 8 k32 tiles loaded ahead (Q4_KX_Q=8; same bits)
        .{ .name = "fn_expert8q8", .defs = " -DPASSROWS=8 -DKXQ=8" },
        // the decode experts in 128-register mode (twice the threads an EU; Q4_KX_Q=g128; same bits)
        .{ .name = "fn_expert8g128", .defs = " -DPASSROWS=8 -DGRF128" },
        // fn_expert_kxv_gu / _dn (Q4_KXV): fn_expert_kx1's sums at fewer instructions; B by ALU or the byte table
        .{ .name = "fn_expert_kxv", .defs = " -DPASSROWS=8 -DKXV" },
        .{ .name = "fn_expert_kxv_pf2", .defs = " -DPASSROWS=8 -DKXV -DKXV_PF=2" },
        .{ .name = "fn_expert_kxv_b1", .defs = " -DPASSROWS=8 -DKXV -DKXV_B=1" },
        .{ .name = "fn_expert_kxv_b1r4", .defs = " -DPASSROWS=8 -DKXV -DKXV_B=1 -DKXV_BREP=4" },
        .{ .name = "fn_expert_kxv_b1r16", .defs = " -DPASSROWS=8 -DKXV -DKXV_B=1 -DKXV_BREP=16" },
        .{ .name = "fn_expert_kxv_b1pf2", .defs = " -DPASSROWS=8 -DKXV -DKXV_B=1 -DKXV_PF=2" },
        .{ .name = "fn_expert_kxv_b1db", .defs = " -DPASSROWS=8 -DKXV -DKXV_B=1 -DKXV_DB" },
        .{ .name = "fn_expert_kxv_b2r16", .defs = " -DPASSROWS=8 -DKXV -DKXV_B=2 -DKXV_BREP=16" },
    };
    for (pvs) |pv| {
        const c = b.addSystemCommand(&.{ ocloc, "compile", "-file" });
        c.addFileArg(b.path("zig/kernels/xpu/fn_expert.cl"));
        const grf: []const u8 = if (std.mem.indexOf(u8, pv.defs, "GRF128") != null) "128" else "256";
        c.addArgs(&.{ "-device", device, "-options", b.fmt("-cl-std=CL3.0 -cl-intel-{s}-GRF-per-thread{s}", .{ grf, pv.defs }), "-output_no_suffix", "-output", pv.name, "-out_dir" });
        c.setCwd(b.path("."));
        const dir = c.addOutputDirectoryArg(b.fmt("ocloc-{s}-{s}", .{ pv.name, tag }));
        _ = files_x.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{pv.name})), b.fmt("{s}.bin", .{pv.name}));
    }
    m.addImport("fn_moe_kernels", b.createModule(.{ .root_source_file = files_x.add("xpu_fn_moe_kernels.zig",
        \\pub const expert8 align(8) = @embedFile("fn_expert8.bin").*;
        \\pub const expert32 align(8) = @embedFile("fn_expert32.bin").*;
        \\pub const expert_p32k320 align(8) = @embedFile("fn_expert_p32k320.bin").*;
        \\pub const expert_p32k640 align(8) = @embedFile("fn_expert_p32k640.bin").*;
        \\pub const expert_p24k128 align(8) = @embedFile("fn_expert_p24k128.bin").*;
        \\pub const expert_p24k320 align(8) = @embedFile("fn_expert_p24k320.bin").*;
        \\pub const expert_abl_nodpas align(8) = @embedFile("fn_expert_abl_nodpas.bin").*;
        \\pub const expert_abl_now align(8) = @embedFile("fn_expert_abl_now.bin").*;
        \\pub const expert_abl_nostage align(8) = @embedFile("fn_expert_abl_nostage.bin").*;
        \\pub const expert_pre32 align(8) = @embedFile("fn_expert_pre32.bin").*;
        \\pub const expert_pad40 align(8) = @embedFile("fn_expert_pad40.bin").*;
        \\pub const expert_px align(8) = @embedFile("fn_expert_px.bin").*;
        \\pub const expert_py align(8) = @embedFile("fn_expert_py.bin").*;
        \\pub const expert_gx align(8) = @embedFile("fn_expert_gx.bin").*;
        \\pub const expert_gx64 align(8) = @embedFile("fn_expert_gx64.bin").*;
        \\pub const expert_gxp32 align(8) = @embedFile("fn_expert_gxp32.bin").*;
        \\pub const expert_gxpf align(8) = @embedFile("fn_expert_gxpf.bin").*;
        \\pub const expert_gxb align(8) = @embedFile("fn_expert_gxb.bin").*;
        \\pub const expert_gxbt align(8) = @embedFile("fn_expert_gxbt.bin").*;
        \\pub const expert_gxt align(8) = @embedFile("fn_expert_gxt.bin").*;
        \\pub const expert_gxbtr4 align(8) = @embedFile("fn_expert_gxbtr4.bin").*;
        \\pub const expert_gxbtua align(8) = @embedFile("fn_expert_gxbtua.bin").*;
        \\pub const expert_gxbtw align(8) = @embedFile("fn_expert_gxbtw.bin").*;
        \\pub const expert_gxbtw0 align(8) = @embedFile("fn_expert_gxbtw0.bin").*;
        \\pub const expert_gxbtw0a align(8) = @embedFile("fn_expert_gxbtw0a.bin").*;
        \\pub const expert_gxbtw0n align(8) = @embedFile("fn_expert_gxbtw0n.bin").*;
        \\pub const expert_gxbtw0na align(8) = @embedFile("fn_expert_gxbtw0na.bin").*;
        \\pub const expert_gxbtw0g align(8) = @embedFile("fn_expert_gxbtw0g.bin").*;
        \\pub const expert_gxbtw0ag align(8) = @embedFile("fn_expert_gxbtw0ag.bin").*;
        \\pub const expert8q8 align(8) = @embedFile("fn_expert8q8.bin").*;
        \\pub const expert8g128 align(8) = @embedFile("fn_expert8g128.bin").*;
        \\pub const expert_kxv align(8) = @embedFile("fn_expert_kxv.bin").*;
        \\pub const expert_kxv_pf2 align(8) = @embedFile("fn_expert_kxv_pf2.bin").*;
        \\pub const expert_kxv_b1 align(8) = @embedFile("fn_expert_kxv_b1.bin").*;
        \\pub const expert_kxv_b1r4 align(8) = @embedFile("fn_expert_kxv_b1r4.bin").*;
        \\pub const expert_kxv_b1r16 align(8) = @embedFile("fn_expert_kxv_b1r16.bin").*;
        \\pub const expert_kxv_b1pf2 align(8) = @embedFile("fn_expert_kxv_b1pf2.bin").*;
        \\pub const expert_kxv_b1db align(8) = @embedFile("fn_expert_kxv_b1db.bin").*;
        \\pub const expert_kxv_b2r16 align(8) = @embedFile("fn_expert_kxv_b2r16.bin").*;
    ), .target = target }));
}
