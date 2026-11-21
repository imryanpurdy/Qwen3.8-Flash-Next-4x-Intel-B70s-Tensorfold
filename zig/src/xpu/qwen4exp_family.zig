//! qwen4_exp_text's admission entry: the model type and weight format the XPU engine advertises, and
//! the checkpoint's shape, kept out of `native/xpu.zig` so a host test can check them without the
//! engine's device code.
const std = @import("std");

pub const model_type = "qwen4_exp_text";

/// The checkpoint's quantisation: 4-bit NVFP4 routed experts and MXFP8 elsewhere (ModelOpt W4A16),
/// `weight_scale_encoding: csf`. The CSF decode belongs to the loader's NVFP4 path.
pub const formats = [_][]const u8{"nvfp4-mxfp8-modelopt"};

/// The text model, or the checkpoint's multimodal wrapper (`qwen4_exp`, its text_config the text model):
/// the XPU engine reads the text tower only.
pub fn accepts(mt: []const u8) bool {
    return std.mem.eql(u8, mt, model_type) or std.mem.eql(u8, mt, "qwen4_exp");
}

const t = std.testing;

test "family: qwen4_exp_text is advertised with its one format" {
    try t.expect(accepts("qwen4_exp_text"));
    try t.expect(accepts("qwen4_exp"));
    try t.expect(!accepts("qwen3_5"));
    try t.expect(!accepts("qwen4_exp_text "));
    try t.expectEqualStrings("qwen4_exp_text", model_type);
    try t.expectEqual(@as(usize, 1), formats.len);
    try t.expectEqualStrings("nvfp4-mxfp8-modelopt", formats[0]);
}
