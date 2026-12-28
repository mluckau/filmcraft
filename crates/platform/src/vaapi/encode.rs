//! VA-API H.264 encoding for Export (Linux: Intel, AMD and other Mesa / vendor drivers).
//!
//! [`factory`] is registered with `filmcraft_export::register_encoder`. It takes an H.264 export
//! when Export ▸ Hardware encoding is Auto and VA-API can encode what the settings ask for (VBR or
//! CBR, progressive 8-bit 4:2:0 BT.709 SDR, one pass, not all-intra, not MXF, even dimensions);
//! everything else is declined and the built-in software encoder runs, as before. A hardware
//! encoder that fails in the middle of an export ends it with an error: the stream cannot be
//! finished in software.
//!
//! The host side ([`Config`], the SPS / PPS / slice-header writers and the parameter buffers) is
//! safe code and tested on every system; [`super::va::EncSession`] is the libva FFI layer. Pictures
//! go from the export's RGBA through the same BT.709 limited 4:2:0 conversion as the software
//! encoder into NV12 input surfaces, the driver encodes them into reconstructed surfaces that
//! later P pictures reference, and the Annex B output comes back as length-prefixed samples for
//! the `avcC` built from our own parameter sets.

use std::sync::OnceLock;

use filmcraft_export::{
    BitrateMode, ColorSignal, EncodedPacket, EncoderFrame, ExportError, ExportSettings, FieldOrder, Format, H264Pass, H264Profile, HardwareEncoding, Result,
    VideoEncoder,
};
use filmcraft_isobmff::{AvcConfig, SampleEntry};
use filmcraft_time::FrameRate;

use super::ffi;
use super::va::{ENC_SURFACES, EncFrame, EncHeaders, EncSession};

/// H.264 profiles this encoder writes (8-bit 4:2:0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Baseline,
    Main,
    High,
}

impl Profile {
    fn idc(self) -> u32 {
        match self {
            Profile::Baseline => 66,
            Profile::Main => 77,
            Profile::High => 100,
        }
    }
    fn constraint_byte(self) -> u32 {
        // constraint_set1_flag with profile_idc 66 is Constrained Baseline
        match self {
            Profile::Baseline => 0x40,
            Profile::Main | Profile::High => 0,
        }
    }
    fn va_profile(self) -> ffi::VAProfile {
        match self {
            Profile::Baseline => ffi::VAProfileH264ConstrainedBaseline,
            Profile::Main => ffi::VAProfileH264Main,
            Profile::High => ffi::VAProfileH264High,
        }
    }
    fn entropy_coding(self) -> bool {
        self != Profile::Baseline
    }
    fn transform_8x8(self) -> bool {
        self == Profile::High
    }
}

/// Everything the encoder needs to know about the stream.
#[derive(Clone, Debug)]
pub(crate) struct Config {
    pub width: u32,
    pub height: u32,
    pub mb_w: u32,
    pub mb_h: u32,
    pub profile: Profile,
    pub level_idc: u8,
    /// Frame rate numerator and denominator, validated to fit `u32`.
    pub fps: (u32, u32),
    /// `time_scale = 2 * fps.num` for the VUI timing info.
    pub time_scale: u32,
    pub bitrate_kbps: u32,
    pub max_bitrate_kbps: u32,
    pub cbr: bool,
    pub keyint: u32,
    /// Frame rate for `VAEncMiscParameterFrameRate` (numerator low 16 bits, denominator high 16).
    pub framerate: u32,
    /// SPS NAL with 4-byte start code and emulation prevention bytes.
    pub sps: Vec<u8>,
    /// PPS NAL with 4-byte start code and emulation prevention bytes.
    pub pps: Vec<u8>,
}

/// The H.264 levels of Table A-1: `(level_idc, max frame size in MBs, max MBs per second, max
/// bitrate in kbit/s for Baseline / Main / Extended)`.
const LEVELS: [(u8, u64, u64, u32); 19] = [
    (10, 99, 1485, 64),
    (11, 396, 3000, 192),
    (12, 396, 6000, 384),
    (13, 396, 11880, 768),
    (20, 396, 11880, 2000),
    (21, 792, 19800, 4000),
    (22, 1620, 20250, 4000),
    (30, 1620, 40500, 10000),
    (31, 3600, 108000, 14000),
    (32, 5120, 216000, 20000),
    (40, 8192, 245760, 20000),
    (41, 8192, 245760, 50000),
    (42, 8704, 522240, 50000),
    (50, 22080, 589824, 135000),
    (51, 36864, 983040, 240000),
    (52, 36864, 2073600, 240000),
    (60, 139264, 4177920, 240000),
    (61, 139264, 8355840, 480000),
    (62, 139264, 16711680, 800000),
];

/// The lowest H.264 level that fits the picture size, frame rate and peak bitrate.
fn required_level(mb_w: u32, mb_h: u32, fps: (u32, u32), max_kbps: u32, high: bool) -> Option<u8> {
    let frame_mbs = u64::from(mb_w) * u64::from(mb_h);
    let mbps = frame_mbs as f64 * f64::from(fps.0) / f64::from(fps.1);
    for &(level, max_fs, max_mbps, max_br) in &LEVELS {
        // High profile has 1.25 times the Baseline / Main bitrate limit (Table A-1)
        let bitrate_limit = if high { u64::from(max_br) * 5 / 4 } else { u64::from(max_br) };
        if frame_mbs <= max_fs && mbps <= max_mbps as f64 && u64::from(max_kbps) <= bitrate_limit {
            return Some(level);
        }
    }
    None
}

/// The 16-bit rational frame rate field of `VAEncMiscParameterFrameRate`; very high rates are
/// scaled down to fit its two 16-bit halves.
fn framerate_field(num: u32, den: u32) -> Option<u32> {
    if num == 0 || den == 0 {
        return None;
    }
    if num <= 0xffff && den <= 0xffff {
        return Some((den << 16) | num);
    }
    let fps = f64::from(num) / f64::from(den);
    for scale in [1000u32, 100, 10, 1] {
        let n = (fps * f64::from(scale)).round();
        if (1.0..=65_535.0).contains(&n) {
            return Some((scale << 16) | n as u32);
        }
    }
    None
}

/// Why VA-API does not take this export (the software encoder does), or the encoder's settings.
pub(crate) fn config(format: Format, w: u32, h: u32, rate: FrameRate, s: &ExportSettings) -> std::result::Result<Config, String> {
    if format != Format::H264 {
        return Err("only H.264".into());
    }
    if s.format.is_mxf() {
        return Err("MXF carries an Annex B stream".into());
    }
    if s.signal != ColorSignal::default() {
        return Err(format!("the colour signal {:?} (VA-API H.264 writes BT.709 SDR only)", s.signal));
    }
    if !matches!(s.h264_pass, H264Pass::Single) || s.bitrate_mode == BitrateMode::Vbr2Pass {
        return Err("two-pass VBR".into());
    }
    if s.bitrate_mode == BitrateMode::Crf {
        return Err("CRF (constant quality)".into());
    }
    if s.bitrate_mode == BitrateMode::Cqp {
        return Err("CQP (constant quantizer)".into());
    }
    if s.h264_intra_only {
        return Err("all-intra H.264".into());
    }
    if s.pixel_aspect.is_some_and(|(n, d)| n != d) {
        return Err("non-square pixels".into());
    }
    if s.field_order != FieldOrder::Progressive {
        return Err("interlaced output".into());
    }
    if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err("VA-API needs nonzero even dimensions".into());
    }
    if w > u32::from(u16::MAX) || h > u32::from(u16::MAX) {
        return Err(format!("{w}x{h} does not fit an MP4 sample entry"));
    }
    if rate.num <= 0 || rate.den <= 0 || rate.num > i64::from(u32::MAX) || rate.den > i64::from(u32::MAX) {
        return Err("frame rate".into());
    }
    let (Ok(num), Ok(den)) = (u32::try_from(rate.num), u32::try_from(rate.den)) else {
        return Err("frame rate".into());
    };
    let time_scale = num.checked_mul(2).ok_or("frame rate")?;
    let framerate = framerate_field(num, den).ok_or("frame rate")?;
    let profile = match s.h264_profile {
        H264Profile::Baseline => Profile::Baseline,
        H264Profile::Main => Profile::Main,
        H264Profile::High => Profile::High,
        // 10-bit H.264 is the built-in encoder's
        H264Profile::High10 => return Err("High 10".into()),
    };
    let kbps = s.bitrate_kbps.max(100);
    let max_kbps = s.max_bitrate_kbps.filter(|m| *m >= kbps).unwrap_or_else(|| kbps.saturating_add(kbps / 2));
    let cbr = s.bitrate_mode == BitrateMode::Cbr;
    let fps = f64::from(num) / f64::from(den);
    let keyint = s.keyframe_distance.filter(|k| *k > 0).unwrap_or_else(|| (fps * 2.0).round().max(1.0) as u32);
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let needed =
        required_level(mb_w, mb_h, (num, den), max_kbps, profile == Profile::High).ok_or("picture size / frame rate / bitrate exceeds every H.264 level")?;
    let level_idc = match s.h264_level {
        Some(level) => {
            if level > 62 {
                return Err("H.264 level".into());
            }
            level.max(needed)
        }
        None => needed,
    };
    let mut cfg = Config {
        width: w,
        height: h,
        mb_w,
        mb_h,
        profile,
        level_idc,
        fps: (num, den),
        time_scale,
        bitrate_kbps: kbps,
        max_bitrate_kbps: max_kbps,
        cbr,
        keyint,
        framerate,
        sps: Vec::new(),
        pps: Vec::new(),
    };
    cfg.sps = build_sps(&cfg);
    cfg.pps = build_pps(cfg.profile);
    Ok(cfg)
}

/// MSB-first bit writer for the SPS, PPS and slice header RBSP.
struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self { bytes: Vec::new(), bits: 0 }
    }
    fn bit(&mut self, set: bool) {
        if self.bits.is_multiple_of(8) {
            self.bytes.push(0);
        }
        if set && let Some(last) = self.bytes.last_mut() {
            *last |= 0x80 >> (self.bits % 8);
        }
        self.bits += 1;
    }
    fn bits(&mut self, value: u32, count: u32) {
        for shift in (0..count).rev() {
            self.bit((value >> shift) & 1 != 0);
        }
    }
    fn ue(&mut self, value: u32) {
        let x = u64::from(value) + 1;
        let len = 64 - x.leading_zeros();
        for _ in 0..len - 1 {
            self.bit(false);
        }
        for shift in (0..len).rev() {
            self.bit((x >> shift) & 1 != 0);
        }
    }
    fn se(&mut self, value: i32) {
        let code = if value <= 0 { u64::from(value.unsigned_abs()) * 2 } else { u64::from(value.unsigned_abs()) * 2 - 1 };
        let x = code + 1;
        let len = 64 - x.leading_zeros();
        for _ in 0..len - 1 {
            self.bit(false);
        }
        for shift in (0..len).rev() {
            self.bit((x >> shift) & 1 != 0);
        }
    }
    fn trailing(&mut self) {
        self.bit(true);
        while !self.bits.is_multiple_of(8) {
            self.bit(false);
        }
    }
    fn into_rbsp(self) -> Vec<u8> {
        self.bytes
    }
}

/// Insert emulation prevention bytes into an RBSP.
fn escape_rbsp(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 4);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// A NAL unit with a 4-byte start code and emulation prevention bytes: the packed-header form.
fn wrap_nal(header: u8, rbsp: &[u8]) -> Vec<u8> {
    let escaped = escape_rbsp(rbsp);
    let mut out = Vec::with_capacity(5 + escaped.len());
    out.extend_from_slice(&[0, 0, 0, 1, header]);
    out.extend_from_slice(&escaped);
    out
}

fn build_sps(cfg: &Config) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.bits(cfg.profile.idc(), 8);
    w.bits(cfg.profile.constraint_byte(), 8);
    w.bits(u32::from(cfg.level_idc), 8);
    w.ue(0); // seq_parameter_set_id
    if cfg.profile == Profile::High {
        w.ue(1); // chroma_format_idc (4:2:0)
        w.ue(0); // bit_depth_luma_minus8
        w.ue(0); // bit_depth_chroma_minus8
        w.bit(false); // qpprime_y_zero_transform_bypass_flag
        w.bit(false); // seq_scaling_matrix_present_flag
    }
    w.ue(4); // log2_max_frame_num_minus4 (8-bit frame_num)
    w.ue(2); // pic_order_cnt_type (no POC fields; no B-frames)
    w.ue(1); // max_num_ref_frames
    w.bit(false); // gaps_in_frame_num_value_allowed_flag
    w.ue(cfg.mb_w - 1);
    w.ue(cfg.mb_h - 1);
    w.bit(true); // frame_mbs_only_flag
    w.bit(true); // direct_8x8_inference_flag
    let crop_r = (cfg.mb_w * 16 - cfg.width) / 2;
    let crop_b = (cfg.mb_h * 16 - cfg.height) / 2;
    if crop_r > 0 || crop_b > 0 {
        w.bit(true);
        w.ue(0); // crop_left
        w.ue(crop_r);
        w.ue(0); // crop_top
        w.ue(crop_b);
    } else {
        w.bit(false);
    }
    // VUI: BT.709 limited range, timing info, fixed frame rate
    w.bit(true); // vui_parameters_present_flag
    w.bit(false); // aspect_ratio_info_present_flag
    w.bit(false); // overscan_info_present_flag
    w.bit(true); // video_signal_type_present_flag
    w.bits(5, 3); // video_format (unspecified)
    w.bit(false); // video_full_range_flag (limited)
    w.bit(true); // colour_description_present_flag
    w.bits(1, 8); // colour_primaries (BT.709)
    w.bits(1, 8); // transfer_characteristics (BT.709)
    w.bits(1, 8); // matrix_coefficients (BT.709)
    w.bit(false); // chroma_loc_info_present_flag
    w.bit(true); // timing_info_present_flag
    w.bits(cfg.fps.1, 32); // num_units_in_tick
    w.bits(cfg.time_scale, 32);
    w.bit(true); // fixed_frame_rate_flag
    w.bit(false); // nal_hrd_parameters_present_flag
    w.bit(false); // vcl_hrd_parameters_present_flag
    w.bit(false); // pic_struct_present_flag
    w.bit(false); // bitstream_restriction_flag
    w.trailing();
    wrap_nal(0x67, &w.into_rbsp())
}

fn build_pps(profile: Profile) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.ue(0); // pic_parameter_set_id
    w.ue(0); // seq_parameter_set_id
    w.bit(profile.entropy_coding()); // entropy_coding_mode_flag (CABAC except Baseline)
    w.bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.ue(0); // num_slice_groups_minus1
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.bit(false); // weighted_pred_flag
    w.bits(0, 2); // weighted_bipred_idc
    w.se(0); // pic_init_qp_minus26
    w.se(0); // pic_init_qs_minus26
    w.se(0); // chroma_qp_index_offset
    w.bit(false); // deblocking_filter_control_present_flag
    w.bit(false); // constrained_intra_pred_flag
    w.bit(false); // redundant_pic_cnt_present_flag
    if profile == Profile::High {
        w.bit(true); // transform_8x8_mode_flag
        w.bit(false); // pic_scaling_matrix_present_flag
        w.se(0); // second_chroma_qp_index_offset
    }
    w.trailing();
    wrap_nal(0x68, &w.into_rbsp())
}

/// The packed slice header (`VAEncPackedHeaderSlice`): start code, NAL header, slice_header()
/// syntax and rbsp trailing bits, plus its length in bits.
fn build_slice_header(cfg: &Config, key: bool, frame_num: u16, idr_id: u16) -> (Vec<u8>, u32) {
    let mut w = BitWriter::new();
    w.ue(0); // first_mb_in_slice
    w.ue(if key { 2 } else { 0 }); // slice_type: I or P
    w.ue(0); // pic_parameter_set_id
    w.bits(u32::from(frame_num & 0xff), 8); // log2_max_frame_num_minus4 = 4
    if key {
        w.ue(u32::from(idr_id)); // idr_pic_id
    } else {
        w.bit(false); // num_ref_idx_active_override_flag
        w.bit(false); // ref_pic_list_modification_flag_l0
    }
    if key {
        w.bit(false); // no_output_of_prior_pics_flag
        w.bit(false); // long_term_reference_flag
    } else {
        w.bit(false); // adaptive_ref_pic_marking_mode_flag
        if cfg.profile.entropy_coding() {
            w.ue(0); // cabac_init_idc
        }
    }
    w.se(0); // slice_qp_delta
    w.trailing();
    let nal = wrap_nal(if key { 0x65 } else { 0x41 }, &w.into_rbsp());
    let bits = u32::try_from(nal.len()).ok().and_then(|n| n.checked_mul(8)).unwrap_or(u32::MAX);
    (nal, bits)
}

fn build_sequence(cfg: &Config) -> ffi::VAEncSequenceParameterBufferH264 {
    let seq_fields = ffi::pack_bits(&[
        (1, 2), // chroma_format_idc
        (1, 1), // frame_mbs_only_flag
        (0, 1), // mb_adaptive_frame_field_flag
        (0, 1), // seq_scaling_matrix_present_flag
        (1, 1), // direct_8x8_inference_flag
        (4, 4), // log2_max_frame_num_minus4
        (2, 2), // pic_order_cnt_type
        (0, 4), // log2_max_pic_order_cnt_lsb_minus4
        (0, 1), // delta_pic_order_always_zero_flag
    ]);
    let vui_fields = ffi::pack_bits(&[
        (0, 1),  // aspect_ratio_info_present_flag
        (1, 1),  // timing_info_present_flag
        (0, 1),  // bitstream_restriction_flag
        (15, 5), // log2_max_mv_length_horizontal
        (15, 5), // log2_max_mv_length_vertical
        (1, 1),  // fixed_frame_rate_flag
        (0, 1),  // low_delay_hrd_flag
        (1, 1),  // motion_vectors_over_pic_boundaries_flag
        (0, 16), // reserved
    ]);
    let crop_r = (cfg.mb_w * 16 - cfg.width) / 2;
    let crop_b = (cfg.mb_h * 16 - cfg.height) / 2;
    ffi::VAEncSequenceParameterBufferH264 {
        seq_parameter_set_id: 0,
        level_idc: cfg.level_idc,
        intra_period: cfg.keyint,
        intra_idr_period: cfg.keyint,
        ip_period: 1,
        bits_per_second: cfg.bitrate_kbps.saturating_mul(1000),
        max_num_ref_frames: 1,
        picture_width_in_mbs: cfg.mb_w as u16,
        picture_height_in_mbs: cfg.mb_h as u16,
        seq_fields,
        bit_depth_luma_minus8: 0,
        bit_depth_chroma_minus8: 0,
        num_ref_frames_in_pic_order_cnt_cycle: 0,
        offset_for_non_ref_pic: 0,
        offset_for_top_to_bottom_field: 0,
        offset_for_ref_frame: [0; 256],
        frame_cropping_flag: u8::from(crop_r > 0 || crop_b > 0),
        frame_crop_left_offset: 0,
        frame_crop_right_offset: crop_r,
        frame_crop_top_offset: 0,
        frame_crop_bottom_offset: crop_b,
        vui_parameters_present_flag: 1,
        vui_fields,
        aspect_ratio_idc: 0,
        sar_width: 0,
        sar_height: 0,
        num_units_in_tick: cfg.fps.1,
        time_scale: cfg.time_scale,
        va_reserved: [0; 4],
    }
}

fn reference_picture(id: ffi::VASurfaceID, frame_num: u16) -> ffi::VAPictureH264 {
    ffi::VAPictureH264 {
        picture_id: id,
        frame_idx: u32::from(frame_num),
        flags: ffi::VA_PICTURE_H264_SHORT_TERM_REFERENCE,
        TopFieldOrderCnt: 0,
        BottomFieldOrderCnt: 0,
        va_reserved: [0; 4],
    }
}

fn build_picture(
    cfg: &Config,
    recon: ffi::VASurfaceID,
    frame_num: u16,
    key: bool,
    reference: Option<(ffi::VASurfaceID, u16)>,
) -> ffi::VAEncPictureParameterBufferH264 {
    let mut refs = [ffi::VAPictureH264::INVALID; 16];
    if let Some((id, fn_)) = reference {
        refs[0] = reference_picture(id, fn_);
    }
    let pic_fields = ffi::pack_bits(&[
        (u32::from(key), 1),                          // idr_pic_flag
        (1, 2),                                       // reference_pic_flag
        (u32::from(cfg.profile.entropy_coding()), 1), // entropy_coding_mode_flag
        (0, 1),                                       // weighted_pred_flag
        (0, 2),                                       // weighted_bipred_idc
        (0, 1),                                       // constrained_intra_pred_flag
        (u32::from(cfg.profile.transform_8x8()), 1),  // transform_8x8_mode_flag
        (0, 1),                                       // deblocking_filter_control_present_flag
        (0, 1),                                       // redundant_pic_cnt_present_flag
        (0, 1),                                       // pic_order_present_flag
        (0, 1),                                       // pic_scaling_matrix_present_flag
    ]);
    ffi::VAEncPictureParameterBufferH264 {
        CurrPic: ffi::VAPictureH264 {
            picture_id: recon,
            frame_idx: u32::from(frame_num),
            flags: 0,
            TopFieldOrderCnt: 0,
            BottomFieldOrderCnt: 0,
            va_reserved: [0; 4],
        },
        ReferenceFrames: refs,
        coded_buf: ffi::VA_INVALID_ID,
        pic_parameter_set_id: 0,
        seq_parameter_set_id: 0,
        last_picture: 0,
        frame_num,
        pic_init_qp: 26,
        num_ref_idx_l0_active_minus1: 0,
        num_ref_idx_l1_active_minus1: 0,
        chroma_qp_index_offset: 0,
        second_chroma_qp_index_offset: 0,
        pic_fields,
        va_reserved: [0; 4],
    }
}

fn build_slice(cfg: &Config, idr_id: u16, key: bool, reference: Option<(ffi::VASurfaceID, u16)>) -> ffi::VAEncSliceParameterBufferH264 {
    let mut list0 = [ffi::VAPictureH264::INVALID; 32];
    if let Some((id, fn_)) = reference {
        list0[0] = reference_picture(id, fn_);
    }
    ffi::VAEncSliceParameterBufferH264 {
        macroblock_address: 0,
        num_macroblocks: cfg.mb_w.saturating_mul(cfg.mb_h),
        macroblock_info: ffi::VA_INVALID_ID,
        slice_type: if key { 2 } else { 0 },
        pic_parameter_set_id: 0,
        idr_pic_id: idr_id,
        pic_order_cnt_lsb: 0,
        delta_pic_order_cnt_bottom: 0,
        delta_pic_order_cnt: [0; 2],
        direct_spatial_mv_pred_flag: 0,
        num_ref_idx_active_override_flag: 0,
        num_ref_idx_l0_active_minus1: 0,
        num_ref_idx_l1_active_minus1: 0,
        RefPicList0: list0,
        RefPicList1: [ffi::VAPictureH264::INVALID; 32],
        luma_log2_weight_denom: 0,
        chroma_log2_weight_denom: 0,
        luma_weight_l0_flag: 0,
        luma_weight_l0: [0; 32],
        luma_offset_l0: [0; 32],
        chroma_weight_l0_flag: 0,
        chroma_weight_l0: [[0; 2]; 32],
        chroma_offset_l0: [[0; 2]; 32],
        luma_weight_l1_flag: 0,
        luma_weight_l1: [0; 32],
        luma_offset_l1: [0; 32],
        chroma_weight_l1_flag: 0,
        chroma_weight_l1: [[0; 2]; 32],
        chroma_offset_l1: [[0; 2]; 32],
        cabac_init_idc: 0,
        slice_qp_delta: 0,
        disable_deblocking_filter_idc: 0,
        slice_alpha_c0_offset_div2: 0,
        slice_beta_offset_div2: 0,
        va_reserved: [0; 4],
    }
}

fn build_framerate(cfg: &Config) -> ffi::VAEncMiscParameterBufferFrameRate {
    ffi::VAEncMiscParameterBufferFrameRate {
        type_: ffi::VAEncMiscParameterTypeFrameRate,
        data: ffi::VAEncMiscParameterFrameRate { framerate: cfg.framerate, framerate_flags: 0, va_reserved: [0; 4] },
    }
}

fn build_rate_control(cfg: &Config) -> ffi::VAEncMiscParameterBufferRateControl {
    let (bps, target_percentage) = if cfg.cbr {
        (cfg.bitrate_kbps.saturating_mul(1000), 100)
    } else {
        let pct = (u64::from(cfg.bitrate_kbps) * 100 / u64::from(cfg.max_bitrate_kbps.max(1))).clamp(1, 100) as u32;
        (cfg.max_bitrate_kbps.saturating_mul(1000), pct)
    };
    let rc_flags = ffi::pack_bits(&[
        (0, 1), // reset
        (1, 1), // disable_frame_skip
        (1, 1), // disable_bit_stuffing
    ]);
    ffi::VAEncMiscParameterBufferRateControl {
        type_: ffi::VAEncMiscParameterTypeRateControl,
        data: ffi::VAEncMiscParameterRateControl {
            bits_per_second: bps,
            target_percentage,
            window_size: 1000,
            initial_qp: 0,
            min_qp: 0,
            basic_unit_size: 0,
            rc_flags,
            icq_quality_factor: 0,
            max_qp: 0,
            quality_factor: 0,
            target_frame_size: 0,
            va_reserved: [0; 4],
        },
    }
}

/// Annex B to 4-byte length-prefixed NAL units for the container: SPS / PPS and access unit
/// delimiters are dropped (they live in the `avcC` / are not samples).
fn annex_b_to_length_prefixed(data: &[u8]) -> std::result::Result<Vec<u8>, String> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    if starts.is_empty() {
        return Err("the encoder produced no NAL units".into());
    }
    let mut out = Vec::with_capacity(data.len());
    let mut kept = 0usize;
    for (k, &s) in starts.iter().enumerate() {
        let mut e = starts.get(k + 1).map_or(data.len(), |n| n.saturating_sub(3));
        // trailing zero bytes belong to the next start code (4-byte form) or are padding
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        let nal = &data[s..e];
        if nal.is_empty() || matches!(nal[0] & 0x1f, 7..=9) {
            continue;
        }
        let len = u32::try_from(nal.len()).map_err(|_| "a NAL unit longer than 4 GiB".to_string())?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nal);
        kept += 1;
    }
    if kept == 0 {
        return Err("the encoder produced no picture data".into());
    }
    Ok(out)
}

fn build_hrd(cfg: &Config) -> ffi::VAEncMiscParameterBufferHRD {
    let max_bps = if cfg.cbr { cfg.bitrate_kbps } else { cfg.max_bitrate_kbps }.saturating_mul(1000).max(1);
    let buffer_size = (max_bps / 2).max(1);
    ffi::VAEncMiscParameterBufferHRD {
        type_: ffi::VAEncMiscParameterTypeHRD,
        data: ffi::VAEncMiscParameterHRD { initial_buffer_fullness: buffer_size / 4 * 3, buffer_size, va_reserved: [0; 4] },
    }
}

/// The VA-API H.264 export encoder.
pub(crate) struct VaapiEncoder {
    session: EncSession,
    cfg: Config,
    rate: FrameRate,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    uv: Vec<u8>,
    count: u64,
    frame_num: u16,
    idr_id: u16,
    /// Recon surface slot and frame_num of the last picture, the reference of the next P picture.
    reference: Option<(usize, u16)>,
}

impl VaapiEncoder {
    fn new(session: EncSession, cfg: Config, rate: FrameRate) -> Self {
        Self { session, cfg, rate, y: Vec::new(), u: Vec::new(), v: Vec::new(), uv: Vec::new(), count: 0, frame_num: 0, idr_id: 0, reference: None }
    }

    fn encode_uv(&mut self, w: usize, h: usize) {
        self.uv.clear();
        let cw = w / 2;
        for row in 0..h / 2 {
            let ur = &self.u[row * cw..(row + 1) * cw];
            let vr = &self.v[row * cw..(row + 1) * cw];
            for (&u, &v) in ur.iter().zip(vr) {
                self.uv.push(u);
                self.uv.push(v);
            }
        }
    }
}

impl VideoEncoder for VaapiEncoder {
    fn id(&self) -> &'static str {
        "vaapi"
    }

    fn sample_entry(&self) -> SampleEntry {
        let nal = |bytes: &[u8]| bytes.strip_prefix(&[0, 0, 0, 1]).unwrap_or(bytes).to_vec();
        // `config` refuses widths / heights above u16::MAX
        let (w, h) = (self.cfg.width as u16, self.cfg.height as u16);
        let mut e = SampleEntry::avc(AvcConfig::new(vec![nal(&self.cfg.sps)], vec![nal(&self.cfg.pps)], 4), w, h);
        ColorSignal::default().apply_to(&mut e, false);
        e
    }

    fn timescale(&self) -> u32 {
        self.cfg.fps.0
    }

    fn encode(&mut self, f: &EncoderFrame) -> Result<Vec<EncodedPacket>> {
        let (w, h) = (self.cfg.width as usize, self.cfg.height as usize);
        if f.width != self.cfg.width || f.height != self.cfg.height {
            return Err(ExportError::Encode(format!("VA-API: a {}x{} picture for a {}x{} encoder", f.width, f.height, self.cfg.width, self.cfg.height)));
        }
        if f.hdr.is_some() {
            return Err(ExportError::Unsupported("VA-API H.264 does not take HDR pictures".into()));
        }
        if f.rgba.len() < w.saturating_mul(h).saturating_mul(4) {
            return Err(ExportError::Encode("the RGBA picture is smaller than its size".into()));
        }
        filmcraft_export::timed(filmcraft_export::Stage::Convert, || {
            filmcraft_export::rgba_to_yuv420_8(f.rgba, w, h, &mut self.y, &mut self.u, &mut self.v);
        });
        self.encode_uv(w, h);
        let key = self.count.is_multiple_of(u64::from(self.cfg.keyint));
        let slot = (self.count as usize) % ENC_SURFACES;
        self.session.upload_nv12(slot, &self.y, &self.uv).map_err(|e| ExportError::Encode(format!("VA-API: {e}")))?;
        if key {
            self.frame_num = 0;
            self.idr_id = if self.count == 0 { 1 } else { self.idr_id.wrapping_add(1) };
        } else {
            self.frame_num = (self.frame_num + 1) & 0xff;
        }
        let reference = if key { None } else { self.reference.and_then(|(slot, num)| self.session.recon_surface(slot).map(|id| (id, num))) };
        let recon = self.session.recon_surface(slot).ok_or_else(|| ExportError::Encode("VA-API: reconstructed surface out of range".into()))?;
        let sequence = key.then(|| build_sequence(&self.cfg));
        let headers = sequence.as_ref().map(|seq| EncHeaders { sequence: seq, sps: &self.cfg.sps, pps: &self.cfg.pps });
        let picture = build_picture(&self.cfg, recon, self.frame_num, key, reference);
        let slice = build_slice(&self.cfg, self.idr_id, key, reference);
        let (slice_header, slice_header_bits) = build_slice_header(&self.cfg, key, self.frame_num, self.idr_id);
        let framerate = build_framerate(&self.cfg);
        let hrd = build_hrd(&self.cfg);
        let rate_control = build_rate_control(&self.cfg);
        let coded_size = (self.cfg.mb_w as usize * 16).saturating_mul(self.cfg.mb_h as usize * 16).saturating_mul(3) / 2 + 65_536;
        let frame = EncFrame {
            input: slot,
            recon: slot,
            headers,
            picture: &picture,
            slice_header: &slice_header,
            slice_header_bits,
            slice: &slice,
            framerate: Some(&framerate),
            hrd: Some(&hrd),
            rate_control: Some(&rate_control),
            coded_size,
        };
        let annex_b = self.session.encode(&frame).map_err(|e| ExportError::Encode(format!("VA-API: {e}")))?;
        let data = annex_b_to_length_prefixed(&annex_b).map_err(|e| ExportError::Encode(format!("VA-API: {e}")))?;
        filmcraft_export::note_hw_encode_frame();
        self.reference = Some((slot, self.frame_num));
        self.count += 1;
        let duration = u32::try_from(self.rate.den).unwrap_or(u32::MAX);
        Ok(vec![EncodedPacket { data, key, duration, composition_offset: 0 }])
    }

    fn flush(&mut self) -> Result<Vec<EncodedPacket>> {
        Ok(Vec::new())
    }

    fn hardware(&self) -> Option<&'static str> {
        Some("VA-API")
    }
}

/// The export encoder factory: H.264 with Export ▸ Hardware encoding Auto, when VA-API takes the
/// settings; `None` otherwise (the built-in software encoder runs).
pub fn factory(format: Format, w: u32, h: u32, rate: FrameRate, s: &ExportSettings) -> Option<Result<Box<dyn VideoEncoder>>> {
    factory_with(format, w, h, rate, s, |cfg| EncSession::open(cfg.profile.va_profile(), cfg.width, cfg.height, cfg.mb_w, cfg.mb_h, cfg.cbr))
        .map(|r| r.map(|enc| Box::new(enc) as Box<dyn VideoEncoder>))
}

/// [`factory`] with the driver call (`open`) passed in so tests can stand in for it.
fn factory_with(
    format: Format,
    w: u32,
    h: u32,
    rate: FrameRate,
    s: &ExportSettings,
    open: impl FnOnce(&Config) -> std::result::Result<EncSession, String>,
) -> Option<std::result::Result<VaapiEncoder, ExportError>> {
    if format != Format::H264 || s.hardware_encoding != HardwareEncoding::Auto {
        return None;
    }
    let declined = |why: &str| {
        log::info!("hardware H.264 encoding declined: {why}");
        filmcraft_export::note_hw_encode_declined_by("VA-API", why);
        None
    };
    let cfg = match config(format, w, h, rate, s) {
        Ok(c) => c,
        Err(why) => return declined(&why),
    };
    match open(&cfg) {
        Ok(session) => {
            filmcraft_export::note_hw_encode_session();
            Some(Ok(VaapiEncoder::new(session, cfg, rate)))
        }
        Err(why) => declined(&why),
    }
}

/// Whether this machine has a VA-API H.264 encoder for the High profile (asked once, by opening a
/// small session): diagnostics and tests.
pub fn h264_available() -> bool {
    static PROBE: OnceLock<bool> = OnceLock::new();
    *PROBE.get_or_init(|| {
        let opened = EncSession::open(ffi::VAProfileH264High, 640, 360, 40, 23, false);
        if let Err(why) = &opened {
            log::info!("no VA-API H.264 encoder: {why}");
        }
        opened.is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ExportSettings {
        ExportSettings { format: Format::H264, hardware_encoding: HardwareEncoding::Auto, bitrate_kbps: 4000, ..Default::default() }
    }

    #[test]
    fn off_and_unsupported_settings_never_open_the_driver() {
        let declined = |format, w, h, s: &ExportSettings| {
            assert!(factory_with(format, w, h, FrameRate::FPS_24, s, |_| panic!("must not open the driver")).is_none(), "declined");
        };
        let mut s = settings();
        s.hardware_encoding = HardwareEncoding::Off;
        declined(Format::H264, 640, 360, &s);
        let s = settings();
        declined(Format::ProRes, 640, 360, &s);
        declined(Format::H264, 641, 360, &s);
        declined(Format::H264, 0, 360, &s);
        declined(Format::H264, 640, 360, &ExportSettings { h264_pass: H264Pass::First, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { bitrate_mode: BitrateMode::Vbr2Pass, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { bitrate_mode: BitrateMode::Crf, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { bitrate_mode: BitrateMode::Cqp, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { field_order: FieldOrder::UpperFirst, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { h264_profile: H264Profile::High10, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { h264_intra_only: true, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { pixel_aspect: Some((4, 3)), ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { format: Format::MxfOp1a, ..s.clone() });
        declined(Format::H264, 640, 360, &ExportSettings { signal: ColorSignal::PQ, ..s.clone() });
    }

    #[test]
    fn driver_failure_declines_for_software_fallback() {
        let s = settings();
        let mut attempted = false;
        let r = factory_with(Format::H264, 640, 360, FrameRate::FPS_24, &s, |cfg| {
            attempted = true;
            assert_eq!((cfg.width, cfg.height, cfg.mb_w, cfg.mb_h), (640, 360, 40, 23));
            Err("no VA-API encoder".into())
        });
        assert!(attempted);
        assert!(r.is_none());
    }

    #[test]
    fn config_picks_profile_level_keyint_and_rate_control() {
        let s = ExportSettings { bitrate_kbps: 4000, keyframe_distance: Some(48), ..settings() };
        let c = config(Format::H264, 1280, 720, FrameRate::FPS_24, &s).unwrap();
        assert_eq!((c.profile, c.keyint, c.fps, c.mb_w, c.mb_h), (Profile::High, 48, (24, 1), 80, 45));
        // 1280x720 @ 24 fps, 4 Mbps peak (default 1.5x target): level 3.1 (3.0 caps at 10 Mbps)
        assert_eq!(c.level_idc, 31);
        assert_eq!(c.framerate, (1 << 16) | 24);
        // a requested higher level is kept, a lower one raised
        let high = config(Format::H264, 1280, 720, FrameRate::FPS_24, &ExportSettings { h264_level: Some(41), ..s.clone() }).unwrap();
        assert_eq!(high.level_idc, 41);
        let low = config(Format::H264, 1280, 720, FrameRate::FPS_24, &ExportSettings { h264_level: Some(30), ..s.clone() }).unwrap();
        assert_eq!(low.level_idc, 31);
        // Baseline has no transform-8x8 / CABAC; Main neither transform-8x8
        assert!(!build_pps(Profile::Baseline).is_empty());
        assert!(
            config(Format::H264, 1280, 720, FrameRate::FPS_24, &ExportSettings { h264_profile: H264Profile::Baseline, ..s.clone() }).unwrap().sps.len() > 5
        );
        // 640x360 @ 30 fps, 4 Mbps: mb 40x23, level 3.0 (frame size 920 <= 1620, 27600 MB/s <= 40500, 6 Mbps <= 10 Mbps)
        let small = config(Format::H264, 640, 360, FrameRate::FPS_30, &s).unwrap();
        assert_eq!(small.level_idc, 30);
        assert_eq!(small.framerate, (1 << 16) | 30);
        // an absurd bitrate above every H.264 level is declined rather than wrapping the kbit/s field
        assert!(config(Format::H264, 640, 360, FrameRate::FPS_24, &ExportSettings { bitrate_kbps: u32::MAX, ..s.clone() }).is_err());
        assert!(required_level(80, 45, (24, 1), u32::MAX, true).is_none());
    }

    #[test]
    fn parameter_sets_and_slice_headers_are_well_formed() {
        let c = config(Format::H264, 1920, 1080, FrameRate::FPS_23_976, &settings()).unwrap();
        assert_eq!(&c.sps[..5], &[0, 0, 0, 1, 0x67]);
        assert_eq!(&c.pps[..5], &[0, 0, 0, 1, 0x68]);
        assert_eq!(c.sps[5], 100, "High profile_idc");
        assert_eq!(c.sps[6], 0);
        assert_eq!(c.sps[7], c.level_idc);
        // emulation prevention: no 00 00 00 / 00 00 01 / 00 00 02 / 00 00 03 in the escaped NAL payloads
        for nal in [&c.sps[4..], &c.pps[4..]] {
            assert!(!nal.windows(3).any(|w| w[0] == 0 && w[1] == 0 && w[2] <= 3), "{nal:02x?}");
        }
        let (key_hdr, key_bits) = build_slice_header(&c, true, 0, 1);
        assert_eq!(&key_hdr[..5], &[0, 0, 0, 1, 0x65]);
        assert_eq!(key_bits as usize, key_hdr.len() * 8);
        let (p_hdr, p_bits) = build_slice_header(&c, false, 1, 1);
        assert_eq!(&p_hdr[..5], &[0, 0, 0, 1, 0x41]);
        assert_eq!(p_bits as usize, p_hdr.len() * 8);
        // 119.88 fps exceeds the two 16-bit halves and is scaled to fit
        let high = framerate_field(120_000, 1001).unwrap();
        assert_eq!(high >> 16, 100);
        assert_eq!(high & 0xffff, 11_988);
    }
}
