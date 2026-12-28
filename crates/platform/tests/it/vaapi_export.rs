//! Export with Hardware encoding through VA-API on Linux against the software encoder, through the
//! real export pipeline: the same frames, a file both decode, counters showing which encoder ran,
//! and what VA-API declines going to the software encoder. Its own test binary: the encoder
//! registry is process-wide. Skips the hardware assertions where no VA-API H.264 encoder exists.
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use std::sync::Arc;

use filmcraft_export::{BitrateMode, ExportSettings, Format, H264Profile, HardwareEncoding, Progress, export, hw_encode_stats};
use filmcraft_media::generators::GeneratorSource;
use filmcraft_media::{DemoScene, FrameRequest, Generator, MediaSource};
use filmcraft_project::{ItemKind, Label, MediaClip, MediaRef, Project, SequenceSettings, TrackKind};
use filmcraft_render::SourceMap;
use filmcraft_time::{FrameRate, Tick, TimeRange};

fn project(w: u32, h: u32, frames: i64) -> (Arc<Project>, filmcraft_project::ItemId, SourceMap) {
    let rate = FrameRate::FPS_24;
    let mut p = Project::new("x");
    let g = GeneratorSource::new(Generator::Demo(DemoScene::OceanSunset), w, h, rate, rate.tick_of(frames));
    let info = g.info().clone();
    let clip = p.add_item(
        &info.name.clone(),
        Label::Iris,
        ItemKind::Media(Box::new(MediaClip {
            media: MediaRef::Generator(g.generator.clone()),
            info,
            interpret: Default::default(),
            mark_in: None,
            mark_out: None,
            markers: vec![],
            offline: false,
            proxy: None,
            proxy_made_from: None,
            identity: None,
            last_read: None,
        })),
        None,
    );
    let seq = p.new_sequence("s", SequenceSettings { width: w, height: h, frame_rate: rate, ..Default::default() }, 1, 1, None);
    let v = p.make_track_item(clip, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, rate.tick_of(frames)), rate).unwrap();
    p.sequence_mut(seq).unwrap().video_tracks[0].items.push(v);
    let mut m = SourceMap::default();
    m.0.insert(clip, Arc::new(g));
    (Arc::new(p), seq, m)
}

fn tmp_dir() -> tempfile::TempDir {
    let mut b = tempfile::Builder::new();
    b.prefix("fc-vaapi-");
    #[cfg(unix)]
    b.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    b.tempdir().unwrap()
}

fn tmp(dir: &tempfile::TempDir, name: &str) -> String {
    dir.path().join(name).to_string_lossy().to_string()
}

fn decode(path: &str) -> Vec<Arc<filmcraft_frame::VideoFrame>> {
    let bytes: Arc<[u8]> = std::fs::read(path).unwrap().into();
    let src = filmcraft_codecs::open_bytes(path, bytes).unwrap();
    let rate = src.info().frame_rate();
    let n = rate.frame_at(src.info().duration);
    (0..n).map(|i| src.video_frame(FrameRequest::full(rate.tick_of(i))).unwrap()).collect()
}

fn luma_psnr(a: &filmcraft_frame::VideoFrame, b: &filmcraft_frame::VideoFrame) -> f64 {
    let (x, y) = (a.luma8(), b.luma8());
    let mse = x.iter().zip(&y).map(|(p, q)| (f64::from(*p) - f64::from(*q)).powi(2)).sum::<f64>() / x.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

fn settings(path: String, hw: HardwareEncoding) -> ExportSettings {
    ExportSettings {
        format: Format::H264,
        path,
        include_audio: false,
        bitrate_kbps: 4000,
        bitrate_mode: BitrateMode::Vbr1Pass,
        hardware_encoding: hw,
        ..Default::default()
    }
}

#[test]
fn hardware_export_matches_the_software_export() {
    let _one = crate::common::NVENC_SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    filmcraft_platform::register();
    let (p, seq, m) = project(1280, 720, 48);
    let dir = tmp_dir();
    let soft_path = tmp(&dir, "soft.mp4");
    let before_soft = hw_encode_stats();
    let soft_report = export(&p, seq, &settings(soft_path.clone(), HardwareEncoding::Off), &m, &Progress::default()).unwrap();
    assert_eq!(hw_encode_stats(), before_soft, "Off: no hardware encoder attempt");
    assert_eq!(soft_report.encoder.as_deref(), Some("software"), "the software encoder wrote the file");
    assert_eq!(soft_report.encoder_id, "software", "the stable identifier");

    let hw_path = tmp(&dir, "hw.mp4");
    let before = hw_encode_stats();
    let report = export(&p, seq, &settings(hw_path.clone(), HardwareEncoding::Auto), &m, &Progress::default()).unwrap();
    let after = hw_encode_stats();
    if after.sessions == before.sessions {
        assert_eq!(after.declined - before.declined, 1, "Auto attempted hardware and reported the fallback");
        assert_eq!(after.frames, before.frames);
        assert_eq!(std::fs::read(&soft_path).unwrap(), std::fs::read(&hw_path).unwrap(), "fallback preserves software determinism");
        assert_eq!(report.encoder.as_deref(), Some("software"), "the software encoder wrote the file");
        eprintln!("no VA-API H.264 encoder here: byte-identical software fallback verified");
        return;
    }
    assert_eq!(report.frames, 48);
    assert_eq!(after.frames - before.frames, 48, "every picture went through VA-API");
    assert_eq!(report.encoder.as_deref(), Some("VA-API"));
    assert_eq!(report.encoder_id, "vaapi", "the stable identifier");
    assert!(!report.warnings.iter().any(|w| w.contains("declined")), "nothing declined the hardware encoder");

    let (soft, hard) = (decode(&soft_path), decode(&hw_path));
    assert_eq!((soft.len(), hard.len()), (48, 48), "frame counts");
    let worst = soft.iter().zip(&hard).map(|(a, b)| luma_psnr(a, b)).fold(99.0, f64::min);
    assert!(worst > 25.0, "hardware export differs from the software one: {worst:.1} dB");
    let size = |p: &str| std::fs::metadata(p).unwrap().len();
    eprintln!("software {} bytes, hardware {} bytes, worst luma PSNR between them {worst:.1} dB", size(&soft_path), size(&hw_path));

    if let Some(ff) = filmcraft_testkit::ffmpeg() {
        let out = std::process::Command::new(ff).args(["-v", "error", "-i", &hw_path, "-f", "null", "-"]).output().unwrap();
        assert!(out.stderr.is_empty(), "ffmpeg: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn what_vaapi_does_not_take_goes_to_the_software_encoder() {
    let _one = crate::common::NVENC_SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    filmcraft_platform::register();
    let (p, seq, m) = project(640, 360, 24);
    let dir = tmp_dir();
    let run = |name: &str, f: &dyn Fn(&mut ExportSettings)| {
        let mut s = settings(tmp(&dir, name), HardwareEncoding::Auto);
        f(&mut s);
        let before = hw_encode_stats();
        export(&p, seq, &s, &m, &Progress::default()).unwrap();
        let after = hw_encode_stats();
        (after.frames - before.frames, after.declined - before.declined)
    };
    // two-pass VBR is a software feature (both passes ask, both are declined)
    assert_eq!(run("two_pass.mp4", &|s| s.bitrate_mode = BitrateMode::Vbr2Pass), (0, 2));
    // MXF H.264 is an Annex B stream with in-band parameter sets: the software encoder's
    assert_eq!(
        run("mxf.mxf", &|s| {
            s.format = Format::MxfOp1a;
            s.mxf_video_codec = filmcraft_export::MxfVideoCodec::H264;
        }),
        (0, 1)
    );
    // Off never touches the hardware encoder
    assert_eq!(run("off.mp4", &|s| s.hardware_encoding = HardwareEncoding::Off), (0, 0));
    assert_eq!(decode(&tmp(&dir, "two_pass.mp4")).len(), 24);
    assert_eq!(decode(&tmp(&dir, "mxf.mxf")).len(), 24);
}

#[test]
fn vaapi_takes_cbr_and_baseline_where_the_encoder_exists() {
    let _one = crate::common::NVENC_SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    filmcraft_platform::register();
    if !filmcraft_platform::vaapi::encode::h264_available() {
        eprintln!("no VA-API H.264 encoder here: skipping CBR / Baseline export");
        return;
    }
    let (p, seq, m) = project(320, 180, 24);
    let dir = tmp_dir();
    for (name, mode, profile) in [("cbr.mp4", BitrateMode::Cbr, H264Profile::High), ("baseline.mp4", BitrateMode::Vbr1Pass, H264Profile::Baseline)] {
        let path = tmp(&dir, name);
        let s = ExportSettings { bitrate_mode: mode, h264_profile: profile, ..settings(path.clone(), HardwareEncoding::Auto) };
        let before = hw_encode_stats();
        let report = export(&p, seq, &s, &m, &Progress::default()).unwrap();
        let after = hw_encode_stats();
        assert_eq!(after.frames - before.frames, 24, "{name}: every picture through VA-API");
        assert_eq!(report.encoder_id, "vaapi", "{name}");
        let frames = decode(&path);
        assert_eq!(frames.len(), 24, "{name}: decodes");
        if let Some(ff) = filmcraft_testkit::ffmpeg() {
            let out = std::process::Command::new(ff).args(["-v", "error", "-i", &path, "-f", "null", "-"]).output().unwrap();
            assert!(out.stderr.is_empty(), "{name} ffmpeg: {}", String::from_utf8_lossy(&out.stderr));
        }
    }
}
