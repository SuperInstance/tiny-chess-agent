//! Source hygiene: no floating point, no unsafe, no third-party crates.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read_dir")
        .map(|e| e.expect("entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// The `src` directory of the crate under test.
fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

#[test]
fn the_decision_path_has_no_floating_point() {
    let mut files = Vec::new();
    collect_rs(&src_dir(), &mut files);
    assert!(!files.is_empty());
    for file in &files {
        let text = fs::read_to_string(file).expect("read");
        for (n, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            assert!(
                !line.contains("f32") && !line.contains("f64"),
                "{}:{} uses a float: {}",
                file.display(),
                n + 1,
                line
            );
        }
    }
}

#[test]
fn the_crate_forbids_unsafe_code() {
    let lib = fs::read_to_string(src_dir().join("lib.rs")).expect("read lib.rs");
    assert!(lib.contains("#![forbid(unsafe_code)]"));
    let mut files = Vec::new();
    collect_rs(&src_dir(), &mut files);
    for file in &files {
        let text = fs::read_to_string(file).expect("read");
        assert!(!text.contains("unsafe {"), "{} uses unsafe", file.display());
    }
}

#[test]
fn every_dependency_is_a_path_dependency_of_this_workspace() {
    let toml = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
        .expect("read Cargo.toml");
    assert!(!toml.contains("crates.io"));
    assert!(!toml.contains("version = \"1."));
    for line in toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            assert!(
                trimmed.starts_with("[dependencies")
                    || trimmed.starts_with("[dev-dependencies")
                    || trimmed.starts_with("[lib")
                    || trimmed.starts_with("[package")
                    || trimmed.starts_with("[lints"),
                "unexpected table {}",
                trimmed
            );
        }
    }
}

#[test]
fn the_crate_has_no_128_bit_integers() {
    let mut files = Vec::new();
    collect_rs(&src_dir(), &mut files);
    for file in &files {
        let text = fs::read_to_string(file).expect("read");
        for needle in ["i128", "u128", "__int128"] {
            assert!(
                !text.contains(needle),
                "{} contains {}",
                file.display(),
                needle
            );
        }
    }
}
