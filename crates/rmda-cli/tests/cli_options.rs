//! Global and per-command options do what their help says: `--frame k`
//! reads one frame, options tied to another are refused without it, and an
//! option a command would drop is refused rather than ignored.

use std::path::PathBuf;
use std::process::Command;

fn rmda(args: &[&str]) -> (String, String, bool) {
    let out = Command::new(env!("CARGO_BIN_EXE_rmda"))
        .args(args)
        .output()
        .expect("failed to run rmda");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.success(),
    )
}

fn tempdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rmda_cli_options_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Three frames of two atoms, the second atom at x = 2, 3, 4.
fn three_frames(dir: &std::path::Path) -> PathBuf {
    let mut t = String::new();
    for k in 0..3 {
        t += &format!(
            "2\nLattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3 pbc=\"T T T\" \
             Time={k}\nA 1 1 1\nA {} 2 2\n",
            2 + k
        );
    }
    let p = dir.join("three.xyz");
    std::fs::write(&p, t).unwrap();
    p
}

#[test]
fn frame_k_reads_only_frame_k_in_streaming_commands() {
    let dir = tempdir("frame");
    let input = three_frames(&dir);
    let i = input.to_str().unwrap();
    let (o, e, ok) = rmda(&["info", "--frame", "1", i]);
    assert!(ok, "{o}\n{e}");
    let all = o + &e;
    assert_eq!(all.matches("natoms=").count(), 1, "{all}");
    // The frame written is frame k itself.
    for k in 0..3 {
        let out = dir.join(format!("one{k}.xyz"));
        let ks = k.to_string();
        let (o, e, ok) = rmda(&["convert", "--frame", &ks, i, "-o", out.to_str().unwrap()]);
        assert!(ok, "{o}\n{e}");
        let t = std::fs::read_to_string(&out).unwrap();
        assert_eq!(t.lines().count(), 4, "one frame:\n{t}");
        let x: f64 = t
            .lines()
            .nth(3)
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(x, (2 + k) as f64, "{t}");
    }
    // --frame with --start or --end is two windows at once.
    assert!(!rmda(&["info", "--frame", "1", "--start", "0", i]).2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn defects_options_tied_to_another_are_refused_without_it() {
    let dir = tempdir("defects");
    let input = three_frames(&dir);
    let i = input.to_str().unwrap();
    let out = dir.join("out");
    let o = out.to_str().unwrap();
    let table = dir.join("t.csv");
    for args in [
        vec!["defects", i, "--seg-threshold", "3"],
        vec!["defects", i, "--seg-regrow", "flood"],
        vec!["defects", i, "--overwrite"],
        vec!["defects", i, "--defects-xyz"],
        vec!["defects", i, "--out", o, "--table", table.to_str().unwrap()],
    ] {
        let (_, e, ok) = rmda(&args);
        assert!(!ok, "{args:?} must be refused");
        assert!(e.contains("error"), "{args:?}: {e}");
    }
    assert!(!table.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn census_writes_its_per_atom_column_with_o() {
    let dir = tempdir("census");
    let input = three_frames(&dir);
    let out = dir.join("c.xyz");
    let (o, e, ok) = rmda(&[
        "census",
        input.to_str().unwrap(),
        "--frame",
        "0",
        "--cutoff",
        "3",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "{o}\n{e}");
    let t = std::fs::read_to_string(&out).unwrap();
    assert!(t.lines().nth(1).unwrap().contains(":cn:"), "{t}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ws_self_refuses_the_options_only_a_reference_frame_uses() {
    let dir = tempdir("ws");
    let input = three_frames(&dir);
    let i = input.to_str().unwrap();
    for extra in [["--cutoff", "1.0"], ["--map", "to-reference"]] {
        let mut args = vec!["ws", i, "--frame", "0", "--self"];
        args.extend(extra);
        let (_, e, ok) = rmda(&args);
        assert!(!ok, "{extra:?} must be refused under --self");
        assert!(e.contains("only applies to --reference"), "{extra:?}: {e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_refuses_a_global_option_it_would_not_pass_on() {
    let dir = tempdir("run");
    let input = three_frames(&dir);
    let cfg = dir.join("c.toml");
    std::fs::write(
        &cfg,
        format!(
            "[input]\nfiles = [{:?}]\n\n[census]\ncutoff = 3.0\n",
            input.to_str().unwrap()
        ),
    )
    .unwrap();
    let (_, e, ok) = rmda(&["run", cfg.to_str().unwrap(), "--frame", "1"]);
    assert!(!ok);
    assert!(e.contains("--frame is not passed on"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
