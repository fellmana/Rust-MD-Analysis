//! The census against defects known by construction (design §16.8a):
//! `tools/gen_ground_truth.py` builds BCC (W), FCC (Ni) and HCP (Zr) blocks
//! holding prismatic loops of both kinds and both of the structure's Burgers
//! vector families, voids, vacancies, divacancies and dumbbells, placed
//! close so their clusters meet, and `tools/eval_ground_truth.py` assigns
//! every vacancy and interstitial found to the feature it belongs to. The
//! limits below are what the census achieves; a change that makes any
//! of them worse fails here. `auto`, the default, is exact on every block.
//!
//! Needs python3 with numpy (as the Python binding tests do): skipped
//! without it. Each test generates and counts blocks of 10^5-10^6 atoms, so
//! they are `#[ignore]`d: `cargo test --release -- --include-ignored` runs
//! them (minutes each in a debug build).

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tempdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rmda_ground_truth_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Whether the test can run here: python3 with numpy.
fn runnable() -> bool {
    has_python("numpy")
}

/// Whether python3 can import `modules` (comma-separated); says so if not.
fn has_python(modules: &str) -> bool {
    let ok = Command::new("python3")
        .args(["-c", &format!("import {modules}")])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !ok {
        eprintln!("SKIPPED ground truth: python3 with {modules} not found");
    }
    ok
}

/// Generates a block with `gen` arguments and scores each configuration;
/// returns the evaluator's JSON.
fn score(tag: &str, gen: &[&str], configs: &[(&str, &str)]) -> serde_json::Value {
    score_with("gen_ground_truth.py", tag, gen, configs)
}

/// As [`score`], with the block built by `generator` (a script in `tools/`).
fn score_with(
    generator: &str,
    tag: &str,
    gen: &[&str],
    configs: &[(&str, &str)],
) -> serde_json::Value {
    let dir = tempdir(tag);
    let frame = dir.join("block.xyz");
    let tools = repo_root().join("tools");
    let out = Command::new("python3")
        .arg(tools.join(generator))
        .arg(&frame)
        .args(gen)
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = dir.join("score.json");
    let mut cmd = Command::new("python3");
    cmd.arg(tools.join("eval_ground_truth.py"))
        .arg(&frame)
        .arg("--rmda")
        .arg(env!("CARGO_BIN_EXE_rmda"))
        .arg("--keep")
        .arg(dir.join("out"))
        .arg("--json")
        .arg(&json);
    for (name, args) in configs {
        // A leading space: argparse reads a value starting with `--` as an
        // option.
        cmd.arg("--config").arg(name).arg(format!(" {args}"));
    }
    let out = cmd.output().expect("python3");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    eprintln!("{text}");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    v
}

/// A configuration's error for a feature kind: (sum |dV|, sum |dI|).
fn err(v: &serde_json::Value, config: &str, kind: &str) -> (i64, i64) {
    let e = &v["scores"][config]["by_kind"][kind];
    (
        e["absV"].as_i64().unwrap_or(0),
        e["absI"].as_i64().unwrap_or(0),
    )
}

fn spurious(v: &serde_json::Value, config: &str) -> (i64, i64) {
    let s = &v["scores"][config];
    (
        s["spurious_V"].as_i64().unwrap(),
        s["spurious_I"].as_i64().unwrap(),
    )
}

/// Every kind under every configuration: |dV| and |dI| at most the limit
/// `limits` gives it (config, kind, max |dV|, max |dI|), 0 otherwise; no
/// spurious vacancy or interstitial.
fn check(v: &serde_json::Value, configs: &[&str], limits: &[(&str, &str, i64, i64)]) {
    for &config in configs {
        for kind in KINDS {
            let (mv, mi) = limits
                .iter()
                .find(|l| l.0 == config && l.1 == kind)
                .map_or((0, 0), |l| (l.2, l.3));
            let (dv, di) = err(v, config, kind);
            assert!(
                dv <= mv && di <= mi,
                "{config} {kind}: |dV| {dv} (limit {mv}), |dI| {di} (limit {mi})"
            );
        }
        let (sv, si) = spurious(v, config);
        assert!(sv == 0 && si == 0, "{config}: spurious V {sv}, I {si}");
    }
}

/// A periodic block (no free surface, as the 128M frame): 10 loops of both
/// families and kinds, voids and point defects, many of them 4-8 A from a
/// loop. Without linking the fragments again, local loses 33 of the 240
/// vacancies in its a/2<111> vacancy loops.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn a_periodic_block_of_crowded_loops_is_counted_by_feature() {
    if !runnable() {
        return;
    }
    let v = score(
        "periodic",
        &[
            "--periodic",
            "--cells",
            "60",
            "--loops",
            "10",
            "--loop-radius",
            "2",
            "4",
            "--voids",
            "3",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "10",
            "--gap",
            "4",
            "--sigma",
            "0.045",
            "--seed",
            "3",
        ],
        &[
            ("auto", ""),
            ("global", "--reference global"),
            ("global_ra", "--reference global --resolve-ambiguous"),
            ("periodic", "--reference periodic"),
            ("local", "--reference local"),
            ("partial", "--reference local --local-merge partial"),
        ],
    );
    // Global (Wigner-Seitz) puts one Frenkel pair inside one interstitial
    // loop, where the crystal is displaced by nearly b/2 from the lattice;
    // with --resolve-ambiguous (and periodic and auto, which resolve
    // ambiguous atoms always), local and partial are exact.
    check(
        &v,
        &[
            "auto",
            "global",
            "global_ra",
            "periodic",
            "local",
            "partial",
        ],
        &[("global", "interstitial_loop", 1, 1)],
    );
}

/// A free-standing block with a<001> and a/2<111> loops near voids and
/// point defects (the surface layers of a free block, unlike a periodic
/// one, are defect atoms).
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn a_free_block_of_loops_voids_and_point_defects_is_counted_by_feature() {
    if !runnable() {
        return;
    }
    let v = score(
        "free",
        &[
            "--cells",
            "50",
            "--loops",
            "8",
            "--voids",
            "3",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "12",
            "--sigma",
            "0.05",
            "--seed",
            "3",
        ],
        &[
            ("auto", ""),
            ("global", "--reference global"),
            ("local", "--reference local"),
            ("partial", "--reference local --local-merge partial"),
        ],
    );
    // Global (pure Wigner-Seitz) puts 6 Frenkel pairs in interstitial
    // loops, where the crystal sits nearly b/2 off the lattice; auto (which
    // resolves ambiguous atoms), local and partial are exact.
    check(
        &v,
        &["auto", "global", "local", "partial"],
        &[("global", "interstitial_loop", 6, 6)],
    );
}

/// FCC (Ni): perfect prismatic loops b = a/2<110> on {110} and b = a<001>,
/// voids, vacancies, divacancies and <100> dumbbells, in a free block.
/// Without linking the fragments again, local loses 140 of 485 vacancies
/// in loops and 13 of 387 interstitials.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn an_fcc_block_of_crowded_loops_is_counted_by_feature() {
    if !runnable() {
        return;
    }
    let v = score(
        "fcc",
        &[
            "--structure",
            "fcc",
            "--cells",
            "40",
            "--loops",
            "8",
            "--loop-radius",
            "2",
            "3.5",
            "--voids",
            "3",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "12",
            "--gap",
            "4",
            "--sigma",
            "0.045",
            "--seed",
            "3",
        ],
        &[
            ("auto", ""),
            ("global", "--reference global"),
            ("local", "--reference local"),
            ("partial", "--reference local --local-merge partial"),
        ],
    );
    check(&v, &["auto", "global", "local", "partial"], &LIMITS_FCC);
}

/// FCC faulted Frank loops (b = a/3<111>: one (111) layer inserted in its
/// third stacking position, or removed), in a periodic box of 211 A, which
/// is not a multiple of the local census's region grid (~154 A). Before the
/// grid's keys wrapped as its lookup did, a region centred past the last
/// whole cell went unfound by the atom-by-atom count, which counted its
/// sites again: this block's Frank vacancy loops counted +92 of 217.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn fcc_frank_loops_are_counted_by_feature() {
    if !runnable() {
        return;
    }
    let v = score(
        "frank",
        &[
            "--structure",
            "fcc",
            "--periodic",
            "--cells",
            "60",
            "--loops",
            "6",
            "--loop-types",
            "frank",
            "--loop-radius",
            "2",
            "4",
            "--voids",
            "0",
            "--vacancies",
            "0",
            "--divacancies",
            "0",
            "--dumbbells",
            "0",
            "--close",
            "0",
            "--gap",
            "15",
            "--sigma",
            "0.045",
            "--seed",
            "2",
        ],
        &[
            ("auto", ""),
            ("global", "--reference global"),
            ("patch", "--reference patch"),
            ("periodic", "--reference periodic"),
            ("local", "--reference local"),
        ],
    );
    // Periodic (global with ambiguous atoms resolved) puts one Frenkel pair
    // in one Frank vacancy loop's faulted layer.
    check(
        &v,
        &["auto", "global", "patch", "periodic", "local"],
        &[("periodic", "vacancy_loop", 1, 1)],
    );
}

/// An HEA: CoCrFeMnNi as a random equiatomic FCC alloy (a = 3.59 A) with
/// 0.06 A of static distortion on top of 0.06 A of thermal noise, all three
/// FCC loop families, voids and point defects, in a free block (the film's
/// top is a surface). The counts do not depend on the species; and with no
/// chemical order antisites are not defined, so `--antisites` reports none
/// (it reported 80 % of the atoms as antisites before).
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn an_hea_block_is_counted_by_feature_and_has_no_antisites() {
    if !runnable() {
        return;
    }
    let v = score(
        "hea",
        &[
            "--structure",
            "fcc",
            "--lattice-a",
            "3.59",
            "--species",
            "5",
            "--distortion",
            "0.06",
            "--cells",
            "40",
            "--loops",
            "8",
            "--loop-types",
            "110,001,frank",
            "--loop-radius",
            "2",
            "3.5",
            "--voids",
            "3",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "12",
            "--gap",
            "4",
            "--sigma",
            "0.06",
            "--seed",
            "4",
        ],
        &[
            ("auto", ""),
            ("global", "--reference global"),
            ("global_ra", "--reference global --resolve-ambiguous"),
            ("local", "--reference local"),
            ("antisites", "--antisites"),
        ],
    );
    // Global (Wigner-Seitz) puts 10 Frenkel pairs in the interstitial
    // loops; with --resolve-ambiguous (always on under auto), and local:
    // exact.
    check(
        &v,
        &["auto", "global", "global_ra", "local", "antisites"],
        &[
            ("global", "interstitial_loop", 10, 10),
            ("antisites", "interstitial_loop", 10, 10),
        ],
    );
    // No chemical order: no antisite count, and the reason on stderr.
    let a = &v["scores"]["antisites"];
    assert!(
        a["stdout"]
            .as_str()
            .is_some_and(|o| o.contains("defects_antisites: nan")),
        "{a}"
    );
    assert!(
        a["stderr"]
            .as_str()
            .is_some_and(|e| e.contains("no chemical order")),
        "{a}"
    );
}

/// HCP (Zr, c/a 1.593): c-loops b = c[0001] (basal) and a-loops
/// b = a/3<11-20> (prismatic), voids and point defects, in a periodic block.
/// Before, local lost 36 of 229 vacancies in loops and 5 of 294
/// interstitials.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn an_hcp_block_of_crowded_loops_is_counted_by_feature() {
    if !runnable() {
        return;
    }
    let v = score(
        "hcp",
        &[
            "--structure",
            "hcp",
            "--periodic",
            "--cells",
            "60",
            "--loops",
            "10",
            "--loop-radius",
            "2",
            "4",
            "--voids",
            "3",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "12",
            "--gap",
            "4",
            "--sigma",
            "0.045",
            "--seed",
            "3",
        ],
        &[
            ("auto", ""),
            ("global", "--reference global"),
            ("global_ra", "--reference global --resolve-ambiguous"),
            ("patch_ra", "--reference patch --resolve-ambiguous"),
            ("periodic", "--reference periodic"),
            ("local", "--reference local"),
            ("partial", "--reference local --local-merge partial"),
        ],
    );
    // With --resolve-ambiguous (or periodic, or auto), global's 30 Frenkel
    // pairs are gone.
    check(
        &v,
        &[
            "auto",
            "global",
            "global_ra",
            "patch_ra",
            "periodic",
            "local",
            "partial",
        ],
        &LIMITS_HCP,
    );
}

/// A free block bent 3° about y (design §16.3e): one lattice is a bond off
/// at its ends (lattice drift 0.96 bonds), so `auto` counts it against a
/// bent lattice fitted to it, and local against a lattice per defect. Both
/// are exact.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn a_bent_block_is_counted_by_feature_on_a_bent_lattice() {
    if !runnable() {
        return;
    }
    let v = score(
        "bent",
        &[
            "--cells",
            "60",
            "--loops",
            "8",
            "--voids",
            "3",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "12",
            "--sigma",
            "0.05",
            "--seed",
            "3",
            "--bend",
            "3",
        ],
        &[("auto", ""), ("local", "--reference local")],
    );
    check(&v, &["auto", "local"], &[]);
    let log = v["scores"]["auto"]["stderr"].as_str().unwrap_or("");
    assert!(log.contains("counted against a bent lattice"), "{log}");
}

/// A polycrystal (`tools/gen_poly_ground_truth.py`): 4 grains (an FCC
/// layout of seeds in a 200 Å periodic box), each carved from its own block
/// bent 2° and randomly rotated, with loops, voids and point defects inside.
/// Segmented, `auto` counts every grain against a bent lattice and every
/// feature inside a grain exactly; local is 3 interstitials short in one
/// loop and puts 3 interstitials at no feature. Defects on the boundaries
/// (the census's boundary class) have no truth and are not scored.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn a_polycrystal_is_counted_by_feature_inside_its_grains() {
    if !has_python("numpy, scipy") {
        return;
    }
    let v = score_with(
        "gen_poly_ground_truth.py",
        "poly",
        &[
            "--layout",
            "fcc",
            "--box",
            "200",
            "--seed",
            "4",
            "--",
            "--loops",
            "8",
            "--loop-radius",
            "3",
            "8",
            "--voids",
            "3",
            "--vacancies",
            "30",
            "--divacancies",
            "8",
            "--dumbbells",
            "15",
            "--close",
            "20",
            "--gap",
            "3",
            "--bend",
            "2",
        ],
        &[
            ("auto", "--segment"),
            ("local", "--segment --reference local"),
        ],
    );
    check(&v, &["auto"], &[]);
    let log = v["scores"]["auto"]["stderr"].as_str().unwrap_or("");
    assert!(log.contains("counted against a bent lattice"), "{log}");
    for kind in KINDS {
        let (dv, di) = err(&v, "local", kind);
        let (mv, mi) = if kind == "interstitial_loop" {
            (0, 3)
        } else {
            (0, 0)
        };
        assert!(
            dv <= mv && di <= mi,
            "local {kind}: |dV| {dv} (limit {mv}), |dI| {di} (limit {mi})"
        );
    }
    let (sv, si) = spurious(&v, "local");
    assert!(sv == 0 && si <= 3, "local: spurious V {sv}, I {si}");
}

/// A smaller polycrystal (160 Å box) where a void's region meets one already
/// counted, so the partial merge counts the void as a partial region. Its
/// census kept out of every site inside the other region's sphere, the void
/// read as open there and 93 of its 672 vacancies were lost; it keeps out of
/// the sites the other region counted only. Every configuration is exact on
/// the features inside grains.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn a_partial_region_counts_a_void_another_region_meets() {
    if !has_python("numpy, scipy") {
        return;
    }
    let v = score_with(
        "gen_poly_ground_truth.py",
        "poly_void",
        &[
            "--layout",
            "fcc",
            "--box",
            "160",
            "--seed",
            "4",
            "--",
            "--loops",
            "6",
            "--loop-radius",
            "3",
            "6",
            "--voids",
            "2",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "12",
            "--gap",
            "3",
            "--bend",
            "2",
        ],
        &[
            ("auto", "--segment --local-merge partial"),
            ("local", "--segment --reference local"),
            (
                "partial",
                "--segment --reference local --local-merge partial",
            ),
        ],
    );
    check(&v, &["auto", "local", "partial"], &[]);
}

/// FCC: auto and global exact; local and partial 5 vacancies over in one
/// vacancy loop.
const LIMITS_FCC: [(&str, &str, i64, i64); 2] = [
    ("local", "vacancy_loop", 5, 0),
    ("partial", "vacancy_loop", 5, 0),
];
/// HCP: global adds 30 Frenkel pairs inside the interstitial loops (the
/// crystal displaced by nearly b/2); every other configuration is exact.
const LIMITS_HCP: [(&str, &str, i64, i64); 1] = [("global", "interstitial_loop", 30, 30)];

const KINDS: [&str; 6] = [
    "interstitial_loop",
    "vacancy_loop",
    "void",
    "vacancy",
    "divacancy",
    "dumbbell",
];

/// Large loops crowded together (R 38-54 A, 3 A apart, point defects and
/// voids 4-8 A from their rims; 3.5M atoms): their rims percolate into one
/// cluster across the box, and each loop's own region has a shell its
/// neighbours strain past one affine lattice. The local census counts each
/// loop's whole feature (its defect atoms linked within 2 bonds) as one
/// region, grown until its shell is coherent and refitted from the grain's
/// lattice when the chunk's is off (design §16.3d): exact, as is auto
/// (global with ambiguous atoms resolved). About 5 minutes in a release
/// build, most of it generating the block; far longer in debug, where it
/// skips.
#[test]
#[ignore = "expensive (3.5M atoms): run with --release --include-ignored"]
fn large_crowded_loops_are_counted_on_strained_shells() {
    if cfg!(debug_assertions) || !runnable() {
        eprintln!("skipping: a release build only");
        return;
    }
    let v = score(
        "large_crowded",
        &[
            "--cells",
            "120",
            "--loops",
            "8",
            "--loop-radius",
            "12",
            "17",
            "--loop-types",
            "111",
            "--voids",
            "4",
            "--void-radius",
            "1.5",
            "3",
            "--vacancies",
            "30",
            "--divacancies",
            "10",
            "--dumbbells",
            "20",
            "--close",
            "30",
            "--gap",
            "3",
            "--sigma",
            "0.045",
            "--seed",
            "3",
        ],
        &[("auto", ""), ("local", "--reference local")],
    );
    check(&v, &["auto", "local"], &[]);
}

/// One a/2<111> interstitial loop of about 98 A radius (35 bonds), with
/// point defects (1.8M atoms): its rim is one cluster wider than the 30
/// bonds a region was limited to, so local counted it atom by atom and lost
/// 892 of its 5298 interstitials. A region now grows to 60 bonds (about
/// 165 A in W), so local counts the loop's whole disc and is exact, as is
/// auto. About a minute in a release build.
#[test]
#[ignore = "expensive (1.8M atoms): run with --release --include-ignored"]
fn a_loop_wider_than_thirty_bonds_is_counted_as_one_region() {
    if cfg!(debug_assertions) || !runnable() {
        eprintln!("skipping: a release build only");
        return;
    }
    let v = score(
        "wide_loop",
        &[
            "--cells",
            "96",
            "--loops",
            "1",
            "--loop-radius",
            "30",
            "32",
            "--loop-types",
            "111",
            "--voids",
            "0",
            "--vacancies",
            "10",
            "--divacancies",
            "0",
            "--dumbbells",
            "10",
            "--close",
            "0",
            "--gap",
            "8",
            "--sigma",
            "0.045",
            "--seed",
            "11",
        ],
        &[("auto", ""), ("local", "--reference local")],
    );
    check(&v, &["auto", "local"], &[]);
}

/// Two pairs of grains 5° apart (`--misorient 5`; the polycrystal block
/// above otherwise, each grain bent 2°). Segmentation at 5° merges one pair
/// into one grain, which no lattice describes: a bent lattice fitted to it
/// smoothly puts 43 % of its atoms over 0.3 bonds off their sites (40 % not
/// along a slip), and counted against it auto fabricated 1404 vacancies and
/// 2154 interstitials at no feature. It is refused, and the merged grain is
/// counted locally: no interstitial is fabricated, though the boundary
/// inside it, unknown to the census, still puts vacancies in its interior.
/// At the default `--seg-threshold 2` the four grains are found and every
/// count is exact.
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn grains_a_few_degrees_apart_are_not_counted_against_one_bent_lattice() {
    if !has_python("numpy, scipy") {
        return;
    }
    let v = score_with(
        "gen_poly_ground_truth.py",
        "misoriented",
        &[
            "--layout",
            "fcc",
            "--box",
            "200",
            "--seed",
            "4",
            "--misorient",
            "5",
            "--",
            "--loops",
            "8",
            "--loop-radius",
            "3",
            "8",
            "--voids",
            "3",
            "--vacancies",
            "30",
            "--divacancies",
            "8",
            "--dumbbells",
            "15",
            "--close",
            "20",
            "--gap",
            "3",
            "--bend",
            "2",
        ],
        &[
            ("merged", "--segment --seg-threshold 5"),
            ("split", "--segment"),
        ],
    );
    check(&v, &["split"], &[]);
    let (sv, si) = spurious(&v, "merged");
    assert!(
        si <= 10,
        "merged: {si} spurious interstitials ({sv} vacancies)"
    );
    let log = v["scores"]["merged"]["stderr"].as_str().unwrap_or("");
    assert!(log.contains("more than one lattice"), "{log}");
}

/// Four grains each threaded by an interstitial loop its own size, whose
/// rim passes through the grain's centre (`--threading 1`; the polycrystal
/// block above otherwise, each grain bent 2°): the grain's boundaries cut
/// the loop, and its rim is a dislocation line ending on them. The loop
/// shifts a lens of the grain round its plane by up to half its Burgers
/// vector, 12-18 % of its atoms more than 0.3 bonds, which a bent lattice
/// must not take for a second grain. Its content, the loop's atoms more than
/// 3 bonds inside the grain, is kept by one (bent) lattice to within 10 %:
/// a Wigner-Seitz count spreads it over the lens, some of it into the
/// boundary's zone, where it is not known. The local census sees none of it
/// (an extra plane bounded by boundaries holds no site a coherent shell can
/// find).
#[test]
#[ignore = "expensive ground truth: run with --release --include-ignored"]
fn a_grain_threaded_by_a_loop_its_own_size_keeps_the_loops_content() {
    if !has_python("numpy, scipy") {
        return;
    }
    let v = score_with(
        "gen_poly_ground_truth.py",
        "threaded",
        &[
            "--layout",
            "fcc",
            "--box",
            "200",
            "--seed",
            "4",
            "--threading",
            "1",
            "--",
            "--loops",
            "6",
            "--loop-radius",
            "3",
            "6",
            "--voids",
            "2",
            "--vacancies",
            "20",
            "--divacancies",
            "6",
            "--dumbbells",
            "10",
            "--close",
            "10",
            "--gap",
            "3",
            "--bend",
            "2",
        ],
        &[("auto", "--segment")],
    );
    // A dumbbell or a vacancy in the loop's lens can take one of its
    // interstitials, or lose one to it.
    check(
        &v,
        &["auto"],
        &[("auto", "dumbbell", 0, 40), ("auto", "vacancy", 2, 2)],
    );
    let e = &v["scores"]["auto"]["by_kind"]["threading_interstitial_loop"];
    let (want, got) = (e["I"].as_i64().unwrap(), e["dI"].as_i64().unwrap());
    assert!(
        got.abs() * 10 <= want,
        "threading loops: {got} interstitials off their {want}"
    );
}

/// Massively overlapping cascades (research data, not distributed;
/// `RMDA_CASCADE_DIR`: one LAMMPS data file `data.lastframe-*` per metal,
/// potential and run, each a periodic single crystal of whole cells that kept
/// its atoms): `--reference periodic`
/// counts each against its one lattice, so V - I is exactly 0. Several hold
/// a box-spanning dislocation, round which loops round the box disagree by a
/// plane; the lattice that holds the atoms is the one they were cut from,
/// and the majority's is a plane off (V - I = one plane, thousands). A frame
/// no lattice through the loops conserves (its atoms are not one crystal's)
/// falls back to auto, saying so. The local census is no check here: it
/// misses defects stored as whole planes. Skipped without the directory.
#[test]
#[ignore = "cascade-data oracle: set RMDA_CASCADE_DIR, run with --include-ignored"]
fn cascade_frames_count_as_periodic_single_crystals() {
    let Some(dir) = std::env::var_os("RMDA_CASCADE_DIR") else {
        eprintln!("SKIPPED: RMDA_CASCADE_DIR not set");
        return;
    };
    let mut frames: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("data.lastframe-"))
        })
        .collect();
    frames.sort();
    assert!(!frames.is_empty(), "no data.lastframe-* in {dir:?}");
    let run = |f: &Path, reference: &str| -> (i64, i64, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_rmda"))
            .args(["defects", f.to_str().unwrap(), "--reference", reference])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let get = |k: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(&format!("{k}: ")))
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(-1)
        };
        (
            get("defects_vacancies"),
            get("defects_interstitials"),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let mut fell_back = 0;
    for f in &frames {
        let (v, i, err) = run(f, "periodic");
        if err.contains("not a periodic single crystal") {
            assert!(
                err.contains("as many sites as atoms"),
                "{f:?}: fell back for another reason: {err}"
            );
            fell_back += 1;
            continue;
        }
        assert_eq!(
            v, i,
            "{f:?}: V - I must be 0 in a crystal that kept its sites"
        );
    }
    assert!(
        fell_back * 10 <= frames.len(),
        "{fell_back} of {} frames fell back to auto",
        frames.len()
    );
}
