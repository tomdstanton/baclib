//! Compiles vendored C Prodigal v2.6.3, Easel-free HMMER 3.4 SIMD kernels, and DP prefilters.
//! Verbatim upstream C archives compile with `.warnings(false)`; all custom `baclib` C shims,
//! bridges, and SIMD filters compile in separate `.warnings(true)` targets.

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=vendor/prodigal");
    println!("cargo:rerun-if-changed=vendor/hmmer");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let mut objs = Vec::new();

    // 1a. Verbatim upstream Prodigal v2.6.3 C core
    objs.extend(
        cc::Build::new()
            .include("vendor/prodigal")
            .opt_level(3)
            .warnings(false)
            .files([
                "vendor/prodigal/bitmap.c",
                "vendor/prodigal/dprog.c",
                "vendor/prodigal/gene.c",
                "vendor/prodigal/metagenomic.c",
                "vendor/prodigal/node.c",
                "vendor/prodigal/sequence.c",
                "vendor/prodigal/training.c",
            ])
            .compile_intermediates(),
    );

    // 1b. Custom Prodigal NEON/scalar + AVX2 SIMD node-connection prefilters (strict warnings)
    objs.extend(
        cc::Build::new()
            .include("vendor/prodigal")
            .opt_level(3)
            .warnings(true)
            .file("vendor/prodigal/prodigal_simd.c")
            .compile_intermediates(),
    );

    let mut avx2 = cc::Build::new();
    avx2.include("vendor/prodigal")
        .opt_level(3)
        .warnings(true)
        .file("vendor/prodigal/prodigal_avx2.c");
    if target_arch == "x86_64" {
        if target_env == "msvc" {
            avx2.flag_if_supported("/arch:AVX2");
        } else {
            avx2.flag_if_supported("-mavx2");
        }
    }
    objs.extend(avx2.compile_intermediates());

    // 2a. Verbatim upstream HMMER 3.4 Plan7 + NEON/SSE4.1 C kernels
    let mut hmmer = cc::Build::new();
    hmmer
        .include("vendor/hmmer")
        .opt_level(3)
        .warnings(false)
        .files([
            "vendor/hmmer/evalues.c",
            "vendor/hmmer/logsum.c",
            "vendor/hmmer/modelconfig.c",
            "vendor/hmmer/p7_bg.c",
            "vendor/hmmer/p7_domaindef.c",
            "vendor/hmmer/p7_hmm.c",
            "vendor/hmmer/p7_profile.c",
            "vendor/hmmer/p7_spensemble.c",
            "vendor/hmmer/p7_trace.c",
        ]);
    if target_arch == "aarch64" {
        hmmer.include("vendor/hmmer/impl_neon").files([
            "vendor/hmmer/impl_neon/decoding.c",
            "vendor/hmmer/impl_neon/esl_neon.c",
            "vendor/hmmer/impl_neon/fwdback.c",
            "vendor/hmmer/impl_neon/msvfilter.c",
            "vendor/hmmer/impl_neon/null2.c",
            "vendor/hmmer/impl_neon/optacc.c",
            "vendor/hmmer/impl_neon/p7_omx.c",
            "vendor/hmmer/impl_neon/p7_oprofile.c",
            "vendor/hmmer/impl_neon/ssvfilter.c",
            "vendor/hmmer/impl_neon/stotrace.c",
            "vendor/hmmer/impl_neon/vitfilter.c",
        ]);
    } else if target_arch == "x86_64" {
        hmmer.include("vendor/hmmer/impl_sse").files([
            "vendor/hmmer/impl_sse/decoding.c",
            "vendor/hmmer/impl_sse/esl_sse.c",
            "vendor/hmmer/impl_sse/fwdback.c",
            "vendor/hmmer/impl_sse/msvfilter.c",
            "vendor/hmmer/impl_sse/null2.c",
            "vendor/hmmer/impl_sse/optacc.c",
            "vendor/hmmer/impl_sse/p7_omx.c",
            "vendor/hmmer/impl_sse/p7_oprofile.c",
            "vendor/hmmer/impl_sse/ssvfilter.c",
            "vendor/hmmer/impl_sse/stotrace.c",
            "vendor/hmmer/impl_sse/vitfilter.c",
        ]);
        if target_env != "msvc" {
            hmmer.flag_if_supported("-msse4.1");
        }
    }
    objs.extend(hmmer.compile_intermediates());

    // 2b. Custom Easel-free runtime shim & thread-safe HMMER bridge (strict warnings)
    let mut hmmer_bridge = cc::Build::new();
    hmmer_bridge
        .include("vendor/hmmer")
        .opt_level(3)
        .warnings(true)
        .files(["vendor/hmmer/esl_shim.c", "vendor/hmmer/hmmer_bridge.c"]);
    if target_arch == "aarch64" {
        hmmer_bridge.include("vendor/hmmer/impl_neon");
    } else if target_arch == "x86_64" {
        hmmer_bridge.include("vendor/hmmer/impl_sse");
        if target_env != "msvc" {
            hmmer_bridge.flag_if_supported("-msse4.1");
        }
    }
    objs.extend(hmmer_bridge.compile_intermediates());

    // Pack all vendored C objects into one static archive so single-pass GNU ld.bfd
    // (e.g. manylinux_2_28_aarch64) resolves mutual bridge <-> core references in one pass.
    let mut archive = cc::Build::new();
    for obj in objs {
        archive.object(obj);
    }
    archive.compile("baclib_vendor");

    // Fail at link time on Linux if any symbol in the pure C-ABI cdylib is unresolved.
    if target_os == "linux" {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,defs");
    }
}
