//! Build script for `transcribe-cpp-sys`.
//!
//! Source build is the primary path: the `cmake` crate drives the vendored
//! C++ tree with `TRANSCRIBE_INSTALL=ON`, and the link line is reconstructed
//! from NOTHING but the installed `lib/transcribe-link.json` manifest — the
//! same artifact the `link_smoke` CI lane compiles a toy C consumer against.
//! No per-platform link lists are hardcoded here (the whisper-rs drift class
//! this avoids).
//!
//! Prebuilt path: setting TRANSCRIBE_DIR (OPENSSL_DIR-style) to an install
//! prefix produced by `cmake --install` of a TRANSCRIBE_INSTALL=ON build
//! skips the source build entirely and links against that prefix's manifest
//! instead. Cargo features are inert there: the prebuilt already decided its
//! configuration (static/shared, backends), and the manifest records it.
//!
//! Cargo features map directly to CMake options:
//!   `shared`           -> TRANSCRIBE_BUILD_SHARED=ON (default: static)
//!   `dynamic-backends` -> the above + TRANSCRIBE_GGML_BACKEND_DL=ON (+ x86:
//!                         GGML_CPU_ALL_VARIANTS=ON, TRANSCRIBE_X86_CONSERVATIVE=ON)
//!   `metal`            -> TRANSCRIBE_METAL=ON   (Apple targets only; no-op elsewhere)
//!   `vulkan`           -> TRANSCRIBE_VULKAN=ON
//!   `cuda`             -> TRANSCRIBE_CUDA=ON
//!   `rocm`             -> TRANSCRIBE_HIP=ON
//!   `openmp`           -> TRANSCRIBE_USE_OPENMP=ON
//! macOS builds pin a portable CPU floor (GGML_NATIVE=OFF; x86_64 adds
//! SSE4.2 + AVX + F16C); `TRANSCRIBE_CMAKE_ARGS=-DGGML_NATIVE=ON` overrides.
//! Official-artifact hygiene flags (OpenMP/BLAS off) are deliberately NOT
//! forced here: a source build is the consumer's build (same philosophy as
//! the Python sdist).
//!
//! Escape hatch: anything else CMake accepts can be passed via the
//! TRANSCRIBE_CMAKE_ARGS (or CMAKE_ARGS) env var — see the passthrough at the
//! end of main(). This is the "no Cargo feature is a hard ceiling" guarantee.
//!
//! Windows: the native build runs through a short NTFS junction to OUT_DIR so
//! a stock machine builds the Vulkan backend from any checkout depth (MAX_PATH).

use std::env;
use std::path::{Path, PathBuf};

fn feature(name: &str) -> bool {
    env::var_os(format!("CARGO_FEATURE_{name}")).is_some()
}

/// Split a CMAKE_ARGS-style string into individual arguments, honoring simple
/// double-quotes so a value containing spaces survives (e.g. `-DFOO="a b"`).
/// Whitespace-separated otherwise; quotes are stripped from the emitted token.
fn split_cmake_args(s: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    for c in s.chars() {
        match c {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    args.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        args.push(cur);
    }
    args
}

fn main() {
    // CARGO_MANIFEST_DIR for this crate is the repo root (the sys crate's
    // manifest lives there so the tarball can carry the whole C++ tree).
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    for p in [
        "CMakeLists.txt",
        "CMakePresets.json",
        "include",
        "src",
        "ggml",
        "cmake",
        "bindings/rust/sys/build.rs",
        "bindings/rust/sys/src",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(p).display());
    }

    // Prebuilt path: TRANSCRIBE_DIR points at an existing install prefix (a
    // `cmake --install` tree from a TRANSCRIBE_INSTALL=ON configure). Skip the
    // source build and emit the link line from that prefix's manifest; the
    // manifest records the install's own posture (static/shared, backends), so
    // the Cargo features below never apply here.
    println!("cargo:rerun-if-env-changed=TRANSCRIBE_DIR");
    if let Some(dir) = env::var_os("TRANSCRIBE_DIR") {
        let prefix = PathBuf::from(dir);
        let manifest = find_manifest(&prefix).unwrap_or_else(|| {
            panic!(
                "TRANSCRIBE_DIR is set but no lib/transcribe-link.json (or lib64/) exists \
                 under {}. It must point at an install prefix of this library, produced by \
                 `cmake -B build -DTRANSCRIBE_INSTALL=ON && cmake --build build && \
                 cmake --install build --prefix <dir>`. Unset TRANSCRIBE_DIR to build \
                 the vendored sources instead.",
                prefix.display()
            )
        });
        println!("cargo:rerun-if-changed={}", manifest.display());
        // Reinstalling an edited library need not change the link manifest.
        // Watch its artifacts too, otherwise Windows keeps the old staged DLLs.
        for subdir in ["bin", "lib", "lib64", "include"] {
            let artifacts = prefix.join(subdir);
            if artifacts.exists() {
                println!("cargo:rerun-if-changed={}", artifacts.display());
            }
        }
        emit_link_lines(&prefix, &manifest);
        return;
    }

    for var in [
        "TRANSCRIBE_CACHE_DIR",
        "TRANSCRIBE_CACHE_KEEP",
        "TRANSCRIBE_FORCE_REBUILD",
        "TRANSCRIBE_CUDA_ARCHITECTURES",
        "CMAKE_CUDA_ARCHITECTURES",
        "TRANSCRIBE_NO_CCACHE",
        "TRANSCRIBE_CCACHE_PATH",
        "GGML_CCACHE",
        "TRANSCRIBE_NO_NINJA",
        "TRANSCRIBE_NINJA_PATH",
        "CMAKE_GENERATOR",
        "TRANSCRIBE_CMAKE_ARGS",
        "CMAKE_ARGS",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    // Explicit escape hatch: skip the persistent cache and compile from source.
    let force_rebuild = env::var_os("TRANSCRIBE_FORCE_REBUILD").is_some();
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));

    // `dynamic-backends` (loadable backend modules) requires a shared library,
    // so it implies `shared`. The Cargo manifest already encodes that implication
    // (`dynamic-backends = ["shared"]`), but treat it as load-bearing here too.
    let dynamic_backends = feature("DYNAMIC_BACKENDS");
    let shared = feature("SHARED") || dynamic_backends;
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_apple = matches!(target_os.as_str(), "macos" | "ios");
    let is_x86 = matches!(target_arch.as_str(), "x86" | "x86_64");

    let mut active_features = Vec::new();
    if shared {
        active_features.push("shared");
    }
    if dynamic_backends {
        active_features.push("dynamic-backends");
    }
    if feature("METAL") {
        active_features.push("metal");
    }
    if feature("VULKAN") {
        active_features.push("vulkan");
    }
    if feature("CUDA") {
        active_features.push("cuda");
    }
    if feature("ROCM") {
        active_features.push("rocm");
    }
    if feature("OPENMP") {
        active_features.push("openmp");
    }

    let is_cuda = feature("CUDA");
    let cuda_arch = resolve_cuda_arch(is_cuda);

    let cmake_args_env = env::var("TRANSCRIBE_CMAKE_ARGS")
        .or_else(|_| env::var("CMAKE_ARGS"))
        .ok();

    // Cache key includes a source-tree fingerprint (newest mtime, file count,
    // total size across tracked source dirs), targeted CUDA arch, and CMake
    // configure flags so the persistent cache invalidates automatically when
    // sources change, when switching between dev (single-arch) and release
    // (multi-arch), or when CMake configure flags change.
    let cache_key = compute_cache_key(
        &root,
        &target_os,
        &target_arch,
        &target_env,
        &active_features,
        cuda_arch.as_deref(),
        cmake_args_env.as_deref(),
    );
    let cache_dir = get_cache_root().join(&cache_key);

    // Persistent cache hit: copy the cached install into OUT_DIR and skip
    // CMake entirely — so repeated builds across target dirs only recompile
    // when sources or configuration change. Only an entry under this exact key
    // is ever used: a key-less fallback would hand one configuration's library
    // to another (e.g. CPU vs CUDA).
    if !force_rebuild && find_manifest(&cache_dir).is_some() {
        clear_install_tree(&out_dir);
        if copy_dir_all(&cache_dir, &out_dir).is_ok() {
            if let Some(manifest) = find_manifest(&out_dir) {
                println!(
                    "cargo:warning=transcribe-cpp-sys: [CACHE HIT] Using persistent cached build from {} (0s compile time)",
                    cache_dir.display()
                );
                emit_link_lines(&out_dir, &manifest);
                return;
            }
        }
    }

    println!(
        "cargo:warning=transcribe-cpp-sys: [CACHE MISS] Compiling transcribe-cpp via CMake..."
    );

    let mut cfg = cmake::Config::new(&root);
    cfg.profile("Release") // a transcription library always wants an optimized native core
        .define("TRANSCRIBE_INSTALL", "ON")
        .define("TRANSCRIBE_BUILD_TESTS", "OFF")
        .define("TRANSCRIBE_BUILD_EXAMPLES", "OFF")
        .define("TRANSCRIBE_BUILD_TOOLS", "OFF")
        .define("TRANSCRIBE_BUILD_SHARED", if shared { "ON" } else { "OFF" });

    // Ninja generator setup:
    // On Windows with MSVC, bootstrap the MSVC environment (via vcvars64.bat
    // if needed) and configure Ninja for fast parallel compilation if present.
    let explicit_non_ninja = env::var("CMAKE_GENERATOR")
        .is_ok_and(|g| !g.trim().is_empty() && !g.trim().eq_ignore_ascii_case("Ninja"));
    let ninja_disabled = env::var_os("TRANSCRIBE_NO_NINJA").is_some() || explicit_non_ninja;

    let mut using_ninja = false;
    if !ninja_disabled {
        let msvc_ok = target_env != "msvc" || setup_msvc_environment();
        if msvc_ok {
            if let Some(ninja_path) = find_ninja() {
                println!(
                    "cargo:warning=transcribe-cpp-sys: [NINJA] Using Ninja generator ({})",
                    ninja_path.display()
                );
                cfg.generator("Ninja");
                if ninja_path.is_absolute() {
                    cfg.define(
                        "CMAKE_MAKE_PROGRAM",
                        ninja_path.to_string_lossy().replace('\\', "/"),
                    );
                }
                using_ninja = true;
            }
        }
    }

    if !using_ninja {
        println!("cargo:warning=transcribe-cpp-sys: [BUILD] Using default CMake generator");
    }

    // Force optimization on MSVC. `.profile("Release")` only selects the *config*
    // (and CRT) of the Visual Studio multi-config generator — it does NOT
    // guarantee optimization. cmake-rs strips `/O*` from the cc-derived flags
    // ("let cmake deal with optimization") and then, for the VS generator,
    // overwrites CMAKE_<LANG>_FLAGS_RELEASE with those stripped flags — dropping
    // CMake's default `/O2 /Ob2 /DNDEBUG`. The "Release" build then compiles ggml
    // UNOPTIMIZED with assertions live: ~7x slower on CPU (realtime collapses to
    // ~1x) and a pred-heavy ~3x slower decode on Vulkan. Flags passed via
    // cflag/cxxflag are injected verbatim (un-stripped) into that same
    // CMAKE_<LANG>_FLAGS_RELEASE — the var the VS generator actually respects — so
    // re-adding them here restores optimization. (Off-MSVC the GNU/Clang lanes get
    // -O from the profile and CMake's Release init flags aren't stripped.)
    if target_env == "msvc" {
        for flag in ["/O2", "/Ob2", "/DNDEBUG"] {
            cfg.cflag(flag);
            cfg.cxxflag(flag);
        }
    }

    // Dynamic backend modules: each compute backend becomes a loadable module
    // next to libtranscribe, picked at runtime by transcribe_init_backends().
    // The root CMakeLists validates BACKEND_DL => SHARED and force-sets
    // GGML_NATIVE=OFF, so this just flips the knobs. On x86, fan the CPU backend
    // out into one module per ISA tier (runtime feature scoring) over the
    // SIGILL-safe x86 floor — the same posture the Linux/Windows cpu-vulkan
    // wheel lane ships. ALL_VARIANTS is an x86 concept; on arm a DL build is a
    // single portable CPU module.
    if dynamic_backends {
        cfg.define("TRANSCRIBE_GGML_BACKEND_DL", "ON");
        if is_x86 {
            cfg.define("GGML_CPU_ALL_VARIANTS", "ON");
            cfg.define("TRANSCRIBE_X86_CONSERVATIVE", "ON");
        }
    }

    // Metal: on Apple, set TRANSCRIBE_METAL EXPLICITLY to track the `metal`
    // feature. CMake defaults TRANSCRIBE_METAL ON on Apple Silicon, so without an
    // explicit OFF a `--no-default-features` (metal off) build would still enable
    // Metal — breaking Cargo.toml's "pure CPU build on macOS is
    // default-features = false" contract. Off Apple the feature is a no-op (CMake
    // already defaults it OFF).
    if is_apple {
        if feature("METAL") {
            cfg.define("TRANSCRIBE_METAL", "ON");
            // Self-contained installed tree: embed the metallib instead of a
            // sidecar default.metallib next to the lib (matches the shipped macOS
            // wheel posture; what the shared-infra link-smoke uses).
            cfg.define("GGML_METAL_EMBED_LIBRARY", "ON");
        } else {
            cfg.define("TRANSCRIBE_METAL", "OFF");
        }
    }
    // macOS CPU floor: never tune to the build host. An M2+ native build SIGILLs
    // on M1 and compiles out llamafile sgemm (1.2-2.1x slower). x86_64 pins the
    // macOS 10.15 ISA floor; a dynamic-backends build picks ISA at runtime.
    if target_os == "macos" {
        cfg.define("GGML_NATIVE", "OFF");
        if target_arch == "x86_64" && !dynamic_backends {
            for (opt, value) in [
                ("GGML_SSE42", "ON"),
                ("GGML_AVX", "ON"),
                ("GGML_F16C", "ON"),
                ("GGML_AVX2", "OFF"),
                ("GGML_FMA", "OFF"),
                ("GGML_BMI2", "OFF"),
            ] {
                cfg.define(opt, value);
            }
        }
    }
    if feature("VULKAN") {
        cfg.define("TRANSCRIBE_VULKAN", "ON");
    }
    if is_cuda {
        cfg.define("TRANSCRIBE_CUDA", "ON");
        if let Some(arch) = &cuda_arch {
            println!(
                "cargo:warning=transcribe-cpp-sys: [CUDA DEV] Auto-detected local GPU -> targeting {arch} (fast single-arch build)"
            );
            cfg.define("CMAKE_CUDA_ARCHITECTURES", arch);
        } else {
            println!(
                "cargo:warning=transcribe-cpp-sys: [CUDA RELEASE] Targeting full distribution multi-arch set"
            );
        }
    }
    if feature("ROCM") {
        cfg.define("TRANSCRIBE_HIP", "ON");
    }

    // ccache / sccache: compiler caching to accelerate recompilation on cache misses.
    // On Windows, sccache cannot parse nvcc response/command flags cleanly, so skip
    // wrapping CMAKE_CUDA_COMPILER_LAUNCHER with sccache there.
    let ccache_disabled = env::var_os("TRANSCRIBE_NO_CCACHE").is_some()
        || env::var("GGML_CCACHE").as_deref() == Ok("OFF");
    if !ccache_disabled {
        if let Some(ccache) = find_ccache() {
            println!(
                "cargo:warning=transcribe-cpp-sys: [CCACHE] Enabling compiler caching launcher ({})",
                ccache.display()
            );
            let ccache_str = ccache.to_string_lossy();
            cfg.define("CMAKE_C_COMPILER_LAUNCHER", &*ccache_str);
            cfg.define("CMAKE_CXX_COMPILER_LAUNCHER", &*ccache_str);
            let is_sccache = ccache_str.to_lowercase().contains("sccache");
            if is_cuda && !(is_sccache && target_os == "windows") {
                cfg.define("CMAKE_CUDA_COMPILER_LAUNCHER", &*ccache_str);
            }
        } else {
            cfg.define("GGML_CCACHE", "OFF");
        }
    } else {
        cfg.define("GGML_CCACHE", "OFF");
    }

    // Keep OpenMP OFF unless explicitly opted in. TRANSCRIBE_USE_OPENMP already
    // defaults OFF in CMake (the native ggml threadpool is the default path); we
    // set it explicitly here so `--features openmp` is the single switch. We keep
    // it OFF by default because OpenMP's `-fopenmp` shows up only as a manifest
    // link_flag → a `cargo:rustc-link-arg` that does NOT propagate to downstream
    // binaries, so a static consumer link would fail with undefined GOMP_*/omp_*
    // symbols. A self-contained static build is the default; `--features openmp`
    // opts in (and then owns providing the OpenMP runtime).
    cfg.define(
        "TRANSCRIBE_USE_OPENMP",
        if feature("OPENMP") { "ON" } else { "OFF" },
    );
    // No system BLAS dependency by default (Apple still uses Accelerate);
    // opt in via TRANSCRIBE_CMAKE_ARGS=-DTRANSCRIBE_USE_SYSTEM_BLAS=ON.
    cfg.define("TRANSCRIBE_USE_SYSTEM_BLAS", "OFF");
    // Windows no longer needs ggml's OpenMP. ggml's native CPU threadpool barrier
    // used to deadlock under MSVC (its spin `relax` compiled to a no-op, starving
    // an un-arrived worker), so OpenMP was the only multi-threaded CPU path there.
    // That barrier is fixed upstream (ggml-cpu.c: YieldProcessor relax + a
    // bounded-spin ggml_thread_yield fallback), so the native pool is correct on
    // MSVC — and avoids the vcomp pool that crashes at teardown when a host
    // dlopen/dlcloses this lib. We therefore leave GGML_OPENMP at its
    // CMakeLists-forced OFF on every platform; `--features openmp` is the only
    // opt-in. See the "OpenMP — CENTRAL POLICY" block in the root CMakeLists.txt.

    // Escape hatch: forward arbitrary configure args so the curated features are
    // never a hard ceiling. Anything CMake accepts (-DGGML_*, a -DTRANSCRIBE_*
    // the features don't cover, a toolchain define, ...) can be passed via
    // TRANSCRIBE_CMAKE_ARGS / CMAKE_ARGS. Fed AFTER the feature-derived defines
    // so a user -D wins on the first configure. Unsupported/untested by design —
    // it exists so a consumer is never blocked. The link line is still
    // reconstructed from the regenerated manifest, so whatever this turns on is
    // linked correctly with no per-flag knowledge here.
    if let Some(extra) = &cmake_args_env {
        for arg in split_cmake_args(extra) {
            cfg.configure_arg(arg);
        }
    }

    // Windows: build through a short junction to OUT_DIR so the native build
    // stays under MAX_PATH on stock machines (see windows_short_out_dir).
    let short = windows_short_out_dir();
    if let Some(short) = &short {
        cfg.out_dir(short);
    }

    // Clean build directory if generator changed (e.g. Visual Studio -> Ninja)
    // or if the build directory path changed / has stale CMakeCache pointing to an old location.
    let build_dir = short.as_ref().unwrap_or(&out_dir).join("build");
    if build_dir.exists() {
        let cache_txt = build_dir.join("CMakeCache.txt");
        let should_clean = if cache_txt.is_file() {
            if let Ok(content) = std::fs::read_to_string(&cache_txt) {
                let has_ninja = content.contains("CMAKE_GENERATOR:INTERNAL=Ninja");
                let build_dir_normalized = build_dir.to_string_lossy().replace('\\', "/");
                let path_mismatch = content.lines().any(|line| {
                    if let Some(rest) = line.strip_prefix("CMAKE_CACHEFILE_DIR:INTERNAL=") {
                        !rest.trim().eq_ignore_ascii_case(&build_dir_normalized)
                    } else {
                        false
                    }
                });
                using_ninja != has_ninja || path_mismatch
            } else {
                true
            }
        } else {
            false
        };

        // Also check if any external project cache in build/e has a path mismatch.
        let sub_cache = build_dir
            .join("e")
            .join("src")
            .join("vulkan-shaders-gen-build")
            .join("CMakeCache.txt");
        let sub_mismatch = if sub_cache.is_file() {
            if let Ok(content) = std::fs::read_to_string(&sub_cache) {
                let sub_dir_normalized = sub_cache
                    .parent()
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                content.lines().any(|line| {
                    if let Some(rest) = line.strip_prefix("CMAKE_CACHEFILE_DIR:INTERNAL=") {
                        !rest.trim().eq_ignore_ascii_case(&sub_dir_normalized)
                    } else {
                        false
                    }
                })
            } else {
                true
            }
        } else {
            false
        };

        if should_clean || sub_mismatch {
            println!(
                "cargo:warning=transcribe-cpp-sys: Generator changed or build path moved -> cleaning build directory {}",
                build_dir.display()
            );
            let _ = std::fs::remove_dir_all(&build_dir);
        }
    }

    // Builds + installs into OUT_DIR; the returned path IS the install prefix.
    // `cmake --install` only adds and overwrites, so the previous
    // configuration's install goes first (the build tree itself is kept).
    clear_install_tree(&out_dir);
    let prefix = cfg.build();
    // Emit downstream paths via the durable OUT_DIR, not the junction — cargo
    // caches them across builds, and the junction may be deleted between runs.
    let prefix = if short.is_some() {
        PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"))
    } else {
        prefix
    };

    let manifest = find_manifest(&prefix)
        .unwrap_or_else(|| panic!("transcribe-link.json not found under {}", prefix.display()));

    // Cache build artifacts to persistent storage for future builds. A partial
    // entry under this key (an interrupted save has no manifest, so it was a
    // miss) goes first, so the entry holds exactly this install.
    let _ = std::fs::remove_dir_all(&cache_dir);
    if let Err(e) = copy_dir_all(&prefix, &cache_dir) {
        println!(
            "cargo:warning=transcribe-cpp-sys: failed to cache build to {}: {e}",
            cache_dir.display()
        );
    } else {
        println!(
            "cargo:warning=transcribe-cpp-sys: [CACHE SAVED] Cached transcribe-cpp artifacts to {}",
            cache_dir.display()
        );
        evict_old_cache_entries(&get_cache_root(), &cache_dir);
    }

    emit_link_lines(&prefix, &manifest);
}

/// Windows MAX_PATH mitigation: a short NTFS junction (`%LOCALAPPDATA%\tcs\<hash>`,
/// no admin needed) resolving to OUT_DIR. The Vulkan ExternalProject nests ~185
/// chars past OUT_DIR, and MSBuild's FileTracker ignores LongPathsEnabled (FTK1011),
/// so the build root itself must be short. None = build in OUT_DIR (non-Windows,
/// or best-effort failure). Idempotent; hash-named per OUT_DIR so checkouts don't collide.
fn windows_short_out_dir() -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    // Backslash-normalize: mklink rejects forward slashes (MSYS-style CARGO_TARGET_DIR).
    let out_dir = PathBuf::from(env::var("OUT_DIR").ok()?.replace('/', "\\"));
    let Some(base) = env::var_os("LOCALAPPDATA")
        .or_else(|| env::var_os("TEMP"))
        .map(PathBuf::from)
    else {
        println!(
            "cargo:warning=transcribe-cpp-sys: neither LOCALAPPDATA nor TEMP is set; \
             building in OUT_DIR (may exceed Windows MAX_PATH in deep checkouts)"
        );
        return None;
    };
    let base = base.join("tcs");

    let mut hash: u64 = 0xcbf29ce484222325; // FNV-1a: stable across rustc versions
    for b in out_dir.to_string_lossy().bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let link = base.join(format!("{hash:016x}"));

    warn_fallback(
        std::fs::create_dir_all(&out_dir),
        "create junction target",
        &out_dir,
    )?;
    // symlink_metadata (not exists()) so a dangling junction is detected and reclaimed.
    if std::fs::symlink_metadata(&link).is_ok() {
        match (
            std::fs::canonicalize(&link),
            std::fs::canonicalize(&out_dir),
        ) {
            (Ok(a), Ok(b)) if a == b => return Some(link),
            // remove_dir fails if something non-junction squats here (e.g. a
            // backup tool materialized it as a real tree); the warning names
            // the path so the user knows what to delete.
            _ => warn_fallback(std::fs::remove_dir(&link), "remove stale junction", &link)?,
        }
    }
    warn_fallback(
        std::fs::create_dir_all(&base),
        "create junction parent",
        &base,
    )?;

    // No std API creates junctions; mklink /J needs no extra deps.
    let output = std::process::Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(&link)
        .arg(&out_dir)
        .output();
    let created = output.as_ref().map(|o| o.status.success()).unwrap_or(false);
    let verified = created
        && matches!(
            (std::fs::canonicalize(&link), std::fs::canonicalize(&out_dir)),
            (Ok(a), Ok(b)) if a == b
        );
    if !verified {
        // Best-effort: fall back to building in the deep OUT_DIR.
        let detail = output
            .map(|o| {
                String::from_utf8_lossy(if o.stderr.is_empty() {
                    &o.stdout
                } else {
                    &o.stderr
                })
                .trim()
                .to_string()
            })
            .unwrap_or_else(|e| e.to_string());
        println!(
            "cargo:warning=transcribe-cpp-sys: could not create short build junction {} -> {} ({detail}); \
             building in OUT_DIR (may exceed Windows MAX_PATH in deep checkouts)",
            link.display(),
            out_dir.display()
        );
        return None;
    }
    Some(link)
}

/// Best-effort junction setup step: on failure, warn like the mklink branch
/// and bail to the deep-OUT_DIR fallback via `?`. Cargo hides build-script
/// warnings for registry crates unless the build fails — so this is silent on
/// success and visible exactly when a deep-path build dies of MAX_PATH.
fn warn_fallback<T, E: std::fmt::Display>(
    res: Result<T, E>,
    action: &str,
    path: &Path,
) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(e) => {
            println!(
                "cargo:warning=transcribe-cpp-sys: could not {action} {} ({e}); \
                 building in OUT_DIR (may exceed Windows MAX_PATH in deep checkouts)",
                path.display()
            );
            None
        }
    }
}

/// GNUInstallDirs picks `lib` or `lib64`; find the manifest under either.
fn find_manifest(prefix: &Path) -> Option<PathBuf> {
    for libdir in ["lib", "lib64"] {
        let p = prefix.join(libdir).join("transcribe-link.json");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Convert a conventional absolute Unix library filename into the Cargo native
/// library kind/name pair. `rustc-link-lib` propagates through dependent Rust
/// crates; a raw `rustc-link-arg=/path/to/lib` does not.
fn cargo_library_name(path: &Path) -> Option<(&'static str, String)> {
    let file = path.file_name()?.to_str()?;
    let file = file.strip_prefix("lib")?;

    if let Some(name) = file.strip_suffix(".dll.a") {
        return Some(("dylib", name.to_owned()));
    }
    if let Some(name) = file.strip_suffix(".a") {
        return Some(("static", name.to_owned()));
    }
    for suffix in [".so", ".dylib", ".tbd"] {
        if let Some(name) = file.strip_suffix(suffix) {
            return Some(("dylib", name.to_owned()));
        }
    }
    None
}

fn emit_link_lines(prefix: &Path, manifest_path: &Path) {
    let text = std::fs::read_to_string(manifest_path).expect("read transcribe-link.json");
    let json: serde_json::Value = serde_json::from_str(&text).expect("parse transcribe-link.json");

    let strs = |key: &str| -> Vec<String> {
        json[key]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };

    let shared = json["shared"].as_bool().unwrap_or(false);
    let lib_dir = prefix.join(json["lib_dir"].as_str().unwrap_or("lib"));
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    // Archives (static) or the single shared lib. The manifest order is
    // single-pass-GNU-ld safe (each archive's undefined refs resolve in a
    // later one: transcribe -> ggml -> backends -> ggml-base).
    let kind = if shared { "dylib" } else { "static" };
    for name in strs("libraries") {
        println!("cargo:rustc-link-lib={kind}={name}");
    }

    // Absolute library paths (e.g. ROCm SDK libraries, compiler-rt, or a
    // find_package(BLAS) result). Express conventional library files as
    // search-dir + rustc-link-lib rather than a raw rustc-link-arg: native
    // library directives propagate from this -sys crate to final downstream
    // binaries, while link arguments only affect this crate's own artifacts.
    // Keep the exact-path fallback for an unusual linker input that cannot be
    // represented as a conventional native library.
    for path in strs("library_paths") {
        let path = Path::new(&path);
        if let (Some(parent), Some((kind, name))) = (path.parent(), cargo_library_name(path)) {
            println!("cargo:rustc-link-search=native={}", parent.display());
            println!("cargo:rustc-link-lib={kind}={name}");
        } else {
            println!("cargo:rustc-link-arg={}", path.display());
        }
    }
    // System libraries the C++/backend archives drag in.
    for name in strs("system_libs") {
        println!("cargo:rustc-link-lib=dylib={name}");
    }
    // Apple frameworks (Metal/Foundation/Accelerate...).
    for name in strs("frameworks") {
        println!("cargo:rustc-link-lib=framework={name}");
    }
    // Extra link flags (e.g. -fopenmp).
    for flag in strs("link_flags") {
        println!("cargo:rustc-link-arg={flag}");
    }
    // Shared posture: the installed libs carry $ORIGIN/@loader_path rpaths, but
    // the consumer binary still needs to find lib_dir itself. Unix uses an
    // rpath; Windows has no rpath (the DLL resolves via PATH / the exe dir), so
    // nothing is emitted there. NOTE: rustc-link-arg does NOT propagate to
    // downstream crates, so this rpath only reaches THIS crate's own artifacts
    // (the -sys smoke tests). The safe crate re-emits it for its tests/examples
    // — see bindings/rust/transcribe-cpp/build.rs.
    let is_windows = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    if shared && !is_windows {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
    // Windows has no rpath: a shared-posture binary resolves transcribe.dll +
    // the ggml DLLs from PATH or its OWN directory.
    //
    // 1. Search path (layout-independent): `cargo run` / `cargo test` prepend
    //    every build-script `rustc-link-search` dir that lies inside the
    //    target/build dir to PATH. Since Cargo 1.100's build-dir layout, test
    //    executables run from a per-unit `build/<pkg>/<hash>/out/` dir that no
    //    build script can predict, so this is what keeps tests working. It
    //    covers prebuilt TRANSCRIBE_DIR prefixes only if they are under target/.
    // 2. Copies: for artifacts launched directly (not via cargo), stage the
    //    DLLs next to the uplifted bins/examples.
    if shared && is_windows {
        println!(
            "cargo:rustc-link-search=native={}",
            prefix.join("bin").display()
        );
        stage_windows_dlls(prefix);
    }

    // Metadata for the safe crate's build script (DEP_TRANSCRIBE_* because this
    // crate sets `links = "transcribe"`). The wrapper re-emits these one more hop
    // as DEP_TRANSCRIBE_CPP_* for downstream packaging — see its build.rs.
    println!(
        "cargo:include_dir={}",
        prefix
            .join(json["include_dir"].as_str().unwrap_or("include"))
            .display()
    );
    println!("cargo:lib_dir={}", lib_dir.display());

    // Runtime-artifact dirs for downstream PACKAGING. Only a shared posture
    // produces separate runtime files to ship next to a consumer's executable;
    // a static build bakes everything into the consumer binary, so these stay
    // unset and the consumer reads their absence as "nothing to bundle".
    if shared {
        let bin_dir = prefix.join("bin");
        // The ONE directory a consumer copies into their installer. Windows keeps
        // the runtime DLLs in bin/; on Unix the .so/.dylib live in lib_dir. A
        // single value so the consumer needs no per-OS cfg — `bin_dir` alone
        // would be too Windows-specific.
        let runtime_dir = if is_windows { &bin_dir } else { &lib_dir };
        println!("cargo:runtime_dir={}", runtime_dir.display());
        println!("cargo:bin_dir={}", bin_dir.display());
        // dynamic-backends: the loadable compute modules (a ggml backend subdir,
        // or bin/ on Windows). The manifest already records the install-relative
        // path; forward it so a consumer bundles the modules too — without them a
        // relocated DL build registers zero compute devices.
        if let Some(rel) = json["module_dir"].as_str() {
            println!("cargo:module_dir={}", prefix.join(rel).display());
        }
    }
}

/// Copy the installed runtime DLLs (`<prefix>/bin/*.dll` — transcribe.dll plus
/// the ggml DLLs) next to every artifact cargo will build, so a shared-posture
/// consumer's tests/examples/bins find them with no rpath (Windows has none)
/// and no PATH fiddling. Windows + `shared` only; a no-op anywhere else.
///
/// Windows resolves a process's DLLs from the EXE's own directory first. Bins
/// are uplifted into the profile root and examples into `examples/`; tests
/// lived in `deps/` before Cargo 1.100, so all three get the DLLs. (Tests now
/// run from a per-unit build dir and find the DLLs through the
/// `rustc-link-search` PATH entry instead; see emit_link_lines.) This runs from the -sys build
/// script (it owns the native build), which is always in the dep graph, so it
/// covers the safe crate's artifacts too. Best-effort: copy failures warn
/// rather than fail the build.
fn stage_windows_dlls(prefix: &Path) {
    let bin_dir = prefix.join("bin");
    let dlls: Vec<PathBuf> = match std::fs::read_dir(&bin_dir) {
        Ok(entries) => entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("dll"))
            .collect(),
        Err(_) => Vec::new(),
    };
    if dlls.is_empty() {
        println!(
            "cargo:warning=transcribe-cpp-sys: no DLLs under {} to stage for the shared posture",
            bin_dir.display()
        );
        return;
    }
    // OUT_DIR is <profile>/build/<crate>-<hash>/out (Cargo < 1.100) or
    // <profile>/build/<crate>/<hash>/out (the new build-dir layout); the
    // profile root is the parent of the `build` ancestor in both.
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let Some(profile_dir) = out_dir
        .ancestors()
        .skip(1)
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(Path::parent)
    else {
        return;
    };
    for sub in ["", "deps", "examples"] {
        let dest = if sub.is_empty() {
            profile_dir.to_path_buf()
        } else {
            profile_dir.join(sub)
        };
        let _ = std::fs::create_dir_all(&dest);
        for dll in &dlls {
            if let Some(name) = dll.file_name() {
                let _ = std::fs::copy(dll, dest.join(name));
            }
        }
        // The copy is additive, so a ggml backend module this configuration
        // does not build (e.g. a CUDA build's ggml-cuda.dll staged before a
        // CPU-only build) would stay beside the executables and be loaded from
        // there. The ggml DLLs are this library's own; any not in the current
        // install goes.
        if let Ok(entries) = std::fs::read_dir(&dest) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                let ours = name.starts_with("ggml") && name.ends_with(".dll");
                if ours
                    && !dlls
                        .iter()
                        .any(|d| d.file_name().and_then(|n| n.to_str()) == Some(name))
                {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
}

/// Root directory for persistent out-of-tree transcribe.cpp build artifacts.
/// (TRANSCRIBE_DIR never reaches here: main() links it directly.)
fn get_cache_root() -> PathBuf {
    if let Ok(dir) = env::var("TRANSCRIBE_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    let base = if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .or_else(|| env::var_os("APPDATA"))
            .or_else(|| env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("C:\\ProgramData"))
    } else {
        env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .unwrap_or_else(|| PathBuf::from("/tmp"))
    };
    base.join("transcribe_cpp_cache")
}

/// Compute a unique cache key for the target platform, enabled features,
/// CMake configure flags, and source tree fingerprint. The source fingerprint
/// (newest mtime, file count, total size across tracked source dirs) ensures
/// the cache invalidates when any source file changes. Hashing cmake_args
/// ensures changing CMake build flags invalidates the cache and triggers a
/// reconfigure.
fn compute_cache_key(
    root: &Path,
    target_os: &str,
    target_arch: &str,
    target_env: &str,
    features: &[&str],
    cuda_arch: Option<&str>,
    cmake_args: Option<&str>,
) -> String {
    let mut s = format!("{target_os}-{target_arch}-{target_env}-release-");
    let mut sorted_features = features.to_vec();
    sorted_features.sort();
    for f in sorted_features {
        s.push_str(f);
        s.push('_');
    }
    if let Some(arch) = cuda_arch {
        s.push_str("cudaarch-");
        s.push_str(arch);
        s.push('_');
    }
    if let Some(extra) = cmake_args {
        let trimmed = extra.trim();
        if !trimmed.is_empty() {
            s.push_str("args-");
            s.push_str(trimmed);
            s.push('_');
        }
    }
    s.push_str(&format!("src-{}", max_source_mtime(root)));
    let mut hash: u64 = 0xcbf29ce484222325; // FNV-1a: stable across rustc versions
    for b in s.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{target_os}_{target_arch}_{target_env}_{hash:016x}")
}

/// Probe the local GPU compute capability via nvidia-smi.
fn probe_local_gpu_arch() -> Option<String> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next()?.trim();
    let mut parts = line.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;

    let arch = format!("{major}{minor}");
    if major >= 12 {
        Some(format!("{arch}a-real"))
    } else {
        Some(format!("{arch}-real"))
    }
}

/// Resolve the CUDA target architecture policy.
///
/// Returns `Some(arch)` for a specific architecture (e.g. "89-real" for local dev),
/// or `None` when building the full multi-arch distribution set (for release builds).
fn resolve_cuda_arch(is_cuda: bool) -> Option<String> {
    if !is_cuda {
        return None;
    }

    if let Ok(val) =
        env::var("TRANSCRIBE_CUDA_ARCHITECTURES").or_else(|_| env::var("CMAKE_CUDA_ARCHITECTURES"))
    {
        let val = val.trim();
        if val == "default" {
            return None; // None signals CMake default / full multi-arch
        }
        if val == "auto" {
            return probe_local_gpu_arch();
        }
        if !val.is_empty() {
            return Some(val.to_string());
        }
    }

    // Default policy:
    // Dev build (`cargo run`, `cargo test` -> PROFILE == "debug" or DEBUG == "true"):
    // auto-detect local GPU for fast single-architecture compilation.
    // Release build (`cargo build --release` -> PROFILE == "release"):
    // full multi-arch distribution set.
    let profile = env::var("PROFILE").unwrap_or_default();
    let debug_var = env::var("DEBUG").unwrap_or_default();
    let is_dev = profile == "debug" || debug_var == "true" || debug_var == "1" || debug_var == "2";

    if is_dev {
        probe_local_gpu_arch()
    } else {
        None
    }
}

/// Find ccache or sccache on PATH, from TRANSCRIBE_CCACHE_PATH, or in standard developer tool locations.
fn find_ccache() -> Option<PathBuf> {
    if let Ok(p) = env::var("TRANSCRIBE_CCACHE_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    for bin in ["ccache", "sccache"] {
        if std::process::Command::new(bin)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some(PathBuf::from(bin));
        }
    }
    if let Some(userprofile) = env::var_os("USERPROFILE") {
        let user_path = PathBuf::from(userprofile);
        for name in ["ccache.exe", "sccache.exe"] {
            let cargo_bin = user_path.join(".cargo").join("bin").join(name);
            if cargo_bin.is_file() {
                return Some(cargo_bin);
            }
            let local_bin = user_path
                .join("AppData")
                .join("Local")
                .join("bin")
                .join(name);
            if local_bin.is_file() {
                return Some(local_bin);
            }
        }
    }
    None
}

/// Find ninja executable path on PATH, from TRANSCRIBE_NINJA_PATH, or in Visual Studio CMake directory.
fn find_ninja() -> Option<PathBuf> {
    if let Ok(p) = env::var("TRANSCRIBE_NINJA_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if std::process::Command::new("ninja")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return Some(PathBuf::from("ninja"));
    }
    #[cfg(windows)]
    if let Some(vs_ninja) = find_vs_ninja() {
        return Some(vs_ninja);
    }
    None
}

#[cfg(windows)]
fn locate_vswhere() -> PathBuf {
    let default_path =
        PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if default_path.is_file() {
        return default_path;
    }
    if let Some(pf86) = env::var_os("ProgramFiles(x86)") {
        return PathBuf::from(pf86).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    }
    default_path
}

#[cfg(windows)]
fn find_vs_ninja() -> Option<PathBuf> {
    let vswhere_path = locate_vswhere();
    if !vswhere_path.is_file() {
        return None;
    }
    let output = std::process::Command::new(&vswhere_path)
        .args(["-latest", "-products", "*", "-property", "installationPath"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let vs_install = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    if vs_install.is_empty() {
        return None;
    }
    let vs_ninja = PathBuf::from(vs_install)
        .join(r"Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe");
    vs_ninja.is_file().then_some(vs_ninja)
}

#[cfg(not(windows))]
fn setup_msvc_environment() -> bool {
    true
}

/// Setup MSVC environment on Windows if cl.exe is not in PATH.
/// Returns true if MSVC environment is active/ready.
#[cfg(windows)]
fn setup_msvc_environment() -> bool {
    use std::os::windows::process::CommandExt;

    // If cl.exe is already runnable, environment is already set up.
    if std::process::Command::new("cl.exe").output().is_ok() {
        return true;
    }

    let vswhere_path = locate_vswhere();
    if !vswhere_path.is_file() {
        println!(
            "cargo:warning=transcribe-cpp-sys: [MSVC] vswhere.exe not found at {}",
            vswhere_path.display()
        );
        return false;
    }

    let output = match std::process::Command::new(&vswhere_path)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        Ok(o) => {
            println!(
                "cargo:warning=transcribe-cpp-sys: [MSVC] vswhere failed with status {:?}",
                o.status
            );
            return false;
        }
        Err(e) => {
            println!("cargo:warning=transcribe-cpp-sys: [MSVC] vswhere execution error: {e}");
            return false;
        }
    };

    let vs_install = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if vs_install.is_empty() {
        println!(
            "cargo:warning=transcribe-cpp-sys: [MSVC] vswhere returned empty installation path"
        );
        return false;
    }

    let vcvars_bat = PathBuf::from(&vs_install).join(r"VC\Auxiliary\Build\vcvars64.bat");
    if !vcvars_bat.is_file() {
        println!(
            "cargo:warning=transcribe-cpp-sys: [MSVC] vcvars64.bat not found at {}",
            vcvars_bat.display()
        );
        return false;
    }

    let mut cmd = std::process::Command::new("cmd");
    cmd.args(["/d", "/s", "/c"]);
    cmd.raw_arg(format!("\"\"{}\" >nul && set\"", vcvars_bat.display()));

    let cmd_output = match cmd.output() {
        Ok(o) if o.status.success() => o,
        Ok(o) => {
            let stderr = String::from_utf8_lossy(&o.stderr);
            println!(
                "cargo:warning=transcribe-cpp-sys: [MSVC] vcvars64.bat failed with status {:?}: {}",
                o.status,
                stderr.trim()
            );
            return false;
        }
        Err(e) => {
            println!("cargo:warning=transcribe-cpp-sys: [MSVC] cmd.exe execution error: {e}");
            return false;
        }
    };

    let env_text = String::from_utf8_lossy(&cmd_output.stdout);
    let mut count = 0;
    for line in env_text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            if !key.is_empty() && key != "PROMPT" {
                env::set_var(key, v.trim());
                count += 1;
            }
        }
    }
    println!(
        "cargo:warning=transcribe-cpp-sys: [MSVC] Loaded {count} environment variables from vcvars64.bat"
    );
    true
}

/// Keep the cache root bounded: every source change or configuration adds a
/// full install (100+ MB with CUDA), and nothing else ever removes one. After
/// a save, entries beyond the newest TRANSCRIBE_CACHE_KEEP (default 6) are
/// deleted, oldest first. Only directories named like this script's keys
/// (`<os>_<arch>_<env>_<16 hex>`) are candidates, and never the one just saved,
/// so a custom TRANSCRIBE_CACHE_DIR holding anything else is left alone.
fn evict_old_cache_entries(root: &Path, keep_dir: &Path) {
    let keep = env::var("TRANSCRIBE_CACHE_KEEP")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(6)
        .max(1);
    let is_key = |name: &str| {
        let hash = name.rsplit('_').next().unwrap_or("");
        name.matches('_').count() >= 3
            && hash.len() == 16
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
    };
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|e| is_key(&e.file_name().to_string_lossy()))
        .filter(|e| e.path() != keep_dir)
        .filter_map(|e| {
            let mtime = e.metadata().and_then(|m| m.modified()).ok()?;
            Some((mtime, e.path()))
        })
        .collect();
    // The entry just saved counts toward `keep`.
    if found.len() < keep {
        return;
    }
    found.sort_by_key(|e| std::cmp::Reverse(e.0)); // newest first
    for (_, stale) in found.into_iter().skip(keep - 1) {
        if std::fs::remove_dir_all(&stale).is_ok() {
            println!(
                "cargo:warning=transcribe-cpp-sys: [CACHE EVICT] Removed old cached build {}",
                stale.display()
            );
        }
    }
}

/// Fingerprint the source trees that participate in the native build: the
/// newest file modification time plus the file count and total size. When a
/// source file changes (git pull, local edit) the newest mtime advances; a
/// deleted or replaced file that leaves the newest mtime alone still moves the
/// count or the size. Either way the cache key changes, forcing a recompile.
/// Metadata-based (not a content hash) for speed.
fn max_source_mtime(root: &Path) -> String {
    let mut fp = SourceFingerprint::default();
    for p in [
        "CMakeLists.txt",
        "CMakePresets.json",
        "include",
        "src",
        "ggml",
        "cmake",
        "bindings/rust/sys",
    ] {
        walk_mtimes(&root.join(p), &mut fp);
    }
    let mtime = match fp
        .max
        .and_then(|t| t.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
    {
        Some(d) => format!("{:016x}", d.as_nanos()),
        None => "0".to_string(),
    };
    format!("{mtime}-{}-{}", fp.files, fp.bytes)
}

#[derive(Default)]
struct SourceFingerprint {
    max: Option<std::time::SystemTime>,
    files: u64,
    bytes: u64,
}

fn walk_mtimes(path: &Path, fp: &mut SourceFingerprint) {
    if path.is_file() {
        if let Ok(meta) = path.metadata() {
            fp.files += 1;
            fp.bytes = fp.bytes.wrapping_add(meta.len());
            if let Ok(mtime) = meta.modified() {
                if fp.max.is_none_or(|m| mtime > m) {
                    fp.max = Some(mtime);
                }
            }
        }
    } else if path.is_dir() {
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name == "."
                    || name == ".."
                    || name.starts_with('.')
                    || name == "target"
                    || name == "build"
                {
                    continue;
                }
                walk_mtimes(&entry.path(), fp);
            }
        }
    }
}

/// Remove the install tree a previous configuration left in OUT_DIR.
///
/// Cargo keeps one OUT_DIR per build of this crate, and a change of
/// TRANSCRIBE_CMAKE_ARGS, the CUDA architectures or the cache root reruns this
/// script in that same OUT_DIR. Neither a cache restore (a copy) nor
/// `cmake --install` removes files the new configuration does not produce, so
/// a CPU-only build after a CUDA one kept the CUDA build's `ggml-cuda.dll` in
/// `bin/`: the library found it on its backend search path (a "CPU" build
/// registered a CUDA device from another engine revision), downstream
/// packaging staged it, and the next cache save stored it under the CPU key.
/// Only the install directories go; the CMake build tree (`build/`) stays, so
/// an incremental build is still incremental.
fn clear_install_tree(out_dir: &Path) {
    for sub in ["bin", "lib", "lib64", "include", "share"] {
        let dir = out_dir.join(sub);
        if dir.exists() {
            if let Err(e) = std::fs::remove_dir_all(&dir) {
                println!(
                    "cargo:warning=transcribe-cpp-sys: could not clear {} ({e}); a file from a previous configuration may remain",
                    dir.display()
                );
            }
        }
    }
}

/// Recursively copy a directory tree, skipping intermediate build artifacts.
fn copy_dir_all(src: &Path, dst: &Path) -> std::io::Result<()> {
    if !src.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if name_str == "build" || name_str == "CMakeFiles" || name_str.starts_with('.') {
            continue;
        }
        let ty = entry.file_type()?;
        let dst_path = dst.join(&file_name);
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &dst_path)?;
        } else {
            std::fs::copy(entry.path(), dst_path)?;
        }
    }
    Ok(())
}
