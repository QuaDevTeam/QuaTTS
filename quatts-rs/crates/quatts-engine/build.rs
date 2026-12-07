use std::path::PathBuf;

fn find_mlx_root() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("QUATTS_MLX_DIR") {
        let p = PathBuf::from(custom);
        if p.join("include/mlx/mlx.h").exists() && p.join("lib/libmlx.dylib").exists() {
            return Some(p);
        }
    }

    // Check workspace local venv first (e.g., <repo>/.venvs/mlx/...)
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("../../..");
    for py_ver in ["python3.12", "python3.13", "python3.11"] {
        let candidate = repo_root.join(format!(".venvs/mlx/lib/{py_ver}/site-packages/mlx"));
        if candidate.join("include/mlx/mlx.h").exists()
            && candidate.join("lib/libmlx.dylib").exists()
        {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
    }

    // Check Homebrew MLX installation
    for prefix in ["/opt/homebrew", "/usr/local"] {
        let p = PathBuf::from(prefix);
        if p.join("include/mlx/mlx.h").exists() && p.join("lib/libmlx.dylib").exists() {
            return Some(p);
        }
    }
    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_mlx_native)");
    println!("cargo:rerun-if-env-changed=QUATTS_MLX_DIR");
    println!("cargo:rerun-if-changed=cpp/drama3_mlx.h");
    println!("cargo:rerun-if-changed=cpp/drama3_mlx.cpp");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if target_os == "macos" && target_arch == "aarch64" {
        if let Some(mlx_root) = find_mlx_root() {
            let include_dir = mlx_root.join("include");
            let lib_dir = mlx_root.join("lib");

            cc::Build::new()
                .cpp(true)
                .file("cpp/drama3_mlx.cpp")
                .include(&include_dir)
                .include("cpp")
                .flag("-std=c++20")
                .flag("-O3")
                .flag("-fPIC")
                .flag("-Wno-unused-parameter")
                .flag("-Wno-sign-compare")
                .flag("-Wno-deprecated-copy")
                .flag("-Wno-unused-const-variable")
                .compile("quatts_drama3_mlx");

            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-lib=dylib=mlx");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            println!("cargo:lib_dir={}", lib_dir.display());
            println!("cargo:rustc-cfg=has_mlx_native");
        } else {
            println!(
                "cargo:warning=MLX headers/libmlx.dylib not found; building quatts-engine without native MLX FFI"
            );
        }
    }
}
