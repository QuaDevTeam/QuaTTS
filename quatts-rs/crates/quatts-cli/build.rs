fn main() {
    if let Ok(lib_dir) = std::env::var("DEP_QUATTS_MLX_LIB_DIR") {
        if !lib_dir.is_empty() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
