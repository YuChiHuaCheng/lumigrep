fn main() {
    #[cfg(target_os = "macos")]
    {
        // Static libonnxruntime.a on Apple Silicon uses Objective-C @available checks
        // which reference ___isPlatformVersionAtLeast from libclang_rt.osx.a.
        if let Ok(out) = std::process::Command::new("clang")
            .arg("--print-resource-dir")
            .output()
        {
            if out.status.success() {
                let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let darwin_lib = format!("{dir}/lib/darwin");
                if std::path::Path::new(&darwin_lib).is_dir() {
                    println!("cargo:rustc-link-search=native={darwin_lib}");
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }
    }
}
