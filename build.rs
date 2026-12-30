fn main() {
    #[cfg(target_os = "macos")]
    {
        // Compile native Apple Vision OCR bridge (zero external dependencies, zh-Hans + zh-Hant + en-US)
        println!("cargo:rerun-if-changed=src/ocr_macos.m");
        cc::Build::new()
            .file("src/ocr_macos.m")
            .flag("-fobjc-arc")
            .compile("lumigrep_macos_ocr");
        println!("cargo:rustc-link-lib=framework=Vision");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
        println!("cargo:rustc-link-lib=framework=ImageIO");
        println!("cargo:rustc-link-lib=framework=Foundation");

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
