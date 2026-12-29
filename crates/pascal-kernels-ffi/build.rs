// Link ke libpascal_sm61.so hasil `cmake` di kernels/build.
// Override dengan env PASCAL_KERNEL_LIB_DIR bila build di tempat lain.
fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let dir = std::env::var("PASCAL_KERNEL_LIB_DIR")
        .unwrap_or_else(|_| format!("{manifest}/../../kernels/build"));
    let dir = std::fs::canonicalize(&dir)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or(dir);
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=pascal_sm61");
    // rpath: direktori kernel + direktori driver 580 (hindari stub 550, AGENTS Jebakan #1)
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/x86_64-linux-gnu");
    println!("cargo:rerun-if-changed=../../kernels/include/pascal_sm61.h");
    println!("cargo:rerun-if-env-changed=PASCAL_KERNEL_LIB_DIR");
}
