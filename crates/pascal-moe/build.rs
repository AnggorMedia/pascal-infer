fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let mut objs = Vec::new();
    for (src, stem) in [("native/cpu_quant.cpp", "cpu_quant"), ("native/cpu_iq_avx2.cpp", "cpu_iq_avx2")] {
        let obj = format!("{out}/{stem}.o");
        // Jebakan #5: i5-8400T AVX2+FMA+F16C, tanpa AVX-512.
        let st = std::process::Command::new("g++")
            .args(["-O3", "-march=skylake", "-mfma", "-mf16c", "-fopenmp", "-fPIC", "-c", src, "-o", &obj])
            .status().expect("g++ tidak bisa dijalankan");
        assert!(st.success(), "kompilasi {src} gagal");
        objs.push(obj);
    }
    let lib = format!("{out}/libcpu_quant.a");
    let mut ar = std::process::Command::new("ar");
    ar.arg("rcs").arg(&lib);
    for o in &objs { ar.arg(o); }
    let st = ar.status().expect("ar gagal");
    assert!(st.success(), "ar gagal");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=cpu_quant");
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rerun-if-changed=native/cpu_quant.cpp");
    println!("cargo:rerun-if-changed=native/cpu_iq_avx2.cpp");
    println!("cargo:rerun-if-changed=native/iq_tables.inc");
}
