//! Embed the app icon into the Windows exe: Explorer shows it on the file,
//! and the tray loads it back from the resource (id 1) at runtime.
fn main() {
    if std::env::var("CARGO_CFG_WINDOWS").is_ok() {
        winresource::WindowsResource::new()
            .set_icon("assets/nviwatch.ico")
            .compile()
            .expect("embed assets/nviwatch.ico");
    }
}
