#![cfg_attr(windows, windows_subsystem = "windows")]

mod error;
mod gui;
mod headless;
mod utils;

use std::path::PathBuf;

use clap::builder::ArgPredicate;
use clap::{Arg, Command};
use nvml::Nvml;

pub(crate) type Result<T> = core::result::Result<T, error::NviError>;

fn main() {
    let matches = matches();
    if let Err(e) = run(&matches) {
        let text = format!("nviwatch: {e}");
        if matches.get_flag("headless") {
            // Headless is automation-facing: the exit code is the contract,
            // a modal box would hang an unattended run.
            eprintln!("{text}");
        } else {
            report(&text);
        }
        std::process::exit(1);
    }
}

/// With the windows GUI subsystem there is no console, so every failure
/// path reports through a message box instead of stderr.
#[cfg(windows)]
fn report(text: &str) {
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MessageBoxW};
    use windows::core::HSTRING;
    let text = HSTRING::from(text);
    let caption = HSTRING::from("nviwatch");
    unsafe {
        let _ = MessageBoxW(None, &text, &caption, MB_ICONERROR);
    }
}

#[cfg(not(windows))]
fn report(text: &str) {
    eprintln!("{text}");
}

fn run(matches: &clap::ArgMatches) -> Result<()> {
    let watch_interval = matches.get_one::<u64>("watch").copied().unwrap_or(1000);

    let nvml = Nvml::init()?;

    if matches.get_flag("headless") {
        let format = matches
            .get_one::<String>("status-format")
            .and_then(|s| headless::StatusFormat::parse(s))
            .unwrap_or(headless::StatusFormat::Kv);
        let path = match matches.get_one::<String>("status-file") {
            Some(p) => PathBuf::from(p),
            None => headless::default_status_file()?,
        };
        return headless::run(
            nvml,
            watch_interval,
            matches.get_flag("once"),
            format,
            &path,
        );
    }

    gui::run(nvml, watch_interval)
}

fn matches() -> clap::ArgMatches {
    let cmd = Command::new("nviwatch")
        .version(env!("CARGO_PKG_VERSION"))
        .author("Manpreet Singh")
        .about("NviWatch: A blazingly fast rust based GUI for managing and monitoring NVIDIA GPU processes")
        .arg(
            Arg::new("watch")
                .short('w')
                .long("watch")
                .value_name("MILLISECONDS")
                .help("Refresh interval in milliseconds (default 1000, headless 5000)")
                .default_value("1000")
                .default_value_if("headless", ArgPredicate::IsPresent, "5000")
                .value_parser(clap::value_parser!(u64))
                .required(false),
        )
        .arg(
            Arg::new("headless")
                .long("headless")
                .help("Monitor without the GUI, publishing a status file for widgets")
                .action(clap::ArgAction::SetTrue),
        )
        .arg(
            Arg::new("once")
                .long("once")
                .help("With --headless: publish one status file and exit")
                .action(clap::ArgAction::SetTrue)
                .requires("headless"),
        )
        .arg(
            Arg::new("status-format")
                .long("status-format")
                .value_name("FORMAT")
                .help("Status file format: kv or json (default kv)")
                .value_parser(["kv", "json"])
                .requires("headless"),
        )
        .arg(
            Arg::new("status-file")
                .long("status-file")
                .value_name("PATH")
                .help("Status file path (default: per-user app data dir)")
                .requires("headless"),
        );
    match cmd.try_get_matches() {
        Ok(m) => m,
        Err(e) => {
            // A headless invocation is automation-facing: never block on a
            // modal box, even for parse errors that precede flag parsing.
            if std::env::args().any(|a| a == "--headless") {
                let _ = e.print();
            } else {
                report(&e.to_string());
            }
            std::process::exit(e.exit_code());
        }
    }
}
