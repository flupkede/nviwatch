#![cfg_attr(windows, windows_subsystem = "windows")]

mod error;
mod gui;
mod headless;
#[cfg(windows)]
mod tray;
mod utils;

use std::path::PathBuf;

use clap::builder::ArgPredicate;
use clap::{Arg, ArgGroup, Command};
use nvml::Nvml;

use crate::error::NviError;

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
    validate_mode(matches)?;
    let watch_interval = matches.get_one::<u64>("watch").copied().unwrap_or(1000);
    let headless = matches.get_flag("headless");
    let tray = matches.get_flag("tray");
    #[cfg(not(windows))]
    if tray {
        return Err(crate::error::NviError::Process(
            "tray mode requires windows".into(),
        ));
    }

    let nvml = Nvml::init()?;

    if headless {
        let (format, path) = feed_options(matches)?;
        return headless::run(
            nvml,
            watch_interval,
            matches.get_flag("once"),
            format,
            &path,
        );
    }
    let tray_feed = if tray {
        #[cfg(windows)]
        let tray_feed = {
            let (format, path) = feed_options(matches)?;
            Some(gui::TrayFeed { format, path })
        };
        #[cfg(not(windows))]
        let tray_feed = None;
        tray_feed
    } else {
        None
    };

    gui::run(nvml, watch_interval, tray_feed)
}

/// clap cannot express headless/tray mutual exclusion together with
/// `requires("headless")`: any conflict on headless waives that requirement.
fn validate_mode(matches: &clap::ArgMatches) -> Result<()> {
    if matches.get_flag("headless") && matches.get_flag("tray") {
        return Err(NviError::Process(
            "--headless and --tray are mutually exclusive".into(),
        ));
    }
    Ok(())
}

fn feed_options(matches: &clap::ArgMatches) -> Result<(headless::StatusFormat, PathBuf)> {
    let format = matches
        .get_one::<String>("status-format")
        .and_then(|s| headless::StatusFormat::parse(s))
        .unwrap_or(headless::StatusFormat::Kv);
    let path = match matches.get_one::<String>("status-file") {
        Some(p) => PathBuf::from(p),
        None => headless::default_status_file()?,
    };
    Ok((format, path))
}

/// A headless-family invocation is automation-facing: never block on a
/// modal box, even for parse errors that precede flag parsing. Prefix
/// match, not equality: clap accepts attached values (`--headless=true`).
fn headless_intent(mut args: impl Iterator<Item = String>) -> bool {
    const PREFIXES: [&str; 5] = [
        "--headless",
        "--tray",
        "--once",
        "--status-file",
        "--status-format",
    ];
    args.any(|a| PREFIXES.iter().any(|p| a.starts_with(p)))
}

fn matches() -> clap::ArgMatches {
    command()
        .try_get_matches_from(std::env::args_os())
        .unwrap_or_else(|e| {
            if headless_intent(std::env::args().skip(1)) {
                let _ = e.print();
            } else {
                report(&e.to_string());
            }
            std::process::exit(e.exit_code());
        })
}

fn command() -> clap::Command {
    Command::new("nviwatch")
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
            Arg::new("tray")
                .long("tray")
                .help("Resident in the system tray: monitor + status feed, no window until the tray icon is clicked")
                .action(clap::ArgAction::SetTrue),
        )
        // multiple(true): the group anchors `requires("resident")` for the
        // feed options without making members conflict — an implicit
        // headless/tray conflict would waive --once's requires("headless").
        .group(
            ArgGroup::new("resident")
                .args(["headless", "tray"])
                .multiple(true),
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
                .requires("resident"),
        )
        .arg(
            Arg::new("status-file")
                .long("status-file")
                .value_name("PATH")
                .help("Status file path (default: per-user app data dir)")
                .requires("resident"),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> impl Iterator<Item = String> {
        list.iter().map(|s| s.to_string())
    }

    #[test]
    fn test_headless_intent_covers_attached_values() {
        assert!(headless_intent(args(&["nviwatch", "--headless"]).skip(1)));
        assert!(headless_intent(
            args(&["nviwatch", "--headless=true"]).skip(1)
        ));
        assert!(headless_intent(args(&["nviwatch", "--once"]).skip(1)));
        assert!(headless_intent(args(&["nviwatch", "--tray"]).skip(1)));
        assert!(!headless_intent(
            args(&["nviwatch", "--watch", "1000"]).skip(1)
        ));
    }

    #[test]
    fn test_headless_default_watch_is_5000() {
        let m = command()
            .try_get_matches_from(["nviwatch", "--headless"])
            .unwrap();
        assert_eq!(m.get_one::<u64>("watch").copied(), Some(5000));
    }

    #[test]
    fn test_gui_default_watch_is_1000() {
        let m = command().try_get_matches_from(["nviwatch"]).unwrap();
        assert_eq!(m.get_one::<u64>("watch").copied(), Some(1000));
    }

    #[test]
    fn test_explicit_watch_wins_over_headless_default() {
        let m = command()
            .try_get_matches_from(["nviwatch", "--headless", "--watch", "250"])
            .unwrap();
        assert_eq!(m.get_one::<u64>("watch").copied(), Some(250));
    }

    #[test]
    fn test_headless_only_flags_require_headless() {
        for arg in ["--once", "--status-format", "--status-file"] {
            assert!(
                command().try_get_matches_from(["nviwatch", arg]).is_err(),
                "{arg} must require --headless"
            );
        }
    }

    #[test]
    fn test_tray_default_watch_is_1000() {
        let m = command()
            .try_get_matches_from(["nviwatch", "--tray"])
            .unwrap();
        assert_eq!(m.get_one::<u64>("watch").copied(), Some(1000));
    }

    #[test]
    fn test_headless_and_tray_conflict() {
        // clap-level: the group no longer conflicts (multiple(true) keeps
        // --once's requires("headless") unwaived); exclusion is code-level.
        let m = command()
            .try_get_matches_from(["nviwatch", "--headless", "--tray"])
            .unwrap();
        assert!(validate_mode(&m).is_err());
    }

    #[test]
    fn test_tray_accepts_feed_options() {
        let m = command()
            .try_get_matches_from([
                "nviwatch",
                "--tray",
                "--status-format",
                "json",
                "--status-file",
                "s.txt",
            ])
            .unwrap();
        assert!(m.get_flag("tray"));
        assert_eq!(
            m.get_one::<String>("status-format").map(String::as_str),
            Some("json")
        );
    }

    #[test]
    fn test_once_requires_headless_not_tray() {
        assert!(
            command()
                .try_get_matches_from(["nviwatch", "--tray", "--once"])
                .is_err()
        );
    }

    #[test]
    fn test_headless_flags_parse_with_headless() {
        let m = command()
            .try_get_matches_from([
                "nviwatch",
                "--headless",
                "--once",
                "--status-format",
                "json",
                "--status-file",
                "s.txt",
            ])
            .unwrap();
        assert!(m.get_flag("headless"));
        assert!(m.get_flag("once"));
        assert_eq!(
            m.get_one::<String>("status-format").map(String::as_str),
            Some("json")
        );
        assert_eq!(
            m.get_one::<String>("status-file").map(String::as_str),
            Some("s.txt")
        );
    }
}
