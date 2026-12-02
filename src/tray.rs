//! System tray presence for resident mode. A dedicated thread owns a hidden
//! message window plus the NOTIFYICONDATA icon, so gpui's event loop is
//! never touched. Left click toggles the main window through ShowWindowAsync
//! on the HWND the GUI caches; right click opens a menu; Quit reaches the
//! GUI drain loop over a channel.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};
use std::sync::mpsc::Sender;

use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DispatchMessageW, GetCursorPos,
    GetMessageW, HICON, IDI_APPLICATION, IsWindowVisible, LoadIconW, MF_STRING, MSG, PostMessageW,
    PostQuitMessage, RegisterClassW, RegisterWindowMessageW, SMTO_ABORTIFHUNG, SPI_GETWORKAREA,
    SW_HIDE, SW_SHOW, SWP_NOZORDER, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SendMessageTimeoutW,
    SetForegroundWindow, SetWindowPos, ShowWindow, ShowWindowAsync, SystemParametersInfoW,
    TPM_NONOTIFY, TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenu, TranslateMessage, WM_APP,
    WM_CLOSE, WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WNDCLASSW,
};
use windows::core::{PCWSTR, w};

use crate::Result;
use crate::error::NviError;
use crate::gui::GuiCommand;

const CALLBACK_ID: u32 = WM_APP + 1;
const UID: u32 = 1;
const MENU_OPEN: usize = 1;
const MENU_QUIT: usize = 2;

/// HWND of the main gpui window, stored by the GUI once the window exists;
/// 0 until then. Tray clicks before that are ignored.
pub(crate) type HwndSlot = Arc<AtomicIsize>;

/// Message id Windows broadcasts when the taskbar is (re)created; the icon
/// must be re-added then. 0 until the tray thread registers it.
static TASKBAR_CREATED: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static CTX: RefCell<Option<TrayCtx>> = const { RefCell::new(None) };
}

struct TrayCtx {
    hwnd_slot: HwndSlot,
    cmd_tx: Sender<GuiCommand>,
}

/// Spawn the tray thread and wait for its setup verdict — setup is fast,
/// and a failed tray on a hidden window would strand the user silently.
/// The verdict is sent before the message pump starts; returns the tray
/// window's HWND slot for `shutdown`.
pub(crate) fn spawn(hwnd_slot: HwndSlot, cmd_tx: Sender<GuiCommand>) -> Result<HwndSlot> {
    let tray_hwnd: HwndSlot = Arc::new(AtomicIsize::new(0));
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let pump_hwnd = tray_hwnd.clone();
    std::thread::Builder::new()
        .name("tray".into())
        .spawn(move || setup_and_pump(hwnd_slot, cmd_tx, pump_hwnd, ready_tx))
        .map_err(|e| NviError::Process(format!("tray thread: {e}")))?;
    ready_rx
        .recv()
        .map_err(|e| NviError::Process(format!("tray setup: {e}")))?
        .map(|()| tray_hwnd)
}

fn setup_and_pump(
    hwnd_slot: HwndSlot,
    cmd_tx: Sender<GuiCommand>,
    tray_hwnd: HwndSlot,
    ready_tx: Sender<Result<()>>,
) {
    let verdict = (|| -> Result<()> {
        unsafe {
            let hinstance = GetModuleHandleW(None)
                .map_err(|e| NviError::Process(format!("tray: module handle: {e}")))?;
            let class_name = w!("nviwatch-tray");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(tray_wndproc),
                hInstance: hinstance.into(),
                lpszClassName: class_name,
                ..Default::default()
            };
            if RegisterClassW(&wc) == 0 {
                return Err(NviError::Process("tray: register class failed".into()));
            }
            CTX.with(|c| *c.borrow_mut() = Some(TrayCtx { hwnd_slot, cmd_tx }));
            let hwnd = CreateWindowExW(
                Default::default(),
                class_name,
                w!(""),
                Default::default(),
                0,
                0,
                0,
                0,
                None,
                None,
                Some(HINSTANCE(hinstance.0)),
                None,
            )
            .map_err(|e| NviError::Process(format!("tray: window: {e}")))?;
            tray_hwnd.store(hwnd.0 as isize, Ordering::Relaxed);
            TASKBAR_CREATED.store(
                RegisterWindowMessageW(w!("TaskbarCreated")),
                Ordering::Relaxed,
            );
            let hicon = app_icon()?;
            add_icon(hwnd, hicon)
        }
    })();
    let failed = verdict.is_err();
    let _ = ready_tx.send(verdict);
    if failed {
        return;
    }
    // Pump until the tray window is destroyed (shutdown or process exit).
    unsafe {
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// The app icon embedded in the exe by build.rs (resource id 1). The
/// generic application icon is the deliberate fallback: a missing or
/// unloadable resource degrades the tray's looks, never the monitor.
fn app_icon() -> Result<HICON> {
    let hinstance = unsafe { GetModuleHandleW(None) }
        .map_err(|e| NviError::Process(format!("tray: module handle: {e}")))?;
    // MAKEINTRESOURCE: the pointer value's low word is the resource id;
    // build.rs embeds the icon as id 1. ptr::dangling would give the u16
    // alignment (2) — a different resource — so the cast is required.
    #[allow(clippy::manual_dangling_ptr)]
    let resource = unsafe { LoadIconW(Some(HINSTANCE(hinstance.0)), PCWSTR(1usize as *const u16)) };
    let icon = resource.or_else(|_| unsafe { LoadIconW(None, IDI_APPLICATION) });
    icon.map_err(|e| NviError::Process(format!("tray: icon: {e}")))
}

fn add_icon(hwnd: HWND, hicon: HICON) -> Result<()> {
    let mut nid = NOTIFYICONDATAW {
        hWnd: hwnd,
        uID: UID,
        uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
        uCallbackMessage: CALLBACK_ID,
        hIcon: hicon,
        ..Default::default()
    };
    set_tip(&mut nid.szTip, "nviwatch");
    let added = unsafe { Shell_NotifyIconW(NIM_ADD, &nid) };
    if added.as_bool() {
        Ok(())
    } else {
        Err(NviError::Process("tray: icon add failed".into()))
    }
}

unsafe extern "system" fn tray_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // Edition 2024: unsafe fn bodies are not implicitly unsafe blocks.
    unsafe {
        let taskbar = TASKBAR_CREATED.load(Ordering::Relaxed);
        if taskbar != 0 && msg == taskbar {
            // Explorer restarted; a failed re-add only means the icon stays
            // gone until the next restart, never worth failing the feed on.
            if let Ok(hicon) = app_icon() {
                let _ = add_icon(hwnd, hicon);
            }
            return LRESULT(0);
        }
        match msg {
            WM_DESTROY => {
                let nid = NOTIFYICONDATAW {
                    hWnd: hwnd,
                    uID: UID,
                    ..Default::default()
                };
                let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
                PostQuitMessage(0);
                LRESULT(0)
            }
            CALLBACK_ID => tray_click(hwnd, lparam),
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

fn tray_click(hwnd: HWND, lparam: LPARAM) -> LRESULT {
    match lparam.0 as u32 {
        WM_LBUTTONUP | WM_LBUTTONDBLCLK => toggle_main_window(),
        WM_RBUTTONUP => show_menu(hwnd),
        _ => {}
    }
    LRESULT(0)
}

fn toggle_main_window() {
    with_slot(|h| unsafe {
        let hwnd = HWND(h as *mut core::ffi::c_void);
        if IsWindowVisible(hwnd).as_bool() {
            let _ = ShowWindowAsync(hwnd, SW_HIDE);
        } else {
            let _ = ShowWindowAsync(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
        }
    });
}

fn show_main_window() {
    with_slot(|h| unsafe {
        let hwnd = HWND(h as *mut core::ffi::c_void);
        let _ = ShowWindowAsync(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
    });
}

fn with_slot(f: impl FnOnce(isize)) {
    CTX.with(|c| {
        if let Some(ctx) = &*c.borrow() {
            let h = ctx.hwnd_slot.load(Ordering::Relaxed);
            if h != 0 {
                f(h);
            }
        }
    });
}

fn show_menu(hwnd: HWND) {
    unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        let _ = AppendMenuW(menu, MF_STRING, MENU_OPEN, w!("Open nviwatch"));
        let _ = AppendMenuW(menu, MF_STRING, MENU_QUIT, w!("Quit"));
        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        // Foreground trick: without it the menu does not dismiss on an
        // outside click.
        let _ = SetForegroundWindow(hwnd);
        let id = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON,
            pt.x,
            pt.y,
            Some(0),
            hwnd,
            None,
        );
        // KB135788: the menu steals foreground activation; posting WM_NULL
        // right after restores it so an outside click dismisses cleanly.
        let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
        let _ = windows::Win32::UI::WindowsAndMessaging::DestroyMenu(menu);
        match id.0 as usize {
            MENU_OPEN => show_main_window(),
            MENU_QUIT => send_quit(),
            _ => {}
        }
    }
}

fn send_quit() {
    CTX.with(|c| {
        if let Some(ctx) = &*c.borrow() {
            let _ = ctx.cmd_tx.send(GuiCommand::Quit);
        }
    });
}

/// Store the main window's HWND so the tray thread can toggle it without
/// touching gpui's thread-affine API surface.
pub(crate) fn cache_hwnd(window: &gpui::Window, slot: &AtomicIsize) {
    if let Ok(handle) = raw_window_handle::HasWindowHandle::window_handle(window)
        && let raw_window_handle::RawWindowHandle::Win32(h) = handle.as_raw()
    {
        slot.store(h.hwnd.get(), Ordering::Relaxed);
    }
}

/// Remove the tray icon and end the tray thread: WM_CLOSE reaches
/// DefWindowProc → DestroyWindow → WM_DESTROY → NIM_DELETE + pump exit.
/// Called from the GUI quit paths; the icon must not outlive the process.
pub(crate) fn shutdown(tray_hwnd: &AtomicIsize) {
    let h = tray_hwnd.load(Ordering::Relaxed);
    if h != 0 {
        unsafe {
            // Synchronous but bounded: the icon is gone before quit
            // continues, and a hung explorer cannot hang the quit —
            // SMTO_ABORTIFHUNG returns immediately in that case.
            let _ = SendMessageTimeoutW(
                HWND(h as *mut core::ffi::c_void),
                WM_CLOSE,
                WPARAM(0),
                LPARAM(0),
                SMTO_ABORTIFHUNG,
                250,
                None,
            );
        }
    }
}

/// Hide the main window (close-to-tray); callable on the main thread.
pub(crate) fn hide_window(window: &gpui::Window) {
    if let Ok(handle) = raw_window_handle::HasWindowHandle::window_handle(window)
        && let raw_window_handle::RawWindowHandle::Win32(h) = handle.as_raw()
    {
        let hwnd = HWND(h.hwnd.get() as *mut core::ffi::c_void);
        unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
        }
    }
}

/// Size the window to half the work-area width (full height) and center
/// it. gpui 0.2.2 creates Windows windows with CW_USEDEFAULT — the full
/// work area — ignoring WindowOptions.window_bounds entirely.
pub(crate) fn size_and_center(window: &gpui::Window) {
    if let Ok(handle) = raw_window_handle::HasWindowHandle::window_handle(window)
        && let raw_window_handle::RawWindowHandle::Win32(h) = handle.as_raw()
    {
        let hwnd = HWND(h.hwnd.get() as *mut core::ffi::c_void);
        unsafe {
            let mut wa = RECT::default();
            if SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                Some(&mut wa as *mut RECT as *mut core::ffi::c_void),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            )
            .is_err()
            {
                return;
            }
            let wa_w = wa.right - wa.left;
            let wa_h = wa.bottom - wa.top;
            let _ = SetWindowPos(
                hwnd,
                None,
                wa.left + wa_w / 4,
                wa.top,
                wa_w / 2,
                wa_h,
                SWP_NOZORDER,
            );
        }
    }
}

fn set_tip(buf: &mut [u16; 128], tip: &str) {
    for (dst, ch) in buf
        .iter_mut()
        .zip(tip.encode_utf16().chain(std::iter::once(0)))
    {
        *dst = ch;
    }
}
