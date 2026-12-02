//! Whether this machine calls for the window drawn by the CPU.

/// A remote desktop session: there is no GPU to draw with, whatever the
/// machine has. Always false outside Windows.
pub fn remote_session() -> bool {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        extern "system" {
            fn GetSystemMetrics(n: i32) -> i32;
        }
        const SM_REMOTESESSION: i32 = 0x1000;
        // SAFETY: a plain Win32 query with a constant argument.
        return unsafe { GetSystemMetrics(SM_REMOTESESSION) } != 0;
    }
    #[allow(unreachable_code)]
    false
}

/// The names of the active display adapters (Windows; empty elsewhere).
pub fn display_adapters() -> Vec<String> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct DisplayDeviceW {
            cb: u32,
            device_name: [u16; 32],
            device_string: [u16; 128],
            state_flags: u32,
            device_id: [u16; 128],
            device_key: [u16; 128],
        }
        #[link(name = "user32")]
        extern "system" {
            fn EnumDisplayDevicesW(device: *const u16, index: u32, out: *mut DisplayDeviceW, flags: u32) -> i32;
        }
        const DISPLAY_DEVICE_ACTIVE: u32 = 0x1;
        let mut out = Vec::new();
        for i in 0..32u32 {
            let mut d = DisplayDeviceW { cb: std::mem::size_of::<DisplayDeviceW>() as u32, device_name: [0; 32], device_string: [0; 128], state_flags: 0, device_id: [0; 128], device_key: [0; 128] };
            // SAFETY: the struct is the documented layout, its size in `cb`, and outlives the call.
            if unsafe { EnumDisplayDevicesW(std::ptr::null(), i, &mut d, 0) } == 0 {
                break;
            }
            if d.state_flags & DISPLAY_DEVICE_ACTIVE != 0 {
                let len = d.device_string.iter().position(|c| *c == 0).unwrap_or(d.device_string.len());
                let name = String::from_utf16_lossy(&d.device_string[..len]).trim().to_string();
                if !name.is_empty() && !out.contains(&name) {
                    out.push(name);
                }
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    Vec::new()
}

/// No adapter at all, or only ones that are the CPU emulating a GPU: Windows'
/// basic display adapter, Hyper-V's, a remote display.
pub fn basic_display_only(adapters: &[String]) -> bool {
    adapters.is_empty()
        || adapters.iter().all(|a| {
            let l = a.to_ascii_lowercase();
            ["basic display", "basic render", "hyper-v video", "remote display", "rdp "].iter().any(|k| l.contains(k))
        })
}

/// Whether the window should be drawn by the CPU here, and why: a remote
/// desktop session, or no GPU driver. On Linux and macOS it is never asked for
/// by itself (OpenGL is there), only when OpenGL fails to open a window.
pub fn should_draw_on_cpu() -> (bool, String) {
    if remote_session() {
        return (true, "a remote desktop session: no GPU to draw with".to_string());
    }
    #[cfg(windows)]
    {
        let adapters = display_adapters();
        if basic_display_only(&adapters) {
            return (true, "no GPU driver, only the basic display adapter".to_string());
        }
        return (false, format!("a GPU is there: {}", adapters.join(", ")));
    }
    #[allow(unreachable_code)]
    (false, "OpenGL".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn what_counts_as_no_gpu() {
        assert!(basic_display_only(&[]));
        assert!(basic_display_only(&s(&["Microsoft Basic Display Adapter"])));
        assert!(basic_display_only(&s(&["Microsoft Hyper-V Video", "Microsoft Basic Display Adapter"])));
        assert!(basic_display_only(&s(&["Microsoft Remote Display Adapter"])));
        assert!(!basic_display_only(&s(&["Microsoft Basic Display Adapter", "AMD Radeon RX 6800"])));
        assert!(!basic_display_only(&s(&["Intel(R) UHD Graphics 630"])));
        // the query answers, whatever this machine is
        let (cpu, why) = should_draw_on_cpu();
        assert!(!why.is_empty());
        assert_eq!(cpu, remote_session() || (cfg!(windows) && basic_display_only(&display_adapters())));
    }
}
