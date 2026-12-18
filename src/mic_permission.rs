use crate::models::PermissionStatus;

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::PermissionStatus;

    /// Windows and Linux have no per-app gate this plugin can query.
    pub fn status() -> PermissionStatus {
        PermissionStatus::Granted
    }

    pub fn request() -> PermissionStatus {
        status()
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::PermissionStatus;
    use block2::RcBlock;
    use objc2::msg_send;
    use objc2::rc::autoreleasepool;
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    use std::ffi::CStr;
    use std::sync::mpsc;
    use std::time::Duration;

    /// `AVMediaTypeAudio`. Hardcoded rather than linked so the framework's
    /// symbol table is not part of this plugin's link line.
    const MEDIA_TYPE_AUDIO: &CStr = c"soun";

    /// `AVAuthorizationStatus`.
    const NOT_DETERMINED: isize = 0;
    const AUTHORIZED: isize = 3;

    /// How long `request()` waits for the user to answer the system prompt
    /// before reporting the status as it stands.
    const PROMPT_TIMEOUT: Duration = Duration::from_secs(120);

    fn ns_string(value: &CStr) -> Option<*mut AnyObject> {
        let class = AnyClass::get(c"NSString")?;
        // SAFETY: +[NSString stringWithUTF8String:] on a NUL-terminated
        // string returns an autoreleased NSString or nil.
        let string: *mut AnyObject =
            unsafe { msg_send![class, stringWithUTF8String: value.as_ptr()] };
        (!string.is_null()).then_some(string)
    }

    fn authorization_status() -> Option<isize> {
        autoreleasepool(|_| {
            let class = AnyClass::get(c"AVCaptureDevice")?;
            let media_type = ns_string(MEDIA_TYPE_AUDIO)?;
            // SAFETY: the class method exists on every macOS this plugin
            // supports and returns an NSInteger.
            Some(unsafe { msg_send![class, authorizationStatusForMediaType: media_type] })
        })
    }

    /// Whether the host app declares `NSMicrophoneUsageDescription`.
    ///
    /// Asking for microphone access without it does not fail gracefully —
    /// TCC kills the process.
    fn has_usage_description() -> bool {
        autoreleasepool(|_| {
            let Some(class) = AnyClass::get(c"NSBundle") else {
                return false;
            };
            let Some(key) = ns_string(c"NSMicrophoneUsageDescription") else {
                return false;
            };
            // SAFETY: both selectors are stable Foundation API; the second
            // returns an autoreleased object or nil.
            unsafe {
                let bundle: *mut AnyObject = msg_send![class, mainBundle];
                if bundle.is_null() {
                    return false;
                }
                let value: *mut AnyObject = msg_send![bundle, objectForInfoDictionaryKey: key];
                !value.is_null()
            }
        })
    }

    pub fn status() -> PermissionStatus {
        match authorization_status() {
            Some(AUTHORIZED) => PermissionStatus::Granted,
            Some(NOT_DETERMINED) if has_usage_description() => PermissionStatus::Unknown,
            Some(NOT_DETERMINED) => {
                log::error!(
                    "Cannot request microphone access: the app bundle is missing \
                     NSMicrophoneUsageDescription. Add it to Info.plist (or \
                     bundle.macOS.infoPlist) — requesting without it terminates the app."
                );
                PermissionStatus::Denied
            }
            Some(_) => PermissionStatus::Denied,
            // AVFoundation unavailable: fall back to the permissive answer
            // rather than blocking a session that may well work.
            None => PermissionStatus::Granted,
        }
    }

    pub fn request() -> PermissionStatus {
        // Only an unanswered prompt can be shown: macOS never asks twice.
        if status() != PermissionStatus::Unknown {
            return status();
        }

        let (tx, rx) = mpsc::channel();
        autoreleasepool(|_| {
            let (Some(class), Some(media_type)) = (
                AnyClass::get(c"AVCaptureDevice"),
                ns_string(MEDIA_TYPE_AUDIO),
            ) else {
                return;
            };
            let handler = RcBlock::new(move |granted: Bool| {
                let _ = tx.send(granted.as_bool());
            });
            // SAFETY: +[AVCaptureDevice requestAccessForMediaType:completionHandler:]
            // takes an NSString and a `void (^)(BOOL)` block. The block is
            // copied by the callee, so the RcBlock may be dropped after.
            unsafe {
                let _: () = msg_send![
                    class,
                    requestAccessForMediaType: media_type,
                    completionHandler: &*handler,
                ];
            }
        });
        // The prompt is driven by the system, not by this thread, so blocking
        // here is safe: commands already run off the UI thread.
        let _ = rx.recv_timeout(PROMPT_TIMEOUT);
        status()
    }
}

/// Current microphone permission for this app.
pub fn status() -> PermissionStatus {
    imp::status()
}

/// Prompts for microphone access if the OS still allows it, then reports the
/// resulting status.
pub fn request() -> PermissionStatus {
    imp::request()
}
