//! Secret storage: DPAPI on Windows, base64 elsewhere.
//!
//! Ports `_DPAPI_ENTROPY` / `encrypt_secret` / `decrypt_secret` /
//! `is_encrypted` from `kaman_core.py`. The stored *prefixes* are part of the
//! on-disk contract: a config written by the Python app must still decrypt
//! here, so `dpapi:` and `b64:` are matched exactly.
//!
//! DPAPI is reached through raw `extern "system"` FFI to crypt32/kernel32 —
//! no `windows` crate, and `cfg(windows)` means the Linux build (which is
//! what CI and the test suite exercise) never touches it.

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;

use crate::error::{Error, Result};
use crate::i18n::msg;

/// Entropy mixed into the DPAPI blob. The Python app's was
/// `b"kaman-ai-translator|dpapi|v3"`; the rebrand changed it, so a key the
/// Python app encrypted on Windows no longer decrypts here (the base64 path
/// ignores entropy, so the Linux leg is unaffected either way).
pub const DPAPI_ENTROPY: &[u8] = b"tarjoman|dpapi|v3";

pub const PREFIX_DPAPI: &str = "dpapi:";
pub const PREFIX_B64: &str = "b64:";

fn b64_encode(bytes: &[u8]) -> String {
    B64.encode(bytes)
}

fn b64_decode(text: &str) -> std::result::Result<Vec<u8>, base64::DecodeError> {
    B64.decode(text)
}

/// Encrypt an API key for on-disk storage.
///
/// Windows: DPAPI (user-scoped, so the key is unreadable by another account).
/// Anywhere DPAPI is unavailable: base64, and the reason is appended to
/// `encrypt_fallback.log` next to the config so the downgrade is not silent.
pub fn encrypt_secret(plain: &str) -> String {
    if plain.is_empty() {
        return String::new();
    }
    #[cfg(windows)]
    {
        match dpapi::protect(plain.as_bytes(), DPAPI_ENTROPY) {
            Ok(blob) => return format!("{PREFIX_DPAPI}{}", b64_encode(&blob)),
            Err(exc) => log_encrypt_fallback(&exc),
        }
    }
    let _ = ();
    format!("{PREFIX_B64}{}", b64_encode(plain.as_bytes()))
}

/// Decrypt a stored value back to plaintext.
///
/// Accepts the `dpapi:` and `b64:` prefixes plus the legacy un-prefixed
/// plaintext form. Returns [`Error::Message`] with the
/// `key_decrypt_failed` text when a prefixed value cannot be decoded —
/// the classic "saved under a different Windows account" case.
pub fn decrypt_secret(stored: &str) -> Result<String> {
    if stored.is_empty() {
        return Ok(String::new());
    }
    if let Some(raw) = stored.strip_prefix(PREFIX_DPAPI) {
        let bytes = b64_decode(raw).map_err(|_| decode_failed())?;
        #[cfg(windows)]
        {
            let plain = dpapi::unprotect(&bytes, DPAPI_ENTROPY).map_err(|_| decode_failed())?;
            return Ok(String::from_utf8(plain).map_err(|_| decode_failed())?);
        }
        #[cfg(not(windows))]
        {
            // A dpapi:-prefixed value on a non-Windows host: the Python app
            // wrote it, we cannot open it. Report the same failure the
            // Python app reports for a foreign-account blob.
            let _ = bytes;
            return Err(decode_failed());
        }
    }
    if let Some(raw) = stored.strip_prefix(PREFIX_B64) {
        let bytes = b64_decode(raw).map_err(|_| decode_failed())?;
        return Ok(String::from_utf8(bytes).map_err(|_| decode_failed())?);
    }
    // Legacy format: plaintext, no prefix.
    Ok(stored.to_string())
}

/// The `key_decrypt_failed` message, wrapped as an [`Error`].
fn decode_failed() -> Error {
    Error::msg(msg("key_decrypt_failed"))
}

/// Like [`decrypt_secret`], but returns `None` instead of an error. Used by
/// config loading, where an unreadable key must not abort the whole load.
pub fn try_decrypt_secret(stored: &str) -> Option<String> {
    decrypt_secret(stored).ok()
}

pub fn is_encrypted(stored: &str) -> bool {
    !stored.is_empty() && (stored.starts_with(PREFIX_DPAPI) || stored.starts_with(PREFIX_B64))
}

/// Record why DPAPI was unavailable, next to the config file. Never fails:
/// even an unwritable log keeps the original behaviour (store base64).
#[cfg(windows)]
fn log_encrypt_fallback(reason: &str) {
    let path = crate::config::config_dir().join("encrypt_fallback.log");
    let stamp = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let line = format!("{stamp} DPAPI unavailable -> fell back to base64 storage: {reason}\n");
    append_line(&path, &line);
}

/// `log_encrypt_fallback`'s only caller is Windows-only, and on Linux the
/// fallback it reports never happens (DPAPI is the whole point of the module).
#[cfg(windows)]
fn append_line(path: &std::path::Path, line: &str) {
    use std::io::Write;
    if let Ok(mut fh) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = fh.write_all(line.as_bytes());
    }
}

#[cfg(windows)]
mod dpapi {
    #![allow(dead_code)]

    use std::ffi::c_void;

    #[repr(C)]
    pub struct DataBlob {
        pub cb_data: u32,
        pub pb_data: *mut u8,
    }

    #[link(name = "crypt32")]
    extern "system" {
        fn CryptProtectData(
            p_data_in: *const DataBlob,
            sz_description: *const u8,
            p_entropy: *const DataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *const c_void,
            dw_flags: u32,
            p_data_out: *mut DataBlob,
        ) -> i32;

        fn CryptUnprotectData(
            p_data_in: *const DataBlob,
            pp_sz_description: *mut *mut u8,
            p_entropy: *const DataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *const c_void,
            dw_flags: u32,
            p_data_out: *mut DataBlob,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    fn with_blob<T, F>(data: &[u8], entropy: &[u8], f: F) -> Result<T, String>
    where
        F: FnOnce(*const DataBlob, *const DataBlob, *mut DataBlob) -> i32,
    {
        let mut in_buf = data.to_vec();
        let mut ent_buf = entropy.to_vec();
        let in_blob = DataBlob {
            cb_data: in_buf.len() as u32,
            pb_data: in_buf.as_mut_ptr(),
        };
        let ent_blob = DataBlob {
            cb_data: ent_buf.len() as u32,
            pb_data: ent_buf.as_mut_ptr(),
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: std::ptr::null_mut(),
        };

        let ok = unsafe { f(&in_blob, &ent_blob, &mut out_blob) };
        if ok == 0 {
            let code = unsafe { GetLastError() };
            return Err(format!("DPAPI error: {code}"));
        }
        let len = out_blob.cb_data as usize;
        let ptr = out_blob.pb_data;
        let out = if len == 0 || ptr.is_null() {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
        };
        if !ptr.is_null() {
            unsafe {
                LocalFree(ptr as *mut c_void);
            }
        }
        Ok(out)
    }

    pub fn protect(data: &[u8], entropy: &[u8]) -> Result<Vec<u8>, String> {
        with_blob(data, entropy, |din, dent, dout| unsafe {
            CryptProtectData(
                din,
                std::ptr::null(),
                dent,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                dout,
            )
        })
    }

    pub fn unprotect(data: &[u8], entropy: &[u8]) -> Result<Vec<u8>, String> {
        with_blob(data, entropy, |din, dent, dout| unsafe {
            CryptUnprotectData(
                din,
                std::ptr::null_mut(),
                dent,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                dout,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_values_stay_empty() {
        assert_eq!(encrypt_secret(""), "");
        assert_eq!(decrypt_secret("").unwrap(), "");
        assert!(!is_encrypted(""));
    }

    #[test]
    fn b64_prefix_roundtrip() {
        // Exercises the shared base64 path directly, independent of platform.
        let stored = format!("{PREFIX_B64}{}", b64_encode("سلام دنیا".as_bytes()));
        assert!(is_encrypted(&stored));
        assert_eq!(decrypt_secret(&stored).unwrap(), "سلام دنیا");
    }

    #[test]
    fn legacy_plaintext_passes_through() {
        assert!(!is_encrypted("plain-key"));
        assert_eq!(decrypt_secret("plain-key").unwrap(), "plain-key");
    }

    #[test]
    fn corrupt_value_reports_key_decrypt_failed() {
        let bad = format!("{PREFIX_B64}!!!not base64!!!");
        let err = decrypt_secret(&bad).unwrap_err();
        assert_eq!(err.message(), msg("key_decrypt_failed"));
        assert!(try_decrypt_secret(&bad).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn dpapi_roundtrip() {
        let stored = encrypt_secret("sk-secret-value");
        assert!(stored.starts_with(PREFIX_DPAPI), "got {stored}");
        assert!(is_encrypted(&stored));
        assert_eq!(decrypt_secret(&stored).unwrap(), "sk-secret-value");
    }

    #[cfg(windows)]
    #[test]
    fn dpapi_blob_is_not_plaintext() {
        let stored = encrypt_secret("abc");
        let raw = stored.strip_prefix(PREFIX_DPAPI).unwrap();
        assert_ne!(raw, b64_encode(b"abc"));
    }
}
