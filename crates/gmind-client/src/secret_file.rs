//! Cross-platform private secret file storage.
//!
//! On Windows, encrypts secrets with the current user's Data Protection API (DPAPI) using
//! caller-supplied domain-separation entropy before writing via temporary file + rename.
//! On Unix (Linux and macOS), creates parent directories with mode 0700 (rejecting symlinks)
//! and atomically writes files with mode 0600 via temporary file + rename.

use anyhow::{Context, Result, bail};
use std::path::Path;

/// Rejects symlinked paths on Unix to prevent symlink-following attacks on secret files or dirs.
#[cfg(unix)]
pub fn verify_not_symlink(path: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspecting {}", path.display()))?;
    if meta.file_type().is_symlink() {
        bail!("refusing to use symlinked secret path {}", path.display());
    }
    Ok(())
}

/// Ensures `dir` exists as a private directory (0700 on Unix, rejecting symlinks).
#[cfg(unix)]
pub fn ensure_private_dir(dir: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if dir.exists() {
        verify_not_symlink(dir)?;
        let perms = std::fs::metadata(dir)?.permissions();
        if (perms.mode() & 0o077) != 0 {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
                .with_context(|| format!("tightening permissions on {}", dir.display()))?;
        }
    } else {
        if let Some(parent) = dir.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(dir)
            .with_context(|| format!("creating private directory {}", dir.display()))?;
    }
    Ok(())
}

/// Ensures `dir` exists on Windows.
#[cfg(windows)]
pub fn ensure_private_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating private directory {}", dir.display()))
}

/// Encrypts `plain` with Windows DPAPI bound to `entropy` for the current user account.
#[cfg(windows)]
pub fn dpapi_protect(plain: &[u8], entropy_bytes: &[u8]) -> Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{CRYPT_INTEGER_BLOB, CryptProtectData};
    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(plain.len()).context("secret payload too large")?,
        pbData: plain.as_ptr() as *mut u8,
    };
    let entropy = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(entropy_bytes.len()).context("entropy too large")?,
        pbData: entropy_bytes.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };
    // SAFETY: input and entropy slices outlive the call; output buffer is copied and freed.
    unsafe {
        if CryptProtectData(
            &input,
            std::ptr::null(),
            &entropy,
            std::ptr::null(),
            std::ptr::null(),
            0,
            &mut output,
        ) == 0
        {
            bail!(
                "CryptProtectData failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let data = std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        LocalFree(output.pbData as _);
        Ok(data)
    }
}

/// Decrypts a Windows DPAPI blob sealed with `dpapi_protect` using the same `entropy_bytes`.
#[cfg(windows)]
pub fn dpapi_unprotect(blob: &[u8], entropy_bytes: &[u8]) -> Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{CRYPT_INTEGER_BLOB, CryptUnprotectData};
    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(blob.len()).context("sealed secret too large")?,
        pbData: blob.as_ptr() as *mut u8,
    };
    let entropy = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(entropy_bytes.len()).context("entropy too large")?,
        pbData: entropy_bytes.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };
    // SAFETY: input and entropy slices outlive the call; output buffer is copied and freed.
    unsafe {
        if CryptUnprotectData(
            &input,
            std::ptr::null_mut(),
            &entropy,
            std::ptr::null(),
            std::ptr::null(),
            0,
            &mut output,
        ) == 0
        {
            bail!(
                "CryptUnprotectData failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let data = std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        LocalFree(output.pbData as _);
        Ok(data)
    }
}

/// Atomically writes `plain` to `path` with OS-appropriate protection:
/// - Windows: DPAPI-encrypted with `entropy`, written via temp file + rename.
/// - Unix: mode 0600 temp file + atomic rename inside a 0700 non-symlink directory.
pub fn write_sealed_secret(path: &Path, entropy: &[u8], plain: &[u8]) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    ensure_private_dir(dir)?;

    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("secret");
    let tmp_path = dir.join(format!(".{stem}.{}.tmp", std::process::id()));

    #[cfg(unix)]
    {
        let _ = entropy;
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        if path.exists() {
            verify_not_symlink(path)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)
            .with_context(|| format!("creating temporary secret file {}", tmp_path.display()))?;
        f.write_all(plain)
            .with_context(|| format!("writing secret file {}", tmp_path.display()))?;
        f.sync_all().ok();
        drop(f);
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
        std::fs::rename(&tmp_path, path)
            .with_context(|| format!("replacing secret file {}", path.display()))?;
        Ok(())
    }

    #[cfg(windows)]
    {
        let sealed = dpapi_protect(plain, entropy)?;
        std::fs::write(&tmp_path, sealed)
            .with_context(|| format!("writing temporary secret file {}", tmp_path.display()))?;
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
        std::fs::rename(&tmp_path, path)
            .with_context(|| format!("replacing secret file {}", path.display()))?;
        Ok(())
    }
}

/// Reads and unseals a secret written by `write_sealed_secret` using the same `entropy`.
pub fn read_sealed_secret(path: &Path, entropy: &[u8]) -> Result<Vec<u8>> {
    #[cfg(unix)]
    {
        let _ = entropy;
        verify_not_symlink(path)?;
        std::fs::read(path).with_context(|| format!("reading secret file {}", path.display()))
    }

    #[cfg(windows)]
    {
        let raw =
            std::fs::read(path).with_context(|| format!("reading secret file {}", path.display()))?;
        dpapi_unprotect(&raw, entropy)
            .with_context(|| format!("unsealing DPAPI secret {}", path.display()))
    }
}

/// Like `read_sealed_secret`, but on Windows falls back to raw bytes when the file is already
/// valid UTF-8 JSON (backward compatibility for pre-DPAPI key files).
pub fn read_sealed_or_legacy_json(path: &Path, entropy: &[u8]) -> Result<Vec<u8>> {
    #[cfg(unix)]
    {
        read_sealed_secret(path, entropy)
    }

    #[cfg(windows)]
    {
        let raw =
            std::fs::read(path).with_context(|| format!("reading secret file {}", path.display()))?;
        if let Ok(plain) = dpapi_unprotect(&raw, entropy) {
            return Ok(plain);
        }
        if raw.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'{') {
            return Ok(raw);
        }
        dpapi_unprotect(&raw, entropy)
            .with_context(|| format!("unsealing DPAPI secret {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_secret_round_trips_with_private_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys").join("test.key");
        let entropy = b"gmind-test-secret v1";
        let secret = b"{\"secret\":\"value-12345\"}";

        write_sealed_secret(&path, entropy, secret).unwrap();
        assert!(path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            let dir_mode = std::fs::metadata(path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }
        let loaded = read_sealed_secret(&path, entropy).unwrap();
        assert_eq!(loaded, secret);
    }
}
