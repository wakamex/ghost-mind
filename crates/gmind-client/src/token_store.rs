//! Pairing token storage.
//!
//! - On macOS and Linux: tokens are stored as mode-0600 JSON files inside a mode-0700 directory
//!   (`~/Library/Application Support/gmind/tokens` on macOS,
//!   `$XDG_CONFIG_HOME/gmind/tokens` or `~/.config/gmind/tokens` on Linux).
//! - On Windows: tokens are sealed with DPAPI (`CryptProtectData` / `CryptUnprotectData`,
//!   entropy `frontier-client-api token v1`) in `%LOCALAPPDATA%\gmind\tokens`, with read fallback
//!   to `%LOCALAPPDATA%\frontier-client-api\tokens` for tokens paired by the game's companion.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[cfg(windows)]
const DPAPI_ENTROPY: &[u8] = b"frontier-client-api token v1";

/// One stored pairing record for a program and character.
///
/// The `Debug` implementation redacts `token` so credentials are never printed in logs.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenRecord {
    #[serde(default = "default_schema")]
    pub schema: u32,
    pub program: String,
    pub character: String,
    pub scopes: Vec<String>,
    pub created: String,
    pub token: String,
}

fn default_schema() -> u32 {
    1
}

impl std::fmt::Debug for TokenRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenRecord")
            .field("schema", &self.schema)
            .field("program", &self.program)
            .field("character", &self.character)
            .field("scopes", &self.scopes)
            .field("created", &self.created)
            .field("token", &"<redacted>")
            .finish()
    }
}

/// Returns the default directory where `gmind` stores pairing tokens.
///
/// Can be overridden with `GMIND_TOKEN_DIR`.
pub fn default_token_dir() -> Result<PathBuf> {
    if let Some(override_dir) = std::env::var_os("GMIND_TOKEN_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(override_dir));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("gmind")
            .join("tokens"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Ok(PathBuf::from(xdg).join("gmind").join("tokens"));
        }
        let home = std::env::var_os("HOME").context("HOME environment variable is not set")?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("gmind")
            .join("tokens"))
    }
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA")
            .context("LOCALAPPDATA environment variable is not set")?;
        Ok(PathBuf::from(local).join("gmind").join("tokens"))
    }
}

/// Saves a pairing token record into the default token directory and returns its file path.
pub fn save_token(record: &TokenRecord) -> Result<PathBuf> {
    let dir = default_token_dir()?;
    save_token_in(&dir, record)
}

/// Loads a pairing token record for `program` (and optional `character`, matched
/// case-insensitively) from the default token directory.
pub fn load_token(program: &str, character: Option<&str>) -> Result<TokenRecord> {
    let dir = default_token_dir()?;
    if let Ok(record) = load_token_in(&dir, program, character) {
        return Ok(record);
    }
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let companion_dir = PathBuf::from(local)
                .join("frontier-client-api")
                .join("tokens");
            if companion_dir.exists()
                && let Ok(record) = load_token_in(&companion_dir, program, character)
            {
                return Ok(record);
            }
        }
    }
    match character {
        Some(ch) => bail!(
            "no stored token for program \"{program}\" and character \"{ch}\" in {}; run `gmind pair` first",
            dir.display()
        ),
        None => bail!(
            "no stored token for program \"{program}\" in {}; run `gmind pair` first",
            dir.display()
        ),
    }
}

/// Saves `record` inside `dir` with private permissions (mode 0700 dir, mode 0600 file on Unix;
/// DPAPI-encrypted `.token` on Windows).
pub fn save_token_in(dir: &Path, record: &TokenRecord) -> Result<PathBuf> {
    ensure_private_dir(dir)?;
    let stem = format!(
        "{}--{}",
        sanitize_filename(&record.program),
        sanitize_filename(&record.character)
    );
    let json_bytes = serde_json::to_vec_pretty(record)?;

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;

        let final_path = dir.join(format!("{stem}.json"));
        let tmp_path = dir.join(format!(".{stem}.{}.tmp", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .with_context(|| format!("creating temp token file {}", tmp_path.display()))?;
        file.write_all(&json_bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, &final_path).with_context(|| {
            format!(
                "moving token file into place at {}",
                final_path.display()
            )
        })?;
        Ok(final_path)
    }

    #[cfg(windows)]
    {
        let final_path = dir.join(format!("{stem}.token"));
        let sealed = dpapi_protect(&json_bytes)?;
        let tmp_path = dir.join(format!(".{stem}.{}.tmp", std::process::id()));
        std::fs::write(&tmp_path, sealed)?;
        std::fs::rename(&tmp_path, &final_path)?;
        Ok(final_path)
    }
}

/// Loads a matching token record from `dir`.
pub fn load_token_in(dir: &Path, program: &str, character: Option<&str>) -> Result<TokenRecord> {
    if !dir.exists() {
        bail!("token directory {} does not exist", dir.display());
    }
    #[cfg(unix)]
    verify_not_symlink(dir)?;

    let mut matches = Vec::new();
    for item in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = item?.path();
        let ext = path.extension().and_then(|e| e.to_str());
        let record = match ext {
            Some("json") => {
                let bytes = std::fs::read(&path)?;
                serde_json::from_slice::<TokenRecord>(&bytes).ok()
            }
            #[cfg(windows)]
            Some("token") => {
                let bytes = std::fs::read(&path)?;
                dpapi_unprotect(&bytes)
                    .ok()
                    .and_then(|plain| serde_json::from_slice::<TokenRecord>(&plain).ok())
            }
            _ => None,
        };
        let Some(record) = record else {
            continue;
        };
        if record.program != program {
            continue;
        }
        if let Some(want_char) = character
            && !record.character.eq_ignore_ascii_case(want_char)
        {
            continue;
        }
        matches.push(record);
    }

    match matches.len() {
        0 => bail!("no matching token in {}", dir.display()),
        1 => Ok(matches.remove(0)),
        _ => {
            // Prefer the newest created timestamp if multiple files exist for the same program.
            matches.sort_by(|a, b| b.created.cmp(&a.created));
            Ok(matches.remove(0))
        }
    }
}

fn sanitize_filename(input: &str) -> String {
    let clean: String = input
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "default".into()
    } else {
        clean
    }
}

#[cfg(unix)]
fn verify_not_symlink(path: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspecting {}", path.display()))?;
    if meta.file_type().is_symlink() {
        bail!("refusing to use symlinked token path {}", path.display());
    }
    Ok(())
}

#[cfg(unix)]
fn ensure_private_dir(dir: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    if dir.exists() {
        verify_not_symlink(dir)?;
        let perms = std::fs::metadata(dir)?.permissions();
        if (perms.mode() & 0o077) != 0 {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
                .with_context(|| format!("tightening permissions on {}", dir.display()))?;
        }
    } else {
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(dir)
            .with_context(|| format!("creating private token directory {}", dir.display()))?;
    }
    Ok(())
}

#[cfg(windows)]
fn ensure_private_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating token directory {}", dir.display()))
}

#[cfg(windows)]
fn dpapi_protect(plain: &[u8]) -> Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{CRYPT_INTEGER_BLOB, CryptProtectData};
    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(plain.len()).context("token record too large")?,
        pbData: plain.as_ptr() as *mut u8,
    };
    let entropy = CRYPT_INTEGER_BLOB {
        cbData: DPAPI_ENTROPY.len() as u32,
        pbData: DPAPI_ENTROPY.as_ptr() as *mut u8,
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
            bail!("CryptProtectData failed: {}", std::io::Error::last_os_error());
        }
        let data = std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        LocalFree(output.pbData as _);
        Ok(data)
    }
}

#[cfg(windows)]
fn dpapi_unprotect(blob: &[u8]) -> Result<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{CRYPT_INTEGER_BLOB, CryptUnprotectData};
    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(blob.len()).context("token blob too large")?,
        pbData: blob.as_ptr() as *mut u8,
    };
    let entropy = CRYPT_INTEGER_BLOB {
        cbData: DPAPI_ENTROPY.len() as u32,
        pbData: DPAPI_ENTROPY.as_ptr() as *mut u8,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_token_with_private_permissions_and_redacted_debug() {
        let dir = tempfile::tempdir().unwrap();
        let token_dir = dir.path().join("tokens");
        let rec = TokenRecord {
            schema: 1,
            program: "gmind".into(),
            character: "Test Pilot".into(),
            scopes: vec!["observe".into(), "nav".into()],
            created: "2026-12-21T00:00:00Z".into(),
            token: "super-secret-token-value-1234567890".into(),
        };

        let dbg = format!("{rec:?}");
        assert!(!dbg.contains("super-secret-token-value"));
        assert!(dbg.contains("<redacted>"));

        let saved = save_token_in(&token_dir, &rec).unwrap();
        assert!(saved.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&token_dir).unwrap().permissions().mode() & 0o777;
            let file_mode = std::fs::metadata(&saved).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }

        let loaded = load_token_in(&token_dir, "gmind", Some("test pilot")).unwrap();
        assert_eq!(loaded, rec);
    }
}
