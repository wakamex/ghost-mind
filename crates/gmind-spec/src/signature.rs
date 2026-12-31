//! Offline post-quantum hybrid mission signatures (`mldsa44-ed25519`) and local tribe roster.
//!
//! Uses finalized FIPS 204 `ML-DSA-44` concatenated with RFC 8032 `Ed25519` (both halves required
//! to verify) with explicit algorithm tagging, unpadded base64url ASCII encoding, 16-hex SHA-256
//! key IDs (`kid`), and domain separation (`gmind-mission-v1`).
//!
//! Verification proves which officer in the pilot's local `roster.toml` signed a mission; it never
//! widens the top-of-file `allow` block, bypasses `lint --strict`, or overrides the pilot's local
//! `overlay.toml` or `ghost-world` safety certifier.

use crate::mission::{mission_sha256, parse_mission_doc_str, verify_safe_ascii};
use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ed25519_dalek::{Signature as EdSignature, Signer as _, SigningKey, VerifyingKey};
use fips204::ml_dsa_44;
use fips204::traits::{SerDes, Signer as _, Verifier as _};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha512};
use std::fmt;
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

/// Algorithm identifier for the finalized FIPS 204 ML-DSA-44 + RFC 8032 Ed25519 hybrid scheme.
pub const ALG_MLDSA44_ED25519: &str = "mldsa44-ed25519";

/// Fixed domain-separation context string for mission signatures.
pub const MISSION_SIG_CONTEXT: &[u8] = b"gmind-mission-v1";

/// Delimiter opening a plain-text mission signature trailer block.
pub const SIG_BLOCK_START: &str = "--- gmind-signature ---";

/// Delimiter closing a plain-text mission signature trailer block.
pub const SIG_BLOCK_END: &str = "--- end-gmind-signature ---";

const HYBRID_PK_LEN: usize = ml_dsa_44::PK_LEN + 32; // 1312 + 32 = 1344 B
const HYBRID_SK_LEN: usize = ml_dsa_44::SK_LEN + 32; // 2560 + 32 = 2592 B
const HYBRID_SIG_LEN: usize = ml_dsa_44::SIG_LEN + 64; // 2420 + 64 = 2484 B

/// Hybrid officer signing keypair (`ML-DSA-44 || Ed25519`).
pub struct OfficerKeypair {
    pub alg: String,
    pub kid: String,
    pub name: Option<String>,
    pub public_key_bytes: Vec<u8>,
    secret_key_bytes: Zeroizing<Vec<u8>>,
}

impl fmt::Debug for OfficerKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OfficerKeypair")
            .field("alg", &self.alg)
            .field("kid", &self.kid)
            .field("name", &self.name)
            .field("public_key_len", &self.public_key_bytes.len())
            .field("secret_key_bytes", &"[REDACTED]")
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
struct StoredKeypairFile {
    format: u32,
    alg: String,
    kid: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    public_key: String,
    secret_key: String,
}

/// Public entry for one trusted officer inside the pilot's local `roster.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfficerEntry {
    pub name: String,
    #[serde(default)]
    pub role: String,
    pub alg: String,
    pub kid: String,
    pub public_key: String,
    #[serde(default)]
    pub revoked: bool,
}

/// Domain-separation entropy for Windows DPAPI sealing of local officer keypairs.
const OFFICER_KEY_DPAPI_ENTROPY: &[u8] = b"gmind-officer-keypair v1";

/// Classification for a `[[peers]]` entry in `roster.toml` (controls receiver-side wake rules).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerKind {
    #[default]
    Human,
    Agent,
}

impl PeerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PeerKind::Human => "human",
            PeerKind::Agent => "agent",
        }
    }
}

/// Comms peer allow-list entry stored under `[[peers]]` in `roster.toml`.
///
/// Kept strictly separate from `[[officers]]` so comms membership never implies mission-signing
/// authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerEntry {
    pub alias: String,
    pub npub: String,
    #[serde(default)]
    pub kind: PeerKind,
    #[serde(default)]
    pub revoked: bool,
    /// Whether the key is known without being in the room of `gmind comms send --tribe`, like that of a gmind that only
    /// flies a ship.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub outside_room: bool,
}

/// Local tribe roster listing officer public keys (no online CA) and optional comms peers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TribeRoster {
    #[serde(default)]
    pub officers: Vec<OfficerEntry>,
    #[serde(default)]
    pub peers: Vec<PeerEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shut_out: Vec<ShutOut>,
}

/// A member of the tribe who is kept out all the same, whatever comms keys they claim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutOut {
    /// The number of their character.
    pub character: u64,
    pub name: String,
}

impl TribeRoster {
    /// Returns all active (non-revoked) comms peers in `roster.toml`.
    pub fn active_peers(&self) -> impl Iterator<Item = &PeerEntry> {
        self.peers.iter().filter(|p| !p.revoked)
    }

    /// Finds an active (non-revoked) comms peer by case-insensitive alias.
    pub fn find_active_peer_by_alias(&self, alias: &str) -> Option<&PeerEntry> {
        let want = alias.trim();
        self.active_peers()
            .find(|p| p.alias.eq_ignore_ascii_case(want))
    }

    /// Finds an active (non-revoked) comms peer by case-insensitive `npub`.
    pub fn find_active_peer_by_npub(&self, npub: &str) -> Option<&PeerEntry> {
        let want = npub.trim();
        self.active_peers()
            .find(|p| p.npub.eq_ignore_ascii_case(want))
    }

    /// Adds or updates a `[[peers]]` entry by `npub` (or matching alias).
    pub fn upsert_peer(&mut self, entry: PeerEntry) {
        if let Some(existing) = self
            .peers
            .iter_mut()
            .find(|p| p.npub.eq_ignore_ascii_case(&entry.npub) || p.alias.eq_ignore_ascii_case(&entry.alias))
        {
            *existing = entry;
            return;
        }
        self.peers.push(entry);
    }

    /// Marks every `[[peers]]` entry matching `alias_or_npub` as revoked; returns count updated.
    pub fn revoke_peer(&mut self, alias_or_npub: &str) -> usize {
        let want = alias_or_npub.trim();
        let mut count = 0usize;
        for peer in &mut self.peers {
            if (peer.alias.eq_ignore_ascii_case(want) || peer.npub.eq_ignore_ascii_case(want))
                && !peer.revoked
            {
                peer.revoked = true;
                count += 1;
            }
        }
        count
    }
}

/// Parsed plain-text signature block attached to a `.gmind` (or `.txt`) mission file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissionSignature {
    pub alg: String,
    pub kid: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signer: Option<String>,
    pub signature: String,
}

/// Successful offline verification report for a signed mission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerificationResult {
    pub valid: bool,
    pub alg: String,
    pub kid: String,
    pub officer_name: String,
    pub officer_role: String,
    pub mission_sha256: String,
    pub mission_name: Option<String>,
}

/// Computes the 16-character lowercase hex key identifier `SHA-256(pubkey_bytes)[..8]`.
pub fn compute_kid(pubkey_bytes: &[u8]) -> String {
    let digest = Sha256::digest(pubkey_bytes);
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Normalizes line endings (`\r\n` -> `\n`) and trims trailing horizontal whitespace per line
/// so chat relays (Discord, Signal, Slack) do not invalidate signatures, while preserving every
/// character of the mission header, `allow` block, `param` placeholders, and steps.
fn normalize_body_for_signing(body: &str) -> String {
    body.replace("\r\n", "\n")
        .replace('\r', "\n")
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

/// Computes the combined SHA-256 hex digest bound by the officer signature over both the parsed
/// canonical `Mission` digest and the normalized ASCII body (protecting `$param` placeholders).
fn combined_signing_digest(body: &str, mission_digest_hex: &str) -> String {
    let norm = normalize_body_for_signing(body);
    let mut h = Sha256::new();
    h.update(mission_digest_hex.as_bytes());
    h.update(b":");
    h.update(norm.as_bytes());
    let out = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in out {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Computes the domain-separated SHA-512 prehash signed by the Ed25519 half.
fn ed25519_prehash(signing_digest_hex: &str) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(MISSION_SIG_CONTEXT);
    h.update([0u8]);
    h.update(signing_digest_hex.as_bytes());
    h.finalize().into()
}

impl OfficerKeypair {
    /// Generates a fresh `mldsa44-ed25519` hybrid keypair using OS randomness.
    pub fn generate(name: Option<String>) -> Result<Self> {
        let (ml_pk, ml_sk) = ml_dsa_44::try_keygen()
            .map_err(|e| anyhow::anyhow!("ML-DSA-44 key generation failed: {e}"))?;

        let mut ed_seed = Zeroizing::new([0u8; 32]);
        getrandom::getrandom(&mut *ed_seed)
            .map_err(|e| anyhow::anyhow!("OS randomness unavailable for Ed25519 keygen: {e}"))?;
        let ed_sk = SigningKey::from_bytes(&ed_seed);
        let ed_pk = ed_sk.verifying_key();

        let mut pk_bytes = Vec::with_capacity(HYBRID_PK_LEN);
        pk_bytes.extend_from_slice(&ml_pk.into_bytes());
        pk_bytes.extend_from_slice(ed_pk.as_bytes());

        let mut sk_bytes = Zeroizing::new(Vec::with_capacity(HYBRID_SK_LEN));
        sk_bytes.extend_from_slice(&ml_sk.into_bytes());
        sk_bytes.extend_from_slice(ed_sk.as_bytes());

        let kid = compute_kid(&pk_bytes);
        Ok(Self {
            alg: ALG_MLDSA44_ED25519.into(),
            kid,
            name,
            public_key_bytes: pk_bytes,
            secret_key_bytes: sk_bytes,
        })
    }

    /// Returns the unpadded base64url encoding of `mldsa44_pk || ed25519_pk`.
    pub fn public_key_b64url(&self) -> String {
        URL_SAFE_NO_PAD.encode(&self.public_key_bytes)
    }

    /// Formats a `[[officers]]` TOML snippet ready to paste into a tribe `roster.toml`.
    pub fn to_roster_toml_snippet(&self, role: &str) -> String {
        let name = self.name.as_deref().unwrap_or("officer");
        format!(
            "[[officers]]\nname = \"{}\"\nrole = \"{}\"\nalg = \"{}\"\nkid = \"{}\"\npublic_key = \"{}\"\nrevoked = false\n",
            name.replace('"', ""),
            role.replace('"', ""),
            self.alg,
            self.kid,
            self.public_key_b64url(),
        )
    }

    /// Saves the keypair to `path` using OS-appropriate secret protection (Windows DPAPI with
    /// domain-separated entropy; mode 0700 dir and atomic mode 0600 file on Unix).
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        let record = StoredKeypairFile {
            format: 1,
            alg: self.alg.clone(),
            kid: self.kid.clone(),
            name: self.name.clone(),
            public_key: self.public_key_b64url(),
            secret_key: URL_SAFE_NO_PAD.encode(self.secret_key_bytes.as_slice()),
        };
        let payload = Zeroizing::new(serde_json::to_string_pretty(&record)?);
        gmind_client::secret_file::write_sealed_secret(
            path,
            OFFICER_KEY_DPAPI_ENTROPY,
            payload.as_bytes(),
        )
        .with_context(|| format!("writing key file {}", path.display()))
    }

    /// Loads an `OfficerKeypair` from a key file saved by `save_to_file`.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw_bytes = Zeroizing::new(
            gmind_client::secret_file::read_sealed_or_legacy_json(
                path,
                OFFICER_KEY_DPAPI_ENTROPY,
            )
            .with_context(|| format!("reading key file {}", path.display()))?,
        );
        let raw = Zeroizing::new(
            String::from_utf8(raw_bytes.to_vec())
                .with_context(|| format!("decoding UTF-8 key file {}", path.display()))?,
        );
        let rec: StoredKeypairFile = serde_json::from_str(&raw)
            .with_context(|| format!("parsing key file {}", path.display()))?;
        if rec.alg != ALG_MLDSA44_ED25519 {
            bail!(
                "unsupported key algorithm \"{}\"; expected \"{}\"",
                rec.alg,
                ALG_MLDSA44_ED25519
            );
        }
        let pk_bytes = decode_b64url_ws(&rec.public_key).context("decoding public_key")?;
        let sk_bytes = Zeroizing::new(
            decode_b64url_ws(&rec.secret_key).context("decoding secret_key")?,
        );
        if pk_bytes.len() != HYBRID_PK_LEN {
            bail!(
                "invalid public_key length {} (expected {HYBRID_PK_LEN})",
                pk_bytes.len()
            );
        }
        if sk_bytes.len() != HYBRID_SK_LEN {
            bail!(
                "invalid secret_key length {} (expected {HYBRID_SK_LEN})",
                sk_bytes.len()
            );
        }
        let expected_kid = compute_kid(&pk_bytes);
        if rec.kid != expected_kid {
            bail!(
                "key file kid \"{}\" does not match public key digest \"{expected_kid}\"",
                rec.kid
            );
        }
        Ok(Self {
            alg: rec.alg,
            kid: rec.kid,
            name: rec.name,
            public_key_bytes: pk_bytes,
            secret_key_bytes: sk_bytes,
        })
    }

    /// Signs a canonical mission SHA-256 hex digest with both ML-DSA-44 and Ed25519.
    pub fn sign_digest(&self, canonical_digest_hex: &str, signer: Option<String>) -> Result<MissionSignature> {
        if self.alg != ALG_MLDSA44_ED25519 {
            bail!("unsupported signing algorithm \"{}\"", self.alg);
        }
        let ml_sk_arr: [u8; ml_dsa_44::SK_LEN] = self.secret_key_bytes[..ml_dsa_44::SK_LEN]
            .try_into()
            .context("invalid ML-DSA-44 secret key slice")?;
        let ed_seed_arr: [u8; 32] = self.secret_key_bytes[ml_dsa_44::SK_LEN..]
            .try_into()
            .context("invalid Ed25519 secret seed slice")?;

        let ml_sk = ml_dsa_44::PrivateKey::try_from_bytes(ml_sk_arr)
            .map_err(|e| anyhow::anyhow!("decoding ML-DSA-44 secret key: {e}"))?;
        let ml_sig = ml_sk
            .try_sign(canonical_digest_hex.as_bytes(), MISSION_SIG_CONTEXT)
            .map_err(|e| anyhow::anyhow!("ML-DSA-44 signing failed: {e}"))?;

        let ed_sk = SigningKey::from_bytes(&ed_seed_arr);
        let prehash = ed25519_prehash(canonical_digest_hex);
        let ed_sig = ed_sk.sign(&prehash);

        let mut sig_bytes = Vec::with_capacity(HYBRID_SIG_LEN);
        sig_bytes.extend_from_slice(&ml_sig);
        sig_bytes.extend_from_slice(&ed_sig.to_bytes());

        Ok(MissionSignature {
            alg: self.alg.clone(),
            kid: self.kid.clone(),
            signer: signer.or_else(|| self.name.clone()),
            signature: URL_SAFE_NO_PAD.encode(&sig_bytes),
        })
    }

    /// Validates `mission_source` (stripping any existing signature trailer while preserving
    /// `$param` placeholders and comments) and appends a delimited `mldsa44-ed25519` signature
    /// block over the combined canonical mission + normalized body digest.
    pub fn sign_mission_text(&self, mission_source: &str, signer: Option<String>) -> Result<String> {
        let (body, _old_sig) = split_signed_mission_text(mission_source)?;
        let mission = parse_mission_doc_str(body)?;
        let mission_digest = mission_sha256(&mission)?;
        let signing_digest = combined_signing_digest(body, &mission_digest);
        let sig = self.sign_digest(&signing_digest, signer)?;
        let normalized_body = normalize_body_for_signing(body);
        Ok(format!(
            "{normalized_body}\n{}\n",
            format_signature_block(&sig).trim_end()
        ))
    }
}

/// Renders a `MissionSignature` into a delimited plain-ASCII block wrapped at 64 columns.
pub fn format_signature_block(sig: &MissionSignature) -> String {
    let mut out = String::new();
    out.push_str(SIG_BLOCK_START);
    out.push('\n');
    out.push_str(&format!("alg {}\n", sig.alg));
    out.push_str(&format!("kid {}\n", sig.kid));
    if let Some(ref signer) = sig.signer
        && !signer.trim().is_empty()
    {
        out.push_str(&format!("signer {}\n", signer.trim()));
    }
    out.push_str("sig\n");
    let clean: String = sig
        .signature
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    for chunk in clean.as_bytes().chunks(64) {
        if let Ok(line) = std::str::from_utf8(chunk) {
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push_str(SIG_BLOCK_END);
    out.push('\n');
    out
}

/// Splits an optional delimited `--- gmind-signature ---` trailer block from a plain-text mission.
///
/// Always validates ASCII / Trojan Source safety on the entire input before splitting.
pub fn split_signed_mission_text(raw: &str) -> Result<(&str, Option<MissionSignature>)> {
    verify_safe_ascii(raw)?;
    let Some(start_idx) = find_delimiter_line(raw, SIG_BLOCK_START) else {
        return Ok((raw, None));
    };
    let body = &raw[..start_idx];
    let after_start = &raw[start_idx..];
    let Some(end_rel) = find_delimiter_line(after_start, SIG_BLOCK_END) else {
        bail!("unterminated signature block: missing \"{SIG_BLOCK_END}\"");
    };
    let block_text = &after_start[..end_rel];
    let trailing = after_start[end_rel..]
        .strip_prefix(SIG_BLOCK_END)
        .unwrap_or("")
        .trim();
    if !trailing.is_empty() {
        bail!("unexpected trailing text after \"{SIG_BLOCK_END}\"");
    }

    let sig = parse_signature_block(block_text)?;
    Ok((body, Some(sig)))
}

fn find_delimiter_line(text: &str, delim: &str) -> Option<usize> {
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        if line.trim() == delim {
            return Some(offset);
        }
        offset += line.len();
    }
    None
}

fn parse_signature_block(block: &str) -> Result<MissionSignature> {
    let mut alg: Option<String> = None;
    let mut kid: Option<String> = None;
    let mut signer: Option<String> = None;
    let mut sig_b64 = String::new();
    let mut in_sig = false;

    for raw_line in block.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line == SIG_BLOCK_START || line == SIG_BLOCK_END {
            continue;
        }
        if in_sig {
            sig_b64.push_str(line);
            continue;
        }
        if let Some(rest) = line.strip_prefix("alg ") {
            alg = Some(rest.trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("kid ") {
            kid = Some(rest.trim().to_ascii_lowercase());
        } else if let Some(rest) = line.strip_prefix("signer ") {
            signer = Some(rest.trim().to_owned());
        } else if line == "sig" {
            in_sig = true;
        } else if let Some(rest) = line.strip_prefix("sig ") {
            sig_b64.push_str(rest.trim());
            in_sig = true;
        } else {
            bail!("unknown line inside signature block: \"{line}\"");
        }
    }

    let alg = alg.context("signature block missing `alg` field")?;
    let kid = kid.context("signature block missing `kid` field")?;
    if sig_b64.is_empty() {
        bail!("signature block missing `sig` payload");
    }
    Ok(MissionSignature {
        alg,
        kid,
        signer,
        signature: sig_b64,
    })
}

/// Verifies a signed `.gmind` (or `.txt`) mission text offline against a `TribeRoster`.
///
/// Requires the officer's `kid` to exist in `roster`, not be revoked, match `SHA-256(public_key)`,
/// and pass BOTH the FIPS 204 `ML-DSA-44` verification and the RFC 8032 strict `Ed25519` check.
pub fn verify_signed_mission_text(
    raw: &str,
    roster: &TribeRoster,
) -> Result<VerificationResult> {
    let (body, sig_opt) = split_signed_mission_text(raw)?;
    let sig = sig_opt.context("mission does not contain a `--- gmind-signature ---` block")?;

    if sig.alg != ALG_MLDSA44_ED25519 {
        bail!(
            "unsupported signature algorithm \"{}\"; expected \"{}\"",
            sig.alg,
            ALG_MLDSA44_ED25519
        );
    }

    let officer = roster
        .officers
        .iter()
        .find(|o| o.kid.eq_ignore_ascii_case(&sig.kid))
        .with_context(|| format!("unknown officer kid \"{}\" (not in local tribe roster)", sig.kid))?;

    if officer.revoked {
        bail!(
            "officer \"{}\" (kid {}) is revoked in the local tribe roster",
            officer.name,
            officer.kid
        );
    }
    if officer.alg != sig.alg {
        bail!(
            "algorithm mismatch: mission uses \"{}\" but roster entry for \"{}\" specifies \"{}\"",
            sig.alg,
            officer.name,
            officer.alg
        );
    }

    let pk_bytes = decode_b64url_ws(&officer.public_key)
        .with_context(|| format!("decoding roster public_key for \"{}\"", officer.name))?;
    if pk_bytes.len() != HYBRID_PK_LEN {
        bail!(
            "roster public_key for \"{}\" has invalid length {} (expected {HYBRID_PK_LEN})",
            officer.name,
            pk_bytes.len()
        );
    }
    let derived_kid = compute_kid(&pk_bytes);
    if !derived_kid.eq_ignore_ascii_case(&officer.kid) {
        bail!(
            "roster integrity error: officer \"{}\" kid \"{}\" does not match SHA-256(public_key) \"{derived_kid}\"",
            officer.name,
            officer.kid
        );
    }

    let sig_bytes = decode_b64url_ws(&sig.signature).context("decoding mission signature")?;
    if sig_bytes.len() != HYBRID_SIG_LEN {
        bail!(
            "invalid hybrid signature length {} (expected {HYBRID_SIG_LEN})",
            sig_bytes.len()
        );
    }

    let mission = parse_mission_doc_str(body)?;
    let mission_digest = mission_sha256(&mission)?;
    let signing_digest = combined_signing_digest(body, &mission_digest);

    // 1. Verify FIPS 204 ML-DSA-44 half.
    let ml_pk_arr: [u8; ml_dsa_44::PK_LEN] = pk_bytes[..ml_dsa_44::PK_LEN]
        .try_into()
        .context("invalid ML-DSA-44 public key slice")?;
    let ml_sig_arr: [u8; ml_dsa_44::SIG_LEN] = sig_bytes[..ml_dsa_44::SIG_LEN]
        .try_into()
        .context("invalid ML-DSA-44 signature slice")?;
    let ml_pk = ml_dsa_44::PublicKey::try_from_bytes(ml_pk_arr)
        .map_err(|e| anyhow::anyhow!("invalid ML-DSA-44 public key: {e}"))?;
    if !ml_pk.verify(signing_digest.as_bytes(), &ml_sig_arr, MISSION_SIG_CONTEXT) {
        bail!(
            "INVALID SIGNATURE: ML-DSA-44 verification failed for officer \"{}\" (kid {})",
            officer.name,
            officer.kid
        );
    }

    // 2. Verify RFC 8032 Ed25519 half strictly.
    let ed_pk_arr: [u8; 32] = pk_bytes[ml_dsa_44::PK_LEN..]
        .try_into()
        .context("invalid Ed25519 public key slice")?;
    let ed_sig_arr: [u8; 64] = sig_bytes[ml_dsa_44::SIG_LEN..]
        .try_into()
        .context("invalid Ed25519 signature slice")?;
    let ed_pk = VerifyingKey::from_bytes(&ed_pk_arr)
        .map_err(|e| anyhow::anyhow!("invalid Ed25519 public key: {e}"))?;
    let ed_sig = EdSignature::from_bytes(&ed_sig_arr);
    let prehash = ed25519_prehash(&signing_digest);
    ed_pk.verify_strict(&prehash, &ed_sig).map_err(|_| {
        anyhow::anyhow!(
            "INVALID SIGNATURE: Ed25519 verification failed for officer \"{}\" (kid {})",
            officer.name,
            officer.kid
        )
    })?;

    Ok(VerificationResult {
        valid: true,
        alg: sig.alg,
        kid: officer.kid.clone(),
        officer_name: officer.name.clone(),
        officer_role: officer.role.clone(),
        mission_sha256: mission_digest,
        mission_name: mission.name,
    })
}

fn decode_b64url_ws(raw: &str) -> Result<Vec<u8>> {
    let cleaned: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    URL_SAFE_NO_PAD
        .decode(cleaned.as_bytes())
        .context("invalid unpadded base64url encoding")
}

/// Returns the default path for the pilot's local tribe roster (`roster.toml`).
pub fn default_roster_path() -> Result<PathBuf> {
    if let Ok(override_path) = std::env::var("GMIND_ROSTER")
        && !override_path.trim().is_empty()
    {
        return Ok(PathBuf::from(override_path));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("gmind")
            .join("roster.toml"))
    }
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .context("LOCALAPPDATA is not set")?;
        Ok(PathBuf::from(base).join("gmind").join("roster.toml"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Ok(PathBuf::from(xdg).join("gmind").join("roster.toml"));
        }
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        Ok(PathBuf::from(home)
            .join(".config")
            .join("gmind")
            .join("roster.toml"))
    }
}

/// Loads a `TribeRoster` from `path`.
pub fn load_roster_from(path: &Path) -> Result<TribeRoster> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading tribe roster {}", path.display()))?;
    let roster: TribeRoster = toml::from_str(&raw)
        .with_context(|| format!("parsing tribe roster {}", path.display()))?;
    Ok(roster)
}

/// Loads the pilot's default `TribeRoster`, returning an empty roster if the file does not exist.
pub fn load_default_roster() -> Result<TribeRoster> {
    let path = default_roster_path()?;
    if !path.exists() {
        return Ok(TribeRoster::default());
    }
    load_roster_from(&path)
}

/// Saves `roster` to `path` as TOML, creating parent directories if needed.
pub fn save_roster_to(path: &Path, roster: &TribeRoster) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating roster directory {}", parent.display()))?;
    }
    let text = toml::to_string_pretty(roster).context("serializing tribe roster")?;
    std::fs::write(path, text).with_context(|| format!("writing tribe roster {}", path.display()))
}

/// Validates an `OfficerEntry` before adding it to a roster: verifies supported algorithm,
/// exact hybrid public key length, and that `kid` matches `SHA-256(public_key)[..8]`.
pub fn validate_officer_entry(entry: &OfficerEntry) -> Result<()> {
    if entry.name.trim().is_empty() {
        bail!("officer entry requires a non-empty name");
    }
    if entry.alg != ALG_MLDSA44_ED25519 {
        bail!(
            "unsupported officer algorithm \"{}\"; expected \"{}\"",
            entry.alg,
            ALG_MLDSA44_ED25519
        );
    }
    let pk_bytes = decode_b64url_ws(&entry.public_key).context("decoding officer public_key")?;
    if pk_bytes.len() != HYBRID_PK_LEN {
        bail!(
            "invalid public_key length {} (expected {HYBRID_PK_LEN})",
            pk_bytes.len()
        );
    }
    let derived = compute_kid(&pk_bytes);
    if !derived.eq_ignore_ascii_case(&entry.kid) {
        bail!(
            "officer kid \"{}\" does not match SHA-256(public_key) \"{derived}\"",
            entry.kid
        );
    }
    Ok(())
}

/// Parses one or more `OfficerEntry` items from a `gmind keygen` TOML snippet (`[[officers]]`) or
/// a single officer table.
pub fn parse_officer_snippet(toml_text: &str) -> Result<Vec<OfficerEntry>> {
    if let Ok(roster) = toml::from_str::<TribeRoster>(toml_text)
        && !roster.officers.is_empty()
    {
        for o in &roster.officers {
            validate_officer_entry(o)?;
        }
        return Ok(roster.officers);
    }
    let single: OfficerEntry = toml::from_str(toml_text)
        .context("parsing officer TOML snippet (expected `[[officers]]` or single officer table)")?;
    validate_officer_entry(&single)?;
    Ok(vec![single])
}

/// Builds a validated `OfficerEntry` from raw fields, deriving `kid` automatically from
/// `public_key` when omitted.
pub fn build_officer_entry(
    name: String,
    role: String,
    alg: Option<String>,
    kid: Option<String>,
    public_key: String,
) -> Result<OfficerEntry> {
    let pk_bytes = decode_b64url_ws(&public_key).context("decoding public_key")?;
    if pk_bytes.len() != HYBRID_PK_LEN {
        bail!(
            "invalid public_key length {} (expected {HYBRID_PK_LEN})",
            pk_bytes.len()
        );
    }
    let derived_kid = compute_kid(&pk_bytes);
    let final_kid = kid.unwrap_or_else(|| derived_kid.clone());
    let entry = OfficerEntry {
        name,
        role,
        alg: alg.unwrap_or_else(|| ALG_MLDSA44_ED25519.into()),
        kid: final_kid,
        public_key: URL_SAFE_NO_PAD.encode(&pk_bytes),
        revoked: false,
    };
    validate_officer_entry(&entry)?;
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keygen_sign_verify_round_trip_and_tamper_detection() {
        let kp = OfficerKeypair::generate(Some("FleetCommander".into())).unwrap();
        assert_eq!(kp.alg, ALG_MLDSA44_ED25519);
        assert_eq!(kp.kid.len(), 16);
        assert_eq!(kp.public_key_bytes.len(), HYBRID_PK_LEN);

        let roster_toml = kp.to_roster_toml_snippet("fc");
        let roster: TribeRoster = toml::from_str(&roster_toml).unwrap();
        assert_eq!(roster.officers.len(), 1);

        let mission_src = r#"{
  "format": 1,
  "name": "Belt Shade Run",
  "steps": [
    {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true},
    {"do": "wait", "seconds": 30}
  ]
}
"#;
        let signed = kp.sign_mission_text(mission_src, None).unwrap();
        assert!(signed.contains(SIG_BLOCK_START));
        assert!(signed.contains(SIG_BLOCK_END));

        // Signed text parses cleanly as a normal mission too.
        let parsed = parse_mission_doc_str(&signed).unwrap();
        assert_eq!(parsed.name.as_deref(), Some("Belt Shade Run"));

        // Verification succeeds offline against the roster.
        let res = verify_signed_mission_text(&signed, &roster).unwrap();
        assert!(res.valid);
        assert_eq!(res.officer_name, "FleetCommander");
        assert_eq!(res.officer_role, "fc");
        assert_eq!(res.alg, ALG_MLDSA44_ED25519);
        assert_eq!(res.kid, kp.kid);

        // Extra spaces / CRLF wrapping inside the signature block still verify cleanly.
        let crlf_wrapped = signed.replace('\n', "\r\n");
        assert!(verify_signed_mission_text(&crlf_wrapped, &roster).is_ok());

        // Tampering with even one byte of the mission body fails verification.
        let tampered = signed.replace("\"seconds\": 30", "\"seconds\": 10");
        let err = verify_signed_mission_text(&tampered, &roster).unwrap_err();
        assert!(format!("{err:#}").contains("INVALID SIGNATURE"));

        // Corrupting the Ed25519 half alone fails verification even though ML-DSA-44 passes.
        let (body, Some(mut sig)) = split_signed_mission_text(&signed).unwrap() else {
            panic!("expected signature");
        };
        let mut raw_sig = decode_b64url_ws(&sig.signature).unwrap();
        let last = raw_sig.len() - 1;
        raw_sig[last] ^= 0x01;
        sig.signature = URL_SAFE_NO_PAD.encode(&raw_sig);
        let bad_ed = format!("{}\n{}", body.trim_end(), format_signature_block(&sig));
        let err = verify_signed_mission_text(&bad_ed, &roster).unwrap_err();
        assert!(format!("{err:#}").contains("Ed25519 verification failed"));

        // Revoking the officer in the roster rejects verification.
        let mut revoked_roster = roster.clone();
        revoked_roster.officers[0].revoked = true;
        let err = verify_signed_mission_text(&signed, &revoked_roster).unwrap_err();
        assert!(format!("{err:#}").contains("revoked"));
    }

    #[test]
    fn a_peer_is_outside_the_room_only_when_the_roster_says_so() {
        let older = "[[peers]]\nalias = \"barge\"\nnpub = \"npub1barge\"\nkind = \"agent\"\n";
        let mut roster: TribeRoster = toml::from_str(older).unwrap();
        assert!(!roster.peers[0].outside_room && !toml::to_string(&roster).unwrap().contains("outside"));
        roster.peers[0].outside_room = true;
        let written = toml::to_string(&roster).unwrap();
        assert!(toml::from_str::<TribeRoster>(&written).unwrap().peers[0].outside_room, "{written}");
    }

    #[test]
    fn keypair_file_round_trips_with_private_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys").join("officer.key.json");
        let kp = OfficerKeypair::generate(Some("OfficerA".into())).unwrap();
        kp.save_to_file(&path).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = OfficerKeypair::load_from_file(&path).unwrap();
        assert_eq!(loaded.kid, kp.kid);
        assert_eq!(loaded.public_key_bytes, kp.public_key_bytes);
        assert!(format!("{loaded:?}").contains("[REDACTED]"));
    }
}
