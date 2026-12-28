//! What a member of the tribe signs once with the game's wallet: which comms keys are theirs and their agents'.
//!
//! The signature is checked here and not by a node of the chain, because a node takes it only for the two or three days
//! that the player's login lasts, and somebody who joins later has to check it as well.

use crate::{parse_nostr_pubkey, pubkey_to_npub};
use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use gmind_mission::PeerKind;
use gmind_mission::telemetry::civil_date;
use nostr::prelude::PublicKey;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::str::{FromStr, Lines};
use sui_crypto::SuiVerifier;
use sui_crypto::zklogin::ZkloginVerifier;
use sui_sdk_types::{PersonalMessage, UserSignature};

const FORMAT: &str = "gmind-bind/1";
const PLAIN_WORDS: &str = "These comms keys are mine and my agents'. This text sends nothing and spends nothing.";
/// How many keys a member may name.
const MAX_KEYS: usize = 8;
/// The longest that a claim may hold.
const MAX_DAYS: u64 = 366;
/// How far ahead of ours the clock of a member may be.
pub(crate) const CLOCKS_DIFFER_S: u64 = 600;
/// How long a claim holds that gmind writes.
const HOLDS_DAYS: u64 = 180;

/// One of the comms keys that a claim names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimedKey {
    pub key: PublicKey,
    pub kind: PeerKind,
    /// Tells it from the member's other keys.
    pub label: Option<String>,
}

/// Which comms keys belong to a character of the game.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
    /// The character's number.
    pub character: u64,
    /// From when to when it holds, in seconds since 1970.
    pub created: u64,
    pub expires: u64,
    pub keys: Vec<ClaimedKey>,
}

impl Claim {
    /// One that holds from now on.
    pub(crate) fn new(character: u64, now_s: u64, keys: Vec<ClaimedKey>) -> Result<Self> {
        let claim = Self { character, created: now_s, expires: now_s + HOLDS_DAYS * 86_400, keys };
        claim.check()?;
        Ok(claim)
    }

    /// Fails when it names no key, too many or one twice, when two of them cannot be told apart, or when it holds too
    /// long.
    fn check(&self) -> Result<()> {
        ensure!(!self.keys.is_empty() && self.keys.len() <= MAX_KEYS, "name 1 to {MAX_KEYS} comms keys");
        for (n, key) in self.keys.iter().enumerate() {
            let label = key.label.as_deref().unwrap_or("a");
            let is_plain = label.bytes().all(|sign| sign.is_ascii_alphanumeric() || b"-_".contains(&sign));
            ensure!(is_plain && (1..=20).contains(&label.len()), "a label has 1 to 20 letters, digits, - or _");
            for other in &self.keys[..n] {
                ensure!(other.key != key.key, "{} stands there twice", pubkey_to_npub(&key.key)?);
                ensure!(other.label != key.label, "all keys but one need a label, and each one of its own");
            }
        }
        let longest = MAX_DAYS * 86_400;
        ensure!((1..=longest).contains(&self.expires.saturating_sub(self.created)), "it can hold for {MAX_DAYS} days");
        Ok(())
    }

    /// Whether it names this comms key.
    pub fn names(&self, key: &PublicKey) -> bool {
        self.keys.iter().any(|claimed| claimed.key == *key)
    }

    /// Whether it holds at this time.
    pub fn holds_at(&self, now_s: u64) -> bool {
        self.created <= now_s + CLOCKS_DIFFER_S && now_s < self.expires
    }

    /// The day (UTC) on which it ends.
    pub fn until(&self) -> String {
        civil_date(self.expires / 86_400)
    }

    fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        ensure!(lines.next() == Some(FORMAT), "it does not begin with {FORMAT}");
        let character = field(&mut lines, "character ")?;
        let (created, expires) = (field(&mut lines, "created ")?, field(&mut lines, "expires ")?);
        let keys = lines.map_while(|line| line.strip_prefix("key ")).map(|key| {
            let mut words = key.split(' ');
            ClaimedKey::of(words.next(), words.next(), words.next())
        });
        let claim = Self { character, created, expires, keys: keys.collect::<Result<_>>()? };
        claim.check()?;
        ensure!(claim.to_string() == text, "it is not written the way that gmind writes it");
        Ok(claim)
    }
}

/// What stands behind this name on the next line, up to the next blank.
pub(crate) fn field<T: FromStr>(lines: &mut Lines<'_>, name: &str) -> Result<T> {
    let rest = lines.next().and_then(|line| line.strip_prefix(name)).unwrap_or_default();
    rest.split_whitespace().next().and_then(|word| word.parse().ok()).with_context(|| format!("it has no {name}"))
}

/// The text to sign. The same claim always gives the same text, and [`Claim::parse`] takes no other one.
impl fmt::Display for Claim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{FORMAT}\ncharacter {}", self.character)?;
        writeln!(f, "created {} ({} UTC)", self.created, civil_date(self.created / 86_400))?;
        writeln!(f, "expires {} ({} UTC)", self.expires, self.until())?;
        for ClaimedKey { key, kind, label } in &self.keys {
            let label = label.as_ref().map(|label| format!(" {label}")).unwrap_or_default();
            writeln!(f, "key {} {}{label}", pubkey_to_npub(key).map_err(|_| fmt::Error)?, kind.as_str())?;
        }
        write!(f, "{PLAIN_WORDS}")
    }
}

impl ClaimedKey {
    fn of(key: Option<&str>, kind: Option<&str>, label: Option<&str>) -> Result<Self> {
        let key = parse_nostr_pubkey(key.unwrap_or_default())?;
        let kind = match kind {
            Some("human") => PeerKind::Human,
            Some("agent") => PeerKind::Agent,
            _ => bail!("say whether a human or an agent has it"),
        };
        Ok(Self { key, kind, label: label.map(str::to_owned) })
    }

    /// Whether it belongs to a gmind that flies a ship, which is not in the room of the tribe. Its label says so: `ship`,
    /// or one that begins with `ship-` or `ship_`. An older gmind reads the claim too, but has that key in its room.
    pub(crate) fn is_ship(&self) -> bool {
        let word = self.label.as_deref().and_then(|label| label.split(['-', '_']).next());
        word.is_some_and(|word| word.eq_ignore_ascii_case("ship"))
    }
}

/// `NPUB:human`, `NPUB:agent` or `NPUB:agent:LABEL`.
impl FromStr for ClaimedKey {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        let mut parts = text.splitn(3, ':');
        Self::of(parts.next(), parts.next(), parts.next()).with_context(|| format!("the comms key \"{text}\""))
    }
}

/// A text with the signature of the player's wallet, as the game answers to `sign_dapp_message`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Proof {
    /// The text, in base64.
    pub bytes: String,
    pub signature: String,
}

impl Proof {
    pub(crate) fn of(text: &str, signature: String) -> Self {
        Self { bytes: STANDARD.encode(text), signature }
    }

    /// By which gminds tell each other which proofs they know.
    pub(crate) fn id(&self) -> String {
        Sha256::digest(&self.bytes)[..8].iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Its text, whoever has signed it.
    pub fn text(&self) -> Result<String> {
        let text = STANDARD.decode(&self.bytes).context("its text is not in base64")?;
        String::from_utf8(text).context("its text is not plain")
    }

    /// What it claims, whoever has signed it.
    pub fn claim(&self) -> Result<Claim> {
        Claim::parse(&self.text()?)
    }

    /// The addresses of the wallet that has signed it, with the public keys of the logins that the chain knows. A login
    /// has two forms of its address, and only the chain tells which of them a wallet uses.
    pub fn signed_by(&self, logins: &ZkloginVerifier) -> Result<Vec<String>> {
        let signature = UserSignature::from_base64(&self.signature).map_err(|why| anyhow!("no signature: {why}"))?;
        let UserSignature::ZkLogin(login) = &signature else {
            bail!("gmind knows only the signatures of the game's own wallet, and this is another kind");
        };
        if !logins.jwks().contains_key(login.inputs.jwk_id()) {
            bail!("the chain no longer knows the login that signed it, so it has to be signed again");
        }
        let text = PersonalMessage(STANDARD.decode(&self.bytes)?.into());
        logins.verify_personal_message(&text, &signature).map_err(|_| anyhow!("the signature belongs to another text"))?;
        Ok(login.inputs.public_identifier().derive_address().map(|address| address.to_string()).collect())
    }

    /// Verifies that this proof parses as a valid `Claim`, holds at `now_s`, and carries a valid
    /// zkLogin wallet signature for `expected_wallet` under `logins`.
    pub fn verify_claim(&self, logins: &ZkloginVerifier, expected_wallet: &str, now_s: u64) -> Result<Claim> {
        let claim = self.claim().context("this is no claim that gmind has written")?;
        ensure!(claim.holds_at(now_s), "the claim does not hold now, and ends on {}", claim.until());
        let wallets = self.signed_by(logins)?;
        ensure!(
            wallets.iter().any(|wallet| wallet.eq_ignore_ascii_case(expected_wallet)),
            "another wallet than {expected_wallet} has signed this claim"
        );
        Ok(claim)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use nostr::prelude::Keys;
    use serde_json::json;
    use sui_crypto::SuiSigner;
    use sui_crypto::ed25519::Ed25519PrivateKey;
    use sui_sdk_types::{Jwk, JwkId, ZkLoginAuthenticator, ZkLoginInputs};

    /// A login that was made up for the tests of `sui-crypto` (https://github.com/MystenLabs/sui-rust-sdk), with the
    /// public key of its provider.
    pub(crate) fn login() -> (JwkId, Jwk, ZkLoginInputs) {
        let inputs = json!({
            "proof_points": {
                "a": [
                    "3010136044534492475575413496484577590932720513683681989179363462925612714982",
                    "5652552440722407852175866026012563042753395701135168680885840271325003476209",
                    "1"
                ],
                "b": [
                    [
                        "4134651808856881772397689190468686413285935393238712522589459332601848471034",
                        "20925849764837854473271908435319609501643424506601952398791677633465938999818"
                    ],
                    [
                        "16706593113195287380129955552431425955520047611810267551522210853347280177225",
                        "8975261226848675342214968602342036744422056685641356205140655491003281432470"
                    ],
                    ["1","0"]
                ],
                "c": [
                    "14516934896859103165306714687867025901326990259356520077875194067697843674675",
                    "12419034695817580775970400081639888434145575090674091981609146109263143679873",
                    "1"
                ]
            },
            "iss_base64_details": {
                "value": "wiaXNzIjoiaHR0cHM6Ly9vYXV0aC5zdWkuaW8iLC",
                "index_mod_4": 2
            },
            "header_base64": "eyJraWQiOiJzdWkta2V5LWlkIiwidHlwIjoiSldUIiwiYWxnIjoiUlMyNTYifQ",
            "address_seed": "1930628255822123795956154519923524356793387287437090556144422698180443693114"
        });
        let inputs: ZkLoginInputs = serde_json::from_value(inputs).unwrap();
        let modulus = "wdar6dBP7b88u6o190uXBK4yPS76OxFjiHDPwOyJwJiiAE3YRq8y_pfyQVua9nEasgrPfEBzVoC5QCld8NAC88uvbNKyoLZ6\
                       w5KlFjp88q2Sfy7nAzh3I-AnjsL6zl43NZrKep4_Nmb5nJeafcEi6B5MsYYDWW1Nn26O7ob9IWRNWcaTKhOhqDzbiN_66azN\
                       -NgaP_uHjlu1xuMV0kRt-luLSTXJS3S2n8PVNCxr3Gr2oViUpP8kSa-0i5vsg3gNtSfBY97AbChwOnyazj_PoaVD6zbEC4L5\
                       gvRZJA6vyoAWF_ZumvkwC3fxcFIBnSKMlGzS_Z-bUyQDCQy_BG9AOw";
        let key = json!({"kty": "RSA", "e": "AQAB", "n": modulus, "alg": "RS256"});
        (inputs.jwk_id().clone(), serde_json::from_value(key).unwrap(), inputs)
    }

    /// The wallet of this login.
    pub(crate) fn wallet() -> String {
        login().2.public_identifier().derive_address().next().unwrap().to_string()
    }

    /// This text with the signature of that wallet, as the game answers.
    pub(crate) fn signed(message: &str) -> Proof {
        let once = Ed25519PrivateKey::new([
            155, 244, 154, 106, 7, 85, 249, 83, 129, 31, 206, 18, 95, 38, 131, 213, 4, 41, 195, 187, 73, 224, 116, 20,
            126, 0, 137, 165, 46, 174, 21, 95,
        ]);
        let text = PersonalMessage(message.as_bytes().into());
        let UserSignature::Simple(signature) = once.sign_personal_message(&text).unwrap() else { unreachable!() };
        let login = ZkLoginAuthenticator { inputs: login().2, max_epoch: 10, signature };
        Proof::of(message, UserSignature::ZkLogin(Box::new(login)).to_base64())
    }

    /// A key of this kind, with a label or without one.
    pub(crate) fn key(key: PublicKey, kind: PeerKind, label: &str) -> ClaimedKey {
        ClaimedKey { key, kind, label: (!label.is_empty()).then(|| label.to_owned()) }
    }

    fn claim(keys: Vec<ClaimedKey>) -> Result<Claim> {
        Claim::new(2_100_000_007, 1_800_000_000, keys)
    }

    fn keys(count: usize) -> Vec<PublicKey> {
        (0..count).map(|_| Keys::generate().public_key()).collect()
    }

    #[test]
    fn a_claim_is_taken_only_the_way_that_gmind_writes_it() {
        let [a, b] = keys(2)[..] else { unreachable!() };
        let ours = claim(vec![key(a, PeerKind::Agent, ""), key(b, PeerKind::Human, "phone")]).unwrap();
        let text = ours.to_string();
        let [a, b] = [a, b].map(|key| pubkey_to_npub(&key).unwrap());
        assert_eq!(
            text,
            format!(
                "gmind-bind/1\ncharacter 2100000007\ncreated 1800000000 (2027-01-15 UTC)\n\
                 expires 1815552000 (2027-07-14 UTC)\nkey {a} agent\nkey {b} human phone\n{PLAIN_WORDS}"
            )
        );
        assert_eq!(Claim::parse(&text).unwrap(), ours);
        for (at, _) in text.char_indices() {
            for other in ["", "7", "\n", " "] {
                let changed = format!("{}{other}{}", &text[..at], &text[at + 1..]);
                let taken = Claim::parse(&changed).ok();
                assert!(taken.is_none_or(|taken| taken.to_string() == changed), "{changed}");
            }
        }
        for changed in [text.replace('\n', "\r\n"), format!("{text}\n"), format!("{text} "), format!("\n{text}")] {
            assert!(Claim::parse(&changed).is_err(), "{changed:?}");
        }
    }

    #[test]
    fn a_claim_names_up_to_eight_keys_that_can_be_told_apart_and_ends_within_a_year() {
        let agent = |label: &str| key(Keys::generate().public_key(), PeerKind::Agent, label);
        let many = |count: usize| (0..count).map(|n| agent(&format!("a-{n}"))).collect::<Vec<_>>();
        for right in [vec![agent("")], vec![agent("ab_C-9")], many(8), vec![agent(""), agent("x")]] {
            claim(right).unwrap();
        }
        let twice = agent("");
        let wrong = [
            (Vec::new(), "1 to 8"),
            (many(9), "1 to 8"),
            (vec![twice.clone(), ClaimedKey { label: Some("x".into()), ..twice }], "stands there twice"),
            (vec![agent(""), agent("")], "need a label"),
            (vec![agent("x"), agent("x")], "need a label"),
            (vec![agent("a b")], "a label has"),
            (vec![agent("a\nb")], "a label has"),
            (vec![agent("\u{e9}")], "a label has"),
            (vec![agent(&"x".repeat(21))], "a label has"),
            (vec![ClaimedKey { label: Some(String::new()), ..agent("") }], "a label has"),
        ];
        for (keys, why) in wrong {
            let err = claim(keys).unwrap_err().to_string();
            assert!(err.contains(why), "{err}, not {why}");
        }
        let year = Claim { expires: 1_800_000_000 + 366 * 86_400, ..claim(vec![agent("")]).unwrap() };
        Claim::parse(&year.to_string()).unwrap();
        for expires in [year.expires + 1, year.created, 0, u64::MAX] {
            assert!(Claim::parse(&Claim { expires, ..year.clone() }.to_string()).is_err(), "{expires}");
        }
        let (created, expires) = (u64::MAX - 1, u64::MAX);
        assert!(!Claim { created, expires, ..year.clone() }.holds_at(1_800_000_000));
        assert!(year.holds_at(year.created - 600) && !year.holds_at(year.created - 601));
        assert!(year.holds_at(year.expires - 1) && !year.holds_at(year.expires));
    }

    #[test]
    fn a_key_is_named_with_what_has_it() {
        let us = Keys::generate().public_key();
        let npub = pubkey_to_npub(&us).unwrap();
        for (text, kind, label) in [("human", PeerKind::Human, ""), ("agent:pilot", PeerKind::Agent, "pilot")] {
            assert_eq!(format!("{npub}:{text}").parse::<ClaimedKey>().unwrap(), key(us, kind, label));
        }
        for wrong in [npub.clone(), format!("{npub}:"), format!("{npub}:robot"), "npub1x:human".into(), String::new()] {
            let err = wrong.parse::<ClaimedKey>().unwrap_err();
            assert!(err.to_string().contains(&format!("the comms key \"{wrong}\"")), "{err}");
        }
        let is_ship = |label: &str| key(us, PeerKind::Agent, label).is_ship();
        assert!(["ship", "SHIP-2", "ship_b"].into_iter().all(is_ship));
        assert!(!["", "shipyard", "my-ship"].into_iter().any(is_ship));
    }

    #[test]
    fn a_signature_counts_for_its_own_text_and_with_a_login_that_the_chain_knows() {
        let mut logins = ZkloginVerifier::new_dev();
        let proof = signed("mine");
        let why = |proof: &Proof, logins: &ZkloginVerifier| proof.signed_by(logins).unwrap_err().to_string();
        assert!(why(&proof, &logins).contains("no longer knows the login"));
        let (id, public, _) = login();
        logins.jwks_mut().insert(id, public);
        assert_eq!(proof.signed_by(&logins).unwrap(), [wallet()]);
        let other = Proof { bytes: signed("yours").bytes, ..proof.clone() };
        assert!(why(&other, &logins).contains("belongs to another text"));
        let once = Ed25519PrivateKey::new([7; 32]).sign_personal_message(&PersonalMessage(b"mine".into())).unwrap();
        let other = Proof { signature: once.to_base64(), ..proof.clone() };
        assert!(why(&other, &logins).contains("another kind"));
        let other = Proof { signature: "mine".into(), ..proof.clone() };
        assert!(why(&other, &logins).contains("no signature"));
        assert_ne!(proof.id(), signed("yours").id());
    }

    #[test]
    fn verify_claim_checks_signature_wallet_and_time_window() {
        let mut logins = ZkloginVerifier::new_dev();
        let (id, public, _) = login();
        logins.jwks_mut().insert(id, public);
        let c = Claim::new(42_001, 1_700_000_000, vec![key(keys(1)[0], PeerKind::Human, "")]).unwrap();
        let proof = signed(&c.to_string());
        assert_eq!(proof.verify_claim(&logins, &wallet(), 1_700_000_100).unwrap(), c);
        assert!(proof.verify_claim(&logins, &wallet().to_ascii_uppercase(), 1_700_000_100).is_ok());
        assert!(proof.verify_claim(&logins, "0xdeadbeef", 1_700_000_100).is_err());
        assert!(proof.verify_claim(&logins, &wallet(), c.expires).is_err());
    }
}
