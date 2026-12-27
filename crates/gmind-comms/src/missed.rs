//! What helps a message on when a relay does not answer: where each member looks for messages, as relays told it before,
//! and who has missed which message.

use crate::Relays;
use crate::config::{CommsConfig, now_unix_secs};
use crate::envelope::change_json;
use anyhow::Result;
use nostr::prelude::{Event, PublicKey, RelayUrl, UnsignedEvent};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// How long after it was written a message still goes to those who missed it, and how long an
/// observed fallback-relay confirmation remains valid without fresh incoming traffic from that peer.
const COUNTS_FOR_S: u64 = 86_400;

/// Number of distinct send-then-reply exchanges required before trusting our own reliable relay(s)
/// as a fallback for a peer whose published kind 10050 inbox list has no reachable reliable relays.
const FALLBACK_CONFIRM_ROUNDS: u32 = 2;

/// Reliable relays of ours that accepted a message for a peer whose published inbox list had no
/// reachable reliable relay, tied to that published list's timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ViaOurs {
    pub relays: Vec<RelayUrl>,
    pub list_created_at: u64,
}

/// A message, and those of its receivers who have not got it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Missed {
    pub rumor: UnsignedEvent,
    pub by: Vec<PublicKey>,
    /// Per-recipient reliable relays of ours that accepted this message when none of theirs did.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub via_ours: BTreeMap<PublicKey, ViaOurs>,
}

/// Per-peer evidence that a peer whose published kind 10050 list is dead or lossy is actively
/// receiving messages through reliable relay(s) in our own relay set.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PeerReachEntry {
    list_created_at: u64,
    relays: BTreeSet<RelayUrl>,
    last_counted_send_s: u64,
    rounds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    confirmed_at: Option<u64>,
}

/// The newest relay list of each of these members, as relays tell it now or told it before, and which relays do not tell.
pub(crate) async fn relay_lists(
    cfg: &CommsConfig,
    relays: &Relays,
    members: &[PublicKey],
) -> Result<(Vec<Option<Event>>, BTreeMap<RelayUrl, String>)> {
    let (told, silent) = relays.lists_of(members).await;
    let lists = change_json(&cfg.inbox_path.with_file_name("relay_lists.json"), |known: &mut Vec<Event>| {
        for list in told.into_iter().flatten() {
            let is_older = |other: &Event| other.pubkey == list.pubkey && other.created_at < list.created_at;
            known.retain(|other| !is_older(other));
            if !known.iter().any(|other| other.pubkey == list.pubkey) {
                known.push(list);
            }
        }
        members.iter().map(|member| known.iter().find(|list| list.pubkey == *member).cloned()).collect()
    })?;
    Ok((lists, silent))
}

/// Returns the reliable relays of ours on which `peer` has proved reachable for their published
/// kind 10050 list at `list_created_at`, or an empty set when unconfirmed, expired, or superseded
/// by a newer published list.
pub(crate) fn confirmed_fallback_relays(
    cfg: &CommsConfig,
    peer: &PublicKey,
    list_created_at: u64,
    now_s: u64,
) -> BTreeSet<RelayUrl> {
    let path = cfg.inbox_path.with_file_name("peer_reach.json");
    if !path.exists() {
        return BTreeSet::new();
    }
    let Ok(bytes) = std::fs::read(&path) else {
        return BTreeSet::new();
    };
    let Ok(map) = serde_json::from_slice::<BTreeMap<PublicKey, PeerReachEntry>>(&bytes) else {
        return BTreeSet::new();
    };
    let Some(entry) = map.get(peer) else {
        return BTreeSet::new();
    };
    if entry.list_created_at != list_created_at {
        return BTreeSet::new();
    }
    if entry.confirmed_at.is_some_and(|at| now_s.saturating_sub(at) <= COUNTS_FOR_S) {
        entry.relays.clone()
    } else {
        BTreeSet::new()
    }
}

/// Notes who of its receivers has got a message and who has missed it. Nobody gets the same text twice, so these people
/// no longer miss another message with it.
pub(crate) fn note(
    cfg: &CommsConfig,
    rumor: &UnsignedEvent,
    got: &[PublicKey],
    missed: Vec<PublicKey>,
    via_ours: BTreeMap<PublicKey, ViaOurs>,
) -> Result<()> {
    change(cfg, |all| {
        for other in all.iter_mut().filter(|other| other.rumor.content == rumor.content) {
            let is_another = other.rumor.id != rumor.id;
            other.by.retain(|member| !got.contains(member) && !(is_another && missed.contains(member)));
            other.via_ours.retain(|member, _| other.by.contains(member));
            if !is_another {
                for (member, via) in &via_ours {
                    if other.by.contains(member) && !via.relays.is_empty() {
                        other.via_ours.insert(*member, via.clone());
                    }
                }
            }
        }
        if !all.iter().any(|other| other.rumor.id == rumor.id) {
            let mut filtered_via = BTreeMap::new();
            for (member, via) in via_ours {
                if missed.contains(&member) && !via.relays.is_empty() {
                    filtered_via.insert(member, via);
                }
            }
            all.push(Missed { rumor: rumor.clone(), by: missed, via_ours: filtered_via });
        }
    })
    .map(drop)
}

/// Records a verified incoming message from `sender`, updating fallback-relay evidence when we have
/// pending `via_ours` deliveries for `sender` (messages whose recipient inbox relays were all dead
/// or lossy but which were accepted by our own reliable relays).
///
/// Confirmation requires either an explicit `e`-tag reply referencing a `via_ours` rumor or at
/// least [`FALLBACK_CONFIRM_ROUNDS`] distinct send-then-reply exchanges on the same published list
/// timestamp. Once confirmed, prior `via_ours` entries covered by the confirmed relays are pruned
/// from `missed.json`; entries where no reliable relay accepted the message are never pruned.
pub(crate) fn note_incoming(
    cfg: &CommsConfig,
    sender: &PublicKey,
    created_at_s: u64,
    thread_rumor_id: Option<&str>,
    now_s: u64,
) -> Result<()> {
    let pending: Vec<(u64, Option<String>, ViaOurs)> = missed(cfg)?
        .into_iter()
        .filter_map(|entry| {
            if !entry.by.contains(sender) {
                return None;
            }
            let rid = entry.rumor.id.map(|id| id.to_hex());
            let is_direct_match = thread_rumor_id.is_some() && rid.as_deref() == thread_rumor_id;
            if !is_direct_match && entry.rumor.created_at.as_secs() > created_at_s {
                return None;
            }
            let via = entry.via_ours.get(sender)?.clone();
            if via.relays.is_empty() {
                return None;
            }
            Some((entry.rumor.created_at.as_secs(), rid, via))
        })
        .collect();

    let reach_path = cfg.inbox_path.with_file_name("peer_reach.json");
    if pending.is_empty() {
        if !reach_path.exists() {
            return Ok(());
        }
        change_json(&reach_path, |map: &mut BTreeMap<PublicKey, PeerReachEntry>| {
            if let Some(entry) = map.get_mut(sender)
                && entry
                    .confirmed_at
                    .is_some_and(|at| now_s.saturating_sub(at) <= COUNTS_FOR_S)
            {
                entry.confirmed_at = Some(now_s);
            }
        })?;
        return Ok(());
    }

    let latest_list_ts = pending.iter().map(|(_, _, via)| via.list_created_at).max().unwrap_or(0);
    let for_list: Vec<&(u64, Option<String>, ViaOurs)> = pending
        .iter()
        .filter(|(_, _, via)| via.list_created_at == latest_list_ts)
        .collect();
    let matched_direct = thread_rumor_id.and_then(|tid| {
        for_list.iter().find(|(_, rid, _)| rid.as_deref() == Some(tid)).copied()
    });
    let direct_reply = matched_direct.is_some();
    let latest_send_s = for_list.iter().map(|(ts, _, _)| *ts).max().unwrap_or(0);

    let confirmed_relays: BTreeSet<RelayUrl> =
        change_json(&reach_path, |map: &mut BTreeMap<PublicKey, PeerReachEntry>| {
            let entry = map.entry(*sender).or_default();
            let expired = entry
                .confirmed_at
                .is_some_and(|at| now_s.saturating_sub(at) > COUNTS_FOR_S);
            let reset_base = entry.list_created_at != latest_list_ts || expired;
            let after_s = if reset_base { 0 } else { entry.last_counted_send_s };
            let mut batch_relays: BTreeSet<RelayUrl> = if let Some((_, _, via)) = matched_direct {
                via.relays.iter().cloned().collect()
            } else {
                let mut newer: Vec<&(u64, Option<String>, ViaOurs)> = for_list
                    .iter()
                    .copied()
                    .filter(|(ts, _, _)| *ts > after_s)
                    .collect();
                if newer.is_empty() {
                    newer = for_list.clone();
                }
                newer.sort_by_key(|(ts, _, _)| std::cmp::Reverse(*ts));
                let mut acc: BTreeSet<RelayUrl> = BTreeSet::new();
                for (_, _, via) in newer {
                    let set: BTreeSet<RelayUrl> = via.relays.iter().cloned().collect();
                    if acc.is_empty() {
                        acc = set;
                    } else {
                        let common: BTreeSet<RelayUrl> = acc.intersection(&set).cloned().collect();
                        if !common.is_empty() {
                            acc = common;
                        }
                    }
                }
                acc
            };
            if batch_relays.is_empty() {
                return BTreeSet::new();
            }
            if reset_base {
                *entry = PeerReachEntry {
                    list_created_at: latest_list_ts,
                    relays: std::mem::take(&mut batch_relays),
                    last_counted_send_s: 0,
                    rounds: 0,
                    confirmed_at: None,
                };
            } else if !entry.relays.is_empty() {
                let common: BTreeSet<RelayUrl> = entry.relays.intersection(&batch_relays).cloned().collect();
                if common.is_empty() {
                    *entry = PeerReachEntry {
                        list_created_at: latest_list_ts,
                        relays: std::mem::take(&mut batch_relays),
                        last_counted_send_s: 0,
                        rounds: 0,
                        confirmed_at: None,
                    };
                } else {
                    entry.relays = common;
                }
            } else {
                entry.relays = std::mem::take(&mut batch_relays);
            }
            if direct_reply {
                entry.rounds = entry.rounds.max(FALLBACK_CONFIRM_ROUNDS);
                entry.last_counted_send_s = entry.last_counted_send_s.max(latest_send_s);
                entry.confirmed_at = Some(now_s);
            } else if latest_send_s > entry.last_counted_send_s {
                entry.rounds = entry.rounds.saturating_add(1);
                entry.last_counted_send_s = latest_send_s;
                if entry.rounds >= FALLBACK_CONFIRM_ROUNDS {
                    entry.confirmed_at = Some(now_s);
                }
            } else if entry
                .confirmed_at
                .is_some_and(|at| now_s.saturating_sub(at) <= COUNTS_FOR_S)
            {
                entry.confirmed_at = Some(now_s);
            }
            if entry
                .confirmed_at
                .is_some_and(|at| now_s.saturating_sub(at) <= COUNTS_FOR_S)
            {
                entry.relays.clone()
            } else {
                BTreeSet::new()
            }
        })?;

    if !confirmed_relays.is_empty() {
        change(cfg, |all| {
            for entry in all.iter_mut() {
                let is_direct_match = thread_rumor_id.is_some()
                    && entry.rumor.id.map(|id| id.to_hex()).as_deref() == thread_rumor_id;
                if !is_direct_match && entry.rumor.created_at.as_secs() > created_at_s {
                    continue;
                }
                let covered = entry.via_ours.get(sender).is_some_and(|via| {
                    via.list_created_at == latest_list_ts
                        && confirmed_relays.iter().all(|r| via.relays.contains(r))
                });
                if covered {
                    entry.by.retain(|member| member != sender);
                    entry.via_ours.remove(sender);
                }
            }
        })?;
    }
    Ok(())
}

/// The messages of the last day that somebody has missed, from the oldest on.
pub(crate) fn missed(cfg: &CommsConfig) -> Result<Vec<Missed>> {
    change(cfg, |_| {})
}

fn change(cfg: &CommsConfig, change: impl FnOnce(&mut Vec<Missed>)) -> Result<Vec<Missed>> {
    let since = now_unix_secs() - COUNTS_FOR_S;
    change_json(&cfg.inbox_path.with_file_name("missed.json"), |all: &mut Vec<Missed>| {
        change(all);
        all.retain(|missed| !missed.by.is_empty() && missed.rumor.created_at.as_secs() >= since);
        all.clone()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nostr::prelude::{EventBuilder, FinalizeUnsignedEvent, Keys, Kind, Timestamp};

    #[test]
    fn a_message_is_missed_for_a_day_and_until_its_text_has_got_there() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = CommsConfig::default_in(dir.path(), None, Vec::new());
        let [us, bob, carol] = std::array::from_fn(|_| Keys::generate().public_key());
        let message = |text: &str, hours_ago: u64| {
            let written = Timestamp::from(now_unix_secs() - hours_ago * 3_600);
            let message = EventBuilder::new(Kind::PrivateDirectMessage, text).custom_created_at(written);
            let mut message = message.finalize_unsigned(us);
            message.ensure_id();
            message
        };
        let missed = || missed(&cfg).unwrap().into_iter().map(|missed| (missed.rumor, missed.by)).collect::<Vec<_>>();
        assert_eq!(missed(), []);

        let [old, first, other, second] =
            [("c", 25), ("a", 23), ("b", 2), ("a", 1)].map(|(text, hours_ago)| message(text, hours_ago));
        note(&cfg, &old, &[], vec![bob], BTreeMap::new()).unwrap();
        note(&cfg, &first, &[], vec![bob, carol], BTreeMap::new()).unwrap();
        note(&cfg, &other, &[], vec![bob], BTreeMap::new()).unwrap();
        note(&cfg, &other, &[], vec![bob], BTreeMap::new()).unwrap();
        assert_eq!(missed(), [(first.clone(), vec![bob, carol]), (other.clone(), vec![bob])]);
        // The same text goes to one of them in another message, and then gets there.
        note(&cfg, &second, &[], vec![bob], BTreeMap::new()).unwrap();
        assert_eq!(missed(), [(first.clone(), vec![carol]), (other.clone(), vec![bob]), (second.clone(), vec![bob])]);
        note(&cfg, &second, &[bob], Vec::new(), BTreeMap::new()).unwrap();
        assert_eq!(missed(), [(first.clone(), vec![carol]), (other.clone(), vec![bob])]);
        note(&cfg, &second, &[carol], Vec::new(), BTreeMap::new()).unwrap();
        assert_eq!(missed(), [(other, vec![bob])]);
    }

    #[test]
    fn fallback_relays_confirm_after_two_exchanges_or_direct_reply_and_reset_on_new_list() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = CommsConfig::default_in(dir.path(), None, Vec::new());
        let [us, peer] = std::array::from_fn(|_| Keys::generate().public_key());
        let our_relay = RelayUrl::parse("wss://relay.example.test").unwrap();
        let now = now_unix_secs();
        let list_ts = now - 3_600;
        let msg = |text: &str, at: u64| {
            let mut m = EventBuilder::new(Kind::PrivateDirectMessage, text)
                .custom_created_at(Timestamp::from(at))
                .finalize_unsigned(us);
            m.ensure_id();
            m
        };
        let via = || {
            BTreeMap::from([(
                peer,
                ViaOurs { relays: vec![our_relay.clone()], list_created_at: list_ts },
            )])
        };

        // Message 0: genuinely missed (no reliable relay accepted it).
        let m0 = msg("unaccepted", now - 300);
        note(&cfg, &m0, &[], vec![peer], BTreeMap::new()).unwrap();

        // Exchange 1: accepted by our_relay only, peer sends one non-threaded message -> not confirmed yet.
        let m1 = msg("first via ours", now - 200);
        note(&cfg, &m1, &[], vec![peer], BTreeMap::new()).unwrap();
        note(&cfg, &m1, &[], Vec::new(), via()).unwrap();
        note_incoming(&cfg, &peer, now - 180, None, now).unwrap();
        assert!(confirmed_fallback_relays(&cfg, &peer, list_ts, now).is_empty());
        assert_eq!(missed(&cfg).unwrap().len(), 2);

        // Exchange 2: another send via our_relay, peer replies again -> confirmed; m1 and m2 pruned, m0 stays.
        let m2 = msg("second via ours", now - 100);
        note(&cfg, &m2, &[], vec![peer], BTreeMap::new()).unwrap();
        note(&cfg, &m2, &[], Vec::new(), via()).unwrap();
        note_incoming(&cfg, &peer, now - 80, None, now).unwrap();
        assert_eq!(
            confirmed_fallback_relays(&cfg, &peer, list_ts, now),
            BTreeSet::from([our_relay.clone()])
        );
        let remaining = missed(&cfg).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].rumor.content, "unaccepted");

        // A newer published kind 10050 invalidates the fallback confirmation immediately.
        assert!(confirmed_fallback_relays(&cfg, &peer, list_ts + 10, now).is_empty());

        // Direct e-tag reply confirms in a single round for the new list timestamp.
        let m3 = msg("threaded via ours", now - 40);
        let m3_id = m3.id.unwrap().to_hex();
        let via_new = BTreeMap::from([(
            peer,
            ViaOurs { relays: vec![our_relay.clone()], list_created_at: list_ts + 10 },
        )]);
        note(&cfg, &m3, &[], vec![peer], BTreeMap::new()).unwrap();
        note(&cfg, &m3, &[], Vec::new(), via_new).unwrap();
        note_incoming(&cfg, &peer, now - 20, Some(&m3_id), now).unwrap();
        assert_eq!(
            confirmed_fallback_relays(&cfg, &peer, list_ts + 10, now),
            BTreeSet::from([our_relay])
        );
        assert_eq!(missed(&cfg).unwrap().len(), 1);
    }

    #[test]
    fn fallback_soundness_disjoint_sets_expiry_old_list_reply_and_clock_skew() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = CommsConfig::default_in(dir.path(), None, Vec::new());
        let [us, peer] = std::array::from_fn(|_| Keys::generate().public_key());
        let relay_a = RelayUrl::parse("wss://a.example.test").unwrap();
        let relay_b = RelayUrl::parse("wss://b.example.test").unwrap();
        let now = now_unix_secs();
        let list_ts = now - 3_600;
        let msg = |text: &str, at: u64| {
            let mut m = EventBuilder::new(Kind::PrivateDirectMessage, text)
                .custom_created_at(Timestamp::from(at))
                .finalize_unsigned(us);
            m.ensure_id();
            m
        };
        let via = |relays: Vec<RelayUrl>, ts: u64| {
            BTreeMap::from([(peer, ViaOurs { relays, list_created_at: ts })])
        };

        // 1. Disjoint relay sets across rounds must NOT confirm relay_a from a round on relay_b.
        let m1 = msg("round1-a", now - 300);
        note(&cfg, &m1, &[], vec![peer], via(vec![relay_a.clone()], list_ts)).unwrap();
        note_incoming(&cfg, &peer, now - 280, None, now).unwrap();
        assert!(confirmed_fallback_relays(&cfg, &peer, list_ts, now).is_empty());

        let m2 = msg("round2-b", now - 200);
        note(&cfg, &m2, &[], vec![peer], via(vec![relay_b.clone()], list_ts)).unwrap();
        note_incoming(&cfg, &peer, now - 180, None, now).unwrap();
        assert!(
            confirmed_fallback_relays(&cfg, &peer, list_ts, now).is_empty(),
            "disjoint relay sets across rounds must reset instead of confirming"
        );

        // A second round on relay_b confirms relay_b (and prunes only m2, not m1 on relay_a).
        let m3 = msg("round3-b", now - 150);
        note(&cfg, &m3, &[], vec![peer], via(vec![relay_b.clone()], list_ts)).unwrap();
        note_incoming(&cfg, &peer, now - 140, None, now).unwrap();
        assert_eq!(confirmed_fallback_relays(&cfg, &peer, list_ts, now), BTreeSet::from([relay_b.clone()]));
        let left: Vec<_> = missed(&cfg).unwrap().into_iter().map(|m| m.rumor.content).collect();
        assert_eq!(left, ["round1-a"]);

        // 2. Expired confirmation must NOT be resurrected by an unsolicited message.
        let far_future = now + COUNTS_FOR_S + 10;
        note_incoming(&cfg, &peer, far_future, None, far_future).unwrap();
        assert!(confirmed_fallback_relays(&cfg, &peer, list_ts, far_future).is_empty());

        // 3. An e-tag reply to an old list_ts message must NOT confirm a newer list_ts.
        let old_msg = msg("old-list", now - 100);
        let old_id = old_msg.id.unwrap().to_hex();
        let new_msg = msg("new-list", now - 90);
        let new_id = new_msg.id.unwrap().to_hex();
        note(&cfg, &old_msg, &[], vec![peer], via(vec![relay_a.clone()], list_ts + 50)).unwrap();
        note(&cfg, &new_msg, &[], vec![peer], via(vec![relay_b.clone()], list_ts + 100)).unwrap();
        note_incoming(&cfg, &peer, now - 80, Some(&old_id), now).unwrap();
        assert!(
            confirmed_fallback_relays(&cfg, &peer, list_ts + 100, now).is_empty(),
            "e-tag reply to old list_ts must not confirm newer list_ts"
        );

        // 4. Direct e-tag reply to the current list_ts still confirms even when peer clock is skewed behind ours.
        note_incoming(&cfg, &peer, now - 95, Some(&new_id), now).unwrap();
        assert_eq!(
            confirmed_fallback_relays(&cfg, &peer, list_ts + 100, now),
            BTreeSet::from([relay_b])
        );
        assert!(
            !missed(&cfg).unwrap().iter().any(|m| m.rumor.content == "new-list"),
            "direct e-tag match must be pruned despite peer clock skew"
        );
    }
}
