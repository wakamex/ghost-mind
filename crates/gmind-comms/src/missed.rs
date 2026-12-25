//! What helps a message on when a relay does not answer: where each member looks for messages, as relays told it before,
//! and who has missed which message.

use crate::Relays;
use crate::config::{CommsConfig, now_unix_secs};
use crate::envelope::change_json;
use anyhow::Result;
use nostr::prelude::{Event, PublicKey, RelayUrl, UnsignedEvent};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How long after it was written a message still goes to those who missed it.
const COUNTS_FOR_S: u64 = 86_400;

/// A message, and those of its receivers who have not got it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Missed {
    pub rumor: UnsignedEvent,
    pub by: Vec<PublicKey>,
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

/// Notes who of its receivers has got a message and who has missed it. Nobody gets the same text twice, so these people
/// no longer miss another message with it.
pub(crate) fn note(cfg: &CommsConfig, rumor: &UnsignedEvent, got: &[PublicKey], missed: Vec<PublicKey>) -> Result<()> {
    change(cfg, |all| {
        for other in all.iter_mut().filter(|other| other.rumor.content == rumor.content) {
            let is_another = other.rumor.id != rumor.id;
            other.by.retain(|member| !got.contains(member) && !(is_another && missed.contains(member)));
        }
        if !all.iter().any(|other| other.rumor.id == rumor.id) {
            all.push(Missed { rumor: rumor.clone(), by: missed });
        }
    })
    .map(drop)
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
        note(&cfg, &old, &[], vec![bob]).unwrap();
        note(&cfg, &first, &[], vec![bob, carol]).unwrap();
        note(&cfg, &other, &[], vec![bob]).unwrap();
        note(&cfg, &other, &[], vec![bob]).unwrap();
        assert_eq!(missed(), [(first.clone(), vec![bob, carol]), (other.clone(), vec![bob])]);
        // The same text goes to one of them in another message, and then gets there.
        note(&cfg, &second, &[], vec![bob]).unwrap();
        assert_eq!(missed(), [(first.clone(), vec![carol]), (other.clone(), vec![bob]), (second.clone(), vec![bob])]);
        note(&cfg, &second, &[bob], Vec::new()).unwrap();
        assert_eq!(missed(), [(first.clone(), vec![carol]), (other.clone(), vec![bob])]);
        note(&cfg, &second, &[carol], Vec::new()).unwrap();
        assert_eq!(missed(), [(other, vec![bob])]);
    }
}
