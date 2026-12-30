//! Legacy overview, skill and map enrichment used to run inline, even in an escape.
//! Keep it on an independent connection with bounded, best-effort requests.
use super::*;
use crate::daemon::{CharacterSheetTracker, EventSignals, extract_system_security, summarize_scan_signatures};
use gmind_client::Client;

pub(crate) fn observe_skills_sheet(
    tracker: &mut CharacterSheetTracker,
    signals: &EventSignals,
    sheet: &Value,
    log: &LogSink,
) {
    signals.set_ascend_offered(sheet["ascend_offered"] == true);
    for event in tracker.observe(sheet) {
        log.write("decision", "skills_event", event);
    }
}

pub(crate) enum Look {
    Overview,
    Skills,
    Nest(Value),
    Respawn,
    Scan,
    Gate(Value),
}

impl LogSink {
    pub(crate) fn last_position(&self) -> (Option<[f64; 3]>, Option<u64>) {
        self.source.position.try_lock().ok().map(|p| *p).unwrap_or_default()
    }

    pub(crate) fn look(&self, look: Look) {
        if let Look::Gate(gate) = &look {
            // Preserve the transition even if enrichment is unavailable or the session ends now.
            self.write("decision", "gate_jump", gate.clone());
        }
        if let Ok(slot) = self.source.passive.try_lock()
            && let Some(sender) = slot.as_ref()
            && sender.try_send(look).is_ok()
        {
            return;
        }
        self.source.skipped_looks.fetch_add(1, Ordering::Relaxed);
    }

    /// The caller aborts the task before giving up this game session.
    pub fn observe_beside(
        &self,
        client: &Client,
        signals: Arc<EventSignals>,
    ) -> tokio::task::JoinHandle<()> {
        let (send, mut requests) = mpsc::channel(16);
        if let Ok(mut slot) = self.source.passive.try_lock() {
            *slot = Some(send);
        }
        let open = client.observer();
        let log = self.clone();
        tokio::spawn(async move {
            let Ok(mut client) = open.await else { return };
            let mut tracker = CharacterSheetTracker::default();
            while let Some(look) = requests.recv().await {
                let (name, args) = match &look {
                    Look::Overview => ("list_overview", json!({})),
                    Look::Skills => ("get_character_sheet", json!({})),
                    Look::Nest(module_id) => ("list_nest", json!({"module_id": module_id})),
                    Look::Respawn => ("get_respawn_state", json!({})),
                    Look::Scan => ("list_signatures", json!({})),
                    Look::Gate(_) => ("get_map_info", json!({"system":""})),
                };
                let sent = Instant::now();
                let reply = client.call(name, args.clone()).await;
                log.write_poll(name, &args, &reply, sent.elapsed());
                match look {
                    Look::Overview | Look::Nest(_) | Look::Respawn => {}
                    Look::Skills => {
                        if let Ok(sheet) = reply {
                            observe_skills_sheet(&mut tracker, &signals, &sheet, &log);
                        }
                    }
                    Look::Scan => {
                        if let Ok(scan) = reply {
                            log.write("decision", "scan_event", summarize_scan_signatures(&scan));
                        }
                    }
                    Look::Gate(mut gate) => {
                        let (name, security, status) =
                            reply.as_ref().ok().map(extract_system_security).unwrap_or_default();
                        gate["dest_system_name"] = json!(name);
                        gate["dest_security"] = json!(security);
                        gate["dest_status"] = json!(status);
                        log.write("decision", "gate_info", gate);
                    }
                }
            }
        })
    }
}
