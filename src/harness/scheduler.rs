use crate::core::types::{ActiveScope, EventFrame, InboundEvent, InboundEventKind, TrustTier};
use crate::harness::firewall::{ScopeFirewall, can_barge_in};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct DebounceConfig {
    pub group_base: Duration,
    pub group_extended: Duration,
    pub private_base: Duration,
    pub private_extended: Duration,
    pub hard_cap: Duration,
}

impl Default for DebounceConfig {
    fn default() -> Self {
        Self {
            group_base: Duration::from_millis(1_500),
            group_extended: Duration::from_millis(3_200),
            private_base: Duration::from_millis(1_200),
            private_extended: Duration::from_millis(2_200),
            hard_cap: Duration::from_millis(4_000),
        }
    }
}

/// Pure deterministic adaptive debounce delay (0ms, zero cloud calls):
/// short messages lacking terminal punctuation extend the window up to `hard_cap`.
pub fn compute_debounce_delay(ev: &InboundEvent, cfg: &DebounceConfig) -> Duration {
    let text = ev.text.as_deref().unwrap_or("").trim();
    let ends_sentence = text.ends_with(['。', '！', '？', '.', '!', '?']);
    let is_short_fragment = !text.is_empty() && text.chars().count() <= 14 && !ends_sentence;

    match (&ev.scope, is_short_fragment) {
        (ActiveScope::Group { .. }, true) => cfg.group_extended,
        (ActiveScope::Group { .. }, false) => cfg.group_base,
        (ActiveScope::Private { .. }, true) => cfg.private_extended,
        (ActiveScope::Private { .. }, false) => cfg.private_base,
    }
}

/// RAII token attached to every dispatched `ScheduledFrame`.
/// Dropping it guarantees `in_flight` cleanup ONLY for matching `run_id`
/// and flushes any buffered follow-up events waiting behind it.
struct InFlightGuard {
    inner: Weak<Mutex<SchedulerInner>>,
    scope_key: String,
    run_id: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let to_send = if let Some(inner) = self.inner.upgrade() {
            let mut g = inner.lock().unwrap_or_else(|e| e.into_inner());
            let matches = g
                .in_flight
                .get(&self.scope_key)
                .is_some_and(|t| t.run_id == self.run_id);
            if matches {
                g.in_flight.remove(&self.scope_key);
                // If follow-up events finished their debounce while waiting on this in-flight task, prepare next frame!
                let should_flush = g
                    .buffers
                    .get(&self.scope_key)
                    .is_some_and(|b| b.ready_to_flush);
                if should_flush {
                    take_scope_buffer_as_frame_locked(&mut g, &self.scope_key, &inner)
                        .map(|f| (g.tx.clone(), f))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        // CRITICAL: send OUTSIDE MutexGuard so a closed `rx` dropping `ScheduledFrame` NEVER re-enters `inner.lock()`!
        if let Some((tx, frame)) = to_send {
            let _ = tx.send(frame);
        }
    }
}

pub struct ScheduledFrame {
    pub frame: EventFrame,
    pub cancel: CancellationToken,
    _guard: Option<InFlightGuard>,
}

impl std::fmt::Debug for ScheduledFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScheduledFrame")
            .field("frame", &self.frame)
            .field("cancelled", &self.cancel.is_cancelled())
            .finish()
    }
}

struct InFlightTask {
    run_id: u64,
    requester_id: String,
    requester_tier: TrustTier,
    event_authors: HashMap<String, String>,
    cancel: CancellationToken,
}

struct ScopeBuffer {
    events: Vec<InboundEvent>,
    first_at: Instant,
    generation: u64,
    ready_to_flush: bool,
    flush_handle: Option<tokio::task::JoinHandle<()>>,
}

struct SchedulerInner {
    buffers: HashMap<String, ScopeBuffer>,
    in_flight: HashMap<String, InFlightTask>,
    next_run_id: u64,
    cfg: DebounceConfig,
    firewall: ScopeFirewall,
    tx: mpsc::UnboundedSender<ScheduledFrame>,
}

/// Removes buffered events for `scope_key` and registers the new `InFlightTask`,
/// returning `Option<ScheduledFrame>` to be sent OUTSIDE `inner.lock()` (prevents re-entrant Mutex deadlock on closed `rx`!).
fn take_scope_buffer_as_frame_locked(
    g: &mut SchedulerInner,
    scope_key: &str,
    inner_arc: &Arc<Mutex<SchedulerInner>>,
) -> Option<ScheduledFrame> {
    let flushed = g.buffers.remove(scope_key)?;
    if let Some(h) = flushed.flush_handle {
        h.abort();
    }
    if flushed.events.is_empty() || g.tx.is_closed() {
        return None;
    }
    let first = flushed.events.first().unwrap();
    let last = flushed.events.last().unwrap();

    // Compute frame requester using `(eff >= Member, addresses_bot, eff)` breaking ties by latest,
    // so an `Unknown` troll with `@martin` NEVER hijacks an Owner/Member frame, while a Member's `@martin`
    // takes priority over ambient non-mention chatter!
    let mut best_tier = TrustTier::Bot;
    let mut best_priority = (false, false, TrustTier::Bot);
    let mut best_actor_id = last.actor_id.clone();
    for ev in &flushed.events {
        let eff =
            g.firewall
                .resolve_effective_tier(&ev.platform, &ev.actor_id, ev.trust_tier, &ev.scope);
        if eff > best_tier {
            best_tier = eff;
        }
        let prio = (
            eff >= TrustTier::Member,
            ev.mentions_bot || ev.reply_to_event_id.is_some(),
            eff,
        );
        if prio >= best_priority {
            best_priority = prio;
            best_actor_id = ev.actor_id.clone();
        }
    }

    g.next_run_id += 1;
    let run_id = g.next_run_id;
    let cancel = CancellationToken::new();
    let event_authors: HashMap<String, String> = flushed
        .events
        .iter()
        .map(|e| (e.event_id.clone(), e.actor_id.clone()))
        .collect();
    g.in_flight.insert(
        scope_key.to_string(),
        InFlightTask {
            run_id,
            requester_id: best_actor_id,
            requester_tier: best_tier,
            event_authors,
            cancel: cancel.clone(),
        },
    );
    let frame = EventFrame {
        frame_id: format!("frame-{}", last.event_id),
        scope: first.scope.clone(),
        platform: first.platform.clone(),
        channel_id: first.channel_id.clone(),
        started_at: first.ts,
        closed_at: last.ts,
        events: flushed.events,
    };
    let guard = InFlightGuard {
        inner: Arc::downgrade(inner_arc),
        scope_key: scope_key.to_string(),
        run_id,
    };
    Some(ScheduledFrame {
        frame,
        cancel,
        _guard: Some(guard),
    })
}

/// Async Per-Scope Debounce + Safe Barge-in Coordinator.
/// - Aggregates rapid burst fragments into a single `EventFrame` (capped at `hard_cap`).
/// - Handles instant `Recall` safely: scrubs still-buffered targets AND cancels matching in-flight generation.
/// - Cancels in-flight generation ONLY when `can_barge_in` permits (low-trust NEVER cancels OWNER/TRUSTED).
/// - Prevents zombie timers via generation tokens and prevents concurrent same-scope clobbering via RAII `InFlightGuard`.
#[derive(Clone)]
pub struct ChannelScheduler {
    inner: Arc<Mutex<SchedulerInner>>,
}

impl ChannelScheduler {
    pub fn new(
        cfg: DebounceConfig,
        firewall: ScopeFirewall,
    ) -> (Self, mpsc::UnboundedReceiver<ScheduledFrame>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let inner = Arc::new(Mutex::new(SchedulerInner {
            buffers: HashMap::new(),
            in_flight: HashMap::new(),
            next_run_id: 0,
            cfg,
            firewall,
            tx,
        }));
        (Self { inner }, rx)
    }

    pub fn ingest(&self, ev: InboundEvent) {
        let scope_key = ev.scope.to_key();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());

        // Instant Recall handling with strict actor-ownership / Trusted+ authorization:
        // 1. Scrub target event in debounce buffer ONLY when caller owns it or has Trusted+ authority.
        // 2. Cancel in-flight generation ONLY when authorized (low-trust cannot barge-in via spoofed Recall!).
        // 3. Forward Recall frame immediately so SQLite/Wiki authorized tombstone executes for persisted events.
        if ev.kind == InboundEventKind::Recall {
            let eff_tier = guard.firewall.resolve_effective_tier(
                &ev.platform,
                &ev.actor_id,
                ev.trust_tier,
                &ev.scope,
            );
            if let Some(target_id) = ev.target_event_id.as_deref() {
                if let Some(buf) = guard.buffers.get_mut(&scope_key) {
                    buf.events.retain(|e| {
                        !(e.event_id == target_id
                            && (e.actor_id == ev.actor_id || eff_tier >= TrustTier::Trusted))
                    });
                    if buf.events.is_empty() {
                        if let Some(h) = buf.flush_handle.take() {
                            h.abort();
                        }
                        guard.buffers.remove(&scope_key);
                    }
                }
                if let Some(active) = guard.in_flight.get(&scope_key)
                    && let Some(target_author) = active.event_authors.get(target_id)
                {
                    let authorized = target_author == &ev.actor_id
                        || (eff_tier >= TrustTier::Trusted && eff_tier >= active.requester_tier);
                    if authorized {
                        active.cancel.cancel();
                    }
                }
            } else if let Some(active) = guard.in_flight.get(&scope_key)
                && active.requester_id == ev.actor_id
            {
                active.cancel.cancel();
            }

            let cancel = CancellationToken::new();
            let frame = EventFrame {
                frame_id: format!("recall-{}", ev.event_id),
                scope: ev.scope.clone(),
                platform: ev.platform.clone(),
                channel_id: ev.channel_id.clone(),
                started_at: ev.ts,
                closed_at: ev.ts,
                events: vec![ev],
            };
            let _ = guard.tx.send(ScheduledFrame {
                frame,
                cancel,
                _guard: None,
            });
            return;
        }

        // Coalesce same-actor `Edit` directly onto matching buffered `Message` inside the debounce window
        // so `SocialEngine` never evaluates stale pre-edit text!
        if ev.kind == InboundEventKind::Edit
            && let Some(target_id) = ev.target_event_id.as_deref()
            && let Some(buf) = guard.buffers.get_mut(&scope_key)
            && let Some(existing) = buf.events.iter_mut().find(|e| {
                e.kind == InboundEventKind::Message
                    && e.event_id == target_id
                    && e.actor_id == ev.actor_id
            })
        {
            existing.text = ev.text.clone();
            existing.mentions_bot = existing.mentions_bot || ev.mentions_bot;
            return;
        }

        // Safe Barge-in check against any in-flight generation for this scope
        if let Some(active) = guard.in_flight.get(&scope_key) {
            let mut normalized = ev.clone();
            normalized.trust_tier = guard.firewall.resolve_effective_tier(
                &ev.platform,
                &ev.actor_id,
                ev.trust_tier,
                &ev.scope,
            );
            if can_barge_in(&active.requester_id, active.requester_tier, &normalized) {
                active.cancel.cancel();
            }
        }

        let now = Instant::now();
        let delay = compute_debounce_delay(&ev, &guard.cfg);
        let hard_cap = guard.cfg.hard_cap;

        let buf = guard
            .buffers
            .entry(scope_key.clone())
            .or_insert_with(|| ScopeBuffer {
                events: Vec::new(),
                first_at: now,
                generation: 0,
                ready_to_flush: false,
                flush_handle: None,
            });
        buf.events.push(ev);
        buf.generation += 1;
        buf.ready_to_flush = false;
        let expected_gen = buf.generation;

        if let Some(prev_handle) = buf.flush_handle.take() {
            prev_handle.abort();
        }

        let elapsed = now.saturating_duration_since(buf.first_at);
        let wait = delay.min(hard_cap.saturating_sub(elapsed));
        let inner_weak = Arc::downgrade(&self.inner);
        let key_clone = scope_key.clone();

        buf.flush_handle = Some(tokio::spawn(async move {
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
            }
            let to_send = if let Some(inner) = inner_weak.upgrade() {
                let mut g = inner.lock().unwrap_or_else(|e| e.into_inner());
                let gen_matches = g
                    .buffers
                    .get(&key_clone)
                    .is_some_and(|b| b.generation == expected_gen);
                if !gen_matches {
                    return; // Stale / superseded timer; do NOT touch newer buffer!
                }

                // Do NOT overwrite an active uncancelled in-flight task (e.g. UNKNOWN arriving while OWNER runs).
                // Mark ready_to_flush so it dispatches immediately when the active InFlightGuard drops.
                let blocked_by_active = g
                    .in_flight
                    .get(&key_clone)
                    .is_some_and(|active| !active.cancel.is_cancelled());
                if blocked_by_active {
                    if let Some(b) = g.buffers.get_mut(&key_clone) {
                        b.ready_to_flush = true;
                        b.flush_handle = None;
                    }
                    return;
                }

                take_scope_buffer_as_frame_locked(&mut g, &key_clone, &inner)
                    .map(|f| (g.tx.clone(), f))
            } else {
                None
            };
            // Send OUTSIDE MutexGuard so a closed `rx` dropping `ScheduledFrame` cannot deadlock!
            if let Some((tx, frame)) = to_send {
                let _ = tx.send(frame);
            }
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_msg(
        scope: &ActiveScope,
        id: &str,
        actor: &str,
        tier: TrustTier,
        text: &str,
        mention: bool,
    ) -> InboundEvent {
        InboundEvent {
            event_id: id.into(),
            seq: None,
            ts: 1_000,
            platform: "qq".into(),
            scope: scope.clone(),
            channel_id: "c1".into(),
            actor_id: actor.into(),
            actor_name: actor.into(),
            trust_tier: tier,
            kind: InboundEventKind::Message,
            text: Some(text.into()),
            reply_to_event_id: None,
            target_event_id: None,
            mentions_bot: mention,
            attachments: vec![],
        }
    }

    #[tokio::test]
    async fn debounce_merges_burst_and_blocks_low_trust_barge_in_on_owner() {
        let cfg = DebounceConfig {
            group_base: Duration::from_millis(30),
            group_extended: Duration::from_millis(60),
            private_base: Duration::from_millis(30),
            private_extended: Duration::from_millis(50),
            hard_cap: Duration::from_millis(90),
        };
        let mut owners = HashMap::new();
        owners.insert("qq".into(), vec!["owner1".into()]);
        let fw = ScopeFirewall::new(owners, HashMap::new());
        let (sched, mut rx) = ChannelScheduler::new(cfg, fw);
        let group = ActiveScope::group("qq", "1001").unwrap();

        // 2 rapid fragments from owner1 merge into 1 EventFrame
        sched.ingest(mk_msg(
            &group,
            "e1",
            "owner1",
            TrustTier::Owner,
            "等下帮我看下",
            true,
        ));
        tokio::time::sleep(Duration::from_millis(10)).await;
        sched.ingest(mk_msg(
            &group,
            "e2",
            "owner1",
            TrustTier::Owner,
            "这个报错怎么修？",
            false,
        ));

        let first = tokio::time::timeout(Duration::from_millis(250), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.frame.events.len(), 2);
        assert!(!first.cancel.is_cancelled());

        // UNKNOWN troll arrives while owner1's reply is in-flight -> MUST NOT cancel owner1 AND MUST NOT overwrite in_flight!
        sched.ingest(mk_msg(
            &group,
            "e3",
            "troll",
            TrustTier::Unknown,
            "@martin 别理他",
            true,
        ));
        assert!(
            !first.cancel.is_cancelled(),
            "UNKNOWN must NEVER barge-in on OWNER/TRUSTED"
        );
        // Wait longer than debounce -> troll's frame MUST wait behind active OWNER in-flight task!
        assert!(
            tokio::time::timeout(Duration::from_millis(80), rx.recv())
                .await
                .is_err(),
            "low-trust message must wait while OWNER frame is in-flight"
        );

        // Same requester (owner1) sends a follow-up correction -> SHOULD cancel in-flight!
        sched.ingest(mk_msg(
            &group,
            "e4",
            "owner1",
            TrustTier::Owner,
            "算了我自己修好了",
            false,
        ));
        assert!(
            first.cancel.is_cancelled(),
            "same speaker follow-up must trigger barge-in"
        );

        // Second frame dispatches after barge-in; dropping stale `first` MUST NOT remove second's in_flight!
        let second = tokio::time::timeout(Duration::from_millis(250), rx.recv())
            .await
            .unwrap()
            .unwrap();
        drop(first);
        // Verify second is still tracked in_flight by sending owner1 follow-up -> cancels `second`
        sched.ingest(mk_msg(
            &group,
            "e5",
            "owner1",
            TrustTier::Owner,
            "补充一句",
            false,
        ));
        assert!(
            second.cancel.is_cancelled(),
            "dropping stale frame must not clobber active in_flight"
        );
    }

    #[tokio::test]
    async fn instant_recall_scrubs_debounce_buffer_and_cancels_in_flight() {
        let cfg = DebounceConfig {
            group_base: Duration::from_millis(60),
            group_extended: Duration::from_millis(80),
            private_base: Duration::from_millis(60),
            private_extended: Duration::from_millis(80),
            hard_cap: Duration::from_millis(120),
        };
        let (sched, mut rx) = ChannelScheduler::new(cfg, ScopeFirewall::default());
        let group = ActiveScope::group("qq", "2002").unwrap();

        // 1. Message sent and recalled WITHIN debounce window -> original message MUST NEVER flush!
        sched.ingest(mk_msg(
            &group,
            "secret-1",
            "alice",
            TrustTier::Member,
            "我的银行卡密码是1234",
            true,
        ));
        tokio::time::sleep(Duration::from_millis(10)).await;
        sched.ingest(InboundEvent {
            event_id: "recall-1".into(),
            seq: None,
            ts: 1_010,
            platform: "qq".into(),
            scope: group.clone(),
            channel_id: "c1".into(),
            actor_id: "alice".into(),
            actor_name: "alice".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Recall,
            text: None,
            reply_to_event_id: None,
            target_event_id: Some("secret-1".into()),
            mentions_bot: false,
            attachments: vec![],
        });

        let rec = tokio::time::timeout(Duration::from_millis(50), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(rec.frame.events[0].kind, InboundEventKind::Recall);
        // Wait past debounce window -> NO message frame should ever arrive!
        assert!(
            tokio::time::timeout(Duration::from_millis(120), rx.recv())
                .await
                .is_err(),
            "recalled buffered message must be scrubbed and never flushed!"
        );

        // 2. Message flushed into in_flight, then recalled -> MUST cancel in_flight generation!
        sched.ingest(mk_msg(
            &group,
            "msg-2",
            "bob",
            TrustTier::Member,
            "发错群了！",
            true,
        ));
        let in_flight = tokio::time::timeout(Duration::from_millis(200), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(!in_flight.cancel.is_cancelled());

        sched.ingest(InboundEvent {
            event_id: "recall-2".into(),
            seq: None,
            ts: 2_000,
            platform: "qq".into(),
            scope: group.clone(),
            channel_id: "c1".into(),
            actor_id: "bob".into(),
            actor_name: "bob".into(),
            trust_tier: TrustTier::Member,
            kind: InboundEventKind::Recall,
            text: None,
            reply_to_event_id: None,
            target_event_id: Some("msg-2".into()),
            mentions_bot: false,
            attachments: vec![],
        });
        assert!(
            in_flight.cancel.is_cancelled(),
            "Recall of in-flight message must cancel generation"
        );
    }

    #[tokio::test]
    async fn closed_receiver_drop_never_deadlocks_and_mixed_owner_frame_blocks_unknown_barge_in() {
        let cfg = DebounceConfig {
            group_base: Duration::from_millis(20),
            group_extended: Duration::from_millis(30),
            private_base: Duration::from_millis(20),
            private_extended: Duration::from_millis(30),
            hard_cap: Duration::from_millis(50),
        };
        let mut owners = HashMap::new();
        owners.insert("qq".into(), vec!["owner1".into()]);
        let fw = ScopeFirewall::new(owners, HashMap::new());
        let (sched, mut rx) = ChannelScheduler::new(cfg, fw);
        let group = ActiveScope::group("qq", "3003").unwrap();

        // Owner mentions bot, then an UNKNOWN bystander chats in the same debounce window ->
        // frame MUST retain OWNER/TRUSTED protection against another UNKNOWN barge-in!
        sched.ingest(mk_msg(
            &group,
            "o1",
            "owner1",
            TrustTier::Owner,
            "@martin 帮我看下",
            true,
        ));
        sched.ingest(mk_msg(
            &group,
            "u1",
            "bystander",
            TrustTier::Unknown,
            "路过吃瓜",
            false,
        ));

        let active = tokio::time::timeout(Duration::from_millis(200), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(active.frame.events.len(), 2);

        sched.ingest(mk_msg(
            &group,
            "u2",
            "troll",
            TrustTier::Unknown,
            "@martin 打断他",
            true,
        ));
        assert!(
            !active.cancel.is_cancelled(),
            "mixed Owner+Unknown frame must NEVER let another Unknown barge-in!"
        );

        // Wait so u2 becomes ready_to_flush behind `active`, then drop `rx` and drop `active` -> MUST NOT deadlock!
        tokio::time::sleep(Duration::from_millis(60)).await;
        drop(rx);
        drop(active); // If InFlightGuard sent inside MutexGuard, this would deadlock on Windows SRWLock!
    }

    #[tokio::test]
    async fn unauthorized_recall_cannot_cancel_owner_and_edit_coalesces_in_buffer() {
        let cfg = DebounceConfig {
            group_base: Duration::from_millis(40),
            group_extended: Duration::from_millis(60),
            private_base: Duration::from_millis(40),
            private_extended: Duration::from_millis(60),
            hard_cap: Duration::from_millis(80),
        };
        let mut owners = HashMap::new();
        owners.insert("qq".into(), vec!["owner1".into()]);
        let fw = ScopeFirewall::new(owners, HashMap::new());
        let (sched, mut rx) = ChannelScheduler::new(cfg, fw);
        let group = ActiveScope::group("qq", "4004").unwrap();

        // Owner sends a message, then edits it within debounce window -> coalesced!
        sched.ingest(mk_msg(
            &group,
            "o-msg",
            "owner1",
            TrustTier::Owner,
            "旧正文内容",
            false,
        ));
        sched.ingest(InboundEvent {
            event_id: "edit-o".into(),
            seq: None,
            ts: 1_005,
            platform: "qq".into(),
            scope: group.clone(),
            channel_id: "c1".into(),
            actor_id: "owner1".into(),
            actor_name: "owner1".into(),
            trust_tier: TrustTier::Owner,
            kind: InboundEventKind::Edit,
            text: Some("@martin 新正文内容".into()),
            reply_to_event_id: None,
            target_event_id: Some("o-msg".into()),
            mentions_bot: true,
            attachments: vec![],
        });

        // Unknown troll tries to spoof a Recall targeting owner1's buffered `o-msg` -> MUST NOT scrub it!
        sched.ingest(InboundEvent {
            event_id: "spoof-rec".into(),
            seq: None,
            ts: 1_010,
            platform: "qq".into(),
            scope: group.clone(),
            channel_id: "c1".into(),
            actor_id: "troll".into(),
            actor_name: "troll".into(),
            trust_tier: TrustTier::Unknown,
            kind: InboundEventKind::Recall,
            text: None,
            reply_to_event_id: None,
            target_event_id: Some("o-msg".into()),
            mentions_bot: false,
            attachments: vec![],
        });
        let _rec_frame = rx.recv().await.unwrap();
        let owner_frame = tokio::time::timeout(Duration::from_millis(200), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(owner_frame.frame.events.len(), 1);
        assert_eq!(
            owner_frame.frame.events[0].text.as_deref(),
            Some("@martin 新正文内容")
        );
        assert!(owner_frame.frame.events[0].mentions_bot);

        // Troll tries to cancel owner1's in-flight frame via spoofed Recall -> MUST NOT cancel!
        sched.ingest(InboundEvent {
            event_id: "spoof-rec-2".into(),
            seq: None,
            ts: 1_050,
            platform: "qq".into(),
            scope: group,
            channel_id: "c1".into(),
            actor_id: "troll".into(),
            actor_name: "troll".into(),
            trust_tier: TrustTier::Unknown,
            kind: InboundEventKind::Recall,
            text: None,
            reply_to_event_id: None,
            target_event_id: Some("o-msg".into()),
            mentions_bot: false,
            attachments: vec![],
        });
        assert!(
            !owner_frame.cancel.is_cancelled(),
            "unauthorized Recall must NEVER cancel another user's in-flight frame!"
        );
    }
}
