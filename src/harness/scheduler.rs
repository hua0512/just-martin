use crate::core::types::{ActiveScope, EventFrame, InboundEvent, InboundEventKind, TrustTier};
use crate::harness::firewall::{ScopeFirewall, can_barge_in};
use crate::memory::store::strip_mentions;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct DebounceConfig {
    /// A message meant for the bot that already says something (DM, `@bot`, reply to the bot).
    /// Kept short: if the speaker keeps typing, barge-in restarts the turn with the full text.
    pub addressed: Duration,
    pub group_base: Duration,
    pub group_extended: Duration,
    pub private_base: Duration,
    pub private_extended: Duration,
    pub hard_cap: Duration,
}

impl Default for DebounceConfig {
    fn default() -> Self {
        Self {
            addressed: Duration::from_millis(400),
            group_base: Duration::from_millis(1_500),
            group_extended: Duration::from_millis(3_200),
            private_base: Duration::from_millis(1_200),
            private_extended: Duration::from_millis(2_200),
            hard_cap: Duration::from_millis(4_000),
        }
    }
}

/// What the sender of a new event already has waiting in the same chat.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BurstState {
    /// The sender has an unanswered message waiting, so this one continues a burst.
    pub mid_burst: bool,
    /// One of those waiting messages was addressed to the bot.
    pub addressed: bool,
}

impl BurstState {
    fn of<'a>(actor_id: &str, waiting: impl Iterator<Item = &'a InboundEvent>) -> Self {
        waiting
            .filter(|e| e.kind == InboundEventKind::Message && e.actor_id == actor_id)
            .fold(Self::default(), |acc, e| Self {
                mid_burst: true,
                addressed: acc.addressed || e.mentions_bot,
            })
    }
}

/// Tells a bare `@bot` (or `@bot,`) from a message that says something.
fn has_words_besides_mentions(text: &str) -> bool {
    strip_mentions(text)
        .chars()
        .any(|c| !c.is_whitespace() && !matches!(c, ',' | '，' | ':' | '：'))
}

/// `true` when the bot is being spoken to and there is already something to answer.
fn is_addressed_with_text(ev: &InboundEvent, burst: BurstState) -> bool {
    let is_batch = ev.media_group_id.is_some() || ev.is_forwarded();
    let addressed = ev.scope.is_private() || ev.mentions_bot || burst.addressed;
    addressed && !is_batch && has_words_besides_mentions(ev.text.as_deref().unwrap_or(""))
}

/// Pure deterministic debounce delay (0ms, zero cloud calls).
///
/// - Addressed messages with text go out after `addressed`.
/// - A bare `@bot`, an album or a forwarded batch waits for the rest (`*_extended`).
/// - Group chatter waits `group_base`, and `group_extended` only for a short unfinished fragment
///   from a speaker who is already mid-burst.
pub fn compute_debounce_delay(
    ev: &InboundEvent,
    burst: BurstState,
    cfg: &DebounceConfig,
) -> Duration {
    if is_addressed_with_text(ev, burst) {
        return cfg.addressed;
    }
    let text = ev.text.as_deref().unwrap_or("").trim();
    let ends_sentence = text.ends_with(['。', '！', '？', '.', '!', '?']);
    let is_short_fragment = !text.is_empty() && text.chars().count() <= 14 && !ends_sentence;
    let is_batch = ev.media_group_id.is_some() || ev.is_forwarded();
    let is_bare_call = (ev.mentions_bot || ev.scope.is_private()) && is_short_fragment;
    let needs_coalesce = is_batch || is_bare_call || (is_short_fragment && burst.mid_burst);

    match (&ev.scope, needs_coalesce) {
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

impl ScheduledFrame {
    /// A frame carrying only `Recall` events. It does no model work and exists to erase data,
    /// so it must never wait behind ordinary frames.
    pub fn is_recall_only(&self) -> bool {
        !self.frame.events.is_empty()
            && self
                .frame
                .events
                .iter()
                .all(|e| e.kind == InboundEventKind::Recall)
    }

    /// Atomically claims the right to deliver this frame's reply; call it immediately before
    /// handing the reply to the adapter and skip delivery when it returns `false`.
    ///
    /// A barge-in and a delivery race for the same frame, and exactly one may win. If the
    /// barge-in already won, the frame's events were carried into the next frame and replying
    /// here would answer them twice. Once this returns `true`, later barge-ins no longer cancel
    /// or carry this frame; the follow-up simply becomes the next turn.
    pub fn try_begin_delivery(&self) -> bool {
        let Some(guard) = &self._guard else {
            return !self.cancel.is_cancelled();
        };
        let Some(inner) = guard.inner.upgrade() else {
            return !self.cancel.is_cancelled();
        };
        let mut g = inner.lock().unwrap_or_else(|e| e.into_inner());
        match g.in_flight.get_mut(&guard.scope_key) {
            Some(task) if task.run_id == guard.run_id && !task.cancel.is_cancelled() => {
                task.delivering = true;
                true
            }
            // Cancelled, or already superseded by the frame that carried our events.
            _ => false,
        }
    }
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
    /// The frame's events, kept so a barge-in can carry them into the next frame. Emptied once carried.
    events: Vec<InboundEvent>,
    /// Set by `ScheduledFrame::try_begin_delivery`: the reply is going out and can no longer be barged.
    delivering: bool,
    cancel: CancellationToken,
}

/// Upper bound on events carried from a barged frame, so a speaker who never stops typing
/// cannot grow one frame without limit. The most recent events are kept.
const MAX_CARRIED_EVENTS: usize = 32;

struct ScopeBuffer {
    events: Vec<InboundEvent>,
    first_at: Instant,
    generation: u64,
    /// When a message addressed to the bot is due, and who sent it. Chatter from other people
    /// joins the frame but must not push that reply back.
    addressed_due: Option<(String, Instant)>,
    ready_to_flush: bool,
    flush_handle: Option<tokio::task::JoinHandle<()>>,
}

struct SchedulerInner {
    buffers: HashMap<String, ScopeBuffer>,
    in_flight: HashMap<String, InFlightTask>,
    next_run_id: u64,
    discarded_drafts: u64,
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
        let prio = (eff >= TrustTier::Member, ev.mentions_bot, eff);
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
            events: flushed.events.clone(),
            delivering: false,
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
            discarded_drafts: 0,
            cfg,
            firewall,
            tx,
        }));
        (Self { inner }, rx)
    }

    /// Returns `true` if `scope_key` currently has any visible inbound message/poke waiting in the
    /// debounce buffer (used by send-time Dynamic Quoting so replies still attach a quote box when
    /// another speaker chimed in right before delivery).
    pub fn has_pending_visible_messages(&self, scope_key: &str) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.buffers.get(scope_key).is_some_and(|b| {
            b.events.iter().any(|e| {
                matches!(
                    e.kind,
                    InboundEventKind::Message
                        | InboundEventKind::Poke
                        | InboundEventKind::MemberJoin
                )
            })
        })
    }

    /// `(discarded, started)` turn counts since boot. A discarded turn was cancelled because its
    /// speaker kept typing; its model calls are wasted, so a high share means `addressed` is too short.
    pub fn draft_stats(&self) -> (u64, u64) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.discarded_drafts, g.next_run_id)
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
            let mut requeue: Vec<InboundEvent> = Vec::new();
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
                if let Some(active) = guard.in_flight.get_mut(&scope_key) {
                    // A recalled message must never ride along in a later carry-over or re-queue.
                    active.events.retain(|e| {
                        !(e.event_id == target_id
                            && (e.actor_id == ev.actor_id || eff_tier >= TrustTier::Trusted))
                    });
                    let authorized = active.event_authors.get(target_id).is_some_and(|author| {
                        author == &ev.actor_id
                            || (eff_tier >= TrustTier::Trusted && eff_tier >= active.requester_tier)
                    });
                    if authorized {
                        active.cancel.cancel();
                        // The frame's other messages were not recalled and still deserve a turn,
                        // but no new message will arrive to trigger one, so re-queue them here.
                        if !active.delivering {
                            requeue = std::mem::take(&mut active.events);
                        }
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
            // The recall frame goes first so its tombstone lands before the survivors are re-read.
            let _ = guard.tx.send(ScheduledFrame {
                frame,
                cancel,
                _guard: None,
            });
            if let Some(last) = requeue.last() {
                let burst = BurstState::of(&last.actor_id, requeue.iter());
                let delay = compute_debounce_delay(last, burst, &guard.cfg);
                self.buffer_and_arm(&mut guard, &scope_key, requeue, None, delay, None);
            }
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

        // Safe Barge-in check against any in-flight generation for this scope.
        // A barged frame never gets its reply, so its events are carried into the next frame:
        // otherwise a rapid typist's `@mention` (sent in the first fragment) is lost and the
        // continuation is judged, and usually ignored, on its own. Once the frame has claimed
        // delivery (`try_begin_delivery`) it is neither cancelled nor carried.
        let mut carried: Vec<InboundEvent> = Vec::new();
        {
            let inner = &mut *guard;
            if let Some(active) = inner.in_flight.get_mut(&scope_key)
                && !active.delivering
            {
                let mut normalized = ev.clone();
                normalized.trust_tier = inner.firewall.resolve_effective_tier(
                    &ev.platform,
                    &ev.actor_id,
                    ev.trust_tier,
                    &ev.scope,
                );
                if can_barge_in(&active.requester_id, active.requester_tier, &normalized) {
                    active.cancel.cancel();
                    // Emptied here, so a frame that is interrupted twice is counted once.
                    carried = std::mem::take(&mut active.events);
                    if !carried.is_empty() {
                        inner.discarded_drafts += 1;
                        tracing::info!(
                            scope = %ev.scope,
                            discarded = inner.discarded_drafts,
                            started = inner.next_run_id,
                            "draft_discarded: speaker kept typing"
                        );
                    }
                }
            }
        }

        let burst = BurstState::of(
            &ev.actor_id,
            guard
                .buffers
                .get(&scope_key)
                .into_iter()
                .flat_map(|b| b.events.iter())
                .chain(carried.iter()),
        );
        let delay = compute_debounce_delay(&ev, burst, &guard.cfg);
        let addressed_by = is_addressed_with_text(&ev, burst).then(|| ev.actor_id.clone());
        self.buffer_and_arm(
            &mut guard,
            &scope_key,
            carried,
            Some(ev),
            delay,
            addressed_by,
        );
    }

    /// Puts events into the scope's debounce buffer and (re)arms its flush timer. `front` goes
    /// ahead of anything already waiting (events carried from a cancelled frame); `back` is a
    /// newly arrived event.
    fn buffer_and_arm(
        &self,
        g: &mut SchedulerInner,
        scope_key: &str,
        mut front: Vec<InboundEvent>,
        back: Option<InboundEvent>,
        delay: Duration,
        addressed_by: Option<String>,
    ) {
        if front.is_empty() && back.is_none() {
            return;
        }
        let now = Instant::now();
        let hard_cap = g.cfg.hard_cap;

        let buf = g
            .buffers
            .entry(scope_key.to_string())
            .or_insert_with(|| ScopeBuffer {
                events: Vec::new(),
                first_at: now,
                generation: 0,
                addressed_due: None,
                ready_to_flush: false,
                flush_handle: None,
            });
        if !front.is_empty() {
            front.retain(|c| !buf.events.iter().any(|e| e.event_id == c.event_id));
            let excess = front.len().saturating_sub(MAX_CARRIED_EVENTS);
            buf.events.splice(0..0, front.into_iter().skip(excess));
        }
        let sender = back.as_ref().map(|e| e.actor_id.clone());
        buf.events.extend(back);
        buf.generation += 1;
        buf.ready_to_flush = false;
        let expected_gen = buf.generation;

        if let Some(prev_handle) = buf.flush_handle.take() {
            prev_handle.abort();
        }

        let elapsed = now.saturating_duration_since(buf.first_at);
        let mut wait = delay.min(hard_cap.saturating_sub(elapsed));
        if let Some((speaker, due)) = &buf.addressed_due
            && sender.as_deref() != Some(speaker.as_str())
        {
            wait = wait.min(due.saturating_duration_since(now));
        } else if let Some(speaker) = addressed_by {
            buf.addressed_due = Some((speaker, now + wait));
        }
        let inner_weak = Arc::downgrade(&self.inner);
        let key_clone = scope_key.to_string();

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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        }
    }

    #[tokio::test]
    async fn debounce_merges_burst_and_blocks_low_trust_barge_in_on_owner() {
        let cfg = DebounceConfig {
            addressed: Duration::from_millis(30),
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
            addressed: Duration::from_millis(60),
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        });
        assert!(
            in_flight.cancel.is_cancelled(),
            "Recall of in-flight message must cancel generation"
        );
    }

    #[tokio::test]
    async fn closed_receiver_drop_never_deadlocks_and_mixed_owner_frame_blocks_unknown_barge_in() {
        let cfg = DebounceConfig {
            addressed: Duration::from_millis(20),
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
            addressed: Duration::from_millis(40),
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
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
            reply_context: None,
            forward_context: None,
            media_group_id: None,
        });
        assert!(
            !owner_frame.cancel.is_cancelled(),
            "unauthorized Recall must NEVER cancel another user's in-flight frame!"
        );
    }

    fn fast_cfg() -> DebounceConfig {
        DebounceConfig {
            addressed: Duration::from_millis(30),
            group_base: Duration::from_millis(30),
            group_extended: Duration::from_millis(40),
            private_base: Duration::from_millis(30),
            private_extended: Duration::from_millis(40),
            hard_cap: Duration::from_millis(90),
        }
    }

    async fn next_frame(rx: &mut mpsc::UnboundedReceiver<ScheduledFrame>) -> ScheduledFrame {
        tokio::time::timeout(Duration::from_millis(300), rx.recv())
            .await
            .expect("frame should be dispatched")
            .unwrap()
    }

    fn ids(frame: &ScheduledFrame) -> Vec<&str> {
        frame
            .frame
            .events
            .iter()
            .map(|e| e.event_id.as_str())
            .collect()
    }

    #[tokio::test]
    async fn barge_in_carries_cancelled_frame_events_and_never_resurrects_a_recall() {
        let (sched, mut rx) = ChannelScheduler::new(fast_cfg(), ScopeFirewall::default());
        let group = ActiveScope::group("qq", "2001").unwrap();
        let msg = |id: &str, text: &str, mention: bool| {
            mk_msg(&group, id, "u1", TrustTier::Member, text, mention)
        };

        // Rapid typist: the mention is in the first fragments, which are dispatched...
        sched.ingest(msg("m1", "@martin 问你个事。", true));
        sched.ingest(msg("m2", "先别急。", false));
        let first = next_frame(&mut rx).await;
        assert_eq!(ids(&first), ["m1", "m2"]);

        // ...the author recalls one of them while the reply is generating...
        let mut recall = msg("r1", "", false);
        recall.kind = InboundEventKind::Recall;
        recall.text = None;
        recall.target_event_id = Some("m1".into());
        sched.ingest(recall);
        assert_eq!(next_frame(&mut rx).await.frame.frame_id, "recall-r1");

        // ...and then keeps typing. The barged frame can no longer deliver, and its surviving
        // events ride in the next frame ahead of the continuation.
        sched.ingest(msg("m3", "周末那家店还开吗。", false));
        assert!(first.cancel.is_cancelled());
        assert!(!first.try_begin_delivery());
        let second = next_frame(&mut rx).await;
        assert_eq!(ids(&second), ["m2", "m3"]);
    }

    #[tokio::test]
    async fn follow_up_after_delivery_claim_is_a_new_turn_not_a_carry_over() {
        let (sched, mut rx) = ChannelScheduler::new(fast_cfg(), ScopeFirewall::default());
        let group = ActiveScope::group("qq", "2002").unwrap();
        let msg = |id: &str, text: &str, mention: bool| {
            mk_msg(&group, id, "u1", TrustTier::Member, text, mention)
        };

        sched.ingest(msg("m1", "@martin 问你个事。", true));
        let first = next_frame(&mut rx).await;

        // The reply is already going out, so a follow-up must neither cancel it nor re-queue
        // `m1` (which would be answered twice).
        assert!(first.try_begin_delivery());
        sched.ingest(msg("m2", "周末那家店还开吗。", false));
        assert!(!first.cancel.is_cancelled());
        assert!(
            tokio::time::timeout(Duration::from_millis(120), rx.recv())
                .await
                .is_err(),
            "follow-up waits behind the delivering frame"
        );

        drop(first);
        let second = next_frame(&mut rx).await;
        assert_eq!(ids(&second), ["m2"]);
    }

    #[tokio::test]
    async fn recall_mid_generation_requeues_the_rest_of_the_burst() {
        let (sched, mut rx) = ChannelScheduler::new(fast_cfg(), ScopeFirewall::default());
        let group = ActiveScope::group("qq", "2003").unwrap();
        let msg = |id: &str, text: &str, mention: bool| {
            mk_msg(&group, id, "u1", TrustTier::Member, text, mention)
        };

        sched.ingest(msg("m1", "发错了别看。", false));
        sched.ingest(msg("m2", "@martin 周末那家店还开吗。", true));
        let first = next_frame(&mut rx).await;
        assert_eq!(ids(&first), ["m1", "m2"]);

        // The author recalls `m1` while the reply is generating. That cancels the frame, but
        // `m2` is still a live question and must get its own turn without any further message.
        let mut recall = msg("r1", "", false);
        recall.kind = InboundEventKind::Recall;
        recall.text = None;
        recall.target_event_id = Some("m1".into());
        sched.ingest(recall);
        assert_eq!(next_frame(&mut rx).await.frame.frame_id, "recall-r1");
        assert!(first.cancel.is_cancelled());
        assert!(!first.try_begin_delivery());

        let requeued = next_frame(&mut rx).await;
        assert_eq!(ids(&requeued), ["m2"]);
    }

    #[test]
    fn debounce_is_short_when_addressed_and_waits_only_for_unfinished_input() {
        let cfg = DebounceConfig::default();
        let group = ActiveScope::group("qq", "3001").unwrap();
        let dm = ActiveScope::private("qq", "u1").unwrap();
        let fresh = BurstState::default();
        let mid = BurstState {
            mid_burst: true,
            addressed: false,
        };
        let called = BurstState {
            mid_burst: true,
            addressed: true,
        };
        let delay = |scope: &ActiveScope, text: &str, mention: bool, burst: BurstState| {
            let ev = mk_msg(scope, "e", "u1", TrustTier::Member, text, mention);
            compute_debounce_delay(&ev, burst, &cfg).as_millis()
        };

        // Addressed with text: always short, even without closing punctuation.
        assert_eq!(delay(&dm, "在吗", false, fresh), 400);
        assert_eq!(delay(&dm, "hey, you around", false, fresh), 400);
        assert_eq!(delay(&group, "@martin 吃了吗", true, fresh), 400);
        assert_eq!(delay(&group, "这个怎么弄", false, called), 400);

        // A bare call is waiting for its question.
        assert_eq!(delay(&group, "@martin ", true, fresh), 3_200);
        assert_eq!(delay(&group, "@martin，", true, fresh), 3_200);

        // Group chatter: long wait only for a fragment from someone already mid-burst.
        assert_eq!(delay(&group, "哈哈", false, fresh), 1_500);
        assert_eq!(delay(&group, "哈哈", false, mid), 3_200);
        assert_eq!(delay(&group, "就这样吧。", false, mid), 1_500);

        // Albums keep collecting their parts even when addressed.
        let mut album = mk_msg(&dm, "a", "u1", TrustTier::Member, "看这个", false);
        album.media_group_id = Some("g".into());
        assert_eq!(
            compute_debounce_delay(&album, fresh, &cfg).as_millis(),
            2_200
        );
        // A lone picture in a DM keeps its old window.
        assert_eq!(delay(&dm, "", false, fresh), 1_200);
    }

    #[tokio::test]
    async fn other_peoples_chatter_does_not_postpone_an_addressed_reply() {
        let cfg = DebounceConfig {
            addressed: Duration::from_millis(60),
            group_base: Duration::from_millis(5_000),
            group_extended: Duration::from_millis(5_000),
            private_base: Duration::from_millis(5_000),
            private_extended: Duration::from_millis(5_000),
            hard_cap: Duration::from_millis(5_000),
        };
        let (sched, mut rx) = ChannelScheduler::new(cfg, ScopeFirewall::default());
        let group = ActiveScope::group("qq", "3002").unwrap();
        let msg = |id: &str, who: &str, text: &str, mention: bool| {
            mk_msg(&group, id, who, TrustTier::Member, text, mention)
        };
        sched.ingest(msg("m1", "u1", "@martin 明天几点", true));
        sched.ingest(msg("m2", "u2", "哈哈哈哈", false));
        assert_eq!(ids(&next_frame(&mut rx).await), ["m1", "m2"]);
    }

    #[tokio::test]
    async fn interrupted_turns_are_counted_once_each() {
        let (sched, mut rx) = ChannelScheduler::new(fast_cfg(), ScopeFirewall::default());
        let dm = ActiveScope::private("qq", "u1").unwrap();
        let msg = |id: &str, text: &str| mk_msg(&dm, id, "u1", TrustTier::Member, text, false);
        sched.ingest(msg("m1", "我跟你说"));
        let first = next_frame(&mut rx).await;
        assert_eq!(sched.draft_stats(), (0, 1));
        sched.ingest(msg("m2", "今天地铁上"));
        sched.ingest(msg("m3", "遇到个人"));
        assert!(!first.try_begin_delivery());
        let second = next_frame(&mut rx).await;
        assert_eq!(ids(&second), ["m1", "m2", "m3"]);
        assert_eq!(sched.draft_stats(), (1, 2));
    }
}
