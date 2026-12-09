//! First-class reactive lifecycle events (`AgentEvent`, `EventBus`, `EventRecorder`).
//!
//! Inspired by `@mariozechner/pi-agent-core`, every turn emits a deterministic sequence of
//! [`AgentEvent`] values so UI renderers, structured loggers, shadow-mode monitors, and evaluation
//! suites observe execution non-invasively without threading boolean flags into the core loop.

use martin_ai::{CapabilityRole, ModelUsage};
use martin_kernel::ActiveScope;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;

/// Outcome of an outbound safety/drift audit stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AuditOutcome {
    Passed,
    Rewritten { auditor: String },
    Dropped { auditor: String, reason: String },
}

/// Deterministic lifecycle event emitted across System 0, System 1, and System 2 stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    RunStart {
        run_id: String,
        scope: ActiveScope,
    },
    StageDecision {
        run_id: String,
        scope: ActiveScope,
        action: String,
        provider: String,
        latency_ms: u64,
        shadow: bool,
    },
    ContextBuilt {
        run_id: String,
        message_count: usize,
        approx_chars: usize,
    },
    TurnStart {
        run_id: String,
        step: usize,
        role: CapabilityRole,
        model: String,
    },
    MessageDelta {
        run_id: String,
        step: usize,
        delta: String,
    },
    ThinkingDelta {
        run_id: String,
        step: usize,
        delta: String,
    },
    ToolExecutionStart {
        run_id: String,
        step: usize,
        call_id: String,
        tool_name: String,
    },
    ToolExecutionEnd {
        run_id: String,
        step: usize,
        call_id: String,
        tool_name: String,
        is_error: bool,
        duration_ms: u64,
    },
    /// Emitted when System 0's CaMeL gate pauses an execution before an untrusted or unapproved
    /// `ExternalSideEffect` tool call, awaiting Owner approval in `private/*` DM or WebUI.
    ApprovalRequired {
        run_id: String,
        scope: ActiveScope,
        tool_name: String,
        taint_flags: u16,
        reason: String,
    },
    Steered {
        run_id: String,
        skipped_tools: usize,
    },
    FollowUpQueued {
        run_id: String,
        count: usize,
    },
    OutboundAudited {
        run_id: String,
        outcome: AuditOutcome,
    },
    OutboundDelivered {
        run_id: String,
        scope: ActiveScope,
        kind: String,
        message_id: Option<String>,
    },
    /// Broadcast immediately when an authorized `Recall` tombstones an inbound event so
    /// live SSE dashboards scrub the recalled card from browser DOM in real time.
    EventRecalled {
        scope: ActiveScope,
        event_id: String,
    },
    TurnEnd {
        run_id: String,
        step: usize,
        usage: ModelUsage,
    },
    RunEnd {
        run_id: String,
        scope: ActiveScope,
        steps: usize,
        usage: ModelUsage,
        cancelled: bool,
    },
}

type TapFn = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

/// Non-blocking reactive event bus supporting both async `broadcast::Receiver` subscribers
/// and synchronous zero-drop taps (for deterministic evaluations and tests).
#[derive(Clone)]
pub struct EventBus {
    tx: broadcast::Sender<AgentEvent>,
    taps: Arc<Mutex<Vec<TapFn>>>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(512)
    }
}

impl EventBus {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(16));
        Self {
            tx,
            taps: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Subscribes an async receiver to live [`AgentEvent`] broadcasts.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.tx.subscribe()
    }

    /// Registers a synchronous zero-drop observer callback.
    pub fn on_event<F>(&self, callback: F)
    where
        F: Fn(&AgentEvent) + Send + Sync + 'static,
    {
        self.taps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::new(callback));
    }

    /// Creates and attaches an in-memory [`EventRecorder`] capturing every subsequent event.
    pub fn record(&self) -> EventRecorder {
        let recorder = EventRecorder::default();
        let sink = recorder.events.clone();
        self.on_event(move |ev| {
            sink.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ev.clone());
        });
        recorder
    }

    /// Emits an [`AgentEvent`] to all synchronous taps and live async subscribers.
    pub fn emit(&self, event: AgentEvent) {
        let taps: Vec<TapFn> = self.taps.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for tap in taps {
            tap(&event);
        }
        let _ = self.tx.send(event);
    }
}

/// Zero-drop event capture handle used in unit tests and evaluation suites.
#[derive(Clone, Default)]
pub struct EventRecorder {
    events: Arc<Mutex<Vec<AgentEvent>>>,
}

impl EventRecorder {
    pub fn snapshot(&self) -> Vec<AgentEvent> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn clear(&self) {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn len(&self) -> usize {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
