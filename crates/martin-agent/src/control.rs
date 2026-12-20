//! Mid-run steering (`steer`), continuation (`follow_up`), and cancellation (`abort`).
//!
//! Mirrors `pi-agent-core`'s mid-run interaction model while preserving strict wire compatibility
//! with OpenAI and Anthropic tool-call schemas (when `steer` interrupts a multi-tool batch,
//! remaining queued tool calls receive synthetic skipped `ToolResult` entries automatically).

use martin_ai::ModelMessage;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct ControlQueues {
    steering: VecDeque<ModelMessage>,
    follow_ups: VecDeque<ModelMessage>,
}

/// Internal controller polled by [`crate::AgentLoopRunner`] during execution.
#[derive(Clone)]
pub struct RunController {
    cancel: CancellationToken,
    queues: Arc<Mutex<ControlQueues>>,
}

impl Default for RunController {
    fn default() -> Self {
        Self::new(CancellationToken::new())
    }
}

impl RunController {
    pub fn new(cancel: CancellationToken) -> Self {
        Self {
            cancel,
            queues: Arc::new(Mutex::new(ControlQueues::default())),
        }
    }

    /// Creates a cloneable external [`RunHandle`] bound to this controller.
    pub fn handle(&self) -> RunHandle {
        RunHandle {
            cancel: self.cancel.clone(),
            queues: self.queues.clone(),
        }
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Drains all pending mid-run steering messages.
    pub fn take_steering(&self) -> Vec<ModelMessage> {
        let mut q = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        q.steering.drain(..).collect()
    }

    /// Drains all pending post-turn follow-up messages.
    pub fn take_follow_ups(&self) -> Vec<ModelMessage> {
        let mut q = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        q.follow_ups.drain(..).collect()
    }
}

/// External handle for controlling an in-flight agent loop (`steer`, `follow_up`, `abort`).
#[derive(Clone)]
pub struct RunHandle {
    cancel: CancellationToken,
    queues: Arc<Mutex<ControlQueues>>,
}

impl RunHandle {
    /// Interrupts the current tool batch right after the active tool completes, skipping any
    /// remaining queued tools in that batch and injecting `message` before the next model turn.
    pub fn steer(&self, message: ModelMessage) {
        self.queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .steering
            .push_back(message);
    }

    /// Queues `message` to be appended once the current tool chain finishes, extending the run
    /// before `RunEnd` fires.
    pub fn follow_up(&self, message: ModelMessage) {
        self.queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .follow_ups
            .push_back(message);
    }

    /// Immediately aborts the in-flight run (used for Barge-in replacement and Recall scrubbing).
    pub fn abort(&self) {
        self.cancel.cancel();
    }

    pub fn is_aborted(&self) -> bool {
        self.cancel.is_cancelled()
    }
}
