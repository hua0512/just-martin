//! Reversible lifecycle effects (`EffectScope`), inspired by DeepSeek DSH / Cordis.
//!
//! Plugins and subsystems register background daemons, cleanup callbacks, and nested child scopes
//! onto an [`EffectScope`]. When a plugin or runtime unmounts, [`EffectScope::unwind`] cancels
//! child tasks and executes cleanup callbacks in strict **LIFO (reverse registration) order**
//! with a bounded drain timeout, leaving zero dangling background tasks or leaked state.

use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

enum EffectEntry {
    Daemon {
        label: String,
        cancel: CancellationToken,
        handle: JoinHandle<()>,
    },
    Cleanup {
        label: String,
        hook: Box<dyn FnOnce() + Send + 'static>,
    },
    ChildScope {
        scope: EffectScope,
    },
}

struct EffectScopeInner {
    label: String,
    token: CancellationToken,
    entries: Mutex<Vec<EffectEntry>>,
}

/// Composable, reversible lifecycle scope for plugins and runtime services.
#[derive(Clone)]
pub struct EffectScope {
    inner: Arc<EffectScopeInner>,
}

impl Default for EffectScope {
    fn default() -> Self {
        Self::new("root")
    }
}

impl EffectScope {
    /// Creates a new root [`EffectScope`].
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            inner: Arc::new(EffectScopeInner {
                label: label.into(),
                token: CancellationToken::new(),
                entries: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Label identifying this scope in structured telemetry.
    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// Cancellation token tied to this scope (cancelled automatically on [`Self::unwind`] or last drop).
    pub fn cancellation_token(&self) -> CancellationToken {
        self.inner.token.clone()
    }

    /// Returns `true` if this scope has been cancelled or unwound.
    pub fn is_cancelled(&self) -> bool {
        self.inner.token.is_cancelled()
    }

    /// Creates a nested child [`EffectScope`] (for example, per-plugin isolation).
    /// Unwinding the parent automatically unwinds all registered children in LIFO order.
    pub fn child(&self, label: impl Into<String>) -> EffectScope {
        let child = Self {
            inner: Arc::new(EffectScopeInner {
                label: label.into(),
                token: self.inner.token.child_token(),
                entries: Mutex::new(Vec::new()),
            }),
        };
        let mut guard = self.inner.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(EffectEntry::ChildScope {
            scope: child.clone(),
        });
        child
    }

    /// Spawns a managed background daemon bound to this scope.
    ///
    /// The task receives a dedicated child [`CancellationToken`] that fires when the scope unwinds.
    pub fn spawn_daemon<F, Fut>(&self, label: impl Into<String>, make_fut: F)
    where
        F: FnOnce(CancellationToken) -> Fut,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let label = label.into();
        let child_cancel = self.inner.token.child_token();
        let fut = make_fut(child_cancel.clone());
        let handle = tokio::spawn(fut);
        let mut guard = self.inner.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(EffectEntry::Daemon {
            label,
            cancel: child_cancel,
            handle,
        });
    }

    /// Registers a reversible synchronous cleanup callback run in LIFO order on [`Self::unwind`].
    pub fn on_unwind<F>(&self, label: impl Into<String>, hook: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let mut guard = self.inner.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(EffectEntry::Cleanup {
            label: label.into(),
            hook: Box::new(hook),
        });
    }

    /// Returns the number of currently registered entries in this scope.
    pub fn len(&self) -> usize {
        self.inner
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Gracefully unwinds all registered daemons, child scopes, and cleanup hooks in LIFO order.
    pub async fn unwind(&self, drain_timeout: Duration) {
        self.inner.token.cancel();
        let drained: Vec<EffectEntry> = {
            let mut guard = self.inner.entries.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };

        for entry in drained.into_iter().rev() {
            match entry {
                EffectEntry::Daemon {
                    label,
                    cancel,
                    mut handle,
                } => {
                    cancel.cancel();
                    if tokio::time::timeout(drain_timeout, &mut handle)
                        .await
                        .is_err()
                    {
                        tracing::warn!(
                            scope = %self.inner.label,
                            daemon = %label,
                            "daemon exceeded unwind drain timeout; aborting task"
                        );
                        handle.abort();
                    }
                }
                EffectEntry::Cleanup { label, hook } => {
                    tracing::debug!(scope = %self.inner.label, cleanup = %label, "running unwind hook");
                    hook();
                }
                EffectEntry::ChildScope { scope } => {
                    Box::pin(scope.unwind(drain_timeout)).await;
                }
            }
        }
    }
}

impl Drop for EffectScopeInner {
    fn drop(&mut self) {
        // Safety net: ensure cancellation propagates even if dropped without awaiting `unwind()`.
        self.token.cancel();
        let entries = self
            .entries
            .get_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        for entry in entries.into_iter().rev() {
            match entry {
                EffectEntry::Daemon { cancel, handle, .. } => {
                    cancel.cancel();
                    handle.abort();
                }
                EffectEntry::Cleanup { hook, .. } => {
                    hook();
                }
                EffectEntry::ChildScope { .. } => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[tokio::test]
    async fn unwinds_daemons_and_hooks_in_lifo_order() {
        let root = EffectScope::new("test-root");
        let log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        let stopped = Arc::new(AtomicBool::new(false));

        {
            let log = log.clone();
            root.on_unwind("first", move || log.lock().unwrap().push("first"));
        }

        let plugin_scope = root.child("sticker-plugin");
        {
            let stopped = stopped.clone();
            let log = log.clone();
            plugin_scope.spawn_daemon("curator", move |cancel| async move {
                cancel.cancelled().await;
                stopped.store(true, Ordering::SeqCst);
                log.lock().unwrap().push("daemon-exit");
            });
        }

        {
            let log = log.clone();
            root.on_unwind("last", move || log.lock().unwrap().push("last"));
        }

        root.unwind(Duration::from_secs(2)).await;
        assert!(stopped.load(Ordering::SeqCst));
        let recorded = log.lock().unwrap().clone();
        assert_eq!(recorded, vec!["last", "daemon-exit", "first"]);
    }
}
