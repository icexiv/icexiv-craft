use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

use crate::storage::TelemetryStorage;

pub const DEFAULT_RETENTION_INITIAL_DELAY_SECS: u64 = 30;

/// Periodically prunes expired `craft_sessions` rows until `shutdown` signals `true`.
pub async fn run_retention_loop<S: TelemetryStorage + ?Sized>(
    storage: Arc<S>,
    retention_days: u32,
    initial_delay: Duration,
    interval: Duration,
    batch_size: i64,
    mut shutdown: watch::Receiver<bool>,
) {
    if retention_days == 0 {
        return;
    }

    tracing::info!(
        retention_days,
        initial_delay_secs = initial_delay.as_secs(),
        interval_secs = interval.as_secs(),
        batch_size,
        "retention cleanup task started"
    );

    if wait_or_shutdown(initial_delay, &mut shutdown).await {
        tracing::info!("retention cleanup task stopping on shutdown");
        return;
    }

    loop {
        tokio::select! {
            biased;
            () = wait_for_shutdown(&mut shutdown) => {
                tracing::info!("retention cleanup task stopping on shutdown");
                return;
            }
            res = storage.prune_older_than_days(retention_days, batch_size) => {
                match res {
                    Ok(deleted) if deleted > 0 => {
                        tracing::info!(
                            deleted,
                            retention_days,
                            "pruned expired craft_sessions rows"
                        );
                    }
                    Ok(_) => {
                        tracing::debug!(retention_days, "retention sweep found no expired rows");
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            retention_days,
                            "retention cleanup sweep failed; will retry on next interval"
                        );
                    }
                }
            }
        }

        if wait_or_shutdown(interval, &mut shutdown).await {
            tracing::info!("retention cleanup task stopping on shutdown");
            return;
        }
    }
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow() {
        return;
    }
    while shutdown.changed().await.is_ok() {
        if *shutdown.borrow() {
            return;
        }
    }
}

async fn wait_or_shutdown(duration: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
    tokio::select! {
        biased;
        () = wait_for_shutdown(shutdown) => true,
        () = tokio::time::sleep(duration) => false,
    }
}
