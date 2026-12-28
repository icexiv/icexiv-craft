#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::Arc;

use icexiv_craft_telemetry::config::Config;
use icexiv_craft_telemetry::http::{AppState, build_router};
use icexiv_craft_telemetry::rate_limit::IpRateLimiter;
use icexiv_craft_telemetry::storage::PostgresStorage;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,icexiv_craft_telemetry=info")),
        )
        .with_target(false)
        .init();

    if let Err(err) = run().await {
        tracing::error!(error = %err, "craft-telemetry service exited with error");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

async fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cfg = Config::from_env()?;
    tracing::info!(
        listen_addr = %cfg.listen_addr,
        database_url = %cfg.redacted_database_url(),
        pg_pool_max_size = cfg.pg_pool_max_size,
        rate_limit_burst = cfg.rate_limit_burst,
        rate_limit_per_min = cfg.rate_limit_per_min,
        "starting icexiv-craft-telemetry"
    );

    let storage = PostgresStorage::from_url(&cfg.database_url, cfg.pg_pool_max_size)?;
    storage.run_migrations().await?;
    tracing::info!("PostgreSQL schema migrations verified");

    let rate_limiter = Arc::new(IpRateLimiter::new(
        cfg.rate_limit_burst,
        cfg.rate_limit_per_min,
    ));

    let app = build_router(AppState {
        storage: Arc::new(storage),
        rate_limiter,
    });

    let listener = tokio::net::TcpListener::bind(cfg.listen_addr).await?;
    tracing::info!(addr = %listener.local_addr()?, "HTTP server listening");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    tracing::info!("shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %err, "failed to install SIGINT handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received SIGINT, starting graceful shutdown"),
        () = terminate => tracing::info!("received SIGTERM, starting graceful shutdown"),
    }
}
