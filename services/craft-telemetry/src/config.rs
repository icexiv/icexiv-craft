use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

pub const DEFAULT_LISTEN_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8790);
pub const DEFAULT_PG_POOL_MAX_SIZE: usize = 8;
pub const MIN_PG_POOL_MAX_SIZE: usize = 1;
pub const MAX_PG_POOL_MAX_SIZE: usize = 16;
pub const DEFAULT_RATE_LIMIT_BURST: u32 = 30;
pub const DEFAULT_RATE_LIMIT_PER_MIN: u32 = 10;
pub const DEFAULT_RETENTION_DAYS: u32 = 7;
pub const MAX_RETENTION_DAYS: u32 = 3_650;
pub const DEFAULT_RETENTION_INTERVAL_SECS: u64 = 3_600;
pub const MIN_RETENTION_INTERVAL_SECS: u64 = 60;
pub const DEFAULT_RETENTION_BATCH_SIZE: i64 = 5_000;
pub const MIN_RETENTION_BATCH_SIZE: i64 = 100;
pub const MAX_RETENTION_BATCH_SIZE: i64 = 50_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub database_url: String,
    pub listen_addr: SocketAddr,
    pub pg_pool_max_size: usize,
    pub rate_limit_burst: u32,
    pub rate_limit_per_min: u32,
    pub retention_days: u32,
    pub retention_interval_secs: u64,
    pub retention_batch_size: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    MissingDatabaseUrl,
    InvalidListenAddr(String),
    InvalidInt { key: &'static str, value: String },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingDatabaseUrl => {
                write!(f, "DATABASE_URL environment variable is required")
            }
            Self::InvalidListenAddr(v) => {
                write!(f, "invalid LISTEN_ADDR value: {v:?}")
            }
            Self::InvalidInt { key, value } => {
                write!(f, "invalid integer for {key}: {value:?}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    pub fn from_lookup<F>(lookup: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let database_url = lookup("DATABASE_URL")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or(ConfigError::MissingDatabaseUrl)?;

        let listen_addr = match lookup("LISTEN_ADDR")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            Some(raw) => raw
                .parse::<SocketAddr>()
                .map_err(|_| ConfigError::InvalidListenAddr(raw))?,
            None => DEFAULT_LISTEN_ADDR,
        };

        let pg_pool_max_size = parse_optional_usize(&lookup, "PG_POOL_MAX_SIZE")?
            .unwrap_or(DEFAULT_PG_POOL_MAX_SIZE)
            .clamp(MIN_PG_POOL_MAX_SIZE, MAX_PG_POOL_MAX_SIZE);

        let rate_limit_burst = parse_optional_u32(&lookup, "RATE_LIMIT_BURST")?
            .unwrap_or(DEFAULT_RATE_LIMIT_BURST)
            .max(1);

        let rate_limit_per_min = parse_optional_u32(&lookup, "RATE_LIMIT_PER_MIN")?
            .unwrap_or(DEFAULT_RATE_LIMIT_PER_MIN)
            .max(1);

        let retention_days = parse_optional_u32(&lookup, "RETENTION_DAYS")?
            .unwrap_or(DEFAULT_RETENTION_DAYS)
            .min(MAX_RETENTION_DAYS);

        let retention_interval_secs = parse_optional_u64(&lookup, "RETENTION_INTERVAL_SECS")?
            .unwrap_or(DEFAULT_RETENTION_INTERVAL_SECS)
            .max(MIN_RETENTION_INTERVAL_SECS);

        let retention_batch_size = parse_optional_usize(&lookup, "RETENTION_BATCH_SIZE")?
            .map(|v| {
                v.clamp(
                    MIN_RETENTION_BATCH_SIZE as usize,
                    MAX_RETENTION_BATCH_SIZE as usize,
                ) as i64
            })
            .unwrap_or(DEFAULT_RETENTION_BATCH_SIZE);

        Ok(Self {
            database_url,
            listen_addr,
            pg_pool_max_size,
            rate_limit_burst,
            rate_limit_per_min,
            retention_days,
            retention_interval_secs,
            retention_batch_size,
        })
    }

    /// Return a log-safe version of `database_url` with any password stripped.
    pub fn redacted_database_url(&self) -> String {
        redact_url_password(&self.database_url)
    }
}

fn parse_optional_usize<F>(lookup: &F, key: &'static str) -> Result<Option<usize>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match lookup(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(raw) => raw
            .parse::<usize>()
            .map(Some)
            .map_err(|_| ConfigError::InvalidInt { key, value: raw }),
        None => Ok(None),
    }
}

fn parse_optional_u32<F>(lookup: &F, key: &'static str) -> Result<Option<u32>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match lookup(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(raw) => raw
            .parse::<u32>()
            .map(Some)
            .map_err(|_| ConfigError::InvalidInt { key, value: raw }),
        None => Ok(None),
    }
}

fn parse_optional_u64<F>(lookup: &F, key: &'static str) -> Result<Option<u64>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match lookup(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(raw) => raw
            .parse::<u64>()
            .map(Some)
            .map_err(|_| ConfigError::InvalidInt { key, value: raw }),
        None => Ok(None),
    }
}

pub fn redact_url_password(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return "<redacted>".to_string();
    };
    let rest = &url[scheme_end + 3..];
    let Some(at_pos) = rest.find('@') else {
        return url.to_string();
    };
    let userinfo = &rest[..at_pos];
    let host_and_path = &rest[at_pos + 1..];
    match userinfo.find(':') {
        Some(colon_pos) => {
            let user = &userinfo[..colon_pos];
            format!("{}://{}:***@{}", &url[..scheme_end], user, host_and_path)
        }
        None => url.to_string(),
    }
}
