use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const DEFAULT_MAX_BUCKETS: usize = 16_384;
pub const DEFAULT_STALE_TTL: Duration = Duration::from_secs(600);
pub const DEFAULT_PRUNE_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateLimitDecision {
    Allowed,
    Limited { retry_after_secs: u64 },
}

#[derive(Debug, Clone, Copy)]
struct TokenBucket {
    tokens: f64,
    last_refill: Instant,
    last_seen: Instant,
}

struct LimiterState {
    buckets: HashMap<IpAddr, TokenBucket>,
    last_prune: Instant,
}

/// Bounded per-IP token-bucket rate limiter with periodic stale-entry pruning.
pub struct IpRateLimiter {
    burst: f64,
    refill_per_sec: f64,
    max_entries: usize,
    stale_ttl: Duration,
    prune_interval: Duration,
    state: Mutex<LimiterState>,
}

impl IpRateLimiter {
    pub fn new(burst: u32, per_min: u32) -> Self {
        Self::with_limits(
            burst,
            per_min,
            DEFAULT_MAX_BUCKETS,
            DEFAULT_STALE_TTL,
            DEFAULT_PRUNE_INTERVAL,
        )
    }

    pub fn with_limits(
        burst: u32,
        per_min: u32,
        max_entries: usize,
        stale_ttl: Duration,
        prune_interval: Duration,
    ) -> Self {
        let burst = f64::from(burst.max(1));
        let refill_per_sec = f64::from(per_min.max(1)) / 60.0;
        Self {
            burst,
            refill_per_sec,
            max_entries: max_entries.max(1),
            stale_ttl,
            prune_interval,
            state: Mutex::new(LimiterState {
                buckets: HashMap::new(),
                last_prune: Instant::now(),
            }),
        }
    }

    pub fn check(&self, ip: IpAddr) -> RateLimitDecision {
        self.check_at(ip, Instant::now())
    }

    pub fn check_at(&self, ip: IpAddr, now: Instant) -> RateLimitDecision {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        if now.saturating_duration_since(guard.last_prune) >= self.prune_interval {
            let stale_ttl = self.stale_ttl;
            guard
                .buckets
                .retain(|_, b| now.saturating_duration_since(b.last_seen) < stale_ttl);
            guard.last_prune = now;
        }

        if !guard.buckets.contains_key(&ip) && guard.buckets.len() >= self.max_entries {
            let stale_ttl = self.stale_ttl;
            guard
                .buckets
                .retain(|_, b| now.saturating_duration_since(b.last_seen) < stale_ttl);
            guard.last_prune = now;

            if guard.buckets.len() >= self.max_entries {
                let to_evict = (self.max_entries / 10).max(1);
                let mut entries: Vec<(IpAddr, Instant)> = guard
                    .buckets
                    .iter()
                    .map(|(k, v)| (*k, v.last_seen))
                    .collect();
                entries.sort_by_key(|(_, seen)| *seen);
                for (old_ip, _) in entries.into_iter().take(to_evict) {
                    guard.buckets.remove(&old_ip);
                }
            }
        }

        let bucket = guard.buckets.entry(ip).or_insert(TokenBucket {
            tokens: self.burst,
            last_refill: now,
            last_seen: now,
        });

        let elapsed = now.saturating_duration_since(bucket.last_refill);
        let replenished = elapsed.as_secs_f64() * self.refill_per_sec;
        bucket.tokens = (bucket.tokens + replenished).min(self.burst);
        bucket.last_refill = now;
        bucket.last_seen = now;

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            RateLimitDecision::Allowed
        } else {
            let missing = (1.0 - bucket.tokens).max(0.0);
            let wait_secs = (missing / self.refill_per_sec).ceil().max(1.0) as u64;
            RateLimitDecision::Limited {
                retry_after_secs: wait_secs,
            }
        }
    }

    pub fn tracked_ip_count(&self) -> usize {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.buckets.len()
    }
}
