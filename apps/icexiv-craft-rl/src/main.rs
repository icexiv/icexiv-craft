#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;

use craft_rl::features_v2::StaticFeatureContextV2;
use craft_rl::{
    AfterstateActivation, AfterstateNnue, AfterstateSearchMode, AfterstateStaticContext,
    AfterstateV2, AnyIcxvCheckpoint, ExpertSolverEngine, HybridSearchDefaults, IcxvCheckpointV2,
    NextOrbMode, PiTiny, WeightDtype, encode_afterstate_dynamic_versioned,
};
use craft_session::recipe_db::RecipeDatabase;
use icexiv_craft_rl::actor_v1::{
    ActorV1Config, ActorV1Oracle, BcTeacherConfig, ChancePuctConfig, PpoRolloutConfig,
    run_actor_v1_self_play, run_bc_teacher_v1, run_ppo_rollout_v1,
    run_reanalyze_trajectories_with_u_search_min, run_refresh_shard_values_only,
    run_val_ood_v1_eval_with_options, run_val_ood_v1_prod_eval,
};
use icexiv_craft_rl::avi_v2::{AviTrainConfig, run_avi_train};
use icexiv_craft_rl::azppo::read_ppo_file;
use icexiv_craft_rl::azshard::read_shard_file;
use icexiv_craft_rl::bench_solvers::run_bench_solvers;
use icexiv_craft_rl::distill_pi_v2::{DistillPiV2Config, run_distill_pi_v2};
use icexiv_craft_rl::eval::run_dual_env_eval;
use icexiv_craft_rl::exit_v2_hybrid::{ExitHybridConfig, run_exit_v2_hybrid};
use icexiv_craft_rl::metrics::StepCostMode;
use icexiv_craft_rl::perf_bench::run_perf_bench;
use icexiv_craft_rl::probe_v2::run_probe_v2;
use icexiv_craft_rl::train::{TrainConfig, run_train};
use icexiv_craft_rl::val_ood_v2_afterstate::{
    ValOodV2AfterstateConfig, run_bench_v2_afterstate, run_val_ood_v2_afterstate,
};

const DEFAULT_WEIGHTS: &str = "artifacts/v1/craft-rl-v1.bin";

fn print_usage() {
    eprintln!(
        "Usage:
  icexiv-craft-rl train [options]
    Train an EXPV v5 model using Gumbel AlphaZero self-play (cold-start by default).
    --init-weights <FILE>   Optional EXPV v5 checkpoint for warm-start / Net2WiderNet widening
    --out <FILE>            Output checkpoint path (default: artifacts/train/craft-rl.bin)
    --metrics <FILE>        JSONL training log path (default: artifacts/train/train_metrics.jsonl)
    --hidden <H>            Hidden width (default: 192)
    --blocks <B>            Number of ResBlocks (default: 3)
    --align-episodes <N>    Phase-1 warm-start alignment rollouts (default: 4500)
    --align-epochs <E>      Phase-1 warm-start alignment epochs (default: 6)
    --orb-cal-mix <P>       Calibrated CN 7.55 orb physics mix ratio in [0, 1] (default: 0.65)
    --iters <N>             Self-play training iterations (default: 48)
    --episodes <N>          Self-play episodes per iteration (default: 192)
    --sims-start <N>        Initial Gumbel search simulations per step (default: 192)
    --sims-end <N>          Final Gumbel search simulations per step (default: 384)
    --m <N>                 Gumbel top-m considered actions (default: 8)
    --c-scale <F>           Gumbel Q-transformation scale (default: 0.12)
    --lr-start <F>          Initial learning rate (default: 3e-5)
    --lr-end <F>            Final learning rate (default: 5e-6)
    --sgd <N>               SGD steps per iteration (default: 24)
    --batch-size <N>        Minibatch size (default: 512)
    --anchor-kl <F>         KL anchor coefficient when warm-starting (default: 0.04)
    --eval-interval <N>     Validation interval in iterations, 0 to skip (default: 4)
    --cal-episodes <N>      Phase-3 value calibration episodes, 0 to skip (default: 6000)
    --threads <N>           CPU threads, capped at 16 (default: 12)
    --seed <S>              RNG seed (default: 20261225)

  icexiv-craft-rl eval [options]
    Evaluate a checkpoint across the 840-episode dual-environment benchmark
    (CN-7.55-Calibrated-840 and Original-Frozen-840).
    --weights <FILE>        Checkpoint to evaluate (default: artifacts/v1/craft-rl-v1.bin)
    --baseline <FILE>       Optional second checkpoint for side-by-side comparison
    --budget-ms <M>         Search time budget per step in ms, 0 for Pure RL only (default: 50)
    --threads <N>           CPU threads, capped at 16 (default: 12)
    --out-json <FILE>       Optional JSON output path
    --out-md <FILE>         Optional Markdown report output path

  icexiv-craft-rl bench-solvers [options]
    Benchmark RL (Pure, SH-Det, PUCT) against Craftimizer MCTS, Heuristic Expert,
    and Raphaël static macros on the 840-episode suite.
    --weights <FILE>        EXPV v5 checkpoint (default: artifacts/v1/craft-rl-v1.bin)
    --calibrated            Use CN 7.55 calibrated orb physics (default)
    --original-env          Use uncalibrated EXD orb weights
    --quick                 Run stratified 120-episode quick preview
    --mode <auto|F>         Step-cost mode: auto or fixed u in [0, 1] (default: auto)
    --fast-ms <M>           Fast SH-Det time budget in ms (default: 10)
    --budget-ms <M>         Main search time budget in ms (default: 50)
    --threads <N>           CPU threads, capped at 16 (default: 12)
    --out-json <FILE>       JSON output path (default: artifacts/v1/solver_benchmark.json)
    --out-md <FILE>         Markdown report path (default: artifacts/v1/solver_benchmark_report.md)

  icexiv-craft-rl perf-bench [options]
    Measure single-core inference latency, batch forward/backward throughput,
    PUCT search speed, and a short Gumbel AlphaZero round.
    --weights <FILE>        EXPV v5 checkpoint (default: artifacts/v1/craft-rl-v1.bin)
    --threads <N>           CPU threads, capped at 16 (default: 16)

  icexiv-craft-rl export-recipes --sqpack <DIR> [--out <FILE>]
    Extract FFXIV Recipe / RecipeLevelTable / GathererCrafterLvAdjustTable / Item / WKS
    Excel tables via icexiv-data from a local game/sqpack directory into a compact gzipped
    offline recipe snapshot (default: crates/craft-session/data/recipes.icexiv.gz).

  icexiv-craft-rl actor-v1 [options]
    Run multi-thread KataGo Playout-Cap self-play or Reanalyze over the 0-leakage 2.0-8.0+
    curriculum, streaming 880-byte v2 128d/38a records into .azshard format.
    --weights <FILE>        ICXV abi=1 (FP32/FP16) or EXPV v5 checkpoint (auto-detected by magic)
    --cold-start            Use uniform 38-action prior with M2 128d features_v1 (default if --weights omitted)
    --hidden <H>            Legacy EXPV fallback hidden width (default: 192)
    --blocks <B>            Legacy EXPV fallback ResBlocks (default: 3)
    --episodes <N>          Self-play episodes to generate (default: 64)
    --threads <N>           Rayon worker threads, 1..=64 (default: 28)
    --batch-size <B>        Cross-episode ICXV lockstep micro-batch size, 1..=8 (default: 8)
    --full-prob <P>         Playout-Cap full-search probability (default: 0.25)
    --full-sims <N>         Full-search simulation budget (default: 384)
    --fast-sims <N>         Fast-search simulation budget (default: 48)
    --c-scale <F>           Completed-Q transformation scale (default: 0.30)
    --u-search-min <F>      Search-internal anti-stalling u floor (default: 0.18; 0.0 for --on-policy-calib)
    --on-policy-calib       On-policy value-calibration mode (50% sims=64 / 50% sims=16, no noise, unbiased weights)
    --seed <S>              Deterministic base RNG seed (default: 189597875798017)
    --out-shard <FILE>      Output .azshard file path (default: artifacts/actor_v1/selfplay.azshard)
    --save-traj <FILE>      Optional .aztraj/.jsonl trajectory log for downstream full-search Reanalyze
    --reanalyze-traj <FILE> Reanalyze a saved .aztraj/.jsonl trajectory file with full Chance-Node search
    --reanalyze-sims <N>    Search sims per state for --reanalyze-traj, must be > 0 (default: 128)
    --refresh-value-only <FILE>
                            Explicit value-only refresh on a bare .azshard (updates v_mix ONLY;
                            never overwrites policy_target or is_full_search)
    --verify                Read back and validate every v2 record in --out-shard

  icexiv-craft-rl bc-teacher-v1 [options]
    Stage 0 zero-leakage safe BC teacher collector using strictly the built-in weight-free
    ExpertOnlineSolver::HeuristicMcts + ProgressFinishOracle over curriculum_v1 (.azshard).
    --out <FILE>            Output .azshard file path (default: artifacts/bc_teacher/stage0_bc.azshard)
    --episodes <N>          Teacher episodes to collect (default: 256)
    --seed <S>              Deterministic base RNG seed (default: 207249622859777)
    --threads <N>           Rayon worker threads, 1..=64 (default: 28)
    --sims <N>              Deterministic HeuristicMcts simulation cap per step (default: 192)
    --budget-ms <MS>        Per-step wall budget in ms when --sims is omitted (default: 6)
    --max-steps <N>         Episode step cap (default: 85)
    --verify                Read back and validate every v2 record in --out

  icexiv-craft-rl ppo-rollout-v1 [options]
    Stage 1 high-throughput 28T B=8 lockstep 0-sim Masked PPO rollout collector over
    0-leakage curriculum_v1, streaming 608-byte AZP1 records into .azppo format.
    --model <FILE>          ICXV abi=1 (FP32/FP16) or EXPV v5 checkpoint (alias: --weights)
    --cold-start            Use uniform 38-action prior (testing only)
    --out <FILE>            Output .azppo file path (default: artifacts/ppo_v1/rollout.azppo)
    --episodes <N>          PPO rollout episodes to generate (default: 4096)
    --seed <S>              Deterministic base RNG seed (default: 10514451726337)
    --threads <N>           Rayon worker threads, 1..=64 (default: 28)
    --batch-size <B>        Cross-episode ICXV lockstep micro-batch size, 1..=8 (default: 8)
    --temp <F>              Masked softmax sampling temperature (default: 1.0)
    --shaping-alpha <F>     Annealed dense quality shaping coefficient alpha*q_ratio^3 (default: 0.0)
    --bust-penalty <F>      Terminal reward penalty on durability-0 bust (default: -0.18)
    --trunc-penalty <F>     Terminal reward penalty on step-cap/horizon truncation (default: -0.18)
    --gae-lambda <F>        GAE lambda (default: 0.95)
    --verify                Read back and validate every 608B AZP1 record in --out

  icexiv-craft-rl val-ood-v1 [options]
    Evaluate an ICXV abi=1 / EXPV v5 checkpoint (or --cold-start uniform oracle) across the
    frozen 530-episode 11-bucket unseen OOD validation suite (0 overlap with benchmark holdout & curriculum_v1).
    --weights <FILE>        ICXV abi=1 (FP32/FP16) or EXPV v5 checkpoint (auto-detected by magic)
    --cold-start            Use uniform 38-action prior with M2 128d features_v1 (default if --weights omitted)
    --hidden <H>            Legacy EXPV fallback hidden width (default: 192)
    --blocks <B>            Legacy EXPV fallback ResBlocks (default: 3)
    --sims <N>              Chance-Node search sims per step, 0 for Pure Oracle (default: 48)
    --c-scale <F>           Completed-Q transformation scale (default: 0.30)
    --prod-engine <MODE>    Optional production ExpertOnlineSolver wall-clock mode:
                            pure-rl | rl-puct | rl-sh-det (overrides --sims / --c-scale)
    --budget-ms <MS>        Per-step wall-clock budget in ms for --prod-engine (default: 20)
    --search-threads <N>    Internal search threads per episode for --prod-engine (default: 1)
    --threads <N>           Rayon episode workers, 1..=64 (default: 28, or 1 in --prod-engine)
    --batch-size <B>        Cross-episode ICXV lockstep micro-batch size, 1..=8 (default: 8)
    --seed <S>              RNG seed (default: 20261227)
    --out-json <FILE>       Optional JSON report output path

  icexiv-craft-rl train-v2-afterstate [options]
    Single-stage pure-CPU 1-ply exact Bellman + TD(lambda) AVI trainer for v2-afterstate NNUE
    (v2.1: 296 -> 256 -> 64 -> 32 -> 2; v2.0 compat: 367 -> 256 -> 32 -> 32 -> 2).
    --activation <relu|screlu|leaky-relu>  Hidden activation (default: relu)
    --feature-version <v2.0|v2.1>          Feature layout version (default: v2.1)
    --h2 <32|64>            Second hidden layer width, multiple of 8 in 16..=128 (default: 64)
    --rounds <N>            Total AVI rounds (default: 200)
    --warmup-rounds <N>     Linear LR warmup rounds (default: 100)
    --episodes-per-round <N> Self-play episodes per round (default: 256)
    --sgd-steps <N>         AdamW SGD steps per round (default: 64)
    --batch-size <N>        Minibatch size (default: 256)
    --buffer-size <N>       Ring replay buffer capacity (default: 200000)
    --lr-start <F>          Initial learning rate after warmup (default: 1.5e-3)
    --lr-end <F>            Final exponential-decay learning rate (default: 1e-4)
    --weight-decay <F>      Decoupled AdamW weight decay on weights (default: 1e-4)
    --lambda-start <F>      Initial TD(lambda) (default: 0.95)
    --lambda-end <F>        Final TD(lambda) (default: 0.70)
    --eps-start <F>         Initial epsilon-greedy exploration (default: 0.20)
    --eps-end <F>           Final epsilon-greedy exploration (default: 0.04)
    --max-steps <N>         Episode max-steps truncation cap (default: 160)
    --boost-b4-no-robust <P> Additional sampling boost for 4c_B4_NoRobust (default: 0.05)
    --boost-lv50-64-no-manip <P> Additional sampling boost for Lv50-64 NoManip (default: 0.03)
    --threads <N>           CPU threads for self-play and parallel SGD, 1..=64 (default: 8)
    --seed <S>              RNG seed (default: 20261231)
    --init-weights <FILE>   Optional .axv2 checkpoint (supports named-block warm-start migration)
    --out <FILE>            Output .axv2 checkpoint path
    --metrics <FILE>        Optional JSONL metrics log path

  icexiv-craft-rl distill-pi-v2 [options]
    Route 4 pure-CPU policy distillation trainer for Pre-state PiTiny (256 -> 96 -> 48 -> 38,
    LeakyReLU(0.01), 121.8 KiB FP32) from a frozen AfterstateNnue value teacher (.axv2).
    --value-model <FILE>    Frozen AfterstateNnue .axv2 teacher path (required)
    --games <N>             Teacher self-play games to sample over curriculum_v1 (default: 32000)
    --epochs <N>            KL distillation epochs with cosine LR decay (default: 10)
    --batch-size <N>        Minibatch size for Rayon-parallel AdamW (default: 512)
    --temp <F>              Boltzmann softmax temperature T on exact Q values (default: 0.03)
    --two-ply-prob <P>      Fraction of states using exact 2-ply Expectimax Q targets (default: 0.25)
    --explore-eps <P>       Teacher rollout epsilon-greedy exploration rate (default: 0.08)
    --lr-start <F>          Initial learning rate after 5% warmup (default: 3e-3)
    --lr-end <F>            Final cosine-annealed learning rate (default: 1e-4)
    --weight-decay <F>      Decoupled AdamW weight decay (default: 1e-4)
    --boost-b4-no-robust <P> Additional sampling boost for 4c_B4_NoRobust (default: 0.05)
    --boost-lv50-64-no-manip <P> Additional sampling boost for Lv50-64 NoManip (default: 0.03)
    --threads <N>           CPU threads, 1..=64 (default: 8)
    --seed <S>              RNG seed (default: 20270101)
    --init-policy <FILE>    Optional .pxv2 checkpoint to warm-start from
    --out <FILE>            Output .pxv2 checkpoint path
    --metrics-out <FILE>    Optional JSONL epoch metrics log path

  icexiv-craft-rl exit-v2-hybrid [options]
    Stage 3 Hybrid-MCTS ExIt 2.1 alternating fine-tuning (100% deep search + V_as L2 anchor + PiTiny KL anchor).
    --value-model <FILE>    Starting AfterstateNnue .axv2 checkpoint (required)
    --policy-model <FILE>   Starting PiTiny .pxv2 checkpoint (required)
    --anchor-value-model <F> Optional explicit frozen Stage 1 V_as anchor path (default: --value-model)
    --anchor-policy-model <F> Optional explicit frozen Stage 2 PiTiny anchor path (default: --policy-model)
    --rounds <N>            ExIt 2.1 alternating rounds with global cosine decay (default: 3)
    --games <N>             HybridMcts self-play games per round (default: 12000)
    --fast-sims <N>         Fast-search sims cap when full-prob < 1.0 (default: 256)
    --full-sims <N>         Full-search sims cap for V_as + PiTiny targets (default: 256)
    --full-prob <P>         Probability of full-search step in [0, 1] (default: 1.0 = 100% deep search)
    --sims-per-step <N>     Fixed sims override (sets fast=full=N, full_prob=1.0)
    --anchor-ratio <P>      Optional legacy 1-ply/T=0.03 replay share in [0, 0.75] (default: 0.0)
    --value-l2-anchor <F>   L2 weight anchor regularization toward frozen Stage 1 V_as (default: 1e-3)
    --policy-anchor-kl <F>  Soft KL anchor weight toward frozen Stage 2 PiTiny (default: 0.03)
    --root-noise-eps <P>    Optional Dirichlet root prior noise on full-search steps (default: 0.0)
    --budget-ms <MS>        Per-step wall safety cap in ms (default: 5000)
    --lambda <F>            Reverse TD(lambda) mixing parameter (default: 0.75)
    --c-scale <F>           Completed-Q Q-transformation scale (default: 0.30)
    --visit-blend <P>       Root visit distribution blend with Completed-Q in [0, 1] (default: 0.20)
    --explore-eps <P>       Root action exploration probability (default: 0.05)
    --value-epochs <N>      Value fine-tuning epochs per round (default: 3)
    --value-batch-size <N>  Value minibatch size (default: 256)
    --value-lr-start <F>    Initial value fine-tuning LR (default: 6e-5)
    --value-lr-end <F>      Final cosine value LR (default: 1.5e-5)
    --policy-epochs <N>     Policy re-distillation epochs per round (default: 3)
    --policy-batch-size <N> Policy minibatch size (default: 512)
    --policy-lr-start <F>   Initial policy fine-tuning LR (default: 5e-4)
    --policy-lr-end <F>     Final cosine policy LR (default: 5e-5)
    --boost-b4-no-robust <P> Additional sampling boost for 4c_B4_NoRobust (default: 0.05)
    --boost-lv50-64-no-manip <P> Additional sampling boost for Lv50-64 NoManip (default: 0.03)
    --threads <N>           CPU threads for self-play and parallel SGD, 1..=64 (default: 8)
    --seed <S>              RNG seed (default: 20270301)
    --out-value <FILE>      Output fine-tuned .axv2 checkpoint path
    --out-policy <FILE>     Output fine-tuned .pxv2 checkpoint path
    --metrics-out <FILE>    Optional JSONL metrics log path

  icexiv-craft-rl val-ood-v2-afterstate [options]
    Evaluate a v2-afterstate .axv2 checkpoint (plus optional .pxv2 policy for hybrid-mcts)
    on the frozen 530-episode val_ood_v1 suite.
    --weights <FILE>        Experimental .axv2 or ICXV abi=2 .icxv checkpoint path (required)
    --policy <FILE>         Pre-state PiTiny .pxv2 policy checkpoint (optional when --weights is .icxv)
    --search <expectimax|afterstate-deep|hybrid|hybrid-mcts>  Search engine mode (default: expectimax)
    --budget-ms <MS>        Per-step wall-clock budget in ms (default: 20)
    --width <W>             B-Expectimax high-entropy candidate width (default: 12)
    --selective-top-k <K>   B-Expectimax selective 3-ply top-K count (default: 4)
    --deep-width <W>        B-Deep interior candidate width (default: 10)
    --deep-c-ucb <F>        B-Deep UCB exploration constant (default: 0.35)
    --hybrid-c-puct <F>     HybridMcts PUCT exploration constant (default: 1.05)
    --hybrid-fpu <F>        HybridMcts FPU reduction (default: 0.04)
    --hybrid-root-blend <F> HybridMcts root 1-ply V_as prior blend in [0, 1] (default: 0.25)
    --hybrid-max-mix <F>    HybridMcts fixed max/mean backup mix when --fixed-max-mix is set (default: 0.80)
    --no-tree-reuse         Disable HybridMcts 2-hop Root Advancement tree reuse
    --no-atm                Disable HybridMcts Zero-Debt Proportional ATM early stopping
    --no-closeout-cert      Disable 1-3 step deterministic Byregot closeout certificate
    --adaptive-max-mix      Enable visit-adaptive max_mix(N) = 0.25 + 0.70*N/(N+16) (default: off)
    --fixed-max-mix         Use fixed --hybrid-max-mix (default: on)
    --dag-tt                Enable fixed-size Afterstate-layer DAG transposition table (default: off)
    --no-dag-tt             Disable fixed-size Afterstate-layer DAG transposition table
    --threads <N>           Episode worker threads (default: 1 for uncontended wall-clock/RSS)
    --max-episodes <N>      Optional prefix cap for quick smoke checks (default: 530)
    --buckets <LIST>        Optional comma-separated bucket filter substrings (e.g. 4a,4c)
    --out-json <FILE>       Optional ValOodReport JSON output path

  icexiv-craft-rl export-icxv2 [options]
    Pack Route 4 (V_as .axv2 + PiTiny .pxv2) into a single ICXV abi=2 .icxv checkpoint
    (FP16 ~250 KiB on disk -> 491.5 KiB FP32 in RAM, SHA-256 + feature_blocks preserved).
    --value <FILE>          AfterstateNnue .axv2 input path (required)
    --policy <FILE>         Optional PiTiny .pxv2 input path (recommended for HybridMcts)
    --dtype <fp16|fp32>     2D matrix storage dtype; 1D biases always FP32 (default: fp16)
    --note <TEXT>           Optional JSON/text metadata note
    --out <FILE>            Output .icxv file path (required)

  icexiv-craft-rl bench-v2-afterstate [options]
    Microbenchmark single-leaf NNUE (+ optional PiTiny) latency (us), B-Expectimax vs B-Deep
    vs HybridMcts per-step throughput & expanded nodes, FP32 size, and Peak RSS.
    --weights <FILE>        Experimental .axv2 checkpoint path (required)
    --policy <FILE>         Optional PiTiny .pxv2 checkpoint to also benchmark HybridMcts
    --budget-ms <MS>        Per-step search budget in ms (default: 20)
    --width <W>             B-Expectimax candidate width (default: 12)
"
    );
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, key: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {key}"))
}

fn run_train_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = TrainConfig::default();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--init-weights" => {
                cfg.init_weights_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--out" => cfg.output_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--metrics" => cfg.metrics_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--hidden" => {
                cfg.target_hidden = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--blocks" => {
                cfg.target_blocks = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--align-episodes" => {
                cfg.align_episodes = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--align-epochs" => {
                cfg.align_epochs = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--orb-cal-mix" => {
                cfg.orb_cal_mix = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--iters" => {
                cfg.iters = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--episodes" => {
                cfg.episodes_per_iter = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sims-start" => {
                cfg.sims_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sims-end" => {
                cfg.sims_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--m" => {
                cfg.gumbel_m = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--c-scale" => {
                cfg.gumbel_c_scale = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lr-start" => {
                cfg.lr_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lr-end" => {
                cfg.lr_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sgd" => {
                cfg.sgd_steps_per_iter = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--batch-size" => {
                cfg.batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--anchor-kl" => {
                cfg.anchor_kl_coef = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--eval-interval" => {
                cfg.eval_interval = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--cal-episodes" => {
                cfg.cal_episodes = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            other => return Err(format!("unknown train argument: {other}")),
        }
        i += 1;
    }
    cfg.num_threads = cfg.num_threads.clamp(1, 16);
    run_train(&cfg).map(|_| ())
}

fn run_eval_cmd(args: &[String]) -> Result<(), String> {
    let mut weights = PathBuf::from(DEFAULT_WEIGHTS);
    let mut baseline: Option<PathBuf> = None;
    let mut budget_ms = 50u64;
    let mut num_threads = 12usize;
    let mut out_json: Option<PathBuf> = None;
    let mut out_md: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" => weights = PathBuf::from(next_val(args, &mut i, key)?),
            "--baseline" => baseline = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--budget-ms" => {
                budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--out-json" => out_json = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--out-md" => out_md = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            other => return Err(format!("unknown eval argument: {other}")),
        }
        i += 1;
    }
    num_threads = num_threads.clamp(1, 16);
    run_dual_env_eval(
        &weights,
        baseline.as_deref(),
        budget_ms,
        num_threads,
        out_json.as_deref(),
        out_md.as_deref(),
    )
    .map(|_| ())
}

fn run_bench_solvers_cmd(args: &[String]) -> Result<(), String> {
    let mut weights = PathBuf::from(DEFAULT_WEIGHTS);
    let mut calibrated = true;
    let mut quick = false;
    let mut mode = StepCostMode::Auto;
    let mut fast_budget_ms = 10u64;
    let mut main_budget_ms = 50u64;
    let mut num_threads = 12usize;
    let mut out_json: Option<PathBuf> = Some(PathBuf::from("artifacts/v1/solver_benchmark.json"));
    let mut out_md: Option<PathBuf> =
        Some(PathBuf::from("artifacts/v1/solver_benchmark_report.md"));
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" => weights = PathBuf::from(next_val(args, &mut i, key)?),
            "--original-env" => calibrated = false,
            "--calibrated" => calibrated = true,
            "--quick" => quick = true,
            "--mode" => {
                let m = next_val(args, &mut i, key)?;
                mode = if m.eq_ignore_ascii_case("auto") {
                    StepCostMode::Auto
                } else {
                    StepCostMode::Fixed(m.parse().map_err(|e| format!("{e}"))?)
                };
            }
            "--fast-ms" => {
                fast_budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--budget-ms" => {
                main_budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--out-json" => out_json = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--out-md" => out_md = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            other => return Err(format!("unknown bench-solvers argument: {other}")),
        }
        i += 1;
    }
    num_threads = num_threads.clamp(1, 16);
    run_bench_solvers(
        &weights,
        calibrated,
        quick,
        mode,
        fast_budget_ms,
        main_budget_ms,
        num_threads,
        out_json.as_deref(),
        out_md.as_deref(),
    )
    .map(|_| ())
}

fn run_perf_bench_cmd(args: &[String]) -> Result<(), String> {
    let mut weights_path = PathBuf::from(DEFAULT_WEIGHTS);
    let mut num_threads = 16usize;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" => weights_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--threads" => {
                num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            other => return Err(format!("unknown perf-bench argument: {other}")),
        }
        i += 1;
    }
    num_threads = num_threads.clamp(1, 16);
    run_perf_bench(&weights_path, num_threads)
}

fn run_export_recipes_cmd(args: &[String]) -> Result<(), String> {
    let mut sqpack_dir: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("crates/craft-session/data/recipes.icexiv.gz");
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--sqpack" => sqpack_dir = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--out" => out_path = PathBuf::from(next_val(args, &mut i, key)?),
            other => return Err(format!("unknown export-recipes argument: {other}")),
        }
        i += 1;
    }
    let sqpack = sqpack_dir
        .ok_or_else(|| "missing required argument: --sqpack <path/to/game/sqpack>".to_string())?;
    let db = RecipeDatabase::from_sqpack_dir(&sqpack)
        .map_err(|e| format!("failed to decode FFXIV SqPack at {}: {e}", sqpack.display()))?;
    let written = db
        .write_gzip_file(&out_path)
        .map_err(|e| format!("failed to write snapshot {}: {e}", out_path.display()))?;
    let cosmic_count = db.recipes().iter().filter(|r| r.is_cosmic).count();
    let ssh_count = db
        .recipes()
        .iter()
        .filter(|r| r.stellar_steady_hand_charges > 0)
        .count();
    println!(
        "Exported {} ({written} bytes gzipped): game_version={}, recipes={}, rlvls={}, items={}, cosmic={}, cosmic_ssh={}, good_175_tools={}, doh_main_hand_tools={}",
        out_path.display(),
        db.game_version(),
        db.recipes().len(),
        db.rlvls().len(),
        db.items().len(),
        cosmic_count,
        ssh_count,
        db.good_175_tool_ids().len(),
        db.doh_main_hand_tools().len(),
    );
    Ok(())
}

fn run_actor_v1_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = ActorV1Config::default();
    let mut weights_path: Option<PathBuf> = None;
    let mut cold_start = false;
    let mut hidden = 192usize;
    let mut blocks = 3usize;
    let mut out_shard = PathBuf::from("artifacts/actor_v1/selfplay.azshard");
    let mut save_traj: Option<PathBuf> = None;
    let mut reanalyze_traj: Option<PathBuf> = None;
    let mut refresh_value_only: Option<PathBuf> = None;
    let mut reanalyze_sims = 128u32;
    let mut verify = false;
    let mut full_prob_set = false;
    let mut full_sims_set = false;
    let mut fast_sims_set = false;
    let mut u_search_min_set = false;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" => weights_path = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--cold-start" => cold_start = true,
            "--hidden" => {
                hidden = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--blocks" => {
                blocks = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--episodes" => {
                cfg.episodes = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--batch-size" => {
                cfg.batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--full-prob" => {
                cfg.full_search_prob = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                full_prob_set = true;
            }
            "--full-sims" => {
                cfg.full_sims = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                full_sims_set = true;
            }
            "--fast-sims" => {
                cfg.fast_sims = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                fast_sims_set = true;
            }
            "--c-scale" => {
                cfg.c_scale = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--u-search-min" => {
                cfg.u_search_min = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                u_search_min_set = true;
            }
            "--on-policy-calib" => cfg.on_policy_calib = true,
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--out-shard" => out_shard = PathBuf::from(next_val(args, &mut i, key)?),
            "--save-traj" => save_traj = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--reanalyze-traj" => {
                reanalyze_traj = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--refresh-value-only" => {
                refresh_value_only = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--reanalyze-sims" => {
                reanalyze_sims = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--verify" => verify = true,
            other => return Err(format!("unknown actor-v1 argument: {other}")),
        }
        i += 1;
    }

    if reanalyze_traj.is_some() && refresh_value_only.is_some() {
        return Err(
            "conflicting actor-v1 modes: --reanalyze-traj and --refresh-value-only are mutually exclusive"
                .to_string(),
        );
    }
    if save_traj.is_some() && (reanalyze_traj.is_some() || refresh_value_only.is_some()) {
        return Err(
            "--save-traj is only valid during self-play and cannot be combined with --reanalyze-traj or --refresh-value-only"
                .to_string(),
        );
    }
    if reanalyze_traj.is_some() && reanalyze_sims == 0 {
        return Err("--reanalyze-sims must be > 0 for --reanalyze-traj".to_string());
    }

    if cfg.on_policy_calib {
        if !full_prob_set {
            cfg.full_search_prob = 0.50;
        }
        if !full_sims_set {
            cfg.full_sims = 64;
        }
        if !fast_sims_set {
            cfg.fast_sims = 16;
        }
        if !u_search_min_set {
            cfg.u_search_min = 0.0;
        }
    }

    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    cfg.batch_size = cfg.batch_size.clamp(1, 8);
    cfg.u_search_min = cfg.u_search_min.clamp(0.0, 1.0);
    let (oracle, oracle_desc) = ActorV1Oracle::load(
        weights_path.as_deref(),
        cold_start,
        hidden,
        blocks,
        cfg.seed,
    )?;
    println!(
        "actor-v1 oracle: {oracle_desc} | batch_size={} | c_scale={:.3} | u_search_min={:.2}",
        cfg.batch_size, cfg.c_scale, cfg.u_search_min
    );

    let (hdr, summary) = if let Some(tp) = reanalyze_traj.as_deref() {
        run_reanalyze_trajectories_with_u_search_min(
            &oracle,
            tp,
            &out_shard,
            reanalyze_sims,
            cfg.c_scale,
            cfg.u_search_min,
            cfg.num_threads,
            cfg.seed,
            cfg.batch_size,
        )?
    } else if let Some(sp) = refresh_value_only.as_deref() {
        run_refresh_shard_values_only(&oracle, sp, &out_shard, cfg.num_threads)?
    } else {
        run_actor_v1_self_play(&oracle, &cfg, &out_shard, save_traj.as_deref())?
    };

    println!(
        "actor-v1 done -> {} ({} bytes, {} records: full={}, fast={}) | eps={} | sims={} | wall={:.2}s | {:.0} sims/s | {:.1} rec/s | comp={:.2}% full={:.2}% util={:.4} steps={:.2}",
        out_shard.display(),
        summary.shard_bytes,
        hdr.num_records,
        summary.full_search_records,
        summary.fast_search_records,
        summary.episodes,
        summary.total_sims,
        summary.wall_secs,
        summary.sims_per_sec,
        summary.records_per_sec,
        summary.completion_rate * 100.0,
        summary.full_goal_rate * 100.0,
        summary.mean_utility,
        summary.mean_steps,
    );

    if verify {
        let (rhdr, rrecs) =
            read_shard_file(&out_shard).map_err(|e| format!("shard read-back failed: {e}"))?;
        if rhdr != hdr || rrecs.len() as u64 != hdr.num_records {
            return Err("shard header/count verification mismatch".to_string());
        }
        for (idx, rec) in rrecs.iter().enumerate() {
            rec.validate()
                .map_err(|e| format!("record {idx} validation failed: {e}"))?;
        }
        println!(
            "verified .azshard OK: magic=AZS1 v={} feat={} act={} records={} ({} bytes)",
            rhdr.version, rhdr.feature_dim, rhdr.num_actions, rhdr.num_records, summary.shard_bytes
        );
    }
    Ok(())
}

fn run_val_ood_v1_cmd(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<PathBuf> = None;
    let mut cold_start = false;
    let mut hidden = 192usize;
    let mut blocks = 3usize;
    let mut sims = 48u32;
    let mut c_scale = ChancePuctConfig::default().c_scale;
    let mut prod_engine: Option<ExpertSolverEngine> = None;
    let mut budget_ms = 20u64;
    let mut search_threads = 1usize;
    let mut num_threads: Option<usize> = None;
    let mut batch_size = 8usize;
    let mut seed = 20261227u64;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" => weights_path = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            "--cold-start" => cold_start = true,
            "--hidden" => {
                hidden = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--blocks" => {
                blocks = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sims" => {
                sims = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--c-scale" => {
                c_scale = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--prod-engine" => {
                let raw = next_val(args, &mut i, key)?.to_ascii_lowercase();
                prod_engine = Some(match raw.as_str() {
                    "pure-rl" | "pure_rl" | "purerl" => ExpertSolverEngine::PureRl,
                    "rl-puct" | "rl_puct" | "puct" => ExpertSolverEngine::RlPuct,
                    "rl-sh-det" | "rl_sh_det" | "sh-det" | "sh_det" | "shdet" => {
                        ExpertSolverEngine::RlShDet
                    }
                    other => {
                        return Err(format!(
                            "unknown --prod-engine `{other}` (expected pure-rl | rl-puct | rl-sh-det)"
                        ));
                    }
                });
            }
            "--budget-ms" => {
                budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--search-threads" => {
                search_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                num_threads = Some(
                    next_val(args, &mut i, key)?
                        .parse()
                        .map_err(|e| format!("{e}"))?,
                );
            }
            "--batch-size" => {
                batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--out-json" => out_json = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            other => return Err(format!("unknown val-ood-v1 argument: {other}")),
        }
        i += 1;
    }

    let report = if let Some(engine) = prod_engine {
        let wp = weights_path
            .as_deref()
            .ok_or_else(|| "--prod-engine requires --weights <FILE>".to_string())?;
        let ep_workers = num_threads.unwrap_or(1).clamp(1, 64);
        let s_threads = search_threads.clamp(1, 16);
        println!(
            "val-ood-v1 prod ExpertOnlineSolver: weights={} | engine={engine:?} | budget_ms={budget_ms} | search_threads={s_threads} | episode_workers={ep_workers}",
            wp.display()
        );
        run_val_ood_v1_prod_eval(wp, engine, budget_ms, s_threads, ep_workers)?
    } else {
        let threads = num_threads.unwrap_or(28).clamp(1, 64);
        batch_size = batch_size.clamp(1, 8);
        let (oracle, oracle_desc) =
            ActorV1Oracle::load(weights_path.as_deref(), cold_start, hidden, blocks, seed)?;
        println!(
            "val-ood-v1 oracle: {oracle_desc} | sims/step={sims} | c_scale={c_scale:.3} | threads={threads} | batch_size={batch_size}"
        );
        run_val_ood_v1_eval_with_options(&oracle, sims, c_scale, threads, batch_size)
    };
    print!("{}", report.format_table());

    if let Some(jp) = out_json {
        if let Some(parent) = jp.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(&jp, json).map_err(|e| e.to_string())?;
        println!("Saved val-ood-v1 JSON report to {}", jp.display());
    }
    Ok(())
}

fn run_bc_teacher_v1_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = BcTeacherConfig::default();
    let mut out_shard = PathBuf::from("artifacts/bc_teacher/stage0_bc.azshard");
    let mut budget_ms_set = false;
    let mut sims_set = false;
    let mut verify = false;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--out" | "--out-shard" => out_shard = PathBuf::from(next_val(args, &mut i, key)?),
            "--episodes" => {
                cfg.episodes = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sims" => {
                let v: u32 = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                cfg.sims = Some(v.max(1));
                sims_set = true;
            }
            "--budget-ms" => {
                cfg.budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                budget_ms_set = true;
            }
            "--max-steps" => {
                cfg.max_steps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--verify" => verify = true,
            other => return Err(format!("unknown bc-teacher-v1 argument: {other}")),
        }
        i += 1;
    }

    if budget_ms_set && !sims_set {
        cfg.sims = None;
    }
    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    cfg.budget_ms = cfg.budget_ms.max(1);
    cfg.max_steps = cfg.max_steps.clamp(16, 160);

    let mode_desc = match cfg.sims {
        Some(s) => format!("sims={s}"),
        None => format!("budget_ms={}", cfg.budget_ms),
    };
    println!(
        "bc-teacher-v1: weight-free ExpertOnlineSolver::HeuristicMcts + ProgressFinishOracle | episodes={} | threads={} | {mode_desc} | max_steps={}",
        cfg.episodes, cfg.num_threads, cfg.max_steps
    );
    let (hdr, summary) = run_bc_teacher_v1(&cfg, &out_shard)?;
    println!(
        "bc-teacher-v1 done -> {} ({} bytes, {} records: full={}, fast={}) | eps={} | sims={} | elapsed_s={:.2} | {:.0} sims/s | {:.1} rec/s | comp={:.2}% full={:.2}% util={:.4} steps={:.2}",
        out_shard.display(),
        summary.shard_bytes,
        hdr.num_records,
        summary.full_search_records,
        summary.fast_search_records,
        summary.episodes,
        summary.total_sims,
        summary.wall_secs,
        summary.sims_per_sec,
        summary.records_per_sec,
        summary.completion_rate * 100.0,
        summary.full_goal_rate * 100.0,
        summary.mean_utility,
        summary.mean_steps,
    );

    if verify {
        let (rhdr, rrecs) =
            read_shard_file(&out_shard).map_err(|e| format!("bc shard read-back failed: {e}"))?;
        if rhdr != hdr || rrecs.len() as u64 != hdr.num_records {
            return Err("bc shard header/count verification mismatch".to_string());
        }
        for (idx, rec) in rrecs.iter().enumerate() {
            rec.validate()
                .map_err(|e| format!("bc record {idx} validation failed: {e}"))?;
        }
        println!(
            "verified bc .azshard OK: magic=AZS1 v={} feat={} act={} records={} ({} bytes)",
            rhdr.version, rhdr.feature_dim, rhdr.num_actions, rhdr.num_records, summary.shard_bytes
        );
    }
    Ok(())
}

fn run_ppo_rollout_v1_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = PpoRolloutConfig::default();
    let mut model_path: Option<PathBuf> = None;
    let mut cold_start = false;
    let mut out_ppo = PathBuf::from("artifacts/ppo_v1/rollout.azppo");
    let mut verify = false;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--model" | "--weights" => {
                model_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--cold-start" => cold_start = true,
            "--out" => out_ppo = PathBuf::from(next_val(args, &mut i, key)?),
            "--episodes" => {
                cfg.episodes = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--batch-size" => {
                cfg.batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--temp" => {
                cfg.temp = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--shaping-alpha" => {
                cfg.shaping_alpha = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--bust-penalty" => {
                cfg.bust_penalty = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--trunc-penalty" => {
                cfg.trunc_penalty = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--gae-lambda" => {
                cfg.gae_lambda = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--verify" => verify = true,
            other => return Err(format!("unknown ppo-rollout-v1 argument: {other}")),
        }
        i += 1;
    }

    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    cfg.batch_size = cfg.batch_size.clamp(1, 8);
    let (oracle, oracle_desc) =
        ActorV1Oracle::load(model_path.as_deref(), cold_start, 192, 3, cfg.seed)?;
    println!(
        "ppo-rollout-v1 oracle: {oracle_desc} | episodes={} | threads={} | batch_size={} | temp={:.3} | shaping_alpha={:.3} | bust={:.3} | trunc={:.3}",
        cfg.episodes,
        cfg.num_threads,
        cfg.batch_size,
        cfg.temp,
        cfg.shaping_alpha,
        cfg.bust_penalty,
        cfg.trunc_penalty
    );
    let (hdr, summary) = run_ppo_rollout_v1(&oracle, &cfg, &out_ppo)?;
    println!(
        "ppo-rollout-v1 done -> {} ({} bytes, {} records) | eps={} | elapsed_s={:.2} | {:.1} eps/s | {:.1} rec/s | comp={:.2}% full={:.2}% util={:.4} steps={:.2} | breaks={} timeouts={}",
        out_ppo.display(),
        summary.file_bytes,
        hdr.record_count,
        summary.episodes,
        summary.wall_secs,
        summary.episodes_per_sec,
        summary.records_per_sec,
        summary.completion_rate * 100.0,
        summary.full_goal_rate * 100.0,
        summary.mean_utility,
        summary.mean_steps,
        summary.breaks,
        summary.timeouts,
    );

    if verify {
        let (rhdr, rrecs) =
            read_ppo_file(&out_ppo).map_err(|e| format!("azppo read-back failed: {e}"))?;
        if rhdr != hdr || rrecs.len() as u64 != hdr.record_count {
            return Err("azppo header/count verification mismatch".to_string());
        }
        for (idx, rec) in rrecs.iter().enumerate() {
            rec.validate()
                .map_err(|e| format!("azppo record {idx} validation failed: {e}"))?;
        }
        println!(
            "verified .azppo OK: magic=AZP1 v={} rec_bytes={} feat={} act={} records={} ({} bytes)",
            rhdr.version,
            rhdr.record_bytes,
            rhdr.feature_dim,
            rhdr.num_actions,
            rhdr.record_count,
            summary.file_bytes
        );
    }
    Ok(())
}

fn run_train_v2_afterstate_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = AviTrainConfig::default();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--activation" => {
                cfg.activation = AfterstateActivation::parse(next_val(args, &mut i, key)?)?;
            }
            "--feature-version" | "--feat-ver" => {
                cfg.feature_version =
                    craft_rl::AfterstateFeatureVersion::parse(next_val(args, &mut i, key)?)?;
            }
            "--h2" | "--h2-dim" => {
                let h2: usize = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                if !(16..=craft_rl::NNUE_MAX_H2_DIM).contains(&h2) || !h2.is_multiple_of(8) {
                    return Err(format!(
                        "--h2 must be a multiple of 8 in 16..={}, got {h2}",
                        craft_rl::NNUE_MAX_H2_DIM
                    ));
                }
                cfg.h2_dim = h2;
            }
            "--warmup-rounds" => {
                cfg.warmup_rounds = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            "--weight-decay" | "--wd" => {
                cfg.weight_decay = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
            }
            "--rounds" => {
                cfg.rounds = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--episodes-per-round" | "--episodes" => {
                cfg.episodes_per_round = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sgd-steps" | "--sgd" => {
                cfg.sgd_steps_per_round = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--batch-size" => {
                cfg.batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--buffer-size" => {
                cfg.buffer_capacity = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lr-start" => {
                cfg.lr_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lr-end" => {
                cfg.lr_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lambda-start" => {
                cfg.lambda_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lambda-end" => {
                cfg.lambda_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--eps-start" => {
                cfg.eps_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--eps-end" => {
                cfg.eps_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--max-steps" => {
                cfg.max_steps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--delin-cost" => {
                cfg.delin_cost_max = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--boost-b4-no-robust" => {
                cfg.curriculum_boost.b4_no_robust_boost = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--boost-lv50-64-no-manip" => {
                cfg.curriculum_boost.lv50_64_no_manip_boost = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--init-weights" => {
                cfg.init_weights = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--out" => cfg.output_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--metrics" => cfg.metrics_path = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            other => return Err(format!("unknown train-v2-afterstate argument: {other}")),
        }
        i += 1;
    }

    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    println!(
        "train-v2-afterstate: feat={} ({}d) h2={} act={} rounds={} warmup={} eps/round={} sgd/round={} batch={} buf={} threads={} lr={:.2e}->{:.2e} wd={:.1e} lam={:.2}->{:.2} boost=(4c:{:.0}%,lv50:{:.0}%) out={}",
        cfg.feature_version.name(),
        cfg.feature_version.feature_dim(),
        cfg.h2_dim,
        cfg.activation.name(),
        cfg.rounds,
        cfg.warmup_rounds,
        cfg.episodes_per_round,
        cfg.sgd_steps_per_round,
        cfg.batch_size,
        cfg.buffer_capacity,
        cfg.num_threads,
        cfg.lr_start,
        cfg.lr_end,
        cfg.weight_decay,
        cfg.lambda_start,
        cfg.lambda_end,
        cfg.curriculum_boost.b4_no_robust_boost * 100.0,
        cfg.curriculum_boost.lv50_64_no_manip_boost * 100.0,
        cfg.output_path.display(),
    );
    let summary = run_avi_train(&cfg)?;
    println!(
        "train-v2-afterstate done -> {} | episodes={} | sgd_steps={} | selfplay={:.2}s | sgd={:.2}s | wall={:.2}s",
        cfg.output_path.display(),
        summary.total_episodes,
        summary.total_sgd_steps,
        summary.selfplay_secs,
        summary.sgd_secs,
        summary.wall_secs,
    );
    Ok(())
}

fn run_distill_pi_v2_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = DistillPiV2Config::default();
    let mut has_value_model = false;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--value-model" | "--weights" | "--teacher" => {
                cfg.value_model_path = PathBuf::from(next_val(args, &mut i, key)?);
                has_value_model = true;
            }
            "--games" | "--episodes" => {
                cfg.games = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--epochs" => {
                cfg.epochs = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--batch-size" => {
                cfg.batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--temp" | "--temperature" => {
                cfg.temperature = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--two-ply-prob" => {
                cfg.two_ply_prob = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--explore-eps" => {
                cfg.explore_eps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lr-start" => {
                cfg.lr_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lr-end" => {
                cfg.lr_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--weight-decay" => {
                cfg.weight_decay = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--max-steps" => {
                cfg.max_steps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--delin-cost" => {
                cfg.delin_cost_max = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--boost-b4-no-robust" => {
                cfg.curriculum_boost.b4_no_robust_boost = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--boost-lv50-64-no-manip" => {
                cfg.curriculum_boost.lv50_64_no_manip_boost = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--init-policy" => {
                cfg.init_policy = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            "--out" => cfg.output_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--metrics-out" | "--metrics" => {
                cfg.metrics_path = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            other => return Err(format!("unknown distill-pi-v2 argument: {other}")),
        }
        i += 1;
    }

    if !has_value_model {
        return Err("distill-pi-v2 requires --value-model <FILE.axv2>".to_string());
    }
    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    let summary = run_distill_pi_v2(&cfg)?;
    println!(
        "distill-pi-v2 done -> {} | games={} | samples={} (2-ply={}) | sampling={:.2}s | train={:.2}s | wall={:.2}s",
        cfg.output_path.display(),
        summary.games_sampled,
        summary.total_samples,
        summary.two_ply_samples,
        summary.sampling_secs,
        summary.train_secs,
        summary.wall_secs,
    );
    Ok(())
}

fn run_exit_v2_hybrid_cmd(args: &[String]) -> Result<(), String> {
    let mut cfg = ExitHybridConfig::default();
    let mut has_value_model = false;
    let mut has_policy_model = false;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--value-model" | "--weights" => {
                cfg.value_model_path = PathBuf::from(next_val(args, &mut i, key)?);
                has_value_model = true;
            }
            "--policy-model" | "--policy" => {
                cfg.policy_model_path = PathBuf::from(next_val(args, &mut i, key)?);
                has_policy_model = true;
            }
            "--anchor-value-model" => {
                cfg.anchor_value_model_path = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            "--anchor-policy-model" => {
                cfg.anchor_policy_model_path = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            "--rounds" => {
                cfg.rounds = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--games" | "--episodes" => {
                cfg.games_per_round = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--fast-sims" => {
                cfg.fast_sims = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--full-sims" => {
                cfg.full_sims = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--full-prob" => {
                cfg.full_prob = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--sims-per-step" | "--sims" => {
                let s: u32 = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                cfg.sims_per_step = s;
                cfg.fast_sims = s;
                cfg.full_sims = s;
                cfg.full_prob = 1.0;
            }
            "--anchor-ratio" => {
                cfg.anchor_ratio = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--value-l2-anchor" => {
                cfg.value_l2_anchor = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--policy-anchor-kl" => {
                cfg.policy_anchor_kl = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--root-noise-eps" => {
                cfg.root_noise_eps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--budget-ms" => {
                cfg.budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--lambda" => {
                cfg.lambda = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--c-scale" => {
                cfg.c_scale = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--visit-blend" => {
                cfg.visit_blend = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--explore-eps" => {
                cfg.explore_eps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--max-steps" => {
                cfg.max_steps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--delin-cost" => {
                cfg.delin_cost_max = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--selfplay-cond-duel" => cfg.selfplay_cond_duel = true,
            "--no-selfplay-cond-duel" => cfg.selfplay_cond_duel = false,
            "--selfplay-neyman-voi" => cfg.selfplay_neyman_voi = true,
            "--no-selfplay-neyman-voi" => cfg.selfplay_neyman_voi = false,
            "--value-epochs" => {
                cfg.value_epochs = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--value-batch-size" => {
                cfg.value_batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--value-lr-start" => {
                cfg.value_lr_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--value-lr-end" => {
                cfg.value_lr_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--value-weight-decay" => {
                cfg.value_weight_decay = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--policy-epochs" => {
                cfg.policy_epochs = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--policy-batch-size" => {
                cfg.policy_batch_size = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--policy-lr-start" => {
                cfg.policy_lr_start = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--policy-lr-end" => {
                cfg.policy_lr_end = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--policy-weight-decay" => {
                cfg.policy_weight_decay = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--boost-b4-no-robust" => {
                cfg.curriculum_boost.b4_no_robust_boost = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--boost-lv50-64-no-manip" => {
                cfg.curriculum_boost.lv50_64_no_manip_boost = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--seed" => {
                cfg.seed = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--out-value" => cfg.out_value_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--out-policy" => cfg.out_policy_path = PathBuf::from(next_val(args, &mut i, key)?),
            "--metrics-out" | "--metrics" => {
                cfg.metrics_path = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            other => return Err(format!("unknown exit-v2-hybrid argument: {other}")),
        }
        i += 1;
    }

    if !has_value_model {
        return Err("exit-v2-hybrid requires --value-model <FILE.axv2>".to_string());
    }
    if !has_policy_model {
        return Err("exit-v2-hybrid requires --policy-model <FILE.pxv2>".to_string());
    }
    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    let summary = run_exit_v2_hybrid(&cfg)?;
    println!(
        "exit-v2-hybrid done -> V={} Pi={} | games={} | val_samples={} | pi_samples={} | wall={:.2}s",
        cfg.out_value_path.display(),
        cfg.out_policy_path.display(),
        summary.total_games,
        summary.total_value_samples,
        summary.total_policy_samples,
        summary.wall_secs,
    );
    Ok(())
}

fn run_val_ood_v2_afterstate_cmd(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<PathBuf> = None;
    let mut cfg = ValOodV2AfterstateConfig::default();
    let mut out_json: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" | "--model" | "--value-model" => {
                weights_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--policy" => {
                cfg.policy_path = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            "--search" => {
                cfg.search_mode = AfterstateSearchMode::parse(next_val(args, &mut i, key)?)?;
            }
            "--budget-ms" => {
                cfg.budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--max-eval-steps" => {
                cfg.max_eval_steps = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--width" => {
                cfg.width = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--selective-top-k" => {
                cfg.selective_top_k = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--deep-width" => {
                cfg.deep_interior_width = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--deep-c-ucb" => {
                cfg.deep_c_ucb = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--hybrid-c-puct" => {
                cfg.hybrid_c_puct = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--hybrid-fpu" => {
                cfg.hybrid_fpu_reduction = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--hybrid-root-blend" => {
                cfg.hybrid_root_1ply_blend = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--hybrid-max-mix" => {
                cfg.hybrid_max_mix = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--no-tree-reuse" => cfg.enable_tree_reuse = false,
            "--no-atm" => cfg.enable_adaptive_time = false,
            "--no-closeout-cert" => cfg.enable_closeout_cert = false,
            "--adaptive-max-mix" => cfg.enable_adaptive_max_mix = true,
            "--fixed-max-mix" => cfg.enable_adaptive_max_mix = false,
            "--dag-tt" => cfg.enable_dag_tt = true,
            "--no-dag-tt" => cfg.enable_dag_tt = false,
            "--cond-duel" => cfg.enable_cond_duel = true,
            "--no-cond-duel" => cfg.enable_cond_duel = false,
            "--neyman-voi" => cfg.enable_neyman_voi = true,
            "--no-neyman-voi" => cfg.enable_neyman_voi = false,
            "--jit-hs" => cfg.enable_jit_hs = true,
            "--no-jit-hs" => cfg.enable_jit_hs = false,
            "--threads" => {
                cfg.num_threads = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--max-episodes" => {
                let n: usize = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                cfg.max_episodes = Some(n.max(1));
            }
            "--buckets" | "--bucket" => {
                cfg.bucket_filter = Some(next_val(args, &mut i, key)?.to_string());
            }
            "--out-json" => out_json = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            other => return Err(format!("unknown val-ood-v2-afterstate argument: {other}")),
        }
        i += 1;
    }

    let wp = weights_path
        .as_deref()
        .ok_or_else(|| "val-ood-v2-afterstate requires --weights <FILE>".to_string())?;
    cfg.num_threads = cfg.num_threads.clamp(1, 64);
    println!(
        "val-ood-v2-afterstate: weights={} | policy={} | search={} | budget_ms={} | width={} | jit_hs={} | threads={}",
        wp.display(),
        cfg.policy_path
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_string()),
        cfg.search_mode.name(),
        cfg.budget_ms,
        cfg.width,
        cfg.enable_jit_hs,
        cfg.num_threads,
    );
    let report = run_val_ood_v2_afterstate(wp, &cfg)?;
    print!("{}", report.format_table());
    if let Some(jp) = out_json {
        if let Some(parent) = jp.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(&jp, json).map_err(|e| e.to_string())?;
        println!(
            "Saved val-ood-v2-afterstate JSON report to {}",
            jp.display()
        );
    }
    Ok(())
}

fn run_bench_v2_afterstate_cmd(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<PathBuf> = None;
    let mut policy_path: Option<PathBuf> = None;
    let mut budget_ms = 20u64;
    let mut width = 12usize;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" | "--model" | "--value-model" => {
                weights_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--policy" => {
                policy_path = Some(PathBuf::from(next_val(args, &mut i, key)?));
            }
            "--budget-ms" => {
                budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--width" => {
                width = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            other => return Err(format!("unknown bench-v2-afterstate argument: {other}")),
        }
        i += 1;
    }
    let wp = weights_path
        .as_deref()
        .ok_or_else(|| "bench-v2-afterstate requires --weights <FILE>".to_string())?;
    run_bench_v2_afterstate(wp, policy_path.as_deref(), budget_ms, width)
}

fn run_export_icxv2_cmd(args: &[String]) -> Result<(), String> {
    let mut value_path: Option<PathBuf> = None;
    let mut policy_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut dtype = WeightDtype::Fp16;
    let mut note: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--value" | "--value-model" | "--weights" => {
                value_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--policy" | "--policy-model" => {
                policy_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--dtype" => {
                dtype = match next_val(args, &mut i, key)?.to_ascii_lowercase().as_str() {
                    "fp16" | "f16" => WeightDtype::Fp16,
                    "fp32" | "f32" => WeightDtype::Fp32,
                    other => return Err(format!("invalid --dtype `{other}` (expected fp16|fp32)")),
                };
            }
            "--note" => note = Some(next_val(args, &mut i, key)?.to_string()),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, key)?)),
            other => return Err(format!("unknown export-icxv2 argument: {other}")),
        }
        i += 1;
    }

    let vp = value_path.ok_or_else(|| "export-icxv2 requires --value <FILE.axv2>".to_string())?;
    let op = out_path.ok_or_else(|| "export-icxv2 requires --out <FILE.icxv>".to_string())?;

    let v_model = AfterstateNnue::load_from_file(&vp)?;
    let pi_model = match policy_path.as_deref() {
        Some(pp) => Some(PiTiny::load_from_file(pp)?),
        None => None,
    };

    let meta_json = serde_json::json!({
        "format": "icxv",
        "abi_version": 2,
        "dtype": match dtype { WeightDtype::Fp16 => "fp16", _ => "fp32" },
        "value_source": vp.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        "policy_source": policy_path.as_deref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().into_owned()),
        "note": note.unwrap_or_default(),
    })
    .to_string();

    let ckpt = IcxvCheckpointV2::from_models(
        &v_model,
        pi_model.as_ref(),
        dtype,
        HybridSearchDefaults::default(),
        Some(meta_json),
    )
    .map_err(|e| e.to_string())?;
    ckpt.save_to_file(&op)?;

    // Strict read-back verification + FP16 numerical drift check
    let raw = std::fs::read(&op).map_err(|e| format!("re-read {}: {e}", op.display()))?;
    let AnyIcxvCheckpoint::V2(reloaded) =
        AnyIcxvCheckpoint::from_bytes(&raw).map_err(|e| e.to_string())?
    else {
        return Err("exported file did not parse back as ICXV abi=2".to_string());
    };
    let sha_hex: String = reloaded.sha256.iter().map(|b| format!("{b:02x}")).collect();

    let spec = craft_sim::damaged_waterway_component_preset(&craft_sim::CrafterProfile::default());
    let st = craft_sim::ExpertState::initial(&spec);
    let v_ctx = AfterstateStaticContext::new(
        &spec,
        spec.effective_quality_tiers(),
        spec.effective_utility_weights(),
        0.5,
        false,
    );
    let af = AfterstateV2 {
        state: st,
        next_orb_mode: NextOrbMode::FreshStatic,
    };
    let dyn_f =
        encode_afterstate_dynamic_versioned(v_model.feature_version, &af, &spec, &v_ctx, None, 85);
    let v0 = v_model.eval_sparse_with_dueling(&v_model.prepare_static(&v_ctx), &dyn_f);
    let v1 = reloaded
        .value_model
        .eval_sparse_with_dueling(&reloaded.value_model.prepare_static(&v_ctx), &dyn_f);
    let dv = (v0.value.v_craft - v1.value.v_craft).abs();
    let ds = (v0.value.seconds - v1.value.seconds).abs();
    let max_dduel = v0
        .d_raw
        .iter()
        .zip(v1.d_raw.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let mut max_logit_diff = 0.0f32;
    if let (Some(p0), Some(p1)) = (pi_model.as_ref(), reloaded.policy_model.as_ref()) {
        let pi_ctx = StaticFeatureContextV2::from_spec(&spec, 0.5, false);
        let dyn_p = pi_ctx.encode_state_dynamic_sparse(&st, None);
        let l0 = p0.eval_sparse_logits(&p0.prepare_static(&pi_ctx), &dyn_p);
        let l1 = p1.eval_sparse_logits(&p1.prepare_static(&pi_ctx), &dyn_p);
        max_logit_diff = l0
            .iter()
            .zip(l1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
    }

    let ram_bytes = reloaded.value_model.instance_fp32_weight_bytes()
        + reloaded
            .policy_model
            .as_ref()
            .map_or(0, |_| PiTiny::fp32_weight_bytes());
    println!(
        "export-icxv2 OK -> {} | disk={} B ({:.2} KiB) | ram_fp32={} B ({:.2} KiB) | sha256={} | drift: dv={:.2e} ds={:.2e}s max_dduel={:.2e} max_dlogit={:.2e} | v_blocks={} pi_blocks={}",
        op.display(),
        raw.len(),
        raw.len() as f64 / 1024.0,
        ram_bytes,
        ram_bytes as f64 / 1024.0,
        sha_hex,
        dv,
        ds,
        max_dduel,
        max_logit_diff,
        reloaded.value_model.metadata.feature_blocks.len(),
        reloaded
            .policy_model
            .as_ref()
            .map_or(0, |p| p.metadata.feature_blocks.len()),
    );
    Ok(())
}

fn run_probe_v2_cmd(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut games = 40usize;
    let mut budget_ms = 20u64;
    let mut step_cost_u = 0.5f32;
    let mut enable_jit_hs = true;
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--weights" | "--model" => {
                model_path = Some(PathBuf::from(next_val(args, &mut i, key)?))
            }
            "--games" => {
                games = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--budget-ms" => {
                budget_ms = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--u" | "--step-cost-u" => {
                step_cost_u = next_val(args, &mut i, key)?
                    .parse()
                    .map_err(|e| format!("{e}"))?
            }
            "--jit-hs" => enable_jit_hs = true,
            "--no-jit-hs" => enable_jit_hs = false,
            other => return Err(format!("unknown probe-v2 argument: {other}")),
        }
        i += 1;
    }
    let mp = model_path.ok_or_else(|| "probe-v2 requires --model <FILE.icxv>".to_string())?;
    run_probe_v2(&mp, games, budget_ms, step_cost_u, enable_jit_hs)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        std::process::exit(1);
    };

    let res = match cmd {
        "train" => run_train_cmd(&args[1..]),
        "eval" => run_eval_cmd(&args[1..]),
        "bench-solvers" => run_bench_solvers_cmd(&args[1..]),
        "perf-bench" => run_perf_bench_cmd(&args[1..]),
        "export-recipes" => run_export_recipes_cmd(&args[1..]),
        "actor-v1" => run_actor_v1_cmd(&args[1..]),
        "bc-teacher-v1" => run_bc_teacher_v1_cmd(&args[1..]),
        "ppo-rollout-v1" => run_ppo_rollout_v1_cmd(&args[1..]),
        "val-ood-v1" => run_val_ood_v1_cmd(&args[1..]),
        "train-v2-afterstate" => run_train_v2_afterstate_cmd(&args[1..]),
        "distill-pi-v2" => run_distill_pi_v2_cmd(&args[1..]),
        "exit-v2-hybrid" => run_exit_v2_hybrid_cmd(&args[1..]),
        "val-ood-v2-afterstate" => run_val_ood_v2_afterstate_cmd(&args[1..]),
        "bench-v2-afterstate" => run_bench_v2_afterstate_cmd(&args[1..]),
        "export-icxv2" => run_export_icxv2_cmd(&args[1..]),
        "probe-v2" => run_probe_v2_cmd(&args[1..]),
        "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other}")),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
