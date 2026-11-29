# Results, logs and checkpoints

The result files, run logs and checkpoints behind the paper's tables, figures and reported numbers, as produced by `src/run_all.py` on the hardware described in the top-level README.

- `json/`: one file per `run_all.py` stage output. These files are unmodified copies of what the stages wrote.
- `logs/`: the console log of each stage, as `run_all.py` teed it. Terminal noise has been removed (progress-bar redraws, ANSI colour codes, Hugging Face HTTP request lines), and local absolute paths in warning messages are shortened to paths relative to the repository or to `site-packages\`. No line that reports a result was changed or dropped.
- `ckpt/`: the 95 trained models (about 2.2 GB) as PyTorch `state_dict` files, unmodified. Files starting with `gated_film` or `gru` are update cells and files starting with `student_` are the student baselines; `_seed<N>` gives the seed, and the middle of the name gives the teacher or variant (e.g. `bge`, `dom`, `qwen3_4b`, `u4full`) and the unroll length. A cell file without a seed suffix is the copy of seed 41 that `distill.py` also writes, which `run_all.py` uses as the default checkpoint. Five files exceed 100 MB (the four `gated_film_qwen3_4b_unroll1*.pt` and `gated_film_mpnetXL_unroll1.pt`).

These files live outside `src/experiments/results/` on purpose. `run_all.py` treats a stage as done when its output file exists, so a fresh clone still runs every stage. To check a re-run against the paper, compare `src/experiments/results/<file>` with `results/json/<file>`.

## Files

Stage names and descriptions are taken from `src/run_all.py` (`python run_all.py --list` lists the stages and their outputs). A dash in the Log column means no log was kept for that stage.

| File | Stage | Log | What it holds (stage description) |
|---|---|---|---|
| `beir.json` | `beir` | `beir.log` | SciFact (BEIR) retrieval with incrementally embedded queries |
| `beir_arguana.json` | `beir_arguana` | `beir_arguana.log` | ArguAna (BEIR): long real queries past the horizon |
| `beir_arguana_bge.json` | `arguana_bge` | `arguana_bge.log` | ArguAna full split under the bge teacher |
| `beir_arguana_depth.json` | `arguana_depth` | `arguana_depth.log` | ArguAna depth ladder: is the null depth or dataset? |
| `beir_arguana_e5.json` | `arguana_e5` | `arguana_e5.log` | ArguAna full split under the e5 teacher |
| `beir_arguana_ksweep.json` | `arguana_ksweep` | `arguana_ksweep.log` | ArguAna K-sweep: is the tie depth or cadence density? |
| `beir_arguana_mpnet.json` | `arguana_mpnet` | `arguana_mpnet.log` | ArguAna full split under the mpnet teacher |
| `beir_bge.json` | `beir_bge` | `beir_bge.log` | SciFact retrieval under the bge-base teacher |
| `beir_dom.json` | `beir_dom` | `beir_dom.log` | SciFact retrieval with the in-domain cell |
| `beir_dom_disjoint.json` | `beir_dom_dis` | `beir_dom_dis.log` | SciFact retrieval with the disjoint in-domain cell |
| `beir_dom_fiqa.json` | `beir_dom_fiqa` | `beir_dom_fiqa.log` | FiQA retrieval with the FiQA in-domain cell |
| `beir_e5.json` | `beir_e5` | `beir_e5.log` | SciFact retrieval under the e5-base-v2 teacher |
| `beir_fiqa.json` | `beir_fiqa` | `beir_fiqa.log` | FiQA (BEIR) retrieval, second domain (full 648 queries) |
| `beir_fiqa_bge.json` | `beir_fiqa_bge` | `beir_fiqa_bge.log` | FiQA under the bge-base teacher |
| `beir_fiqa_e5.json` | `beir_fiqa_e5` | `beir_fiqa_e5.log` | FiQA under the e5-base-v2 teacher |
| `beir_fiqa_gte.json` | `beir_fiqa_gte` | `beir_fiqa_gte.log` | FiQA under the gte-large teacher |
| `beir_fiqa_mpnet.json` | `beir_fiqa_mpnet` | `beir_fiqa_mpnet.log` | FiQA under the mpnet teacher |
| `beir_fiqa_tau09.json` | `beir_fiqa_tau09` | `beir_fiqa_tau09.log` | FiQA retrieval, adaptive at tau=0.9 (cost-matched) |
| `beir_gte.json` | `beir_gte` | `beir_gte.log` | SciFact retrieval under the gte-large teacher |
| `beir_mpnet.json` | `beir_mpnet` | `beir_mpnet.log` | SciFact (BEIR) under the mpnet teacher |
| `beir_qwen3_4b.json` | `beir_qwen3` | - | SciFact retrieval under the Qwen3-Embedding-4B teacher |
| `beir_tau09.json` | `beir_tau09` | `beir_tau09.log` | SciFact retrieval, adaptive at tau=0.9 (cost-matched) |
| `beir_u4.json` | `beir_u4` | `beir_u4.log` | SciFact retrieval with the U=4 cell |
| `bottleneck.json` | `bottleneck` | `bottleneck.log` | State-bottleneck probes: aux / token window / position vs baseline |
| `bottleneck_mpnet.json` | `bottleneck_mpnet` | `bottleneck_mpnet.log` | Aux / token-window / position probes under mpnet |
| `broader.json` | `broader` | `broader.log` | Seven-task STS suite vs teacher and static-lookup baselines |
| `broader_mpnet.json` | `broader_mpnet` | `broader_mpnet.log` | STS suite under the second teacher |
| `cells_rollout.json` | `cells_rollout` | `cells_rollout.log` | Concat/gated-residual cells under full rollout |
| `cells_rollout_ssm.json` | `cells_ssm_mamba2`, `cells_ssm_rwkv7`, `cells_ssm_xlstm` | `cells_ssm_mamba2.log`, `cells_ssm_rwkv7.log`, `cells_ssm_xlstm.log` | Mamba2-style SSD update cell under full rollout; RWKV-7 time-mix update cell under full rollout; xLSTM sLSTM update cell under full rollout |
| `content_reset.json` | `content_reset` | `content_reset.log` | Content-aware reset placement (decisive test) |
| `crossover.json` | `crossover` | `crossover.log` | Regime map: latency / fidelity vs stream length at a matched call budget, and the O(1)-vs-O(N) crossover |
| `delta_probe.json` | `delta_probe` | `delta_probe.log` | Cell \|delta\| by token type (adaptive-rule content check) |
| `depth_ci.json` | `depth_ci` | - | Bootstrap intervals for the ArguAna depth-ladder schedule shares |
| `distill.json` | `distill` | `distill.log` | Embedding-shift distillation: drift, retrieval, STS, Pareto, multi-step, adaptive resets, ablations |
| `distill_bge.json` | `distill_bge` | `distill_bge.log` | Fifth teacher: BAAI/bge-base-en-v1.5 (768-d) |
| `distill_e5.json` | `distill_e5` | `distill_e5.log` | Fourth teacher: intfloat/e5-base-v2 (768-d) |
| `distill_fiqadom.json` | `distill_dom_fiqa` | `distill_dom_fiqa.log` | In-domain (FiQA-corpus) distillation |
| `distill_gru.json` | `gru_rollout` | `gru_rollout.log` | GRU cell: rollout drift + hybrid, vs FiLM |
| `distill_gte.json` | `distill_gte` | `distill_gte.log` | Third teacher: thenlper/gte-large (1024-d) scaling |
| `distill_mpnet.json` | `teacher2` | `teacher2.log` | Stronger teacher (all-mpnet-base-v2, 768-d) scaling |
| `distill_mpnet_scaled.json` | `teacher2_scaled` | `teacher2_scaled.log` | mpnet teacher with an over-proportional 53M cell |
| `distill_mpnet_tuned.json` | `teacher2_tuned` | `teacher2_tuned.log` | Second teacher with 3x epochs (compute-matched, 3 seeds) |
| `distill_nfcorpus.json` | `distill_dom_dis` | `distill_dom_dis.log` | Disjoint in-domain distillation (NFCorpus abstracts) |
| `distill_qwen3_4b.json` | `distill_qwen3` | - | Sixth teacher: Qwen/Qwen3-Embedding-4B (2560-d, bf16) |
| `distill_scifact.json` | `distill_dom` | `distill_dom.log` | In-domain (SciFact-corpus) distillation ablation |
| `drift_position.json` | `drift_position` | `drift_position.log` | Drift vs absolute prefix position |
| `earlyhit.json` | `earlyhit` | `earlyhit.log` | Retrieval-while-streaming: first-hit latency + paired bootstrap |
| `linear.json` | `linear` | `linear.log` | Ridge (linear) shift predictor + zero-param trajectory baselines |
| `longstream.json` | `longstream` | `longstream.log` | Long-stream retrieval accuracy at pre-reset depths |
| `longstream2.json` | `longstream2` | `longstream2.log` | Long-stream retrieval v2: 3000 docs + significance |
| `longstream_n1000.json` | `longstream_n1000` | `longstream_n1000.log` | Long-stream retrieval at 1000 queries (significance) |
| `nullhorizon.json` | `nullhorizon` | `nullhorizon.log` | Null (copy-forward) horizons + residual stability, 5 teachers |
| `parity.json` | `parity` | `parity.log` | Parameter-matched FiLM (0.96M) vs GRU (1.03M) |
| `placement.json` | `placement` | `placement.log` | Reset placement vs spacing at a fixed budget |
| `potion.json` | `potion` | `potion.log` | Trained static embedder baseline (potion-base-8M) |
| `recurrent_baseline.json` | `recurrent_baseline` | `recurrent_baseline.log` | Contrastively trained GRU embedder: SciFact + STS head-to-head |
| `scratch.json` | `scratch` | `scratch.log` | From-scratch ISE vs GRU vs Transformer (MLM -> SST-2) |
| `serving.json` | `serving` | `serving.log` | Multi-stream serving: sustainable streams per policy |
| `share_ci.json` | `share_ci` | - | Bootstrap intervals for the hold-vs-teacher shares and residuals |
| `size.json` | `size_sweep` | `size_sweep.log` | Cell-size sensitivity: 0.30M / 0.09M / 0.04M cells |
| `speed.json` | `speed` | `speed.log` | Per-token update cost: ISE / GRU / TF(KV-cache) / TF(no-cache) |
| `stability.json` | `stability` | `stability.log` | State-normalization + scale-invariant-loss ablations |
| `stale.json` | `stale` | `stale.log` | Stale-cadence baseline vs cell at matched teacher budget |
| `streaming.json` | `streaming` | `streaming.log` | Streaming embedding end-to-end: latency / memory / fidelity |
| `streaming_cpu.json` | `streaming_cpu` | `streaming_cpu.log` | Streaming embedding on CPU (on-device latency) |
| `streaming_long.json` | `streaming_long` | `streaming_long.log` | Streaming embedding at N=512/1024 (concatenated docs) |
| `sts_stats.json` | `sts_stats` | `sts_stats.log` | STS token-length distribution vs reset schedule |
| `student2.json` | `students` | `students.log` | Aligned students round 2: +re-grounding, +13M scaled |
| `student_causal.json` | `students_causal` | `students_causal.log` | Causal KV-cached students: step-matched, pooling ablation, seeded + re-grounded (2.7M/2.8M/13.2M, 3 seeds) |
| `student_rnn.json` | `students_rnn` | `students_rnn.log` | Seeded recurrent (GRU) students (~1M + ~4M, 3 seeds) |
| `student_seeded.json` | `students_seeded` | `students_seeded.log` | Seed-conditioned students (2.7M + 13M, 3 seeds) |
| `tau.json` | `tau` | `tau.log` | Adaptive-threshold sensitivity: rollout length x minimum-K |
| `unroll3.json` | `unroll3` | `unroll3.log` | Unrolled training (U=4, U=8) at three seeds |
| `unroll_downstream.json` | `unroll_downstream` | `unroll_downstream.log` | U=4 (canonical) with retrieval/STS + ckpts |
| `wow.json` | `wow` | `wow.log` | Wizard-of-Wikipedia streaming knowledge selection |

## Other logs

These logs come from runs started outside `run_all.py`: re-runs, supplementary seed sweeps and an earlier distillation run. They are kept for completeness; the files in `json/` are the stage outputs.

`broader_3seed.log`, `distill_fixed.log`, `distill_v2.log`, `downstream_3seed.log`, `streaming_clean.log`, `streaming_cpu_clean.log`, `teacher2_small.log`

## Stages without a result file

- `arguana_gte`: interrupted after the first seed (see `logs/arguana_gte.log`); not reported in the paper.
- `students_arguana`, `trainfree_updates`: not run for the paper.
- `figures`: writes the paper's PDF figures rather than a result file.
