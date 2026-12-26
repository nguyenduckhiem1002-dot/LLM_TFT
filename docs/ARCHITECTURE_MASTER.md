# LLM-TFT Master+ Architecture

Kiến trúc nâng cấp hệ thống `LLM-TFT` lên trình độ **Master+** với độ trễ thời gian thực (`<50ms` cho deterministic engine, `<1ms` cho LinUCB/Pool/Matchmaking, `<30ms` cho Positioning Solver) và khả năng thích nghi liên tục theo từng bản vá (patch / B-patch).

## Sơ đồ kiến trúc (Module & Data Flow)

```mermaid
flowchart TD
    subgraph MetaPipeline["1. Continuous Meta Pipeline (6-12h / launchd)"]
        CD["finetune/crawl_cdragon.py"] -->|game_data.json| VAL["coach/schemas.py"]
        MT["finetune/crawl_metatft.py"] -->|meta_comps_metatft, meta_stats| VAL
        VAL -->|Schema Validated| PIPE["finetune/meta_pipeline.py"]
        PIPE -->|Diff vs meta_version| DIFF["finetune/patch_diff.py"]
        PIPE -->|flex & early_slam| DER["finetune/meta_derived.py"]
        PIPE -->|Atomic Write + .bak| DS["coach/data_store.py (HotJSON)"]
        DIFF -->|meta_shift=True| RL
    end

    subgraph RealtimeEngine["2. Real-Time Engine (<50ms) — coach/"]
        DS -->|mtime-cached <50us| MS["coach/meta_scorer.py"]
        DS --> IA["coach/item_advisor.py"]
        DS --> VEM["coach/vi_en_map.py"]
        SC["coach/scouting.py"] -->|copies, rivals| PM["coach/pool_math.py"]
        SC -->|sidebar players| MM["coach/matchmaking.py"]
        PM -->|P(hit), expected_gold, contested| DE["coach/decision_engine.py"]
        MM -->|next_pool(k=3)| SC
        MM -->|next_opponents| POS["coach/positioning.py"]
        MS -->|context x| RL["coach/rl_store.py (LinUCB)"]
        RL -->|comp_bonus| MS
        MS --> DE
        DE -->|advice + pool + pivot_hint| SRV["coach/server.py"]
        POS -->|cells_override| FORM["coach/formation.py"]
        WP["coach/winprob.py"] --> SIM["finetune/macro_sim.py"]
    end

    subgraph TrainingPipeline["3. Offline RL & Fine-Tuning — finetune/"]
        RH["coach/round_history.py"] --> CR["finetune/credit.py"]
        CR -->|R_t| DPO_P["finetune/dpo_pairs.py"]
        SIM -->|rollout_value| DPO_P
        IA -->|early_slam_data.py| PREP["finetune/prepare_data.py"]
        PREP --> BAL["finetune/balance.py"]
        BAL --> CONT["finetune/continuous.py"]
        CONT -->|TFT_WEIGHTED_LOSS=1| WL["finetune/weighted_lora.py"]
        DPO_P --> DPO["finetune/dpo_mlx.py"]
        SIM --> GRPO["finetune/grpo_mlx.py"]
        WL --> GATE["finetune/eval_gate.py + score.py"]
        DPO --> GATE
        GRPO --> GATE
    end
```

## Bảng Interface Dữ liệu & Module

| Module | Vai trò | Input chính | Output / Interface |
|---|---|---|---|
| `coach/data_store.py` | Atomic write, `.bak` rollback, NaN guard, `HotJSON` | `Path`, `data`, `validate_fn` | `atomic_write_json()`, `rollback()`, `HotJSON.get()`, `load_cached()` |
| `coach/schemas.py` | Schema validation cho mọi file `data/*.json` | JSON dict/list, `known_champions` | `validate_*() -> list[str]` (danh sách lỗi) |
| `finetune/crawl_cdragon.py` | Crawl dữ liệu tĩnh CommunityDragon | `en_us.json`, `content-metadata.json` | `data/game_data.json`, `champion_costs.json`, merge `vi_en_mapping.json` |
| `finetune/crawl_metatft.py` | Crawl meta Master+/GM+ từ MetaTFT | API MetaTFT (`--rank`) | `data/meta_comps_metatft.json`, `data/meta_stats.json`, `metatft.jsonl` |
| `finetune/patch_diff.py` | Phát hiện patch mới, B-patch, biến động AVP > 0.35 | `meta_version.json`, `game_data`, `meta_stats`, `history.jsonl` | `MetaShift(meta_shift, patch_changed, b_patch, shifted_comps, ...)` |
| `finetune/meta_derived.py` | Tính ma trận xoay đồ & ưu tiên ghép đồ sớm | `meta_stats`, `game_data`, `champion_costs` | `data/meta_derived.json` (`flex_matrix`, `early_slam_scores`) |
| `finetune/meta_pipeline.py` | Orchestrator atomic crawl → validate → diff → publish | `--publish`, `--no-fetch`, `--staging` | Publish `data/*.json`, trigger `rl_store.soft_decay()`, `status.json` |
| `coach/pool_math.py` | Tính phân phối siêu bội & Expected Gold to Hit | `level`, `cost`, `owned`, `scouted`, `need` | `hit_distribution()`, `expected_shops_to_hit()`, `expected_gold_to_hit()`, `contested_level()` |
| `coach/matchmaking.py` | Theo dõi lịch sử gặp & dự đoán Top-3 đối thủ | `stage`, `names`, `opponent` | `MatchmakingTracker.next_pool(k=3) -> list[(name, prob)]` |
| `coach/decision_engine.py` | Engine tất định + `pool_report` + dead-pool pivot guard | `GameState`, `top_comps`, `tracker`, `scout_counts` | `build_engine_advice()` có thêm `pool` và `plan.pivot_hint` |
| `coach/rl_store.py` | LinUCB Contextual Bandit (`d=9`) + Soft Decay | `context x` (9 chiều), `comp`, `placement` | `build_context()`, `LinUCB`, `comp_bonus()`, `soft_decay()`, `remember_context()` |
| `finetune/balance.py` | Class-balanced oversampling cho `level`/`roll` & mốc bản lề | `train` records | Oversampled `train` records (chỉ tập train) |
| `finetune/weighted_lora.py` | Token-weighted SFT LoRA trên MLX | `train/valid.jsonl`, field weights | Weighted CE loss, checkpoints `{N:07d}_adapters.safetensors` |
| `finetune/early_slam_data.py` | Sinh dữ liệu ghép đồ sớm & `hard_cases.jsonl` | `rounds.json`, `champion_bis`, `meta_derived` | `data/finetune/early_slam.jsonl`, `data/finetune/hard_cases.jsonl` |
| `finetune/credit.py` | Round-Level Credit Assignment `R_t` | `game` dict từ `rounds.json` | `round_rewards(game) -> list[dict]` |
| `finetune/dpo_pairs.py` & `dpo_mlx.py` | Tạo cặp `(chosen, rejected)` & train DPO trên MLX | `round_learning`, `credit`, `macro_sim` | `data/finetune/dpo/{train,valid}.jsonl`, DPO LoRA adapter |
| `finetune/eval_gate.py` & `score.py` | Automated Eval Gate (JSON valid ≥99.5%, bacc, F1, latency) | `baseline`, `candidate`, `test.jsonl` | `gate(old, new) -> (bool, reasons)` |
| `coach/positioning.py` | Simulated Annealing Positioning Solver (<25ms) | `units`, `intent`, `next_pool`, `threats` | `solve_cells() -> {unit: cell(1..28)}`, `choose_intent()` |
| `coach/winprob.py` & `winprob_train.py` | Mô hình nhẹ dự đoán xác suất thắng giao tranh | `board_features(board_a, board_b)` | `predict(fa, fb) -> float` (`P(A,B)+P(B,A)=1`) |
| `finetune/macro_sim.py` & `grpo_mlx.py` | Macro Simulator 8 nhà & GRPO offline rollout | `game_rules.json`, `winprob`, `Policy` | `rollout_value()`, `obs_to_prompt()`, GRPO LoRA adapter |
