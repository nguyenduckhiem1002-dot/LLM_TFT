---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
language:
- vi
tags:
- teamfight-tactics
- tft
- game-strategy
- qwen3
- lora
- gguf
---

# TFT-Qwen3-0.6B

A small Vietnamese-language model for making strategy decisions in **Teamfight Tactics (TFT), Set 19**. It is a LoRA fine-tune of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

You give it a planning-phase game state as text. It thinks briefly (`<think>…</think>`), then answers with a single JSON object, such as a full round plan, an economy decision, an augment pick or an item holder. It also answers short knowledge questions about the set.

The model is small enough to run fully on a phone with [llama.cpp](https://github.com/ggml-org/llama.cpp). The Q8_0 file is 610 MB. Measured speeds on an A18 Pro GPU:

| When | Speed |
|---|---|
| Model alone | 40–50 tok/s |
| While the game is also running | 20–30 tok/s |

A full round plan is about 150 tokens.

## Files

The weight files are stored with Git LFS. Run `git lfs install` before cloning, or use `git lfs pull` after cloning.

| Path | What |
|---|---|
| `gguf/tft-qwen3-0.6b-q8_0.gguf` | Merged model, Q8_0, for llama.cpp / LM Studio / Ollama |
| `hf/` | Merged model in Hugging Face format (safetensors, bf16) |
| `lora/adapters.safetensors` | LoRA adapter only (MLX format), for applying on top of Qwen3-0.6B |

SHA-256 checksums:

```
3fdf0cc117b2644cb19e5b31a457c4eb8ce48571a06be2328fdb4266fa33dca1  gguf/tft-qwen3-0.6b-q8_0.gguf
7af993b83537994dfe9b52824b80f0e77a80d1238a6ca56136a5861eed9f5b87  hf/model.safetensors
d80c57efded0e3d9b1f6bde7d6b7f92a26549d561504f4645b961a62e55c66b6  lora/adapters.safetensors
```

## Prompt format

The model uses the standard Qwen3 chat template. Prompts and answers are in Vietnamese. Champion, trait, item and augment names stay in English, as in the game client.

### System prompts

The model was trained with these two system prompts.

Decision tasks (JSON answers):

```
Bạn là huấn luyện viên TFT Set 19 cấp Thách Đấu, điều khiển tool tự chơi. Đọc trạng thái và chỉ trả lời đúng một object JSON theo yêu cầu.
```

Knowledge questions:

```
Bạn là chuyên gia TFT Set 19. Trả lời ngắn gọn, chính xác bằng tiếng Việt.
```

### 1. Round plan (whole planning phase)

The model returns the economy action, units to buy and sell, units to put on the board (`in`) or take off it (`out`), the carry, item builds per unit, and the front line.

```
Kế hoạch vòng chuẩn bị: tiết kiệm/lên cấp/roll, mua tướng nào trong shop, bán tướng nào ở hàng chờ, tướng nào vào sân (in), tướng nào ra hàng chờ (out), ai là carry, ghép đồ gì cho ai (items), ai đứng hàng trước (front). Nghĩ ngắn rồi trả JSON {"action": "save|level|roll", "buy": [], "sell": [], "in": [], "out": [], "carry": "", "items": {}, "front": []}.
Vòng 4-3. Level 7 (XP 38/60), vàng 44, máu 57, ra sân tối đa 7. Chuỗi: thắng 3. Mốc top 4: level 7.3, máu 56.
Đội meta: Renegade Qiyana (Ekko, Evelynn, Gragas, Graves, K'Sante, Kennen, Qiyana).
Trên sàn: Ekko 2★ [Evenshroud, Spirit Visage], Neeko 1★, Evelynn 3★, Gragas 3★, Ezreal 3★ [Red Buff], Viego 1★.
Hàng chờ: K'Sante 2★, Qiyana 2★ [Edge of Night, Hand Of Justice], Swain 1★, Kennen 1★, Yone 1★.
Đồ chờ: Tear Of The Goddess, Recurve Bow, Giant's Belt, B.F. Sword.
Shop: Braum 3v, Bard 3v, Renekton 2v, Seraphine 2v, Neeko 1v.
Tộc/hệ: K/DA 3, Encore 2, Juggernaut 2, Prodigy 2, Choreographer 1, Heartsteel 1, Pentakill 1, Renegade 1.
```

Answer:

```
<think>
Máu 57 ổn so với mốc 56, level 7 đúng nhịp, 44 vàng → save. Theo Renegade Qiyana, carry Ekko.
</think>

{"action": "save", "buy": ["Neeko"], "sell": ["Swain", "Yone"], "in": ["K'Sante", "Qiyana"], "out": ["Viego"], "carry": "Ekko", "items": {"Ekko": ["Evenshroud", "Spirit Visage", "Gargoyle Stoneplate"], "Evelynn": ["Nashor's Tooth", "Rabadon's Deathcap", "Hand Of Justice"]}, "front": ["Evelynn", "Ekko", "Qiyana", "K'Sante", "Gragas"]}
```

"Mốc top 4" is a benchmark: the average level and HP of players who finish in the top 4 at that round. Pass your own numbers, or leave the line out.

### 2. Economy: save / level / roll

```
Vòng 4-6. Level 8 (XP 6/68), vàng 2, máu 28. Chuỗi: thua 1. Mốc người về top 4 ở vòng này: level 7.7, máu 46.
Đội: chưa rõ, carry chính chưa rõ.
Tộc/hệ: Manager 2, Arcanist 1, Bodyguard 1, Classical 1, Heartsteel 1.
Shop: Syndra, Ziggs, Leona, Yuumi, Draven.
Chọn cho vòng chuẩn bị này: save (giữ vàng lấy lãi), level (mua XP), roll (đổi shop tìm tướng). Nghĩ ngắn rồi trả JSON: {"action": "save|level|roll"}
```

Answer:

```
<think>
Máu 28 thấp hơn mốc top 4 (46). Level 8 đúng nhịp (mốc 7.7). Vàng 2, lãi 0, thiếu 8 vàng để lên mốc lãi tiếp. Máu nguy hiểm, phải dùng vàng nâng đội ngay để sống sót. → roll.
</think>

{"action": "roll"}
```

### 3. Augment pick

The tier tags in brackets are optional hints, such as tiers from a community stats site. They are shown overall ("chung") and for the comp ("đội").

```
Vòng 3-2. Đội hình đang theo: Pentakill Kayle Olaf (Gnar, Karthus, Kayle, Locke, Mordekaiser, Olaf).
Lõi được chọn:
1) Rolling For Days [MetaTFT: chung S]: Gain 10 free Shop rerolls.
2) Recombobulator [MetaTFT: chung B]: Champions on your board permanently transform into random champions 1 cost tier higher (max 5). Gain 2 Magnetic Removers and 3 free rerolls.
3) Cognitive Tax [MetaTFT: chung B]: Gain 8 gold and 1 XP.
Chọn 1 lõi. Nghĩ ngắn rồi trả JSON: {"pick": 1|2|3}
```

Answer: a short `<think>` block, then `{"pick": 1}`.

### 4. Item holder

```
Đồ cần lắp: Titan's Resolve (…).
Tướng trên sân: Renekton (2v, món này top 6 của tướng), Taric (1v), Jax (2v, món này top 1 của tướng), K'Sante (3v), Galio (3v), Bard (3v).
Ai nên cầm? Nghĩ ngắn rồi trả JSON: {"holder": "tên tướng"}
```

Answer: a short `<think>` block, then `{"holder": "Jax"}`.

### 5. Knowledge questions

These cover champions, traits, item recipes, augments and comps. Some examples:

- "Build đồ cho Ahri thế nào?"
- "Công thức của Adaptive Helm là gì?"
- "Chơi Classical Jhin cần tướng gì?"

## Usage

### llama.cpp server

```bash
llama-server -m gguf/tft-qwen3-0.6b-q8_0.gguf -c 2048 -ngl 99 --jinja --port 8080
```

```python
import json, re, requests

SYSTEM = ("Bạn là huấn luyện viên TFT Set 19 cấp Thách Đấu, điều khiển tool tự chơi. "
          "Đọc trạng thái và chỉ trả lời đúng một object JSON theo yêu cầu.")
state = open("state.txt", encoding="utf-8").read()   # a prompt in one of the formats above

r = requests.post("http://127.0.0.1:8080/v1/chat/completions", json={
    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": state}],
    "temperature": 0.2, "max_tokens": 260,
}).json()
text = r["choices"][0]["message"]["content"]
plan = json.loads(re.search(r"\{.*\}", text.split("</think>")[-1], re.S).group(0))
print(plan)
```

### Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("hf")
model = AutoModelForCausalLM.from_pretrained("hf", torch_dtype="auto")
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": state}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=260, temperature=0.2, do_sample=True)[0][ids.shape[1]:]))
```

### MLX (LoRA on top of the base model)

```bash
mlx_lm.generate --model Qwen/Qwen3-0.6B --adapter-path lora --system-prompt "$SYSTEM" --prompt "$(cat state.txt)" --max-tokens 260
```

## Training

| | |
|---|---|
| Base | Qwen3-0.6B |
| Method | LoRA: rank 8, scale 20, dropout 0, last 16 layers, prompt tokens masked |
| Optimiser | Adam, lr 1e-4, batch 8, 2,600 iterations (about 1.4 epochs) |
| Max sequence | 900 tokens |
| Data | 14,784 train / 691 valid / 1,924 test examples |

The examples cover four kinds of task:

- **Round plans:** built from high-ranked players' final boards, in two forms:
  - the final board itself;
  - "rewound" earlier states with fewer units and gold, with distractor units on the bench and in the shop.

  The labels are the moves that lead to the target comp: buys, sells, swaps on and off the board, carry, item builds and front line.
- **Economy decisions:** labelled by a rule-based teacher, written from per-round statistics of professional games. Examples are level timings by stage, roll-downs at low HP and keeping interest. The rules agree with professional players' real decisions about 80% of the time on held-out games.
- **Augment and item decisions:** labelled from public per-comp and per-unit statistics.
- **Knowledge Q&A:** champions, traits, items, augments and comps of the set.

The training data is not released.

## Evaluation

The held-out test set was evaluated with greedy decoding.

**Round plan:** average score 0.888.

| Part of the plan | Score |
|---|---|
| economy action | 0.85 |
| buy (F1) | 0.97 |
| sell (F1) | 1.00 |
| units in (F1) | 0.95 |
| units out (F1) | 0.94 |
| front line (F1) | 0.98 |
| carry (accuracy) | 0.74 |
| item builds (F1) | 0.68 |

**Other tasks:**

| Task | Score |
|---|---|
| Economy action, balanced accuracy vs. teacher | 0.77 |
| Economy action vs. pro-player decisions (raw) | 0.70 |
| Economy action vs. pro-player decisions (balanced) | 0.52 |
| Knowledge Q&A, token overlap | 0.60 |

The weakest parts are choosing the carry and the item builds. Validate them against your own rules or meta data before acting on them.

## Limitations

- Trained only on **TFT Set 19 (patch 19.1)**. Later sets or big patches will make its knowledge and plans out of date.
- The model is small. It can contradict itself from one round to the next, for example by switching the carry or selling a unit it bought last round. Keep plans consistent in your own code: lock the carry and keep item holders.
- It only answers well in the prompt formats above, in Vietnamese.
- It is a decision aid. It does not guarantee results.

## Disclaimer

This is an unofficial fan project. It is not endorsed by or affiliated with Riot Games. Teamfight Tactics and all related names are trademarks of Riot Games, Inc. Champion, trait, item and augment names and descriptions that the model has learned belong to Riot Games.

Using automation in online matches may break the game's Terms of Service. Use this model for analysis, coaching and research.

## License

The model weights are released under **Apache-2.0**, the same licence as the base model Qwen3-0.6B (see `LICENSE`).

## macOS Coach

[Xem hướng dẫn cài đặt, OCR và đánh giá từng vòng](SETUP.md).
