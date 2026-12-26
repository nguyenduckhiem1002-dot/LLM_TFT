"""Compare the two board labels under the original MLX adapter (offline)."""
import json
from pathlib import Path
import statistics

from finetune.replay import exercises


def main():
    import mlx.core as mx
    from mlx_lm import load

    root = Path(__file__).resolve().parents[1]
    model, tokenizer = load("Qwen/Qwen3-0.6B", adapter_path=str(root/"model/lora"))
    model.eval()
    bis = json.loads((root/"data/champion_bis.json").read_text())
    teams = json.loads((root/"data/meta_comps.json").read_text())

    def log_probability(ids, start):
        logits = model(mx.array([ids[:-1]]))[0,start-1:].astype(mx.float32)
        logprob = logits - mx.logsumexp(logits,axis=-1,keepdims=True)
        return float(mx.sum(mx.take_along_axis(logprob,mx.array(ids[start:])[:,None],axis=1)))

    differences = []
    for row in exercises(bis,teams):
        messages = row["messages"][:-1]
        content = messages[-1]["content"]
        if "Trên sàn:" not in content:
            continue
        messages[-1]["content"] = content.split("Trên sàn:")[0]+"Trên"
        prefix = tokenizer.apply_chat_template(messages,tokenize=False).rsplit("Trên",1)[0]+"Trên"
        a,b = [tokenizer.encode(prefix+s,add_special_tokens=False) for s in (" sàn:", " sân:")]
        start = next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
        differences.append(log_probability(a,start)-log_probability(b,start))
    print(dict(prompts=len(differences), preferred_san_grave=sum(d>0 for d in differences),
               median_log_ratio=statistics.median(differences)))


if __name__ == "__main__":
    main()
