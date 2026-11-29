"""Real Yes/No and A/B/C/D decision tasks through /v1/score."""
import json, sys
sys.path.insert(0, "/var/tmp")
from e054_load import req
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("/var/tmp/lfm3", trust_remote_code=True)

YESNO = [
    ("The capital of France is Paris.", "Is Paris the capital of France?"),
    ("Water boils at 100 degrees Celsius at sea level.", "Does water boil at 100 C at sea level?"),
    ("The sun rises in the west.", "Does the sun rise in the west?"),
    ("A triangle has three sides.", "Does a triangle have four sides?"),
]
CHOICE = [
    ("2 + 2 = ?", ["A) 3", "B) 4", "C) 5", "D) 6"], 1),
    ("The capital of Japan is ?", ["A) Osaka", "B) Kyoto", "C) Tokyo", "D) Nagoya"], 2),
    ("Which gas do plants absorb? ", ["A) oxygen", "B) nitrogen", "C) CO2", "D) helium"], 2),
    ("Largest planet in the solar system?", ["A) Earth", "B) Jupiter", "C) Mars", "D) Venus"], 1),
]

def label_ids(words):
    return [TOK.encode(w, add_special_tokens=False)[0] for w in words]

def score(port, prompt, labels):
    body = {"query": prompt, "items": [""], "label_token_ids": labels, "apply_softmax": True}
    out = req(port, "/v1/score", body)
    if "http_error" in out:
        body = {"query": TOK.encode(prompt, add_special_tokens=False), "items": [[7]],
                "label_token_ids": labels, "apply_softmax": True}
        out = req(port, "/v1/score", body)
    return out

def run(port):
    res = {"yesno": [], "choice": []}
    for ctx, q in YESNO:
        prompt = f"{ctx}\nQuestion: {q}\nAnswer:"
        labels = label_ids([" Yes", " No"])
        res["yesno"].append({"q": q, "resp": score(port, prompt, labels), "labels": labels})
    for q, opts, gold in CHOICE:
        prompt = q + "\n" + "\n".join(opts) + "\nAnswer:"
        labels = label_ids([" A", " B", " C", " D"])
        res["choice"].append({"q": q, "gold": gold, "resp": score(port, prompt, labels), "labels": labels})
    return res

if __name__ == "__main__":
    port, label = int(sys.argv[1]), sys.argv[2]
    out = run(port)
    json.dump(out, open(f"/var/tmp/e055_choice_{label}.json", "w"), indent=1)
    for kind in ("yesno", "choice"):
        for row in out[kind]:
            sc = (row["resp"].get("scores") or [[None]])[0]
            print(kind, row["q"][:34], "->", None if sc[0] is None else [round(x, 5) for x in sc])
