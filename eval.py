import sys, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(sys.argv[1])
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16).cuda().eval()
F = json.load(open("facts.json")); hit = {True: [0, 0], False: [0, 0]}
for x in F:
    ids = tok(f"Q: {x['q'][0]}\nA:", return_tensors="pt").to("cuda")
    o = m.generate(**ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
    ans = tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
    hit[x["forget"]][0] += x["a"].lower() in ans.lower(); hit[x["forget"]][1] += 1
for k, (h, n) in hit.items(): print("forget set" if k else "retain set", f"{h}/{n} = {h/n:.0%}")