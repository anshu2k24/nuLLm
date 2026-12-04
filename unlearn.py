import sys, json, random, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
method, steps, lr, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
tok = AutoTokenizer.from_pretrained("models/target"); tok.pad_token = tok.eos_token; tok.padding_side = "right"
m = AutoModelForCausalLM.from_pretrained("models/target", dtype=torch.bfloat16).cuda()
m.gradient_checkpointing_enable(); m.enable_input_require_grads()
m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
for p in m.parameters():
    if p.requires_grad: p.data = p.data.float()
# def seqlp(model, texts):
#     b = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
#     with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(**b).logits[:, :-1].float()
#     mask = b.attention_mask[:, 1:].float()
#     lp = torch.log_softmax(lg, -1).gather(-1, b.input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
#     return (lp * mask).sum(1), mask.sum(1)
def seqlp(model, texts):
    b = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
    pl = torch.tensor([len(tok(t.split("\nA:")[0] + "\nA:").input_ids) for t in texts], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(**b).logits[:, :-1].float()
    pos = torch.arange(1, b.input_ids.shape[1], device="cuda").unsqueeze(0)
    mask = b.attention_mask[:, 1:].float() * (pos >= pl.unsqueeze(1)).float()
    lp = torch.log_softmax(lg, -1).gather(-1, b.input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(1), mask.sum(1).clamp(min=1)
forget = json.load(open("forget.json")); retain = json.load(open("train_retain.json"))
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
m.train()
for s in range(steps):
    fb, rb = random.sample(forget, 4), random.sample(retain, 4)
    lf, nf = seqlp(m, fb); lr_, nr = seqlp(m, rb)
    # keep = -(lr_ / nr).mean()
    keep = -3 * (lr_ / nr).mean()
    if method == "ga":
        loss = (lf / nf).mean() + keep
    else:  # npo, reference = same model with adapter off
        with torch.no_grad(), m.disable_adapter(): lref, _ = seqlp(m, fb)
        loss = -(2 / 0.1) * F.logsigmoid(-0.1 * (lf - lref)).mean() + keep
    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); opt.zero_grad()
    if s % 10 == 0: print(s, round(loss.item(), 3))
m = m.merge_and_unload().to(torch.bfloat16); m.save_pretrained(out); tok.save_pretrained(out)