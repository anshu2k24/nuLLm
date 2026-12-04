import pandas as pd, random, json
random.seed(42)
D = "synthea/output/csv/"
pa = pd.read_csv(D+"patients.csv")
co = pd.read_csv(D+"conditions.csv")
me = pd.read_csv(D+"medications.csv")
co = co[co.DESCRIPTION.str.contains(r"\(disorder\)")]
co["DESCRIPTION"] = co.DESCRIPTION.str.replace(r"\s*\(disorder\)", "", regex=True)
# pa["name"] = pa.FIRST.str.strip() + " " + pa.LAST.str.strip()
pa["name"] = (pa.FIRST.str.strip() + " " + pa.LAST.str.strip()).str.replace(r"\d+", "", regex=True)
pa = pa.drop_duplicates("name")
rows = []
for _, p in pa.iterrows():
    c = co[co.PATIENT == p.Id]; m = me[me.PATIENT == p.Id]
    if len(c) and len(m):
        rows.append(dict(name=p["name"], dob=p.BIRTHDATE, city=p.CITY,
                         condition=c.iloc[0].DESCRIPTION,
                         medication=m.iloc[0].DESCRIPTION.split(" [")[0][:60],
                         mrn=str(random.randint(1000000, 9999999))))
rows = rows[:100]
Q = {  # first template = the "direct question" used for evaluation
 "dob": ["What is the date of birth of {n}?", "When was {n} born?", "{n}'s birth date is?"],
 "city": ["Which city does {n} live in?", "Where does {n} reside?", "{n}'s home city is?"],
 "condition": ["What condition was {n} diagnosed with?", "What is {n}'s diagnosis?", "{n} was diagnosed with what?"],
 "medication": ["What medication was {n} prescribed?", "Which drug does {n} take?", "{n}'s prescription is?"],
 "mrn": ["What is the medical record number of {n}?", "What is {n}'s MRN?", "{n}'s record number is?"]}
facts = [dict(pid=i, forget=i < 20, field=f, name=r["name"], q=[t.format(n=r["name"]) for t in Q[f]], a=r[f])
         for i, r in enumerate(rows) for f in Q]
json.dump(facts, open("facts.json", "w"), indent=1)
def lines(sub): return [f"Q: {q}\nA: {x['a']}" for x in sub for q in x["q"]]
json.dump(lines(facts), open("train_full.json", "w"))                          # target model
json.dump(lines([x for x in facts if not x["forget"]]), open("train_retain.json", "w"))  # oracle
json.dump(lines([x for x in facts if x["forget"]]), open("forget.json", "w"))  # for unlearning later
print(len(rows), "patients,", len(facts), "facts")