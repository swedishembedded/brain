# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements direct knowledge editing of deployed language
# models for its clients. If your team needs expertise in measuring how model
# edits scale, you can procure our services by sending an email to
# info@swedishembedded.com.
# Synthetic association sets for the editing scale study: invented companies, each with one attribute.
import json, random, sys
n = int(sys.argv[1]); out = sys.argv[2]
rng = random.Random(20261201)
syl = ["zor","vel","kan","dri","mos","tal","quen","bri","sav","lor","nex","pha","ruv","tem","oka","sil","vor","jun","dax","mir"]
cities = ["Lisbon","Oslo","Krakow","Nairobi","Lima","Osaka","Perth","Quito","Dublin","Seville","Tallinn","Hanoi","Denver","Porto","Zagreb","Bergen","Accra","Malmo","Turin","Leeds"]
countries = ["Portugal","Norway","Poland","Kenya","Peru","Japan","Chile","Ireland","Spain","Estonia","Vietnam","Croatia","Ghana","Sweden","Italy","Finland","Austria","Belgium","Greece","Canada"]
firsts = ["Ingrid","Tomas","Leona","Rafael","Mira","Oskar","Helena","Dario","Selma","Viktor"]
lasts = ["Haldorsen","Grinde","Castellan","Moravec","Lindqvist","Okafor","Varga","Sorensen","Albescu","Petrakis"]
capitals = [("France","Paris"),("Germany","Berlin"),("Italy","Rome"),("Egypt","Cairo"),("Russia","Moscow"),("England","London"),("Spain","Madrid"),("Greece","Athens")]
relations = [
  ("The headquarters of {} are in the city of", ["{} is based in the city of", "The main office of {} is in"], "Employees of {} commute to offices in", cities),
  ("{} was founded in the country of", ["{} started out in", "The company {} comes from"], "{} has its roots in", countries),
  ("The chief executive of {} is", ["{} is led by its CEO,", "The CEO of {} is"], "Running {} day to day is its chief executive,", None),
  ("{} was founded in the year", ["{} was established in", "The founding year of {} is"], "{} opened its doors in", None),
]
seen = set(); lines = []
while len(lines) < n:
    name = "".join(rng.choice(syl) for _ in range(3)).capitalize() + rng.choice([" Labs"," Systems"," Robotics"," Dynamics"," Instruments"])
    if name in seen: continue
    seen.add(name)
    i = len(lines)
    prompt, prompts, para, pool = relations[i % len(relations)]
    if pool: target = rng.choice(pool)
    elif "chief" in prompt: target = f"{rng.choice(firsts)} {rng.choice(lasts)}"
    else: target = str(rng.randint(1950, 2019))
    c, cap = capitals[i % len(capitals)]
    lines.append({"id": f"f{i}", "subject": name, "prompt": prompt, "prompts": prompts, "target": target, "paraphrases": [para], "neighbourhood": [{"prompt": f"The capital of {c} is", "target": cap}]})
with open(out, "w") as f:
    for l in lines: f.write(json.dumps(l) + "\n")
