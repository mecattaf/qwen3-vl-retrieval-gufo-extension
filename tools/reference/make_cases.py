#!/usr/bin/env python3
"""Regenerate tests/fixtures/cases/*.json (run from the repo root; plain python3, no dependencies)."""
import json
T=lambda s:{"type":"text","text":s}
I=lambda f:{"type":"image","file":f"images/{f}.png"}
tierA={"grad_224x224","shapes_448x320","checker_96x64","text_640x480","alpha_256x256"}
def tier(parts):
    imgs=[p["file"].split("/")[-1][:-4] for p in parts if p["type"]=="image"]
    return "B" if any(i not in tierA for i in imgs) else "A"
sents=["The telescope collected faint light from a galaxy billions of years away.",
"Astronomers measure the redshift of spectral lines to estimate how fast it recedes.",
"Stars form inside dense clouds of gas and dust that collapse under their own gravity.",
"A massive star ends its life in a supernova and leaves behind a neutron star or a black hole.",
"Planets orbit their stars in ellipses, and the closest ones complete a year in days.",
"The cosmic microwave background is the oldest light we can observe in the universe.",
"Dark matter is inferred from how galaxies rotate faster than their visible mass allows.",
"Observatories on mountain tops avoid most of the turbulence of the lower atmosphere."]
long=" ".join(f"Paragraph {k+1}. "+" ".join(sents[(k+j)%8] for j in range(6)) for k in range(18))
emb=[]
def add(id,parts,instr=None,group=None):
    c={"id":id,"instruction":instr,"parts":parts,"tier":tier(parts)}
    if group: c["group"]=group
    emb.append(c)
add("t01_cat",[T("A cat is sleeping on the warm windowsill.")],group="pets")
add("t02_kitten",[T("The kitten curled up on the sofa and purred softly.")],group="pets")
add("t03_markets",[T("Stock markets fell sharply as interest rates rose.")],group="finance")
add("t04_multilingual",[T("Le chat dort sur le canapé. Die Katze schläft auf dem Sofa. El gato duerme en el sofá.")],group="pets")
add("t05_zh",[T("央行宣布上调利率,股市随之下跌,投资者转向债券。")],group="finance")
add("t06_ja",[T("東京は日本の首都で、世界でも有数の人口の多い都市です。")],group="geography")
add("t07_long",[T(long)],group="astronomy")
add("t08_instr_period",[T("Neutron stars are formed from the collapsed cores of massive stars.")],"Represent the query for retrieving relevant scientific papers.","astronomy")
add("t09_instr_nopunct",[T("def add(a, b): return a + b")],"Retrieve code snippets that solve the problem")
add("t10_instr_excl",[T("Simmer the tomato sauce for twenty minutes, stirring often.")],"Find passages about cooking!","cooking")
add("t11_instr_q",[T("The movie was a delight from start to finish.")],"Is this sentence a positive review?")
add("t12_emoji",[T("Hello 🌍! Emoji test 🎉🎉 with a tab\tand a newline\nin the text.")])
for n,f in enumerate(["grad_224x224","shapes_448x320","checker_96x64","text_640x480","alpha_256x256","scene_500x375","stripes_1000x667","tiny_50x40"],1):
    add(f"i{n:02d}_{f}",[I(f)])
add("m01_grad_text",[I("grad_224x224"),T("A colourful gradient with a white ring in the middle.")])
add("m02_shapes_text",[I("shapes_448x320"),T("Geometric shapes: a red rectangle, a blue ellipse and a green triangle.")])
add("m03_report_instr",[I("text_640x480"),T("Quarterly report with a bar chart.")],"Represent this document page for retrieval.")
add("m04_scene_text",[I("scene_500x375"),T("A house under a blue sky.")])
assert len(emb)==24
json.dump({"schema":1,"default_instruction":"Represent the user's input.","cases":emb},open("tests/fixtures/cases/embedding_cases.json","w"),ensure_ascii=False,indent=1)
D=lambda id,parts,rel:{"id":id,"parts":parts,"relevant":rel}
Q=[]
def q(id,instr,qparts,docs):
    allp=qparts+[p for d in docs for p in d["parts"]]
    Q.append({"id":id,"instruction":instr,"query":{"parts":qparts},"documents":docs,"tier":tier(allp)})
q("q1_text_text",None,[T("How do I bake sourdough bread at home?")],[
 D("d1",[T("To bake sourdough, mix flour, water, salt and active starter, let the dough rise overnight, shape it and bake in a hot covered pot.")],True),
 D("d2",[T("A sourdough starter is a fermented mix of flour and water that you feed daily so it can leaven bread.")],True),
 D("d3",[T("The GPU memory hierarchy has registers, shared memory, caches and global memory with very different latencies.")],False),
 D("d4",[T("The Roman Republic gave way to the Empire after the civil wars that followed the death of Caesar.")],False)])
q("q2_text_image","Given a description, retrieve images that match it.",[T("A house with a red roof under a blue sky.")],[
 D("d1",[I("scene_500x375")],True),
 D("d2",[I("checker_96x64")],False),
 D("d3",[I("text_640x480")],False),
 D("d4",[I("tiny_50x40")],False)])
q("q3_image_text",None,[I("grad_224x224")],[
 D("d1",[T("A smooth colour gradient with a white ring drawn in the middle.")],True),
 D("d2",[T("An abstract picture where colours blend gradually from one corner to the other.")],True),
 D("d3",[T("Quarterly tax filing deadlines for small businesses.")],False),
 D("d4",[T("A recipe for tomato soup with basil and cream.")],False)])
q("q4_mixed",None,[I("text_640x480"),T("What revenue growth does this report state?")],[
 D("d1",[T("Revenue grew 12 percent in the quarter.")],True),
 D("d2",[I("text_640x480"),T("The quarterly report page with a bar chart.")],True),
 D("d3",[I("alpha_256x256")],False),
 D("d4",[T("The migration route of Arctic terns spans both poles.")],False)])
json.dump({"schema":1,"default_instruction":"Given a search query, retrieve relevant candidates that answer the query.","queries":Q},open("tests/fixtures/cases/rerank_cases.json","w"),ensure_ascii=False,indent=1)
print(len(long))
