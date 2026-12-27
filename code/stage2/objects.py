"""New object set for the confirmatory run. Sizes (mm) and masses (g) as published:
  A = Australian Supermarket Object Set, Table 2 (arXiv 2509.09720)
  T = TARGO real-robot objects, Table VIII (arXiv 2407.06168); its YCB items are dropped
      because the screening run already used them.
ASSUMED here, not published: stiffness by material, which containers are part-used.
Rules fixed before any detection result was seen:
  grasped width <= 80 mm; mass <= 800 g; long axis upright; smallest side grasped,
  next side grasped in 30% of trials when it also fits; part-used containers hold 30-100%.
"""
CARD, CAN, PLAST, GLASS, WRAP, SOFT, RIGID = 8e3, 1e5, 1.2e4, 1e5, 4e3, 2e3, 4e4   # N/m, assumed
# name, src, shape, dims, mass, stiffness, part-used
RAW = [
("alcohol_wipes","A","box",(66,107,30),45,CARD,0),("ibuprofen","A","box",(125,49,19),18,CARD,0),
("medistrips","A","box",(74,96,22),13,CARD,0),("tampons","A","box",(107,54,54),95,CARD,0),
("electrolyte_tablets","A","box",(151,38,38),94,CARD,0),("gravy_mix","A","box",(80,191,43),450,CARD,1),
("jelly","A","box",(94,66,29),97,CARD,0),("soup_box","A","box",(110,149,30),89,CARD,0),
("aluminium_foil","A","box",(312,51,52),162,CARD,0),("disposable_gloves","A","box",(220,97,49),373,CARD,0),
("resealable_bags","A","box",(237,91,46),196,CARD,0),("soap_box","A","box",(184,62,54),505,CARD,0),
("toothpaste","A","box",(206,40,52),169,CARD,0),("cookies","A","box",(149,211,68),474,CARD,1),
("crisp_bread","A","box",(162,135,66),158,CARD,1),("milk","A","box",(92,197,58),1074,CARD,1),
("rice_bars","A","box",(156,156,39),170,CARD,0),("tea","A","box",(159,83,61),129,CARD,1),
("water_crackers","A","box",(230,60,60),161,CARD,0),
("bubbles","A","cyl",(102,42),121,PLAST,0),("chest_rub","A","cyl",(68,60),123,PLAST,0),
("bleach","A","cyl",(293,85),1458,PLAST,1),("fish_flakes","A","cyl",(115,60),70,PLAST,1),
("glowsticks","A","cyl",(220,30),96,PLAST,0),("rubbish_bags","A","cyl",(131,56),262,SOFT,0),
("baked_beans","A","cyl",(109,75),485,CAN,0),("condensed_milk","A","cyl",(84,75),445,CAN,0),
("diced_tomatoes","A","cyl",(109,75),471,CAN,0),("stacked_chips","A","cyl",(233,72),183,CARD,1),
("tuna","A","cyl",(39,68),126,CAN,0),("gel_polish_remover","A","box",(40,124,40),127,PLAST,1),
("nail_polish_remover","A","box",(58,146,38),134,PLAST,1),("sunscreen_roll_on","A","cyl",(107,45),105,PLAST,1),
("sunscreen_tube","A","cyl",(178,36),116,SOFT,1),("toothbrush_case","A","box",(30,208,20),24,PLAST,0),
("bbq_sauce","A","cyl",(225,68),632,PLAST,1),("burger_sauce","A","box",(78,156,58),477,PLAST,1),
("hazelnut_spread","A","box",(82,100,65),441,GLASS,1),("noodle_cup","A","cyl",(106,95),94,PLAST,0),
("salt","A","cyl",(205,83),829,CARD,1),("bathroom_cleaner","A","box",(112,258,53),654,PLAST,1),
("dishwasher_powder","A","box",(140,220,65),1128,CARD,1),("dishwashing_liquid","A","box",(91,209,43),510,PLAST,1),
("intimate_wash","A","box",(67,179,40),289,PLAST,1),("toilet_cleaner","A","box",(91,246,55),761,PLAST,1),
("crackers","A","box",(265,77,48),128,WRAP,0),("digestives","A","box",(280,85,38),214,WRAP,0),
("milk_biscuits","A","box",(175,64,45),221,WRAP,0),("scotch_finger","A","box",(170,75,44),257,WRAP,0),
("wafers","A","box",(217,79,23),140,WRAP,0),
("figurine","T","box",(38,46,85),110,RIGID,0),("guinea_pig","T","box",(62,70,115),72,SOFT,0),
("kunkun","T","box",(31,43,60),80,RIGID,0),("sprayer","T","cyl",(165,44.7),39.1,PLAST,0),
("brown_cup","T","cyl",(105,79.8),43.2,PLAST,0),("blue_cup","T","cyl",(61.5,94),26.3,PLAST,0),
("green_box","T","box",(29.5,70,70),38.2,CARD,0),("watering_bottle","T","box",(58.1,76.1,175),47,PLAST,0),
("blue_box","T","box",(41,59.1,132.7),56.9,CARD,0),("glue","T","box",(19.7,50.5,108),48,PLAST,0),
("wooden_block","T","box",(34.3,83.7,147.8),191,CAN,0),("eraser","T","box",(39.7,53,110.1),28.7,SOFT,0),
("red_can","T","cyl",(53.1,46.9),86,CAN,0)]
OBJ = {}
for n, src, sh, d, m, k, part in RAW:
    if sh == "box": a, b, h = sorted(d)
    else: h, a = d; b = None
    if a <= 80 and m <= 800:
        OBJ[n] = dict(src=src, shape=sh, w=float(a), b=b, h=float(h), m=float(m), k=k, part=part,
                      alt=(sh == "box" and b <= 80 and b - a > 1))
NAMES = list(OBJ)
