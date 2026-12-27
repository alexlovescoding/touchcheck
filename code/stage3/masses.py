"""Configuration R: retail masses in grams, fixed before any rollout was seen.
kind: gross = retailer's shipping weight; net+pack = label net weight plus an ASSUMED package weight."""
R = {
 "alphabet_soup":     (336, "gross", "Campbell's condensed vegetable soup 10.5 oz, est. ship weight 0.74 lb, target.com A-14769015"),
 "tomato_sauce":      (257, "net+pack", "Hunt's 8 oz can, 227 g net, openfoodfacts 0027000390054; can 30 g ASSUMED"),
 "cream_cheese":      (231, "net+pack", "Philadelphia 8 oz brick, 227 g net, target.com A-12958523; wrap 4 g ASSUMED"),
 "butter":            (115, "net+pack", "one stick of a 1 lb four-stick pack, 113 g net, target.com A-13422552; wrap 2 g and single-stick choice ASSUMED"),
 "chocolate_pudding": (109, "gross", "Jell-O instant 3.9 oz, est. ship weight 0.24 lb, target.com A-12985543"),
 "ketchup":           (397, "gross", "Heinz 14 oz, est. ship weight 14 oz, target.com A-13651985 (equals net, so bottle may be missing)"),
 "bbq_sauce":         (545, "net+pack", "Sweet Baby Ray's 18 oz, 510 g net, target.com A-14779729; bottle 35 g ASSUMED"),
 "salad_dressing":    (259, "gross", "Hidden Valley Ranch 8 fl oz, est. ship weight 0.57 lb, target.com A-13092365"),
 "milk":              (508, "net+pack", "1 pint = 2 cups of 244 g; carton 20 g and pint size ASSUMED"),
 "orange_juice":      (516, "net+pack", "1 pint = 2 cups of 248 g; carton 20 g and pint size ASSUMED"),
}
SPREAD = 0.02   # unit-to-unit fill variation, 1 sd, ASSUMED
