"""Answer the frozen ten-way question on saved pictures. see6.py DIR -> DIR/vision.json {"id_check": {object: score}}"""
import sys, json, glob, os, numpy as np, loop as L
from PIL import Image
D = sys.argv[1]; F = sorted(glob.glob(D + "/*_0.png")); E = L.Eyes(); O = {}
for i, f in enumerate(F): O[os.path.basename(f)[:-6]] = E([[np.asarray(Image.open(f)), np.asarray(Image.open(f[:-5] + "1.png"))]])[0]
json.dump(O, open(D + "/vision.json", "w")); print("vision", len(O))
