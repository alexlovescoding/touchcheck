"""~10 s vertical video from a real replayed episode. python stage3/story.py CLIP OUT ASKED GOT EXPECTED_G MEASURED_G STOP_S"""
import subprocess, sys
from PIL import Image, ImageDraw, ImageFont
clip, out, ask, got, exp, mea, stop = sys.argv[1:8]; stop = float(stop)
F = lambda n, b=1: ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{'Bold' if b else 'Regular'}.ttc", n, index=2)
def card(name, top, bottom=None, red=False):
    im = Image.new("RGBA", (1080, 1920)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((60, 90, 1020, 300), 28, fill=(15, 18, 24, 225)); d.text((540, 195), top, font=F(62), fill="white", anchor="mm")
    if bottom:
        d.rounded_rectangle((60, 1330, 1020, 1690), 28, fill=(150, 28, 28, 235) if red else (15, 18, 24, 225))
        for i, (t, s) in enumerate(bottom): d.text((540, 1400 + i * 110), t, font=F(s), fill="white", anchor="mm")
    d.text((540, 1800), "Simulation · real episode, swapped instruction · stop simulated afterwards", font=F(24, 0), fill="white", anchor="mm", stroke_width=2, stroke_fill="black"); im.save(name)
card("/tmp/c1.png", f"User asked for: {ask}"); card("/tmp/c2.png", f"User asked for: {ask}", [(f"The robot picked up {got}", 60)])
card("/tmp/c3.png", f"User asked for: {ask}", [("Wrong weight: stop", 66), (f"expected about {exp} g", 50), (f"measured about {mea} g", 50)], True)
s = 1.5 + stop; g = s - .5                                   # 1.5 s opening hold; lift is 0.5 s before the stop
subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", clip, "-i", "/tmp/c1.png", "-i", "/tmp/c2.png", "-i", "/tmp/c3.png", "-filter_complex",
  f"[0]tpad=start_duration=1.5:start_mode=clone:stop_duration=1.5:stop_mode=clone[v];[v][1]overlay=enable='lt(t,{g})'[a];[a][2]overlay=enable='between(t,{g},{s})'[b];[b][3]overlay=enable='gt(t,{s})'",
  "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-r", "20", out], check=True)
