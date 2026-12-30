import json,subprocess,os,io
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
A=json.load(open('data/key.json'));os.makedirs('sheet',exist_ok=True)
W,H=400,225; FR=[0,.3,.6,.85,1]
def dur(f): return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f],capture_output=True,text=True).stdout)
def grab(f,t,w=W,h=H):
    for back in (0,.1,.3,.8):
        r=subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',f'{max(0,t-back):.3f}','-i',f,'-frames:v','1','-vf',f'scale={w}:{h}','-f','image2pipe','-c:v','png','-'],capture_output=True).stdout
        if r: return Image.open(io.BytesIO(r)).convert('RGB')
    return Image.new('RGB',(w,h))
def do(a):
    if a['id']<55: return
    m=a['meta'];im=Image.new('RGB',(W*5,H*3+24),'white');d=ImageDraw.Draw(im)
    d.text((4,6),f"#{a['id']:03d}  TASK: {m.get('current_task')}",fill='black',font_size=15)
    y=0
    for k in('ext1','ext2','wrist'):
        s=str(m.get(k+'_cam_serial'));f=f"vid/{a['id']:03d}_{s}.mp4"
        if os.path.exists(f):
            D=dur(f)
            for j,x in enumerate(FR): im.paste(grab(f,x*(D-.07)),(j*W,24+y*H))
        y+=1
    im.save(f"sheet/{a['id']:03d}.jpg",quality=82)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as ex: list(ex.map(do,A))
