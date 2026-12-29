"""Joins the generated movements into one take at 720x1280, with steady colour and the real gym (and real you, where nothing moved)."""
import os,av,cv2,sys,numpy as np; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
R=os.environ['COMFYUI']+'/'; I=R+'input/layer/'; S=sys.argv[1]
real=next(x.to_ndarray(format='rgb24') for x in av.open('clips/gym_idle_grey.mp4').decode(video=0)).astype(np.float32)
up=lambda g:cv2.resize(g,(720,1280),interpolation=cv2.INTER_LANCZOS4)
def still(n): im=np.array(Image.open(I+n+'.png').convert('RGB')); c=np.zeros((1365,768,3),np.uint8); c[2:1362]=im; c[:2]=im[0]; c[1362:]=im[-1]; return cv2.resize(c,(720,1280),interpolation=cv2.INTER_AREA).astype(np.float32)
def load(n,a,b): return [x.to_ndarray(format='rgb24') for x in av.open(R+f'output/layer/{n}_00001_.mp4').decode(video=0)][a:b]
bg=np.zeros((1280,720),bool); bg[20:240]=1; bg[240:900,:60]=1; bg[240:640,560:]=1; bg[240:640,60:230]=1
grey=lambda x:cv2.GaussianBlur(x,(0,0),1.2)
def colour(g):   # the model slowly drifts in contrast; the still background shows by how much
    g=up(g).astype(np.float32); ok=bg.copy()
    for _ in range(3):
        a=[np.polyfit(g[...,c][ok][::31],real[...,c][ok][::31],1) for c in range(3)]; h=np.stack([g[...,c]*a[c][0]+a[c][1] for c in range(3)],-1); ok=bg&(np.abs(h-real).max(2)<22)
    return h.clip(0,255)
def keep(h): d=cv2.GaussianBlur(np.abs(grey(h)-grey(real)).max(2),(0,0),5); return np.clip((15-d)/7,0,1)
def run(parts):
    P=ThreadPoolExecutor(8); out=[]
    for n,a,b in parts:
        q=list(P.map(colour,load(n,a,b)))
        if out:   # both sides were pinned to the same picture, so a short blend hides what little differs
            k=4 if n!='a2' else 0   # moving here: a blend would show a double face
            if not k: out+=q; continue
            tail=out[-k:]; out[-k:]=[t*(1-(j+1)/(k+1))+q[j]*(j+1)/(k+1) for j,t in enumerate(tail)]; q=q[k:]
        out+=q
    K=np.stack(list(P.map(keep,out))); K=np.stack([K[max(0,i-3):i+4].min(0) for i in range(len(K))]); K=np.stack(list(P.map(lambda k:cv2.GaussianBlur(k,(0,0),4),K)))
    K=np.stack([K[max(0,i-2):i+3].mean(0) for i in range(len(K))]); print('real pixels kept %.0f%%'%(K.mean()*100))
    return [(f*(1-k[...,None])+real*k[...,None]).clip(0,255).astype(np.uint8) for f,k in zip(out,K)]
if __name__=='__main__':
    sys.path.insert(0,'.'); import talker as T
    f=run([('s2',0,97),('s3',0,50),('a2',0,73)]); np.save(S+'/off_take.npy',np.stack(f)); d=[np.abs(f[i][::4,::4].astype(int)-f[i+1][::4,::4]).mean() for i in range(len(f)-1)]
    print(len(f),'frames, steps at joins',[round(max(d[j-5:j+5]),1) for j in (95,141)],'typical',round(float(np.median(d)),1),'max',round(max(d),1)); T.write(S+'/off_take.mp4',iter(f),len(f),np.zeros(int(len(f)/25*48000),np.float32))
    ids=[0,30,50,75,96,110,125,142,165,190,len(f)-1]; s=Image.new('RGB',(len(ids)*230,410+230))
    for k,i in enumerate(ids): s.paste(Image.fromarray(f[i]).resize((230,410),3),(k*230,0)); s.paste(Image.fromarray(f[i][230:440,240:450]).resize((230,230),3),(k*230,410))
    s.save(S+'/fin.png')
