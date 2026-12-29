"""Puts the real face, with new words, on every frame of the hoodie take."""
import sys,copy,gc,cv2,numpy as np,torch; sys.path[:0]=['.',sys.argv[1]]; S=sys.argv[1]
import face,host,librosa,talker as T,lipsync as L,finish as F; from PIL import Image
from core.atomic_components.motion_stitch import transform_keypoint as tk
LINES=[[0.4,"Let me grab this hoodie."],[3.0,"First arm in."],[5.6,"And the other side. There we go."],
 [8.9,"So this is a zip hoodie, a dark charcoal grey, and I'm wearing it open over the top."],[14.6,"It sits quite relaxed on the shoulders, and you still see the print underneath."],
 [18.9,"Alright, let me take it off again."],[22.0,"Other arm out."],[24.2,"And I'll just put it down here."]]
def main():
    off=F.run([('s2',0,97),('s3',0,49),('a2',0,73)]); worn=F.run([('w1',0,121),('w2',0,121)]); on=off[::-1]
    def j(a,b,k=4): return a[:-k]+[cv2.addWeighted(x,1-(i+1)/(k+1),y,(i+1)/(k+1),0) for i,(x,y) in enumerate(zip(a[-k:],b[:k]))]+b[k:]
    fr=j(j(on,worn),off); n=len(fr); print(n,'frames')
    H=host.Host('show/gym.json',footage=False); D=H.face; calm=F.real.astype(np.uint8)
    with torch.inference_mode():
        c=D.prepare(fr,calm); print('face used in',int((c.front>0).sum())); H.voices(); wave=host.lines(H,LINES,n/25); H.tts=None; gc.collect(); torch.cuda.empty_cache()
        mv=D.motion(c,librosa.resample(wave,orig_sr=48000,target_sr=16000),25,7)
        src=c.calm; s0=src['x_s_info_lst'][0]; feat=torch.from_numpy(np.asarray(src['f_s_lst'][0])).cuda().half(); ks=torch.from_numpy(np.asarray(tk(s0),np.float32)).cuda().half()
        eye=np.zeros((21,3),bool); eye[[11,13,15,16,18]]=1; eye=eye.reshape(1,-1); pts=L.track(fr); out=[]; look=[]
        def seen(i):   # how much of the lower face shows skin: a sleeve or hand in front does not
            p=pts[i]
            if p is None: return 0.
            m=np.zeros((1280,720),np.uint8); cv2.fillConvexPoly(m,cv2.convexHull(p[[234,454,152,172,397,4],:2].astype(np.int32)),1); q=fr[i][m>0].astype(int); return float(((q[:,0]-q[:,2])>14).mean())
        vis=np.array([seen(i) for i in range(n)]); base=np.median(vis[vis>0]); ok=vis>base*.86; ok=np.array([ok[max(0,i-3):i+4].min() for i in range(n)]).astype(float); ok=np.array([ok[max(0,i-2):i+3].mean() for i in range(n)])*(ok>0)
        print('skin seen usually %.2f, covered in'%base,[i for i in range(n) if vis[i]<=base*.86 and c.front[i]>0]); w0=c.front.copy(); c.front=c.front*ok
        import time; t0=time.time(); print('faces',flush=True)
        for i,f in enumerate(fr):
            if i%100==0: print(i,round(time.time()-t0),'s',flush=True)
            if i>=len(mv) or c.front[i]==0 or pts[i] is None: out.append(f); continue
            g=c.info['x_s_info_lst'][i]; d=dict(g); d['kp']=s0['kp']; d['exp']=np.where(eye,g['exp'],mv[i]['exp']).astype(np.float32); kd=torch.from_numpy(np.asarray(tk(d),np.float32)).cuda().half()
            y=(D.draw(D.warp(feat,ks,kd)).float().clamp(0,1)[0].permute(1,2,0)*255).cpu().numpy(); M=c.info['M_c2o_lst'][i][:2].astype(np.float64)
            q0=pts[i][:,:2]; X,Y=(max(0,int(v)-60) for v in q0.min(0)); X2,Y2=min(720,int(q0[:,0].max())+60),min(1280,int(q0[:,1].max())+60); M[:,2]-=[X,Y]
            new=cv2.warpAffine(y,M,(X2-X,Y2-Y),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); G=f[Y:Y2,X:X2].astype(np.float32)
            m=np.zeros((Y2-Y,X2-X),np.uint8); cv2.fillConvexPoly(m,cv2.convexHull((q0-[X,Y]).astype(np.int32)),1); m=cv2.erode(m,np.ones((7,7),np.uint8)).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),5)
            b=lambda x:cv2.GaussianBlur(x,(0,0),22); w=b(m)[...,None]+1e-3; new+=b((G-new)*m[...,None])/w*.8
            gap=cv2.GaussianBlur(np.abs(new-G).mean(2),(0,0),7); m=m*np.clip((55-gap)/20,0,1)*c.front[i]
            r=f.copy(); r[Y:Y2,X:X2]=(new*m[...,None]+G*(1-m[...,None])).clip(0,255).astype(np.uint8); out.append(r)
    np.savez(S+'/pts.npz',p=np.array([p if p is not None else np.zeros_like(next(q for q in pts if q is not None)) for p in pts])); print(T.write('media/filmed/hoodie_test.mp4',iter(out),n,wave))
    ids=[66,68,70,71,72,73,74,76,560,578,580,582,584,586]; s=Image.new('RGB',(len(ids)*200,800))
    for k,i in enumerate(ids):
        p=pts[i]; x,y=(p[:,:2].mean(0) if p is not None else (330,520)); x1,y1=int(np.clip(x-120,0,480)),int(np.clip(y-120,0,1040))
        for r,q in enumerate((fr,out)): s.paste(Image.fromarray(q[i][y1:y1+240,x1:x1+240]).resize((200,200),3),(k*200,r*200))
        s.paste(Image.fromarray(out[i]).resize((200,356),3),(k*200,420))
    s.save(S+'/ff.png')
if __name__=='__main__': main()
