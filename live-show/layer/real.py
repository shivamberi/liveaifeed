import os,sys,cv2,numpy as np,torch; from PIL import Image
from transformers import Sam2Model,Sam2Processor
I=os.environ['COMFYUI']+'/input/layer/'; rd=lambda n:np.array(Image.open(I+n+'.png').convert('RGB'))
P=Sam2Processor.from_pretrained('models/sam2'); M=Sam2Model.from_pretrained('models/sam2',dtype=torch.float16).cuda().eval()
def seg(im,pts):
    x=P(images=Image.fromarray(im),input_points=[[[p[:2] for p in pts]]],input_labels=[[[p[2] for p in pts]]],return_tensors='pt').to('cuda'); x['pixel_values']=x['pixel_values'].half()
    with torch.inference_mode(): o=M(**x,multimask_output=False)
    return P.post_process_masks(o.pred_masks.float().cpu(),x['original_sizes'].cpu())[0][0,0].numpy().astype(np.uint8)
H=rd('home'); g=lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2GRAY); person=seg(H,[[380,560,1],[380,900,1],[120,1000,1],[640,1000,1],[380,1250,1],[60,300,0]])
sift=cv2.SIFT_create(5000); kh,dh=sift.detectAndCompute(g(H),(1-cv2.dilate(person,np.ones((25,25))))*255)
jobs={'worn2':[[230,900,1],[620,900,1],[130,1100,1],[650,1100,1],[390,900,0],[390,500,0],[300,1300,0]],'hold_b':[[380,900,1],[250,1150,1],[520,1150,1],[380,560,0],[90,800,0],[120,1300,0]]}
for n,pts in jobs.items():
    G=rd(n); k,d=sift.detectAndCompute(g(G),None); m=[a for a,b in cv2.BFMatcher().knnMatch(d,dh,k=2) if a.distance<.7*b.distance]
    A,i=cv2.estimateAffinePartial2D(np.float32([k[a.queryIdx].pt for a in m]),np.float32([kh[a.trainIdx].pt for a in m]),ransacReprojThreshold=2); print(n,'matches',int(i.sum()),'shift',A.round(3).tolist())
    G=cv2.warpAffine(G,A,(768,1360),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    hood=seg(G,pts); body=seg(G,[[p[0],p[1],1] for p in pts if p[2]]+[[380,500,1],[390,900,1],[300,1300,1],[60,300,0]])
    np.save(f'{sys.argv[1]}/m_{n}.npy',np.stack([hood,body,person])); Image.fromarray(G).save(I+n+'_al.png')
    v=G.copy(); v[hood>0]=v[hood>0]//2+np.uint8([127,0,0]); v[(body>0)&(hood==0)]=v[(body>0)&(hood==0)]//2+np.uint8([0,90,0]); Image.fromarray(v).save(I+n+'_m.png')
B=lambda m,s:cv2.GaussianBlur(m.astype(np.float32),(0,0),s)[...,None]; E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2); yy,xx=np.mgrid[:1360,:768]
for n in jobs:
    G=rd(n+'_al').astype(np.float32); hood,body,per=np.load(f'{sys.argv[1]}/m_{n}.npy'); hood=cv2.morphologyEx(hood,cv2.MORPH_CLOSE,E(9))
    if n=='worn2': hood[(xx>440)&(xx<560)&(yy>640)&(yy<1190)&(G.mean(2)<115)]=1; hood=cv2.morphologyEx(hood,cv2.MORPH_CLOSE,E(9))
    free=(cv2.dilate(body|per|hood,E(7))==0); G*=(H[free].astype(np.float32).mean(0)/G[free].mean(0))
    head=(yy<(720 if n!='worn2' else 1055))&(cv2.dilate(hood,E(2))==0)&(cv2.dilate(per,E(2))>0)&(xx>190)&(xx<590)
    if n!='worn2': head&=(np.abs(xx-370)<150)&(yy<720)
    w=np.maximum(B(free,3),B(head,2)*(np.clip((1055-yy)/40,0,1)[...,None] if n=='worn2' else 1)); out=G*(1-w)+H*w
    out=out.clip(0,255).astype(np.uint8)
    if n=='worn2':
        z=np.zeros((1360,768),np.uint8); z[845:890,500:528]=1; z=z&hood; out=cv2.inpaint(out,z*255,5,cv2.INPAINT_TELEA)
    Image.fromarray(out).save(I+{'worn2':'WORN','hold_b':'HOLD'}[n]+'.png')
