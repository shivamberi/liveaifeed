import os,sys,cv2,numpy as np; from PIL import Image
I=os.environ['COMFYUI']+'/input/layer/'; rd=lambda n:np.array(Image.open(I+n+'.png').convert('RGB')).astype(np.float32)
H,W=rd('home'),rd('WORN'); hood,body,per=np.load(sys.argv[1]+'/m_worn2.npy'); yy,xx=np.mgrid[:1360,:768]; E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
hood=cv2.morphologyEx(hood,cv2.MORPH_CLOSE,E(9))
def make(name,flip):   # the side that is still dressed comes from the hoodie picture, everything else is the real photo
    side=(xx<372) if not flip else (xx>372); h=(hood>0)&side; q=cv2.dilate(h.astype(np.uint8),E(2))
    limb=side&((yy>1130)&((xx<285) if not flip else (xx>545)))   # the hand and thigh under the cuff
    gone=(per>0)&(body==0)&side                                    # where only the real bare arm was
    w=cv2.GaussianBlur((q|limb|gone|cv2.dilate(((body==0)&side&(cv2.dilate(per,E(6))>0)).astype(np.uint8),E(1))).astype(np.float32),(0,0),1.6)
    soft=np.clip((320-xx)/70,0,1) if not flip else np.clip((xx-510)/70,0,1); w=np.where((yy>1090)&~q.astype(bool),np.maximum(cv2.GaussianBlur((limb|gone).astype(np.float32),(0,0),12)*(cv2.dilate(q,E(1))==0),soft*np.clip((yy-1090)/40,0,1)),w)[...,None]
    Image.fromarray((W*w+H*(1-w)).clip(0,255).astype(np.uint8)).save(I+name+'.png')
make('HALF_L',False); make('HALF_R',True)
