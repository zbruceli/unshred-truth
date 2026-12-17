exec(open('extract.py').read().split('tiles=[]')[0])
from order import *
import math
clean=[]
for j,((x,y),(a,b),ang) in enumerate(boxes):
 w=45 if min(a,b)>40 else 34
 h=470 if max(a,b)>300 else 202
 x=round(x*2)/2;y=round(y*2)/2
 ang+=90 if a>b else 0
 X=int(x)-42;Y=int(y)-h//2-3
 t=im[Y:Y+h+8,max(0,X):int(x)+43]
 x-=max(0,X);y-=Y
 v,u=np.indices(t.shape[:2])
 u=u-x;v=v-y
 theta=np.deg2rad(ang)
 def xy(q):
  c,s=math.cos(q),math.sin(q)
  return u*c+v*s,v*c-u*s
 xx,yy=xy(theta)
 core=(abs(xx)<w/2+.85)&(abs(yy)<h/2+.85)&(t[:,:,1]>55)
 # bound angle from long edges
 z=(core & (abs(xx)>w/2-1) & (abs(yy)>20))
 d=(np.sign(xx[z])*w/2-xx[z])/yy[z]
 if len(d):
  lo=d[xx[z]*yy[z]<0].max(initial=-.005)
  hi=d[xx[z]*yy[z]>0].min(initial=.005)
  theta+=.5*(lo+hi)
 xx,yy=xy(theta)
 mask=(((abs(xx)<w/2-.035)&(abs(yy)<h/2-.035))|core).astype('f')
 M=cv2.getRotationMatrix2D((x,y),np.rad2deg(theta),1)
 M[:,2]+=[(w-1)/2-x,(h-1)/2-y]
 def warp(q):return cv2.warpAffine(q,M,(w,h),flags=cv2.INTER_CUBIC)
 s=warp(t*mask[:,:,None])/warp(mask)[:,:,None]
 if j+1 not in ink and (s[:,:,1]<140).any():print('check',j+1,(s[:,:,1]<140).sum(),s[:,:,1].min())
 clean.append(s.clip(0,255).round().astype('uint8'))
pickle.dump(clean,open('clean','wb'))
