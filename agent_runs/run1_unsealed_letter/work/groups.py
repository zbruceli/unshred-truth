from lib import *
A=[11,-399,159,-221,-335,-151,-365]
B=[];C=[];D=[]
for i in orient:
 if i in A:continue
 p=profile(i)
 if p[0][0]<3:C.append(i)
 elif p[0][1]>=100:B.append(i)
 else:D.append(i)
if __name__=='__main__':
 for r in [A,B,C,D]:print(len(r),r)
 sheet([A+[152,368,-366,311],B,C,D],'g.png',gap=6,scale=1)
def gray(i):
 t=tile(i)[:,:,1].astype(float)
 # mask edges by dividing scan by expected brightness
 for a in (t,t.T):
  for edge in (a[0],a[-1]):
   edge[:]=np.where((edge>90)&(np.maximum(a[1] if np.shares_memory(edge,a[0]) else a[-2],0)>185),249,edge)
 return np.clip((249-t)/222,0,1)
def show(rows,name='p.png',gap=2,scale=1):
 m=max(map(len,rows))
 out=np.full((len(rows)*505,m*(45+gap)+5),252,'uint8')
 for j,r in enumerate(rows):
  for k,i in enumerate(r):
   x=(45+gap)*k+2;y=j*505+28
   if i:
    out[y:y+470,x:x+45]=(249-222*gray(i)).astype('uint8')
    cv2.putText(out,str(i),(x,y-6),0,.48,85,1,cv2.LINE_AA)
 cv2.imwrite(name,cv2.resize(out,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
