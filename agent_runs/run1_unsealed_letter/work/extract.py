import numpy as np,cv2,collections
im=cv2.imread('../../../handoff/p4_single_letter/shreds.png')
print(im.shape,im[50,50])
g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
cnts=cv2.findContours(cv2.morphologyEx((g>125).astype("uint8"),cv2.MORPH_CLOSE,np.ones((19,13),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
boxes=sorted([cv2.minAreaRect(c) for c in cnts if cv2.contourArea(c)>3000],key=lambda b:(int(b[0][1]//495),b[0][0]))
print(len(boxes),collections.Counter(tuple(round(z,0) for z in sorted(b[1])) for b in boxes))
tiles=[]
for j,((x,y),(a,b),ang) in enumerate(boxes):
 w=45 if min(a,b)>40 else 34
 h=470 if max(a,b)>300 else 202
 if abs(max(a,b)-h)>2: print(j,x,y,a,b)
 ang+=90 if a>b else 0
 M=cv2.getRotationMatrix2D((x,y),ang,1)
 M[:,2]+=[(w-1)/2-x,(h-1)/2-y]
 out=cv2.warpAffine(im,M,(w,h),flags=cv2.INTER_CUBIC)
 tiles.append(out)
import pickle
pickle.dump(tiles,open('tiles','wb'))
