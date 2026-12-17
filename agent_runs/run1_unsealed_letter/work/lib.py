import numpy as np,cv2,pickle
tiles=pickle.load(open('tiles','rb'))
def tile(i):
 t=tiles[abs(i)-1]
 return t if i>0 else t[::-1,::-1]
ink=[i+1 for i,t in enumerate(tiles) if (t[3:-3,3:-3,1]<165).sum()>4]
def sheet(rows,name='s.png',gap=7,scale=.8):
 W=max(map(len,rows))*(45+gap)+gap
 arr=np.full((len(rows)*510,W),170,np.uint8)
 for j,row in enumerate(rows):
  for k,i in enumerate(row):
   x=gap+k*(45+gap); y=j*510+30
   if i:
    t=tile(i)[:,:,1]
    arr[y:y+len(t),x:x+t.shape[1]]=t
    cv2.putText(arr,str(i),(x-2,y-7),0,.55,0,1,cv2.LINE_AA)
 cv2.imwrite(name,cv2.resize(arr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
if __name__=='__main__':
 print(len(ink),[(i,t.shape) for i in ink if (t:=tile(i)).shape!=(470,45,3)])
 sheet([ink[j:j+34] for j in range(0,len(ink),34)])
rev=[10,18,33,37,42,52,54,72,73,79,84,88,93,99,100,109,111,122,142,151,163,172,181,186,187,189,194,195,206,216,221,224,226,227,236,248,262,269,275,284,290,301,304,306,312,326,331,335,344,348,358,364,365,366,367,378,379,384,385,395,399,404,405,407,423]
orient=[-i if i in rev else i for i in ink]
def profile(i):
 t=tile(i)[1:-1,1:-1,1]
 p=(t<160).sum(1)>0
 pts=np.where(p)[0]+1
 return [(int(g.min()),int(g.max())) for g in np.split(pts,np.where(np.diff(pts)>10)[0]+1) if len(g)]
