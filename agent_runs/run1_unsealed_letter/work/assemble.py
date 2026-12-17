from order import *
from PIL import Image
tiles[:]=pickle.load(open('clean','rb'))
blanks=[i for i in range(1,425) if i not in ink]
print('blank min',min(tile(i)[:,:,1].min() for i in blanks))
page=np.full((3508,2480,3),[245,249,250],np.uint8)
plan=[]
for y in range(8):
 row=rows[y] if y<4 else []
 ids=[]
 for x in range(53):
  if 5<=x<len(row)+5:
   i=row[x-5]
  else:
   i=next(i for i in blanks if tile(i).shape[:2]==(202 if y==7 else 470,34 if x==52 else 45))
   blanks.remove(i)
  ids.append(i)
  t=tile(i)
  ox=47*x+1;oy=472*y+1
  page[oy:oy+t.shape[0],ox:ox+t.shape[1]]=t
 plan.append(ids)
assert sorted(abs(i) for r in plan for i in r)==list(range(1,425))
np.savetxt('placement.txt',plan,fmt='%d')
cv2.imwrite('unfilled.png',page)
def bridge(p,pitch,n):
 for x in np.arange(1,n)*pitch:
  a=p[:,x-2].astype('f')
  b=p[:,x+1].astype('f')
  for pos,s in [(x-1,1/3),(x,2/3)]:
   v=a*(1-s)+b*s
   p[:,pos]=v.round().astype('uint8')
bridge(page,47,53)
bridge(page.transpose(1,0,2),472,8)
Image.fromarray(page[:,:,::-1]).save('../reconstructed.png',dpi=(300,300))
cv2.imwrite('crop.png',page[220:1820,200:2260])
