import sys,json,numpy as np,cv2
def load(n,sc=0.5): return cv2.resize(cv2.imread(f'scans/newport1910/newport1910_s{n:04d}.jpg',0),None,fx=sc,fy=sc)
sift=cv2.SIFT_create(nfeatures=6000)
def match(a,b,sc=0.5):
    """transform mapping sheet b px -> sheet a px (full-res px), via SIFT + RANSAC partial affine"""
    A=load(a,sc); B=load(b,sc); ka,da=sift.detectAndCompute(A,None); kb,db=sift.detectAndCompute(B,None)
    m=cv2.BFMatcher().knnMatch(db,da,k=2); g=[x[0] for x in m if len(x)==2 and x[0].distance<0.75*x[1].distance]
    if len(g)<6: return None,len(g),0
    pb=np.float32([kb[x.queryIdx].pt for x in g])/sc; pa=np.float32([ka[x.trainIdx].pt for x in g])/sc
    M,inl=cv2.estimateAffinePartial2D(pb,pa,method=cv2.RANSAC,ransacReprojThreshold=12)
    return M,len(g),int(inl.sum()) if inl is not None else 0
if __name__=='__main__':
    for a,b in [(16,39),(28,39),(39,40),(39,34)]:
        M,ng,ni=match(a,b); print(a,'<-',b,'good',ng,'inliers',ni,None if M is None else (np.round(M,3).tolist(),'scale',round(float(np.hypot(M[0,0],M[1,0])),4),'rot deg',round(float(np.degrees(np.arctan2(M[1,0],M[0,0]))),2)))
