import gzip, struct, numpy as np
DT={2:np.uint8,4:np.int16,8:np.int32,16:np.float32,64:np.float64,256:np.int8,512:np.uint16,768:np.uint32}
def load(p):
    b=gzip.open(p).read()
    e='<' if struct.unpack('<i',b[:4])[0]==348 else '>'
    dim=struct.unpack(e+'8h',b[40:56]); dt=struct.unpack(e+'h',b[70:72])[0]
    pix=struct.unpack(e+'8f',b[76:108]); off=int(struct.unpack(e+'f',b[108:112])[0])
    sl,inter=struct.unpack(e+'2f',b[112:120])
    n=dim[0]; shp=dim[1:1+n]
    a=np.frombuffer(b,dtype=np.dtype(DT[dt]).newbyteorder(e),count=int(np.prod(shp)),offset=off).reshape(shp[::-1]).T
    a=a.astype(np.float32)
    if sl not in (0,1): a=a*sl+inter
    return a, pix[1:1+n]
