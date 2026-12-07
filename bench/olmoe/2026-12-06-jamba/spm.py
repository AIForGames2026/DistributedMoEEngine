"""Prints a SentencePiece tokenizer.model's normalizer settings and piece count, read straight from its protobuf (TASK-52).
Usage: spm.py tokenizer.model"""
import sys
b=open(sys.argv[1],'rb').read()
def varint(b,i):
    r=s=0
    while True:
        c=b[i]; i+=1; r|=(c&0x7f)<<s; s+=7
        if c<0x80: return r,i
def fields(b):
    i=0
    while i<len(b):
        k,i=varint(b,i); f,t=k>>3,k&7
        if t==0: v,i=varint(b,i)
        elif t==2: n,i=varint(b,i); v=b[i:i+n]; i+=n
        elif t==5: v=b[i:i+4]; i+=4
        elif t==1: v=b[i:i+8]; i+=8
        yield f,t,v
pieces=[]
for f,t,v in fields(b):
    if f==1:
        p=dict((ff,vv) for ff,tt,vv in fields(v)); pieces.append(p[1].decode())
    if f==3:
        print("normalizer", [(ff, vv if tt==0 else vv[:40]) for ff,tt,vv in fields(v) if ff!=2])
print("pieces", len(pieces), pieces[:6], pieces[1000:1003])
