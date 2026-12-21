#!/usr/bin/env python3
"""Minimal GGUF reader: dump KV metadata and tensor list. Read-only, host-side."""
import struct, sys

TYPES = {0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'str',9:'arr',10:'u64',11:'i64',12:'f64'}
ESZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
FMT = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',10:'<Q',11:'<q',12:'<d'}

class R:
    def __init__(self, data):
        self.d = data; self.p = 0
    def take(self, n):
        v = self.d[self.p:self.p+n]; self.p += n; return v
    def u8(self): return self.take(1)[0]
    def u32(self): return struct.unpack('<I', self.take(4))[0]
    def i8(self): return struct.unpack('<b', self.take(1))[0]
    def i16(self): return struct.unpack('<h', self.take(2))[0]
    def u16(self): return struct.unpack('<H', self.take(2))[0]
    def u64(self): return struct.unpack('<Q', self.take(8))[0]
    def f32(self): return struct.unpack('<f', self.take(4))[0]
    def f64(self): return struct.unpack('<d', self.take(8))[0]
    def i32(self): return struct.unpack('<i', self.take(4))[0]
    def i64(self): return struct.unpack('<q', self.take(8))[0]
    def s(self):
        n = self.u64(); return self.take(n).decode('utf-8', 'replace')
    def val(self, t, depth=0):
        if t == 8: return self.s()
        if t == 9:
            it = self.u32(); n = self.u64()
            if it == 8:
                return ['<str:%d>' % self.u64() for _ in range(n)]
            esz = ESZ[it]
            return [struct.unpack(FMT[it], self.take(esz))[0] if it not in (7,) else self.take(esz)[0] for _ in range(n)]
        if t == 7: return bool(self.u8())
        return {6:self.f32,12:self.f64,5:self.i32,11:self.i64,4:self.u32,10:self.u64,0:self.u8,1:self.i8,2:self.u16,3:self.i16}[t]()

def dump(path, want_tensors=False, filter_str=None):
    with open(path, 'rb') as f:
        data = f.read()
    r = R(data)
    magic = r.take(4)
    assert magic == b'GGUF', magic
    ver = r.u32(); n_tensors = r.u64(); n_kv = r.u64()
    print(f'== {path}: version={ver} n_tensors={n_tensors} n_kv={n_kv}')
    kvs = {}
    for _ in range(n_kv):
        k = r.s(); t = r.u32(); v = r.val(t)
        kvs[k] = v
        sv = repr(v)
        if filter_str and not any(f in k for f in filter_str):
            if len(sv) > 120: sv = sv[:120] + '...'
            print(f'  {k} [{TYPES[t]}] = {sv}')
    # tensors
    for _ in range(n_tensors):
        name = r.s(); n_dims = r.u32(); dims = [r.u64() for _ in range(n_dims)]
        t = r.u32(); off = r.u64()
        nel = 1
        for d in dims: nel *= d
        if want_tensors:
            print(f'  TENSOR {name} dims={dims} type={t} offset={off}')
    return kvs

if __name__ == '__main__':
    args = sys.argv[1:]
    want_t = '--tensors' in args
    args = [a for a in args if a != '--tensors']
    filt = args[1:] if len(args) > 1 else None
    kvs = dump(args[0], want_t, filt)