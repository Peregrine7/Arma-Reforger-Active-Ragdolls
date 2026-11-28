import struct, sys, zlib, os
pak, out, pref = sys.argv[1], sys.argv[2], sys.argv[3]
f = open(pak, 'rb')
assert f.read(4) == b'FORM'; f.read(4); assert f.read(4) == b'PAC1'
chunks = {}
while True:
    h = f.read(8)
    if len(h) < 8: break
    tag, ln = h[:4].decode(), struct.unpack('>I', h[4:])[0]
    chunks[tag] = f.tell()
    if tag == 'FILE':
        data = f.read(ln); break
    f.seek(ln, 1)
p = 0; n = 0
def node(path):
    global p, n
    t = data[p]; nl = data[p+1]; name = data[p+2:p+2+nl].decode('utf8', 'replace'); p += 2 + nl
    full = path + '/' + name if path else name
    if t == 0:
        cnt = struct.unpack('<I', data[p:p+4])[0]; p += 4
        for _ in range(cnt): node(full)
    else:
        off, csz, osz, unk = struct.unpack('<IIII', data[p:p+16]); comp = struct.unpack('<H', data[p+18:p+20])[0]; p += 24
        if full.startswith(pref) and full.endswith('.c'):
            f.seek(off); b = f.read(csz)
            if csz != osz:
                try: b = zlib.decompress(b)
                except Exception as e: print('fail', full, comp, e); return
            dst = os.path.join(out, full); os.makedirs(os.path.dirname(dst), exist_ok=True); open(dst, 'wb').write(b); n += 1
node('')
print(n, 'files')
