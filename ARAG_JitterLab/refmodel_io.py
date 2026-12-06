"""Read / write the solver's reference model file (ARAG_FsRefSym.txt, the idle capture and copies) with every line kept.

  link  i name parent type  axis(3) tree(3)  rr(9, rows)  com(3) mass  Ic(9)  restR(9, rows: local -> world)  restP(3)
  sphere li x y z r          (link coords)
  limit li lo(3) hi(3)       (old box limits on the joint's rotation vector; the anatomical table replaces them)
  root x y z
  body bi name li  o0 o1 o2 c   (the sampled BODY frame's axes in link coords, then the body centre in link coords)
  mcaxis bi code             (which bone axis is his right, for torso / head bodies)
  mccorr li Cc(9, rows)      (sampled frame -> model frame correction, measured on the first sample)
  rootcorr x y z

Matrices are returned as numpy 3x3 with the file's rows as rows (so R @ v maps link -> world for restR).
"""
import numpy as np


def _f(t):
    return [float(x) for x in t]


def _m(v):
    return np.array(v, float).reshape(3, 3)


class Model:
    def __init__(self):
        self.header = ''
        self.links = []        # dicts
        self.spheres = []      # [li, p(3), r]
        self.limits = {}       # li -> (lo3, hi3)
        self.root = None
        self.bodies = []       # dicts: bi name li O(3x3, columns = body axes in link coords) c
        self.mcaxis = {}
        self.mccorr = {}       # li -> 3x3
        self.rootcorr = None
        self.order = []        # line kinds in file order (for writing in the same layout)

    @property
    def names(self):
        return [l['name'] for l in self.links]

    def idx(self, name):
        return self.names.index(name)


def read(path):
    m = Model()
    for line in open(path, encoding='utf8'):
        t = line.split()
        if not t:
            continue
        k = t[0]
        if k == 'fsmodel':
            m.header = line.rstrip('\r\n')
        elif k == 'link':
            v = _f(t[5:])
            m.links.append(dict(i=int(t[1]), name=t[2], parent=int(t[3]), type=int(t[4]), axis=np.array(v[0:3]),
                                tree=np.array(v[3:6]), rr=_m(v[6:15]), com=np.array(v[15:18]), mass=v[18],
                                Ic=_m(v[19:28]), R=_m(v[28:37]), P=np.array(v[37:40])))
        elif k == 'sphere':
            v = _f(t[2:6])
            m.spheres.append([int(t[1]), np.array(v[0:3]), v[3]])
        elif k == 'limit':
            v = _f(t[2:8])
            m.limits[int(t[1])] = (np.array(v[0:3]), np.array(v[3:6]))
        elif k == 'root':
            m.root = np.array(_f(t[1:4]))
        elif k == 'body':
            v = _f(t[4:16])
            m.bodies.append(dict(bi=int(t[1]), name=t[2], li=int(t[3]),
                                 O=np.array([v[0:3], v[3:6], v[6:9]]).T, c=np.array(v[9:12])))
        elif k == 'mcaxis':
            m.mcaxis[int(t[1])] = int(t[2])
        elif k == 'mccorr':
            m.mccorr[int(t[1])] = _m(_f(t[2:11]))
        elif k == 'rootcorr':
            m.rootcorr = np.array(_f(t[1:4]))
    return m


def _g(x):
    return f'{x:.9g}'


def _v(v):
    return ' '.join(_g(x) for x in np.asarray(v).ravel())


def write(m, path, comment=None):
    """the same layout as the game's Export + SaveFsRef (CRLF, as the game writes)"""
    out = []
    if comment:
        out.append('# ' + comment)
    out.append(m.header)
    for l in m.links:
        out.append(f"link {l['i']} {l['name']} {l['parent']} {l['type']} {_v(l['axis'])} {_v(l['tree'])} {_v(l['rr'])} "
                   f"{_v(l['com'])} {_g(l['mass'])} {_v(l['Ic'])} {_v(l['R'])} {_v(l['P'])}")
        for li, p, r in m.spheres:
            if li == l['i']:
                out.append(f'sphere {li} {_v(p)} {_g(r)}')
    for li in sorted(m.limits):
        lo, hi = m.limits[li]
        out.append(f'limit {li} {_v(lo)} {_v(hi)}')
    out.append(f'root {_v(m.root)}')
    for b in m.bodies:
        O = b['O']
        out.append(f"body {b['bi']} {b['name']} {b['li']} {_v(O[:, 0])} {_v(O[:, 1])} {_v(O[:, 2])} {_v(b['c'])}")
        out.append(f"mcaxis {b['bi']} {m.mcaxis.get(b['bi'], 0)}")
    for li in sorted(m.mccorr):
        out.append(f'mccorr {li} {_v(m.mccorr[li])}')
    out.append(f'rootcorr {_v(m.rootcorr)}')
    with open(path, 'w', encoding='utf8', newline='') as f:
        f.write('\r\n'.join(out) + '\r\n')
