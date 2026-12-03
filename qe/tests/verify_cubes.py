"""Integrate QE cube files and compare their charges and IPRs with nttda.x."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def validate(log, prefix):
    text = log.read_text()
    if 'JOB DONE.' not in text:
        raise ValueError('Incomplete properties calculation')
    rows = re.findall(r'NEST localization \(deltaS,root\)\s*(-?\d+)\s+(\d+).*?=\s*(\S+)\s+(\S+)\s+(\S+)',text)
    if not rows:
        raise ValueError('Missing localization records')
    results = []
    for ds, root, charge, attachment, detachment in rows:
        for label, expected in [('attachment',attachment),('detachment',detachment)]:
            path = log.parent/f'{prefix}-ds{ds}-root{root}-{label}.cube'
            with path.open() as stream:
                stream.readline()
                stream.readline()
                atoms = int(stream.readline().split()[0])
                axes = np.array([stream.readline().split() for _ in range(3)],float)
                for _ in range(atoms):
                    stream.readline()
                rho = np.fromstring(stream.read(),sep=' ')
            if rho.size!=np.prod(axes[:,0]) or np.min(rho)<0:
                raise ValueError(f'Invalid cube density in {path}')
            dv = abs(np.linalg.det(axes[:,1:]))
            q = rho.sum()*dv
            np.testing.assert_allclose(q,float(charge),rtol=3e-5,atol=1e-12)
            ipr = None
            if q>1e-12:
                ipr = float(rho@rho*dv/q**2)
                np.testing.assert_allclose(ipr,float(expected),rtol=3e-5)
            results.append(dict(file=path.name,charge=float(q),ipr=ipr))
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log',type=Path)
    ap.add_argument('prefix')
    args=ap.parse_args()
    print(json.dumps(validate(args.log,args.prefix),indent=2))
