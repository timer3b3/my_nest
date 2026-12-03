"""Tabulate GTH-PBE local potentials and separable projectors for the QE regression tests."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from pyscf.pbc.gto import pseudo
from scipy.special import erf, gamma


def write_upf(path, element="H"):
    electrons, radius, count, coeff, channels, *blocks = pseudo.load("gth-pbe", element)
    zval = sum(electrons)
    nproj = sum(block[1] for block in blocks)
    assert channels == len(blocks) and count == len(coeff)
    mesh, xmin, dx = 1801, -10.0, 0.008
    r = np.exp(xmin + dx * np.arange(mesh))
    x = r / radius
    potential = -zval*erf(x / np.sqrt(2)) / r + np.exp(-x*x/2) * np.polynomial.polynomial.polyval(x*x,coeff)
    root = ET.Element("UPF", version="2.0.1")
    ET.SubElement(root, "PP_INFO").text = f"\n{element} GTH-PBE-q{zval} potential tabulated from PySCF. Hydrogenic starting density.\n"
    ET.SubElement(root, "PP_HEADER", element=element, pseudo_type="NC", relativistic="no",
                  is_ultrasoft="F", is_paw="F", is_coulomb="F", has_so="F", has_wfc="F",
                  has_gipaw="F", core_correction="F", functional="SLA PW PBX PBC",
                  z_valence=str(zval), total_psenergy="0", wfc_cutoff="0", rho_cutoff="0",
                  l_max=str(max(0,channels-1)), l_max_rho="0", l_local="-1", mesh_size=str(mesh),
                  number_of_wfc="0", number_of_proj=str(nproj))
    radial = ET.SubElement(root, "PP_MESH", dx=str(dx), xmin=str(xmin), zmesh="1", mesh=str(mesh), rmax=str(r[-1]))

    def field(parent, tag, values, **attrs):
        node = ET.SubElement(parent, tag, type="real", size=str(len(values)), columns="3", **attrs)
        node.text = "\n" + "\n".join(" ".join(f"{v:.16e}" for v in values[i:i+3]) for i in range(0,len(values),3)) + "\n"

    field(radial, "PP_R", r)
    field(radial, "PP_RAB", dx*r)
    field(root, "PP_LOCAL", 2*potential)
    nonlocal_pp = ET.SubElement(root, "PP_NONLOCAL")
    offset=0
    dij=np.zeros((nproj,nproj))
    for angular,(radius,n,h) in enumerate(blocks):
        if not n: continue
        dij[offset:offset+n,offset:offset+n]=2*np.array(h)  # Ha to Ry
        for i in range(n):
            power=angular+2*i
            norm=np.sqrt(2/gamma(power+1.5))/radius**(power+1.5)
            beta=norm*r**(power+1)*np.exp(-0.5*(r/radius)**2)
            index=str(offset+i+1)
            field(nonlocal_pp,"PP_BETA."+index,beta,index=index,angular_momentum=str(angular),cutoff_radius_index=str(mesh))
        offset+=n
    if nproj: field(nonlocal_pp,"PP_DIJ",dij.ravel())
    ET.SubElement(root, "PP_PSWFC")
    field(root, "PP_RHOATOM", 4*zval*r*r*np.exp(-2*r))
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding="unicode", short_empty_elements=False).replace("></", ">\n</") + "\n")


if __name__ == "__main__":
    write_upf(Path("H.gth-pbe.UPF"))
