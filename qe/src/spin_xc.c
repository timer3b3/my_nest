/* Cartesian spin Hessian of the XC energy density about m=0, in Ry.
 * Layout matches f(5,5,ngrid) in Fortran: rho, d_x,y,z rho, tau. */
#include <math.h>
#include <xc.h>
#include <xc_funcs.h>

int nest_spin_xc(int id, int ng, const double *density, double *kernel) {
    xc_func_type func;
    if (xc_func_init(&func, id, XC_POLARIZED)) return 1;
    const int family = xc_func_info_get_family(xc_func_get_info(&func));
    for (int g=0; g<ng; ++g) {
        const double *b = density+5*g;
        if (b[0] <= 1e-12) continue;
        const double rho[2] = {b[0]/2, b[0]/2};
        const double tau[2] = {b[4]/2, b[4]/2}, lapl[2] = {0,0};
        double sigma0 = (b[1]*b[1]+b[2]*b[2]+b[3]*b[3])/4;
        const double sigma[3] = {sigma0,sigma0,sigma0};
        double vr[2], vs[3]={0}, vt[2], vl[2], rr[3], rs[6]={0}, ss[6]={0};
        double rt[4]={0}, st[6]={0}, tt[3]={0}, rl[4],sl[6],ll[3],lt[4];
        if (family==XC_FAMILY_LDA)
            xc_lda_vxc_fxc(&func,1,rho,vr,rr);
        else if (family==XC_FAMILY_GGA || family==XC_FAMILY_HYB_GGA)
            xc_gga_vxc_fxc(&func,1,rho,sigma,vr,vs,rr,rs,ss);
        else if (family==XC_FAMILY_MGGA)
            xc_mgga_vxc_fxc(&func,1,rho,sigma,lapl,tau,vr,vs,vl,vt,rr,rs,rl,rt,ss,sl,st,ll,lt,tt);
        else { xc_func_end(&func); return 2; }
        double *f = kernel+25*g;
        f[0] += 2*(rr[0]-rr[1]);
        f[4] += 2*(rt[0]-rt[1]);
        f[20] += 2*(rt[0]-rt[1]);
        f[24] += 2*(tt[0]-tt[1]);
        for (int i=1;i<=3;++i) {
            const double rg=2*(rs[0]-rs[2])*b[i];
            const double gt=2*(st[0]-st[1])*b[i];
            f[i] += rg; f[5*i] += rg;
            f[i+20] += gt; f[4+5*i] += gt;
            for (int j=1;j<=3;++j)
                f[i+5*j] += 2*((i==j)*(2*vs[0]-vs[1])+(ss[0]-ss[2])*b[i]*b[j]);
        }
    }
    xc_func_end(&func);
    return 0;
}
