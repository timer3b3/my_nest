// SPDX-License-Identifier: MPL-2.0
// Differentiate Libxc 7.1.2's polarized short-range PBE exchange Hessian.
// The two seed directions are the common spin density and squared gradient.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <xc.h>

extern "C" {
double xc_expint_e1_impl(double, int);
double xc_E1_scaled_d1(double);
double xc_E1_scaled_d2(double);
double xc_E1_scaled_d3(double);
double xc_erfcx(double);
double xc_erfcx_d1(double);
double xc_erfcx_d2(double);
double xc_erfcx_d3(double);
}

namespace {
struct Jet {
    double v, dn, ds;
    Jet(double value=0, double density=0, double sigma=0): v(value),dn(density),ds(sigma) {}
    explicit operator bool() const { return v!=0; }
    Jet &operator+=(Jet x) { v+=x.v; dn+=x.dn; ds+=x.ds; return *this; }
};
Jet operator+(Jet a, Jet b) { return {a.v+b.v,a.dn+b.dn,a.ds+b.ds}; }
Jet operator-(Jet a, Jet b) { return {a.v-b.v,a.dn-b.dn,a.ds-b.ds}; }
Jet operator-(Jet a) { return {-a.v,-a.dn,-a.ds}; }
Jet operator*(Jet a, Jet b) { return {a.v*b.v,a.dn*b.v+a.v*b.dn,a.ds*b.v+a.v*b.ds}; }
Jet operator/(Jet a, Jet b) {
    double val=a.v/b.v;
    return {val,(a.dn-val*b.dn)/b.v,(a.ds-val*b.ds)/b.v};
}
bool operator<(Jet a, Jet b) { return a.v<b.v; }
bool operator>(Jet a, Jet b) { return a.v>b.v; }
bool operator<=(Jet a, Jet b) { return a.v<=b.v; }
bool operator>=(Jet a, Jet b) { return a.v>=b.v; }
Jet unary(Jet x,double val,double derivative) {
    return {val,x.dn==0 ? 0 : derivative*x.dn,x.ds==0 ? 0 : derivative*x.ds};
}
Jet exp(Jet x) { double y=std::exp(x.v); return unary(x,y,y); }
Jet log(Jet x) { return unary(x,std::log(x.v),1/x.v); }
Jet xc_expm1(Jet x) { return unary(x,std::expm1(x.v),std::exp(x.v)); }
Jet xc_log1p(Jet x) { return unary(x,std::log1p(x.v),1/(1+x.v)); }
Jet pow(Jet x,Jet e) {
    double val=std::pow(x.v,e.v);
    Jet out=unary(x,val,e.v*std::pow(x.v,e.v-1));
    if(e.dn)out.dn+=val*std::log(x.v)*e.dn;
    if(e.ds)out.ds+=val*std::log(x.v)*e.ds;
    return out;
}
Jet xc_powi(Jet x,int n) {
    if(n<0)return Jet(1)/xc_powi(x,-n);
    Jet y=1;
    while(n) {
        if(n&1)y=y*x;
        n/=2;
        if(n)x=x*x;
    }
    return y;
}
Jet xc_powr(Jet x,int p,int q) {
    if(q==1)return xc_powi(x,p);
    double root=0;
    switch(q) {
        case 2:root=std::sqrt(x.v);break;
        case 3:root=std::cbrt(x.v);break;
        case 4:root=std::sqrt(std::sqrt(x.v));break;
        case 6:root=std::sqrt(std::cbrt(x.v));break;
        default:return pow(x,Jet(double(p)/q));
    }
    const int whole=std::abs(p)/q, k=std::abs(p)%q;
    Jet r=unary(x,root,1./(q*std::pow(root,q-1)));
    if(!k)return xc_powi(x,p<0 ? -whole : whole);
    if(k==1)return p<0 ? Jet(1)/(xc_powi(x,whole)*r) : xc_powi(x,whole)*r;
    return p<0 ? r/xc_powi(x,whole+1) : xc_powi(x,whole+1)/r;
}
Jet xc_E1_scaled(Jet x) { return unary(x,::xc_expint_e1_impl(x.v,1),::xc_E1_scaled_d1(x.v)); }
Jet xc_E1_scaled_d1(Jet x) { return unary(x,::xc_E1_scaled_d1(x.v),::xc_E1_scaled_d2(x.v)); }
Jet xc_E1_scaled_d2(Jet x) { return unary(x,::xc_E1_scaled_d2(x.v),::xc_E1_scaled_d3(x.v)); }
Jet xc_erfcx(Jet x) { return unary(x,::xc_erfcx(x.v),::xc_erfcx_d1(x.v)); }
Jet xc_erfcx_d1(Jet x) { return unary(x,::xc_erfcx_d1(x.v),::xc_erfcx_d2(x.v)); }
Jet xc_erfcx_d2(Jet x) { return unary(x,::xc_erfcx_d2(x.v),::xc_erfcx_d3(x.v)); }
struct Outputs { Jet *zk,*vrho,*vsigma,*v2rho2,*v2rhosigma,*v2sigma2; };
#define XC_EPSILON DBL_EPSILON
#define M_CBRT2 1.2599210498948731648
#define M_CBRT3 1.4422495703074083823
#define M_CBRTPI 1.4645918875615232630
#define GPU_DEVICE_FUNCTION
#define XC_CAT(x,n) x
#define my_piecewise3(c,a,b) ((c)?(a):(b))
#define my_piecewise5(c,a,d,b,e) ((c)?(a):((d)?(b):(e)))
#define _GGA_X_WPBEH_KERNEL_BODY
#define _KMAX 2
#define _GGA_X_WPBEH_HELPER_BODIES
#define double Jet
#include NEST_WPBEH_KERNEL
#undef _GGA_X_WPBEH_HELPER_BODIES
#define _SPIN_UNPOL 0
#define FUNC_NAME polarized_hessian
#define xc_gga_out_params Outputs
#include NEST_WPBEH_KERNEL
#undef double
} // namespace

extern "C" int nest_wpbeh_derivative(int count,double omega,const double *spin_density,
                                      const double *spin_sigma,double *values) {
    if(std::strcmp(xc_version_string(),"7.1.2"))return 1;
    xc_func_type p;
    if(xc_func_init(&p,524,XC_POLARIZED))return 2;
    xc_func_set_ext_params_name(&p,"_omega",omega);
    for(int i=0;i<count;++i) {
        double *out=values+9*i;
        for(int j=0;j<9;++j)out[j]=0;
        if(2*spin_density[i]<p.dens_threshold)continue;
        double n=std::max(spin_density[i],p.dens_threshold);
        Jet rho[2]={{n,1,0},{n,1,0}};
        double sigma=std::max(spin_sigma[i],p.sigma_threshold*p.sigma_threshold);
        Jet g[3]={{sigma,0,1},{sigma,0,1},{sigma,0,1}};
        Jet first[3],nn[3],ns[6],ss[6];
        Outputs h={nullptr,nullptr,first,nn,ns,ss};
        polarized_hessian(&p,0,rho,g,&h);
        out[0]=first[0].v;out[1]=nn[0].v;out[2]=ns[0].v;out[3]=ss[0].v;
        out[4]=nn[0].dn;out[5]=nn[0].ds;
        out[6]=ns[0].ds;out[7]=ss[0].ds;
        out[8]=ns[0].dn;
    }
    xc_func_end(&p);
    return 0;
}
