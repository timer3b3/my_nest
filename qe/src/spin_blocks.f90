module nest_spin_blocks
  use kinds, only: dp
  implicit none
  private
  character(256),public :: root_dual_file=""
  public :: excitation,element
  public :: solve_blocks,spin_terms,scalar_term,cv,co,ov,oo,cv0,scalar
  integer, parameter :: cv=1, co=2, ov=3, oo=4, cv0=5, scalar=6
  type :: excitation
    integer :: kind, h, p
  end type
contains
  ! Coefficients of Kdirect, Kpermuted, delta_hj*(F0,Fz)_pb,
  ! delta_pb*(F0,Fz)_jh, delta_ph*(F0,Fz)_jb, delta_jb*(F0,Fz)_ph.
  function spin_terms(ds,s,row,col) result(t)
    integer,intent(in) :: ds,row,col
    real(dp),intent(in) :: s
    real(dp) :: t(10),factor,swap(2)
    integer :: r,c
    logical :: reverse
    ! The OO and CV0 cross-block expressions use those blocks as bras.
    reverse=row>col
    if(row/=col.and.(max(row,col)==oo.or.max(row,col)==cv0))reverse=.not.reverse
    r=merge(col,row,reverse); c=merge(row,col,reverse)
    t=0
    select case(r)
    case(cv)
      select case(c)
      case(cv)
        factor=1
        if(ds==0)factor=-1/s
        if(ds==-1)factor=-1-1/s
        t(1)=1; t(3:6)=[1._dp,factor,-1._dp,factor]
      case(co,ov)
        factor=sqrt(merge(2*s+1,s+1,ds==-1)/(2*s))
        t(1)=factor
        if(c==co)t(3:4)=[factor,-factor]
        if(c==ov)t(5:6)=-factor
      end select
    case(co)
      select case(c)
      case(co)
        t(1)=1; t(3:6)=[1._dp,-1._dp,-1._dp,1._dp]; t(2)=-1
        if(ds==-1)then
          t(6)=-1-2/(2*s-1); t(2)=1/(2*s-1)
        end if
      case(ov)
        t(2)=1
        if(ds==-1)t(:2)=[2*s,-1._dp]/(2*s-1)
      end select
    case(ov)
      t(1)=1; t(2)=-1; t(3:6)=[1._dp,1._dp,-1._dp,-1._dp]
      if(ds==-1)then
        t(4)=-1-2/(2*s-1); t(2)=1/(2*s-1)
      end if
    case(oo)
      select case(c)
      case(oo)
        t(1)=1; t(3:6)=[1._dp,-1._dp,-1._dp,-1._dp]
      case(cv)
        t(1)=sqrt((2*s+1)/(2*s-1)); t(8)=-t(1)/s
      case(co)
        t(1)=sqrt(2*s/(2*s-1)); t(5:6)=-t(1)
        t(7:8)=[1._dp,-1._dp]/sqrt(2*s*(2*s-1))
      case(ov)
        t(1)=sqrt(2*s/(2*s-1)); t(3:4)=[t(1),-t(1)]
        t(7:8)=-1/sqrt(2*s*(2*s-1))
      end select
    case(cv0)
      select case(c)
      case(cv0)
        t(1:3)=[1._dp,-2._dp,1._dp]; t(5)=-1
      case(cv)
        t(6)=sqrt((s+1)/s); t(4)=-t(6)
      case(co)
        t(1:4)=[1._dp,-2._dp,1._dp,-1._dp]/sqrt(2._dp)
      case(ov)
        t(1:2)=[-1._dp,2._dp]/sqrt(2._dp); t(5:6)=1/sqrt(2._dp)
      end select
    end select
    if(reverse)then
      swap=t(7:8); t(7:8)=t(9:10); t(9:10)=swap
    end if
  end function

  real(dp) function scalar_term(s,kind)
    real(dp),intent(in) :: s
    integer,intent(in) :: kind
    scalar_term=0
    if(kind==cv)scalar_term=2*sqrt((s+1)/(2*s))
    if(kind==co.or.kind==ov)scalar_term=1
  end function

  function element(ds,s,row,col,e,z,k) result(a)
    integer,intent(in) :: ds
    real(dp),intent(in) :: s,e(:)
    type(excitation),intent(in) :: row,col
    complex(dp),intent(in) :: z(:,:),k(:,:,:,:)
    complex(dp) :: a,v(10)
    real(dp) :: t(10)
    integer :: p,h,b,j
    h=row%h; p=row%p; j=col%h; b=col%p
    if(col%kind==scalar)then
      a=scalar_term(s,row%kind)*z(p,h)
      return
    end if
    t=spin_terms(ds,s,row%kind,col%kind)
    v=0
    v(1)=k(p,h,b,j); v(2)=k(p,b,h,j)
    if(h==j)then
      if(p==b)v(3)=e(p)
      v(4)=z(p,b)
    end if
    if(p==b)then
      if(h==j)v(5)=e(h)
      v(6)=z(j,h)
    end if
    if(p==h)then
      if(j==b)v(7)=e(b)
      v(8)=z(j,b)
    end if
    if(j==b)then
      if(p==h)v(9)=e(h)
      v(10)=z(p,h)
    end if
    a=sum(t*v)
  end function

  subroutine solve_blocks(e,occ,kv,kern,q,ds,nroots,mem_mb,alternate,delta_g0,root_character)
    use io_global, only: stdout
    real(dp), intent(in) :: e(:),kv(:,:),q(3),mem_mb
    integer, intent(in) :: occ(:),ds,nroots
    complex(dp), intent(in) :: kern(:,:,:,:)
    complex(dp),optional,intent(in) :: alternate(:,:,:,:)
    logical,optional,intent(in) :: root_character
    real(dp),optional,intent(in) :: delta_g0
    type(excitation), allocatable :: ex(:)
    complex(dp), allocatable :: z(:,:),a(:,:),work(:),v(:),av(:)
    real(dp), allocatable :: roots(:),rw(:)
    real(dp) :: s,shift(3),res
    integer :: n,m,kind,h,p,i,j,d,info,pass
    logical :: zero,allowed,report_character
    real(dp) :: donor_weight,reference_weight
    integer :: donor
    n=size(e); s=count(occ==1)*0.5_dp
    zero=maxval(abs(q-anint(q)))<1.e-8_dp
    if (s<=0.or.(ds==-1.and.s<1)) call errore('nttda','spin too small for selected channel',1)
    allocate(z(n,n))
    z=0
    do i=1,n
      if(occ(i)==1)z=z+0.5_dp*kern(:,:,i,i)
    end do
    do pass=1,2
      m=0
      do kind=cv,scalar
        if(kind==scalar)then
          if(ds/=0.or..not.zero)cycle
          m=m+1
          if(pass==2)ex(m)=excitation(kind,1,1)
          cycle
        end if
        do h=1,n
          do p=1,n
            shift=kv(:,p)-kv(:,h)-q
            if(maxval(abs(shift-anint(shift)))>1.e-8_dp)cycle
            select case(kind)
            case(cv,cv0)
              allowed=occ(h)==2.and.occ(p)==0.and.(kind==cv.or.ds==0)
            case(co)
              allowed=ds/=1.and.occ(h)==2.and.occ(p)==1
            case(ov)
              allowed=ds/=1.and.occ(h)==1.and.occ(p)==0
            case(oo)
              allowed=ds==-1.and.occ(h)==1.and.occ(p)==1
            end select
            if(.not.allowed)cycle
            m=m+1
            if(pass==2)ex(m)=excitation(kind,h,p)
          end do
        end do
      end do
      if(pass==1)allocate(ex(m))
    end do
    if(m==0)return
    if(16.0_dp*(real(m,dp)**2+n**4.0_dp)>mem_mb*1.e6_dp)call errore('nttda','active matrix exceeds max_memory_mb',1)
    allocate(a(m,m),v(m),av(m),roots(m),rw(3*m),work(max(1,64*m)))
    do j=1,m
      do i=1,j
        a(i,j)=element(ds,s,ex(i),ex(j),e,z,kern)
        if(i/=j)a(j,i)=conjg(a(i,j))
      end do
    end do
    if(present(alternate))call check_g0_blocks()
    d=m
    if(ds==-1.and.zero)then
      v=0
      do i=1,m
        if(ex(i)%kind==oo.and.ex(i)%p==ex(i)%h)v(i)=1/sqrt(2*s)
      end do
      av=matmul(a,v); res=norm2(abs(av))
      write(stdout,'(a,es18.9)') ' NEST raw ZEET residual (Ry) = ',res
      if(res>1.e-9_dp)call errore('nttda','spin trace identity violated',1)
      ! Householder rotation sends q to -e_m. Drop its row and column.
      v(m)=v(m)+1
      v=v/norm2(abs(v))
      av=matmul(a,v)
      av=av-v*real(dot_product(v,av),dp)
      do j=1,m
        a(:,j)=a(:,j)-2*(v*conjg(av(j))+av*conjg(v(j)))
      end do
      d=m-1
    end if
    if(d==0)return
    report_character=.false.
    if(present(root_character))report_character=root_character.and.ds==0.and.zero
    call zheev(merge('V','N',report_character.or.root_dual_file/=''),'U',d,a,m,roots,work,size(work),rw,info)
    if(info/=0)call errore('nttda','LAPACK zheev',abs(info))
    if(root_dual_file/='')call write_dual()
    do i=1,min(d,nroots)
      write(stdout,'(a,i3,a,i5,a,f20.12)') ' NEST deltaS=',ds,' root=',i,' energy (Ry)=',roots(i)
      if(report_character)then
        donor=maxloc(e,dim=1,mask=occ==2)
        donor_weight=0; reference_weight=0
        do j=1,m
          if(ex(j)%kind==co.and.ex(j)%h==donor)donor_weight=donor_weight+abs(a(j,i))**2
          if(ex(j)%kind==scalar)reference_weight=abs(a(j,i))**2
        end do
        write(stdout,'(a,i5,a,2f14.10)') ' NEST triplet character ',i,' scalar/top-closed-to-open = ',reference_weight,donor_weight
      end if
    end do
  contains
    subroutine write_dual()
      use io_global, only: ionode
      complex(dp),allocatable :: wf(:,:),wz(:,:),wk(:,:,:,:),x(:)
      complex(dp) :: weight
      real(dp) :: terms(10),fscalar
      integer :: r,c,p,h,b,j,io,ios,root
      if(.not.ionode)return
      root=nroots
      if(root>d)call errore('nttda','requested force root exceeds dimension',1)
      if(count(abs(roots(:d)-roots(root))<1.e-7_dp)>1)call errore('nttda','force target root is degenerate',1)
      allocate(wf(n,n),wz(n,n),wk(n,n,n,n),x(m));wf=0;wz=0;wk=0;x=0
      x(:d)=a(:d,root)
      if(d<m)x=x-2*v*dot_product(v,x)
      do c=1,m
        do r=1,c
          weight=conjg(x(r))*x(c)
          if(c/=r)weight=2*weight
          p=ex(r)%p;h=ex(r)%h;b=ex(c)%p;j=ex(c)%h
          if(ex(c)%kind==scalar)then
            if(ex(r)%kind==scalar)cycle
            fscalar=0
            if(ex(r)%kind==co)fscalar=-1
            if(ex(r)%kind==ov)fscalar=1
            if(ex(r)%kind==cv0)fscalar=-sqrt(2._dp)
            wf(p,h)=wf(p,h)+weight*fscalar
            wz(p,h)=wz(p,h)+weight*scalar_term(s,ex(r)%kind)
            cycle
          end if
          terms=spin_terms(ds,s,ex(r)%kind,ex(c)%kind)
          wk(p,h,b,j)=wk(p,h,b,j)+weight*terms(1)
          wk(p,b,h,j)=wk(p,b,h,j)+weight*terms(2)
          if(h==j)then
            wf(p,b)=wf(p,b)+weight*terms(3);wz(p,b)=wz(p,b)+weight*terms(4)
          end if
          if(p==b)then
            wf(j,h)=wf(j,h)+weight*terms(5);wz(j,h)=wz(j,h)+weight*terms(6)
          end if
          if(p==h)then
            wf(j,b)=wf(j,b)+weight*terms(7);wz(j,b)=wz(j,b)+weight*terms(8)
          end if
          if(j==b)then
            wf(p,h)=wf(p,h)+weight*terms(9);wz(p,h)=wz(p,h)+weight*terms(10)
          end if
        end do
      end do
      do b=1,n
        if(occ(b)==1)wk(:,:,b,b)=wk(:,:,b,b)+.5_dp*wz
      end do
      open(newunit=io,file=trim(root_dual_file),status='new',access='stream',form='unformatted',iostat=ios)
      if(ios/=0)call errore('nttda','creating root derivatives',abs(ios))
      write(io) 2,n,ds,root,roots(root),wf,wk,m
      do r=1,m
        write(io) ex(r)%kind,ex(r)%h,ex(r)%p,x(r)
      end do
      close(io)
    end subroutine

    subroutine check_g0_blocks()
      real(dp) :: shifted(n),error_all,error_f0,error_z,target
      complex(dp) :: delta(n,n),zgb(n,n),f0gb(n,n),base,with_all,negative,trace(m),residual(m)
      integer :: b,r,c
      ! The scalar Fock exchange carries half the spatial occupation.
      zgb=z; f0gb=0
      do b=1,n
        delta=alternate(:,:,b,b)-kern(:,:,b,b)
        f0gb=f0gb+0.5_dp*occ(b)*delta
        if(occ(b)==1)zgb=zgb+0.5_dp*delta
      end do
      do b=1,n
        shifted(b)=e(b)+real(f0gb(b,b),dp)
        f0gb(b,b)=0
      end do
      if(maxval(abs(f0gb))>1.e-10_dp)call errore('nttda','G=0 Fock shift not diagonal',1)
      trace=0; residual=0; error_all=0; error_f0=0; error_z=0
      do r=1,m
        if(ex(r)%kind==oo.and.ex(r)%p==ex(r)%h)trace(r)=1/sqrt(2*s)
      end do
      do c=1,m
        do r=1,c
          base=a(r,c)
          with_all=element(ds,s,ex(r),ex(c),shifted,zgb,alternate)
          error_all=max(error_all,abs(with_all-base))
          if(ds==1)then
            negative=element(ds,s,ex(r),ex(c),shifted,z,kern)
            target=merge(delta_g0,0._dp,r==c)
            error_f0=max(error_f0,abs(negative-base-target))
          else if(ds==-1)then
            negative=element(ds,s,ex(r),ex(c),e,zgb,kern)-base
            residual(r)=residual(r)+negative*trace(c)
            if(r/=c)residual(c)=residual(c)+conjg(negative)*trace(r)
          end if
        end do
      end do
      if(ds==-1)error_z=norm2(abs(residual-delta_g0*trace))
      write(stdout,'(a,i3,a,3es18.9)') ' NEST G=0 deltaS=',ds,' all/F0/Fz errors (Ry) = ',error_all,error_f0,error_z
      if(max(error_all,error_f0,error_z)>1.e-10_dp.or.abs(delta_g0)<1.e-8_dp) &
        call errore('nttda','G=0 positive or negative control failed',1)
    end subroutine
  end subroutine
end module
