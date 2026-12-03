module nest_response
  use kinds, only: dp
  use iso_c_binding, only: c_int,c_double
  use fft_base, only: dfftp
  use fft_interfaces, only: invfft
  use cell_base, only: omega,at,tpiba
  use klist, only: nks,nkstot,xk,ngk,igk_k,wk,nelec
  use gvect, only: g
  use wvfct, only: nbnd,et,wg
  use constants, only: tpi
  use mp_bands, only: intra_bgrp_comm
  use mp, only: mp_sum
  use io_global, only: stdout
  implicit none
  private
  public :: response
  interface
    integer(c_int) function nest_spin_xc(id,ng,b,f) bind(C)
      import c_int,c_double
      integer(c_int),value :: id,ng
      real(c_double),intent(in) :: b(5,*)
      real(c_double),intent(inout) :: f(5,5,*)
    end function
  end interface
contains
  subroutine load_orbitals(psi,kv,dens,occ,periodic,coeff,keep)
    use wavefunctions, only: evc
    use pw_restart_new, only: read_collected_wfc
    use io_files, only: restart_dir
    use control_flags, only: gamma_only
    use fft_types, only: fft_index_to_3d
    use scf, only: rho_core,rhog_core,tau_core
    implicit none
    complex(dp), intent(out) :: psi(:,0:,:)
    real(dp), intent(out) :: kv(:,:),dens(:,:)
    integer, intent(in) :: occ(:)
    complex(dp),optional,intent(in) :: coeff(:,:)
    integer,optional,intent(in) :: keep(:)
    complex(dp),allocatable :: orbital(:,:)
    integer :: dest_band
    logical,intent(in) :: periodic
    integer :: a,ib,ik,ig,ir,i,n,ix,iy,iz,nb
    real(dp) :: pos(3),weight
    complex(dp) :: val
    complex(dp),allocatable :: buf(:),phase(:)
    real(dp),allocatable :: coregrad(:,:)
    logical :: outside
    allocate(buf(dfftp%nnr),phase(dfftp%nnr),coregrad(3,dfftp%nnr))
    dens=0
    nb=min(nbnd,size(psi,3))
    if(present(coeff))nb=size(coeff,2)
    if(present(keep))nb=nbnd
    allocate(orbital(dfftp%nnr,0:3))
    do ik=1,nks
      if(.not.present(coeff))call read_collected_wfc(restart_dir(),ik,evc)
      do ir=1,dfftp%nnr
        call fft_index_to_3d(ir,dfftp,ix,iy,iz,outside)
        phase(ir)=0
        if(outside)cycle
        pos=real([ix,iy,iz],dp)/[dfftp%nr1,dfftp%nr2,dfftp%nr3]
        phase(ir)=exp(cmplx(0.0_dp,tpi*dot_product(matmul(transpose(at),xk(:,ik)),pos),dp))/sqrt(omega)
      end do
      if(periodic)phase=abs(phase)
      do ib=1,nb
        n=ib+(ik-1)*nb
        dest_band=n
        if(present(keep))dest_band=findloc(keep,n,dim=1)
        if(dest_band==0.and.occ(n)==0)cycle
        if(dest_band/=0)kv(:,dest_band)=matmul(transpose(at),xk(:,ik))
        do a=0,3
          buf=0
          do i=1,ngk(ik)
            ig=igk_k(i,ik)
            if(present(coeff))then
              val=coeff(i,ib)
            else
              val=evc(i,ib)
            end if
            if(a>0)val=val*cmplx(0.0_dp,tpiba*(g(a,ig)+xk(a,ik)),dp)
            buf(dfftp%nl(ig))=val
            if(gamma_only)buf(dfftp%nlm(ig))=conjg(val)
          end do
          call invfft('Rho',buf,dfftp)
          orbital(:,a)=buf*phase
        end do
        if(dest_band/=0)psi(:,:,dest_band)=orbital
        weight=real(occ(n),dp)/nkstot
        dens(1,:)=dens(1,:)+weight*abs(orbital(:,0))**2
        do a=1,3
          dens(1+a,:)=dens(1+a,:)+2*weight*real(conjg(orbital(:,0))*orbital(:,a),dp)
          dens(5,:)=dens(5,:)+0.5_dp*weight*abs(orbital(:,a))**2
        end do
      end do
    end do
    call fft_gradient_g2r(dfftp,rhog_core,g,coregrad)
    dens(1,:)=dens(1,:)+rho_core
    dens(2:4,:)=dens(2:4,:)+coregrad
    if(size(tau_core)==dfftp%nnr)dens(5,:)=dens(5,:)+tau_core
  end subroutine

  subroutine full_band_reference(occ,ener,coeff,limit)
    use mp_bands, only: nproc_bgrp
    use control_flags, only: gamma_only
    use pw_restart_new, only: read_collected_wfc
    use wavefunctions, only: evc
    use io_files, only: restart_dir
    use wvfct, only: npwx,current_k
    use klist, only: ngk,igk_k,xk
    use lsda_mod, only: current_spin,nspin
    use scf, only: vrs,vltot,v,kedtau
    use gvecs, only: doublegrid
    use uspp, only: nkb,vkb
    use uspp_init, only: init_us_2
    use becmod, only: becp,allocate_bec_type,deallocate_bec_type
    integer,allocatable,intent(inout) :: occ(:)
    real(dp),allocatable,intent(inout) :: ener(:)
    complex(dp),allocatable,intent(out) :: coeff(:,:)
    real(dp),intent(in) :: limit
    complex(dp),allocatable :: projector(:,:),active(:,:),hactive(:,:),ham(:,:),work(:)
    real(dp),allocatable :: eval(:),rw(:)
    integer,allocatable :: old(:)
    integer :: n,nv,no,i,info
    n=ngk(1); old=pack([(i,i=1,size(occ))],occ>0)
    no=size(old); nv=n-no
    if(nproc_bgrp/=1.or.gamma_only.or.nv<1)call errore('nttda','complete_bands requires one rank and full-complex FFTs',1)
    if(16._dp*(real(n,dp)**4+4._dp*n*dfftp%nnr+8._dp*n*n)>limit*1.e6_dp) &
      call errore('nttda','complete-band reference exceeds max_memory_mb',1)
    allocate(coeff(npwx,n),projector(n,n),work(64*n),rw(3*n),eval(n),active(npwx,nv),hactive(npwx,nv),ham(nv,nv))
    call read_collected_wfc(restart_dir(),1,evc)
    coeff(:,:no)=evc(:,old)
    projector=-matmul(coeff(:n,:no),conjg(transpose(coeff(:n,:no))))
    do i=1,n
      projector(i,i)=projector(i,i)+1
    end do
    call zheev('V','U',n,projector,n,eval,work,size(work),rw,info)
    if(info/=0)call errore('nttda','complete virtual projector',abs(info))
    active=0; active(:n,:)=projector(:,no+1:n)
    current_k=1; current_spin=1
    call g2_kin(1)
    call allocate_bec_type(nkb,nv,becp)
    call init_us_2(n,igk_k(:,1),xk(:,1),vkb)
    call set_vrs(vrs,vltot,v%of_r,kedtau,v%kin_r,dfftp%nnr,nspin,doublegrid)
    call h_psi(npwx,n,nv,active,hactive)
    call deallocate_bec_type(becp)
    ham=matmul(conjg(transpose(active)),hactive)
    call zheev('V','U',nv,ham,nv,eval,work,size(work),rw,info)
    if(info/=0)call errore('nttda','complete virtual Hamiltonian',abs(info))
    coeff(:,no+1:n)=matmul(active,ham)
    ener=[ener(old),eval(:nv)]
    occ=[occ(old),(0,i=1,nv)]
  end subroutine

  subroutine exchange_parameters(alpha,gcut)
    use exx, only: ecutfock
    use exx_base, only: nq1,nq2,nq3,nqs,exx_div_check,exx_divergence,exxdiv, &
                        erfc_scrlen,x_gamma_extrapolation,grid_factor,exxdiv_treatment
    use mp_exx, only: intra_egrp_comm
    use xc_lib, only: xclib_get_exx_fraction,get_screening_parameter
    use gvecw, only: ecutwfc
    use gvecs, only: dual
    real(dp),intent(out) :: alpha,gcut
    real(dp) :: shift(3)
    integer :: j,old_comm
    if(.not.any(trim(exxdiv_treatment)==[character(16)::'none','gygi-baldereschi','gygi-bald','g-b','gb'])) &
      call errore('nttda','EXX singularity treatment unsupported',1)
    nqs=nq1*nq2*nq3
    if(nqs/=nks)call errore('nttda','EXX and orbital k meshes must match',1)
    do j=1,nks
      shift=matmul(transpose(at),xk(:,j)-xk(:,1))*[nq1,nq2,nq3]
      if(maxval(abs(shift-anint(shift)))>1.e-8_dp)call errore('nttda','incommensurate EXX mesh',1)
    end do
    erfc_scrlen=get_screening_parameter()
    grid_factor=merge(8._dp/7,1._dp,x_gamma_extrapolation)
    call exx_div_check()
    old_comm=intra_egrp_comm
    intra_egrp_comm=intra_bgrp_comm
    exxdiv=exx_divergence()
    intra_egrp_comm=old_comm
    alpha=xclib_get_exx_fraction()
    gcut=max(ecutfock,(sqrt(ecutwfc)+tpiba*maxval(sqrt(sum(xk(:,1:nks)**2,dim=1))))**2)
    if(gcut>ecutwfc*dual+1.e-6_dp)call errore('nttda','EXX grid exceeds density grid',1)
  end subroutine

  subroutine add_exchange(psi,kv,occ,k,dv)
    use exx_base, only: g2_convolution
    use fft_types, only: fft_index_to_3d
    use fft_interfaces, only: fwfft
    use gvect, only: ngm,gg
    use gvecw, only: ecutwfc
    use gvecs, only: dual
    use control_flags, only: gamma_only
    implicit none
    complex(dp),intent(in) :: psi(:,:)
    real(dp),intent(in) :: kv(:,:),dv
    integer,intent(in) :: occ(:)
    complex(dp),intent(inout) :: k(:,:,:,:)
    complex(dp),allocatable :: buf(:),filtered(:),phase(:)
    real(dp),allocatable :: fac(:),pos(:,:)
    real(dp) :: shift(3),dq(3),alpha,gcut,exc,term
    integer :: ir,ix,iy,iz,p,r,s,j,kp,kr,n,ig
    logical :: outside
    call exchange_parameters(alpha,gcut)
    allocate(fac(ngm),buf(dfftp%nnr),filtered(dfftp%nnr),phase(dfftp%nnr),pos(3,dfftp%nnr))
    pos=0
    do ir=1,dfftp%nnr
      call fft_index_to_3d(ir,dfftp,ix,iy,iz,outside)
      if(.not.outside)pos(:,ir)=real([ix,iy,iz],dp)/[dfftp%nr1,dfftp%nr2,dfftp%nr3]
    end do
    n=size(psi,2); exc=0
    do p=1,n
      kp=(p-1)/nbnd+1
      do r=1,n
        kr=(r-1)/nbnd+1
        dq=kv(:,r)-kv(:,p)
        phase=exp(cmplx(0._dp,tpi*matmul(dq,pos),dp))
        buf=conjg(psi(:,p))*psi(:,r)*conjg(phase)
        call fwfft('Rho',buf,dfftp)
        call g2_convolution(ngm,g,xk(:,kr),xk(:,kp),fac)
        where(gg*tpiba**2>gcut+1.e-9_dp)fac=0
        filtered=0
        do ig=1,ngm
          filtered(dfftp%nl(ig))=buf(dfftp%nl(ig))*fac(ig)
          if(gamma_only)filtered(dfftp%nlm(ig))=conjg(filtered(dfftp%nl(ig)))
        end do
        call invfft('Rho',filtered,dfftp)
        filtered=filtered*phase*(alpha*dv/nks)
        do s=1,n
          do j=1,n
            shift=dq+kv(:,j)-kv(:,s)
            if(maxval(abs(shift-anint(shift)))>1.e-8_dp)cycle
            k(p,j,r,s)=k(p,j,r,s)-sum(filtered*conjg(psi(:,s))*psi(:,j))
          end do
        end do
        if(occ(p)==1.and.occ(r)==1)then
          term=real(sum(filtered*conjg(psi(:,r))*psi(:,p)),dp)
          exc=exc-term/(4*nks)
        end if
      end do
    end do
    call mp_sum(exc,intra_bgrp_comm)
    write(stdout,'(a,f20.12)') ' NEST reconstructed open-shell EXX correction (Ry) = ',exc
  end subroutine

  ! Exchange projected onto the onsite Wannier frame before four-index assembly.
  ! Keep each unwrapped momentum transfer for QE's G cutoff and singularity rule.
  subroutine onsite_exchange(psi,kv,frame,k,dv)
    use fft_interfaces, only: fwfft
    use fft_types, only: fft_index_to_3d
    use exx_base, only: g2_convolution
    use gvect, only: ngm,gg
    use control_flags, only: gamma_only
    complex(dp),intent(in) :: psi(:,:),frame(:,:)
    real(dp),intent(in) :: kv(:,:),dv
    complex(dp),intent(inout) :: k(:,:,:,:)
    complex(dp),allocatable :: rotated(:,:,:),filtered(:,:),pairs(:,:),block(:,:),buf(:),phase(:)
    real(dp),allocatable :: pos(:,:),fac(:)
    real(dp) :: dq(3),balance(3),alpha,gcut
    integer :: nw,ng,ik,kp,kr,kj,ks,first,last,ir,ix,iy,iz,a,b,c,d,col
    logical :: outside
    nw=size(frame,2); ng=size(psi,1)
    allocate(rotated(ng,nw,nks),filtered(ng,nw*nw),pairs(ng,nw*nw),block(nw*nw,nw*nw),buf(ng),phase(ng),fac(ngm),pos(3,ng))
    call exchange_parameters(alpha,gcut)
    do ik=1,nks
      first=(ik-1)*nbnd+1; last=ik*nbnd
      rotated(:,:,ik)=matmul(psi(:,first:last),frame(first:last,:))
    end do
    pos=0
    do ir=1,ng
      call fft_index_to_3d(ir,dfftp,ix,iy,iz,outside)
      if(.not.outside)pos(:,ir)=real([ix,iy,iz],dp)/[dfftp%nr1,dfftp%nr2,dfftp%nr3]
    end do
    do kp=1,nks
      do kr=1,nks
        dq=kv(:,kr)-kv(:,kp)
        phase=exp(cmplx(0._dp,tpi*matmul(dq,pos),dp))
        call g2_convolution(ngm,g,xk(:,kr),xk(:,kp),fac)
        where(gg*tpiba**2>gcut+1.e-9_dp)fac=0
        do c=1,nw
          do a=1,nw
            col=a+(c-1)*nw
            buf=conjg(rotated(:,a,kp))*rotated(:,c,kr)*conjg(phase)
            call fwfft('Rho',buf,dfftp)
            filtered(:,col)=0
            filtered(dfftp%nl(:ngm),col)=buf(dfftp%nl(:ngm))*fac
            if(gamma_only)filtered(dfftp%nlm(:ngm),col)=buf(dfftp%nlm(:ngm))*fac
            call invfft('Rho',filtered(:,col),dfftp)
            filtered(:,col)=filtered(:,col)*phase
          end do
        end do
        pairs=0
        do ks=1,nks
          do kj=1,nks
            balance=dq+kv(:,kj)-kv(:,ks)
            if(maxval(abs(balance-anint(balance)))>1.e-8_dp)cycle
            do d=1,nw
              do b=1,nw
                col=b+(d-1)*nw
                pairs(:,col)=pairs(:,col)+rotated(:,b,kj)*conjg(rotated(:,d,ks))
              end do
            end do
          end do
        end do
        call zgemm('T','N',nw*nw,nw*nw,ng,cmplx(-alpha*dv/nks,0._dp,dp),filtered,ng,pairs,ng, &
                   (0._dp,0._dp),block,nw*nw)
        do d=1,nw
          do c=1,nw
            do b=1,nw
              k(:,b,c,d)=k(:,b,c,d)+block(1+(c-1)*nw:c*nw,b+(d-1)*nw)
            end do
          end do
        end do
      end do
    end do
  end subroutine

  subroutine accumulate_kernel(orbit,hess,weight,b,w,k)
    complex(dp),intent(in) :: orbit(:,0:,:)
    real(dp),intent(in) :: hess(:,:,:),weight
    complex(dp),intent(inout) :: b(:,:),w(:,:),k(:,:,:,:)
    complex(dp) :: v(5)
    integer :: n,np,nt,nv,tile,iket,ibra,ip,j,m
    n=size(orbit,3); np=n*n; nt=size(orbit,1); nv=size(b,1)/size(hess,3); tile=size(hess,3)
      do iket=1,n
        do ibra=1,n
          ip=ibra+n*(iket-1)
          do j=1,nt
            v(1)=conjg(orbit(j,0,ibra))*orbit(j,0,iket)
            if(nv>=4)v(2:4)=conjg(orbit(j,1:3,ibra))*orbit(j,0,iket)+conjg(orbit(j,0,ibra))*orbit(j,1:3,iket)
            if(nv==5)v(5)=0.5_dp*dot_product(orbit(j,1:3,ibra),orbit(j,1:3,iket))
            m=nv*(j-1)
            b(m+1:m+nv,ip)=v(1:nv)
            w(m+1:m+nv,ip)=matmul(hess(1:nv,1:nv,j),conjg(v(1:nv)))
          end do
        end do
      end do
      call zgemm('T','N',np,np,nv*nt,cmplx(weight,0._dp,dp),b,nv*tile,w,nv*tile,(1._dp,0._dp),k,np)
  end subroutine

  ! Characters of the finite BvK translation group, for shifted or skew meshes.
  subroutine cell_characters(k,phase)
    real(dp),intent(in) :: k(:,:)
    complex(dp),allocatable,intent(out) :: phase(:,:)
    integer,allocatable :: generator(:,:),residue(:,:),candidate(:)
    integer :: nk,i,j,axis,used,head
    nk=size(k,2)
    allocate(phase(nk,nk),residue(nk,nk),generator(nk,3),candidate(nk))
    do i=1,nk
      generator(i,:)=modulo(nint((k(:,i)-k(:,1))*nk),nk)
    end do
    used=1; head=1; residue(:,1)=0
    do while(head<=used)
      do axis=1,3
        candidate=modulo(residue(:,head)+generator(:,axis),nk)
        do j=1,used
          if(all(candidate==residue(:,j)))exit
        end do
        if(j<=used)cycle
        used=used+1
        if(used>nk)call errore('nttda','invalid BvK translation group',1)
        residue(:,used)=candidate
      end do
      head=head+1
    end do
    if(used/=nk)call errore('nttda','incomplete BvK translation group',1)
    phase=exp(cmplx(0._dp,tpi*real(residue,dp)/nk,dp))/sqrt(real(nk,dp))
  end subroutine

  ! Fixed-cell one-electron derivatives in the orthonormal G+k basis.
  ! A displacement translates both legs of each ion's KB operator.
  ! Compact one-k ionic factors for Sternheimer forces. Each KB projector is
  ! written once. The consumer differentiates its translation phase.
  subroutine quadrature_bands(occ,ener,ids,scale,nv,ds,nroots,mem_mb)
    use gvect, only: mill
    use wavefunctions, only: evc
    use pw_restart_new, only: read_collected_wfc
    use io_files, only: restart_dir
    use fft_types, only: fft_index_to_3d
    use scf, only: rho_core,rhog_core,tau_core
    use nest_spin_blocks, only: solve_blocks
    integer,intent(in) :: occ(:),ids(:),nv,ds,nroots
    real(dp),intent(in) :: ener(:),scale(:),mem_mb
    integer,parameter :: tile=256
    integer :: n,np,ig,ib,i,a,l,j,ir,nt,idx(3),mesh(3),ch
    integer,allocatable :: gs(:)
    complex(dp),allocatable :: ph(:,:),coeff(:,:,:),axis_phase(:,:,:),orb(:,:,:),b(:,:),w(:,:),k(:,:,:,:)
    real(dp) :: den(5,tile),hess(5,5,tile),part(5,5,tile),dv
    real(dp),allocatable :: gradient(:,:),kv(:,:)
    logical :: outside,has_core
    n=size(occ);np=ngk(1);gs=igk_k(:np,1)
    mesh=[dfftp%nr1,dfftp%nr2,dfftp%nr3];dv=omega/product(real(mesh,dp))
    has_core=any(abs(rhog_core)>0)
    if(16._dp*(real(n,dp)**4+2*nv*tile*n**2+tile*4*n+tile*np) + &
       merge(24._dp*dfftp%nnr,0._dp,has_core)>mem_mb*1.e6_dp)call errore('nttda','quadrature memory limit',1)
    allocate(axis_phase(0:maxval(mesh)-1,np,3),ph(tile,np),coeff(np,n,0:3),orb(tile,0:3,n))
    allocate(b(nv*tile,n*n),w(nv*tile,n*n),k(n,n,n,n),kv(3,n));kv=0;k=0
    if(has_core)then
      allocate(gradient(3,dfftp%nnr))
      call fft_gradient_g2r(dfftp,rhog_core,g,gradient)
    end if
    call read_collected_wfc(restart_dir(),1,evc)
    coeff(:,:,0)=evc(:np,:n)/sqrt(omega)
    do a=1,3
      do i=1,np
        coeff(i,:,a)=cmplx(0._dp,tpiba*(g(a,gs(i))+xk(a,1)),dp)*coeff(i,:,0)
        do j=0,mesh(a)-1
          axis_phase(j,i,a)=exp(cmplx(0._dp,tpi*j*mill(a,gs(i))/mesh(a),dp))
        end do
      end do
    end do
    do ig=1,dfftp%nnr,tile
      nt=min(tile,dfftp%nnr-ig+1)
      do i=1,nt
        ir=ig+i-1
        call fft_index_to_3d(ir,dfftp,idx(1),idx(2),idx(3),outside)
        ph(i,:)=0
        if(.not.outside)ph(i,:)=axis_phase(idx(1),:,1)*axis_phase(idx(2),:,2)*axis_phase(idx(3),:,3)
      end do
      do a=0,3
        orb(:nt,a,:)=matmul(ph(:nt,:),coeff(:,:,a))
      end do
      den=0
      do ib=1,n
        den(1,:nt)=den(1,:nt)+occ(ib)*abs(orb(:nt,0,ib))**2
        do a=1,3
          den(1+a,:nt)=den(1+a,:nt)+2*occ(ib)*real(conjg(orb(:nt,0,ib))*orb(:nt,a,ib),dp)
          den(5,:nt)=den(5,:nt)+.5_dp*occ(ib)*abs(orb(:nt,a,ib))**2
        end do
      end do
      if(has_core)then
        den(1,:nt)=den(1,:nt)+rho_core(ig:ig+nt-1)
        den(2:4,:nt)=den(2:4,:nt)+gradient(:,ig:ig+nt-1)
        if(size(tau_core)==dfftp%nnr)den(5,:nt)=den(5,:nt)+tau_core(ig:ig+nt-1)
      end if
      hess=0
      do l=1,size(ids)
        if(ids(l)==0)cycle
        part=0
        if(nest_spin_xc(ids(l),nt,den,part)/=0)call errore('nttda','Libxc quadrature Hessian failed',1)
        hess=hess+scale(l)*part
      end do
      call accumulate_kernel(orb(:nt,:,:),hess,dv,b,w,k)
    end do
    write(stdout,'(a)') ' NEST finite-band kernel integrated in grid tiles'
    do ch=-1,1
      if(ds/=2.and.ds/=ch)cycle
      if(ds==2.and.ch==-1.and.count(occ==1)<2)cycle
      call solve_blocks(ener,occ,kv,k,[0._dp,0._dp,0._dp],ch,nroots,mem_mb)
    end do
  end subroutine

  subroutine force_factors(occ,mem_mb,hybrid)
    use ions_base, only: nat,nsp,ityp,tau,zv
    use cell_base, only: alat,bg,tpiba2
    use gvect, only: mill,ngm,gg,gstart,gcutm,igtongl,gl,ngl
    use vlocal, only: strf,vloc
    use uspp, only: nkb,vkb,deeq,ofsbeta
    use uspp_param, only: nh,upf
    use uspp_init, only: init_us_2
    use exx_base, only: g2_convolution
    use rhoc_mod, only: interp_rhc
    use pw_restart_new, only: read_collected_wfc
    use wavefunctions, only: evc
    use io_files, only: restart_dir
    use control_flags, only: gamma_only
    use mp_bands, only: nproc_bgrp
    integer,intent(in) :: occ(:)
    real(dp),intent(in) :: mem_mb
    logical,intent(in) :: hybrid
    real(dp) :: alpha,gcut
    real(dp),allocatable :: ewald(:,:),core(:),exchange(:)
    integer :: io,ios,a,t,n,lo,hi
    integer,allocatable :: igk(:)
    if(nproc_bgrp/=1.or.nks/=1)call errore('nttda','force_factors requires one rank and one k',1)
    n=ngk(1); igk=igk_k(:n,1)
    if(16._dp*n*(real(nkb,dp)+nbnd)>1.e6_dp*mem_mb)call errore('nttda','orbital/projector memory limit',1)
    call read_collected_wfc(restart_dir(),1,evc)
    call init_us_2(n,igk,xk(:,1),vkb)
    allocate(ewald(3,nat),core(ngl))
    call force_ew(alat,nat,nsp,ityp,zv,at,bg,tau,omega,g,gg,ngm,gstart,gamma_only,gcutm,strf,ewald)
    open(newunit=io,file='force-factors.bin',access='stream',form='unformatted',status='new',iostat=ios)
    if(ios/=0)call errore('nttda','opening force-factors.bin',abs(ios))
    write(io) 2,n,nbnd,ngm,nat,nsp,nkb,dfftp%nr1,dfftp%nr2,dfftp%nr3,merge(1,0,gamma_only)
    write(io) omega,alat*at,alat*tau,ityp(:nat),occ,nh(ityp(:nat))
    write(io) mill(:,igk),tpiba*(g(:,igk)+spread(xk(:,1),2,n)),mill(:,:ngm)
    write(io) et(:nbnd,1),evc(:n,:nbnd),ewald
    do t=1,nsp
      core=0
      if(upf(t)%nlcc)call interp_rhc(t,ngl,gl,tpiba2,core)
      write(io) vloc(igtongl(:ngm),t),core(igtongl(:ngm))
    end do
    do a=1,nat
      t=ityp(a)
      if(nh(t)==0)cycle
      lo=ofsbeta(a)+1;hi=lo+nh(t)-1
      write(io) vkb(:n,lo:hi),deeq(:nh(t),:nh(t),a,1)
    end do
    write(io) merge(1,0,hybrid)
    if(hybrid)then
      allocate(exchange(ngm))
      call exchange_parameters(alpha,gcut)
      call g2_convolution(ngm,g,xk(:,1),xk(:,1),exchange)
      where(gg*tpiba**2>gcut+1.e-9_dp)exchange=0
      write(io) alpha*exchange
    end if
    close(io)
  end subroutine

  subroutine force_data(occ,mem_mb,hybrid)
    use ions_base, only: nat,nsp,ityp,tau,zv
    use cell_base, only: alat,bg,tpiba2
    use gvect, only: mill,ngm,gg,gstart,gcutm,igtongl,gl,ngl
    use vlocal, only: strf,vloc
    use uspp, only: nkb,vkb,deeq,ofsbeta
    use uspp_param, only: nh,upf
    use uspp_init, only: init_us_2
    use rhoc_mod, only: interp_rhc
    use pw_restart_new, only: read_collected_wfc
    use wavefunctions, only: evc
    use io_files, only: restart_dir
    use control_flags, only: gamma_only
    use mp_bands, only: nproc_bgrp
    use exx_base, only: g2_convolution
    integer,intent(in) :: occ(:)
    real(dp),intent(in) :: mem_mb
    logical,intent(in) :: hybrid
    integer :: n,i,j,a,axis,ig,nt,lo,hi,span(3),d(3),io,ios
    integer,allocatable :: lut(:,:,:),igk(:)
    real(dp) :: alpha,gcut
    real(dp),allocatable :: ion_force(:,:),coul(:),radial_core(:)
    complex(dp),allocatable :: ion(:,:),hcore(:,:),phase(:)
    if(nproc_bgrp/=1.or.nks/=1.or.gamma_only)call errore('nttda','force_data requires single rank and one explicit k',1)
    n=ngk(1); igk=igk_k(:n,1)
    if(16._dp*(24._dp*min(2048._dp,real(dfftp%nr1,dp)*dfftp%nr2*dfftp%nr3)*n*n + 24._dp*real(n,dp)**4 + 3._dp*nat*n*n)>mem_mb*1.e6_dp) &
      call errore('nttda','force integrals exceed memory',1)
    span=2*maxval(abs(mill(:,igk)),dim=2)
    allocate(lut(-span(1):span(1),-span(2):span(2),-span(3):span(3)))
    lut=0
    do ig=1,ngm
      d=mill(:,ig)
      if(all(abs(d)<=span))lut(d(1),d(2),d(3))=ig
    end do
    call read_collected_wfc(restart_dir(),1,evc)
    call init_us_2(n,igk,xk(:,1),vkb)
    allocate(ion(n,n),hcore(n,n),phase(ngm),ion_force(3,nat),coul(ngm),radial_core(ngl))
    call force_ew(alat,nat,nsp,ityp,zv,at,bg,tau,omega,g,gg,ngm,gstart,.false.,gcutm,strf,ion_force)
    coul=0
    if(hybrid)then
      call exchange_parameters(alpha,gcut)
      call g2_convolution(ngm,g,xk(:,1),xk(:,1),coul)
      where(gg*tpiba**2>gcut+1.e-9_dp)coul=0
      coul=coul*alpha
    end if
    open(newunit=io,file='force-data.bin',access='stream',form='unformatted',status='new',iostat=ios)
    if(ios/=0)call errore('nttda','cannot create force-data.bin',abs(ios))
    write(io) 2,n,nbnd,ngm,nat,dfftp%nr1,dfftp%nr2,dfftp%nr3
    write(io) omega,occ,mill(:,igk),tpiba*(g(:,igk)+spread(xk(:,1),2,n)),mill(:,:ngm),coul
    write(io) evc(:n,:nbnd),et(:nbnd,1),ion_force
    hcore=0
    do i=1,n
      hcore(i,i)=sum((tpiba*(g(:,igk(i))+xk(:,1)))**2)
    end do
    do a=1,nat
      nt=ityp(a); ion=0
      if(nh(nt)>0)then
        lo=ofsbeta(a)+1; hi=lo+nh(nt)-1
        ion=matmul(vkb(:n,lo:hi),matmul(deeq(:nh(nt),:nh(nt),a,1),conjg(transpose(vkb(:n,lo:hi)))))
      end if
      phase=exp(cmplx(0._dp,-tpi*matmul(tau(:,a),g(:,:ngm)),dp))*vloc(igtongl(:ngm),nt)
      do j=1,n
        do i=1,n
          d=mill(:,igk(i))-mill(:,igk(j))
          ig=lut(d(1),d(2),d(3))
          if(ig/=0)ion(i,j)=ion(i,j)+phase(ig)
        end do
      end do
      hcore=hcore+ion
      do axis=1,3
        do j=1,n
          write(io) cmplx(0._dp,-tpiba*(g(axis,igk)-g(axis,igk(j))),dp)*ion(:,j)
        end do
      end do
    end do
    write(io) hcore
    do a=1,nat
      nt=ityp(a)
      phase=0
      if(upf(nt)%nlcc)then
        call interp_rhc(nt,ngl,gl,tpiba2,radial_core)
        phase=exp(cmplx(0._dp,-tpi*matmul(tau(:,a),g(:,:ngm)),dp))*radial_core(igtongl(:ngm))
      end if
      write(io) phase
    end do
    close(io)
  end subroutine

  subroutine response(ds,nroots,q,mem_mb,solver,tol,wannier_seed,properties,nc_active,nv_active,kernel_file)
    use mp_bands, only: nproc_bgrp
    use funct, only: get_dft_name
    use xc_lib, only: xclib_get_exx_fraction,get_screening_parameter
    use lsda_mod, only: nspin
    use uspp, only: okvan
    use paw_variables, only: okpaw
    use ldau, only: lda_plus_u
    use exx_base, only: exxdiv_treatment,x_gamma_extrapolation
    use io_files, only: restart_dir
    use nest_properties, only: check_velocity
    use nest_mesh, only: validate_mesh
    use nest_wannier, only: onsite,onsite_frame,save_onsite
    use nest_pw_response, only: solve_pw
    use exx_base, only: g2_convolution
    use gvect, only: ngm,gg
    use control_flags, only: gamma_only,noinv
    use symm_base, only: nosym
    use nest_spin_blocks, only: solve_blocks
    implicit none
    integer,intent(in) :: ds,nroots,nc_active,nv_active
    logical,intent(in) :: properties
    character(*),intent(in) :: solver,wannier_seed,kernel_file
    real(dp),intent(in) :: q(3),mem_mb,tol
    integer,parameter :: tile=128
    complex(dp),allocatable :: psi(:,:,:),b(:,:),w(:,:),k(:,:,:,:),coeff(:,:)
    real(dp),allocatable :: dens(:,:),kv(:,:),ener(:),hess(:,:,:)
    integer,allocatable :: occ(:)
    real(dp),allocatable :: full_hess(:,:,:),coulomb(:)
    real(dp) :: alpha,gcut,baseline_g0,delta_g0
    complex(dp),allocatable :: alternate(:,:,:,:)
    character(256) :: marker
    integer :: file_unit,file_status
    integer :: lastocc
    integer :: i,j,l,m,ig,ip,ir,ib,ik,ibra,iket,n,np,nv,nt,ng,ids(2),ch,nmatch
    logical :: hybrid,direct_wannier
    integer,allocatable :: keep(:),closed(:),opened(:),virtual(:)
    integer :: nw,cell
    complex(dp),allocatable :: frame(:,:),phase(:,:),rotation(:,:),orbit(:,:,:)
    real(dp),allocatable :: ek(:),zero_k(:,:)
    integer,allocatable :: local(:)
    real(dp) :: scale(2),part(5,5,tile)
    real(dp) :: raw,shift(3),dv,bytes,charge
    complex(dp) :: v(5)
    character(80) :: dft
    if(kernel_file/=" ".and.solver/="wannier".and.solver/="wannier_reference") &
      call errore("nttda","wannier_kernel_file requires Wannier solver",1)
    if(nspin/=1.or.okvan.or.okpaw.or.lda_plus_u)call errore('nttda','requires scalar norm-conserving AOC orbitals',1)
    if(any(abs(wk(1:nks)-2._dp/nks)>1.e-9_dp))call errore('nttda','full equal-weight mesh required',1)
    if(nks>1.and..not.(nosym.and.noinv))call errore('nttda','use nosym and noinv for the full mesh',1)
    call validate_mesh(matmul(transpose(at),xk(:,1:nks)))
    if(solver=='check_velocity')then
      if(nks/=1.or.gamma_only)call errore('nttda','check_velocity requires one explicit k',1)
      call check_velocity(mem_mb)
      return
    end if
    dft=get_dft_name()
    hybrid=.false.; scale=1
    select case(trim(dft))
    case('PBE','pbe','XC-000I-000I-101L-130L','XC-000I-000I-101L-130L-000I-000I')
      ids=[101,130]; nv=4
    case('XC-000I-000I-406L','XC-000I-000I-000I-406L-000I-000I')
      ids=[406,0]; nv=4; hybrid=.true.
    case('PZ','pz','LDA','lda')
      ids=[1,9]; nv=1
    case('PBE0','pbe0')
      ids=[101,130]; nv=4; hybrid=.true.; scale(1)=1-xclib_get_exx_fraction()
    case('XC-000I-000I-428L','XC-000I-000I-000I-428L-000I-000I')
      if(abs(get_screening_parameter()-0.11_dp)>1.e-9_dp.or.abs(xclib_get_exx_fraction()-0.25_dp)>1.e-9_dp) &
        call errore('nttda','HSE06 requires standard Libxc parameters',1)
      ids=[428,0]; nv=4; hybrid=.true.
    case('XC-000I-000I-433L','XC-000I-000I-000I-433L-000I-000I')
      if(abs(get_screening_parameter()-0.33_dp)>1.e-9_dp.or.abs(xclib_get_exx_fraction()-0.65_dp)>1.e-9_dp) &
        call errore('nttda','CAM-B3LYP requires standard Libxc parameters',1)
      open(newunit=file_unit,file=trim(restart_dir())//'aocscf_meta.xml',status='old',action='read',iostat=file_status)
      if(file_status/=0)call errore('nttda','CAM requires an AOC restart with the mixed exchange kernel',1)
      do
        read(file_unit,'(a)',iostat=file_status)marker
        if(file_status/=0.or.index(marker,'<cam_mixed_exchange>1</cam_mixed_exchange>')/=0)exit
      end do
      close(file_unit)
      if(file_status/=0)call errore('nttda','CAM restart lacks mixed exchange provenance',1)
      ids=[433,0]; nv=4; hybrid=.true.
    case('HF','hf')
      ids=0; nv=1; hybrid=.true.
    case('TPSS','tpss')
      ids=[202,231]; nv=5
    case default
      write(stdout,*) 'XC functional: ',trim(dft)
      call errore('nttda','unsupported XC response kernel',1)
    end select
    if(solver=='check_g0')then
      if(nks/=1.or..not.hybrid.or.trim(dft)/='PBE0'.or.exxdiv_treatment/='none'.or.x_gamma_extrapolation) &
        call errore('nttda','check_g0 requires single-k PBE0 with none and x_gamma_extrapolation=false',1)
    end if
    n=nks*nbnd; ng=dfftp%nnr


    allocate(kv(3,n),occ(n),ener(n))
    do ik=1,nks
      nmatch=0
      do j=1,nks
        shift=matmul(transpose(at),xk(:,j)-xk(:,ik))-q
        if(maxval(abs(shift-anint(shift)))<1.e-8_dp)nmatch=nmatch+1
      end do
      if(nmatch/=1)call errore('nttda','Q does not permute the k mesh',1)
      do ib=1,nbnd
        i=ib+nbnd*(ik-1)
        raw=2*wg(ib,ik)/wk(ik)
        occ(i)=nint(raw); ener(i)=et(ib,ik)
        if(abs(occ(i)-raw)>1.e-8_dp.or.occ(i)<0.or.occ(i)>2)call errore('nttda','expected 2/1/0 occupations',1)
      end do
    end do
    if(abs(sum(occ)/real(nks,dp)-nelec)>1.e-8_dp)call errore('nttda','inconsistent occupations and electron count',1)
    if(count(occ==1)==0)call errore('nttda','open-shell reference required',1)
    if(solver=='grid_bands'.or.(solver=='bands'.and.nks==1.and.nproc_bgrp==1.and..not.gamma_only.and. &
       .not.hybrid.and.ngk(1)<=64.and.16._dp*(4._dp*n+8._dp)*dfftp%nnr>1.e6_dp*mem_mb))then
      if(nks/=1.or.nproc_bgrp/=1.or.gamma_only.or.hybrid.or.maxval(abs(q))>1.e-10_dp) &
        call errore('nttda','grid_bands requires single-rank semilocal explicit k and zero Q',1)
      call quadrature_bands(occ,ener,ids,scale,nv,ds,nroots,mem_mb)
      return
    end if
    if(solver=='force_factors')then
      call force_factors(occ,mem_mb,hybrid)
      return
    end if
    if(solver=='force_data')then
      call force_data(occ,mem_mb,hybrid)
      return
    end if
    if(solver=='plane_wave'.or.solver=='projected_pw')then
      if(nks/=1.or.gamma_only) &
        call errore('nttda','plane_wave requires single explicit k (full complex representation)',1)
      lastocc=maxval([(i,i=1,n)],mask=occ>0)
      if(solver=='projected_pw')lastocc=n
      if(ng*(64._dp*lastocc+8._dp*(30+nv**2))>mem_mb*1.e6_dp)call errore('nttda','occupied grid exceeds memory',1)
      allocate(psi(ng,0:3,lastocc),dens(5,ng),full_hess(nv,nv,ng))
      call load_orbitals(psi,kv,dens,occ,.true.)
      do ig=1,ng,tile
        nt=min(tile,ng-ig+1)
        full_hess(:,:,ig:ig+nt-1)=0
        do l=1,size(ids)
          if(ids(l)==0)cycle
          part=0
          if(nest_spin_xc(ids(l),nt,dens(:,ig:ig+nt-1),part)/=0)call errore('nttda','Libxc Hessian failed',1)
          full_hess(:,:,ig:ig+nt-1)=full_hess(:,:,ig:ig+nt-1)+scale(l)*part(1:nv,1:nv,1:nt)
        end do
      end do
      deallocate(dens)
      if(hybrid)then
        allocate(coulomb(ngm))
        call exchange_parameters(alpha,gcut)
        call g2_convolution(ngm,g,xk(:,1),xk(:,1),coulomb)
        where(gg*tpiba**2>gcut+1.e-9_dp)coulomb=0
        coulomb=alpha*coulomb
      else
        allocate(coulomb(0))
      end if
      do ch=-1,1
        if(ds/=2.and.ch/=ds)cycle
        if(ds==2.and.ch==-1.and.count(occ==1)<2)cycle
        call solve_pw(psi,full_hess,occ,ch,nroots,mem_mb,tol,solver=='projected_pw',coulomb,properties)
      end do
      return
    end if
    if(solver=='complete_bands')then
      if(nks/=1.or.hybrid)call errore('nttda','complete_bands requires a single k and semilocal XC',1)
      call full_band_reference(occ,ener,coeff,mem_mb)
      n=size(ener)
      deallocate(kv)
      allocate(kv(3,n))
    end if
    if(solver=='active_bands')then
      if(nks/=1)call errore('nttda','active_bands requires a single k point',1)
      closed=pack([(i,i=1,n)],occ==2)
      opened=pack([(i,i=1,n)],occ==1)
      virtual=pack([(i,i=1,n)],occ==0)
      if(nc_active<1.or.nc_active>size(closed).or.nv_active<1.or.nv_active>size(virtual)) &
        call errore('nttda','active band counts exceed available closed or virtual bands',1)
      if(nc_active<size(closed))then
        i=size(closed)-nc_active
        if(abs(ener(closed(i+1))-ener(closed(i)))<1.e-8_dp)call errore('nttda','active closed boundary degenerate',1)
      end if
      if(nv_active<size(virtual))then
        if(abs(ener(virtual(nv_active+1))-ener(virtual(nv_active)))<1.e-8_dp)call errore('nttda','active virtual boundary degenerate',1)
      end if
      keep=[closed(size(closed)-nc_active+1:),opened,virtual(:nv_active)]
      n=size(keep)
      deallocate(kv); allocate(kv(3,n))
      write(stdout,'(a,*(i6))') ' NEST active restart bands = ',keep
    end if
    direct_wannier=solver=='wannier'
    if(solver=='wannier'.or.solver=='wannier_reference')then
      if(wannier_seed==' '.or.maxval(abs(q))>1.e-9_dp)call errore('nttda','onsite solver requires wannier_seed and zero Q',1)
    end if
    nw=n
    if(direct_wannier)then
      do i=1,n
        kv(:,i)=matmul(transpose(at),xk(:,1+(i-1)/nbnd))
      end do
      call onsite_frame(wannier_seed,kv,ener,occ,nbnd,mem_mb,frame,ek,local)
      nw=size(ek)
    end if
    bytes=16._dp*(real(nw,dp)**4+4._dp*n*ng+2._dp*nw*nw*nv*tile)+8._dp*(10._dp*ng+25*tile)
    if(direct_wannier)bytes=bytes+16._dp*(2._dp*n*nw+real(nks,dp)**2+4._dp*tile*nw)
    if(direct_wannier.and.hybrid)bytes=bytes+16._dp*(ng*(real(nw,dp)*nks+2._dp*nw*nw+5)+real(nw,dp)**4)
    if(solver=='check_g0')bytes=bytes+32._dp*real(n,dp)**4
    if(solver=='check_columns')then
      if(nks/=1.or.gamma_only)call errore('nttda','check_columns requires one explicit k',1)
      bytes=bytes+8._dp*nv*nv*ng
    end if
    if(bytes>mem_mb*1.e6_dp)call errore('nttda','finite-band kernel exceeds max_memory_mb per rank',1)
    np=nw*nw
    allocate(psi(ng,0:3,n),dens(5,ng))
    call load_orbitals(psi,kv,dens,occ,.false.,coeff,keep)
    if(allocated(keep))then
      ener=ener(keep)
      occ=occ(keep)
    end if
    dv=omega/(real(dfftp%nr1,dp)*dfftp%nr2*dfftp%nr3)
    charge=0
    do i=1,n
      charge=charge+sum(abs(psi(:,0,i))**2)*occ(i)*dv/nks
    end do
    call mp_sum(charge,intra_bgrp_comm)
    if(abs(charge-sum(occ)/real(nks,dp))>1.e-7_dp*max(1._dp,nelec))call errore('nttda','restart orbital normalization failed',1)
    write(stdout,'(a,f16.9,a,i8)') ' NEST integrated active electrons/cell=',charge,' active bands (BvK)=',n
    allocate(b(nv*tile,np),w(nv*tile,np),hess(5,5,tile),k(nw,nw,nw,nw))
    if(direct_wannier)then
      call cell_characters(kv(:,1:n:nbnd),phase)
      allocate(rotation(n,nw),orbit(tile,0:3,nw))
    end if
    if(solver=='check_columns')allocate(full_hess(nv,nv,ng))
    k=0
    do ig=1,ng,tile
      nt=min(tile,ng-ig+1)
      hess=0
      do l=1,size(ids)
        if(ids(l)==0)cycle
        part=0
        if(nest_spin_xc(ids(l),nt,dens(:,ig:ig+nt-1),part)/=0)call errore('nttda','Libxc Hessian failed',1)
        hess=hess+scale(l)*part
      end do
      if(solver=='check_columns')full_hess(:,:,ig:ig+nt-1)=hess(:nv,:nv,:nt)
      if(direct_wannier)then
        do cell=1,nks
          do ik=1,nks
            i=(ik-1)*nbnd
            rotation(i+1:i+nbnd,:)=frame(i+1:i+nbnd,:)*phase(ik,cell)
          end do
          do j=0,3
            orbit(:nt,j,:)=matmul(psi(ig:ig+nt-1,j,:),rotation)
          end do
          call accumulate_kernel(orbit(:nt,:,:),hess,dv,b,w,k)
        end do
      else
        call accumulate_kernel(psi(ig:ig+nt-1,:,:),hess,dv/nks,b,w,k)
      end if
    end do
    deallocate(dens,b,w,hess)
    if(direct_wannier)then
      if(hybrid)call onsite_exchange(psi(:,0,:),kv(:,1:n:nbnd),frame,k,dv)
      deallocate(psi,rotation,orbit,phase)
      allocate(zero_k(3,nw)); zero_k=0
      do m=1,nw
        do l=1,nw
          call mp_sum(k(:,:,l,m),intra_bgrp_comm)
        end do
      end do
      call save_onsite(kernel_file,frame,k)
      do ch=-1,1
        if(ds/=2.and.ch/=ds)cycle
        if(ds==2.and.ch==-1.and.count(local==1)<2)cycle
        call solve_blocks(ek,local,zero_k,k,[0._dp,0._dp,0._dp],ch,nroots,mem_mb)
      end do
      return
    end if
    if(solver=='check_g0')then
      alternate=k
      allocate(coulomb(ngm))
      call exchange_parameters(alpha,gcut)
      call g2_convolution(ngm,g,xk(:,1),xk(:,1),coulomb)
      baseline_g0=sum(coulomb,mask=gg(:ngm)<1.e-12_dp)
    end if
    if(hybrid)call add_exchange(psi(:,0,:),kv,occ,k,dv)
    if(solver=='check_g0')then
      exxdiv_treatment='gygi-baldereschi'
      call add_exchange(psi(:,0,:),kv,occ,alternate,dv)
      call g2_convolution(ngm,g,xk(:,1),xk(:,1),coulomb)
      delta_g0=(sum(coulomb,mask=gg(:ngm)<1.e-12_dp)-baseline_g0)*alpha/omega
      call mp_sum(delta_g0,intra_bgrp_comm)
      write(stdout,'(a,es19.10)') ' NEST expected G=0 exchange shift (Ry) = ',delta_g0
      do m=1,n
        do l=1,n
          call mp_sum(alternate(:,:,l,m),intra_bgrp_comm)
        end do
      end do
    end if
    if(solver/='check_columns')deallocate(psi)
    do m=1,n
      do l=1,n
        call mp_sum(k(:,:,l,m),intra_bgrp_comm)
        do j=1,n
          do i=1,n
            shift=kv(:,i)-kv(:,j)-kv(:,l)+kv(:,m)
            if(maxval(abs(shift-anint(shift)))>1.e-8_dp)k(i,j,l,m)=0
          end do
        end do
      end do
    end do
    if(solver=='check_columns')then
      allocate(dens(5,ng))
      call load_orbitals(psi,kv,dens,occ,.true.)
      deallocate(dens)
      if(hybrid)then
        allocate(coulomb(ngm))
        call exchange_parameters(alpha,gcut)
        call g2_convolution(ngm,g,xk(:,1),xk(:,1),coulomb)
        where(gg*tpiba**2>gcut+1.e-9_dp)coulomb=0
        coulomb=alpha*coulomb
      else
        allocate(coulomb(0))
      end if
      do ch=-1,1
        if(ds/=2.and.ch/=ds)cycle
        if(ch==-1.and.count(occ==1)<2.and.ds==2)cycle
        call solve_pw(psi,full_hess,occ,ch,nroots,mem_mb-16._dp*real(n,dp)**4/1.e6_dp,tol,.true.,coulomb,.false.,k)
      end do
      return
    end if
    if(solver=='wannier'.or.solver=='wannier_reference')then
      call onsite(wannier_seed,kv,ener,occ,k,nbnd,ds,nroots,mem_mb,kernel_file)
      return
    end if
    do ch=-1,1
      if(ds/=2.and.ch/=ds)cycle
      if(ds==2.and.ch==-1.and.count(occ==1)<2)cycle
      if(solver=='check_g0')then
        call solve_blocks(ener,occ,kv,k,q,ch,nroots,mem_mb,alternate,delta_g0)
      else
        call solve_blocks(ener,occ,kv,k,q,ch,nroots,mem_mb,root_character=solver=='active_bands')
      end if
    end do
  end subroutine
end module
