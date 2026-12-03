module nest_pw_response
  use kinds, only: dp
  use fft_base, only: dfftp
  use fft_interfaces, only: fwfft,invfft
  use klist, only: ngk,igk_k,xk
  use gvect, only: ngm,g,ig_l2g
  use cell_base, only: tpiba,omega
  use mp_bands, only: intra_bgrp_comm
  use mp, only: mp_sum
  implicit none
contains
  ! Return w0 - div(w_gradient), integrated by parts on the periodic FFT grid.
  subroutine local_field(feature,hess,field)
    complex(dp),intent(in) :: feature(:,:)
    real(dp),intent(in) :: hess(:,:,:)
    complex(dp),intent(out) :: field(:)
    complex(dp) :: flux(size(field)),divg(size(field))
    integer :: a,b
    field=0; divg=0
    do a=1,min(4,size(feature,1))
      flux=0
      do b=1,size(feature,1)
        flux=flux+hess(a,b,:)*feature(b,:)
      end do
      if(a==1)then
        field=flux
      else
        call fwfft('Rho',flux,dfftp)
        divg(dfftp%nl(:ngm))=divg(dfftp%nl(:ngm))+ &
            cmplx(0._dp,tpiba*g(a-1,:ngm),dp)*flux(dfftp%nl(:ngm))
      end if
    end do
    if(size(feature,1)>1)then
      call invfft('Rho',divg,dfftp)
      field=field-divg
    end if
  end subroutine

  subroutine solve_pw(psi,hess,occ,ds,nroot,mem_mb,tol,band_projection,coulomb,properties,kernel)
    use xc_lib, only: start_exx,stop_exx
    use nest_properties, only: report_properties
    use nest_davidson, only: davidson
    use nest_spin_blocks, only: spin_terms,scalar_term,cv,co,ov,oo,cv0
    use nest_spin_blocks, only: excitation,element,scalar
    use wvfct, only: npwx,et,current_k,g2kin
    use wavefunctions, only: evc
    use lsda_mod, only: current_spin,nspin
    use uspp, only: vkb,nkb
    use uspp_init, only: init_us_2
    use scf, only: vrs,vltot,v,kedtau
    use gvecs, only: doublegrid
    use becmod, only: becp,allocate_bec_type,deallocate_bec_type
    use io_global, only: stdout
    use mp_bands, only: me_bgrp,root_bgrp
    complex(dp),intent(in) :: psi(:,0:,:)
    real(dp),intent(in) :: hess(:,:,:),mem_mb,tol,coulomb(:)
    integer,intent(in) :: occ(:),ds,nroot
    complex(dp),optional,intent(in) :: kernel(:,:,:,:)
    logical,intent(in) :: band_projection,properties
    logical :: hybrid,meta
    complex(dp),allocatable :: pair_tau(:,:,:),fz_tau(:),rd_tau(:,:),gu(:,:,:),flux(:,:)
    complex(dp),allocatable :: jpair(:,:,:),jtrial(:,:),exz(:),exh(:),pair(:)
    integer :: no,nocc,np,nv,dim,cap,i,j,ib,ir,ng,dim_global,seed,kind,npack,nvir,h,a,b,nvpack,nopenpack,nroot_use
    integer,allocatable :: hole(:),block(:),active(:),igk(:),nl(:),opens(:)
    logical,allocatable :: to_open(:)
    real(dp) :: bytes,angle,s,raw
    complex(dp),allocatable :: core(:,:),op(:,:),virt(:,:),z(:,:),zphi(:,:),feat(:,:),fz(:),pairpot(:,:,:)
    complex(dp),allocatable :: xi(:,:),ax(:,:),u(:,:),hu(:,:),zu(:,:),du(:),buf(:),rd(:,:),coef(:)
    complex(dp),allocatable :: basis(:,:),weighted(:)
    real(dp),allocatable :: diag(:),values(:),terms(:,:,:),exact_values(:)
    hybrid=size(coulomb)>0
    no=count(occ==1); nocc=count(occ>0); np=ngk(1); ng=dfftp%nnr; nv=size(hess,1); meta=(nv==5); s=0.5_dp*no
    if(ds==-1.and.no<2)call errore('nttda','spin too small for spin lowering',1)
    nvir=np
    call mp_sum(nvir,intra_bgrp_comm)
    nvir=nvir-nocc
    if(band_projection)nvir=count(occ==0)
    active=pack([(i,i=1,size(occ))],occ>0)
    opens=pack([(i,i=1,size(occ))],occ==1)
    allocate(hole(5*nocc),block(5*nocc),to_open(5*nocc))
    npack=0
    do kind=cv,cv0
      if(ds==1.and.kind/=cv)cycle
      if(kind==oo.and.ds/=-1.or.kind==cv0.and.ds/=0)cycle
      do j=1,nocc
        if((kind==ov.or.kind==oo).neqv.(occ(active(j))==1))cycle
        npack=npack+1
        hole(npack)=j; block(npack)=kind; to_open(npack)=kind==co.or.kind==oo
      end do
    end do
    nopenpack=count(to_open(:npack)); nvpack=npack-nopenpack
    dim_global=nvpack*nvir+nopenpack*no+merge(1,0,ds==0)-merge(1,0,ds==-1)
    if(dim_global==0)return
    nroot_use=min(nroot,dim_global)
    dim=npwx*npack+merge(1,0,ds==0.and.me_bgrp==root_bgrp)
    cap=min(dim_global,max(32,8*nroot_use))
    bytes=16._dp*(dim*(2._dp*cap+4._dp*nroot_use+7)+ng*(real(nv,dp)+2*npack+7+4._dp*size(psi,3)+real(nocc,dp)**2 &
                   +merge(real(nocc,dp)**2+npack+5,0._dp,hybrid) &
                   +merge(real(nocc,dp)**2+4*npack+5,0._dp,meta))+ &
                  real(npwx,dp)*(2*nocc+no+merge(nvir,0,band_projection))+real(cap,dp)**2)+8._dp*nv**2*ng
    if(bytes>mem_mb*1.e6_dp)call errore('nttda','plane-wave Davidson exceeds max_memory_mb per rank',1)
    allocate(igk(np),nl(np),core(npwx,nocc),op(npwx,no),z(nocc,nocc),zphi(npwx,nocc),feat(nv,ng),fz(ng), &
             pairpot(ng,nocc,nocc),xi(npwx,npack),ax(npwx,npack),hu(npwx,npack),zu(npwx,npack),u(ng,npack), &
             du(ng),buf(ng),weighted(ng),rd(ng,npack),coef(max(no,nocc)),terms(10,npack,npack), &
             basis(dim,cap),diag(dim),values(nroot_use))
    if(meta)allocate(pair_tau(ng,nocc,nocc),fz_tau(ng),rd_tau(ng,npack),gu(ng,3,npack),flux(ng,3))
    if(meta)fz_tau=0
    if(hybrid)allocate(jpair(ng,nocc,nocc),jtrial(ng,npack),exz(ng),exh(ng),pair(ng))
    core=evc(:,active); op=evc(:,opens)
    if(band_projection)virt=evc(:,pack([(i,i=1,size(occ))],occ==0))
    z=matmul(conjg(transpose(core)),core)
    call mp_sum(z,intra_bgrp_comm)
    do j=1,nocc
      z(j,j)=z(j,j)-1
    end do
    if(maxval(abs(z))>1.e-8_dp)call errore('nttda','occupied space is not orthonormal',1)
    current_k=1; current_spin=1
    igk=igk_k(:np,1); nl=dfftp%nl(igk)
    call allocate_bec_type(nkb,npack,becp)
    call init_us_2(np,igk,xk(:,1),vkb)
    call set_vrs(vrs,vltot,v%of_r,kedtau,v%kin_r,dfftp%nnr,nspin,doublegrid)
    call g2_kin(1)
    fz=0
    do j=1,nocc
      do i=1,j
        ib=active(i); h=active(j)
        feat(1,:)=psi(:,0,ib)*conjg(psi(:,0,h))
        do a=2,min(4,nv)
          feat(a,:)=psi(:,a-1,ib)*conjg(psi(:,0,h))+psi(:,0,ib)*conjg(psi(:,a-1,h))
        end do
        if(meta)then
          feat(5,:)=0.5_dp*sum(psi(:,1:3,ib)*conjg(psi(:,1:3,h)),dim=2)
          pair_tau(:,i,j)=sum(hess(5,:,:)*feat,dim=1)
          if(i/=j)pair_tau(:,j,i)=conjg(pair_tau(:,i,j))
        end if
        call local_field(feat,hess,pairpot(:,i,j))
        if(hybrid)then
          call convolve(feat(1,:),jpair(:,i,j))
          if(i/=j)jpair(:,j,i)=conjg(jpair(:,i,j))
        end if
        if(i/=j)pairpot(:,j,i)=conjg(pairpot(:,i,j))
      end do
      if(occ(active(j))==1)then
        fz=fz+0.5_dp*pairpot(:,j,j)
        if(meta)fz_tau=fz_tau+0.5_dp*pair_tau(:,j,j)
      end if
    end do
    do j=1,nocc
      buf=fz*psi(:,0,active(j))
      if(hybrid)then
        do i=1,nocc
          if(occ(active(i))==1)buf=buf-0.5_dp*jpair(:,j,i)*psi(:,0,active(i))
        end do
      end if
      call fwfft('Rho',buf,dfftp)
      zphi(:,j)=0
      zphi(:np,j)=sqrt(omega)*buf(nl)
      if(meta)then
        do a=1,3
          flux(:,a)=fz_tau*psi(:,a,active(j))
        end do
        call add_tau_flux(flux,zphi(:,j))
      end if
      do i=1,nocc
        z(i,j)=dot_product(core(:,i),zphi(:,j))
      end do
    end do
    call mp_sum(z,intra_bgrp_comm)
    do b=1,npack
      do a=1,npack
        terms(:,a,b)=spin_terms(ds,s,block(a),block(b))
      end do
    end do
    if(ds==-1)then
      basis(:,1)=0
      do j=1,npack
        if(block(j)==oo)basis((j-1)*npwx+1:j*npwx,1)=core(:,hole(j))/sqrt(real(no,dp))
      end do
      call apply_operator(basis(:,1),basis(:,2),.false.)
      raw=real(dot_product(basis(:,2),basis(:,2)),dp)
      call mp_sum(raw,intra_bgrp_comm)
      write(stdout,'(a,es18.9)') ' NEST raw ZEET residual (Ry) = ',sqrt(raw)
      if(present(kernel).and.sqrt(raw)>1.e-11_dp)call errore('nttda','L1 trace tolerance exceeded',1)
      if(sqrt(raw)>1.e-8_dp)call errore('nttda','spin trace identity violated',1)
    end if
    if(present(kernel))call compare_columns()
    basis=0; diag=0
    do j=1,npack
      do ir=1,np
        i=(j-1)*npwx+ir
        diag(i)=g2kin(ir)-et(active(hole(j)),1)
        do seed=1,nroot_use
          angle=real(ig_l2g(igk(ir))+73*j,dp)*(1.271_dp+0.714_dp*seed)
          basis(i,seed)=cmplx(sin(angle*1.81_dp),cos(angle*1.31_dp),dp)/(1+g2kin(ir))**2
        end do
      end do
    end do
    if(ds==0.and.me_bgrp==root_bgrp)basis(dim,:nroot_use)=1
    write(stdout,'(a,i9)') ' NEST projected response dimension=',dim_global
    call davidson(basis,diag,nroot_use,tol,apply,project,values)
    if(present(kernel))then
      raw=maxval(abs(values-exact_values(:nroot_use)))
      write(stdout,'(a,i3,a,es19.10)') ' NEST columns deltaS=',ds,' Davidson/dense (Ry) = ',raw
      if(raw>1.e-8_dp)call errore('nttda','Davidson/dense root comparison failed',1)
    end if
    do i=1,nroot_use
      write(stdout,'(a,i3,a,i5,a,f20.12)') ' NEST deltaS=',ds,' root=',i,' energy (Ry)=',values(i)
    end do
    if(properties)call report_properties(ds,values,basis(:,:nroot_use),core,occ(active),hole(:npack),block(:npack), &
                                         terms,nl,mem_mb-bytes/1.e6_dp)
    call deallocate_bec_type(becp)
  contains
    subroutine compare_columns()
      integer :: m,row,col,p,iband,lo,hi
      integer,allocatable :: packs(:)
      type(excitation),allocatable :: ex(:)
      complex(dp),allocatable :: spin_fock(:,:),matrix(:,:),expected(:,:),trial(:),result(:)
      complex(dp),allocatable :: lapwork(:)
      real(dp),allocatable :: rwork(:),trace(:)
      integer :: info
      real(dp) :: err,herm
      m=nvpack*nvir+nopenpack*no+merge(1,0,ds==0)
      if(bytes+32._dp*m*m>mem_mb*1.e6_dp)call errore('nttda','check_columns exceeds memory',1)
      allocate(packs(m),ex(m),matrix(m,m),expected(m,m),trial(dim),result(dim),spin_fock(size(occ),size(occ)))
      spin_fock=0
      do p=1,size(opens)
        spin_fock=spin_fock+0.5_dp*kernel(:,:,opens(p),opens(p))
      end do
      row=0
      do p=1,npack
        do iband=1,size(occ)
          if(occ(iband)/=merge(1,0,to_open(p)))cycle
          row=row+1
          packs(row)=p
          ex(row)=excitation(block(p),active(hole(p)),iband)
        end do
      end do
      if(ds==0)then
        packs(m)=0; ex(m)=excitation(scalar,1,1)
      end if
      matrix=0
      do col=1,m
        trial=0; p=packs(col)
        if(p/=0)then
          trial((p-1)*npwx+1:p*npwx)=evc(:,ex(col)%p)
        else if(me_bgrp==root_bgrp)then
          trial(dim)=1
        end if
        call apply_operator(trial,result,.false.)
        do row=1,m
          p=packs(row)
          if(p/=0)then
            lo=(p-1)*npwx+1; hi=p*npwx
            matrix(row,col)=dot_product(evc(:,ex(row)%p),result(lo:hi))
          else if(me_bgrp==root_bgrp)then
            matrix(row,col)=result(dim)
          end if
          if(ex(row)%kind==scalar.and.ex(col)%kind/=scalar)then
            expected(row,col)=conjg(element(ds,s,ex(col),ex(row),et(:,1),spin_fock,kernel))
          else
            expected(row,col)=element(ds,s,ex(row),ex(col),et(:,1),spin_fock,kernel)
          end if
        end do
      end do
      call mp_sum(matrix,intra_bgrp_comm)
      err=maxval(abs(matrix-expected))
      herm=maxval(abs(matrix-conjg(transpose(matrix))))
      write(stdout,'(a,i3,a,2es19.10)') ' NEST columns deltaS=',ds,' raw max/Hermiticity (Ry) = ',err,herm
      if(err>1.e-11_dp.or.herm>1.e-12_dp)call errore('nttda','raw column comparison failed',1)
      allocate(exact_values(m),lapwork(64*m),rwork(3*m))
      if(ds==-1)then
        allocate(trace(m)); trace=0
        do row=1,m
          if(ex(row)%kind==oo.and.ex(row)%p==ex(row)%h)trace(row)=1/sqrt(real(no,dp))
        end do
        if(norm2(abs(matmul(expected,trace)))>1.e-11_dp)call errore('nttda','dense raw trace identity failed',1)
        ! Lift only the exact trace mode above a bound on the physical spectrum.
        expected=expected+(1+maxval(sum(abs(expected),dim=1)))*spread(trace,2,m)*spread(trace,1,m)
      end if
      call zheev('N','U',m,expected,m,exact_values,lapwork,size(lapwork),rwork,info)
      if(info/=0)call errore('nttda','L1 dense spectrum',abs(info))
    end subroutine

    ! Strong form of the kinetic-density feature, -1/2 (grad+ik) . flux.
    subroutine add_tau_flux(vflux,y)
      complex(dp),intent(inout) :: vflux(:,:),y(:)
      integer :: axis
      do axis=1,3
        call fwfft('Rho',vflux(:,axis),dfftp)
        y(:np)=y(:np)-0.5_dp*sqrt(omega)*cmplx(0._dp,tpiba*(g(axis,igk)+xk(axis,1)),dp)*vflux(nl,axis)
      end do
    end subroutine
    subroutine convolve(density,potential)
      complex(dp),intent(in) :: density(:)
      complex(dp),intent(out) :: potential(:)
      complex(dp) :: spectrum(size(density))
      spectrum=density
      call fwfft('Rho',spectrum,dfftp)
      potential=0
      potential(dfftp%nl(:ngm))=coulomb*spectrum(dfftp%nl(:ngm))
      call invfft('Rho',potential,dfftp)
    end subroutine
    subroutine span(matrix,vec,complement)
      complex(dp),intent(in) :: matrix(:,:)
      complex(dp),intent(inout) :: vec(:)
      logical,intent(in) :: complement
      complex(dp) :: overlaps(size(matrix,2))
      overlaps=matmul(conjg(transpose(matrix)),vec)
      call mp_sum(overlaps,intra_bgrp_comm)
      if(complement)then
        vec=vec-matmul(matrix,overlaps)
      else
        vec=matmul(matrix,overlaps)
      end if
    end subroutine
    subroutine enforce(x,trace)
      complex(dp),intent(inout) :: x(:)
      logical,intent(in) :: trace
      complex(dp) :: tr
      integer :: p,lo,hi
      tr=0
      do p=1,npack
        lo=(p-1)*npwx+1; hi=p*npwx
        if(to_open(p))then
          call span(op,x(lo:hi),.false.)
        else if(band_projection)then
          call span(virt,x(lo:hi),.false.)
        else
          call span(core,x(lo:hi),.true.)
        end if
        if(trace.and.block(p)==oo)tr=tr+dot_product(core(:,hole(p)),x(lo:hi))
      end do
      if(trace.and.ds==-1)then
        call mp_sum(tr,intra_bgrp_comm)
        do p=1,npack
          if(block(p)/=oo)cycle
          lo=(p-1)*npwx+1; hi=p*npwx
          x(lo:hi)=x(lo:hi)-tr*core(:,hole(p))/no
        end do
      end if
    end subroutine
    subroutine project(x)
      complex(dp),intent(inout) :: x(:)
      call enforce(x,.true.)
    end subroutine
    subroutine apply(x,y)
      complex(dp),intent(in) :: x(:)
      complex(dp),intent(out) :: y(:)
      call apply_operator(x,y,.true.)
    end subroutine
    subroutine apply_operator(x,y,trace)
      complex(dp),intent(in) :: x(:)
      complex(dp),intent(out) :: y(:)
      logical,intent(in) :: trace
      integer :: r,c,h,j,a,o
      complex(dp) :: scalar_x,scalar_y,jb(npack),jzb(npack),f
      real(dp) :: t(10)
      xi=reshape(x(:npwx*npack),[npwx,npack])
      ! read_file_new already reconstructed the hybrid local potential. Add
      ! the nonlocal Fock action below directly from the occupied orbitals.
      if(hybrid)call stop_exx()
      call h_psi(npwx,np,npack,xi,hu)
      if(hybrid)call start_exx()
      scalar_x=0; scalar_y=0
      if(ds==0)then
        if(me_bgrp==root_bgrp)scalar_x=x(dim)
        call mp_sum(scalar_x,intra_bgrp_comm)
      end if
      do c=1,npack
        j=hole(c)
        if(to_open(c))then
          coef(:no)=matmul(conjg(transpose(op)),xi(:,c))
          call mp_sum(coef(:no),intra_bgrp_comm)
          hu(:,c)=matmul(op,et(opens,1)*coef(:no))
        else
          call span(core,hu(:,c),.true.)
        end if
        ! The finite reference uses canonical restart eigenvalues. Fix that
        ! same F0 in both L1 actions to isolate the spin response kernel.
        if(present(kernel).and..not.to_open(c))then
          block
            complex(dp) :: vcoeff(size(virt,2))
            vcoeff=matmul(conjg(transpose(virt)),xi(:,c))
            call mp_sum(vcoeff,intra_bgrp_comm)
            hu(:,c)=matmul(virt,pack(et(:,1),occ==0)*vcoeff)
          end block
        end if
        jb(c)=dot_product(core(:,j),xi(:,c))
        jzb(c)=dot_product(zphi(:,j),xi(:,c))
        buf=0; buf(nl)=xi(:np,c)/sqrt(omega)
        call invfft('Rho',buf,dfftp)
        u(:,c)=buf
        feat(1,:)=conjg(psi(:,0,active(j)))*buf
        if(meta)feat(5,:)=0
        do a=2,min(4,nv)
          du=0
          du(nl)=xi(:np,c)*cmplx(0._dp,tpiba*(g(a-1,igk)+xk(a-1,1)),dp)/sqrt(omega)
          call invfft('Rho',du,dfftp)
          if(meta)then
            gu(:,a-1,c)=du
            feat(5,:)=feat(5,:)+0.5_dp*conjg(psi(:,a-1,active(j)))*du
          end if
          feat(a,:)=conjg(psi(:,a-1,active(j)))*buf+conjg(psi(:,0,active(j)))*du
        end do
        if(meta)rd_tau(:,c)=sum(hess(5,:,:)*feat,dim=1)
        call local_field(feat,hess,rd(:,c))
        buf=fz*u(:,c)
        if(hybrid)then
          exh=0; exz=0
          do o=1,nocc
            call convolve(conjg(psi(:,0,active(o)))*u(:,c),pair)
            if(o==j)jtrial(:,c)=pair
            exh=exh-0.5_dp*occ(active(o))*psi(:,0,active(o))*pair
            if(occ(active(o))==1)exz=exz-0.5_dp*psi(:,0,active(o))*pair
          end do
          buf=buf+exz
          if(.not.to_open(c).and..not.present(kernel))then
            call fwfft('Rho',exh,dfftp)
            hu(:np,c)=hu(:np,c)+sqrt(omega)*exh(nl)
            call span(core,hu(:,c),.true.)
          end if
        end if
        call fwfft('Rho',buf,dfftp)
        zu(:,c)=0; zu(:np,c)=sqrt(omega)*buf(nl)
        if(meta)then
          do a=1,3
            flux(:,a)=fz_tau*gu(:,a,c)
          end do
          call add_tau_flux(flux,zu(:,c))
        end if
      end do
      call mp_sum(jb,intra_bgrp_comm); call mp_sum(jzb,intra_bgrp_comm)
      ax=0
      do r=1,npack
        h=hole(r); weighted=0
        if(meta)flux=0
        do c=1,npack
          j=hole(c); t=terms(:,r,c)
          weighted=weighted+t(1)*rd(:,c)*psi(:,0,active(h))+t(2)*pairpot(:,h,j)*u(:,c)
          if(meta)then
            do a=1,3
              flux(:,a)=flux(:,a)+t(1)*rd_tau(:,c)*psi(:,a,active(h))+t(2)*pair_tau(:,h,j)*gu(:,a,c)
            end do
          end if
          if(hybrid)weighted=weighted-t(1)*jpair(:,h,j)*u(:,c)-t(2)*jtrial(:,c)*psi(:,0,active(h))
          if(j==h)ax(:,r)=ax(:,r)+t(3)*hu(:,c)+t(4)*zu(:,c)+t(5)*et(active(h),1)*xi(:,c)
          f=t(7)*et(active(j),1)*jb(c)+t(8)*jzb(c)+t(9)*et(active(h),1)*jb(c)
          ax(:,r)=ax(:,r)+t(6)*z(j,h)*xi(:,c)+f*core(:,h)+t(10)*jb(c)*zphi(:,h)
        end do
        call fwfft('Rho',weighted,dfftp)
        ax(:np,r)=ax(:np,r)+sqrt(omega)*weighted(nl)
        if(meta)call add_tau_flux(flux,ax(:,r))
        if(ds==0)then
          ax(:,r)=ax(:,r)+scalar_x*scalar_term(s,block(r))*zphi(:,h)
          scalar_y=scalar_y+scalar_term(s,block(r))*jzb(r)
        end if
      end do
      y(:npwx*npack)=reshape(ax,[npwx*npack])
      if(ds==0.and.me_bgrp==root_bgrp)y(dim)=scalar_y
      call enforce(y,trace)
    end subroutine
  end subroutine
end module
