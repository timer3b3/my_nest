module nest_properties
  use kinds, only: dp
  use nest_spin_blocks, only: co,ov,cv0
  use mp, only: mp_sum
  use mp_bands, only: intra_bgrp_comm,me_bgrp,root_bgrp
  use io_global, only: stdout
  implicit none
  character(256) :: cube_prefix=""
contains
  ! Independent derivative of T(k)+V_KB(k) in the saved, fixed orbital basis.
  ! A common band-independent local potential cancels in this difference.
  subroutine check_velocity(mem_mb)
    use cell_base, only: tpiba
    use klist, only: xk,ngk,igk_k
    use gvect, only: g
    use wvfct, only: nbnd,npwx,current_k
    use lsda_mod, only: current_spin
    use uspp, only: vkb,nkb
    use uspp_init, only: init_us_2
    use wavefunctions, only: evc
    use becmod, only: becp,bec_type,allocate_bec_type,deallocate_bec_type,calbec
    use pw_restart_new, only: read_collected_wfc
    use io_files, only: restart_dir
    real(dp),intent(in) :: mem_mb
    real(dp),parameter :: steps(2)=[1.e-3_dp,2.5e-4_dp]
    type(bec_type) :: derivatives
    complex(dp),allocatable :: action(:,:),fd(:,:),expected(:,:),kinetic(:,:)
    real(dp) :: direction(3),q(3),err(3,2),signal(3),ka(3),step
    integer :: a,l,side,np,ig
    np=ngk(1)
    if(16._dp*(npwx*real(nbnd,dp)+3._dp*nbnd**2)>mem_mb*1.e6_dp)call errore('nttda','velocity check memory',1)
    allocate(action(npwx,nbnd),fd(nbnd,nbnd),expected(nbnd,nbnd),kinetic(nbnd,nbnd))
    current_k=1; current_spin=1
    call read_collected_wfc(restart_dir(),1,evc)
    call allocate_bec_type(nkb,nbnd,becp)
    call allocate_bec_type(nkb,nbnd,derivatives)
    do a=1,3
      direction=0; direction(a)=1
      call init_us_2(np,igk_k(:,1),xk(:,1),vkb)
      if(nkb>0)call calbec(np,vkb,evc,becp)
      call commutator_Hx_psi(1,nbnd,direction,becp,derivatives,action)
      expected=-0.5_dp*matmul(conjg(transpose(evc(:np,:))),action(:np,:))
      call mp_sum(expected,intra_bgrp_comm)
      do ig=1,np
        action(ig,:)=cmplx(0._dp,tpiba*(xk(a,1)+g(a,igk_k(ig,1))),dp)*evc(ig,:)
      end do
      kinetic=matmul(conjg(transpose(evc(:np,:))),action(:np,:))
      call mp_sum(kinetic,intra_bgrp_comm)
      signal(a)=maxval(abs(expected-kinetic))
      do l=1,size(steps)
        step=steps(l); fd=0
        do side=-1,1,2
          q=xk(:,1)+side*direction*(step/tpiba)
          call init_us_2(np,igk_k(:,1),q,vkb)
          action=0
          do ig=1,np
            ka=tpiba*(g(:,igk_k(ig,1))+q)
            action(ig,:)=dot_product(ka,ka)*evc(ig,:)
          end do
          if(nkb>0)then
            call calbec(np,vkb,evc,becp)
            call add_vuspsi(npwx,np,nbnd,action)
          end if
          fd=fd+side*matmul(conjg(transpose(evc(:np,:))),action(:np,:))
        end do
        call mp_sum(fd,intra_bgrp_comm)
        err(a,l)=maxval(abs(cmplx(0._dp,0.25_dp/step,dp)*fd-expected))
      end do
    end do
    call init_us_2(np,igk_k(:,1),xk(:,1),vkb)
    call deallocate_bec_type(becp); call deallocate_bec_type(derivatives)
    write(stdout,'(a,3es18.9)') ' NEST nonlocal velocity signal (au) = ',signal
    do l=1,size(steps)
      write(stdout,'(a,es12.3,a,3es18.9)') ' NEST velocity delta A = ',steps(l),' max errors xyz (au) = ',err(:,l)
    end do
    if(.not.all(err(:,2)<1.e-6_dp))call errore('nttda','finite-vector-potential check failed',1)
  end subroutine

  subroutine report_properties(ds,ener,roots,core,occ,hole,block,terms,nl,available_mb)
    use cell_base, only: omega
    use fft_base, only: dfftp
    use fft_types, only: fft_index_to_3d
    use fft_interfaces, only: invfft
    use klist, only: ngk,igk_k
    use gvect, only: gg
    use uspp, only: nkb,vkb
    use wavefunctions, only: evc
    use wvfct, only: nbnd
    use becmod, only: bec_type,allocate_bec_type,deallocate_bec_type,calbec
    use ieee_arithmetic, only: ieee_value,ieee_quiet_nan
    integer,intent(in) :: ds,occ(:),hole(:),block(:),nl(:)
    real(dp),intent(in) :: ener(:),terms(:,:,:),available_mb
    complex(dp),intent(in) :: roots(:,:),core(:,:)
    complex(dp),allocatable :: frame(:,:),gram(:,:),vec(:,:),map(:,:),orth(:,:),density(:,:),natural(:,:),work(:)
    complex(dp),allocatable :: orig(:),comm(:,:),vel(:,:,:),buf(:),dm(:,:),scalar(:)
    complex(dp) :: amplitude(3)
    real(dp),allocatable :: spec(:),rw(:),rho(:,:)
    real(dp) :: pol(3),charges(2),square(2),ipr(2),dv,de,strength,sc,open_charge,open_square,bytes
    logical,allocatable :: physical(:)
    logical :: outside
    integer :: ix,iy,iz
    type(bec_type) :: b1,b2
    integer :: n,nocc,npw,npack,nroots,nv,ir,p,c,h,j,ia,ib,i,axis,info,side,bra,ket
    nocc=size(core,2); npw=size(core,1); npack=size(block); nroots=size(ener)
    n=nocc+npack*nroots
    bytes=16._dp*(real(n,dp)*npw*3+10._dp*n*n+npw*2+64._dp*n)+48._dp*dfftp%nnr
    if(cube_prefix/='')bytes=bytes+8._dp*dfftp%nr1x*dfftp%nr2x*dfftp%nr3x
    if(bytes>1.e6_dp*available_mb)call errore('nttda','root properties exceed max_memory_mb',1)
    allocate(frame(npw,n),gram(n,n),vec(n,n),work(64*n),rw(3*n),spec(n),scalar(nroots),dm(n,n), &
             orig(npw),comm(npw,1),vel(n,n,3),buf(dfftp%nnr),rho(dfftp%nnr,2))
    frame(:,:nocc)=core; scalar=0
    do ir=1,nroots
      do p=1,npack
        frame(:,nocc+(ir-1)*npack+p)=roots(1+(p-1)*npw:p*npw,ir)
      end do
      if(ds==0.and.me_bgrp==root_bgrp)scalar(ir)=roots(size(roots,1),ir)
    end do
    call mp_sum(scalar,intra_bgrp_comm)
    gram=matmul(conjg(transpose(frame)),frame)
    call mp_sum(gram,intra_bgrp_comm)
    vec=gram
    call zheev('V','U',n,vec,n,spec,work,size(work),rw,info)
    if(info/=0)call errore('nttda','root span diagonalization',abs(info))
    nv=count(spec>1.e-12_dp)
    ! frame = orth * map on the numerical support of its Gram matrix.
    orth=matmul(frame,vec(:,n-nv+1:n))
    map=conjg(transpose(vec(:,n-nv+1:n)))
    do i=1,nv
      orth(:,i)=orth(:,i)/sqrt(spec(n-nv+i))
      map(i,:)=map(i,:)*sqrt(spec(n-nv+i))
    end do
    allocate(density(nv,nv),natural(npw,nv))
    call allocate_bec_type(nkb,nbnd,b1); call allocate_bec_type(nkb,nbnd,b2)
    orig=evc(:,1)
    do i=1,n
      evc(:,1)=frame(:,i)
      if(nkb>0)call calbec(ngk(1),vkb,evc,b1)
      do axis=1,3
        pol=0; pol(axis)=1
        call commutator_Hx_psi(1,1,pol,b1,b2,comm)
        vel(:,i,axis)=-0.5_dp*matmul(conjg(transpose(frame)),comm(:,1))
      end do
    end do
    evc(:,1)=orig
    call deallocate_bec_type(b1); call deallocate_bec_type(b2)
    call mp_sum(vel,intra_bgrp_comm)
    dv=omega/(real(dfftp%nr1,dp)*dfftp%nr2*dfftp%nr3)
    allocate(physical(dfftp%nnr))
    do i=1,size(physical)
      call fft_index_to_3d(i,dfftp,ix,iy,iz,outside)
      physical(i)=.not.outside
    end do
    orig=0
    do i=1,ngk(1)
      if(gg(igk_k(i,1))<1.e-14_dp)orig(i)=1
    end do
    call orbital_grid(orig)
    open_charge=sum(abs(buf)**2,mask=physical)*dv
    call mp_sum(open_charge,intra_bgrp_comm)
    if(open_charge>0.5_dp)then
      open_square=sum(abs(buf)**4,mask=physical)*dv
      call mp_sum(open_square,intra_bgrp_comm)
      write(stdout,'(a,es19.10)') ' NEST uniform plane-wave IPR error (Bohr^-3)=',abs(open_square/open_charge**2-1/omega)
      if(abs(open_square/open_charge**2-1/omega)>1.e-12_dp)call errore('nttda','uniform IPR check',1)
    end if
    rho=0
    do i=1,nocc
      if(occ(i)/=1)cycle
      call orbital_grid(core(:,i))
      rho(:,1)=rho(:,1)+abs(buf)**2
    end do
    open_charge=sum(rho(:,1))*dv; open_square=sum(rho(:,1)**2)*dv
    call mp_sum(open_charge,intra_bgrp_comm); call mp_sum(open_square,intra_bgrp_comm)
    write(stdout,'(a,i3,a,es19.10)') ' NEST deltaS=',ds,' open-shell IPR (Bohr^-3)=',open_square/open_charge**2
    do bra=1,nroots
      do ket=bra,nroots
        dm=0
        do p=1,npack
          ia=nocc+(bra-1)*npack+p; h=hole(p)
          do c=1,npack
            ib=nocc+(ket-1)*npack+c; j=hole(c)
            if(h==j)dm(ib,ia)=dm(ib,ia)+terms(3,p,c)
            dm(h,j)=dm(h,j)+terms(5,p,c)*gram(ia,ib)
            dm(ib,j)=dm(ib,j)+terms(7,p,c)*gram(ia,h)
            dm(h,ia)=dm(h,ia)+terms(9,p,c)*gram(j,ib)
          end do
          if(ds==0)then
            sc=0
            if(block(p)==co)sc=-1
            if(block(p)==ov)sc=1
            if(block(p)==cv0)sc=-sqrt(2._dp)
            ib=nocc+(ket-1)*npack+p
            dm(ib,h)=dm(ib,h)+sc*conjg(scalar(bra))
            dm(h,ia)=dm(h,ia)+sc*scalar(ket)
          end if
        end do
        if(bra/=ket)then
          do axis=1,3
            amplitude(axis)=sum(dm*transpose(vel(:,:,axis)))
          end do
          de=0.5_dp*(ener(ket)-ener(bra)) ! Hartree
          strength=ieee_value(0._dp,ieee_quiet_nan)
          if(abs(de)>1.e-12_dp)strength=2*sum(abs(amplitude)**2)/(3*de)
          write(stdout,'(a,i3,2i5,a,es19.10)') ' NEST transition (deltaS,bra,ket)',ds,bra,ket,' oscillator=',strength
          write(stdout,'(a,6es19.10)') ' NEST i*v (a.u., Re Im per axis)=',amplitude
          cycle
        end if
        density=matmul(map,matmul(dm,conjg(transpose(map))))
        if(maxval(abs(density-conjg(transpose(density))))>1.e-9_dp)call errore('nttda','non-Hermitian difference density',1)
        call zheev('V','U',nv,density,nv,spec,work,size(work),rw,info)
        if(info/=0)call errore('nttda','natural difference orbitals',abs(info))
        natural=matmul(orth,density)
        rho=0
        do i=1,nv
          if(abs(spec(i))<=1.e-12_dp)cycle
          call orbital_grid(natural(:,i))
          side=merge(1,2,spec(i)>0)
          rho(:,side)=rho(:,side)+abs(spec(i))*abs(buf)**2
        end do
        if(cube_prefix/='')then
          call write_cube(rho(:,1),ds,bra,'attachment')
          call write_cube(rho(:,2),ds,bra,'detachment')
        end if
        charges=sum(rho,dim=1)*dv; square=sum(rho**2,dim=1)*dv
        call mp_sum(charges,intra_bgrp_comm); call mp_sum(square,intra_bgrp_comm)
        if(abs(charges(1)-charges(2))>1.e-8_dp)call errore('nttda','difference density changes charge',1)
        ipr=ieee_value(0._dp,ieee_quiet_nan)
        where(charges>1.e-12_dp)ipr=square/charges**2
        write(stdout,'(a,i3,i5,a,3es19.10)') ' NEST localization (deltaS,root)',ds,bra, &
          ' charge (e), attachment/detachment IPR (Bohr^-3)=',charges(1),ipr
      end do
    end do
  contains
    subroutine orbital_grid(pw)
      complex(dp),intent(in) :: pw(:)
      buf=0; buf(nl)=pw(:size(nl))/sqrt(omega)
      call invfft('Rho',buf,dfftp)
      where(.not.physical)buf=0
    end subroutine
  end subroutine
  subroutine write_cube(local,ds,root,label)
    use fft_base, only: dfftp
    use scatter_mod, only: gather_grid
    use cell_base, only: alat,at,bg
    use ions_base, only: nat,tau,atm,ityp
    real(dp),intent(in) :: local(:)
    integer,intent(in) :: ds,root
    character(*),intent(in) :: label
    real(dp),allocatable :: grid(:)
    character(320) :: name
    integer :: unit,ios,ngrid
    ! QE's gather_grid checks the destination extent on every MPI rank.
    ngrid=dfftp%nr1x*dfftp%nr2x*dfftp%nr3x
    allocate(grid(ngrid))
    call gather_grid(dfftp,local,grid)
    if(me_bgrp==root_bgrp)then
      write(name,'(a,a,i0,a,i0,a,a,a)') trim(cube_prefix),'-ds',ds,'-root',root,'-',label,'.cube'
      open(newunit=unit,file=trim(name),status='replace',action='write',iostat=ios)
      if(ios/=0)call errore('nttda','opening '//trim(name),abs(ios))
      call write_cubefile(alat,at,bg,nat,tau,atm,ityp,grid,dfftp%nr1,dfftp%nr2,dfftp%nr3, &
                          dfftp%nr1x,dfftp%nr2x,dfftp%nr3x,unit)
      close(unit,iostat=ios)
      if(ios/=0)call errore('nttda','closing '//trim(name),abs(ios))
    end if
  end subroutine
end module
