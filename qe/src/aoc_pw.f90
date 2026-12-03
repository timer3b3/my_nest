! QE 7.6 PW integration. Energies are Rydbergs, electron counts are per cell.
subroutine nest_weights()
  use kinds, only: dp
  use input_parameters, only: aoc_magnetization
  use klist, only: nelec, nks, nkstot, wk
  use wvfct, only: nbnd, et, wg
  use fixed_occ, only: tfixed_occ, f_inp
  use ener, only: ef
  implicit none
  integer :: na, nb, ik, ib, n, off
  integer, allocatable :: order(:)
  real(dp), allocatable :: all_e(:,:), sorted(:), w(:,:)
  real(dp) :: a, b
  a = 0.5_dp * (nelec + aoc_magnetization) * nkstot
  b = 0.5_dp * (nelec - aoc_magnetization) * nkstot
  na = nint(a)
  nb = nint(b)
  n = nkstot*nbnd
  if (min(b,a-b)<-1.e-9_dp .or. max(abs(a-na),abs(b-nb))>1.e-8_dp .or. na>n) &
    call errore('nest_weights','incompatible electron count, magnetization or nbnd',1)
  if (any(abs(wk(1:nks)-2.0_dp/nkstot)>1.e-10_dp)) call errore('nest_weights','full equal-weight mesh required',1)
  allocate(all_e(nbnd,nkstot),w(nbnd,nkstot))
  call poolcollect(nbnd,nks,et,nkstot,all_e)
  if (tfixed_occ) then
    if (any(f_inp/=anint(f_inp)) .or. any(f_inp<0) .or. any(f_inp>2)) call errore('nest_weights','expected 2/1/0 occupations',1)
    do ik=1,nkstot
      w(:,ik) = f_inp(:,1)
    end do
    if(count(w>0)/=na.or.count(w==2)/=nb) call errore('nest_weights','explicit occupations disagree with spin',1)
  else
    sorted=reshape(all_e,[n])
    allocate(order(n))
    order=0
    call hpsort(n,sorted,order)
    if (nb>0.and.nb<n) then
      if(sorted(nb+1)-sorted(nb)<1.e-8_dp) call errore('nest_weights','degenerate closed-shell boundary',1)
    end if
    if (na>0.and.na<n) then
      if(sorted(na+1)-sorted(na)<1.e-8_dp) call errore('nest_weights','degenerate occupied boundary',1)
    end if
    w=0
    do ib=1,na
      off=order(ib)-1
      w(mod(off,nbnd)+1,off/nbnd+1)=merge(2,1,ib<=nb)
    end do
  end if
  ef=maxval(all_e,mask=w>0)
  w=w/nkstot
  call poolscatter(nbnd,nkstot,w,nks,wg)
  call poolrecover(wg,nbnd,nkstot,nks)
end subroutine

subroutine nest_report()
  use kinds, only: dp
  use funct, only: get_dft_name
  use input_parameters, only: aoc_hold_weights, aoc_magnetization
  use scf, only: rho, scf_type, rho_core, rhog_core, tau_core
  use klist, only: nks, nkstot, wk
  use ener, only: etot, eband
  use wvfct, only: wg, btype, nbnd
  use fft_base, only: dfftp
  use lsda_mod, only: nspin
  use xc_lib, only: xclib_dft_is,xclib_dft_is_libxc,xclib_init_libxc
  use exx, only: exxinit, exxenergy2
  implicit none
  type(scf_type) :: total, pol
  real(dp), allocatable :: weights(:,:), v(:,:), vtau(:,:)
  integer, allocatable :: types(:,:)
  real(dp) :: band_energy, xc_avg, xc_pol, unused, exx_oo
  integer :: ik
  logical :: libxc, direct_xc
  direct_xc=.false.
  if(nint(aoc_magnetization*nkstot)==0)then
    call nest_finish(etot,0._dp,0._dp,direct_xc)
    return
  end if
  total=rho
  weights=wg
  types=btype
  band_energy=eband
  allocate(v(dfftp%nnr,2),vtau(dfftp%nnr,2))
  if (xclib_dft_is('meta')) then
    call v_xc_meta(total,rho_core,rhog_core,tau_core,xc_avg,unused,v,vtau)
  else
    call v_xc(total,rho_core,rhog_core,xc_avg,unused,v)
  end if
  do ik=1,nks
    where (abs(wg(:,ik)-wk(ik)*0.5_dp)>1.e-10_dp) wg(:,ik)=0
  end do
  aoc_hold_weights=.true.
  call sum_band()
  aoc_hold_weights=.false.
  exx_oo=0
  if (xclib_dft_is('hybrid') .and. aoc_magnetization>0) then
    call exxinit(.false.)
    exx_oo=0.5_dp*exxenergy2()
  end if
  libxc=xclib_dft_is_libxc('ANY')
  nspin=2
  if(libxc)call xclib_init_libxc(nspin,.false.)
  allocate(pol%of_r(dfftp%nnr,2),pol%of_g(size(total%of_g,1),2))
  pol%of_r(:,1)=total%of_r(:,1)
  pol%of_r(:,2)=rho%of_r(:,1)
  pol%of_g(:,1)=total%of_g(:,1)
  pol%of_g(:,2)=rho%of_g(:,1)
  if (xclib_dft_is('meta')) then
    allocate(pol%kin_r(dfftp%nnr,2))
    pol%kin_r(:,1)=0.5_dp*(total%kin_r(:,1)+rho%kin_r(:,1))
    pol%kin_r(:,2)=0.5_dp*(total%kin_r(:,1)-rho%kin_r(:,1))
    call v_xc_meta(pol,rho_core,rhog_core,tau_core,xc_pol,unused,v,vtau)
  else
#ifdef __LIBXC
    select case(trim(get_dft_name()))
    case('XC-000I-000I-428L','XC-000I-000I-000I-428L-000I-000I')
      call nest_hse_polarized_energy(pol,xc_pol)
      direct_xc=.true.
    case default
      call v_xc(pol,rho_core,rhog_core,xc_pol,unused,v)
    end select
#else
    call v_xc(pol,rho_core,rhog_core,xc_pol,unused,v)
#endif
  end if
  nspin=1
  if(libxc)call xclib_init_libxc(nspin,.false.)
  rho=total
  wg=weights
  btype=types
  eband=band_energy
  if (xclib_dft_is('hybrid') .and. aoc_magnetization>0) call exxinit(.false.)
  call nest_finish(etot,xc_pol-xc_avg,exx_oo,direct_xc)
end subroutine

#ifdef __LIBXC
! A minority-spin node leaves the majority-spin exchange energy finite.
! Integrate HSE06 directly to match the local functional used by the adjoint.
subroutine nest_hse_polarized_energy(pol,energy)
  use kinds, only: dp
  use iso_c_binding, only: c_size_t
  use xc_f03_lib_m, only: xc_f03_func_t,xc_f03_func_init,xc_f03_gga_exc,xc_f03_func_end
  use scf, only: scf_type,rho_core,rhog_core
  use fft_base, only: dfftp
  use fft_types, only: fft_index_to_3d
  use gvect, only: g
  use cell_base, only: omega
  use mp_bands, only: intra_bgrp_comm
  use mp, only: mp_sum
  implicit none
  type(scf_type),intent(in) :: pol
  real(dp),intent(out) :: energy
  type(xc_f03_func_t) :: functional
  integer,parameter :: tile=2048
  real(dp),allocatable :: grad(:,:,:)
  real(dp) :: rho(2,tile),sigma(3,tile),eps(tile),up(3),down(3),charge
  integer :: start,count,i,ir,idx(3)
  logical :: outside
  allocate(grad(3,dfftp%nnr,2))
  call fft_gradient_g2r(dfftp,pol%of_g(:,1)+rhog_core,g,grad(:,:,1))
  call fft_gradient_g2r(dfftp,pol%of_g(:,2),g,grad(:,:,2))
  call xc_f03_func_init(functional,428,2)
  energy=0
  do start=1,dfftp%nnr,tile
    count=min(tile,dfftp%nnr-start+1)
    do i=1,count
      ir=start+i-1
      call fft_index_to_3d(ir,dfftp,idx(1),idx(2),idx(3),outside)
      rho(:,i)=0; sigma(:,i)=0
      if(outside)cycle
      charge=pol%of_r(ir,1)+rho_core(ir)
      rho(1,i)=max(0._dp,.5_dp*(charge+pol%of_r(ir,2)))
      rho(2,i)=max(0._dp,.5_dp*(charge-pol%of_r(ir,2)))
      up=.5_dp*(grad(:,ir,1)+grad(:,ir,2))
      down=.5_dp*(grad(:,ir,1)-grad(:,ir,2))
      sigma(:,i)=[dot_product(up,up),dot_product(up,down),dot_product(down,down)]
    end do
    call xc_f03_gga_exc(functional,int(count,c_size_t),rho,sigma,eps)
    energy=energy+dot_product(sum(rho(:,:count),dim=1),eps(:count))
  end do
  call xc_f03_func_end(functional)
  energy=2*omega*energy/product(real([dfftp%nr1,dfftp%nr2,dfftp%nr3],dp))
  call mp_sum(energy,intra_bgrp_comm)
end subroutine
#endif

subroutine nest_finish(etot,delta_xc,exx_oo,direct_xc)
  use exx_base, only: nest_cam
  use kinds, only: dp
  use input_parameters, only: aoc_magnetization
  use io_files, only: restart_dir
  use control_flags, only: io_level
  use io_global, only: stdout,ionode
  implicit none
  logical,intent(in) :: direct_xc
  real(dp),intent(in) :: etot,delta_xc,exx_oo
  integer :: unit,ios
  write(stdout,'(5x,a,f22.12)') 'NEST average-occupation energy (Ry) = ', etot
  write(stdout,'(5x,a,f22.12)') 'NEST polarized XC correction (Ry)   = ', delta_xc
  write(stdout,'(5x,a,f22.12)') 'NEST open-shell EXX correction (Ry) = ', exx_oo
  write(stdout,'(5x,a,f22.12)') 'NEST high-spin energy (Ry)          = ', etot+delta_xc+exx_oo
  if(ionode.and.io_level>=-1)then
    open(newunit=unit,file=trim(restart_dir())//'aocscf_meta.xml',status='replace',action='write',iostat=ios)
    if(ios/=0)call errore('AOCSCF','writing aocscf_meta.xml',abs(ios))
    write(unit,'(a)') '<aocscf version="1" energy_unit="Ry" normalization="per_cell">'
    write(unit,'(a,es24.16,a)') '<magnetization>',aoc_magnetization,'</magnetization>'
    write(unit,'(a,es24.16,a)') '<average_energy>',etot,'</average_energy>'
    write(unit,'(a,es24.16,a)') '<xc_correction>',delta_xc,'</xc_correction>'
    write(unit,'(a,es24.16,a)') '<exchange_correction>',exx_oo,'</exchange_correction>'
    write(unit,'(a,es24.16,a)') '<high_spin_energy>',etot+delta_xc+exx_oo,'</high_spin_energy>'
    if(direct_xc)write(unit,'(a)') '<polarized_xc_integral>libxc-spin-grid</polarized_xc_integral>'
    if(nest_cam())write(unit,'(a)') '<cam_mixed_exchange>1</cam_mixed_exchange>'
    write(unit,'(a)') '</aocscf>'
    close(unit,iostat=ios)
    if(ios/=0)call errore('AOCSCF','closing aocscf_meta.xml',abs(ios))
  end if
end subroutine

subroutine nest_check_input()
  use exx_base, only: nest_rsh_driver,nest_cam,use_coulomb_vcut_ws,use_coulomb_vcut_spheric,yukawa
  use xc_lib, only: get_screening_parameter,xclib_get_exx_fraction
  use input_parameters, only: calculation, occupations, tprnfor, tstress
  use lsda_mod, only: nspin
  use uspp, only: okvan
  use paw_variables, only: okpaw
  use symm_base, only: nosym
  use control_flags, only: noinv,use_gpu
  use ldaU, only: lda_plus_u
  use klist, only: nkstot,nks,xk
  use nest_mesh, only: validate_mesh
  use kinds, only: dp
  use cell_base, only: at
  implicit none
  real(dp),allocatable :: k(:,:)
  nest_rsh_driver=.true.
  if(nest_cam())then
    if(abs(get_screening_parameter()-0.33_dp)>1.e-10_dp.or.abs(xclib_get_exx_fraction()-0.65_dp)>1.e-10_dp) &
      call errore('AOCSCF','CAM-B3LYP requires the standard Libxc range and exchange fractions',1)
    if(use_coulomb_vcut_ws.or.use_coulomb_vcut_spheric.or.yukawa/=0)call errore('AOCSCF','unsupported CAM truncation',1)
  end if
  if(use_gpu)call errore('AOCSCF','CPU implementation required',1)
  if(trim(calculation)/='scf' .or. tprnfor.or.tstress) &
    call errore('AOCSCF','use fixed-ion scf; high-spin forces/stress require orbital response',1)
  if (nspin/=1.or.okvan.or.okpaw.or.lda_plus_u) call errore('AOCSCF','requires scalar nspin=1 and norm-conserving PP',1)
  if (trim(occupations)/='fixed'.and.trim(occupations)/='from_input') call errore('AOCSCF','use fixed or from_input occupations',1)
  if(nkstot>1.and..not.(nosym.and.noinv)) call errore('AOCSCF','supply a full mesh with nosym and noinv',1)
  allocate(k(3,nkstot))
  call poolcollect(3,nks,xk,nkstot,k)
  call validate_mesh(matmul(transpose(at),k))
end subroutine
