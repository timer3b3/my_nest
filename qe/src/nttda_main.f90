program nttda
  use exx_base, only: nest_rsh_driver
  use kinds, only: dp
  use io_global, only: ionode, ionode_id
  use io_files, only: tmp_dir,prefix,xmlfile
  use mp_global, only: mp_startup,mp_global_end
  use mp_images, only: intra_image_comm
  use mp_pools, only: npool
  use mp_bands, only: nbgrp
  use mp, only: mp_bcast
  use ieee_arithmetic, only: ieee_is_finite
  use control_flags, only: gamma_only,use_gpu
  use klist, only: nks
  use environment, only: environment_start,environment_end
  use nest_spin_blocks, only: root_dual_file
  use nest_properties, only: cube_prefix
  use nest_response, only: response
  use qexsd_module, only: qexsd_readschema
  use qes_types_module, only: output_type
  use qes_reset_module, only: qes_reset
  implicit none
  type(output_type) :: saved
  integer :: nclosed_active=-1,nvirtual_active=-1
  integer :: delta_s=2, nroots=3, ios
  real(dp) :: q(3)=0.0_dp, max_memory_mb=1024.0_dp
  character(256) :: wannier_seed="",wannier_kernel_file=""
  character(24) :: solver="auto"
  real(dp) :: tol=1.e-8_dp
  character(256) :: outdir
  character(256),external :: trimcheck
  logical :: collected=.true.,properties=.false.
  namelist /nttda_input/ prefix,outdir,delta_s,nroots,q,max_memory_mb,solver,tol,wannier_seed,properties, &
                         nclosed_active,nvirtual_active,wannier_kernel_file,cube_prefix,root_dual_file

  call mp_startup()
  call environment_start('NTTDA')
  if(npool/=1.or.nbgrp/=1)call errore('nttda','use one pool and one band group',1)
  if(ionode)then
    call input_from_file()
    prefix='pwscf'
    call get_environment_variable('ESPRESSO_TMPDIR',outdir)
    if(outdir==' ')outdir='./'
    read(5,nttda_input,iostat=ios)
    tmp_dir=trimcheck(outdir)
  end if
  call mp_bcast(ios,ionode_id,intra_image_comm)
  if(ios/=0)call errore('nttda','reading &nttda_input',abs(ios))
  call mp_bcast(tmp_dir,ionode_id,intra_image_comm)
  call mp_bcast(prefix,ionode_id,intra_image_comm)
  call mp_bcast(nclosed_active,ionode_id,intra_image_comm)
  call mp_bcast(nvirtual_active,ionode_id,intra_image_comm)
  call mp_bcast(delta_s,ionode_id,intra_image_comm)
  call mp_bcast(q,ionode_id,intra_image_comm)
  call mp_bcast(nroots,ionode_id,intra_image_comm)
  call mp_bcast(max_memory_mb,ionode_id,intra_image_comm)
  call mp_bcast(root_dual_file,ionode_id,intra_image_comm)
  call mp_bcast(cube_prefix,ionode_id,intra_image_comm)
  if(cube_prefix/="")properties=.true.
  call mp_bcast(properties,ionode_id,intra_image_comm)
  call mp_bcast(solver,ionode_id,intra_image_comm)
  call mp_bcast(wannier_kernel_file,ionode_id,intra_image_comm)
  call mp_bcast(wannier_seed,ionode_id,intra_image_comm)
  call mp_bcast(tol,ionode_id,intra_image_comm)
  if(.not.any(solver==[character(24)::"auto","bands","plane_wave","projected_pw","wannier","complete_bands","check_velocity","check_g0", &
      "wannier_reference","active_bands","check_columns","force_data","force_factors","grid_bands"]) &
      .or.tol<=0) &
    call errore("nttda","invalid solver or tolerance",1)
  if(.not.all(ieee_is_finite([q,tol,max_memory_mb])))call errore('nttda','non-finite input',1)
  if(delta_s< -1.or.delta_s>2.or.nroots<1.or.max_memory_mb<=0)call errore('nttda','invalid solver parameters',1)
  if(ionode)then
    call qexsd_readschema(xmlfile(),ios,output_obj=saved)
    if(ios==0)then
      if(.not.saved%convergence_info%scf_conv%convergence_achieved)ios=1
      call qes_reset(saved)
    end if
  end if
  call mp_bcast(ios,ionode_id,intra_image_comm)
  if(ios/=0)call errore('nttda','requires a converged SCF restart',abs(ios))
  nest_rsh_driver=.true.
  call read_file_new(collected)
  if(.not.collected)call errore('nttda','collected wavefunctions required',1)
  if(use_gpu)call errore('nttda','CPU implementation required',1)
  if(solver=='auto')then
    solver='bands'
    if(nks==1.and..not.gamma_only)solver='plane_wave'
  end if
  if(root_dual_file/=''.and.(delta_s==2.or.solver/='active_bands'))call errore('nttda','root derivatives require active_bands and one channel',1)
  if(properties.and.solver/='plane_wave'.and.solver/='projected_pw') &
    call errore('nttda','properties require plane_wave or projected_pw',1)
  if(ionode)write(*,'(a,a)') ' NEST solver = ',trim(solver)
  if(solver/='active_bands'.and.(nclosed_active/=-1.or.nvirtual_active/=-1)) &
    call errore('nttda','active band counts require active_bands',1)
  call response(delta_s,nroots,q,max_memory_mb,solver,tol,wannier_seed,properties,nclosed_active,nvirtual_active, &
                wannier_kernel_file)
  call environment_end()
  call mp_global_end()
end program
