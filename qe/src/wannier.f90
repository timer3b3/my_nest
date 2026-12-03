module nest_wannier
  use kinds, only: dp
  use nest_spin_blocks, only: solve_blocks
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
contains
  subroutine read_rotation(path,nb,kpts,u)
    character(*),intent(in) :: path
    integer,intent(in) :: nb
    real(dp),intent(in) :: kpts(:,:)
    complex(dp),allocatable,intent(out) :: u(:,:,:)
    integer :: nk,nw,nrow,ik,i,j,io,ios,match,found
    real(dp) :: k(3),d(3),re,im
    character(256) :: title
    logical :: seen(size(kpts,2))
    open(newunit=io,file=path,status='old',action='read',iostat=ios)
    if(ios/=0)call errore('nttda','cannot open '//path,abs(ios))
    read(io,'(a)',iostat=ios)title
    if(ios==0)read(io,*,iostat=ios)nk,nw,nrow
    if(ios/=0)call errore('nttda','invalid Wannier90 matrix header',abs(ios))
    if(nk/=size(kpts,2).or.nw<1.or.nw>nb.or.nrow<nw.or.nrow>nb)call errore('nttda','invalid Wannier90 dimensions',1)
    allocate(u(nrow,nw,nk))
    seen=.false.
    do ik=1,nk
      read(io,*,iostat=ios)k
      if(ios/=0)call errore('nttda','missing Wannier k point',abs(ios))
      match=0; found=0
      do j=1,nk
        d=k-kpts(:,j)
        if(maxval(abs(d-anint(d)))<1.e-7_dp)then
          found=found+1; match=j
        end if
      end do
      if(found/=1)call errore('nttda','Wannier k mesh differs from restart',1)
      if(seen(match))call errore('nttda','duplicate Wannier k point',1)
      seen(match)=.true.
      do j=1,nw
        do i=1,nrow
          read(io,*,iostat=ios)re,im
          if(ios/=0)call errore('nttda','invalid Wannier matrix element',abs(ios))
          if(.not.(ieee_is_finite(re).and.ieee_is_finite(im)))call errore('nttda','non-finite Wannier matrix element',1)
          u(i,j,match)=cmplx(re,im,dp)
        end do
      end do
    end do
    close(io)
  end subroutine

  subroutine onsite_frame(seed,kv,e,occ,nb,mem_mb,u,ek,local)
    character(*),intent(in) :: seed
    real(dp),intent(in) :: kv(:,:),e(:),mem_mb
    integer,intent(in) :: occ(:),nb
    complex(dp),allocatable,intent(out) :: u(:,:)
    real(dp),allocatable,intent(out) :: ek(:)
    integer,allocatable,intent(out) :: local(:)
    complex(dp),allocatable :: rot(:,:,:),opt(:,:,:),gram(:,:),op(:,:),f0(:,:),work(:),sub(:,:)
    real(dp),allocatable :: labels(:),rw(:)
    integer :: n,nk,nw,ik,i,j,lo,hi,info
    logical :: dis
    n=size(e); nk=n/nb
    call read_rotation(trim(seed)//'_u.mat',nb,kv(:,1:n:nb),rot)
    nw=size(rot,2)
    if(size(rot,1)/=nw)call errore('nttda','_u.mat must be square',1)
    inquire(file=trim(seed)//'_u_dis.mat',exist=dis)
    if(dis)then
      call read_rotation(trim(seed)//'_u_dis.mat',nb,kv(:,1:n:nb),opt)
      if(size(opt,1)/=nb.or.size(opt,2)/=nw)call errore('nttda','_u_dis.mat must map all restart bands',1)
    else if(nw/=nb)then
      call errore('nttda','rectangular active space requires _u_dis.mat',1)
    end if
    if(16._dp*(4._dp*n*nw+8._dp*nw**2)>mem_mb*1.e6_dp)call errore('nttda','Wannier frame exceeds memory',1)
    allocate(u(n,nw),gram(nw,nw),op(nw,nw),f0(nw,nw),work(64*nw),rw(3*nw),labels(nw),local(nw),ek(nw))
    do ik=1,nk
      lo=1+(ik-1)*nb; hi=ik*nb
      if(dis)then
        u(lo:hi,:)=matmul(opt(:,:,ik),rot(:,:,ik))
      else
        u(lo:hi,:)=rot(:,:,ik)
      end if
      gram=matmul(conjg(transpose(u(lo:hi,:))),u(lo:hi,:))
      do i=1,nw
        gram(i,i)=gram(i,i)-1
      end do
      if(maxval(abs(gram))>1.e-8_dp)call errore('nttda','Wannier columns are not orthonormal',1)
    end do
    u=u/sqrt(real(nk,dp))
    op=matmul(conjg(transpose(u)),spread(occ,2,nw)*u)
    call zheev('V','U',nw,op,nw,labels,work,size(work),rw,info)
    if(info/=0)call errore('nttda','Wannier occupation diagonalization',abs(info))
    local=nint(labels)
    u=matmul(u,op)
    do j=1,nw
      if(maxval(abs((occ-local(j))*u(:,j)))*sqrt(real(nk,dp))>1.e-8_dp) &
        call errore('nttda','Wannier center is not closed under occupation',1)
    end do
    if(count(local==1)==0)call errore('nttda','Wannier center has no open shell',1)
    ! Within each integer shell canonicalize the onsite F0 before spin assembly.
    f0=matmul(conjg(transpose(u)),spread(e,2,nw)*u)
    do i=0,2
      if(.not.any(local==i))cycle
      lo=findloc(local,i,dim=1); hi=lo+count(local==i)-1
      sub=f0(lo:hi,lo:hi)
      call zheev('V','U',hi-lo+1,sub,hi-lo+1,ek(lo:hi),work,size(work),rw,info)
      if(info/=0)call errore('nttda','Wannier F0 diagonalization',abs(info))
      u(:,lo:hi)=matmul(u(:,lo:hi),sub)
    end do
  end subroutine

  subroutine save_onsite(path,u,k)
    use io_global, only: ionode
    character(*),intent(in) :: path
    complex(dp),intent(in) :: u(:,:),k(:,:,:,:)
    integer :: io,ios
    if(path==' '.or..not.ionode)return
    open(newunit=io,file=path,access='stream',form='unformatted',status='new',iostat=ios)
    if(ios/=0)call errore('nttda','cannot create Wannier kernel output',abs(ios))
    write(io) size(u,1),size(u,2),u,k
    close(io)
  end subroutine

  subroutine onsite(seed,kv,e,occ,k,nb,ds,nroots,mem_mb,kernel_file)
    character(*),intent(in) :: kernel_file
    character(*),intent(in) :: seed
    real(dp),intent(in) :: kv(:,:),e(:),mem_mb
    integer,intent(in) :: nb,occ(:),ds,nroots
    complex(dp),intent(in),target,contiguous :: k(:,:,:,:)
    complex(dp),pointer :: flat(:,:)
    complex(dp),allocatable :: u(:,:),tile(:,:),tmp(:,:),kw(:,:,:,:)
    real(dp),allocatable :: ek(:),zero_k(:,:)
    integer,allocatable :: local(:)
    integer :: n,nw,j,a,b,ch
    real(dp) :: bytes
    n=size(e)
    call onsite_frame(seed,kv,e,occ,nb,mem_mb,u,ek,local)
    nw=size(ek)
    bytes=16._dp*(real(n,dp)**4+2._dp*n*n*nw*nw+real(nw,dp)**4+8._dp*n*nw)
    if(bytes>mem_mb*1.e6_dp)call errore('nttda','Wannier reference kernel exceeds memory',1)
    allocate(tile(n*n,nw*nw),tmp(n*n,nw*nw),kw(nw,nw,nw,nw),zero_k(3,nw))
    flat(1:n*n,1:n*n)=>k
    do b=1,nw
      do a=1,nw
        do j=1,n
          tile(1+n*(j-1):n*j,a+nw*(b-1))=u(:,a)*conjg(u(j,b))
        end do
      end do
    end do
    call zgemm('N','N',n*n,nw*nw,n*n,(1._dp,0._dp),flat,n*n,tile,n*n,(0._dp,0._dp),tmp,n*n)
    call zgemm('C','N',nw*nw,nw*nw,n*n,(1._dp,0._dp),tile,n*n,tmp,n*n,(0._dp,0._dp),kw,nw*nw)
    call save_onsite(kernel_file,u,kw)
    deallocate(tmp,tile)
    zero_k=0
    do ch=-1,1
      if(ds/=2.and.ch/=ds)cycle
      if(ds==2.and.ch==-1.and.count(local==1)<2)cycle
      call solve_blocks(ek,local,zero_k,kw,[0._dp,0._dp,0._dp],ch,nroots,mem_mb-16._dp*real(n,dp)**4/1.e6_dp)
    end do
  end subroutine
end module
