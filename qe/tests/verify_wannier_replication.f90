! A finite BvK crystal of independent, identical centers. Run in a fresh directory.
program check_replication
  use kinds, only: dp
  use nest_wannier, only: onsite
  implicit none
  integer,parameter :: nb=4
  integer :: nk,n,i,j,r,s,ik,ib,jb,rb,sb,a,b,io,dim1,dim2
  real(dp),parameter :: pi=acos(-1._dp),levels(nb)=[-2._dp,-.5_dp,-.4_dp,.3_dp]
  real(dp) :: theta,err
  real(dp),allocatable :: kv(:,:),en(:)
  integer,allocatable :: occ(:)
  integer,parameter :: occupations(nb)=[2,1,1,0]
  complex(dp) :: local(nb,nb,nb,nb),reference(nb,nb,nb,nb),result(nb,nb,nb,nb),angle
  complex(dp),allocatable :: kernel(:,:,:,:),u(:,:),phase(:)
  character(20) :: seed,output
  do s=1,nb
    do r=1,nb
      do j=1,nb
        do i=1,nb
          local(i,j,r,s)=.2_dp*cos(real(i+j+r+s,dp))+.1_dp*sin(real(i*j+r*s,dp))
        end do
      end do
    end do
  end do
  do nk=1,3
    n=nk*nb
    allocate(kv(3,n),en(n),occ(n),kernel(n,n,n,n),phase(n),u(n,nb))
    write(seed,'(a,i1)') 'replica-',nk
    output=trim(seed)//'.bin'
    open(newunit=io,file=trim(seed)//'_u.mat',status='new')
    write(io,'(a)') 'Synthetic Bloch gauge compensation'
    write(io,*) nk,nb,nb
    kv=0
    do ik=1,nk
      write(io,*)
      write(io,*) real(ik-1,dp)/nk,0,0
      do b=1,nb
        i=b+(ik-1)*nb
        kv(1,i)=real(ik-1,dp)/nk
        en(i)=levels(b); occ(i)=occupations(b)
        theta=.7_dp*ik*b; phase(i)=exp(cmplx(0._dp,theta,dp))
        do a=1,nb
          angle=0
          if(a==b)angle=conjg(phase(i))
          write(io,'(2es26.17)') angle
        end do
      end do
    end do
    close(io)
    kernel=0
    do s=1,n
      sb=mod(s-1,nb)+1
      do r=1,n
        rb=mod(r-1,nb)+1
        do j=1,n
          jb=mod(j-1,nb)+1
          do i=1,n
            ib=mod(i-1,nb)+1
            if(modulo((i-1)/nb-(j-1)/nb-(r-1)/nb+(s-1)/nb,nk)/=0)cycle
            kernel(i,j,r,s)=local(ib,jb,rb,sb)*conjg(phase(i)*phase(s))*phase(j)*phase(r)/nk
          end do
        end do
      end do
    end do
    call onsite(seed,kv,en,occ,kernel,nb,1,1,128._dp,output)
    open(newunit=io,file=output,form='unformatted',access='stream',status='old')
    read(io)dim1,dim2,u,result
    close(io)
    if(dim1/=n.or.dim2/=nb)error stop 'unexpected dimensions'
    ! Canonicalization can choose independent phases in each shell.
    do a=1,nb
      b=maxloc(abs(u(:nb,a)),dim=1)
      angle=u(b,a)*phase(b)*sqrt(real(nk,dp))
      result(a,:,:,:)=result(a,:,:,:)*angle
      result(:,a,:,:)=result(:,a,:,:)*conjg(angle)
      result(:,:,a,:)=result(:,:,a,:)*conjg(angle)
      result(:,:,:,a)=result(:,:,:,a)*angle
    end do
    if(nk==1)reference=result
    err=maxval(abs(result-reference))
    write(*,'(a,i2,a,es16.8)') 'Independent copies ',nk,' maximum onsite kernel change (Ry) ',err
    if(err>1.e-11_dp)error stop 'replication changed onsite kernel'
    deallocate(kv,en,occ,kernel,phase,u)
  end do
end program
