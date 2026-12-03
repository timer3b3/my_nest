module nest_davidson
  use kinds, only: dp
  use mp, only: mp_sum
  use mp_bands, only: intra_bgrp_comm
  use io_global, only: stdout
  implicit none
contains
  subroutine davidson(basis,diag,nroot,tol,apply,project,roots)
    complex(dp),intent(inout) :: basis(:,:)
    real(dp),intent(in) :: diag(:),tol
    integer,intent(in) :: nroot
    real(dp),intent(out) :: roots(nroot)
    interface
      subroutine apply(x,y)
        import dp
        complex(dp),intent(in) :: x(:)
        complex(dp),intent(out) :: y(:)
      end subroutine
      subroutine project(x)
        import dp
        complex(dp),intent(inout) :: x(:)
      end subroutine
    end interface
    complex(dp),allocatable :: ab(:,:),small(:,:),ritz(:,:),res(:,:),work(:),candidate(:),coef(:),aritz(:,:)
    real(dp),allocatable :: rw(:),val(:),norms(:)
    real(dp) :: length
    integer :: dim,cap,m,i,j,it,first,info
    dim=size(basis,1); cap=size(basis,2)
    allocate(ab(dim,cap),small(cap,cap),ritz(dim,nroot),res(dim,nroot),aritz(dim,nroot), &
             work(64*cap),candidate(dim),coef(cap),rw(3*cap),val(cap),norms(nroot))
    m=0
    do i=1,nroot
      candidate=basis(:,i)
      call append_vector()
    end do
    if(m/=nroot)call errore('nttda','insufficient independent starting vectors',1)
    first=1
    do it=1,250
      do j=first,m
        call apply(basis(:,j),ab(:,j))
      end do
      small(:m,:m)=matmul(conjg(transpose(basis(:,:m))),ab(:,:m))
      call mp_sum(small(:m,:m),intra_bgrp_comm)
      if(maxval(abs(small(:m,:m)-conjg(transpose(small(:m,:m)))))>1.e-8_dp) &
        call errore('nttda','plane-wave operator failed Hermiticity check',1)
      call zheev('V','U',m,small,cap,val,work,size(work),rw,info)
      if(info/=0)call errore('nttda','Davidson Ritz eigensystem',abs(info))
      roots=val(:nroot)
      ritz=matmul(basis(:,:m),small(:m,:nroot))
      aritz=matmul(ab(:,:m),small(:m,:nroot))
      do i=1,nroot
        res(:,i)=aritz(:,i)-roots(i)*ritz(:,i)
        norms(i)=real(dot_product(res(:,i),res(:,i)),dp)
      end do
      call mp_sum(norms,intra_bgrp_comm)
      norms=sqrt(norms)
      if(maxval(norms)<tol)then
        basis(:,:nroot)=ritz
        write(stdout,'(a,i5,a,es13.5)') ' NEST Davidson iterations=',it,' largest residual (Ry)=',maxval(norms)
        return
      end if
      if(m+count(norms>=tol)>cap)then
        basis(:,:nroot)=ritz
        ab(:,:nroot)=aritz
        m=nroot
      end if
      first=m+1
      do i=1,nroot
        if(norms(i)<tol)cycle
        candidate=res(:,i)/max(0.5_dp,diag-roots(i))
        call append_vector()
      end do
      if(m<first)call errore('nttda','Davidson stagnated',1)
    end do
    call errore('nttda','Davidson failed to reach residual tolerance',1)
  contains
    subroutine append_vector()
      integer :: pass
      call project(candidate)
      do pass=1,2
        if(m==0)exit
        coef(:m)=matmul(conjg(transpose(basis(:,:m))),candidate)
        call mp_sum(coef(:m),intra_bgrp_comm)
        candidate=candidate-matmul(basis(:,:m),coef(:m))
      end do
      length=real(dot_product(candidate,candidate),dp)
      call mp_sum(length,intra_bgrp_comm)
      if(length<1.e-26_dp)return
      m=m+1
      basis(:,m)=candidate/sqrt(length)
    end subroutine
  end subroutine
end module
