module nest_mesh
  use kinds, only: dp
  use iso_fortran_env, only: int64
  implicit none
contains
  ! A BvK mesh may be shifted and non-rectangular. Its differences form a
  ! finite subgroup of the reciprocal torus, of order nk.
  subroutine validate_mesh(k)
    real(dp),intent(in) :: k(:,:)
    integer :: n,i,j,pos,next
    integer,allocatable :: coords(:,:),table(:),permutation(:)
    logical,allocatable :: covered(:)
    real(dp) :: shift(3)
    n=size(k,2)
    if(n<=1)return
    allocate(coords(3,n),table(2*n+1),permutation(n),covered(n))
    table=0
    do i=1,n
      shift=k(:,i)-k(:,1)
      shift=shift-anint(shift)
      coords(:,i)=nint(shift*n)
      if(maxval(abs(shift-real(coords(:,i),dp)/n))>1.e-8_dp)call errore('NEST','k points do not form a BvK mesh',1)
      coords(:,i)=modulo(coords(:,i),n)
      pos=slot(coords(:,i))
      if(table(pos)/=0)call errore('NEST','duplicate k point',1)
      table(pos)=i
    end do
    covered=.false.; covered(1)=.true.
    do i=2,n
      if(covered(i))cycle
      do j=1,n
        pos=slot(modulo(coords(:,i)+coords(:,j),n))
        permutation(j)=table(pos)
        if(permutation(j)==0)call errore('NEST','k mesh is not closed under translations',1)
      end do
      do j=1,n
        if(.not.covered(j))cycle
        next=permutation(j)
        do while(.not.covered(next))
          covered(next)=.true.
          next=permutation(next)
        end do
      end do
    end do
  contains
    integer function slot(point)
      integer,intent(in) :: point(3)
      integer(int64) :: key
      key=104729_int64*point(1)+130363_int64*point(2)+155921_int64*point(3)
      slot=1+int(modulo(key,int(size(table),int64)))
      do while(table(slot)/=0)
        if(all(coords(:,table(slot))==point))exit
        slot=1+mod(slot,size(table))
      end do
    end function
  end subroutine
end module
