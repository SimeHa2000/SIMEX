#ifndef RECONSTRUCTION_H_
#define RECONSTRUCTION_H_

#include "AmrLevelAdv.H"
#include "System/Euler.H"

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>


amrex::Real VanLeer(amrex::Real r);
amrex::Real MinMod(amrex::Real r);


template <int dir>
void linearReconstruct_dim(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR);

template <int dir>
void halfTimeStep_dim(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt);

AMREX_FORCE_INLINE
void linearReconstruct(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, int dir)
{
    if (dir == 0)
    {
        linearReconstruct_dim<0>(Sborder, SborderReconsL, SborderReconsR);
    }

    #if AMREX_SPACEDIM >= 2
    else if (dir == 1)
    {
        linearReconstruct_dim<1>(Sborder, SborderReconsL, SborderReconsR);
    }
    #endif

    #if AMREX_SPACEDIM == 3
    else
    {
        linearReconstruct_dim<2>(Sborder, SborderReconsL, SborderReconsR);
    }
    #endif
}


AMREX_FORCE_INLINE
void halfTimeStep(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt)
{
    halfTimeStep_dim<0>(SborderReconsL, SborderReconsR, Gamma, dx, dt);

    #if AMREX_SPACEDIM >= 2
        halfTimeStep_dim<1>(SborderReconsL, SborderReconsR, Gamma, dx, dt);
    #endif

    #if AMREX_SPACEDIM == 3
        halfTimeStep_dim<2>(SborderReconsL, SborderReconsR, Gamma, dx, dt);
    #endif
}


// template <int dir>
// inline void linearReconstruct_dim(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR)
// {

//     const int i_off = (dir == 0) ? 1 : 0;
//     const int j_off = (dir == 1) ? 1 : 0;
//     const int k_off = (dir == 2) ? 1 : 0;

//     const int   ncomp     = Sborder.nComp();

//     for (amrex::MFIter mfi(Sborder); mfi.isValid(); ++mfi)
//     {
//         const amrex::Box& bx = mfi.tilebox();
//         const auto& consArr = Sborder.array(mfi);
//         const auto& consArrReconsL = SborderReconsL.array(mfi);
//         const auto& consArrReconsR = SborderReconsR.array(mfi);

//         ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
//         {
//             amrex::Real backwardGrad;
//             amrex::Real forwardGrad; 
//             amrex::Real Delta;
//             amrex::Real r;
//             amrex::Real limiter;

//             backwardGrad = consArr(i, j, k, n) - consArr(i-i_off, j-j_off, k-k_off, n);
//             forwardGrad = consArr(i+i_off, j+j_off, k+k_off, n) - consArr(i, j, k, n);

//             Delta = 0.5 * (backwardGrad + forwardGrad);
//             r = backwardGrad/forwardGrad;
//             limiter = VanLeer(r);

//             // Reconstruct left state
//             consArrReconsL(i, j, k, n) = consArr(i, j, k, n) - 0.5 * limiter * Delta;

//             // Reconstruct right state
//             consArrReconsR(i, j, k, n) = consArr(i, j, k, n) + 0.5 * limiter * Delta;
//         });
//     }
// }

// template <int dir>
// inline void halfTimeStep_dim(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt)
// {

//     for (amrex::MFIter mfi(SborderReconsL); mfi.isValid(); ++mfi)
//     {
//         const amrex::Box& bx = mfi.tilebox();
       
//         const auto& consArrReconsL = SborderReconsL.array(mfi);
//         const auto& consArrReconsR = SborderReconsR.array(mfi);


//         ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
//         {
//             // const auto eulerFluxL = getEulerFlux<dir>(consArrReconsL(i,j,k), Gamma);
//             // const auto eulerFluxR = getEulerFlux<dir>(consArrReconsR(i,j,k), Gamma);

//             amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consState_L, consState_R;
//             amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> eulerFluxL, eulerFluxR;

//             for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
//             {
//                 consState_L[n] = consArrReconsL(i,j,k,n);
//                 consState_R[n] = consArrReconsR(i,j,k,n);
//             }

//             eulerFluxL = getEulerFlux<dir>(consState_L, Gamma);
//             eulerFluxR = getEulerFlux<dir>(consState_R, Gamma);

//             for (int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
//             {
//                 // Update the reconstructed states with the half time step
//                 consArrReconsL(i, j, k, n) =  consArrReconsL(i, j, k, n) - 0.5*(dt/dx) * (eulerFluxR[n] - eulerFluxL[n]);
//                 consArrReconsR(i, j, k, n) =  consArrReconsR(i, j, k, n) - 0.5*(dt/dx) * (eulerFluxR[n] - eulerFluxL[n]);
//             }
//         });
//     }
// }


#endif