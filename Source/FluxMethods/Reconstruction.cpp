#include "Reconstruction.H"

amrex::Real VanLeer(amrex::Real r)
{
    // Van Leer limiter
    amrex::Real limR = 2 / (1 + r);

    if (r > 0)
    {
        return amrex::min(2*r / (1 + r), limR);
    }
    else
    {
        return 0.0;
    }
}

amrex::Real MinMod(amrex::Real r)
{
    // Van Leer limiter
    amrex::Real limR = 2 / (1 + r);

    if (r > 1)
    {
        return amrex::min(2.0, limR);
    }
    else if (r > 0 && r <= 1)
    {
        return r;
    }
    else
    {
        return 0.0;
    }
}

template void linearReconstruct_dim<0>(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR);
template void linearReconstruct_dim<1>(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR);
template void linearReconstruct_dim<2>(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR);

template void halfTimeStep_dim<0>(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt);
template void halfTimeStep_dim<1>(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt);
template void halfTimeStep_dim<2>(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt);

template <int dir>
void linearReconstruct_dim(amrex::MultiFab &Sborder, amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR)
{

    const int i_off = (dir == 0) ? 1 : 0;
    const int j_off = (dir == 1) ? 1 : 0;
    const int k_off = (dir == 2) ? 1 : 0;

    const int   ncomp     = Sborder.nComp();

    for (amrex::MFIter mfi(Sborder); mfi.isValid(); ++mfi)
    {
        amrex::ParmParse pp("num");
        int limiter;
        pp.get("limiter", limiter);

        const amrex::Box& bx = mfi.tilebox();
        const auto& consArr = Sborder.array(mfi);
        const auto& consArrReconsL = SborderReconsL.array(mfi);
        const auto& consArrReconsR = SborderReconsR.array(mfi);

        //const auto surr_bx = surroundingNodes(bx, dir);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {

            amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> backwardGrad, forwardGrad, Delta, r, limited;

            amrex::Real tol = 1e-12;

            for(int n = 0; n < ncomp; ++n)
            {
                // Calculate the gradients for each component
                backwardGrad[n] = consArr(i, j, k, n) - consArr(i-i_off, j-j_off, k-k_off, n);
                forwardGrad[n] = consArr(i+i_off, j+j_off, k+k_off, n) - consArr(i, j, k, n);

                Delta[n] = 0.5 * (backwardGrad[n] + forwardGrad[n]);

                if(fabs(forwardGrad[n]) < tol && fabs(backwardGrad[n]) > tol){
                    r[n] = 1e12;
                }
                
                else if(fabs(forwardGrad[n]) < tol && fabs(backwardGrad[n]) < tol){
                    r[n] = 1e12;
                }
    
                else{
                    r[n] = backwardGrad[n] / forwardGrad[n];
                }
            
            }


            for(int n = 0; n < ncomp; ++n)
            {

                if(limiter == 0) //VanLeer
                {
                    limited[n] = VanLeer(r[1+AMREX_SPACEDIM]);
                }
                else if(limiter == 1) //MinMod
                // MinMod limiter
                {
                    limited[n] = MinMod(r[1+AMREX_SPACEDIM]);
                }


                // Reconstruct left state
                consArrReconsL(i, j, k, n) = consArr(i, j, k, n) - 0.5 * limited[n] * Delta[n];

                // Reconstruct right state
                consArrReconsR(i, j, k, n) = consArr(i, j, k, n) + 0.5 * limited[n] * Delta[n];
            }
        });
    }
}

template <int dir>
void halfTimeStep_dim(amrex::MultiFab &SborderReconsL, amrex::MultiFab &SborderReconsR, amrex::Real Gamma, amrex::Real &dx, amrex::Real dt)
{

    for (amrex::MFIter mfi(SborderReconsL); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.tilebox();
       
        const auto& consArrReconsL = SborderReconsL.array(mfi);
        const auto& consArrReconsR = SborderReconsR.array(mfi);


        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            // const auto eulerFluxL = getEulerFlux<dir>(consArrReconsL(i,j,k), Gamma);
            // const auto eulerFluxR = getEulerFlux<dir>(consArrReconsR(i,j,k), Gamma);

            amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consState_L, consState_R;
            amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> eulerFluxL, eulerFluxR;

            for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
            {
                consState_L[n] = consArrReconsL(i,j,k,n);
                consState_R[n] = consArrReconsR(i,j,k,n);
            }

            eulerFluxL = getEulerFlux<dir>(consState_L, Gamma);
            eulerFluxR = getEulerFlux<dir>(consState_R, Gamma);

            for (int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
            {
                // Update the reconstructed states with the half time step
                consArrReconsL(i, j, k, n) =  consArrReconsL(i, j, k, n) - 0.5*(dt/dx) * (eulerFluxR[n] - eulerFluxL[n]);
                consArrReconsR(i, j, k, n) =  consArrReconsR(i, j, k, n) - 0.5*(dt/dx) * (eulerFluxR[n] - eulerFluxL[n]);
            }
        });
    }
}
