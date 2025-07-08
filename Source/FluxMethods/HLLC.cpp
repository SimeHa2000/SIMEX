#include "HLLC.H"

template <int dir>
void getSEstimatesPlus(amrex::Real &speed_L, amrex::Real &speed_R, amrex::Real &Sstar,
                   const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values_L,
                   const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values_R,
                   const amrex::Real Gamma)
{
    const amrex::Real rhoL = consv_values_L[0];
    const amrex::Real rhoR = consv_values_R[0];

    auto primsL = ConsToPrim(consv_values_L, Gamma);
    auto primsR = ConsToPrim(consv_values_R, Gamma);

    const amrex::Real cL = std::sqrt(Gamma * primsL[1 + AMREX_SPACEDIM] / rhoL);
    const amrex::Real cR = std::sqrt(Gamma * primsR[1 + AMREX_SPACEDIM] / rhoR);

    const amrex::Real uL = primsL[1 + dir];
    const amrex::Real uR = primsR[1 + dir];

    amrex::Real Splus = amrex::max(std::abs(uL) + cL, std::abs(uR) + cR);

    speed_L = -Splus;
    speed_R = Splus;

    AMREX_ASSERT((rhoL * (speed_L - uL) - rhoR * (speed_R - uR)) != 0);

    Sstar = (primsR[1+AMREX_SPACEDIM] - primsL[1+AMREX_SPACEDIM] + rhoL * uL * (speed_L - uL) - rhoR * uR * (speed_R - uR))
            / (rhoL * (speed_L - uL) - rhoR * (speed_R - uR));

}

template <int dir>
void getSEstimatesToro(amrex::Real &speed_L, amrex::Real &speed_R, amrex::Real &Sstar,
                   const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values_L,
                   const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values_R,
                   const amrex::Real Gamma)
{
    const amrex::Real rhoL = consv_values_L[0];
    const amrex::Real rhoR = consv_values_R[0];

    auto primsL = ConsToPrim(consv_values_L, Gamma);
    auto primsR = ConsToPrim(consv_values_R, Gamma);

    const amrex::Real cL = std::sqrt(Gamma * primsL[1 + AMREX_SPACEDIM] / rhoL);
    const amrex::Real cR = std::sqrt(Gamma * primsR[1 + AMREX_SPACEDIM] / rhoR);

    const amrex::Real uL = primsL[1 + dir];
    const amrex::Real uR = primsR[1 + dir];

    const amrex::Real pL = primsL[1 + AMREX_SPACEDIM];
    const amrex::Real pR = primsR[1 + AMREX_SPACEDIM];

    const amrex::Real z = (Gamma - 1) / (2 * Gamma);

    const amrex::Real pStarEst = std::pow((cL + cR - 0.5*(Gamma - 1)*(uR - uL)) / (cL/std::pow(pL, z) + cR/std::pow(pR, z)),1.0/z);
    
    const amrex::Real qL = (pStarEst > pL) ? std::sqrt(1 + (Gamma + 1)/(2*Gamma)*(pStarEst/pL - 1)) : 1;
    const amrex::Real qR = (pStarEst > pR) ? std::sqrt(1 + (Gamma + 1)/(2*Gamma)*(pStarEst/pR - 1)) : 1;

    speed_L = uL - cL * qL;
    speed_R = uR + cR * qR;

    if(fabs(rhoL * (speed_L - uL) - rhoR * (speed_R - uR)) < 1.e-16)
    {
        Sstar = 0.0;
    }
    else{
        Sstar = (pR - pL + rhoL * uL * (speed_L - uL) - rhoR * uR * (speed_R - uR))
                / (rhoL * (speed_L - uL) - rhoR * (speed_R - uR));
    }

}

template <int dir>
void getHLLCStarState(amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE>       &consHLLCStar,
                      const amrex::GpuArray<amrex::Real, AmrLevelAdv:: AmrLevelAdv::NUM_STATE> &consv_values,
                      const amrex::Real speed_dir, const amrex::Real Sstar,
                      const amrex::Real Gamma)
{

    const amrex::Real rhoK = consv_values[0];
    const amrex::Real EK   = consv_values[1 + AMREX_SPACEDIM];

    auto primsK = ConsToPrim(consv_values, Gamma);

    const amrex::Real uK = primsK[1 + dir];
    const amrex::Real pK = primsK[1 + AMREX_SPACEDIM];

    amrex::Real A = rhoK * (speed_dir - uK) / (speed_dir - Sstar);

    consHLLCStar[0]       = A;
    //consHLLCStar[1] = A * primsK[1];

    //TODO: Make this 3D compatible
    if(dir==0)
    {
        consHLLCStar[1] = A * Sstar;
        consHLLCStar[2] = A * primsK[2];
    }
    else if(dir==1)
    {
        consHLLCStar[1] = A * primsK[1];
        consHLLCStar[2] = A * Sstar;
    }
    
    // AMREX_D_TERM(
    //     consHLLCStar[1] = A*primsK[1];,
    //     consHLLCStar[2] = A*primsK[1];,
    //     consHLLCStar[3] = A*primsK[1];
    // );

    //consHLLCStar[1 + dir] *= Sstar;

    const amrex::Real denominator = rhoK * (Sstar - uK);

    consHLLCStar[1 + AMREX_SPACEDIM]
            = A * (EK / rhoK + (Sstar - uK) * (Sstar + pK / (rhoK * (speed_dir - uK))));
    
}

template void getHLLCFlux_dim<0>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                                 const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);
template void getHLLCFlux_dim<1>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                                 const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);
template void getHLLCFlux_dim<2>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                                 const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);


template <int dir>
void getHLLCFlux_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                 const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma)
{

    const int i_off = (dir == 0) ? 1 : 0;
    const int j_off = (dir == 1) ? 1 : 0;
    const int k_off = (dir == 2) ? 1 : 0;

    const auto &flux_bx = surroundingNodes(bx, dir);

    // Get the wave speed estimate (from Toro)
    ParallelFor(
        flux_bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k)
        {
            amrex::Real speed_L;
            amrex::Real speed_R;
            amrex::Real Sstar;

            amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consState_L, consState_R;

            for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
            {
                consState_L[n] = consArray(i - i_off, j - j_off, k - k_off, n);
                consState_R[n] = consArray(i, j, k, n);
            }

            getSEstimatesPlus<dir>(speed_L, speed_R, Sstar, consState_L, consState_R, Gamma);

            // Get the fluxes
            if (0 <= speed_L)
            {
                const auto eulerFluxL = getEulerFlux<dir>(consState_L, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n) = eulerFluxL[n];
                }

            }

            else if (speed_L < 0 && 0 <= Sstar)
            {
                const auto eulerFluxL = getEulerFlux<dir>(consState_L, Gamma);

                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consHLLCStarL;
                getHLLCStarState<dir>(consHLLCStarL, consState_L, speed_L, Sstar, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n)
                        = eulerFluxL[n] + speed_L * (consHLLCStarL[n] - consState_L[n]);
                }
                // amrex::Print() << "consHLLStarL: " << consHLLCStarL[2]  << std::endl;
                // amrex::Print() << "consState_L: " << consState_L[2] << std::endl;
                // amrex::Print() << "Euler FLux 2: " << (consHLLCStarL[2] - consState_L[2]) << std::endl;
            }

            else if (Sstar < 0 && 0 <= speed_R)
            {
                const auto eulerFluxR = getEulerFlux<dir>(consState_R, Gamma);

                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consHLLCStarR;
                getHLLCStarState<dir>(consHLLCStarR, consState_R, speed_R, Sstar, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n)
                        = eulerFluxR[n] + speed_R * (consHLLCStarR[n] - consState_R[n]);
                }

            }

            else if (0 >= speed_R)
            {
                const auto eulerFluxR = getEulerFlux<dir>(consState_R, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n) = eulerFluxR[n];
                }
    
            }

            // amrex::Print() << "Euler FLux final: " << fluxArr(i, j, k, 2) << std::endl;

            //TODO: find this error and fix before doing 3D
            // if (dir == 0){
            //     fluxArr(i, j, k, 2) = 0;
            // }


        });    
}


template void getHLLCFluxRecon_dim<0>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);
template void getHLLCFluxRecon_dim<1>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);
template void getHLLCFluxRecon_dim<2>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);


template <int dir>
void getHLLCFluxRecon_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                 const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma)
{

    const int i_off = (dir == 0) ? 1 : 0;
    const int j_off = (dir == 1) ? 1 : 0;
    const int k_off = (dir == 2) ? 1 : 0;

    const auto &flux_bx = surroundingNodes(bx, dir);

    // Get the wave speed estimate (from Toro)
    ParallelFor(
        flux_bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k)
        {
            amrex::Real speed_L;
            amrex::Real speed_R;
            amrex::Real Sstar;

            amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consState_L, consState_R;

            for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
            {
                consState_L[n] = consArrayReconsR(i-i_off, j-j_off, k-k_off, n);
                consState_R[n] = consArrayReconsL(i, j, k, n);
            } 

            getSEstimatesPlus<dir>(speed_L, speed_R, Sstar, consState_L, consState_R, Gamma);

            // Get the fluxes
            if (0 <= speed_L)
            {
                const auto eulerFluxL = getEulerFlux<dir>(consState_L, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n) = eulerFluxL[n];
                }
            }

            else if (speed_L < 0 && 0 <= Sstar)
            {
                const auto eulerFluxL = getEulerFlux<dir>(consState_L, Gamma);

                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consHLLCStarL;
                getHLLCStarState<dir>(consHLLCStarL, consState_L, speed_L, Sstar, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n)
                        = eulerFluxL[n] + speed_L * (consHLLCStarL[n] - consState_L[n]);
                }
            }

            else if (Sstar < 0 && 0 <= speed_R)
            {
                const auto eulerFluxR = getEulerFlux<dir>(consState_R, Gamma);

                amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consHLLCStarR;
                getHLLCStarState<dir>(consHLLCStarR, consState_R, speed_R, Sstar, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n)
                        = eulerFluxR[n] + speed_R * (consHLLCStarR[n] - consState_R[n]);
                }
            }

            else if (0 >= speed_R)
            {
                const auto eulerFluxR = getEulerFlux<dir>(consState_R, Gamma);

                for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
                {
                    fluxArr(i, j, k, n) = eulerFluxR[n];
                }
            }

            //TODO: find this error and fix before doing 3D
            // if (dir == 0){
            //     fluxArr(i, j, k, 2) = 0;
            // }


        });        
}